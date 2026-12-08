// The recurrent half of a layer of a decode window behind its hyper-connection read, in one launch on the Radeon 780M (gfx1103).  Work-groups of four waves, in the order in which they start:
//   AB    (24)  the gates alpha and beta of the 48 value heads: rows of BF16 times the layer's input
//   Z     (48)  the output gate: 128 values a head
//   QKV   (80)  a head of q, k or v: its 128 channels, their convolution over the last three tokens and the window's, SiLU; q and k normalised
//   STATE (48)  a value head of the recurrence (gdn_core.cuh), as soon as its gates, its z and its q, k and v are there
//   OUT   (20)  4 x 32 rows of the output matrix.  Its inputs 128 c .. 128 c + 127 are what value head c gives, so it begins while the later heads still run
// The matrices are in the trellis code.  Everybody asks for the first weights before waiting, so the memory has work while the chain of dependent steps goes on.
#include "strata/kernels/mixer_780m.hpp"
#include "strata/kernels/dense56_780m.hpp"
#include "strata/kernels/trellis_780m.hpp"
#include "gdn_core.cuh"
#include "shape.hpp"
#include "trellis_core.cuh"

#include <stdexcept>
#ifdef Q4MIX_TIMELINE
#include <cstdio>
#endif

namespace trellis780m {
namespace mixer {

using strata::kernels::Gdn780mBank;
using strata::kernels::Gdn780mControl;
using strata::kernels::GdnMixer780;
using strata::kernels::window_head;
using CI = const int TR_CONST*;
using namespace strata::kernels::shape780m;
constexpr int AB = HV / 2, Z = HV, QKV = C / 128, STATE = HV, OUT = N / 128;              // work-groups
constexpr int Z0 = AB, QKV0 = Z0 + Z, STATE0 = QKV0 + QKV, OUT0 = STATE0 + STATE, BLOCKS = OUT0 + OUT;
constexpr unsigned INPUTS = 5;                                 // of a value head: the work-groups of its gates, of z, q, k and v
constexpr int Y_HEAD = 64, Y_ROW = HV * Y_HEAD;                // dwords of a head's int8 image (four blocks of a float and 32 int8, then padding to whole cache lines), and of a row

struct HeadQ8 {                                                // the activations of OUT
    using Row = const int TR_CONST*;
    __device__ static __forceinline__ float scale(const int TR_CONST* p, int b) { return __int_as_float(p[Y_HEAD * (b >> 2) + 9 * (b & 3)]); }
    __device__ static __forceinline__ const int TR_CONST* q(const int TR_CONST* p, int b) { return p + Y_HEAD * (b >> 2) + 9 * (b & 3) + 1; }
};
struct Sync { unsigned need[HV], done[HV], passed, epoch; };   // need: the inputs of a head that are there, zero between launches; done[j] == epoch + 1: value head j of this launch is done; the last one of OUT counts the epoch up
#ifdef Q4MIX_TIMELINE
__device__ unsigned long long timeline[BLOCKS][4];
__device__ __forceinline__ void stamp(int block, int phase, int tid) {
    if (tid == 0) {
        unsigned long long tick;
        asm volatile("s_sendmsg_rtn_b64 %0, sendmsg(MSG_RTN_GET_REALTIME)\n\ts_waitcnt lgkmcnt(0)" : "=s"(tick) :: "memory");
        timeline[block][phase] = tick;
        if (phase == 0) timeline[block][1] = timeline[block][3] = tick;
        if (phase == 1) timeline[block][3] = tick;
    }
}
#define MIX_STAMP(p) stamp(block, p, tid)
#else
#define MIX_STAMP(p) ((void) 0)
#endif

struct Args {
    GdnMixer780 a;
    const uint8_t *qkv, *z, *out, *tables;
    float base_qkv, base_z, base_out;
    Sync* s;
};

template <int FQ, int FZ, int FO, int T>
__global__ void __launch_bounds__(128) gdn_mixer(const Args k) {
    constexpr int TAB = Fmt<FQ>::QUAD || Fmt<FZ>::QUAD || Fmt<FO>::QUAD ? 16384 : 8192;
    __shared__ alignas(16) unsigned char tab[TAB];
    __shared__ float sums[T][4];
    const GdnMixer780& a = k.a;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), block = blockIdx.x;
    const unsigned lane = tid & 31, now = ((const unsigned TR_CONST*) &k.s->epoch)[0] + 1;
    MIX_STAMP(0);
    if (block < AB) {                                          // ---- a wave is a row of one of the two matrices: two heads a work-group
        const bool beta = wave >= 2;
        const int head = 2 * block + (wave & 1);
        const auto w = (const U4 TR_GLOBAL*) ((beta ? a.w_beta : a.w_alpha) + head * N);
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0;
        U4 q[N / 256];
#pragma unroll
        for (int j = 0; j < N / 256; ++j) q[j] = w[32 * j + lane];  // eight weights a load
#pragma unroll
        for (int j = 0; j < N / 256; ++j) {
#pragma unroll
            for (int t = 0; t < T; ++t) TR_AFTER(acc[t]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                typedef float F4 __attribute__((ext_vector_type(4)));
                F4 v[T];
#pragma unroll
                for (int t = 0; t < T; ++t) v[t] = ((const F4 TR_GLOBAL*) (a.x + (size_t) t * N))[2 * (32 * j + lane) + h];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned p = q[j][2 * h + i / 2];
                    const float f = __uint_as_float(i & 1 ? p & 0xffff0000u : p << 16);
#pragma unroll
                    for (int t = 0; t < T; ++t) acc[t] = fmaf(f, v[t][i], acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = wave_sum(acc[t]);
            if (lane != 0) continue;
            if (beta) a.beta[t * HV + head] = 1.0f / (1.0f + __expf(-v));
            else {
                const float u = v + a.dt[head];
                a.gate[t * HV + head] = (u > 20.0f ? u : log1pf(__expf(u))) * a.ssm_a[head];
            }
        }
        finished();
        if (tid < 2) atomicAdd(k.s->need + 2 * block + tid, 1u);
    } else if (block < QKV0) {                                 // ---- z
        Q81::Row x[T];
#pragma unroll
        for (int t = 0; t < T; ++t) x[t] = (CI) a.xq + (size_t) t * Q81::ROW(N);
        const int head = block - Z0, tile = 4 * head + wave;
        load_table<FZ, 128>(tab, k.tables, tid);
        Ahead<FZ> h;
        h.ask((Bytes) k.z, tile, ZV / 32, N, lane);
        table_barrier();
        Sum y[T];
        tile_rows<FZ, T, Q81>((Bytes) k.z, tile, ZV / 32, N, x, tab, h, y, Nothing{});
#pragma unroll
        for (int t = 0; t < T; ++t) ((float TR_GLOBAL*) a.z)[(size_t) t * ZV + 32 * tile + lane] = k.base_z * y[t].value();
        finished();
        if (tid == 0) atomicAdd(k.s->need + head, 1u);
    } else if (block < STATE0) {                               // ---- a head of q (0 .. 15), k (16 .. 31) or v (32 .. 79)
        Q81::Row x[T];
#pragma unroll
        for (int t = 0; t < T; ++t) x[t] = (CI) a.xq + (size_t) t * Q81::ROW(N);
        const int i = block - QKV0, tile = 4 * i + wave, c = 128 * i + tid;
        load_table<FQ, 128>(tab, k.tables, tid);
        Ahead<FQ> h;
        h.ask((Bytes) k.qkv, tile, C / 32, N, lane);
        table_barrier();
        Sum s[T];
        tile_rows<FQ, T, Q81>((Bytes) k.qkv, tile, C / 32, N, x, tab, h, s, Nothing{});
        const U4 cw = *(const U4 TR_GLOBAL*) (a.conv + 4 * c);
        unsigned past[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) past[j] = ((const unsigned TR_GLOBAL*) a.hist)[3 * c + j];
        float v[T + 3], y[T];
#pragma unroll
        for (int j = 0; j < 3; ++j) v[j] = __uint_as_float(past[j]);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            v[3 + t] = k.base_qkv * s[t].value();
            ((float TR_GLOBAL*) a.qkv)[(size_t) t * C + c] = v[3 + t];
            const float f = v[t] * __uint_as_float(cw[0]) + v[t + 1] * __uint_as_float(cw[1]) + v[t + 2] * __uint_as_float(cw[2]) + v[t + 3] * __uint_as_float(cw[3]);
            y[t] = f / (1.0f + __expf(-f));
        }
        if (i < 2 * HK) {
#pragma unroll
            for (int t = 0; t < T; ++t) { const float q = wave_sum(y[t] * y[t]); if (lane == 0) sums[t][wave] = q; }
            __syncthreads();
#pragma unroll
            for (int t = 0; t < T; ++t) y[t] *= rsqrtf(sums[t][0] + sums[t][1] + sums[t][2] + sums[t][3] + a.eps);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) ((float TR_GLOBAL*) a.h)[(size_t) t * C + c] = y[t];
        finished();
        if (i >= 2 * HK) { if (tid == 0) atomicAdd(k.s->need + i - 2 * HK, 1u); }
        else if (tid < HV / HK) atomicAdd(k.s->need + i % HK + HK * tid, 1u);                // three value heads share a q and a k
    } else if (block < OUT0) {                                 // ---- the recurrence
        const int head = block - STATE0;
        window_head<T, true>(head, tid, sums, a.state, a.h, C, a.gate, a.beta, a.z, a.gamma, a.eps, HK, HV, a.ctl, a.bank0, a.bank1,
            [&] {
                wait_for(k.s->need + head, INPUTS, tid);
                if (tid == 0) k.s->need[head] = 0;
                __syncthreads();
                __threadfence();
                MIX_STAMP(1);
            },
            [&](int t, float v) { store_image((int*) a.y + t * Y_ROW + Y_HEAD * head + 9 * wave, v, lane); });
        finished();
        if (tid == 0) __hip_atomic_store(k.s->done + head, now, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {                                                   // ---- the output matrix
        const int tile = 4 * (block - OUT0) + wave;
        load_table<FO, 128>(tab, k.tables, tid);
        Ahead<FO> h;
        h.ask((Bytes) k.out, tile, N / 32, ZV, lane);
        table_barrier();
        HeadQ8::Row y[T];
#pragma unroll
        for (int t = 0; t < T; ++t) y[t] = (CI) a.y + (size_t) t * Y_ROW;
        int safe = 0;                                          // the heads 0 .. safe - 1 are done
        Sum s[T];
        tile_rows<FO, T, HeadQ8>((Bytes) k.out, tile, N / 32, ZV, y, tab, h, s, Nothing{}, [&](int c) {
            while (c >= safe) {
                const unsigned f = __hip_atomic_load(k.s->done + lane, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                const unsigned g = HV > 32 && lane < HV - 32 ? __hip_atomic_load(k.s->done + 32 + lane, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) : 0u;
                const unsigned first = __ballot_sync(0xffffffffu, f == now), rest = __ballot_sync(0xffffffffu, g == now);
                safe = ~first ? __builtin_ctz(~first) : 32 + __builtin_ctz(~rest | 1u << (HV - 32));
                if (c >= safe) __builtin_amdgcn_s_sleep(1);
            }
            __threadfence();
            __builtin_amdgcn_s_dcache_inv();
            if (c == 0) MIX_STAMP(1);
            if (c == HV - 1) MIX_STAMP(3);
#pragma unroll
            for (int t = 0; t < T; ++t) asm volatile("" : "+s"(y[t]));
        });
#pragma unroll
        for (int t = 0; t < T; ++t) ((float TR_GLOBAL*) a.out)[(size_t) t * N + 32 * tile + lane] = k.base_out * s[t].value();
        __syncthreads();
        if (tid == 0 && atomicAdd(&k.s->passed, 1u) == OUT - 1) { k.s->passed = 0; k.s->epoch = now; }      // nobody looks at `done` any more
    }
    MIX_STAMP(2);
}

static_assert(sizeof(Sync) <= 512);

// the triples of formats (q/k/v, z, output) that are compiled in
#define TRIPLES(CASE) CASE(6, 5, 7) CASE(5, 28, 6)

}  // namespace mixer
}  // namespace trellis780m

namespace strata::kernels {
namespace X = trellis780m::mixer;

static bool find(const void* qkv, const void* z, const void* out, TrellisMatrix (&m)[3]) {
    return trellis_dense_find(qkv, X::N, X::C, m[0]) && trellis_dense_find(z, X::N, X::ZV, m[1]) && trellis_dense_find(out, X::ZV, X::N, m[2]);
}

bool gdn_mixer_780m_ready(int rows, const void* qkv, const void* z, const void* out) {
    // Measured gfx1103 policy: q4_lite's 5/6-row fused variants lose to the separate launches.
    if (rows < 1 || rows > 8 || (X::HV == 32 && (rows == 5 || rows == 6))) return false;
    TrellisMatrix m[3];
    if (!find(qkv, z, out, m)) return false;
#define CASE(Q, Z, O) if (m[0].f == Q && m[1].f == Z && m[2].f == O) return true;
    TRIPLES(CASE)
#undef CASE
    return false;
}

void gdn_mixer_780m_prepare() { trellis_prepare(); }

#ifdef Q4MIX_TIMELINE
void gdn_mixer_780m_timeline() {
    int clock_khz = 0;
    if (hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeWallClockRate, 0) != hipSuccess) throw std::runtime_error("timeline clock");
    std::printf("TIMELINE clock_khz=%d columns=block,start,first_ready,end,last_ready\n", clock_khz);
    unsigned long long ticks[X::BLOCKS][4];
    if (cudaMemcpyFromSymbol(ticks, X::timeline, sizeof(ticks)) != cudaSuccess) throw std::runtime_error("timeline download");
    for (int b = 0; b < X::BLOCKS; ++b)
        std::printf("TIMELINE %d %llu %llu %llu %llu\n", b, ticks[b][0], ticks[b][1], ticks[b][2], ticks[b][3]);
}
#endif

void gdn_mixer_780m(int rows, const GdnMixer780& a, const void* qkv, const void* z, const void* out, unsigned* sync, void* stream) {
    TrellisMatrix m[3];
    if (!sync || (reinterpret_cast<uintptr_t>(sync) & 127u) || !a.y || (reinterpret_cast<uintptr_t>(a.y) & 127u)) throw std::invalid_argument("gdn_mixer_780m: aligned workspace required");
    if (rows < 1 || rows > 8 || !find(qkv, z, out, m)) throw std::invalid_argument("gdn_mixer_780m: these matrices are not ready");
    const X::Args k{a, (const uint8_t*) m[0].tiles, (const uint8_t*) m[1].tiles, (const uint8_t*) m[2].tiles, trellis780m::trellis_tables(), m[0].base, m[1].base, m[2].base, (X::Sync*) sync};
    const auto st = (cudaStream_t) stream;
#define ROWS(Q, Z, O, T) case T: X::gdn_mixer<Q, Z, O, T><<<X::BLOCKS, 128, 0, st>>>(k); return;
#define CASE(Q, Z, O) if (m[0].f == Q && m[1].f == Z && m[2].f == O) switch (rows) { ROWS(Q, Z, O, 1) ROWS(Q, Z, O, 2) ROWS(Q, Z, O, 3) ROWS(Q, Z, O, 4) ROWS(Q, Z, O, 5) ROWS(Q, Z, O, 6) ROWS(Q, Z, O, 7) ROWS(Q, Z, O, 8) }
    TRIPLES(CASE)
#undef CASE
#undef ROWS
    throw std::invalid_argument("gdn_mixer_780m: formats that are not compiled in");
}

}  // namespace strata::kernels
