// The hyper-connection read of a decode window in one launch on the Radeon 780M (gfx1103), with fewer hidden values than the model has (the others say nothing new: quant/fn/encode_hc.py of the parent repository) and both
// matrices in the trellis code.
//
// For every row: R_c += bo 2 sigmoid(inj_prev_c / 4) for the four streams c, rs_c = 1 / rms(R_c), x_c = R_c norm_c rs_c, h = silu(D x / 4), inject_out = I x, mixed = 1/4 sum over c of x_c sigmoid(U_c h), also as q8_1 blocks.
// Work-groups of 16 waves, in the order in which they start:
//   WRITE (4; 8 at q4/8 rows) one stream (or half-stream) each: the new R, its norm, the int8 image of R norm, the stream's part of inject_out
//   DOWN  (hidden / 32)    32 hidden values: every wave has 640 of the 10240 inputs, all of one stream
//   UP    (20)             4 x 32 outputs: every wave has 32 of them for one stream
// Each kind asks for its first weights, then waits for the one before it (a launch's work-groups start in order, so whoever is waited for is running): the memory is busy while the chain of dependent steps goes on.
#include "strata/kernels/hc_780m.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/trellis_780m.hpp"
#include "strata/quant/trellis.hpp"
#include "trellis_core.cuh"
#include "shape.hpp"

#include <atomic>
#include <cmath>
#include <stdexcept>

namespace trellis780m {
namespace hc {

static std::atomic<bool> ready{false};
using CI = const int TR_CONST*;
using strata::kernels::q8_1_ds;
using strata::kernels::q8_1_finite;
using strata::kernels::q8_1_quant;
using namespace strata::kernels::shape780m;
constexpr int S = HC, W = 16, NT = 32 * W;
constexpr int WRITE = S, UP = N / 128;
constexpr int BLOCKS = N / 32 / W;                             // of 32 values that a wave of WRITE has
constexpr int PART = D / 128 / W;                              // chunks of 128 inputs that a wave of DOWN has
constexpr int X_ROW = D / 32 * 9;                  // dwords of a row's int8 images (a float and 32 int8 each) of R norm and of the hidden values: whole cache lines

struct Args {
    float* R;
    const float *bo, *inj_prev, *norm;
    const uint16_t* inject;
    const uint8_t *down, *up, *tables;
    float base_d, base_u, eps;
    int hidden;
    float *lo, *rs, *inject_out, *mixed;
    uint8_t* mixed_q8;
    int *xq, *lq;                                              // scratch: the two images
    float* injp;                                               // scratch: inject's parts, rows x streams x 4
    unsigned* count;                                           // [0] WRITE, [1] DOWN, [5..8] WRITE halves; initialized in this launch's scratch
#ifdef Q4HC_TRACE
    unsigned long long* trace = nullptr;
#endif
};
__device__ __forceinline__ void trace(const Args& a, int phase) {
#ifdef Q4HC_TRACE
    if (a.trace && threadIdx.x == 0) a.trace[3 * blockIdx.x + phase] = __builtin_amdgcn_s_sendmsg_rtnl(0x83);
#endif
}
struct Q81Out { half2 ds; signed char q[32]; };

__device__ __forceinline__ float sigmoid(float v) { return __builtin_amdgcn_rcpf(1.0f + __expf(-v)); }

// SAFE=false is retained only for the benchmark's before/after bit comparison.
template <int FD, int FU, int T, bool SAFE, bool SIGNAL = false>
__device__ __forceinline__ void hc_body(const Args a) {
    constexpr bool SPLIT = N == 2048 && T == 8;
    constexpr int J = W / S, WRITE = (SPLIT ? 2 : 1) * S, BLOCKS = N / 32 / ((SPLIT ? 2 : 1) * W);
    __shared__ alignas(16) unsigned char tab[Fmt<FD>::TAB > Fmt<FU>::TAB ? Fmt<FD>::TAB : Fmt<FU>::TAB];
    __shared__ float ls[W][T][32];
    __shared__ int last_write; // the second WRITE half publishes the combined reduction
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), tiles = a.hidden / 32, block = blockIdx.x;
    const unsigned lane = tid & 31;
    trace(a, 0);

    if (block < WRITE) {
        const int c = SPLIT ? block >> 1 : block, half = SPLIT ? block & 1 : 0;
        if constexpr (SAFE) __threadfence();                 // inj_prev may share a cache line with a different output
        float gate[T], ss[T], in[T][4];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            gate[t] = 2.0f * sigmoid(0.25f * (SAFE ? __builtin_nontemporal_load((const float TR_GLOBAL*) (a.inj_prev + t * S + c)) : ((const float TR_CONST*) a.inj_prev)[t * S + c]));
            ss[t] = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) in[t][q] = 0;
        }
        constexpr int STEP = T <= 3 ? BLOCKS : T <= 5 ? 3 : 2;  // blocks whose loads are on their way together: as many as there are registers for
#pragma unroll
        for (int j0 = 0; j0 < BLOCKS; j0 += STEP) {
            float r[STEP][T], b[STEP][T], n[STEP], w[STEP][4];
#pragma unroll
            for (int i = 0; i < STEP; ++i) {
                if (j0 + i >= BLOCKS) continue;
                const int at = 32 * (BLOCKS * (W * half + wave) + j0 + i), col = c * N + at;
                n[i] = ((const float TR_GLOBAL*) (a.norm + col))[lane];
#pragma unroll
                for (int t = 0; t < T; ++t) { r[i][t] = ((const float TR_GLOBAL*) (a.R + t * D + col))[lane]; b[i][t] = ((const float TR_GLOBAL*) (a.bo + t * N + at))[lane]; }
                if (a.inject)
#pragma unroll
                    for (int q = 0; q < 4; ++q) w[i][q] = __uint_as_float((unsigned) ((const uint16_t TR_GLOBAL*) (a.inject + q * D + col))[lane] << 16);
            }
#pragma unroll
            for (int i = 0; i < STEP; ++i) {
                if (j0 + i >= BLOCKS) continue;
                const int nb = BLOCKS * (W * half + wave) + j0 + i, col = c * N + 32 * nb;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float v = fmaf(b[i][t], gate[t], r[i][t]), x = v * n[i];
                    ((float TR_GLOBAL*) (a.R + t * D + col))[lane] = v;
                    ss[t] = fmaf(v, v, ss[t]);
                    store_image(a.xq + t * X_ROW + 9 * (c * (N / 32) + nb), x, lane);
                    if (a.inject)
#pragma unroll
                        for (int q = 0; q < 4; ++q) in[t][q] = fmaf(w[i][q], x, in[t][q]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float s = wave_sum(ss[t]);
            if (lane == 0) ls[wave][t][0] = s;
#pragma unroll
            for (int q = 0; q < 4; ++q) { const float v = wave_sum(in[t][q]); if (lane == 0) ls[wave][t][1 + q] = v; }
        }
        __syncthreads();
        if (tid < T) {
            const int t = tid;
            float s[5];
#pragma unroll
            for (int q = 0; q < 5; ++q) {
                s[q] = ls[0][t][q];
#pragma unroll
                for (int w = 1; w < W; ++w) s[q] += ls[w][t][q];
            }
            if constexpr (SPLIT) {
#pragma unroll
                for (int q = 0; q < 5; ++q) a.injp[T * S * 4 + (block * T + t) * 5 + q] = s[q];
            } else {
                const float rs = rsqrtf(s[0] * (1.0f / N) + a.eps);
                a.rs[t * S + c] = rs;
                if (a.inject)
#pragma unroll
                    for (int q = 0; q < 4; ++q) a.injp[(t * S + c) * 4 + q] = rs * s[1 + q];
            }
        }
        finished();
        if constexpr (SPLIT) {
            if (tid == 0) last_write = atomicAdd(a.count + 5 + c, 1u) == 1;
            __syncthreads();
            if (last_write) {
                __threadfence();
                if (tid < T) {
                    const int t = tid;
                    const float TR_GLOBAL* p = (const float TR_GLOBAL*)a.injp + T * S * 4 + (2 * c * T + t) * 5;
                    float s[5];
#pragma unroll
                    for (int q = 0; q < 5; ++q) s[q] = __builtin_nontemporal_load(p + q) + __builtin_nontemporal_load(p + T * 5 + q);
                    const float rs = rsqrtf(s[0] * (1.0f / N) + a.eps);
                    a.rs[t * S + c] = rs;
                    if (a.inject)
#pragma unroll
                        for (int q = 0; q < 4; ++q) a.injp[(t * S + c) * 4 + q] = rs * s[q + 1];
                }
                finished();
                if (tid == 0) atomicAdd(a.count, 1u);
            }
        } else if (tid == 0) atomicAdd(a.count, 1u);
    } else if (block < WRITE + tiles) {
        constexpr int DW = Fmt<FD>::D;
        const int tile = block - WRITE, c0 = PART * wave, chunks = chunks_of(D);
        load_table<FD, NT>(tab, a.tables, tid);
        const Bytes w = (Bytes) a.down, first = w + codes_region(D, tiles) + (size_t) tile * chunk_bytes<FD>();
        const size_t step = (size_t) tiles * chunk_bytes<FD>();
        unsigned prev = 0;
        if (c0 > 0) prev = last_dword<FD>(first + (c0 - 1) * step, lane);
        Chunk<FD> ahead;
        ahead.load(first + c0 * step, lane);
        const unsigned codes[2] = {codes_of(w, c0 / 4, tile, tiles, chunks, lane), codes_of(w, c0 / 4 + 1, tile, tiles, chunks, lane)};
        wait_for(a.count, S, tid);
        table_barrier();
        if constexpr (SAFE) __threadfence();
        trace(a, 1);
        const int* xq = a.xq;
        const float* rs = a.rs;
        asm volatile("" : "+s"(xq), "+s"(rs));                 // scalar loads, constant memory for the compiler: none of them may start above
        F32Q8::Row x[T];
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) { x[t] = (CI) xq + (size_t) t * X_ROW; acc[t] = 0; }
#pragma clang loop unroll(disable)
        for (int q = 0; q < PART; ++q) {
            unsigned d[DW + 1];
            d[0] = prev;
#pragma unroll
            for (int i = 0; i < DW; ++i) d[1 + i] = ahead.v[i];
            if (q + 1 < PART) ahead.load(first + (c0 + q + 1) * step, lane);
            const int c = c0 + q;
            float f[T];
            chunk_rows<FD, T, F32Q8>(d, x, 4 * c, false, tab, f);
            const float scale = __builtin_amdgcn_exp2f((float) ((codes[c / 4 - c0 / 4] >> (8 * (c & 3))) & 255u) * 0.03125f);
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] = fmaf(scale, f[t], acc[t]);
            prev = d[DW];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) ls[wave][t][lane] = acc[t];
        __syncthreads();
        if (wave < T) {
            float v = 0;
#pragma unroll
            for (int c = 0; c < S; ++c) {
                float s = ls[(W / S) * c][wave][lane];
#pragma unroll
                for (int i = 1; i < W / S; ++i) s += ls[(W / S) * c + i][wave][lane];
                v = fmaf((SAFE ? __builtin_nontemporal_load((const float TR_GLOBAL*) (rs + wave * S + c)) : ((const float TR_CONST*) rs)[wave * S + c]), s, v);
            }
            v *= 0.25f * a.base_d;
            const float h = v * sigmoid(v);
            if (a.lo) ((float TR_GLOBAL*) (a.lo + wave * LR + 32 * tile))[lane] = h;
            store_image(a.lq + wave * L_ROW + 9 * tile, h, lane);
        }
        finished();
        if (tid == 0) atomicAdd(a.count + 1, 1u);
    } else {
        const int b = block - WRITE - tiles, j = wave >> 2, c = wave & 3, tile = c * (N / 32) + J * b + j;
        load_table<FU, NT>(tab, a.tables, tid);
        Ahead<FU> h;
        h.ask((Bytes) a.up, tile, D / 32, a.hidden, lane);
        const float n = ((const float TR_GLOBAL*) (a.norm + 32 * tile))[lane];
        wait_for(a.count + 1, (unsigned) tiles, tid);
        table_barrier();
        __threadfence();                                       // the new R, not what the caches have of the old one
        trace(a, 1);
        const int* lq = a.lq;
        const float* rs = a.rs;
        asm volatile("" : "+s"(lq), "+s"(rs));
        float r[T];
        F32Q8::Row x[T];
#pragma unroll
        for (int t = 0; t < T; ++t) { r[t] = ((const float TR_GLOBAL*) (a.R + t * D + 32 * tile))[lane]; x[t] = (CI) lq + (size_t) t * L_ROW; }
        Sum y[T];
        tile_rows<FU, T, F32Q8>((Bytes) a.up, tile, D / 32, a.hidden, x, tab, h, y, Nothing{});
#pragma unroll
        for (int t = 0; t < T; ++t) ls[wave][t][lane] = r[t] * n * (SAFE ? __builtin_nontemporal_load((const float TR_GLOBAL*) (rs + t * S + c)) : ((const float TR_CONST*) rs)[t * S + c]) * sigmoid(a.base_u * y[t].value());
        __syncthreads();
#pragma unroll
        for (int i = 0; i < (T + 3) / 4; ++i) {                // this wave: the 32 outputs j of the rows c and c + 4
            const int t = c + 4 * i;
            if (t >= T) continue;
            const float v = (ls[4 * j][t][lane] + ls[4 * j + 1][t][lane] + ls[4 * j + 2][t][lane] + ls[4 * j + 3][t][lane]) * 0.25f;
            ((float TR_GLOBAL*) (a.mixed + t * N + 32 * (J * b + j)))[lane] = v;
            if (a.mixed_q8 == nullptr) continue;
            const float amax = wave_max(fabsf(v)), sum = wave_sum(v), d = q8_1_finite(amax / 127.0f);
            Q81Out* const to = (Q81Out*) a.mixed_q8 + t * (N / 32) + J * b + j;
            to->q[lane] = (signed char) q8_1_quant(v, d, amax);
            if (lane == 0) to->ds = q8_1_ds(d, sum);
        }
        if (b == 0 && a.inject && tid < T * S) {
            const int t = tid / S, q = tid % S;
            float v = 0;
#pragma unroll
            for (int i = 0; i < S; ++i) v += a.injp[(t * S + i) * 4 + q];
            a.inject_out[tid] = v;
        }
    }
    trace(a, 2);
    if constexpr (SIGNAL) {
        if (block >= WRITE + tiles) {
            finished();
            if (tid == 0) atomicAdd(a.count + 2, 1u);
        }
    }
}

template <int FD, int FU, int T, bool SAFE>
__global__ void __launch_bounds__(NT) hc_read(const Args a) {
    hc_body<FD, FU, T, SAFE>(a);
}

#ifndef HC_DEVICE_ONLY
template <int FD, int FU, bool SAFE = true>
static void launch(const Args& a, int rows, cudaStream_t st) {
    const int blocks = (N == 2048 && rows == 8 ? 2 : 1) * WRITE + a.hidden / 32 + UP;
    switch (rows) {
#define CASE(T) case T: hc_read<FD, FU, T, SAFE><<<blocks, NT, 0, st>>>(a); break;
        CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
    }
}
#endif

}  // namespace hc
}  // namespace trellis780m

#ifndef HC_DEVICE_ONLY
namespace strata::kernels {
namespace H = trellis780m::hc;

bool hc_trellis_takes(const HcTrellis& m) {
    if (m.down == nullptr || m.up == nullptr || m.hidden < 64 || m.hidden > H::LR || m.hidden % 64 != 0 || !((m.fd == 6 && (m.fu == 7 || m.fu == 8)) || (m.fd == 5 && m.fu == 6) || (m.fd == 8 && m.fu == 8)) || !std::isfinite(m.base_d) || !std::isfinite(m.base_u) || m.base_d <= 0 || m.base_u <= 0) return false;
    trellis_prepare();
    H::ready.store(true, std::memory_order_release);
    return true;
}

H::Args hc_trellis_args(const FusedGrArgs& a, int rows, float* scratch, const HcTrellis& m) {
    if (!H::ready.load(std::memory_order_acquire)) throw std::runtime_error("hc_trellis: call hc_trellis_takes before recording");
    if (rows < 1 || rows > 8) throw std::invalid_argument("hc_trellis: rows must be 1..8");
    if (!m.down || !m.up || m.hidden < 64 || m.hidden > H::LR || m.hidden % 64 || !((m.fd == 6 && (m.fu == 7 || m.fu == 8)) || (m.fd == 5 && m.fu == 6) || (m.fd == 8 && m.fu == 8)) || !std::isfinite(m.base_d) || !std::isfinite(m.base_u) || m.base_d <= 0 || m.base_u <= 0)
        throw std::invalid_argument("hc_trellis: unsupported matrix");
    if (!scratch || !a.R_out || !a.bo_prev || !a.inj_prev || !a.w_norm || !a.rs || !a.mixed || (a.w_inject && !a.inject_out))
        throw std::invalid_argument("hc_trellis: null required argument");
    const uintptr_t begin = reinterpret_cast<uintptr_t>(scratch);
    if ((begin & 127u) != 0) throw std::runtime_error("hc_trellis: scratch must be 128-byte aligned");
    // Scalar xq/lq reads must not fetch a line shared with any other argument;
    // the inject partials following them must also not overlap an output.
    // q4/8-row WRITE stores two sets of five partials per stream after inject parts.
    const uintptr_t counter_at = (begin + (size_t) rows * (H::X_ROW + H::L_ROW + 16 + (H::N == 2048 && rows == 8 ? 40 : 0)) * sizeof(int) + 127) & ~(uintptr_t)127;
    const uintptr_t end = counter_at + 128;
    const auto separate = [&](const void* p, size_t bytes) {
        if (!p) return;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(p) & ~(uintptr_t)127;
        const uintptr_t hi = (reinterpret_cast<uintptr_t>(p) + bytes + 127) & ~(uintptr_t)127;
        if (lo < end && begin < hi) throw std::runtime_error("hc_trellis: scratch shares a cache line with another argument");
    };
    separate(m.down, strata::quant::trellis::matrix_bytes(H::D, m.hidden, m.fd));
    separate(m.up, strata::quant::trellis::matrix_bytes(m.hidden, H::D, m.fu));
    separate(a.w_norm, H::D * sizeof(float));
    separate(a.w_inject, H::S * H::D * sizeof(uint16_t));
    separate(a.R_out, (size_t) rows * H::D * sizeof(float));
    separate(a.bo_prev, (size_t) rows * H::N * sizeof(float));
    separate(a.inj_prev, (size_t) rows * H::S * sizeof(float));
    separate(a.lo, (size_t) rows * H::LR * sizeof(float));
    separate(a.rs, (size_t) rows * H::S * sizeof(float));
    separate(a.inject_out, (size_t) rows * H::S * sizeof(float));
    separate(a.mixed, (size_t) rows * H::N * sizeof(float));
    separate(a.q8_mixed, (size_t) rows * H::N / 32 * 36);
    auto* const s = (int*) scratch;                            // counters are in this launch's scratch, not process-global
    auto* const count = (unsigned*) counter_at;
    const H::Args k{a.R_out, a.bo_prev, a.inj_prev, a.w_norm, a.w_inject, (const uint8_t*) m.down, (const uint8_t*) m.up, trellis780m::trellis_tables(), m.base_d, m.base_u, a.eps, m.hidden,
                    a.lo, a.rs, a.inject_out, a.mixed, (uint8_t*) a.q8_mixed, s, s + rows * H::X_ROW, (float*) (s + rows * (H::X_ROW + H::L_ROW)), count};
    return k;
}

void hc_trellis_read(const FusedGrArgs& a, int rows, float* scratch, void* stream, const HcTrellis& m) {
    const H::Args k = hc_trellis_args(a, rows, scratch, m);
    if (cudaMemsetAsync(k.count, 0, (H::N == 2048 && rows == 8 ? 9 : 2) * sizeof(unsigned), (cudaStream_t) stream) != cudaSuccess)
        throw std::runtime_error("hc_trellis: cannot initialize counters");
    if (m.fd == 5) H::launch<5, 6>(k, rows, (cudaStream_t) stream);
    else if (m.fu == 7) H::launch<6, 7>(k, rows, (cudaStream_t) stream);
    else if (m.fd == 6) H::launch<6, 8>(k, rows, (cudaStream_t) stream);
    else H::launch<8, 8>(k, rows, (cudaStream_t) stream);
}

}  // namespace strata::kernels
#endif

namespace strata::kernels {
trellis780m::hc::Args hc_trellis_args(const FusedGrArgs&, int, float*, const HcTrellis&);
}
