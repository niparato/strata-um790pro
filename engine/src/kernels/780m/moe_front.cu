// The MoE half of a decode window in front of its routed experts, in one launch on the Radeon 780M (gfx1103):
//   the router (the model's BF16 rounded to Q8_0 at loading time), its ten experts a row and the window's plan (which expert for which rows, as resident_plan makes it),
//   and the whole shared expert in the trellis code, with its sigmoid gate.
// Neither chain needs the other, so each one keeps the memory busy while the other one waits. The work-groups of the shared expert's `down` are the last of the launch and wait for those of gate, up and the gate row:
// a launch's work-groups start in order, so whoever is waited for is running; all 24 have room on the chip together.
#include "strata/kernels/dense56_780m.hpp"
#include "strata/kernels/moe_780m.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/trellis_780m.hpp"
#include "strata/quant/fp16.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

using strata::kernels::q8_1_ds;
using strata::kernels::q8_1_finite;
using strata::kernels::q8_1_quant;
#define V_LS
#include "shx_core.cuh"
#include "trellis_core.cuh"
#include "shape.hpp"
#ifndef FRONT_DEVICE_ONLY
#define HC_DEVICE_ONLY
#include "hc_trellis.cu"
#undef HC_DEVICE_ONLY
#include "hc_moe_front.hpp"
#endif

namespace trellis780m {
namespace front {

using trellis780m::Ahead;
using trellis780m::Bytes;
using trellis780m::F32Q8;
using trellis780m::Fmt;
using trellis780m::Nothing;
using trellis780m::Sum;
using trellis780m::load_table;
using trellis780m::table_barrier;
using trellis780m::tile_rows;
using strata::kernels::MoeFront780;

using namespace strata::kernels::shape780m;
constexpr int COLS = ROUTER_COLS, CHUNKS = N / COLS;                   // a wave of the router has 640 columns of 32 rows
// work-groups of eight waves, in the order in which they start
constexpr int GU_BLOCKS = FF / 128;                                   // four tiles of gate and the same four of up
constexpr int AUX = GU_BLOCKS;                                 // one: the gate row
constexpr int ROUTER = AUX + 1, ROUTER_BLOCKS = NE / 64;       // two tiles of rows in four pieces each
constexpr int DOWN = ROUTER + ROUTER_BLOCKS, DOWN_BLOCKS = N / 32 / 8, BLOCKS = DOWN + DOWN_BLOCKS;
constexpr unsigned READY = GU_BLOCKS + 1;                      // what `down` waits for
constexpr int H_DW = F32Q8::ROW(FF);

struct Args {
    MoeFront780 a;
    const uint8_t *router, *gate, *up, *down, *tables;
    float base_g, base_u, base_d;
    unsigned* count;                                           // router and shared expert completions
    const unsigned* input_count = nullptr;
    unsigned input_ready = 0;
    float router_base = 0;                                     // zero: Q8_0; positive: trellis F8
};

template<bool WAIT> __device__ __forceinline__ void input_ready(const Args& k, int tid) {
    if constexpr (WAIT) {
        if (tid == 0) while (__hip_atomic_load(k.input_count, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < k.input_ready) __builtin_amdgcn_s_sleep(1);
        __syncthreads();
        __threadfence();
        __builtin_amdgcn_s_dcache_inv();
    }
}

// Everything this work-group wrote is visible to who sees the counter; returns what the counter was before (in lane 0)
__device__ __forceinline__ unsigned done(unsigned* counter, int tid) {
    __threadfence();
    __syncthreads();
    return tid == 0 ? atomicAdd(counter, 1u) : 0u;
}

// The window's plan from the chosen experts (ids[row * 10 + rank]) as resident_plan lays it out: the experts in the order in which they are met first, an expert's entries in the order of the rows
__device__ __forceinline__ void make_plan(const MoeFront780& a, int n, int tid, const int32_t* ids, int32_t* lead, int& missing) {
    if (tid == 0) missing = 0;
    __syncthreads();
    int e = 0, first = tid, rank = 0, same = 0, slot = 0;
    if (tid < n) {
        e = ids[tid];
        slot = ((const int32_t TR_GLOBAL*) a.resident)[e];
        for (int j = 0; j < n; ++j) {
            const bool eq = ids[j] == e;
            if (eq && j < first) first = j;
            rank += eq && j < tid;
            same += eq;
        }
        lead[tid] = first == tid ? same << 16 | 1 : 0;         // entries and one expert
        if (slot < 0) missing = 1;
    }
    __syncthreads();
    int32_t TR_GLOBAL* const counts = (int32_t TR_GLOBAL*) a.plan;
    if (missing) {                                             // the experts are all resident in this mode: nothing runs, and the host hears of it
        if (tid == 0) {
            counts[0] = counts[1] = counts[2] = 0;
            if (a.plan_err != nullptr) { *a.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int32_t TR_GLOBAL *const start = counts + 4, *const dst = start + a.capx + 1, *const tok = dst + a.capx;
    const long long ptr_off = ((4 + (a.capx + 1) + 2 * a.capx) + 1) & ~1ll;
    auto* const ptr = (unsigned long long TR_GLOBAL*) (counts + ptr_off);
    int before = 0;
    if (tid < n) {
        for (int j = 0; j < first; ++j) before += lead[j];
        if (first == tid) {
            ptr[before & 0xffff] = (unsigned long long) (a.cache_base + (a.slot_off ? (size_t) a.slot_off[slot] : (size_t) slot * (size_t) a.blob));
            start[before & 0xffff] = before >> 16;
        }
        dst[(before >> 16) + rank] = tid;
        tok[(before >> 16) + rank] = tid / K;
        if (a.counters != nullptr) a.counters[tid] = 0;
    }
    if (tid == n) {
        for (int j = 0; j < n; ++j) before += lead[j];
        start[before & 0xffff] = n;
        counts[ptr_off + 4 * a.capx] = n;                      // start2: the second list of experts is empty
        counts[0] = before & 0xffff; counts[1] = n; counts[2] = 0;
    }
}

template <int F, int T, bool WAIT = false, int RF = 0, int NT = 256>
__device__ __forceinline__ void moe_front_body(const Args k, int block) {
    __shared__ alignas(16) unsigned char tab[Fmt<F>::TAB];
    __shared__ float part[T][2][CHUNKS][32];
    __shared__ int32_t ids[T * K], lead[T * K];
    __shared__ int last, missing;
    MoeFront780 a = k.a;
    const int tid = threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid >> 5);

    if (block < GU_BLOCKS) {                                   // ---- the shared expert's gate and up, SwiGLU, its int8 image
        const int up = wave >> 2, tile = 4 * block + (wave & 3);
        const Bytes m = (Bytes) (up ? k.up : k.gate);
        load_table<F, NT>(tab, k.tables, tid);
        Ahead<F> h;
        if (wave < 8) h.ask(m, tile, FF / 32, N, lane);
        input_ready<WAIT>(k, tid);
        asm volatile("" : "+s"(a.xq));
        table_barrier();
        trellis780m::Q81::Row x[T];
#pragma unroll
        for (int t = 0; t < T; ++t) x[t] = (const int TR_CONST*) a.xq + (size_t) trellis780m::Q81::ROW(N) * t;
        Sum s[T];
        if (wave < 8) tile_rows<F, T, trellis780m::Q81>(m, tile, FF / 32, N, x, tab, h, s, Nothing{});
        if (up && wave < 8)
#pragma unroll
            for (int t = 0; t < T; ++t) part[t][0][wave & 3][lane] = k.base_u * s[t].value();
        __syncthreads();
        if (!up)
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float gate = k.base_g * s[t].value(), xi = (gate / (1.0f + __expf(-gate))) * part[t][0][wave][lane];
                const float amax = trellis780m::wave_max(fabsf(xi)), d = q8_1_finite(amax / 127.0f);
                const int q = q8_1_quant(xi, d, amax);
                int TR_GLOBAL* const to = (int TR_GLOBAL*) a.hidden + (size_t) t * H_DW + 9 * tile;
                ((signed char TR_GLOBAL*) (to + 1))[lane] = (signed char) q;
                if (lane == 0) to[0] = __float_as_int(d);
            }
        (void) done(k.count + 1, tid);
    } else if (block == AUX) {                                 // ---- the gate row
        input_ready<WAIT>(k, tid);
        float s[T];
#pragma unroll
        for (int t = 0; t < T; ++t) s[t] = 0;
#pragma unroll
        for (int i = 0; i < N / 256; ++i) if (tid < 256) {
            const float w = __uint_as_float((unsigned) ((const uint16_t TR_GLOBAL*) a.gate_inp)[256 * i + tid] << 16);
#pragma unroll
            for (int t = 0; t < T; ++t) s[t] = fmaf(w, ((const float TR_GLOBAL*) a.x)[t * N + 256 * i + tid], s[t]);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) { const float v = hcx::wave_sum(s[t]); if (lane == 0) part[t][0][0][wave] = v; }
        __syncthreads();
        if (tid < T) {
            float v = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) v += part[tid][0][0][w];
            a.g[tid] = v;
        }
        (void) done(k.count + 1, tid);
    } else if (block < DOWN) {                                 // ---- the router; the work-group that ends last chooses the experts
        const int b = block - ROUTER, i = wave >> 2, chunk = wave & 3;
        if constexpr (RF == 8) {
            load_table<8,NT>(tab,k.tables,tid);
            Ahead<8> h;
            if (wave < 2) h.ask((Bytes)k.router,2*b+wave,NE/32,N,lane);
            input_ready<WAIT>(k,tid);
            asm volatile("" : "+s"(a.xq));
            table_barrier();
            if (wave < 2) {
                trellis780m::Q81::Row x[T];
#pragma unroll
                for (int t=0;t<T;++t) x[t]=(const int TR_CONST*)a.xq+(size_t)trellis780m::Q81::ROW(N)*t;
                Sum s[T];
                tile_rows<8,T,trellis780m::Q81>((Bytes)k.router,2*b+wave,NE/32,N,x,tab,h,s,Nothing{});
#pragma unroll
                for (int t=0;t<T;++t) a.logits[t*NE+64*b+32*wave+lane]=k.router_base*s[t].value();
            }
        } else {
            input_ready<WAIT>(k, tid);
            asm volatile("" : "+s"(a.xq));
            float acc[T];
            if (wave < 8) hcx::dot_wave<T, COLS / 64, 1, true, 1, hcx::tile_step<CHUNKS * (NE / 32)>>(hcx::first_tile(k.router, chunk * (NE / 32) + 2 * b + i, COLS / 64), (const uint8_t*) a.xq, N / 32 * 36, chunk * COLS, lane, acc);
#pragma unroll
            for (int t = 0; t < T; ++t) if (wave < 8) part[t][i][chunk][lane] = acc[t];
            __syncthreads();
            if (wave < T)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float v = part[wave][j][0][lane];
#pragma unroll
                    for (int c = 1; c < CHUNKS; ++c) v += part[wave][j][c][lane];
                    a.logits[wave * NE + 64 * b + 32 * j + lane] = v;
                }
        }
        const unsigned before = done(k.count, tid);
        if (tid == 0) {
            last = before == ROUTER_BLOCKS - 1;
            if constexpr (!WAIT) { if (last) k.count[0] = 0; }
        }
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (wave < T) {
            float v[NE / 32];
#pragma unroll
            for (int j = 0; j < NE / 32; ++j) v[j] = a.logits[wave * NE + 32 * j + lane];
            hcx::top10(v, a.ids + wave * K, a.weights + wave * K, lane, [&](int rank, int id) { ids[wave * K + rank] = id; });
        }
        __syncthreads();
        make_plan(a, T * K, tid, ids, lead, missing);
    } else {                                                   // ---- the shared expert's down
        const int tile = 8 * (block - DOWN) + wave;
        load_table<F, NT>(tab, k.tables, tid);
        Ahead<F> h;
        if (wave < 8) h.ask((Bytes) k.down, tile, N / 32, FF, lane);
        if (tid == 0) while (__hip_atomic_load(k.count + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < READY) __builtin_amdgcn_s_sleep(1);
        __syncthreads();
        __threadfence();
        __builtin_amdgcn_s_dcache_inv();
        const void* hidden = a.hidden;
        const float* gate = a.g;
        asm volatile("" : "+s"(hidden), "+s"(gate));           // the loads below go through the scalar unit, which the compiler takes for constant memory: none of them may start above
        F32Q8::Row x[T];
#pragma unroll
        for (int t = 0; t < T; ++t) x[t] = (const int TR_CONST*) hidden + (size_t) t * H_DW;
        Sum y[T];
        if (wave < 8) tile_rows<F, T, F32Q8>((Bytes) k.down, tile, N / 32, FF, x, tab, h, y, Nothing{});
#pragma unroll
        for (int t = 0; t < T; ++t) if (wave < 8) ((float TR_GLOBAL*) a.shared)[t * N + tile * 32 + lane] = k.base_d * y[t].value() * hcx::sigmoid(__builtin_nontemporal_load((const float TR_GLOBAL*) gate + t));
        if constexpr (!WAIT) {
            if (tid == 0 && atomicAdd(k.count + 1, 1u) == READY + DOWN_BLOCKS - 1) k.count[1] = 0;
        }
    }
}

template <int F, int T, int RF = 0>
__global__ void __launch_bounds__(256) moe_front(const Args k) {
    moe_front_body<F, T, false, RF>(k, blockIdx.x);
}

#ifndef FRONT_DEVICE_ONLY
template <int F, int RF = 0>
void launch(const Args& k, int rows, cudaStream_t st) {
    switch (rows) {
#define CASE(T) case T: moe_front<F, T, RF><<<BLOCKS, 256, 0, st>>>(k); break;
        CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
    }
}

struct Router { void* tiles; int f = 0; float base = 0; };
std::unordered_map<const void*, Router>& routers() { static std::unordered_map<const void*, Router> m; return m; }   // packed Q8_0 or borrowed F8 tiles
bool shared_expert(const void* gate, const void* up, const void* down, strata::kernels::TrellisMatrix (&m)[3]) {
    using strata::kernels::trellis_dense_find;
    return trellis_dense_find(gate, N, FF, m[0]) && trellis_dense_find(up, N, FF, m[1]) && trellis_dense_find(down, FF, N, m[2]) && m[0].f >= 5 && m[0].f <= 8 && m[1].f == m[0].f && m[2].f == m[0].f;
}

#endif
}  // namespace front
}  // namespace trellis780m

namespace front = trellis780m::front;

#ifndef FRONT_DEVICE_ONLY
namespace trellis780m {
void hc_moe_front_launch(const hc::Args&, const front::Args&, int, cudaStream_t);
}

namespace strata::kernels {

bool moe_front_780m_prepare(const void* router, const void* gate, const void* up, const void* down) {
    TrellisMatrix m[3];
    if (router == nullptr || !front::shared_expert(gate, up, down, m)) return false;
    if (front::routers().count(router)) return true;
    TrellisMatrix tr;
    if (trellis_dense_find(router, front::N, front::NE, tr)) {
        if (tr.f != 8 || !std::isfinite(tr.base) || tr.base <= 0) return false;
        front::routers()[router] = {const_cast<void*>(tr.tiles), 8, tr.base};
        return true;
    }
    std::vector<uint16_t> w((size_t) front::NE * front::N);
    if (cudaMemcpy(w.data(), router, w.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    std::vector<uint8_t> q(w.size() / 32 * 34);
    for (size_t b = 0; b < w.size() / 32; ++b) {               // ggml's Q8_0
        float v[32], most = 0;
        for (int i = 0; i < 32; ++i) {
            const uint32_t bits = (uint32_t) w[32 * b + (size_t) i] << 16;
            std::memcpy(&v[i], &bits, 4);
            most = std::max(most, std::fabs(v[i]));
        }
        const float d = most / 127.0f, inv = d != 0 ? 1.0f / d : 0.0f;
        const uint16_t h = strata::quant::fp32_to_fp16(d);
        std::memcpy(&q[34 * b], &h, 2);
        for (int i = 0; i < 32; ++i) q[34 * b + 2 + (size_t) i] = (uint8_t) (int8_t) std::roundf(v[i] * inv);
    }
    const auto tiles = hcx::pack(q.data(), front::N, front::NE, front::COLS, false);
    void* p = nullptr;
    if (cudaMalloc(&p, tiles.size()) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (cudaMemcpy(p, tiles.data(), tiles.size(), cudaMemcpyHostToDevice) != cudaSuccess) { (void) cudaFree(p); return false; }
    front::routers()[router] = {p};
    return true;
}

void moe_front_780m_forget(const void* router) {
    const auto it = front::routers().find(router);
    if (it == front::routers().end()) return;
    if (it->second.f == 0) (void) cudaFree(it->second.tiles);
    front::routers().erase(it);
}

bool moe_front_780m_ready(const void* router, const void* gate, const void* up, const void* down) {
    TrellisMatrix m[3];
    return front::routers().count(router) != 0 && front::shared_expert(gate, up, down, m);
}

static void front_workspace(int rows, const MoeFront780& a, unsigned* sync) {
    if (!sync || !a.hidden || (reinterpret_cast<uintptr_t>(a.hidden) & 127u)) throw std::invalid_argument("moe_front_780m: aligned hidden and private sync required");
    const uintptr_t begin = reinterpret_cast<uintptr_t>(a.hidden), end = (begin + (size_t) rows * (front::FF / 32 * 36) + 127) & ~(uintptr_t)127;
    const auto separate = [&](const void* p, size_t bytes) {
        if (!p) return;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(p) & ~(uintptr_t)127;
        const uintptr_t hi = (reinterpret_cast<uintptr_t>(p) + bytes + 127) & ~(uintptr_t)127;
        if (lo < end && begin < hi) throw std::invalid_argument("moe_front_780m: hidden shares a cache line with another argument");
    };
    separate(a.x, (size_t) rows * front::N * 4);
    separate(a.xq, (size_t) rows * (front::N / 32 * 36));
    separate(a.gate_inp, front::N * 2);
    separate(a.logits, (size_t) rows * front::NE * 4);
    separate(a.weights, (size_t) rows * front::K * 4);
    separate(a.g, (size_t) rows * 4);
    separate(a.ids, (size_t) rows * front::K * 4);
    separate(a.shared, (size_t) rows * front::N * 4);
    separate(a.plan, (size_t) ((((6 + 3 * a.capx) & ~1ll) + 4 * a.capx) + 1) * 4);
    separate(a.plan_err, 4);
    separate(a.counters, (size_t) rows * front::K * 4);
    separate(sync, 8);
}

void moe_front_780m(int rows, const MoeFront780& a, const void* router, const void* gate, const void* up, const void* down, unsigned* sync, void* stream) {
    TrellisMatrix m[3];
    const auto r = front::routers().find(router);
    if (rows < 1 || rows > 8 || r == front::routers().end() || !front::shared_expert(gate, up, down, m)) throw std::invalid_argument("moe_front_780m: these matrices are not ready");
    front_workspace(rows, a, sync);
    const front::Args k{a, (const uint8_t*) r->second.tiles, (const uint8_t*) m[0].tiles, (const uint8_t*) m[1].tiles, (const uint8_t*) m[2].tiles, trellis780m::trellis_tables(), m[0].base, m[1].base, m[2].base, sync, nullptr, 0, r->second.base};
    if (r->second.f == 8) {
        switch (m[0].f) {
            case 5: front::launch<5,8>(k, rows, (cudaStream_t) stream); break;
            case 6: front::launch<6,8>(k, rows, (cudaStream_t) stream); break;
            case 7: front::launch<7,8>(k, rows, (cudaStream_t) stream); break;
            case 8: front::launch<8,8>(k, rows, (cudaStream_t) stream); break;
        }
        return;
    }
    switch (m[0].f) {
        case 5: front::launch<5>(k, rows, (cudaStream_t) stream); break;
        case 6: front::launch<6>(k, rows, (cudaStream_t) stream); break;
        case 7: front::launch<7>(k, rows, (cudaStream_t) stream); break;
        case 8: front::launch<8>(k, rows, (cudaStream_t) stream); break;
    }
}

bool hc_moe_front_780m(const FusedGrArgs& a, int rows, float* scratch, const HcTrellis& hc,
                      const MoeFront780& b, const void* router, const void* gate,
                      const void* up, const void* down, void* stream) {
    TrellisMatrix m[3];
    const auto r = front::routers().find(router);
    if (front::N != 2048 || rows != 1 || r == front::routers().end() || !front::shared_expert(gate, up, down, m) ||
        !((hc.fd == 6 && hc.fu == 7 && m[0].f == 6) || (hc.fd == 5 && hc.fu == 6 && m[0].f == 5))) return false;
    if (b.x != a.mixed || b.xq != a.q8_mixed || !b.xq || !b.gate_inp || !b.resident || !b.cache_base ||
        !b.logits || !b.weights || !b.g || !b.ids || !b.hidden || !b.shared || !b.plan || b.capx < rows * front::K)
        throw std::invalid_argument("hc_moe_front: invalid front arguments");
    const auto h = hc_trellis_args(a, rows, scratch, hc);
    front_workspace(rows, b, h.count + 3);
    const auto separate = [&](const void* p, size_t bytes) {
        if (!p) return;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(p) & ~(uintptr_t)127;
        const uintptr_t hi = (reinterpret_cast<uintptr_t>(p) + bytes + 127) & ~(uintptr_t)127;
        if (lo < reinterpret_cast<uintptr_t>(h.count) + 128 && reinterpret_cast<uintptr_t>(scratch) < hi)
            throw std::invalid_argument("hc_moe_front: scratch overlaps front arguments");
    };
    separate(b.gate_inp, front::N * 2);
    separate(b.resident, front::NE * 4);
    separate(b.logits, rows * front::NE * 4); separate(b.weights, rows * front::K * 4);
    separate(b.g, rows * 4); separate(b.ids, rows * front::K * 4);
    separate(b.hidden, rows * front::H_DW * 4); separate(b.shared, rows * front::N * 4);
    // The plan has the resident_plan layout; callers own its allocation.
    separate(b.plan, (size_t)(8 + 7 * b.capx) * 4);
    separate(b.counters, rows * front::K * 4);
    const front::Args f{b, (const uint8_t*) r->second.tiles, (const uint8_t*) m[0].tiles,
                        (const uint8_t*) m[1].tiles, (const uint8_t*) m[2].tiles,
                        trellis780m::trellis_tables(), m[0].base, m[1].base, m[2].base,
                        h.count + 3, h.count + 2, (unsigned)(front::N / 128), r->second.base};
    if (cudaMemsetAsync(h.count, 0, 5 * sizeof(unsigned), (cudaStream_t) stream) != cudaSuccess)
        throw std::runtime_error("hc_moe_front: cannot initialize counters");
    trellis780m::hc_moe_front_launch(h, f, m[0].f, (cudaStream_t) stream);
    return true;
}

}  // namespace strata::kernels
#endif
