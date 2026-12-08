// The routed experts on the Radeon 780M (gfx1103) in the trellis code (strata/quant/trellis.hpp): any format for gate and up, any for down; for a decode window and for a prompt, of either model (Flash, Inkling).
//
// As in experts.cu an expert's weights are decoded once for several rows that picked it, one lane computes one row of a matrix, and a wave asks for the next weights before it works on the last ones; here that goes on from
// matrix to matrix: gate -> up of an expert, and in down from expert to expert, because a tile of down is over after five chunks. The inner loop is trellis_core.cuh.
#pragma once
#include "trellis_core.cuh"
#include "shape.hpp"

#include "strata/kernels/experts_780m.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/quant/trellis.hpp"

namespace trellis780m {

// ---- the experts' sizes, the waves of a work-group of gate_up (it has M::FF / 32 / GW work-groups), and the hidden value from what gate and up give
struct Flash {                                                 // Qwen3.8-Flash-Next
    static constexpr int N = strata::kernels::shape780m::N, FF = strata::kernels::shape780m::FF, GW = strata::kernels::shape780m::GW;
    __device__ static __forceinline__ float act(float g, float u) { return (g / (1.0f + __expf(-g))) * u; }
};
struct Inkling {                                               // Inkling 2 Mini
    static constexpr int N = 2304, FF = 1152, GW = 4;
    __device__ static __forceinline__ float act(float g, float u) { return 4.0f * tanhf(0.25f * g) / (1.0f + __expf(-g)) * (25.0f * tanhf(0.04f * u)); }
};
template <class M> constexpr int GU_TILES = M::FF / 32;
template <class M> constexpr int D_TILES = M::N / 32;
template <class M> constexpr int H_DW = F32Q8::ROW(M::FF);     // dwords of an entry's hidden values
using CI = const int TR_CONST*;

// ---- which expert multiplies which rows: experts 0 .. groups() - 1, expert g the entries first(g) .. first(g + 1) - 1, entry c the activations of row tok(c), its output goes to row dst(c)
struct WindowPlan {                                            // a decode window's, made on the device
    const unsigned long long* grp_ptr;
    const int32_t *grp_start, *n_groups, *ent_dst, *ent_tok;
    using X = Q81;
    static constexpr int ROWS = 4;                             // entries of one pass over the weights: more are rare
    __device__ __forceinline__ int groups() const { return *(CI) n_groups; }
    __device__ __forceinline__ Bytes blob(int g) const { return (Bytes) ((const unsigned long long TR_CONST*) grp_ptr)[g]; }
    __device__ __forceinline__ int first(int g) const { return ((CI) grp_start)[g]; }
    __device__ __forceinline__ int tok(int c) const { return ((CI) ent_tok)[c]; }
    __device__ __forceinline__ int dst(int c) const { return ((CI) ent_dst)[c]; }
};
struct PromptPlan {                                            // a prompt's: some experts may have no rows
    const uint8_t* blobs[strata::kernels::kTrellisPromptExperts];
    int count;
    const int32_t *off, *src;
    using X = Prompt64;
    static constexpr int ROWS = 8;
    __device__ __forceinline__ int groups() const { return count; }
    __device__ __forceinline__ Bytes blob(int g) const { return (Bytes) blobs[g]; }
    __device__ __forceinline__ int first(int g) const { return ((CI) off)[g]; }
    __device__ __forceinline__ int tok(int c) const { return ((CI) src)[c]; }
    __device__ __forceinline__ int dst(int c) const { return c; }
};

// f(R) with R = min(n, MOST) as a compile-time number
template <int R> struct Rows { static constexpr int value = R; };
template <int MOST, class Fn>
__device__ __forceinline__ void with_rows(int n, Fn&& f) {
    static_assert(MOST == 4 || MOST == 8);
    if constexpr (MOST == 8) switch (n) {
        case 4: f(Rows<4>{}); return;
        case 5: f(Rows<5>{}); return;
        case 6: f(Rows<6>{}); return;
        case 7: f(Rows<7>{}); return;
        default: if (n >= 8) { f(Rows<8>{}); return; }
    }
    switch (n) {
        case 1: f(Rows<1>{}); break;
        case 2: f(Rows<2>{}); break;
        case 3: f(Rows<3>{}); break;
        default: if constexpr (MOST == 4) f(Rows<4>{});
    }
}

// ---- gate and up: a wave has 32 rows of both matrices of one expert and leaves one block of 32 hidden values for each of its entries.
// Work-group `group` of expert g with the entries c .. e1 - 1; H: dwords from one entry's hidden values to the next; tab: shared memory for the table of F
template <class M, int F, int H, class P, int PASS = P::ROWS, bool SLIM = false>
__device__ __forceinline__ void gate_up_rows(const P& plan, int g, int c, int e1, int group, const void* xa, const uint8_t* __restrict__ tables, size_t up_off, size_t tail_off, int* hq, unsigned char* tab) {
    const unsigned lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane((int) (threadIdx.x >> 5)), tile = group * M::GW + wave;
    const Bytes blob = plan.blob(g);
    const float base_g = ((const float TR_CONST*) (blob + tail_off))[0], base_u = ((const float TR_CONST*) (blob + tail_off))[1];
    load_table<F, 32 * M::GW>(tab, tables, threadIdx.x);
    Ahead<F> a;
    a.ask(blob, tile, GU_TILES<M>, M::N, lane);
    table_barrier();
#pragma clang loop unroll(disable)
    for (; c < e1; c += PASS) {
        const bool again = c + PASS < e1;
        with_rows<PASS>(e1 - c, [&](auto rows) {
            constexpr int R = decltype(rows)::value;
            typename P::X::Row x[R];
#pragma unroll
            for (int r = 0; r < R; ++r) x[r] = (CI) xa + (size_t) P::X::ROW(M::N) * plan.tok(c + r);
            Sum s[R], u[R];
            constexpr int FEW = SLIM && F < 20 && R > 4 ? 2 : 4;
            tile_rows<F, R, typename P::X, FEW>(blob, tile, GU_TILES<M>, M::N, x, tab, a, s, [&](Ahead<F>& h) { h.ask(blob + up_off, tile, GU_TILES<M>, M::N, lane); });
            tile_rows<F, R, typename P::X, FEW>(blob + up_off, tile, GU_TILES<M>, M::N, x, tab, a, u, [&](Ahead<F>& h) { if (again) h.ask(blob, tile, GU_TILES<M>, M::N, lane); });
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float xi = M::act(base_g * s[r].value(), base_u * u[r].value());
                const float amax = wave_max(fabsf(xi)), d = strata::kernels::q8_1_finite(amax / 127.0f);
                const int q = strata::kernels::q8_1_quant(xi, d, amax);
                int TR_GLOBAL* const to = (int TR_GLOBAL*) hq + (size_t) (c + r) * H + 9 * tile;
                ((signed char TR_GLOBAL*) (to + 1))[lane] = (signed char) q;
                if (lane == 0) to[0] = __float_as_int(d);
            }
        });
    }
}
template <class M, int F, class P>
__global__ void __launch_bounds__(32 * M::GW) gate_up(P plan, const void* xa, const uint8_t* __restrict__ tables, size_t up_off, size_t tail_off, int* hq) {
    __shared__ alignas(16) unsigned char tab[Fmt<F>::TAB];
    const int g = blockIdx.y;
    if (g >= plan.groups()) return;
    const int c = plan.first(g), e1 = plan.first(g + 1);
    if (c < e1) gate_up_rows<M, F, H_DW<M>>(plan, g, c, e1, blockIdx.x, xa, tables, up_off, tail_off, hq, tab);
}

// ---- down: a wave has 32 output rows of several experts, one expert after the other.  The work-groups of a column share the experts evenly (SPREAD of them, or SPREAD experts each when that is negative)
template <class M, int F, class P, int SPREAD>
__global__ void __launch_bounds__(128) down(P plan, const uint8_t* __restrict__ tables, size_t down_off, size_t tail_off, const int* hq, float* out) {
    __shared__ alignas(16) unsigned char tab[Fmt<F>::TAB];
    const int n = plan.groups();
    int g = SPREAD > 0 ? blockIdx.y * n / SPREAD : blockIdx.y * -SPREAD, g1 = SPREAD > 0 ? (blockIdx.y + 1) * n / SPREAD : g - SPREAD;
    if (g1 > n) g1 = n;
    const auto fill = [&](int k) { while (k < g1 && plan.first(k) >= plan.first(k + 1)) ++k; return k; };      // the next expert that has rows
    g = fill(g);
    if (g >= g1) return;
    const unsigned lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane((int) (threadIdx.x >> 5)), tile = blockIdx.x * 4 + wave;
    load_table<F, 128>(tab, tables, threadIdx.x);
    Ahead<F> a;
    Bytes blob = plan.blob(g);
    a.ask(blob + down_off, tile, D_TILES<M>, M::FF, lane);
    table_barrier();
#pragma clang loop unroll(disable)
    while (true) {
        const int after = fill(g + 1), e1 = plan.first(g + 1);
        const Bytes next = after < g1 ? plan.blob(after) : nullptr;
        const float base = ((const float TR_CONST*) (blob + tail_off))[2];
#pragma clang loop unroll(disable)
        for (int c = plan.first(g); c < e1; c += P::ROWS) {
            const Bytes then = c + P::ROWS < e1 ? blob + down_off : next ? next + down_off : nullptr;
            with_rows<P::ROWS>(e1 - c, [&](auto rows) {
                constexpr int R = decltype(rows)::value;
                F32Q8::Row x[R];
#pragma unroll
                for (int r = 0; r < R; ++r) x[r] = (CI) hq + (size_t) (c + r) * H_DW<M>;
                Sum y[R];
                tile_rows<F, R, F32Q8>(blob + down_off, tile, D_TILES<M>, M::FF, x, tab, a, y, [&](Ahead<F>& h) { if (then) h.ask(then, tile, D_TILES<M>, M::FF, lane); });
#pragma unroll
                for (int r = 0; r < R; ++r) ((float TR_GLOBAL*) out)[(size_t) plan.dst(c + r) * M::N + tile * 32 + lane] = base * y[r].value();
            });
        }
        if (after >= g1) return;
        g = after;
        blob = next;
    }
}

// ---- the experts of a window and their sum in one launch.  First the work-groups of gate and up, expert after expert, then one work-group for every 32 outputs of `down`: its GW waves share the experts (every GW-th), wait for the hidden
// values of an expert (counters[g]: how many work-groups of gate and up are done; zero before the launch, whoever makes the plan sees to that), add up what the experts give a row, weighted, and then each other's sums and the shared
// expert's output.  A launch's work-groups start in order, so the ones that are waited for are running.  While the last experts' gate and up end, the memory works for the down of the first ones.
struct FusedArgs {
    WindowPlan plan;
    const void* xa;
    const uint8_t* tables;
    size_t up_off, down_off, tail_off;
    int* hidden;                                               // H_FUSED<M> dwords an entry: whole cache lines, so that nobody reads another entry's old values with the ones that are ready
    const float *weights, *shared;                             // of every row and rank; a row's output that is added at the end
    float* out;
    unsigned* counters;
    int cap, rows;                                             // the first block behind the work-groups of gate and up is cap * (GU_TILES / GW)
    float gain;                                                // of every expert's output (1 but for experiments)
};
template <class M> constexpr int H_FUSED = (H_DW<M> + 31) / 32 * 32;
template <class M, int FG, int FD, int MOST>
__global__ void __launch_bounds__(32 * M::GW) experts_fused(const FusedArgs a) {
    constexpr int GROUPS = GU_TILES<M> / M::GW, H = H_FUSED<M>;
    // Keep narrow-window register use unchanged; q4 can reuse weights across a whole wide window.
    constexpr int PASS = M::N == 2048 ? MOST : WindowPlan::ROWS;
    // Lighter down formats regressed wide native gate kernels with two-load batches.
    constexpr bool SLIM = M::N == 2048 && (FD >= FG || (FG == 28 && FD == 5));
    __shared__ alignas(16) unsigned char tab[Fmt<FG>::TAB > Fmt<FD>::TAB ? Fmt<FG>::TAB : Fmt<FD>::TAB];
    __shared__ float part[M::GW][MOST][32];                    // a wave's sums
#ifdef Q4EXP_TRACE
    Q4EXP_TRACE(0);
#endif
    const WindowPlan& plan = a.plan;
    const int block = blockIdx.x, n = plan.groups();
    if (block < a.cap * GROUPS) {
        const int g = block / GROUPS;
        if (g >= n) {
#ifdef Q4EXP_TRACE
            Q4EXP_TRACE(1);
            Q4EXP_TRACE(2);
#endif
            return;
        }
        // 5/5 gate/up keeps four loads: two regressed fully shared eight-row windows.
        gate_up_rows<M, FG, H, WindowPlan, PASS, SLIM && !(FG == 5 && FD == 5)>(plan, g, plan.first(g), plan.first(g + 1), block % GROUPS, a.xa, a.tables, a.up_off, a.tail_off, a.hidden, tab);
        __threadfence();                                       // the hidden values are there before the counter says so
        __syncthreads();
        if (threadIdx.x == 0) atomicAdd(a.counters + g, 1u);
#ifdef Q4EXP_TRACE
        Q4EXP_TRACE(1);
        Q4EXP_TRACE(2);
#endif
        return;
    }
    const unsigned lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane((int) (threadIdx.x >> 5)), tile = block - a.cap * GROUPS;
#pragma unroll
    for (int t = 0; t < MOST; ++t) part[wave][t][lane] = 0;
    load_table<FD, 32 * M::GW>(tab, a.tables, threadIdx.x);
    int g = wave;
    Ahead<FD> h;
    Bytes blob = nullptr;
    if (g < n) { blob = plan.blob(g); h.ask(blob + a.down_off, tile, D_TILES<M>, M::FF, lane); }
    table_barrier();
#pragma clang loop unroll(disable)
    while (g < n) {
        const int after = g + M::GW, e1 = plan.first(g + 1);
        const Bytes next = after < n ? plan.blob(after) : nullptr;
        const float base = a.gain * ((const float TR_CONST*) (blob + a.tail_off))[2];
        if (lane == 0) while (__hip_atomic_load(a.counters + g, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < (unsigned) GROUPS) __builtin_amdgcn_s_sleep(1);
#ifdef Q4EXP_TRACE
        if (g == wave) { Q4EXP_TRACE(1); }
#endif
        const int* hidden = a.hidden;
        asm volatile("" : "+s"(hidden));                       // the loads below are scalar ones, constant memory for the compiler: they may not start above
#pragma clang loop unroll(disable)
        for (int c = plan.first(g); c < e1; c += PASS) {
            const Bytes then = c + PASS < e1 ? blob + a.down_off : next ? next + a.down_off : nullptr;
            with_rows<PASS>(e1 - c, [&](auto rows) {
                constexpr int R = decltype(rows)::value;
                F32Q8::Row x[R];
#pragma unroll
                for (int r = 0; r < R; ++r) x[r] = (CI) hidden + (size_t) (c + r) * H;
                Sum y[R];
                constexpr int FEW = SLIM && FD < 20 && R > 4 ? 2 : 4;
                tile_rows<FD, R, F32Q8, FEW>(blob + a.down_off, tile, D_TILES<M>, M::FF, x, tab, h, y, [&](Ahead<FD>& q) { if (then) q.ask(then, tile, D_TILES<M>, M::FF, lane); });
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float& to = part[wave][plan.tok(c + r)][lane];
                    to = fmaf(base * y[r].value(), ((const float TR_CONST*) a.weights)[plan.dst(c + r)], to);
                }
            });
        }
        if (!next) break;
        g = after;
        blob = next;
    }
    __syncthreads();
#pragma clang loop unroll(disable)
    for (int t = wave; t < a.rows; t += M::GW) {
        const size_t at = (size_t) t * M::N + tile * 32 + lane;
        float s = a.shared ? ((const float TR_GLOBAL*) a.shared)[at] : 0.0f;
#pragma unroll
        for (int w = 0; w < M::GW; ++w) s += part[w][t][lane];
        ((float TR_GLOBAL*) a.out)[at] = s;
    }
#ifdef Q4EXP_TRACE
    __syncthreads();
    Q4EXP_TRACE(2);
#endif
}

// ---- an expert's matrices as FP16, for the prompt's plain path: a lane writes one row
template <int F>
__global__ void __launch_bounds__(128) to_f16(const uint8_t* w, const float* base, int n, int rows, uint16_t* dst, int stride, const uint8_t* __restrict__ tables) {
    __shared__ alignas(16) unsigned char tab[Fmt<F>::TAB];
    constexpr int D = Fmt<F>::D;
    const int tiles = (rows + 31) / 32, tile = blockIdx.x * 4 + (threadIdx.x >> 5), row = tile * 32 + (threadIdx.x & 31), chunks = chunks_of(n);
    const unsigned lane = threadIdx.x & 31;
    load_table<F, 128>(tab, tables, threadIdx.x);
    __syncthreads();
    if (tile >= tiles) return;
    const float b = *base;
    Bytes p = (Bytes) w + codes_region(n, tiles) + (size_t) tile * chunk_bytes<F>();
    unsigned prev = 0, code = 0;
#pragma clang loop unroll(disable)
    for (int c = 0; c < chunks; ++c, p += (size_t) tiles * chunk_bytes<F>()) {
        Chunk<F> k;
        k.load(p, lane);
        if ((c & 3) == 0) code = codes_of((Bytes) w, c / 4, tile, tiles, chunks, lane);
        unsigned d[D + 1];
        d[0] = prev;
#pragma unroll
        for (int i = 0; i < D; ++i) d[1 + i] = k.v[i];
        const float s = b * __builtin_amdgcn_exp2f((float) ((code >> (8 * (c & 3))) & 255u) * 0.03125f);
        constexpr int V = Fmt<F>::QUAD ? 4 : 2;
        if (row < rows)
#pragma unroll
            for (int t = 0; t < 128 / V; ++t) {
                const auto* e = (const signed char*) (tab + entry<F>(d, t));
#pragma unroll
                for (int v = 0; v < V; ++v) if (c * 128 + t * V + v < n) ((_Float16 TR_GLOBAL*) dst)[(size_t) row * stride + c * 128 + t * V + v] = (_Float16) (s * (float) e[v]);
            }
        prev = d[D];
    }
}

}  // namespace trellis780m
