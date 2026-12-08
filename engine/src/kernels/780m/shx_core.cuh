// The MoE block around the routed experts for gfx1103: router + top-10 + the shared expert. Experiments.
#pragma once
#include "hcx_core.cuh"

#include <cmath>

namespace {   // the including files set LS and other macros: their kernels must not share a name
namespace hcx {

constexpr int K10 = strata::kernels::shape780m::K;

struct MoeArgs {
    const float* x;            // T x N: the router's input
    const uint8_t* xq;         // its q8_1 image
    const uint16_t *router, *gate_inp;   // BF16: NE rows of N, one row
    const uint8_t *gate, *up, *down;     // tiles
    float *logits, *weights, *g;         // out: T x NE, T x K10, T (the shared expert's gate before its sigmoid)
    int32_t* ids;                        // out: T x K10
    float* part;               // T x SH_CHUNKS x L_STRIDE: the router's partial sums
    uint8_t* hq;                         // T x (FF/32*36): the q8_1 image of the shared expert's middle
    float* out;                          // T x N
    unsigned* count;
};

typedef const __attribute__((address_space(4))) uint32_t* cword;

// acc[t] += a tile's 64 columns x the two q8_1 blocks at column `col`
template <int T, int BITS = 8> __device__ __forceinline__ void dot_tile(const TileQ<BITS>& w, const uint8_t* xq, int stride, int col, float (&acc)[T]) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float dw = h ? scale1(w.d) : scale0(w.d);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            cword x = (cword) (xq + t * stride + (col / 32 + h) * 36);
            if (h > 0 || t > 0) asm("" : "+s"(x) : "v"(acc[t > 0 ? t - 1 : T - 1]));   // one block at a time: 106 scalar registers
            int s = 0;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                if constexpr (BITS == 8) {
                    const u32x4 v = w.q[2 * h + q];
                    s = __builtin_amdgcn_sudot4(true, v.x, true, x[1 + 4 * q], s, false);
                    s = __builtin_amdgcn_sudot4(true, v.y, true, x[2 + 4 * q], s, false);
                    s = __builtin_amdgcn_sudot4(true, v.z, true, x[3 + 4 * q], s, false);
                    s = __builtin_amdgcn_sudot4(true, v.w, true, x[4 + 4 * q], s, false);
                } else {
                    const u32x4 lo = w.lo[h];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t lw = lo[i];
                        uint32_t u = (q ? (lw >> 4) : lw) & 0x0f0f0f0fu;
                        uint32_t v;
                        if constexpr (BITS == 4) {
                            const uint32_t sg = u ^ 0x08080808u;
                            v = sg | (((sg & 0x08080808u) >> 3) * 0xf0u);
                        } else if constexpr (BITS == 5) {
                            const uint32_t hb = (w.hi[h] >> (16 * q + 4 * i)) & 15u;
                            u |= ((hb * 0x00204081u) & 0x01010101u) << 4;
                            const uint32_t sg = u ^ 0x10101010u;
                            v = sg | (((sg & 0x10101010u) >> 4) * 0xe0u);
                        } else {
                            const uint32_t hb = (w.hi[2 * h + q] >> (8 * i)) & 0xffu;
                            u |= ((hb & 0x03u) << 4) | ((hb & 0x0cu) << 10) | ((hb & 0x30u) << 16) | ((hb & 0xc0u) << 22);
                            const uint32_t sg = u ^ 0x20202020u;
                            v = sg | (((sg & 0x20202020u) >> 5) * 0xc0u);
                        }
                        s = __builtin_amdgcn_sudot4(true, v, true, x[1 + 4 * q + i], s, false);
                    }
                }
            }
            acc[t] = fmaf(dw * scale0(x[0]), (float) s, acc[t]);
        }
    }
}
template <int T, int TILES, int AHEAD, bool NT, int UNROLL, size_t STEP, int BITS = 8>
__device__ __forceinline__ void dot_wave(const uint8_t* base, const uint8_t* xq, int stride, int col, int lane, float (&acc)[T]) {
    TileQ<BITS> ring[AHEAD];
#pragma unroll
    for (int k = 0; k < AHEAD; ++k) ring[k] = load_tile<NT, BITS>(base + k * STEP, lane);
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0;
#pragma unroll UNROLL
    for (int k = 0; k < TILES; k += AHEAD)
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            if (k + i >= TILES) continue;
            const TileQ<BITS> w = ring[i];
            if (k + i + AHEAD < TILES) {
                asm("" : "+s"(base) : "v"(acc[0]));
                ring[i] = load_tile<NT, BITS>(base + (k + i + AHEAD) * STEP, lane);
            }
            dot_tile<T, BITS>(w, xq, stride, col + 64 * (k + i), acc);
        }
}

// softmax over the 512 logits, the ten largest (the smaller index first when equal) and their renormalised weights: one wave a
// token, the steps of native_router.cu (from llama.cpp's topk-moe.cu, MIT, (c) 2023-2026 The ggml authors)
struct Nobody { __device__ __forceinline__ void operator()(int, int) const {} };
template <class Also = Nobody>
__device__ __forceinline__ void top10(float (&v)[NE / 32], int32_t* ids, float* weights, int lane, Also also = {}) {
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < NE / 32; ++i) m = fmaxf(m, v[i]);
    m = wave_max(m);
    float sum = 0;
#pragma unroll
    for (int i = 0; i < NE / 32; ++i) { v[i] = expf(v[i] - m); sum += v[i]; }
    const float r = 1.0f / wave_sum(sum);
#pragma unroll
    for (int i = 0; i < NE / 32; ++i) { v[i] *= r; if (v[i] != v[i]) v[i] = -3.402823466e+38f; }
    float mine = 0, picked = 0;
    for (int rank = 0; rank < K10; ++rank) {
        float best = v[0];
        int at = 0;
#pragma unroll
        for (int i = 1; i < NE / 32; ++i) { at = v[i] > best ? i : at; best = v[i] > best ? v[i] : best; }
        const float top = wave_max(best);
        const uint32_t who = __builtin_amdgcn_ballot_w32(best == top);
        // the smallest expert among the lanes that hold the maximum (an expert is 32 at + lane)
        int id = best == top ? 32 * at + lane : NE;
        if (who & (who - 1)) id = -(int) wave_max((float) -id);
        else id = __builtin_amdgcn_readlane(id, __builtin_ctz(who));
        if ((id & 31) == lane) {
#pragma unroll
            for (int i = 0; i < NE / 32; ++i) if (i == id >> 5) v[i] = -INFINITY;
            ids[rank] = id;
            also(rank, id);
            picked += top;
        }
        if (rank == lane) mine = top;
    }
    const float inv = 1.0f / fmaxf(wave_sum(picked), 6.103515625e-5f);
    if (lane < K10) weights[lane] = mine * inv;
}

// The router's blocks hold 512 of the 2560 columns of 64 rows each, eight rows a wave, and sum into `part`; the one that ends
// last adds the five parts of every logit and picks the experts. The shared expert's gate row goes with them.
// The other blocks hold 32 rows of the shared expert's gate and up each: SwiGLU and the q8_1 image are made in the block.
constexpr int RC = 512, R_CHUNKS = N / RC, ROUTER_BLOCKS = R_CHUNKS * (NE / 64), R_PART = NE + 8;
constexpr int SH_BLOCKS = FF / 32, SH_COLS = strata::kernels::shape780m::HC_COLS, SH_CHUNKS = N / SH_COLS;
template <int T, int AHEAD, bool NT, bool ROUTER, bool SHARED, int BITS = 8>
__global__ void __launch_bounds__(256) moe_front_kernel(const MoeArgs a) {
    __shared__ __align__(16) float xs[T][ROUTER ? RC : 4];
    __shared__ float part[T][2][SH_CHUNKS][SHARED ? 32 : 1];
    __shared__ int last;
    const int tid = threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid >> 5), block = blockIdx.x + (ROUTER ? 0 : ROUTER_BLOCKS);
    if (ROUTER && block < ROUTER_BLOCKS) {
        const int c = block % R_CHUNKS, row0 = block / R_CHUNKS * 64 + wave * 8, aux = row0 == 0;
        f32x2 x[T];
#pragma unroll
        for (int t = 0; t < T; ++t) x[t] = *(const f32x2*) (a.x + t * N + c * RC + 2 * tid);
        ORDERED;
        u32x4 w[8][2], wa[2] = {};
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const auto* p = (const u32x4*) (a.router + (size_t) (row0 + r) * N + c * RC) + 32 * i + lane;
                w[r][i] = NT ? __builtin_nontemporal_load(p) : *p;
            }
        if (aux)
#pragma unroll
            for (int i = 0; i < 2; ++i) wa[i] = ((const u32x4*) (a.gate_inp + c * RC))[32 * i + lane];
        ORDERED;
#pragma unroll
        for (int t = 0; t < T; ++t) *(f32x2*) &xs[t][2 * tid] = x[t];
        __syncthreads();
        auto row = [&](u32x4 (&v)[2], int r) {
            float acc[T];
#pragma unroll
            for (int i = 0; i < 4; ++i) {   // four columns of each of the two loads' halves
                f32x4 y[T];
#pragma unroll
                for (int t = 0; t < T; ++t) y[t] = *(const f32x4*) &xs[t][256 * (i / 2) + 8 * lane + 4 * (i & 1)];
                ORDERED;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t p = v[i / 2][2 * (i & 1) + k / 2];
                    const float f = __uint_as_float(k & 1 ? p & 0xffff0000u : p << 16);
#pragma unroll
                    for (int t = 0; t < T; ++t) acc[t] = fmaf(f, y[t][k], i == 0 && k == 0 ? 0.0f : acc[t]);
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) a.part[(t * R_CHUNKS + c) * R_PART + r] = wave_sum(acc[t]);
        };
#pragma unroll
        for (int r = 0; r < 8; ++r) row(w[r], row0 + r);
        if (aux) row(wa, NE);
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            last = atomicAdd(a.count, 1u) == ROUTER_BLOCKS - 1;
            if (last) *a.count = 0;
        }
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (wave < T) {
            auto total = [&](int r) {
                float v = 0;
#pragma unroll
                for (int k = 0; k < R_CHUNKS; ++k) v += a.part[(wave * R_CHUNKS + k) * R_PART + r];
                return v;
            };
            float v[NE / 32];
#pragma unroll
            for (int i = 0; i < NE / 32; ++i) { v[i] = total(lane + 32 * i); a.logits[wave * NE + lane + 32 * i] = v[i]; }
            if (lane == 0) a.g[wave] = total(NE);
            top10(v, a.ids + wave * K10, a.weights + wave * K10, lane);
        }
    } else if (SHARED) {
        const int m = wave / SH_CHUNKS, chunk = wave % SH_CHUNKS, j0 = block - ROUTER_BLOCKS;
        float acc[T];
        dot_wave<T, SH_COLS / 64, AHEAD, NT, 1, tile_step<SH_CHUNKS * SH_BLOCKS, BITS>, BITS>(first_tile<BITS>(m ? a.up : a.gate, chunk * SH_BLOCKS + j0, SH_COLS / 64), a.xq, N / 32 * 36, chunk * SH_COLS, lane, acc);
#pragma unroll
        for (int t = 0; t < T; ++t) part[t][m][chunk][lane] = acc[t];
        __syncthreads();
        if constexpr (PF > 0) if (wave == 7) into_l2<PF>(a.down + j0 * PF * 1024, lane);   // the experts are still being picked
        if (wave >= T) return;
        float s[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            s[i] = part[wave][i][0][lane];
#pragma unroll
            for (int c = 1; c < SH_CHUNKS; ++c) s[i] += part[wave][i][c][lane];
        }
        const float v = s[0] / (1.0f + expf(-s[0])) * s[1];
        const float amax = wave_max(fabsf(v)), sum = wave_sum(v), d = q8_1_finite(amax / 127.0f);
        Q81* y = (Q81*) a.hq + wave * SH_BLOCKS + j0;
        y->q[lane] = q8_1_quant(v, d, amax);
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

// The shared expert's down: one wave holds 32 outputs and all 640 columns. GATE: times sigmoid(g)
template <int T, int AHEAD, bool NT, bool GATE, int BITS = 8> __global__ void __launch_bounds__(128) sh_down_kernel(const MoeArgs a) {
    const int tid = threadIdx.x, lane = tid & 31, tile = blockIdx.x * 4 + __builtin_amdgcn_readfirstlane(tid >> 5);
    float acc[T];
    dot_wave<T, FF / 64, AHEAD, NT, 1, tile_step<N / 32, BITS>, BITS>(first_tile<BITS>(a.down, tile, FF / 64), a.hq, FF / 32 * 36, 0, lane, acc);
#pragma unroll
    for (int t = 0; t < T; ++t) a.out[t * N + tile * 32 + lane] = GATE ? acc[t] * sigmoid(a.g[t]) : acc[t];
}

}  // namespace hcx
}  // namespace
