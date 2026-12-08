// Hyper-connection read for gfx1103: experiments (see the engine file for the kept kernels).
#pragma once
#include <cstring>
#include <type_traits>
#include "shape.hpp"
#include <cstdint>
#include <vector>

namespace {   // the including files set LS and other macros: their kernels must not share a name
namespace hcx {

using namespace strata::kernels::shape780m;
constexpr int DOWN_NT = LR + 32;
// Weights: tiles of 32 output rows x 64 columns, one row per lane:
//   8-bit (Q8): four [32][16] codes + [32][2 fp16 scales] = 2176 B (17 cache lines)
//   6-bit (Q6): two [32][16] low-4b + one [32][16] hi-2b + [32][2 fp16 scales] = 1664 B (13 cache lines)
//   5-bit (Q5): two [32][16] low-4b + two [32][4] hi-1b + [32][2 fp16 scales] = 1408 B (11 cache lines)
//   4-bit (Q4): two [32][16] nibbles + [32][2 fp16 scales] = 1152 B (9 cache lines)
constexpr int TILE = 2176;
template <int BITS> constexpr size_t tile_bytes_for() {
    static_assert(BITS == 8 || BITS == 6 || BITS == 5 || BITS == 4);
    return BITS == 8 ? 2176 : BITS == 6 ? 1664 : BITS == 5 ? 1408 : 1152;
}
enum Mode { DPP, BCAST, SGPR };   // how a lane gets the 16 activations its 16 codes meet

struct Args {
    float* R;
    const float *bo, *inj_prev, *norm;
    const uint8_t *down, *up;
    const uint16_t* inject;
    float *lo, *rs, *inject_out, *mixed;
    uint8_t* mixed_q8;
    float *part, *x;   // x: the prep variant's activations, T x D
    unsigned* count;
    float eps;
    const uint8_t* next;   // what the launch after this read loads first (PFU)
};

#define ORDERED asm volatile("" ::: "memory")   // loads stay on their side of it: a wave's loads return in the order they are issued

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef const __attribute__((address_space(4))) float* cfloat;   // loaded by the scalar unit: the same value for every lane

template <int BITS> struct TileQ;
template <> struct TileQ<8> { u32x4 q[4]; uint32_t d; };
template <> struct TileQ<6> { u32x4 lo[2]; u32x4 hi; uint32_t d; };
template <> struct TileQ<5> { u32x4 lo[2]; uint32_t hi[2]; uint32_t d; };
template <> struct TileQ<4> { u32x4 lo[2]; uint32_t d; };
using Tile = TileQ<8>;

// LS: the k-th tiles of all waves are next to each other, so that waves that run side by side read the matrix as one stream
constexpr bool LS =
#ifdef V_LS
    true;
#else
    false;
#endif
#ifndef V_ABL
#define V_ABL 0
#endif
constexpr int ABL = V_ABL;   // timing experiments: the parts left out (1 arithmetic, 2 staging, 4 finish, 8 inject, 16 lo, 32 R, 64 the end)
#ifndef V_PF
#define V_PF 0
#endif
constexpr int PF = V_PF;     // KB of the next matrix a block of `down` reads into the L2 when it is done; V_PFU the same for `up`
#ifndef V_PFU
#define V_PFU 0
#endif
constexpr int PFU = V_PFU;

// `kb` KB from p into the L2: one load a 64-byte line, 2 KB an instruction
template <int KB> __device__ __forceinline__ void into_l2(const uint8_t* p, int lane) {
    uint32_t v[KB / 2];
#pragma unroll
    for (int i = 0; i < KB / 2; ++i) v[i] = *(const uint32_t*) (p + 2048 * i + 64 * lane);
#pragma unroll
    for (int i = 0; i < KB / 2; ++i) asm volatile("" :: "v"(v[i]));   // keeps the loads
}

// the first tile of wave `w` of `waves`, and the way from one of its tiles to the next
template <int BITS = 8>
__device__ __forceinline__ const uint8_t* first_tile(const uint8_t* m, int w, int tiles) {
    return m + (size_t) (LS ? w : w * tiles) * tile_bytes_for<BITS>();
}
template <int WAVES, int BITS = 8> constexpr size_t tile_step = (size_t) (LS ? WAVES : 1) * tile_bytes_for<BITS>();

template <bool NT, int BITS = 8> __device__ __forceinline__ TileQ<BITS> load_tile(const uint8_t* base, int lane) {
    TileQ<BITS> t;
    if constexpr (BITS == 8) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const auto* p = (const u32x4*) (base + 512 * s + (size_t) (unsigned) (16 * lane));
            t.q[s] = NT ? __builtin_nontemporal_load(p) : *p;
        }
        const auto* p = (const uint32_t*) (base + 2048 + (size_t) (unsigned) (4 * lane));
        t.d = NT ? __builtin_nontemporal_load(p) : *p;
    } else {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const auto* p = (const u32x4*) (base + 512 * s + (size_t) (unsigned) (16 * lane));
            t.lo[s] = NT ? __builtin_nontemporal_load(p) : *p;
        }
        if constexpr (BITS == 6) {
            const auto* ph = (const u32x4*) (base + 1024 + (size_t) (unsigned) (16 * lane));
            t.hi = NT ? __builtin_nontemporal_load(ph) : *ph;
            const auto* pd = (const uint32_t*) (base + 1536 + (size_t) (unsigned) (4 * lane));
            t.d = NT ? __builtin_nontemporal_load(pd) : *pd;
        } else if constexpr (BITS == 5) {
            const auto* ph0 = (const uint32_t*) (base + 1024 + (size_t) (unsigned) (4 * lane));
            const auto* ph1 = (const uint32_t*) (base + 1152 + (size_t) (unsigned) (4 * lane));
            t.hi[0] = NT ? __builtin_nontemporal_load(ph0) : *ph0;
            t.hi[1] = NT ? __builtin_nontemporal_load(ph1) : *ph1;
            const auto* pd = (const uint32_t*) (base + 1280 + (size_t) (unsigned) (4 * lane));
            t.d = NT ? __builtin_nontemporal_load(pd) : *pd;
        } else {
            const auto* pd = (const uint32_t*) (base + 1024 + (size_t) (unsigned) (4 * lane));
            t.d = NT ? __builtin_nontemporal_load(pd) : *pd;
        }
    }
    return t;
}

__device__ __forceinline__ float scale0(uint32_t d) { return (float) __builtin_bit_cast(_Float16, (uint16_t) d); }
__device__ __forceinline__ float scale1(uint32_t d) { return (float) __builtin_bit_cast(_Float16, (uint16_t) (d >> 16)); }
__device__ __forceinline__ float rcp(float v) { return __builtin_amdgcn_rcpf(v); }
__device__ __forceinline__ float sigmoid(float v) { return rcp(1.0f + expf(-v)); }

template <int C> __device__ __forceinline__ float dpp(float v) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), C, 0xf, 0xf, true));
}
// the order of a butterfly over 16, 8, 4, 2, 1: the bits __shfl_xor gives
__device__ __forceinline__ float swap16(float v) {
    return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
}
__device__ __forceinline__ float wave_sum(float v) {
    v += swap16(v);
    v += dpp<0x168>(v);
    v += dpp<0x164>(v);
    v += dpp<0x162>(v);
    return v + dpp<0x161>(v);
}
__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, swap16(v));
    v = fmaxf(v, dpp<0x168>(v));
    v = fmaxf(v, dpp<0x164>(v));
    v = fmaxf(v, dpp<0x162>(v));
    return fmaxf(v, dpp<0x161>(v));
}

// s[t] += the 16 codes of this lane x the 16 activations of their columns.  DPP: the lane holds one of the activations and the
// codes are stored so that code k meets the one of the lane k to the left (of 16); SGPR: every lane reads the same 16.
template <int T, Mode M, int BITS, int B, int K>
__device__ __forceinline__ void mac16_b(const TileQ<BITS>& tile, const float (&own)[T], const cfloat (&x)[T], float (&s)[T]) {
    if constexpr (K < 16) {
        float w;
        if constexpr (BITS == 8) {
            const u32x4& q = tile.q[B];
            const uint32_t w32 = K < 8 ? (K < 4 ? q.x : q.y) : (K < 12 ? q.z : q.w);
            w = (float) ((int) (w32 << (24 - 8 * (K & 3))) >> 24);
        } else {
            const u32x4& lo = tile.lo[B >> 1];
            const uint32_t w32 = K < 8 ? (K < 4 ? lo.x : lo.y) : (K < 12 ? lo.z : lo.w);
            const uint32_t by = (w32 >> (8 * (K & 3))) & 0xffu;
            const uint32_t qlo = (B & 1) ? (by >> 4) : (by & 15u);
            if constexpr (BITS == 4) {
                w = (float) ((int) qlo - 8);
            } else if constexpr (BITS == 5) {
                const uint32_t qhi = (tile.hi[B >> 1] >> (((B & 1) << 4) + K)) & 1u;
                w = (float) ((int) (qlo | (qhi << 4)) - 16);
            } else {
                const uint32_t qhi = (tile.hi[B] >> (2 * K)) & 3u;
                w = (float) ((int) (qlo | (qhi << 4)) - 32);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if constexpr (M == SGPR) s[t] = fmaf(w, x[t][K], s[t]);
            else if constexpr (K == 0) s[t] = fmaf(w, own[t], s[t]);
            else asm("v_fmac_f32_dpp %0, %1, %2 row_ror:%c3 row_mask:0xf bank_mask:0xf" : "+v"(s[t]) : "v"(own[t]), "v"(w), "n"(K));
        }
        mac16_b<T, M, BITS, B, K + 1>(tile, own, x, s);
    }
}
// acc[t] += tile x the activations of its 64 columns; `x(t, col)`: their address, col may depend on the lane only with DPP
template <int T, Mode M, int BITS = 8, class X> __device__ __forceinline__ void mac_tile(const TileQ<BITS>& w, const X& x, int col, int lane, float (&acc)[T]) {
    if constexpr (ABL & 1) {
        if constexpr (BITS == 8) {
#pragma unroll
            for (int b = 0; b < 4; ++b) asm volatile("" :: "v"(w.q[b]));
        } else {
            asm volatile("" :: "v"(w.lo[0]), "v"(w.lo[1]));
        }
        asm volatile("" :: "v"(w.d));
        return;
    }
    float own[2][T], s[T];
    cfloat u[T] = {};
    if constexpr (M == DPP)
#pragma unroll
        for (int t = 0; t < T; ++t) own[0][t] = *x(t, col + (lane & 15));
    auto step = [&](auto b_tag) {
        constexpr int b = decltype(b_tag)::value;
        if constexpr (M == DPP) {   // the next 16 columns' activations are loaded while these are multiplied
            if constexpr (b < 3)
#pragma unroll
                for (int t = 0; t < T; ++t) own[(b + 1) & 1][t] = *x(t, col + 16 * (b + 1) + (lane & 15));
            ORDERED;
        } else
#pragma unroll
            for (int t = 0; t < T; ++t) {
                u[t] = (cfloat) x(t, col + 16 * b);
                if constexpr (b > 0) asm("" : "+s"(u[t]) : "v"(s[T - 1]));   // not loaded before the 16 columns ahead are done: 106 scalar registers
            }
        if constexpr (b % 2 == 0)
#pragma unroll
            for (int t = 0; t < T; ++t) s[t] = 0;
        float now[T];
#pragma unroll
        for (int t = 0; t < T; ++t) now[t] = own[b & 1][t];
        mac16_b<T, M, BITS, b, 0>(w, now, u, s);
        if constexpr (b % 2 == 1) {
            const float d = b == 1 ? scale0(w.d) : scale1(w.d);
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] = fmaf(s[t], d, acc[t]);
        }
    };
    step(std::integral_constant<int, 0>{});
    step(std::integral_constant<int, 1>{});
    step(std::integral_constant<int, 2>{});
    step(std::integral_constant<int, 3>{});
}
// acc = the wave's `TILES` tiles x activations, AHEAD tiles in flight; before_last() runs once the last load is out
template <int T, Mode M, int TILES, int AHEAD, bool NT, int UNROLL, size_t STEP, int BITS = 8, class X, class F>
__device__ __forceinline__ void mac_wave(TileQ<BITS> (&ring)[AHEAD], const uint8_t* base, const X& x, int lane, float (&acc)[T], const F& loads_out) {
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0;
#pragma unroll UNROLL
    for (int k = 0; k < TILES; k += AHEAD)
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            if (k + i >= TILES) continue;
            const TileQ<BITS> w = ring[i];
            if (k + i + AHEAD < TILES) {
                asm("" : "+s"(base) : "v"(acc[0]));   // a load is not moved ahead of the tile before
                ring[i] = load_tile<NT, BITS>(base + (k + i + AHEAD) * STEP, lane);
            }
            if (k + i + AHEAD == (TILES > AHEAD ? TILES : AHEAD)) loads_out();
            mac_tile<T, M, BITS>(w, x, 64 * (k + i), lane, acc);
        }
}
// 2 sigmoid(inj / 4): what the previous half's write is multiplied with
__device__ __forceinline__ float write_gate(const Args& a, int t, int c) { return 2.0f * sigmoid(a.inj_prev[t * HC + c] * 0.25f); }

constexpr int PR = LR + HC + 4;   // floats of one chunk and token: the rows' partial sums, inject's, the sum of squares

// lo, rs and inject_out from the chunks' partial sums; `out(t, r, v)` takes lo
template <int T, int KC, class Out> __device__ __forceinline__ void finish(const Args& a, int tid, int threads, float (&rs)[T][HC], bool rest, const Out& out) {
    constexpr int CPS = N / KC, P = HC * CPS;
    if (tid < T * HC) {
        const int t = tid / HC, c = tid % HC;
        float ss = 0;
#pragma unroll
        for (int k = 0; k < CPS; ++k) ss += a.part[(t * P + c * CPS + k) * PR + LR + HC];
        rs[t][c] = rsqrtf(ss * (1.0f / N) + a.eps);
        if (rest) a.rs[tid] = rs[t][c];
    }
    __syncthreads();
    auto total = [&](int t, int r) {
        float p[P], sum = 0;
#pragma unroll
        for (int k = 0; k < P; ++k) p[k] = a.part[(t * P + k) * PR + r];
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float v = p[c * CPS];
#pragma unroll
            for (int k = 1; k < CPS; ++k) v += p[c * CPS + k];
            sum = fmaf(rs[t][c], v, sum);
        }
        return sum;
    };
    for (int i = tid < threads ? tid : T * LR; i < T * LR; i += threads) {
        const int t = i / LR, r = i % LR;
        const float v = total(t, r) * 0.25f;
        out(t, r, v * sigmoid(v));
    }
    if (rest && a.inject && tid < T * HC) a.inject_out[tid] = total(tid / HC, LR + tid % HC);
}

// Down: a block holds KC columns of every row: one wave per 32 rows, the eleventh wave has the four inject rows.
// LAST: the block that finishes last makes lo, rs and inject_out; otherwise every `up` block makes its own.
template <int T, int KC, Mode M, bool LAST, int AHEAD, bool NT, bool PREP, int BITS = 8>
__global__ void __launch_bounds__(DOWN_NT) down_kernel(const Args a) {
    constexpr int CPS = N / KC, TILES = KC / 64, WAVES = LR / 32, STAGE = (KC / 2 + DOWN_NT - 1) / DOWN_NT;
    __shared__ __align__(16) float xs[T][PREP ? 4 : KC];
    __shared__ float red[T][WAVES + 1];
    const int tid = threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid >> 5), chunk = blockIdx.x, c = chunk / CPS;
    constexpr size_t STEP = tile_step<HC * CPS * WAVES, BITS>;
    const uint8_t* base = first_tile<BITS>(a.down, chunk * WAVES + wave, TILES);
    // the activations' loads first, then the weights': both are on their way while the activations are staged
    f32x2 r[STAGE][T], b[STAGE][T], n[STAGE];
    if constexpr (!PREP && !(ABL & 2))
#pragma unroll
        for (int j = 0; j < STAGE; ++j) {
            const int i = tid + DOWN_NT * j, col = chunk * KC + 2 * i;
            if (i >= KC / 2) continue;
            n[j] = *(const f32x2*) (a.norm + col);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                r[j][t] = *(const f32x2*) (a.R + t * D + col);
                b[j][t] = *(const f32x2*) (a.bo + t * N + col - c * N);
            }
        }
    ORDERED;
    TileQ<BITS> ring[AHEAD];
    uint32_t in[HC][KC / 64];
    if (wave < WAVES) {
#pragma unroll
        for (int k = 0; k < AHEAD; ++k) ring[k] = load_tile<NT, BITS>(base + k * STEP, lane);
    } else if (a.inject && !(ABL & 8)) {
#pragma unroll
        for (int q = 0; q < HC; ++q)
#pragma unroll
            for (int k = 0; k < KC / 64; ++k) in[q][k] = *(const uint32_t*) (a.inject + q * D + chunk * KC + 64 * k + 2 * lane);
    }
    ORDERED;
    if constexpr (!PREP && !(ABL & 2)) {
        float ss[T], g[T];
#pragma unroll
        for (int t = 0; t < T; ++t) { ss[t] = 0; g[t] = write_gate(a, t, c); }
#pragma unroll
        for (int j = 0; j < STAGE; ++j) {
            const int i = tid + DOWN_NT * j;
            if (i >= KC / 2) continue;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                f32x2 v = r[j][t];
                v = f32x2{fmaf(b[j][t].x, g[t], v.x), fmaf(b[j][t].y, g[t], v.y)};
                ss[t] += v.x * v.x + v.y * v.y;
                *(f32x2*) &xs[t][2 * i] = f32x2{v.x * n[j].x, v.y * n[j].y};
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = wave_sum(ss[t]);
            if (lane == 0) red[t][wave] = v;
        }
        __syncthreads();
    }
    auto part = [&](int t) { return a.part + (t * HC * CPS + chunk) * PR; };
    if (wave < WAVES) {
        float acc[T];
        auto nothing = [] {};
        if constexpr (PREP) mac_wave<T, M, TILES, AHEAD, NT, 1, STEP, BITS>(ring, base, [&](int t, int col) { return a.x + t * D + chunk * KC + col; }, lane, acc, nothing);
        else mac_wave<T, M, TILES, AHEAD, NT, 1, STEP, BITS>(ring, base, [&](int t, int col) { return &xs[t][col]; }, lane, acc, nothing);
#pragma unroll
        for (int t = 0; t < T; ++t) part(t)[32 * wave + lane] = acc[t];
    } else {
        if (!PREP && lane < T) {
            float s = 0;
            for (int w = 0; w <= WAVES; ++w) s += red[lane][w];
            part(lane)[LR + HC] = s;
        }
        if (a.inject && !(ABL & 8)) {
            float s[T][HC];
#pragma unroll
            for (int k = 0; k < KC / 64; ++k) {
                f32x2 x[T];
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    if constexpr (PREP) x[t] = *(const f32x2*) (a.x + t * D + chunk * KC + 64 * k + 2 * lane);
                    else x[t] = *(const f32x2*) &xs[t][64 * k + 2 * lane];
                }
                ORDERED;
                if (k > 0)
#pragma unroll
                    for (int q = 0; q < HC; ++q) asm("" : "+v"(in[q][k]) : "v"(s[T - 1][HC - 1]));   // unpacked in its turn, not all at once
#pragma unroll
                for (int t = 0; t < T; ++t)
#pragma unroll
                    for (int q = 0; q < HC; ++q) {
                        s[t][q] = fmaf(__uint_as_float(in[q][k] << 16), x[t].x, k == 0 ? 0.0f : s[t][q]);
                        s[t][q] = fmaf(__uint_as_float(in[q][k] & 0xffff0000u), x[t].y, s[t][q]);
                    }
            }
#pragma unroll
            for (int t = 0; t < T; ++t)
#pragma unroll
                for (int q = 0; q < HC; ++q) part(t)[LR + q] = wave_sum(s[t][q]);   // every lane writes it: no branch to sink the sums behind
        }
    }
    if constexpr (LAST && !(ABL & 4)) {
        __shared__ float rs[T][HC];
        __shared__ int order;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            order = (int) atomicAdd(a.count, 1u);
            if (order == HC * CPS - 1) *a.count = 0;
        }
        __syncthreads();
        if constexpr (PF > 0) if (wave == WAVES) into_l2<PF>(a.up + order * PF * 1024, lane);   // the memory stays busy while the last block finishes
        if (order < HC * CPS - 1) return;
        __threadfence();
        finish<T, KC>(a, tid, PF ? LR : DOWN_NT, rs, true, [&](int t, int q, float v) { a.lo[t * LR + q] = v; });
    }
}

// Down, one block per stream and RT x 32 rows: all 2560 columns of the stream staged once, eight waves of 320 columns for each 32
// rows, added in the block, so that a row has one partial sum per stream. One more wave has the four inject rows (blocks of the first rows).
template <int T, int RT, Mode M, int AHEAD, bool NT>
__global__ void __launch_bounds__((8 * RT + 1) * 32) down_stream_kernel(const Args a) {
    constexpr int CH = 8, COLS = N / CH, TILES = COLS / 64, WAVES = CH * RT, THREADS = (WAVES + 1) * 32, STAGE = (N / 4 + THREADS - 1) / THREADS;
    __shared__ __align__(16) float xs[T][N];
    __shared__ float red[T][WAVES + 1];
    __shared__ float sums[RT][CH][T][32];
    __shared__ float rsS[T];
    const int tid = threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid >> 5), c = blockIdx.x % HC, rg = blockIdx.x / HC, rt = wave / CH, chunk = wave % CH;
    constexpr size_t STEP = tile_step<HC * CH * (LR / 32)>;
    const uint8_t* base = first_tile(a.down, (c * CH + chunk) * (LR / 32) + rg * RT + rt, TILES);
    f32x4 r[STAGE][T], b[STAGE][T], n[STAGE];
#pragma unroll
    for (int j = 0; j < STAGE; ++j) {
        const int i = tid + THREADS * j;
        if (i >= N / 4) continue;
        n[j] = *(const f32x4*) (a.norm + c * N + 4 * i);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            r[j][t] = *(const f32x4*) (a.R + t * D + c * N + 4 * i);
            b[j][t] = *(const f32x4*) (a.bo + t * N + 4 * i);
        }
    }
    ORDERED;
    Tile ring[AHEAD];
    const bool inj = wave == WAVES && rg == 0 && a.inject;
    if (wave < WAVES) {
#pragma unroll
        for (int k = 0; k < AHEAD; ++k) ring[k] = load_tile<NT>(base + k * STEP, lane);
    }
    ORDERED;
    {
        float ss[T], g[T];
#pragma unroll
        for (int t = 0; t < T; ++t) { ss[t] = 0; g[t] = write_gate(a, t, c); }
#pragma unroll
        for (int j = 0; j < STAGE; ++j) {
            const int i = tid + THREADS * j;
            if (i >= N / 4) continue;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                f32x4 v = r[j][t];
#pragma unroll
                for (int k = 0; k < 4; ++k) { v[k] = fmaf(b[j][t][k], g[t], v[k]); ss[t] += v[k] * v[k]; }
                *(f32x4*) &xs[t][4 * i] = v * n[j];
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = wave_sum(ss[t]);
            if (lane == 0) red[t][wave] = v;
        }
        __syncthreads();
    }
    auto part = [&](int t) { return a.part + (t * HC + c) * PR; };
    if (wave < WAVES) {
        float acc[T];
        mac_wave<T, M, TILES, AHEAD, NT, TILES, STEP>(ring, base, [&](int t, int col) { return &xs[t][chunk * COLS + col]; }, lane, acc, [] {});
#pragma unroll
        for (int t = 0; t < T; ++t) sums[rt][chunk][t][lane] = acc[t];
    } else {
        if (lane < T) {   // the block has seen the whole stream: its norm is known here, and the sums are written normalised
            float s = 0;
            for (int w = 0; w <= WAVES; ++w) s += red[lane][w];
            rsS[lane] = rsqrtf(s * (1.0f / N) + a.eps);
            if (rg == 0) a.rs[lane * HC + c] = rsS[lane];
        }
        if (inj)   // 40 pairs of columns a lane and row
#pragma unroll
            for (int q = 0; q < HC; ++q) {
                float s[T];
                const uint32_t* w = (const uint32_t*) (a.inject + q * D + c * N);
#pragma unroll
                for (int k = 0; k < N / 64; k += 4) {
                    u32x4 v;   // four loads of 4 bytes: the lanes' pairs are next to each other
#pragma unroll
                    for (int e = 0; e < 4; ++e) v[e] = w[32 * (k + e) + lane];
#pragma unroll
                    for (int e = 0; e < 4; ++e)
#pragma unroll
                        for (int t = 0; t < T; ++t) {
                            const f32x2 x = *(const f32x2*) &xs[t][64 * (k + e) + 2 * lane];
                            s[t] = fmaf(__uint_as_float(v[e] << 16), x.x, k + e == 0 ? 0.0f : s[t]);
                            s[t] = fmaf(__uint_as_float(v[e] & 0xffff0000u), x.y, s[t]);
                        }
                    ORDERED;
                }
#pragma unroll
                for (int t = 0; t < T; ++t) part(t)[LR + q] = wave_sum(s[t]);   // not normalised yet: by `up`
            }
    }
    __syncthreads();
    if (wave < RT * T) {
        const int t = wave % T, q = wave / T;
        float v = sums[q][0][t][lane];
#pragma unroll
        for (int k = 1; k < CH; ++k) v += sums[q][k][t][lane];
        part(t)[(rg * RT + q) * 32 + lane] = v * rsS[t];
    }
}

// R += bo * gate, x = R * norm and the sums of squares, for the variants whose `down` reads x from memory
template <int T, int KC> __global__ void __launch_bounds__(KC / 2) prep_kernel(const Args a) {
    constexpr int CPS = N / KC, WAVES = KC / 64;
    __shared__ float red[T][WAVES];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, chunk = blockIdx.x, c = chunk / CPS, col = chunk * KC + 2 * tid;
    f32x2 r[T], b[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        r[t] = *(const f32x2*) (a.R + t * D + col);
        b[t] = *(const f32x2*) (a.bo + t * N + col - c * N);
    }
    const f32x2 n = *(const f32x2*) (a.norm + col);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float g = write_gate(a, t, c);
        r[t] = f32x2{fmaf(b[t].x, g, r[t].x), fmaf(b[t].y, g, r[t].y)};
        *(f32x2*) (a.R + t * D + col) = r[t];
        *(f32x2*) (a.x + t * D + col) = f32x2{r[t].x * n.x, r[t].y * n.y};
        const float v = wave_sum(r[t].x * r[t].x + r[t].y * r[t].y);
        if (lane == 0) red[t][wave] = v;
    }
    __syncthreads();
    if (tid < T) {
        float s = 0;
        for (int w = 0; w < WAVES; ++w) s += red[tid][w];
        a.part[(tid * HC * CPS + chunk) * PR + LR + HC] = s;
    }
}

struct Q81 { half2 ds; int8_t q[32]; };

// Up: a block is 32 columns of the output x the 4 streams, one wave per stream, one lane per row of the matrix; it also writes
// the pending write back to R and the q8_1 image of its 32 outputs. How it gets lo:
enum Lo { PARTS,      // from the chunks' partial sums (down_kernel without LAST)
          READY,      // `lo` is in memory (LAST)
          READY_LDS,  // the same, copied to shared memory first: global loads would queue behind the weights', a wave's loads return in order
          STREAMS };  // from the four streams' normalised sums (down_stream_kernel)
template <int T, int KC, Mode M, Lo L, int AHEAD, bool NT, bool PREP, int BITS = 8>
__global__ void __launch_bounds__(128) up_kernel(const Args a) {
    constexpr int TILES = LR / 64, ITEMS = (T * LR + 127) / 128;
    constexpr size_t STEP = tile_step<D / 32, BITS>;
    constexpr bool SHARED = L != READY;
    __shared__ __align__(16) float ls[T][SHARED ? LR : 4];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][32];
    const int tid = threadIdx.x, lane = tid & 31, c = __builtin_amdgcn_readfirstlane(tid >> 5), d0 = blockIdx.x * 32, row = c * N + d0 + lane;
    const uint8_t* base = first_tile<BITS>(a.up, c * (N / 32) + blockIdx.x, TILES);
    f32x4 p[ITEMS];
    if constexpr (L == STREAMS)
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const int i = tid + 128 * j, t = i / LR, r = i % LR;
            if (i < T * LR)
#pragma unroll
                for (int k = 0; k < HC; ++k) p[j][k] = a.part[(t * HC + k) * PR + r];
        }
    if constexpr (L == READY_LDS && !(ABL & 16))
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) if (tid + 128 * j < T * LR) p[j].x = a.lo[tid + 128 * j];
    ORDERED;
    TileQ<BITS> ring[AHEAD];
#pragma unroll
    for (int k = 0; k < AHEAD; ++k) ring[k] = load_tile<NT, BITS>(base + k * STEP, lane);
    ORDERED;
    if constexpr (L == PARTS) {
        finish<T, KC>(a, tid, 128, rsS, blockIdx.x == 0, [&](int t, int q, float v) { ls[t][q] = v; });
        __syncthreads();
    } else if constexpr (SHARED && !(ABL & 16)) {
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const int i = tid + 128 * j;
            if (i >= T * LR) continue;
            float v = p[j].x;
            if (L == STREAMS) { v = (v + p[j].y + p[j].z + p[j].w) * 0.25f; v *= sigmoid(v); }
            ((float*) ls)[i] = v;
        }
        if (L == STREAMS && blockIdx.x == 0 && a.inject && tid < T * HC) {
            const int t = tid / HC;
            float v = 0;
#pragma unroll
            for (int k = 0; k < HC; ++k) v = fmaf(a.rs[t * HC + k], a.part[(t * HC + k) * PR + LR + tid % HC], v);
            a.inject_out[tid] = v;
        }
        __syncthreads();
    }
    float acc[T], r[T], b[T], n = 0;
    auto end_loads = [&] {
        ORDERED;
        if (ABL & 32) return;
        if (!PREP) n = a.norm[row];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            r[t] = (PREP ? a.x : a.R)[t * D + row];
            if (!PREP) b[t] = a.bo[t * N + d0 + lane];
        }
    };
    if constexpr (SHARED) mac_wave<T, M, TILES, AHEAD, NT, TILES, STEP, BITS>(ring, base, [&](int t, int col) { return &ls[t][col]; }, lane, acc, end_loads);
    else mac_wave<T, M, TILES, AHEAD, NT, TILES, STEP, BITS>(ring, base, [&](int t, int col) { return a.lo + t * LR + col; }, lane, acc, end_loads);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float x = r[t];
        if constexpr (!PREP && !(ABL & 32)) {
            x = fmaf(b[t], write_gate(a, t, c), x);
            a.R[t * D + row] = x;
            x *= n;
        }
        g[t][c][lane] = x * (L == PARTS ? rsS[t][c] : ((cfloat) a.rs)[t * HC + c]) * sigmoid(acc[t]);
    }
    if (ABL & 64) return;
    __syncthreads();
    for (int t = c; t < T; t += 4) {
        const float v = (g[t][0][lane] + g[t][1][lane] + g[t][2][lane] + g[t][3][lane]) * 0.25f;
        a.mixed[t * N + d0 + lane] = v;
        if (a.mixed_q8 == nullptr) continue;
        const float amax = wave_max(fabsf(v)), sum = wave_sum(v);
        const float d = q8_1_finite(amax / 127.0f);
        Q81* y = (Q81*) a.mixed_q8 + t * (N / 32) + blockIdx.x;
        y->q[lane] = q8_1_quant(v, d, amax);
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
    if constexpr (PFU > 0) if (c == 3 && a.next) into_l2<PFU>(a.next + blockIdx.x * PFU * 1024, lane);
}

// the file's Q8_0 rows -> tiles; diag: the DPP layout
inline std::vector<uint8_t> pack(const uint8_t* gguf, int n_in, int n_out, int kc, bool diag) {
    const size_t rb = (size_t) n_in / 32 * 34;
    std::vector<uint8_t> out(rb * n_out);
    for (int row = 0; row < n_out; ++row)
        for (int col = 0; col < n_in; col += 64) {
            const size_t wave = (size_t) (col / kc) * (n_out / 32) + row / 32, waves = (size_t) (n_in / kc) * (n_out / 32), k = (col % kc) / 64;
            const size_t tile = LS ? k * waves + wave : wave * (kc / 64) + k;
            uint8_t* o = &out[tile * TILE];
            const int l = row % 32;
            for (int half = 0; half < 2; ++half) {
                const uint8_t* b = gguf + row * rb + (size_t) (col / 32 + half) * 34;
                o[2048 + 4 * l + 2 * half] = b[0];
                o[2048 + 4 * l + 2 * half + 1] = b[1];
                for (int j = 0; j < 32; ++j) {
                    const int s = half * 2 + j / 16, k = diag ? (l - j) & 15 : j & 15;
                    o[512 * s + 16 * l + k] = b[2 + j];
                }
            }
        }
    return out;
}

// Re-quantize Q8_0 rows into 4/5/6-bit symmetric tiles with L2-optimal per-32-element scale search
inline std::vector<uint8_t> pack_bits(const uint8_t* gguf, int n_in, int n_out, int kc, bool diag, int bits) {
    if (bits == 8) return pack(gguf, n_in, n_out, kc, diag);
    const size_t tbytes = bits == 6 ? 1664 : bits == 5 ? 1408 : 1152;
    const size_t d_off = bits == 6 ? 1536 : bits == 5 ? 1280 : 1024;
    const int nmax = 1 << (bits - 1);
    const size_t rb = (size_t) n_in / 32 * 34;
    const size_t n_tiles = (size_t) (n_out / 32) * (size_t) (n_in / 64);
    std::vector<uint8_t> out(n_tiles * tbytes, 0);
    auto nearest_i = [](float v) -> int { return v >= 0.f ? (int) (v + 0.5f) : (int) (v - 0.5f); };
    for (int row = 0; row < n_out; ++row)
        for (int col = 0; col < n_in; col += 64) {
            const size_t wave = (size_t) (col / kc) * (n_out / 32) + row / 32, waves = (size_t) (n_in / kc) * (n_out / 32), kk = (col % kc) / 64;
            const size_t tile = LS ? kk * waves + wave : wave * (kc / 64) + kk;
            uint8_t* o = &out[tile * tbytes];
            const int l = row % 32;
            uint32_t hi5[2] = {0, 0};
            uint32_t hi6[4] = {0, 0, 0, 0};
            for (int half = 0; half < 2; ++half) {
                const uint8_t* b = gguf + row * rb + (size_t) (col / 32 + half) * 34;
                uint16_t dh;
                std::memcpy(&dh, b, 2);
                const float d_q8 = (float) __builtin_bit_cast(_Float16, dh);
                float x[32], amax = 0.f, mx = 0.f;
                bool exact_fit = true;
                for (int j = 0; j < 32; ++j) {
                    const int qi = (int) (int8_t) b[2 + j];
                    if (qi < -nmax || qi > nmax - 1) exact_fit = false;
                    x[j] = d_q8 * (float) qi;
                    const float ax = x[j] < 0.f ? -x[j] : x[j];
                    if (ax > amax) { amax = ax; mx = x[j]; }
                }
                uint8_t u[32];
                float best_scale = 0.f;
                if (amax < 1e-15f) {
                    for (int j = 0; j < 32; ++j) u[j] = (uint8_t) nmax;
                } else if (exact_fit) {
                    for (int j = 0; j < 32; ++j) u[j] = (uint8_t) ((int) (int8_t) b[2 + j] + nmax);
                    best_scale = d_q8;
                } else {
                    float iscale = -(float) nmax / mx, sumlx = 0.f, suml2 = 0.f;
                    for (int j = 0; j < 32; ++j) {
                        int q = nearest_i(iscale * x[j]);
                        if (q < -nmax) q = -nmax;
                        if (q > nmax - 1) q = nmax - 1;
                        u[j] = (uint8_t) (q + nmax);
                        sumlx += x[j] * (float) q;
                        suml2 += (float) (q * q);
                    }
                    best_scale = suml2 > 0.f ? sumlx / suml2 : 0.f;
                    float best = best_scale * sumlx;
                    for (int is = -9; is <= 9; ++is) {
                        if (is == 0) continue;
                        iscale = -((float) nmax + 0.1f * (float) is) / mx;
                        sumlx = suml2 = 0.f;
                        for (int j = 0; j < 32; ++j) {
                            int q = nearest_i(iscale * x[j]);
                            if (q < -nmax) q = -nmax;
                            if (q > nmax - 1) q = nmax - 1;
                            sumlx += x[j] * (float) q;
                            suml2 += (float) (q * q);
                        }
                        if (suml2 > 0.f && sumlx * sumlx > best * suml2) {
                            for (int j = 0; j < 32; ++j) {
                                int q = nearest_i(iscale * x[j]);
                                if (q < -nmax) q = -nmax;
                                if (q > nmax - 1) q = nmax - 1;
                                u[j] = (uint8_t) (q + nmax);
                            }
                            best_scale = sumlx / suml2;
                            best = best_scale * sumlx;
                        }
                    }
                }
                const uint16_t out_dh = __builtin_bit_cast(uint16_t, (_Float16) best_scale);
                o[d_off + 4 * l + 2 * half] = (uint8_t) (out_dh & 0xffu);
                o[d_off + 4 * l + 2 * half + 1] = (uint8_t) (out_dh >> 8);
                for (int j = 0; j < 32; ++j) {
                    const int sb = half * 2 + j / 16, k = diag ? (l - j) & 15 : j & 15;
                    const uint8_t qlo = u[j] & 15u;
                    if (sb & 1) o[512 * half + 16 * l + k] |= (uint8_t) (qlo << 4);
                    else o[512 * half + 16 * l + k] |= qlo;
                    if (bits == 5) hi5[half] |= ((uint32_t) ((u[j] >> 4) & 1u)) << (((sb & 1) << 4) + k);
                    else if (bits == 6) hi6[sb] |= ((uint32_t) ((u[j] >> 4) & 3u)) << (2 * k);
                }
            }
            if (bits == 5) {
                std::memcpy(o + 1024 + 4 * l, &hi5[0], 4);
                std::memcpy(o + 1152 + 4 * l, &hi5[1], 4);
            } else if (bits == 6) {
                std::memcpy(o + 1024 + 16 * l, hi6, 16);
            }
        }
    return out;
}

}  // namespace hcx
}  // namespace
