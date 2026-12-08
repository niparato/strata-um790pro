// Q5_K and Q6_K matrix-vector products for the Radeon 780M (gfx1103): y = W x for 1 to 8 columns of q8_1 activations.
//
// One lane computes one output row, so nothing is reduced and there is no shared memory and no barrier. The activations are
// the same for all 32 lanes: they go through the scalar unit into SGPRs, which v_dot4_i32_iu8 takes as an operand. What is
// left is the weight read, in the order the memory likes: tiles of 32 rows, 16 bytes a lane and load, and past the L2 cache
// (non-temporal): a weight is read once a window, and letting it in throws out the activations.
#include "strata/kernels/dense56_780m.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <unordered_map>

namespace dense56 {

constexpr int Q8 = 8, Q4 = 12, Q5 = 13, Q6 = 14;     // ggml type ids
enum { OCC5 = 16 };   // experiment; bits 0 and 1: LOOK
constexpr int GROUP = 1 << 30, LOOK = 2;   // best or within 0.3 % for 1 to 8 columns

// Packed: the bytes of two blocks of 32 rows together (a pair), every 16 bytes of a block (a piece) for all 32 lanes side by side.
//   Q5_K, 11 pieces a block: d, dmin, scales as in the file | 1 low bit of every code (qh) | 4 high bits (qs)
//   Q6_K, first the two fp16 scales d of each lane, then 13 pieces a block: 4 high bits (ql) | 2 low bits (qh) | scales
// The bits of a code are shared out so that a mask puts it at the top of a byte, and Q6_K codes are stored as signed numbers, c - 32: the dot
// product takes a code as it is, 8 or 4 times as large.
constexpr int pieces(int type) { return type == Q8 ? 17 : type == Q4 ? 9 : type == Q5 ? 11 : 13; }
constexpr size_t pair_bytes(int type) { return type == Q8 ? 2 * 32 * 272 : type == Q4 ? 2 * 32 * 144 : type == Q5 ? 2 * 32 * 176 : 2 * 32 * 210; }

#define GLOBAL __attribute__((address_space(1)))
#define CONST __attribute__((address_space(4)))   // loads from here are scalar loads
using Bytes = const uint8_t GLOBAL*;
typedef unsigned V4 __attribute__((ext_vector_type(4)));
typedef V4 V4u __attribute__((aligned(2)));
typedef int V8 __attribute__((ext_vector_type(8)));
typedef V8 V8u __attribute__((aligned(4)));

template <bool SIGNED = true>
__device__ __forceinline__ int dot(int w, int x, int acc) { return __builtin_amdgcn_sudot4(SIGNED, w, true, x, acc, false); }
__device__ __forceinline__ float half_lo(unsigned v) { return (float) __builtin_bit_cast(_Float16, (uint16_t) v); }
__device__ __forceinline__ unsigned byte_of(unsigned v, int i) { return (v >> (8 * i)) & 0xff; }
// Left alone, the compiler computes the inputs of all steps of a block first and runs out of registers. After this v is
// something it cannot know before the statements above are done.
#define AFTER(v) asm volatile("" : "+v"(v))

struct Sum {   // a running sum and what its additions rounded away: the kernels this replaces add over a tree, which a lane cannot
    float hi = 0, lo = 0;
    __device__ __forceinline__ void add(float v, float v_lo = 0) {
#pragma clang fp reassociate(off) contract(off)
        const float s = hi + v, t = s - hi;
        lo += v_lo + ((hi - (s - t)) + (v - t));
        hi = s;
    }
    __device__ __forceinline__ void add_product(float a, float b) { const float p = a * b; add(p, fmaf(a, b, -p)); }
};

__device__ __forceinline__ V4 piece(Bytes p, int k) { return __builtin_nontemporal_load((const V4 GLOBAL*) (p + 512 * k)); }   // the k-th 16 bytes of this lane's block

// where a pair of blocks is: tiles in groups of `group`; a group has all its tiles' first pairs, then all second ones, ...
__device__ __forceinline__ size_t pair_at(int tile, int tiles, int step, int steps, int group) {
    const int first = tile / group * group, size = tiles - first < group ? tiles - first : group;
    return (size_t) first * steps + (size_t) step * size + (tile - first);
}

template <int T, int NC, int G, int O>
__device__ __forceinline__ void tile_rows(int tile, const uint8_t* __restrict__ w, const int* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    constexpr int AHEAD = O & 3;   // how many stages ahead of its use a piece is loaded
    const int lane = threadIdx.x, nsb = n_in / 256, nb = n_in / 32;
    const auto xs = (const int CONST*) x;
    if constexpr (O & OCC5) asm volatile("" ::: "v199");
    Sum acc[NC];
    if constexpr (T == Q8) {
#pragma clang loop unroll(disable)
        for (int sb = 0; sb < nsb; ++sb) {
            const Bytes base = (Bytes) w + pair_at(tile, (n_out + 31) / 32, sb >> 1, nsb / 2, G) * pair_bytes(Q8);
            Bytes bp = base + (sb & 1) * (512 * 17) + 16 * lane;
            const V4 sc = piece(bp, 0);
            V4 qw[3][2];
            float a[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) a[c] = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int c = 0; c < NC; ++c) AFTER(a[c]);
                AFTER(bp);
#pragma unroll
                for (int s = 0; s < 8; ++s)
                    if ((s <= AHEAD ? 0 : s - AHEAD) == j) {
                        qw[s % 3][0] = piece(bp, 1 + 2 * s);
                        qw[s % 3][1] = piece(bp, 2 + 2 * s);
                    }
                AFTER(qw[j % 3][0]); AFTER(qw[j % 3][1]);
                const float wd = half_lo(sc[j >> 1] >> (16 * (j & 1)));
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int CONST* xb = xs + (c * nb + sb * 8 + j) * 9;
                    const V8 xq = *(const V8u CONST*) (xb + 1);
                    int dp = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        dp = dot(qw[j % 3][0][k], xq[k], dp);
                        dp = dot(qw[j % 3][1][k], xq[4 + k], dp);
                    }
                    a[c] = fmaf(wd * half_lo(xb[0]), (float) dp, a[c]);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c].add(a[c]);
        }
        const int row = tile * 32 + lane;
        if (row < n_out)
#pragma unroll
            for (int c = 0; c < NC; ++c) ((float GLOBAL*) y)[(size_t) c * n_out + row] = acc[c].hi + acc[c].lo;
        return;
    }
#pragma clang loop unroll(disable)
    for (int sb = 0; sb < nsb; ++sb) {
        const Bytes base = (Bytes) w + pair_at(tile, (n_out + 31) / 32, sb >> 1, nsb / 2, G) * pair_bytes(T);
        Bytes bp = base + (T == Q6 ? 128 : 0) + (sb & 1) * (512 * pieces(T)) + 16 * lane;
        V4 lo[2], hi[4][2];   // lo: the low bits, of Q6_K those of one half of the block; hi: the high bits of the two steps of a stage
        const V4 h = piece(bp, (T == Q4 || T == Q5) ? 0 : 12);
        unsigned sc[2], mn[2];   // Q4_K / Q5_K: the 8 scales and minimums, a byte each
        float d, dm = 0;
        if constexpr (T == Q4 || T == Q5) {
            sc[0] = h[1] & 0x3f3f3f3f, sc[1] = (h[3] & 0x0f0f0f0f) | ((h[1] >> 2) & 0x30303030);
            mn[0] = h[2] & 0x3f3f3f3f, mn[1] = ((h[3] >> 4) & 0x0f0f0f0f) | ((h[2] >> 2) & 0x30303030);
            d = (T == Q4 ? 1.0f : 0.125f) * half_lo(h[0]), dm = half_lo(h[0] >> 16);
        } else {
            d = 0.25f * half_lo(((const unsigned GLOBAL*) base)[lane] >> (16 * (sb & 1)));
        }
        int sums[(NC + 3) / 4];   // Q4_K / Q5_K: lane 8 c + j adds up the activations of column c in step j, for all lanes
        if constexpr (T == Q4 || T == Q5)
#pragma unroll
            for (int g = 0; g < (NC + 3) / 4; ++g) {
                const int c = 4 * g + (lane >> 3);
                const V8 xq = *(const V8u GLOBAL*) ((const int GLOBAL*) x + ((c < NC ? c : 0) * nb + sb * 8 + (lane & 7)) * 9 + 1);
                int sum = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sum = dot(0x01010101, xq[k], sum);
                sums[g] = __builtin_bit_cast(int, (float) sum);
            }
        float a[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) a[c] = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // a stage: 16 bytes of high bits twice, which hold the codes of two steps
#pragma unroll
            for (int c = 0; c < NC; ++c) AFTER(a[c]);
            AFTER(bp);
#pragma unroll
            for (int s = 0; s < 4; ++s)
                if ((s <= AHEAD ? 0 : s - AHEAD) == i) {
                    const int first = T == Q4 ? 1 + 2 * s : T == Q5 ? 3 + 2 * s : 2 * s;
                    hi[s][0] = piece(bp, first), hi[s][1] = piece(bp, first + 1);
                }
            if constexpr (T == Q5) { if (i == 0) { lo[0] = piece(bp, 1); lo[1] = piece(bp, 2); } }
            else if constexpr (T == Q6) { if ((i & 1) == 0) { lo[0] = piece(bp, 8 + i); lo[1] = piece(bp, 9 + i); } }
#pragma unroll
            for (int u = 0; u < 2; ++u) {   // a step: 32 values
                const int bit = (T == Q4 || T == Q5) ? 2 * i + u : (i & 1) + 2 * u, j = (T == Q4 || T == Q5) ? bit : 4 * (i >> 1) + bit;   // (the place in a byte of lo, the block of activations)
#pragma unroll
                for (int c = 0; c < NC; ++c) AFTER(a[c]);
                AFTER(hi[i][0]); AFTER(hi[i][1]);
                int wv[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const unsigned v = hi[i][k >> 2][k & 3];
                    if constexpr (T == Q4) {
                        wv[k] = (int) ((u ? v >> 4 : v) & 0x0f0f0f0f);
                    } else {
                        const unsigned l = lo[k >> 2][k & 3];
                        const unsigned low = T == Q5 ? (bit <= 3 ? l << (3 - bit) : l >> (bit - 3)) & 0x08080808 : (bit == 0 ? l << 2 : l >> (2 * bit - 2)) & 0x0c0c0c0c;
                        wv[k] = (int) (((u ? v : v << 4) & 0xf0f0f0f0) | low);
                    }
                }
                if constexpr (T == Q4 || T == Q5) {
                    const float ds = d * (float) byte_of(sc[j >> 2], j & 3), ms = dm * (float) byte_of(mn[j >> 2], j & 3);   // 17 bits each: exact
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const int CONST* xb = xs + (c * nb + sb * 8 + j) * 9;
                        const V8 xq = *(const V8u CONST*) (xb + 1);
                        int s = 0;
#pragma unroll
                        for (int k = 0; k < 8; ++k) s = dot<false>(wv[k], xq[k], s);
                        const float sum = __builtin_bit_cast(float, __builtin_amdgcn_readlane(sums[c >> 2], 8 * (c & 3) + j));
                        a[c] = fmaf(half_lo(xb[0]), fmaf(ds, (float) s, -(ms * sum)), a[c]);
                    }
                } else {   // the first and the last 16 values have a scale of their own
                    const unsigned sw = h[j >> 1] >> (16 * (j & 1));
                    const int sc0 = (int8_t) sw, sc1 = (int8_t) (sw >> 8);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const int CONST* xb = xs + (c * nb + sb * 8 + j) * 9;
                        const V8 xq = *(const V8u CONST*) (xb + 1);
                        int s0 = 0, s1 = 0;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            s0 = dot(wv[k], xq[k], s0);
                            s1 = dot(wv[4 + k], xq[4 + k], s1);
                        }
                        a[c] = fmaf(half_lo(xb[0]), (float) (__mul24(s0, sc0) + __mul24(s1, sc1)), a[c]);   // 26 bits with two zeros at the end: exact
                    }
                }
            }
            if ((T == Q4 || T == Q5) && (i & 1))
#pragma unroll
                for (int c = 0; c < NC; ++c) { acc[c].add(a[c]); a[c] = 0; }
        }
        if (T == Q6)
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c].add_product(d, a[c]);
    }
    const int row = tile * 32 + lane;
    if (row < n_out)
#pragma unroll
        for (int c = 0; c < NC; ++c) ((float GLOBAL*) y)[(size_t) c * n_out + row] = acc[c].hi + acc[c].lo;
}

template <int T, int NC, int G, int O>
__global__ void __launch_bounds__(32) tile_kernel(const uint8_t* __restrict__ w, const int* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    tile_rows<T, NC, G, O>(blockIdx.x, w, x, y, n_in, n_out);
}

// Up to three matrices that read the same activations in one launch: the first of type T0, the others of type T1.
struct Part { const uint8_t* w; float* y; int n_out, tiles; };
template <int T0, int T1, int NC, int G, int O>
__global__ void __launch_bounds__(32) tile_kernel_n(Part a, Part b, Part c, const int* __restrict__ x, int n_in) {
    int tile = blockIdx.x;
    if (tile < a.tiles) return tile_rows<T0, NC, G, O>(tile, a.w, x, a.y, n_in, a.n_out);
    tile -= a.tiles;
    const bool third = tile >= b.tiles;
    if (third) tile -= b.tiles;
    tile_rows<T1, NC, G, O>(tile, third ? c.w : b.w, x, third ? c.y : b.y, n_in, third ? c.n_out : b.n_out);
}

// GGUF blocks -> packed, one work-group a tile; rows behind the last are zeros
template <int T>
__global__ void __launch_bounds__(32) pack_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int n_in, int n_out, int group) {
    const int lane = threadIdx.x, tile = blockIdx.x, nsb = n_in / 256, row = tile * 32 + lane;
    for (int sb = 0; sb < nsb; ++sb) {
        uint8_t* const base = dst + pair_at(tile, (n_out + 31) / 32, sb >> 1, nsb / 2, group) * pair_bytes(T);
        if constexpr (T == Q8) {
            const Bytes s = (Bytes) src + ((size_t) row * nsb + sb) * 272;
            uint16_t ds[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const Bytes bj = s + 34 * j;
                ds[j] = row < n_out ? *(const uint16_t GLOBAL*) bj : (uint16_t) 0;
                const V4 q0 = row < n_out ? (V4) * (const V4u GLOBAL*) (bj + 2) : (V4) (0u);
                const V4 q1 = row < n_out ? (V4) * (const V4u GLOBAL*) (bj + 18) : (V4) (0u);
                *(V4*) (base + (sb & 1) * (512 * 17) + 512 * (1 + 2 * j) + 16 * lane) = q0;
                *(V4*) (base + (sb & 1) * (512 * 17) + 512 * (2 + 2 * j) + 16 * lane) = q1;
            }
            V4 sc_v;
            __builtin_memcpy(&sc_v, ds, 16);
            *(V4*) (base + (sb & 1) * (512 * 17) + 16 * lane) = sc_v;
            continue;
        }
        const Bytes s = (Bytes) src + ((size_t) row * nsb + sb) * (T == Q4 ? 144 : T == Q5 ? 176 : 210);
        V4 q[pieces(T)];
#pragma unroll
        for (int k = 0; k < pieces(T); ++k) q[k] = row < n_out ? (V4) * (const V4u GLOBAL*) (s + 16 * k) : (V4) (0u);
        if constexpr (T == Q4) {
            // Q4_K is already 9 x 16-byte pieces: d/dmin/scales[12], then qs[128]
        } else if constexpr (T == Q5) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const unsigned h = q[1 + (k >> 2)][k & 3];   // bit j of a byte: the high bit of the code in step j
                unsigned low = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned v = q[3 + 2 * i + (k >> 2)][k & 3], l[2] = {v & 0x0f0f0f0f, (v >> 4) & 0x0f0f0f0f};
                    unsigned top = 0;
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const unsigned h1 = (h >> (2 * i + u)) & 0x01010101;
                        top |= ((h1 << 3) | ((l[u] >> 1) & 0x07070707)) << (4 * u);
                        low |= (l[u] & 0x01010101) << (2 * i + u);
                    }
                    q[3 + 2 * i + (k >> 2)][k & 3] = top;
                }
                q[1 + (k >> 2)][k & 3] = low;
            }
        } else {
            ((uint16_t*) base)[2 * lane + (sb & 1)] = row < n_out ? *(const uint16_t GLOBAL*) (s + 208) : (uint16_t) 0;
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const unsigned h = q[8 + 2 * n + (k >> 2)][k & 3];
                    unsigned low = 0;
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        const unsigned v = q[4 * n + 2 * m + (k >> 2)][k & 3], l[2] = {v & 0x0f0f0f0f, (v >> 4) & 0x0f0f0f0f};
                        unsigned top = 0;
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const unsigned h2 = ((h >> (2 * m + 4 * u)) & 0x03030303) ^ 0x02020202;
                            top |= ((h2 << 2) | ((l[u] >> 2) & 0x03030303)) << (4 * u);
                            low |= (l[u] & 0x03030303) << (2 * m + 4 * u);
                        }
                        q[4 * n + 2 * m + (k >> 2)][k & 3] = top;
                    }
                    q[8 + 2 * n + (k >> 2)][k & 3] = low;
                }
        }
#pragma unroll
        for (int k = 0; k < pieces(T); ++k) *(V4*) (base + (T == Q6 ? 128 : 0) + (sb & 1) * (512 * pieces(T)) + 512 * k + 16 * lane) = q[k];
    }
}

inline bool dense8_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_780M_DENSE8"); return v != nullptr && v[0] == '1'; }();
    return on;
}
inline bool covered(int type, int n_in) { return (type == Q4 || type == Q5 || type == Q6 || (type == Q8 && dense8_on())) && n_in % 512 == 0; }
inline size_t packed_bytes(int type, int n_in, int n_out) { return (size_t) ((n_out + 31) / 32) * (n_in / 512) * pair_bytes(type); }

inline void pack(int type, const void* gguf, void* dst, int n_in, int n_out, int group, cudaStream_t s) {
    const auto* g = static_cast<const uint8_t*>(gguf);
    auto* d = static_cast<uint8_t*>(dst);
    if (type == Q8) pack_kernel<Q8><<<(n_out + 31) / 32, 32, 0, s>>>(g, d, n_in, n_out, group);
    else if (type == Q4) pack_kernel<Q4><<<(n_out + 31) / 32, 32, 0, s>>>(g, d, n_in, n_out, group);
    else if (type == Q5) pack_kernel<Q5><<<(n_out + 31) / 32, 32, 0, s>>>(g, d, n_in, n_out, group);
    else pack_kernel<Q6><<<(n_out + 31) / 32, 32, 0, s>>>(g, d, n_in, n_out, group);
}

template <int G, int O>
void launch(int type, const void* weights, const void* xq, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const int*>(xq);
    const unsigned tiles = (n_out + 31) / 32;
    switch (ncols + (type == Q8 ? 24 : type == Q6 ? 16 : type == Q5 ? 8 : 0)) {
#define CASE(NC)                                                                                       \
    case NC: tile_kernel<Q4, NC, G, O><<<tiles, 32, 0, s>>>(w, x, y, n_in, n_out); break;              \
    case NC + 8: tile_kernel<Q5, NC, G, O><<<tiles, 32, 0, s>>>(w, x, y, n_in, n_out); break;          \
    case NC + 16: tile_kernel<Q6, NC, G, O><<<tiles, 32, 0, s>>>(w, x, y, n_in, n_out); break;         \
    case NC + 24: tile_kernel<Q8, NC, G, O><<<tiles, 32, 0, s>>>(w, x, y, n_in, n_out); break;
        CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
    }
}

template <int T0, int T1, int G, int O>
void launch_n(const Part* p, int n, const void* xq, int n_in, int ncols, cudaStream_t s) {
    const Part none{nullptr, nullptr, 0, 0}, c = n > 2 ? p[2] : none;
    const auto* x = static_cast<const int*>(xq);
    const unsigned tiles = p[0].tiles + p[1].tiles + c.tiles;
    switch (ncols) {
#define CASE(NC) case NC: tile_kernel_n<T0, T1, NC, G, O><<<tiles, 32, 0, s>>>(p[0], p[1], c, x, n_in); break;
        CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
    }
}

}  // namespace dense56

#if defined(STRATA_780M)   // (kbench takes the kernels alone)
#include "strata/kernels/trellis_file.hpp"

#include <string>

namespace strata::kernels {
namespace {
struct Packed { void* data; int type, n_in, n_out; float base; };   // type over 100: the trellis format type - 100, and the base of its scales
constexpr int TRELLIS = 100;
std::unordered_map<const void*, Packed>& packed() { static std::unordered_map<const void*, Packed> m; return m; }   // by the GGUF blocks' address
}  // namespace

bool dense56_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_780M_DENSE56");
        cudaDeviceProp p{};
        return v != nullptr && v[0] == '1' && cudaGetDeviceProperties(&p, 0) == cudaSuccess && gfx_arch_is(p.gcnArchName, "gfx1103");
    }();
    return on;
}

bool dense56_pack(int type, const void* weights, int n_in, int n_out) {
    if (!dense56_enabled() || !dense56::covered(type, n_in) || packed().count(weights)) return false;
    void* p = nullptr;
    if (cudaMalloc(&p, dense56::packed_bytes(type, n_in, n_out)) != cudaSuccess) { (void) cudaGetLastError(); return false; }   // native_mmvq reads the GGUF blocks then
    dense56::pack(type, weights, p, n_in, n_out, dense56::GROUP, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) throw std::runtime_error("STRATA_780M_DENSE56: packing a matrix failed");
    packed()[weights] = {p, type, n_in, n_out, 0};
    return true;
}

bool trellis_dense_pack(const std::string& name, const void* weights, int n_in, int n_out) {
    static TrellisFile* const file = [] { const char* path = std::getenv("STRATA_780M_TRELLIS"); return path && *path ? new TrellisFile(path) : nullptr; }();
    if (file == nullptr || !file->has(name)) return false;
    if (packed().count(weights)) throw std::runtime_error("STRATA_780M_TRELLIS: " + name + " is packed already");
    const TrellisMatrix m = file->load(name, n_in, n_out);
    packed()[weights] = {const_cast<void*>(m.tiles), TRELLIS + m.f, n_in, n_out, m.base};
    return true;
}

bool trellis_dense_find(const void* weights, int n_in, int n_out, TrellisMatrix& m) {
    const auto it = packed().find(weights);
    if (it == packed().end() || it->second.type <= TRELLIS || it->second.n_in != n_in || it->second.n_out != n_out) return false;
    m = {it->second.data, nullptr, n_out, it->second.type - TRELLIS, it->second.base};
    return true;
}

void dense56_unpack(const void* weights) {
    const auto it = packed().find(weights);
    if (it == packed().end()) return;
    (void) cudaFree(it->second.data);
    packed().erase(it);
}

bool dense56_mmvq(const void* weights, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    const auto it = packed().find(weights);
    if (it == packed().end() || it->second.n_in != n_in || it->second.n_out != n_out) return false;
    if (it->second.type > TRELLIS) {
        for (int c = 0; c < ncols; c += 8) {
            const TrellisMatrix m{it->second.data, y + (size_t) c * n_out, n_out, it->second.type - TRELLIS, it->second.base};
            if (!trellis_mmvq(&m, 1, (const uint8_t*) xq + (size_t) c * (n_in / 32) * 36, n_in, ncols - c < 8 ? ncols - c : 8, stream)) throw std::runtime_error("STRATA_780M_TRELLIS: a launch failed");
        }
        return true;
    }
    for (int c = 0; c < ncols; c += 8)
        dense56::launch<dense56::GROUP, dense56::LOOK>(it->second.type, it->second.data, (const uint8_t*) xq + (size_t) c * (n_in / 32) * 36, y + (size_t) c * n_out, n_in, n_out,
                                       ncols - c < 8 ? ncols - c : 8, (cudaStream_t) stream);
    return true;
}

bool dense56_mmvq_n(const Dense56Out* m, int n, const void* xq, int n_in, int ncols, void* stream) {
    if (n < 2 || n > 3 || ncols > 8) return false;
    dense56::Part p[3];
    TrellisMatrix t[3];
    int type[3], trellis = 0;
    for (int i = 0; i < n; ++i) {
        const auto it = packed().find(m[i].weights);
        if (it == packed().end() || it->second.n_in != n_in || it->second.n_out != m[i].n_out) return false;
        p[i] = {(const uint8_t*) it->second.data, m[i].y, m[i].n_out, (m[i].n_out + 31) / 32};
        type[i] = it->second.type;
        t[i] = {it->second.data, m[i].y, m[i].n_out, type[i] - TRELLIS, it->second.base};
        trellis += type[i] > TRELLIS;
    }
    if (trellis) return trellis == n && trellis_mmvq(t, n, xq, n_in, ncols, stream);   // (a mixture is launched one by one)
    if (type[0] == dense56::Q8 && type[1] == dense56::Q8 && type[n - 1] == dense56::Q8) {
        dense56::launch_n<dense56::Q8, dense56::Q8, dense56::GROUP, dense56::LOOK>(p, n, xq, n_in, ncols, (cudaStream_t) stream);
        return true;
    }
    if (type[0] == dense56::Q4 && type[1] == dense56::Q4 && type[n - 1] == dense56::Q4) {
        dense56::launch_n<dense56::Q4, dense56::Q4, dense56::GROUP, dense56::LOOK>(p, n, xq, n_in, ncols, (cudaStream_t) stream);
        return true;
    }
    if (type[0] == dense56::Q4 && type[1] == dense56::Q5 && type[n - 1] == dense56::Q5) {
        dense56::launch_n<dense56::Q4, dense56::Q5, dense56::GROUP, dense56::LOOK>(p, n, xq, n_in, ncols, (cudaStream_t) stream);
        return true;
    }
    if (type[0] == dense56::Q5 && type[1] == dense56::Q4 && type[n - 1] == dense56::Q4) {
        dense56::launch_n<dense56::Q5, dense56::Q4, dense56::GROUP, dense56::LOOK>(p, n, xq, n_in, ncols, (cudaStream_t) stream);
        return true;
    }
    if (type[0] == dense56::Q5 && type[1] == dense56::Q5 && type[n - 1] == dense56::Q5) {
        dense56::launch_n<dense56::Q5, dense56::Q5, dense56::GROUP, dense56::LOOK>(p, n, xq, n_in, ncols, (cudaStream_t) stream);
        return true;
    }
    if (type[1] != dense56::Q6 || type[n - 1] != dense56::Q6) return false;
    if (type[0] == dense56::Q5) dense56::launch_n<dense56::Q5, dense56::Q6, dense56::GROUP, dense56::LOOK>(p, n, xq, n_in, ncols, (cudaStream_t) stream);
    else dense56::launch_n<dense56::Q6, dense56::Q6, dense56::GROUP, dense56::LOOK>(p, n, xq, n_in, ncols, (cudaStream_t) stream);
    return true;
}

}  // namespace strata::kernels
#endif
