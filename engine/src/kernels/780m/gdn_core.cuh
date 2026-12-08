// The recurrence of a decode window on the Radeon 780M (gfx1103): what gdn.cu and mixer.cu share.
#pragma once
#include "strata/kernels/gdn_780m.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace strata::kernels {
namespace {

// An accepted row changes the state S only by a factor and a product of two vectors, S' = g S + k (x) delta, so accepted rows are kept as such pairs and
// merged into S now and then. The window never holds S in registers: it streams once over its 128 rows and sums S[r][c] k_t[r] and S[r][c] q_t[r] for all
// its rows t. What the pairs and the window's own earlier rows add to these sums is a product of their delta[c] with k_j . k_t or k_j . q_t, which is one
// number per head.
#define GDN_GLOBAL __attribute__((address_space(1)))
constexpr int P_MAX = 32;
typedef float Four __attribute__((ext_vector_type(4)));
// a float (or four) of the lane: uniform base in scalar registers, 32-bit offset of the lane in one vector register
template<class V = float>
__device__ __forceinline__ V ld(const float* base, unsigned off) { return *(const V GDN_GLOBAL*) ((const char GDN_GLOBAL*) base + (size_t) off); }
__device__ __forceinline__ void st(float* base, unsigned off, float x) { __builtin_nontemporal_store(x, (float GDN_GLOBAL*) ((char GDN_GLOBAL*) base + (size_t) off)); }
// bypasses scalar K$ and vector L1 so values written by a prior kernel in the same HIP graph or by sibling work-groups are always fresh
__device__ __forceinline__ float one(const float* p) { return __builtin_nontemporal_load((const float GDN_GLOBAL*) p); }

// the dot product of two vectors of 128, of which every lane has four entries
__device__ __forceinline__ float dot128(Four x, Four y) {
#pragma clang fp contract(off)
    float d = fmaf(x[3], y[3], fmaf(x[2], y[2], fmaf(x[1], y[1], x[0] * y[0])));
#pragma unroll
    for (int i = 16; i; i >>= 1) d += __shfl_xor_sync(0xffffffffu, d, i, 32);
    return d;
}

struct Where { int head, kh, hk, hv; unsigned off; };

// S = G S + sum over the pending pairs, for the lane's column
__device__ __forceinline__ void merge_rows(float* state, const Where& w, int p, const Gdn780mBank& b) {
    float d[P_MAX], G = 1.0f;
    for (int j = p - 1; j >= 0; --j) {      // the factor of a pair is the product of the later g
        d[j] = G * ld(b.delta + ((size_t) j * w.hv + w.head) * 128, w.off);
        G *= one(b.g + (size_t) j * w.hv + w.head);
    }
    float* row = state + (size_t) w.head * 128;
    const size_t stride = (size_t) w.hv * 128;
    for (int r = 0; r < 128; r += 16) {
        asm volatile("" : "+s"(row));
        float s[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) s[i] = __builtin_nontemporal_load((const float GDN_GLOBAL*) ((const char GDN_GLOBAL*) (row + i * stride) + (size_t) w.off));
#pragma unroll
        for (int i = 0; i < 16; ++i) s[i] *= G;
        for (int j = 0; j < p; ++j) {
            const float* k = b.k + ((size_t) j * w.hk + w.kh) * 128 + r;
            const float dj = d[j];
#pragma unroll
            for (int i = 0; i < 16; ++i) s[i] = fmaf(one(k + i), dj, s[i]);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) st(row + i * stride, w.off, s[i]);
        row += 16 * stride;
    }
}

// One value head of a window: 128 lanes, `col` the lane.  sums: shared memory.  wait(): called when nothing that other work-groups of the same launch make has been read yet; EARLY: the first rows of S are on their way then.
// put(t, v): the output of row t for this lane.
template<int T, bool EARLY, class Wait, class Put>
__device__ __forceinline__ void window_head(int head, int col, float (&sums)[T][4], float* state, const float* h, int C, const float* gate, const float* beta, const float* z, const float* gamma, float eps,
                                            int hk, int hv, const Gdn780mControl* ctl, Gdn780mBank b0, Gdn780mBank b1, const Wait& wait, const Put& put) {
    const int kh = head % hk;
    const Where w{head, kh, hk, hv, 4u * col};
    const unsigned off4 = 16u * (col & 31);
    const volatile int* cv = (const volatile int*) ctl;
    const int p_in = __builtin_amdgcn_readfirstlane(cv[0]);
    const int merge = __builtin_amdgcn_readfirstlane(cv[1]);
    const int bank = __builtin_amdgcn_readfirstlane(cv[2]);
    const Gdn780mBank rd = bank ? b1 : b0, wr = (bank ^ merge) ? b1 : b0;

    // one pass over S; stage k and q into LDS via coherent vector loads (avoids stale RDNA3 scalar K$ inside HIP graphs)
    __shared__ float sk[T][128], sq[T][128];
    constexpr int L = 8, SUB = T <= 4 ? 8 : 4;
    float a[T], b[T];
#pragma unroll
    for (int t = 0; t < T; ++t) a[t] = b[t] = 0.0f;
    float* row = state + (size_t) head * 128;
    const size_t stride = (size_t) hv * 128;
    auto fetch = [&](float (&s)[L]) {
#pragma unroll
        for (int i = 0; i < L; ++i) s[i] = __builtin_nontemporal_load((const float GDN_GLOBAL*) ((const char GDN_GLOBAL*) (row + i * stride) + (size_t) w.off));
        row += L * stride;
        asm volatile("" : "+s"(row));
    };
    float s[L], next[L];
    if constexpr (EARLY) fetch(next);
    wait();
    if constexpr (EARLY) asm volatile("" : "+s"(h), "+s"(gate), "+s"(beta));
    const float* q0 = h + (size_t) kh * 128;
    const float* k0 = h + (size_t) (hk + kh) * 128;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        sk[t][col] = one(k0 + (size_t) t * C + col);
        sq[t][col] = one(q0 + (size_t) t * C + col);
    }
    __syncthreads();
    Four nk[T], nq[T];
    const int base4 = 4 * (col & 31);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        nk[t] = {sk[t][base4], sk[t][base4 + 1], sk[t][base4 + 2], sk[t][base4 + 3]};
        nq[t] = {sq[t][base4], sq[t][base4 + 1], sq[t][base4 + 2], sq[t][base4 + 3]};
    }

    if constexpr (!EARLY) fetch(next);
    if (merge) {
        // Fused merge + dot: update S = Gm * S + sum_{j=0..p_in-1} k_j d_j^T in one pass and dot S_new with k_t, q_t
        // in the exact same r=0..127 order as a non-merge round; then t=0..T-1 run against S_new with p=0.
        float dm[P_MAX], Gm = 1.0f;
        for (int j = p_in - 1; j >= 0; --j) {
            dm[j] = Gm * ld(rd.delta + ((size_t) j * hv + head) * 128, w.off);
            Gm *= one(rd.g + (size_t) j * hv + head);
        }
        float* wrow = state + (size_t) head * 128;
        for (int r = 0; r < 128; r += L) {
#pragma unroll
            for (int i = 0; i < L; ++i) s[i] = next[i];
            if (r + L < 128) fetch(next);
#pragma unroll
            for (int i = 0; i < L; ++i) s[i] *= Gm;
            for (int j = 0; j < p_in; ++j) {
                const float* kj = rd.k + ((size_t) j * hk + kh) * 128 + r;
                const float dj = dm[j];
#pragma unroll
                for (int i = 0; i < L; ++i) s[i] = fmaf(one(kj + i), dj, s[i]);
            }
#pragma unroll
            for (int i = 0; i < L; ++i) st(wrow + i * stride, w.off, s[i]);
            wrow += L * stride;
            asm volatile("" : "+s"(wrow));
#pragma unroll
            for (int i0 = 0; i0 < L; i0 += SUB) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
#pragma unroll
                    for (int i = 0; i < SUB; ++i)
                        a[t] = fmaf(s[i0 + i], sk[t][r + i0 + i], a[t]),
                        b[t] = fmaf(s[i0 + i], sq[t][r + i0 + i], b[t]);
                }
                asm volatile("" : "+v"(a[0]), "+v"(b[T - 1]));
            }
        }
    } else {
        for (int r = 0; r < 128; r += L) {
#pragma unroll
            for (int i = 0; i < L; ++i) s[i] = next[i];
            if (r + L < 128) fetch(next);      // ask for the next rows before computing on these
#pragma unroll
            for (int i0 = 0; i0 < L; i0 += SUB) {
#pragma unroll
                for (int t = 0; t < T; ++t) {
#pragma unroll
                    for (int i = 0; i < SUB; ++i)
                        a[t] = fmaf(s[i0 + i], sk[t][r + i0 + i], a[t]),
                        b[t] = fmaf(s[i0 + i], sq[t][r + i0 + i], b[t]);
                }
                asm volatile("" : "+v"(a[0]), "+v"(b[T - 1]));
            }
        }
    }

    // Strict T-invariant accumulation: for each row t, walk prior tokens strictly right-to-left (i = t-1..0, then j = p-1..0),
    // executing the exact same dot128, G_cur *= g, and fmaf sequence as T=1 with p+t pending pairs.
    const int p = merge ? 0 : p_in;
    float out[T], d_raw[T], g_raw[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const size_t at = (size_t) t * hv + head;
        const float g = __expf(one(gate + at));
        float G_cur = 1.0f, sum_k = 0.0f, sum_q = 0.0f;
#pragma unroll
        for (int i = t - 1; i >= 0; --i) {
            const float di = G_cur * d_raw[i];
            sum_k = fmaf(dot128(nk[i], nk[t]), di, sum_k);
            sum_q = fmaf(dot128(nk[i], nq[t]), di, sum_q);
            G_cur *= g_raw[i];
        }
        for (int j = p - 1; j >= 0; --j) {
            const Four kj = ld<Four>(rd.k + ((size_t) j * hk + kh) * 128, off4);
            const float dj = G_cur * ld(rd.delta + ((size_t) j * hv + head) * 128, w.off);
            sum_k = fmaf(dot128(kj, nk[t]), dj, sum_k);
            sum_q = fmaf(dot128(kj, nq[t]), dj, sum_q);
            G_cur *= one(rd.g + (size_t) j * hv + head);
        }
        const float kv = fmaf(G_cur, a[t], sum_k);
        const float o0 = fmaf(G_cur, b[t], sum_q);
        const float delta = (ld(h + (size_t) t * C + (size_t) 2 * hk * 128 + (size_t) head * 128, w.off) - g * kv) * one(beta + at);
        const float o = fmaf(g, o0, dot128(nk[t], nq[t]) * delta);
        d_raw[t] = delta;
        g_raw[t] = g;
        const size_t dest = (size_t) p + t;
        if (head < hk) st(wr.k + (dest * hk + head) * 128, w.off, sk[t][col]);
        st(wr.delta + (dest * hv + head) * 128, w.off, delta);
        if (col == 0) st(wr.g, 4u * (unsigned) (dest * hv + head), g);
        out[t] = o * rsqrtf(128.0f);
        float ss = out[t] * out[t];
#pragma unroll
        for (int i = 16; i; i >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, i, 32);
        if ((col & 31) == 0) sums[t][col / 32] = ss;
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float ss = sums[t][0] + sums[t][1] + sums[t][2] + sums[t][3];
        const size_t at = ((size_t) t * hv + head) * 128;
        const float v = out[t] * rsqrtf(ss / 128.0f + eps) * ld(gamma, w.off) * (1.0f / (1.0f + __expf(-ld(z + at, w.off))));
        put(t, v);
    }
}

}  // namespace
}  // namespace strata::kernels
