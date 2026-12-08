// The routed experts of a decode window on the Radeon 780M (gfx1103): gate/up IQ2_XXS or IQ2_S, down Q2_0.
//
// One lane computes one row of one expert, so the activations are the same in all 32 lanes of a wave: they go through the
// scalar unit into SGPRs, which v_dot4_i32_iu8 takes as an operand. Nothing is reduced across lanes and nothing waits: a wave
// asks for the next part of its weights before it works on the last one. An expert's weights are decoded once for all rows of
// the window that picked it.
#include "strata/kernels/experts_780m.hpp"
#include "shape.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cstring>
#include <type_traits>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

namespace strata::kernels {
namespace {

constexpr int N = shape780m::N, FF = shape780m::FF, GW = N / 512, GU_NT = 32 * GW;   // the model's n_embd and expert n_ff

// ---- memory: weights through global loads (an address read from a table would otherwise become a flat load, which also waits
// for the shared memory), everything uniform through scalar loads
#define GLOBAL_AS __attribute__((address_space(1)))
#define CONST_AS __attribute__((address_space(4)))
typedef uint32_t U4 __attribute__((ext_vector_type(4)));
typedef uint32_t U8 __attribute__((ext_vector_type(8)));
typedef uint32_t U16 __attribute__((ext_vector_type(16)));
typedef U4 U4a __attribute__((aligned(4)));
typedef U4 U4b __attribute__((aligned(2)));
typedef U8 U8a __attribute__((aligned(4)));
typedef U16 U16a __attribute__((aligned(4)));
using GB = const uint8_t GLOBAL_AS*;
using CI = const int CONST_AS*;
using CU = const uint32_t CONST_AS*;
using CL = const unsigned long long CONST_AS*;

__device__ __forceinline__ int dot(uint32_t a, uint32_t b, int acc) { return __builtin_amdgcn_sudot4(true, a, true, b, acc, false); }
__device__ __forceinline__ int mul24(int a, int b) { return ((a << 8) >> 8) * ((b << 8) >> 8); }   // v_mul_i32_i24: a full-rate instruction
__device__ __forceinline__ uint32_t join16(uint32_t lo, uint32_t hi) { return __builtin_amdgcn_alignbit(hi, lo, 16); }
__device__ __forceinline__ float half_to_float(uint32_t v) { return (float) __builtin_bit_cast(_Float16, (uint16_t) v); }
__device__ __forceinline__ void keep_order() { __builtin_amdgcn_sched_barrier(0); }
__device__ __forceinline__ void lds_barrier() {   // unlike __syncthreads it lets the weight loads stay in flight
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// p, in round c of a loop: the compiler may not see that the rounds read the same weights and keep them decoded for the next one
__device__ __forceinline__ GB again(GB p, int c) {
    unsigned long long v = (unsigned long long) p;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(v) : "s"(c));
#endif
    return (GB) v;
}

// ---- one value of all 32 lanes
#define DPP(v, c) __builtin_amdgcn_update_dpp(0, v, c, 0xf, 0xf, false)
#define HALVES(v) __builtin_amdgcn_permlanex16(0, v, 0x76543210, 0xfedcba98, false, false)
__device__ __forceinline__ int wave_sum(int v) {
    v += DPP(v, 0x161);
    v += DPP(v, 0x162);
    v += DPP(v, 0x164);
    v += DPP(v, 0x168);
    return v + HALVES(v);
}
__device__ __forceinline__ float wave_max(float v) {
#define MAX(o) v = fmaxf(v, __int_as_float(o))
    MAX(DPP(__float_as_int(v), 0x161));
    MAX(DPP(__float_as_int(v), 0x162));
    MAX(DPP(__float_as_int(v), 0x164));
    MAX(DPP(__float_as_int(v), 0x168));
    MAX(HALVES(__float_as_int(v)));
#undef MAX
    return v;
}

// ---- h between the two launches, 64 values: what down's scalar loads want. q holds each 16 values as a 4 x 4 transposed
// square, so that the dword q[j] meets (code dword >> 2 j) & 0x03030303; minus_sum takes the 1 off the codes 0..3.
struct HBlock {
    float d[2];
    int minus_sum[2];
    uint8_t q[64];
};
static_assert(sizeof(HBlock) == 80);

// ---- gate/up
template <int T> struct Fmt;
template <> struct Fmt<16> {   // IQ2_XXS: fp16 d, 8 x {4 grid indices, 4 x 7 sign bits and 4 bits of scale}
    static constexpr int BLOCK = 66, GRID = 256, SIGNS = 128;
    __device__ static const uint64_t* grid() { return iq2xxs_grid; }
};
template <> struct Fmt<22> {   // IQ2_S: fp16 d, 32 grid indices, 32 x 8 signs, 8 x 4 x 2 more index bits, 16 scales of 4 bits
    static constexpr int BLOCK = 82, GRID = 1024, SIGNS = 256;
    __device__ static const uint64_t* grid() { return iq2s_grid; }
};

// the byte masks (0xff = minus) of 8 sign bits
__device__ __forceinline__ uint32_t nibble_ff(uint32_t n) { return ((n * 0x00204081u) & 0x01010101u) * 255u; }

// A part of one row in registers, and where it comes from:
//   ROWS   two blocks, 33 or 41 dwords from a 4-byte boundary of the GGUF row
//   UNIT1  one block: the 2-byte scale on its own, the rest by loads that are only 2-byte aligned in every other block
//   TILE   two blocks from experts_780m_pack's order: the same bytes, the 16-byte pieces of 32 rows side by side
enum Layout { ROWS, UNIT1, TILE };
template <int T, int LAY> struct Part {
    static constexpr int U = LAY == UNIT1 ? 1 : 2, BLOCK = Fmt<T>::BLOCK, NW = U == 2 ? BLOCK / 2 : BLOCK / 4;
    uint32_t w[NW], d0;
    __device__ __forceinline__ void load(GB p) {
#pragma unroll
        for (int i = 0; i + 4 <= NW; i += 4) {
            const U4 t = LAY == TILE ? *(const U4a GLOBAL_AS*) (p + 128 * i + 16 * (threadIdx.x & 31)) : U == 2 ? *(const U4a GLOBAL_AS*) (p + 4 * i) : *(const U4b GLOBAL_AS*) (p + 2 + 4 * i);
            w[i] = t.x; w[i + 1] = t.y; w[i + 2] = t.z; w[i + 3] = t.w;
        }
        if constexpr (LAY == TILE) w[NW - 1] = *(const uint32_t GLOBAL_AS*) (p + 128 * (NW - 1) + 4 * (threadIdx.x & 31));
        else if constexpr (U == 2) w[NW - 1] = *(const uint32_t GLOBAL_AS*) (p + 4 * (NW - 1));
        else d0 = *(const uint16_t GLOBAL_AS*) p;
    }
    __device__ __forceinline__ float d(int h) const { return half_to_float(U == 1 ? d0 : h ? w[BLOCK / 4] >> 16 : w[0]); }
    __device__ __forceinline__ uint32_t at(int h, int off) const {   // 4 bytes after block h's scale
        if constexpr (U == 1) return w[off / 4];
        else return h ? w[(BLOCK + 2 + off) / 4] : join16(w[off / 4], w[off / 4 + 1]);
    }
};

template <int T, bool SLUT> struct Tables {   // in shared memory
    uint64_t grid[Fmt<T>::GRID];
    uint64_t sign[SLUT ? Fmt<T>::SIGNS : 1];
};

// 8 values of one codebook entry with their signs
template <int T, bool SLUT>
__device__ __forceinline__ void word(const Tables<T, SLUT>& t, uint32_t index, uint32_t s, uint32_t& lo, uint32_t& hi) {
    const uint64_t g = t.grid[index];
    uint32_t ml, mh, ol, oh;   // masks 0xff and 0x01 in the bytes to negate
    if constexpr (SLUT) {
        const uint64_t m = t.sign[s];
        ml = (uint32_t) m; mh = (uint32_t) (m >> 32);
        ol = ml & 0x01010101u; oh = mh & 0x01010101u;
    } else {
        if constexpr (T == 16) s |= (uint32_t) __builtin_popcount(s) << 7;   // the 8th sign makes the number of minus signs even
        ol = ((s & 15) * 0x00204081u) & 0x01010101u;
        oh = (((s >> 4) & 15) * 0x00204081u) & 0x01010101u;
        ml = ol << 8; mh = oh << 8;
#if defined(__HIP_DEVICE_COMPILE__)
        asm("" : "+v"(ml), "+v"(mh));   // (x << 8) - x stays two cheap instructions, not a 32-bit multiply
#endif
        ml -= ol; mh -= oh;
    }
    lo = ((uint32_t) g ^ ml) + ol;
    hi = ((uint32_t) (g >> 32) ^ mh) + oh;
}

// 32 activations of NE entries in SGPRs: q8_1 blocks of 9 dwords
template <int NE> struct XLoad {
    uint32_t d[NE];
    U8 q[NE];
    __device__ __forceinline__ void load(const CU (&x)[NE], int block) {
#pragma unroll
        for (int e = 0; e < NE; ++e) {
            d[e] = x[e][9 * block];
            q[e] = *(const U8a CONST_AS*) (x[e] + 9 * block + 1);
        }
    }
};

// tot[e] += 8 x the part's values times entry e's activations, which start at x[e]. ORD: one step of 32 values after the other,
// the activations of the next one already asked for; without it the compiler schedules the whole part as it likes.
template <int T, int LAY, bool SLUT, bool ORD, int NE>
__device__ __forceinline__ void add_part(const Part<T, LAY>& p, int u, const Tables<T, SLUT>& t, const CU (&x)[NE], float (&tot)[NE]) {
    constexpr int U = Part<T, LAY>::U;
    XLoad<NE> xc;
    xc.load(x, 8 * U * u);
#pragma unroll
    for (int h = 0; h < U; ++h) {
        float acc[NE];
#pragma unroll
        for (int e = 0; e < NE; ++e) acc[e] = 0;
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {   // 32 values
            XLoad<NE> xn;
            if (8 * h + ib + 1 < 8 * U) xn.load(x, 8 * (U * u + h) + ib + 1);
            uint32_t v[8];
            int s0, s1;                    // 2 x scale + 1 of each 16 values
            if constexpr (T == 16) {
                const uint32_t idx = p.at(h, 8 * ib), sg = p.at(h, 8 * ib + 4);
#pragma unroll
                for (int k = 0; k < 4; ++k) word<T, SLUT>(t, (idx >> (8 * k)) & 255, (sg >> (7 * k)) & 127, v[2 * k], v[2 * k + 1]);
                s0 = s1 = 2 * (sg >> 28) + 1;
            } else {
                const uint32_t idx = p.at(h, 4 * ib), sg = p.at(h, 32 + 4 * ib);
                const uint32_t qh = p.at(h, 64 + (ib & 4)) >> (8 * (ib & 3)), ls = p.at(h, 72 + (ib & 4)) >> (8 * (ib & 3));
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    word<T, SLUT>(t, ((idx >> (8 * k)) & 255) | (((qh >> (2 * k)) & 3) << 8), (sg >> (8 * k)) & 255, v[2 * k], v[2 * k + 1]);
                s0 = 2 * (ls & 15) + 1;
                s1 = 2 * ((ls >> 4) & 15) + 1;
            }
#pragma unroll
            for (int e = 0; e < NE; ++e) {
                int a = 0, b = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) a = dot(v[i], xc.q[e][i], a);
                if constexpr (T == 16) b = a;
#pragma unroll
                for (int i = 4; i < 8; ++i) b = dot(v[i], xc.q[e][i], b);
                if constexpr (T == 16) a = mul24(b, s0);
                else a = mul24(a, s0) + mul24(b, s1);
                acc[e] = fmaf((float) a, half_to_float(xc.d[e]), acc[e]);   // |a| < 2^23: exact
            }
            xc = xn;
            if constexpr (ORD) keep_order();
        }
        const float d = p.d(h);
#pragma unroll
        for (int e = 0; e < NE; ++e) tot[e] = fmaf(acc[e], d, tot[e]);
    }
}

// SwiGLU of 8 x the sums of one row of gate and up, and the wave's 32 rows as half an HBlock
__device__ __forceinline__ void finish(float gate, float up, int row, HBlock* h) {
    const int lane = threadIdx.x & 31, half = (row >> 5) & 1;
    const float g = 0.125f * gate, xi = (g / (1.0f + __expf(-g))) * (0.125f * up);
    const float amax = wave_max(fabsf(xi)), d = q8_1_finite(amax / 127.0f);
    const int q = q8_1_quant(xi, d, amax), sum = wave_sum(q);
    h += row >> 6;
    h->q[32 * half + (lane & 16) + 4 * (lane & 3) + ((lane >> 2) & 3)] = (uint8_t) q;
    if (lane == 0) {
        h->d[half] = __half2float(__float2half(d));
        h->minus_sum[half] = -sum;
    }
}

// rows `row` of gate and up for the entries c .. c + NE - 1, SwiGLU and the 32 rows' half HBlock
template <int T, int LAY, bool SLUT, bool ORD, int NE>
__device__ __forceinline__ void gu_rows(GB blob, size_t up_off, int row, const Tables<T, SLUT>& t, CU xq, CI ent_tok, int c, HBlock* hq) {
    constexpr int U = Part<T, LAY>::U, STEPS = N / 256 / U, ROW = STEPS * U * Fmt<T>::BLOCK;
    constexpr size_t BYTES = (LAY == TILE ? 32 : 1) * U * Fmt<T>::BLOCK;   // from a part to the next
    CU x[NE];
#pragma unroll
    for (int e = 0; e < NE; ++e) x[e] = xq + 9 * (N / 32) * ent_tok[c + e];
    const GB p = blob + (size_t) (LAY == TILE ? row & ~31 : row) * ROW;
    float gate[NE], tot[NE];
#pragma unroll
    for (int e = 0; e < NE; ++e) gate[e] = tot[e] = 0;
    Part<T, LAY> cur, next;
    cur.load(p);
    next = cur;
#pragma clang loop unroll(disable)
    for (int s = 0; s < 2 * STEPS; ++s) {
        const int n = s + 1;
        if (n < 2 * STEPS) next.load(p + (n < STEPS ? n * BYTES : up_off + (n - STEPS) * BYTES));
        keep_order();
        add_part<T, LAY, SLUT, ORD, NE>(cur, s < STEPS ? s : s - STEPS, t, x, tot);
        if (n == STEPS) {
#pragma unroll
            for (int e = 0; e < NE; ++e) { gate[e] = tot[e]; tot[e] = 0; }
        }
        cur = next;
    }
#pragma unroll
    for (int e = 0; e < NE; ++e) finish(gate[e], tot[e], row, hq + (size_t) (c + e) * (FF / 64));
}

template <int T, int LAY, bool SLUT, bool ORD, int NT>
__global__ void __launch_bounds__(NT) gu_kernel(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                                                const void* xq, size_t up_off, HBlock* hq) {
    __shared__ Tables<T, SLUT> t;
    const int g = blockIdx.y;
    if (g >= *(CI) n_groups) return;
    for (int i = threadIdx.x; i < Fmt<T>::GRID; i += NT) t.grid[i] = Fmt<T>::grid()[i];
    if constexpr (SLUT)
        for (int i = threadIdx.x; i < Fmt<T>::SIGNS; i += NT) {
            const uint32_t s = T == 16 ? i | (__builtin_popcount(i) & 1) << 7 : i;
            t.sign[i] = (uint64_t) nibble_ff(s >> 4) << 32 | nibble_ff(s & 15);
        }
    lds_barrier();
    const GB blob = (GB) ((CL) grp_ptr)[g];
    const int row = blockIdx.x * NT + threadIdx.x, e1 = ((CI) grp_start)[g + 1];
#pragma clang loop unroll(disable)
    for (int c = ((CI) grp_start)[g]; c < e1; c += 4) switch (e1 - c) {
        case 1: gu_rows<T, LAY, SLUT, ORD, 1>(blob, up_off, row, t, (CU) xq, (CI) ent_tok, c, hq); break;
        case 2: gu_rows<T, LAY, SLUT, ORD, 2>(blob, up_off, row, t, (CU) xq, (CI) ent_tok, c, hq); break;
        case 3: gu_rows<T, LAY, SLUT, ORD, 3>(blob, up_off, row, t, (CU) xq, (CI) ent_tok, c, hq); break;
        default: gu_rows<T, LAY, SLUT, ORD, 4>(blob, up_off, row, t, (CU) xq, (CI) ent_tok, c, hq); break;
    }
}

// The same work cut across the columns: a block is 32 rows of gate and up of one expert, and each of its 5 waves takes 2 of
// the 10 blocks of every row. The waves of a block read one contiguous piece of memory at once, and no wave runs long.
template <int T, bool SLUT, int ORD, int NE, int MAXE>
__device__ __forceinline__ void gu_split_rows(const Part<T, ROWS>& gate, const Part<T, ROWS>& up, const Tables<T, SLUT>& t, float (&part)[GW][2][MAXE][32], int wave,
                                              CU xq, CI ent_tok, int c, HBlock* hq) {
    const int lane = threadIdx.x & 31;
    CU x[NE];
#pragma unroll
    for (int e = 0; e < NE; ++e) x[e] = xq + 9 * (N / 32) * ent_tok[c + e] + 9 * 16 * wave;
    float a[2][NE];
#pragma unroll
    for (int e = 0; e < NE; ++e) a[0][e] = a[1][e] = 0;
    if constexpr (ORD == 2) {   // the memory traffic alone
        uint32_t v = 0, u = 0;
#pragma unroll
        for (int i = 0; i < Part<T, ROWS>::NW; ++i) { v ^= gate.w[i]; u ^= up.w[i]; }
#pragma unroll
        for (int e = 0; e < NE; ++e) { a[0][e] = (float) v; a[1][e] = (float) u; }
    } else {
        add_part<T, ROWS, SLUT, ORD == 1, NE>(gate, 0, t, x, a[0]);
        add_part<T, ROWS, SLUT, ORD == 1, NE>(up, 0, t, x, a[1]);
    }
#pragma unroll
    for (int e = 0; e < NE; ++e) { part[wave][0][e][lane] = a[0][e]; part[wave][1][e][lane] = a[1][e]; }
    lds_barrier();
    if (wave < NE) {
        float s[2] = {0, 0};
#pragma unroll
        for (int w = 0; w < GW; ++w) { s[0] += part[w][0][wave][lane]; s[1] += part[w][1][wave][lane]; }
        finish(s[0], s[1], blockIdx.x * 32 + lane, hq + (size_t) (c + wave) * (FF / 64));
    }
}

template <int T, bool SLUT, int ORD, int MAXE>
__global__ void __launch_bounds__(GU_NT) gu_split_kernel(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                                                       const void* xq, size_t up_off, HBlock* hq) {
    __shared__ alignas(16) Tables<T, SLUT> t;
    __shared__ float part[GW][2][MAXE][32];
    const int g = blockIdx.y;
    if (g >= *(CI) n_groups) return;
    // the codebook is asked for before the weights, because loads come back in order
    constexpr int PIECES = Fmt<T>::GRID / 2, LOADS = (PIECES + GU_NT - 1) / GU_NT;   // 16 bytes a piece
    const int tid = threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    U4 codes[LOADS];
    int at[LOADS];
#pragma unroll
    for (int k = 0; k < LOADS; ++k) {
        at[k] = tid + GU_NT * k;
        if (at[k] >= PIECES) at[k] -= PIECES;
        codes[k] = ((const U4a*) Fmt<T>::grid())[at[k]];
    }
    const GB p = (GB) ((CL) grp_ptr)[g] + (size_t) (blockIdx.x * 32 + lane) * ((N / 256) * Fmt<T>::BLOCK) + wave * (2 * Fmt<T>::BLOCK);
    const int e0 = ((CI) grp_start)[g], e1 = ((CI) grp_start)[g + 1];
#pragma clang loop unroll(disable)
    for (int c = e0; c < e1; c += MAXE) {   // seldom more than one round
        const GB w = again(p, c);
        Part<T, ROWS> gate, up;
        gate.load(w);
        up.load(w + up_off);
        keep_order();
        if (c == e0) {
#pragma unroll
            for (int k = 0; k < LOADS; ++k) ((U4*) t.grid)[at[k]] = codes[k];
            if constexpr (SLUT)
                for (int i = tid; i < Fmt<T>::SIGNS; i += GU_NT) {
                    const uint32_t s = T == 16 ? i | (__builtin_popcount(i) & 1) << 7 : i;
                    t.sign[i] = (uint64_t) nibble_ff(s >> 4) << 32 | nibble_ff(s & 15);
                }
        }
        lds_barrier();
        auto go = [&](auto ne) { gu_split_rows<T, SLUT, ORD, decltype(ne)::value, MAXE>(gate, up, t, part, wave, (CU) xq, (CI) ent_tok, c, hq); };
        const int n = e1 - c;
        if (n == 1) go(std::integral_constant<int, 1>{});
        else if (MAXE == 2 || n == 2) go(std::integral_constant<int, 2>{});
        else if (n == 3) go(std::integral_constant<int, MAXE == 2 ? 2 : 3>{});
        else go(std::integral_constant<int, MAXE>{});
    }
}

// ---- down: Q2_0, 18 bytes for 64 values: fp16 d, 2-bit codes whose value is code - 1
constexpr int DOWN_ROW = FF / 64 * 18, DOWN_W = DOWN_ROW / 4;

// 64 activations of NE entries, in SGPRs
template <int NE> struct HLoad {
    U4 head[NE];
    U16 q[NE];
    __device__ __forceinline__ void load(CU h, int b) {
#pragma unroll
        for (int e = 0; e < NE; ++e) {
            const CU p = h + 20 * ((FF / 64) * e + b);
            head[e] = *(const U4a CONST_AS*) p;
            q[e] = *(const U16a CONST_AS*) (p + 4);
        }
    }
};

template <int NE>
__device__ __forceinline__ void down_row(const uint32_t (&w)[DOWN_W], CU h, float (&y)[NE]) {   // h: 10 HBlocks an entry
#pragma unroll
    for (int e = 0; e < NE; ++e) y[e] = 0;
    HLoad<NE> x;
    x.load(h, 0);
#pragma unroll
    for (int b = 0; b < FF / 64; ++b) {
        HLoad<NE> next;
        if (b + 1 < FF / 64) next.load(h, b + 1);
        const int at = 9 * (b / 2) + (b & 1 ? 5 : 0);   // the dword of the first code (even blocks: its upper half)
        const float d = half_to_float(b & 1 ? w[at - 1] >> 16 : w[at]);
        int s[NE][2];
#pragma unroll
        for (int e = 0; e < NE; ++e) { s[e][0] = (int) x.head[e].z; s[e][1] = (int) x.head[e].w; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t v = b & 1 ? w[at + j] : join16(w[at + j], w[at + j + 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t c = (v >> (2 * i)) & 0x03030303u;
#pragma unroll
                for (int e = 0; e < NE; ++e) s[e][j / 2] = dot(c, x.q[e][4 * j + i], s[e][j / 2]);
            }
        }
#pragma unroll
        for (int e = 0; e < NE; ++e)
            y[e] = fmaf(fmaf((float) s[e][1], __uint_as_float(x.head[e].y), (float) s[e][0] * __uint_as_float(x.head[e].x)), d, y[e]);
        x = next;
        keep_order();
    }
}

template <int LAY, bool SKEL, int NT>
__global__ void __launch_bounds__(NT) down_kernel(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                                  size_t down_off, const HBlock* hq, float* out) {
    const int g = blockIdx.y;
    if (g >= *(CI) n_groups) return;
    const int row = blockIdx.x * NT + threadIdx.x;
    const GB p = (GB) ((CL) grp_ptr)[g] + down_off + (size_t) (LAY == TILE ? row & ~31 : row) * DOWN_ROW;
    const int lane = threadIdx.x & 31;
    const int e1 = ((CI) grp_start)[g + 1];
#pragma clang loop unroll(disable)
    for (int c = ((CI) grp_start)[g]; c < e1; c += 2) {
        const GB pw = again(p, c);
        uint32_t w[DOWN_W];
#pragma unroll
        for (int i = 0; i + 4 <= DOWN_W; i += 4) {
            const U4 t = *(const U4a GLOBAL_AS*) (pw + (LAY == TILE ? 128 * i + 16 * lane : 4 * i));
            w[i] = t.x; w[i + 1] = t.y; w[i + 2] = t.z; w[i + 3] = t.w;
        }
        w[DOWN_W - 1] = *(const uint32_t GLOBAL_AS*) (pw + (LAY == TILE ? 128 * (DOWN_W - 1) + 4 * lane : DOWN_ROW - 4));
        keep_order();
        const CU h = (CU) (hq + (size_t) c * (FF / 64));
        auto go = [&](auto ne) {
            constexpr int NE = decltype(ne)::value;
            float y[NE];
            if constexpr (SKEL) {
                uint32_t a = 0;
#pragma unroll
                for (int i = 0; i < DOWN_W; ++i) a ^= w[i];
#pragma unroll
                for (int e = 0; e < NE; ++e) y[e] = (float) a;
            } else {
                down_row<NE>(w, h, y);
            }
#pragma unroll
            for (int e = 0; e < NE; ++e) out[(size_t) ((CI) ent_dst)[c + e] * N + row] = y[e];
        };
        if (e1 - c == 1) go(std::integral_constant<int, 1>{});
        else go(std::integral_constant<int, 2>{});
    }
}

}  // namespace

bool experts_780m(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                  const int32_t* ent_tok, int64_t cap_groups, const void* xq, void* scratch, float* out, void* stream, int phase, int opt) {
    if ((L.gu_type != 16 && L.gu_type != 22) || L.d_type != 42 || L.n_embd != N || L.n_ff != FF || L.gu_nib || L.had_block || L.tail_off) return false;
    const auto st = (cudaStream_t) stream;
    auto* hq = (HBlock*) scratch;
    const unsigned cap = (unsigned) cap_groups;
    const bool skel = opt & 1, slut = opt & 2, split = opt & 4, two = opt & 8, tile = opt & 16, ord = opt & 32;
#define GU(T, LAY, SL, ORD) gu_kernel<T, LAY, SL, ORD, GU_NT><<<dim3(FF / GU_NT, cap), GU_NT, 0, st>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L.up_off, hq)
#define GUS(T, SL, ORD, MAXE) gu_split_kernel<T, SL, ORD, MAXE><<<dim3(FF / 32, cap), GU_NT, 0, st>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L.up_off, hq)
#define GU_T(T)                                                                                                   \
    if (split) {                                                                                                  \
        if (skel) GUS(T, false, 2, 2);                                                                            \
        else if (slut) GUS(T, true, 1, 2);                                                                        \
        else if (two) { if (ord) GUS(T, false, 1, 2); else GUS(T, false, 0, 2); }                                 \
        else GUS(T, false, 1, 4);                                                                                 \
    } else if (tile) GU(T, TILE, false, true);                                                                    \
    else GU(T, ROWS, false, true)
    if (phase != 2) { if (L.gu_type == 16) { GU_T(16); } else { GU_T(22); } }
#define DOWN(LAY, SK, NT) down_kernel<LAY, SK, NT><<<dim3(N / NT, cap), NT, 0, st>>>(grp_ptr, grp_start, n_groups, ent_dst, L.down_off, hq, out)
    if (phase != 1) {
        if (tile) DOWN(TILE, false, 64);
        else if (skel) DOWN(ROWS, true, 64);
        else if (two) DOWN(ROWS, false, 128);
        else DOWN(ROWS, false, 64);
    }
    return true;
}

void experts_780m_pack(const NativeExpertLayout& L, const uint8_t* blob, uint8_t* out) {
    // the parts (two blocks, `part` bytes a row) of 32 rows one after the other; in a part the rows' 16-byte pieces side by side, then their last dwords
    auto matrix = [&](size_t off, int rows, int parts, int part) {
        for (int row = 0; row < rows; ++row)
            for (int p = 0; p < parts; ++p)
                for (int i = 0; i < part; i += 16) {
                    const int n = part - i < 16 ? part - i : 16;
                    const size_t to = (size_t) (row & ~31) * parts * part + (size_t) p * 32 * part + 32 * i + n * (row & 31);
                    std::memcpy(out + off + to, blob + off + ((size_t) row * parts + p) * part + i, n);
                }
    };
    matrix(0, FF, GW, (int) L.gu_row / GW);
    matrix(L.up_off, FF, GW, (int) L.gu_row / GW);
    matrix(L.down_off, N, 1, DOWN_ROW);
}

}  // namespace strata::kernels
