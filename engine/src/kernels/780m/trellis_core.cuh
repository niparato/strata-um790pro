// The inner loop of the trellis code (strata/quant/trellis.hpp) on the Radeon 780M (gfx1103): 32 rows of a matrix times 1 to 8 columns of q8_1 activations.
//
// One lane computes one row, so the activations are the same for all 32 lanes: they go through the scalar unit into SGPRs, which v_dot4_i32_iu8 takes as an operand.
// Every step of the code costs a shift, a mask and a read of the table in shared memory. These reads are the limit of the arithmetic: 32 lanes at random addresses, 160 G looks a second on the whole chip
// (tests/780m/trellis_limits.cu), so 330 G weights a second with two weights a look and 620 G with four.
// A wave asks for the next 128 inputs before it works on the last ones, 16 bytes a lane and load, past the L2 cache (a weight is read once a window).
#pragma once
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace trellis780m {

#define TR_GLOBAL __attribute__((address_space(1)))
#define TR_CONST __attribute__((address_space(4)))   // loads from here are scalar loads
using Bytes = const uint8_t TR_GLOBAL*;
typedef unsigned U2 __attribute__((ext_vector_type(2)));
typedef unsigned U4 __attribute__((ext_vector_type(4)));
typedef int I8 __attribute__((ext_vector_type(8)));
typedef I8 I8u __attribute__((aligned(4)));
typedef uint16_t H2 __attribute__((ext_vector_type(2)));

// A format number as in strata/quant/trellis.hpp: 3 .. 8 pairs, 25 .. 28 quads
template <int F> struct Fmt {
    static constexpr bool QUAD = F >= 20;
    static constexpr int BITS = QUAD ? F - 20 : F;             // new bits a step
    static constexpr int D = QUAD ? BITS : 2 * BITS;           // dwords of a chunk of 128 inputs, a lane
    static constexpr int TAB = QUAD ? 16384 : 8192;            // bytes of the table
};

__host__ __device__ constexpr int chunks_of(int n) { return (n + 127) / 128; }
__host__ __device__ constexpr size_t codes_region(int n, int tiles) { return (size_t) chunks_of(n) * tiles * 32; }
template <int F> __host__ __device__ constexpr size_t chunk_bytes() { return 128u * (size_t) Fmt<F>::D; }

// Left alone, the compiler computes the inputs of all steps of a chunk first and runs out of registers. After this v is something it cannot know before the statements above are done.
#define TR_AFTER(v) asm volatile("" : "+v"(v))

__device__ __forceinline__ int dot(int w, int x, int acc) { return __builtin_amdgcn_sudot4(true, w, true, x, acc, false); }
__device__ __forceinline__ float half_lo(unsigned v) { return (float) __builtin_bit_cast(_Float16, (uint16_t) v); }

struct Sum {   // a running sum and what its additions rounded away
    float hi = 0, lo = 0;
    __device__ __forceinline__ void add_product(float a, float b) {
#pragma clang fp reassociate(off) contract(off)
        const float p = a * b, s = hi + p, t = s - hi;
        lo += __builtin_fmaf(a, b, -p) + ((hi - (s - t)) + (p - t));
        hi = s;
    }
    __device__ __forceinline__ float value() const { return hi + lo; }
};

struct FastSum {
    float hi = 0;
    __device__ __forceinline__ void add_product(float a, float b) { hi = __builtin_fmaf(a, b, hi); }
    __device__ __forceinline__ float value() const { return hi; }
};

// The byte address in the table of step t of a chunk: d[0] is the last dword of the chunk before, d[1 ..] the chunk.
template <int F>
__device__ __forceinline__ unsigned entry(const unsigned (&d)[Fmt<F>::D + 1], int t) {
    constexpr int SH = Fmt<F>::QUAD ? 2 : 1;                   // an entry has 2^SH bytes
    constexpr unsigned MASK = 0xfffu << SH;
    const int begin = (t + 1) * Fmt<F>::BITS + 32 - 12, w = begin >> 5, sh = begin & 31;
    if (sh + 12 <= 32) return (sh >= SH ? d[w] >> (sh - SH) : d[w] << (SH - sh)) & MASK;
    return __builtin_amdgcn_alignbit(d[w + 1], d[w], (unsigned) (sh - SH)) & MASK;
}

template <int F>
struct Chunk {
    static constexpr int D = Fmt<F>::D, P = D / 4;             // pieces of 16 bytes, then one of 8 and one of 4 where they are left
    unsigned v[D];
    __device__ __forceinline__ void load(Bytes p, unsigned lane, bool half = false) {      // half: only its first 64 inputs exist
#pragma unroll
        for (int k = 0; k < P; ++k) {
            if (k == (D + 7) / 8 && half) return;
            const U4 t = __builtin_nontemporal_load((const U4 TR_GLOBAL*) (p + 16 * lane + 512 * k));
            v[4 * k] = t.x; v[4 * k + 1] = t.y; v[4 * k + 2] = t.z; v[4 * k + 3] = t.w;
        }
        if ((D + 7) / 8 >= P && half) return;
        if constexpr (D & 2) {
            const U2 t = __builtin_nontemporal_load((const U2 TR_GLOBAL*) (p + 8 * lane + 512 * P));
            v[4 * P] = t.x; v[4 * P + 1] = t.y;
        }
        if constexpr (D & 1) v[D - 1] = __builtin_nontemporal_load((const unsigned TR_GLOBAL*) (p + 4 * lane + 128 * (D - 1)));
    }
};

// The last dword of a chunk at p for this lane: what the next chunk starts with.
template <int F>
__device__ __forceinline__ unsigned last_dword(Bytes p, unsigned lane) {
    constexpr int D = Fmt<F>::D, P = D / 4;
    return *(const unsigned TR_GLOBAL*) ((D & 1) ? p + 4 * lane + 128 * (D - 1) : (D & 2) ? p + 8 * lane + 512 * P + 4 : p + 16 * lane + 512 * (P - 1) + 12);
}

// The codes of the chunks 4 g .. 4 g + 3 of this lane's row, the first one lowest.
__device__ __forceinline__ unsigned codes_of(Bytes w, int g, int tile, int tiles, int chunks, unsigned lane) {
    const int full = chunks / 4;
    if (g < full) return *(const unsigned TR_GLOBAL*) (w + (size_t) (g * tiles + tile) * 128 + 4 * lane);
    const Bytes rest = w + (size_t) full * tiles * 128 + (size_t) tile * 32 + lane;
    unsigned v = rest[0];
    if ((chunks & 3) > 1) v |= (unsigned) rest[(size_t) tiles * 32] << 8;
    if ((chunks & 3) > 2) v |= (unsigned) rest[(size_t) tiles * 64] << 16;
    return v;
}

// What a wave asks for before it starts on a tile: the first chunk and the first codes.
template <int F>
struct Ahead {
    Chunk<F> next;
    unsigned codes;
    __device__ __forceinline__ void ask(Bytes w, int tile, int tiles, int n, unsigned lane) {
        next.load(w + codes_region(n, tiles) + (size_t) tile * chunk_bytes<F>(), lane);
        codes = codes_of(w, 0, tile, tiles, chunks_of(n), lane);
    }
};
struct Nothing { template <class A> __device__ __forceinline__ void operator()(A&) const {} };

// How the activations of a state row lie in memory: p is its start, b the number of the 32 inputs.
struct Q81 {        // q8_1 blocks: fp16 scale, fp16 sum, int8[32]
    using Row = const int TR_CONST*;
    static constexpr int ROW(int n) { return n / 32 * 9; }       // dwords of a row
    __device__ static __forceinline__ float scale(const int TR_CONST* p, int b) { return half_lo((unsigned) p[9 * b]); }
    __device__ static __forceinline__ const int TR_CONST* q(const int TR_CONST* p, int b) { return p + 9 * b + 1; }
};
struct F32Q8 {      // the same with a float in front
    using Row = const int TR_CONST*;
    static constexpr int ROW(int n) { return n / 32 * 9; }
    __device__ static __forceinline__ float scale(const int TR_CONST* p, int b) { return __int_as_float(p[9 * b]); }
    __device__ static __forceinline__ const int TR_CONST* q(const int TR_CONST* p, int b) { return p + 9 * b + 1; }
};
struct Planar {     // the block drafter's (df2_quant_rows): int8[n] of all rows, and float[n / 32] of all rows elsewhere
    struct Row { const int TR_CONST* q8; const float TR_CONST* d; };
    __device__ static __forceinline__ float scale(const Row& p, int b) { return p.d[b]; }
    __device__ static __forceinline__ const int TR_CONST* q(const Row& p, int b) { return p.q8 + 8 * b; }
};
struct Prompt64 {   // fused::quantize_act_native: int8[64], then {float scale, float} of both halves
    using Row = const int TR_CONST*;
    static constexpr int ROW(int n) { return n / 64 * 20; }
    __device__ static __forceinline__ float scale(const int TR_CONST* p, int b) { return __int_as_float(p[20 * (b >> 1) + 16 + 2 * (b & 1)]); }
    __device__ static __forceinline__ const int TR_CONST* q(const int TR_CONST* p, int b) { return p + 20 * (b >> 1) + 8 * (b & 1); }
};

// The compiler takes scalar loads for loads of constant memory and would do those of all rows and blocks first: nine registers each, of 106. After this it cannot begin them before the asm statements above are done.
__device__ __forceinline__ void later(const int TR_CONST*& p) { asm volatile("" : "+s"(p)); }
__device__ __forceinline__ void later(Planar::Row& p) { asm volatile("" : "+s"(p.q8), "+s"(p.d)); }

// One chunk of 128 inputs: f[r] = sum over its blocks of 32 of activation scale x (weights . activations), without the chunk's own scale.
// d: the last dword of the chunk before, then the chunk; b0: the number of its first block; part: its second half does not exist.
// FEW: rows whose activations are loaded ahead together. The default is the mixer's measured rule (2 for 5 to 7 rows: +9 % at 5 rows); the expert kernels pass their own.
template <int F, int R, class X, int FEW = (R > 4 && R < 8 ? 2 : 4)>
__device__ __forceinline__ void chunk_rows(unsigned (&d)[Fmt<F>::D + 1], const typename X::Row (&x)[R], int b0, bool part, const unsigned char* tab, float (&f)[R]) {
    constexpr int D = Fmt<F>::D;
#pragma unroll
    for (int r = 0; r < R; ++r) f[r] = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {                              // 32 inputs
        if (j == 2 && part) return;
#pragma unroll
        for (int r = 0; r < R; ++r) TR_AFTER(f[r]);
        typename X::Row y[R];
#pragma unroll
        for (int r = 0; r < R && r < FEW; ++r) { y[r] = x[r]; later(y[r]); }
#pragma unroll
        for (int i = 1; i <= D; ++i) if (4 * (i - 1) / D == j) TR_AFTER(d[i]);
        int wv[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if constexpr (Fmt<F>::QUAD) {
                wv[k] = *(const int*) (tab + entry<F>(d, 8 * j + k));
            } else {
                const int t = 16 * j + 2 * k;
                const H2 h = {*(const uint16_t*) (tab + entry<F>(d, t)), *(const uint16_t*) (tab + entry<F>(d, t + 1))};
                wv[k] = __builtin_bit_cast(int, h);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int b = b0 + j;
            if (r > 0 && r % FEW == 0) {
#pragma unroll
                for (int i = r - FEW; i < r; ++i) TR_AFTER(f[i]);
#pragma unroll
                for (int i = r; i < R && i < r + FEW; ++i) { y[i] = x[i]; later(y[i]); }
            }
            const I8 xq = *(const I8u TR_CONST*) X::q(y[r], b);
            const float xs = X::scale(y[r], b);
            int s = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) s = dot(wv[k], xq[k], s);
            f[r] = __builtin_fmaf(xs, (float) s, f[r]);
        }
    }
}

// w, tile, tiles, n, x: the same for all lanes of the wave.  x[r]: the activations of state row r, laid out as X says.
// tab: the table of F in shared memory (bytes).  a: what was asked for this tile; `follow` asks for the next tile while the last chunk of this one is worked on.  before(c): called before the activations of chunk c are read.
// Adds scale x sum of every chunk to acc (without the matrix's base).
template <int F, int R, class X = Q81, int FEW = (R > 4 && R < 8 ? 2 : 4), class Follow, class Before = Nothing, class Acc = Sum>
__device__ __forceinline__ void tile_rows(Bytes w, int tile, int tiles, int n, const typename X::Row (&x)[R], const unsigned char* tab, Ahead<F>& a, Acc (&acc)[R], Follow follow, Before before = {}) {
    constexpr int D = Fmt<F>::D;
    const unsigned lane = threadIdx.x & 31;
    const int chunks = chunks_of(n);
    const size_t step = (size_t) tiles * chunk_bytes<F>();
    Bytes p = w + codes_region(n, tiles) + (size_t) tile * chunk_bytes<F>();
    unsigned code = 0, code_next = a.codes, prev = 0;
#pragma clang loop unroll(disable)
    for (int c = 0; c < chunks; ++c) {
        unsigned d[D + 1];
        d[0] = prev;
#pragma unroll
        for (int i = 0; i < D; ++i) d[1 + i] = a.next.v[i];
        p += step;
        if ((c & 3) == 0) {
            code = code_next;
            if (c + 4 < chunks) code_next = codes_of(w, c / 4 + 1, tile, tiles, chunks, lane);
        }
        if (c + 1 < chunks) a.next.load(p, lane, (n & 64) != 0 && c + 2 == chunks);
        else follow(a);
        const bool part = (n & 64) != 0 && c + 1 == chunks;    // the second half of this chunk does not exist
        before(c);
        float f[R];
        chunk_rows<F, R, X, FEW>(d, x, 4 * c, part, tab, f);
        const float scale = __builtin_amdgcn_exp2f((float) ((code >> (8 * (c & 3))) & 255u) * 0.03125f);
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r].add_product(scale, f[r]);
        prev = d[D];
    }
}

// The table of F from `tables` (as trellis_tables() has them) into shared memory, by all waves of a work-group of NT lanes. No lane may look into it before a barrier.
__host__ __device__ constexpr size_t table_at(int f) { return f < 20 ? 8192u * (size_t) (f - 3) : 6 * 8192u + 16384u * (size_t) (f - 25); }
constexpr size_t TABLES = 6 * 8192 + 4 * 16384;
template <int F, int NT>
__device__ __forceinline__ void load_table(unsigned char* tab, const uint8_t* tables, int me) {
    constexpr int EACH = Fmt<F>::TAB / 16 / NT, REST = Fmt<F>::TAB / 16 - EACH * NT;
    const U4 TR_GLOBAL* from = (const U4 TR_GLOBAL*) (tables + table_at(F));
#pragma unroll
    for (int i = 0; i < EACH; ++i) ((U4*) tab)[me * EACH + i] = from[me * EACH + i];
    if (REST && me < REST) ((U4*) tab)[EACH * NT + me] = from[EACH * NT + me];
}
#define TR_DPP(v, c) __builtin_amdgcn_update_dpp(0, v, c, 0xf, 0xf, false)
__device__ __forceinline__ float wave_max(float v) {
#define TR_MAX(o) v = fmaxf(v, __int_as_float(o))
    TR_MAX(TR_DPP(__float_as_int(v), 0x161));
    TR_MAX(TR_DPP(__float_as_int(v), 0x162));
    TR_MAX(TR_DPP(__float_as_int(v), 0x164));
    TR_MAX(TR_DPP(__float_as_int(v), 0x168));
    TR_MAX(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef TR_MAX
    return v;
}
__device__ __forceinline__ float wave_sum(float v) {
#define TR_SUM(o) v += __int_as_float(o)
    TR_SUM(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    TR_SUM(TR_DPP(__float_as_int(v), 0x168));
    TR_SUM(TR_DPP(__float_as_int(v), 0x164));
    TR_SUM(TR_DPP(__float_as_int(v), 0x162));
    TR_SUM(TR_DPP(__float_as_int(v), 0x161));
#undef TR_SUM
    return v;
}
__device__ __forceinline__ void table_barrier() {              // unlike __syncthreads it lets the weight loads stay in flight
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// ---- Work-groups of one launch that wait for others of it. They start in the order of their numbers, so whoever has a smaller number is running or done. What is read after a wait:
//   through the scalar unit: the pointer goes through an empty asm statement behind the wait (the compiler takes these loads for loads of constant memory and may start them earlier otherwise), and nobody may have read anything of the same
//   cache lines (128 bytes) earlier in the launch, or the caches have old values;  through the vector unit: __threadfence() behind the wait.
__device__ __forceinline__ void wait_for(const unsigned* counter, unsigned n, int tid) {      // the caller has a barrier behind it
    if (tid == 0) while (__hip_atomic_load(counter, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < n) __builtin_amdgcn_s_sleep(1);
}
__device__ __forceinline__ void finished() {                   // everything this work-group wrote is there for whoever sees a counter that is changed behind this
    __threadfence();
    __syncthreads();
}
// 32 values of a wave as a float scale and int8 (F32Q8, 9 dwords)
__device__ __forceinline__ void store_image(int* to, float v, unsigned lane) {
    const float amax = wave_max(fabsf(v)), d = strata::kernels::q8_1_finite(amax / 127.0f);
    const int q = strata::kernels::q8_1_quant(v, d, amax);
    ((signed char TR_GLOBAL*) (to + 1))[lane] = (signed char) q;
    if (lane == 0) *(float TR_GLOBAL*) to = d;
}

/// The tables of all formats on the device (trellis.cu).
const uint8_t* trellis_tables();

}  // namespace trellis780m
