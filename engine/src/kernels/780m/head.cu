// The output head of a decode window on the Radeon 780M (gfx1103), in one launch.  Work-groups of eight waves, in the order in which they start:
//   COARSE   every token's logit from a copy of the matrix in 1.3 to 2 bits a weight, minus a constant (what random errors add to the sum of many small probabilities); a wave has 32 tokens and notes their best logit
//   SELECT   a row each: the best logit of all, then the tokens that are less than `margin` below it, found by way of the waves' best ones
//   EXACT    those tokens again with int8 weights and float activations: a wave a token, the result takes the place of the coarse logit
// The tokens far below the best one keep the coarse logit: together they hold next to nothing, and the errors do not point to one side (quant/fn/head_study.py of the parent repository).
#include "strata/kernels/head_780m.hpp"
#include "strata/kernels/trellis_780m.hpp"
#include "strata/quant/trellis.hpp"
#include "trellis_core.cuh"
#include "shape.hpp"

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace trellis780m {
namespace head {

using strata::kernels::shape780m::N;
constexpr int W = 8, NT = 32 * W;
constexpr int SEL_W = 4;
constexpr int EXACT = 32;                                      // work-groups
constexpr int MOST = 65536;                                    // tokens of a row that can be computed again: avoids truncation at margin >= 10
constexpr int EXACT_ROW = N + N / 32 * 2;                      // bytes of a token: N int8 codes, then the FP16 scales of its N/32 blocks

struct Sync { unsigned coarse, select, exact, chosen; };       // work-groups that are done, and tokens in the list; zero before and after a launch
struct Args {
    const float* x;                                            // rows x N
    const void* xq;                                            // q8_1
    const uint8_t *w, *exact, *tables;
    float base, shift, margin;
    int tiles, vocab;
    float* logits;                                             // rows x vocab
    float* best;                                               // scratch, rows x tiles: every tile's best logit
    unsigned* list;                                            // scratch, rows x MOST: row << 20 | token
    Sync* s;
    strata::kernels::ZhMask ban;
};

template <int F, int T>
__global__ void __launch_bounds__(NT) head(const Args a) {
    __shared__ alignas(16) unsigned char tab[Fmt<F>::TAB];
    __shared__ float most[W];
    __shared__ unsigned total;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), coarse = (a.tiles + W - 1) / W, block = blockIdx.x;
    const unsigned lane = tid & 31;

    if (block < coarse) {
        const int tile = W * block + wave;
        load_table<F, NT>(tab, a.tables, tid);
        Ahead<F> h;
        if (tile < a.tiles) h.ask((Bytes) a.w, tile, a.tiles, N, lane);
        table_barrier();
        if (tile < a.tiles) {
            Q81::Row x[T];
#pragma unroll
            for (int t = 0; t < T; ++t) x[t] = (const int TR_CONST*) a.xq + (size_t) t * Q81::ROW(N);
            FastSum y[T];
            tile_rows<F, T, Q81>((Bytes) a.w, tile, a.tiles, N, x, tab, h, y, Nothing{});
            const int token = 32 * tile + lane;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int state = a.ban.states ? a.ban.states[t] : -1;
                const bool banned = state >= 0 && token < a.vocab && ((a.ban.bits[(size_t)state * a.ban.words + token / 32] >> (token % 32)) & 1);
                const float v = banned ? -FLT_MAX : fmaf(a.base, y[t].value(), -a.shift);
                if (token < a.vocab) __builtin_nontemporal_store(v, (float TR_GLOBAL*) a.logits + (size_t) t * a.vocab + token);
                const float m = wave_max(token < a.vocab ? v : -INFINITY);
                if (lane == 0) a.best[(size_t) t * a.tiles + tile] = m;
            }
        }
        finished();
        if (tid == 0) atomicAdd(&a.s->coarse, 1u);
    } else if (block < coarse + SEL_W * T) {
        const int t = (block - coarse) / SEL_W, slice = (block - coarse) % SEL_W;
        __shared__ unsigned offsets[W], wg_base, full;
        wait_for(&a.s->coarse, (unsigned) coarse, tid);
        __syncthreads();
        __threadfence();
        const auto best = (const float TR_GLOBAL*) a.best + (size_t) t * a.tiles;
        float m = -INFINITY;
        for (int i = tid; i < a.tiles; i += NT) m = fmaxf(m, best[i]);
        m = wave_max(m);
        if (lane == 0) most[wave] = m;
        __syncthreads();
#pragma unroll
        for (int w = 0; w < W; ++w) m = fmaxf(m, most[w]);
        const float least = m - a.margin;
        if (tid == 0) full = 0;
        for (int group = slice * W; group * 32 < a.tiles; group += SEL_W * W) {
            const int base = group + wave;                              // 32 tiles at a time, one a lane
            const int mine = 32 * base + (int) lane;
            unsigned good = __ballot_sync(0xffffffffu, mine < a.tiles && best[mine < a.tiles ? mine : 0] >= least);
            while (__syncthreads_or(good != 0)) {                                     // the tokens of one of them
                const int tile = 32 * base + (good ? __builtin_ctz(good) : 0), token = 32 * tile + (int) lane;
                const unsigned hit = __ballot_sync(0xffffffffu, good && token < a.vocab && ((const float TR_GLOBAL*) a.logits)[(size_t) t * a.vocab + (token < a.vocab ? token : 0)] >= least);
                good &= good - 1;
                if (lane == 0) offsets[wave] = (unsigned) __builtin_popcount(hit);
                __syncthreads();
                if (tid == 0) {
                    unsigned count = 0;
                    for (int w = 0; w < W; ++w) { const unsigned n = offsets[w]; offsets[w] = count; count += n; }
                    wg_base = count ? atomicAdd(&a.s->chosen, count) : 0;
                    full = wg_base + count >= (unsigned) (T * MOST);
                }
                __syncthreads();
                const unsigned at = wg_base + offsets[wave] + (unsigned) __builtin_popcount(hit & ((1u << lane) - 1));
                if ((hit >> lane & 1) && at < (unsigned) (T * MOST)) a.list[at] = (unsigned) t << 20 | (unsigned) token;
                if (full) break;
            }
            if (full) break;
        }
        finished();
        if (tid == 0) atomicAdd(&a.s->select, 1u);
    } else {
        wait_for(&a.s->select, SEL_W * T, tid);
        __syncthreads();
        __threadfence();
        if (tid == 0) total = __hip_atomic_load(&a.s->chosen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __syncthreads();
        const unsigned n = total < (unsigned) (T * MOST) ? total : (unsigned) (T * MOST);
#pragma clang loop unroll(disable)
        for (unsigned i = (unsigned) (W * (block - coarse - SEL_W * T) + wave); i < n; i += W * EXACT) {
            const unsigned e = __builtin_amdgcn_readfirstlane(a.list[i]), t = e >> 20, token = e & 0xfffff;
            const Bytes w = (Bytes) a.exact + (size_t) token * EXACT_ROW;
            const float* const x = a.x + (size_t) t * N;
            U4 q[N / 512];
            unsigned d[N / 512];
#pragma unroll
            for (int k = 0; k < N / 512; ++k) {                      // 16 weights a load, 32 loads to a round
                q[k] = *(const U4 TR_GLOBAL*) (w + 16 * (32 * k + lane));
                d[k] = *(const uint16_t TR_GLOBAL*) (w + N + 2 * ((32 * k + lane) / 2));
            }
            float s = 0;
#pragma unroll
            for (int k = 0; k < N / 512; ++k) {
                float p = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    typedef float F4 __attribute__((ext_vector_type(4)));
                    const F4 v = ((const F4 TR_GLOBAL*) x)[4 * (32 * k + lane) + j];
                    const unsigned b = q[k][j];
                    p = fmaf((float) ((int) (b << 24) >> 24), v.x, p);
                    p = fmaf((float) ((int) (b << 16) >> 24), v.y, p);
                    p = fmaf((float) ((int) (b << 8) >> 24), v.z, p);
                    p = fmaf((float) ((int) b >> 24), v.w, p);
                }
                s = fmaf(half_lo(d[k]), p, s);
            }
            s = wave_sum(s);
            if (lane == 0) a.logits[(size_t) t * a.vocab + token] = s;
        }
        __syncthreads();
        if (tid == 0 && atomicAdd(&a.s->exact, 1u) == EXACT - 1) { a.s->coarse = a.s->select = a.s->chosen = 0; a.s->exact = 0; }      // all of them have read the number of tokens
    }
}

}  // namespace head
}  // namespace trellis780m

namespace strata::kernels {
namespace H = trellis780m::head;

static Head780& loaded() { static Head780 h; return h; }

const Head780* head_780m_load(const std::string& path, int n_in, int vocab) {
    Head780& h = loaded();
    if (h.coarse != nullptr) return n_in == H::N && h.vocab == vocab ? &h : nullptr;
    struct Header { char magic[8]; int32_t n, vocab, format; float base, shift; int32_t zero; int64_t coarse_at, coarse_bytes, exact_at, exact_bytes; } e;
    std::ifstream f(path, std::ios::binary);
    const auto fail = [&](const char* what) { throw std::runtime_error("STRATA_780M_HEAD: " + path + ": " + what); };
    if (!f.read((char*) &e, sizeof e) || std::memcmp(e.magic, "HEAD7801", 8) != 0) fail("not a file of an output head");
    if (e.n != n_in || e.n != H::N || e.vocab != vocab || vocab >= 1 << 20 || (e.format != 25 && e.format != 26 && e.format != 28)) fail("another size or format than the model's");
    if (e.coarse_bytes != (int64_t) quant::trellis::matrix_bytes(H::N, vocab, e.format) || e.exact_bytes != (int64_t) vocab * H::EXACT_ROW) fail("wrong sizes");
    trellis_prepare();
    const auto put = [&](int64_t at, int64_t bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) bytes) != cudaSuccess) fail("no memory for it");
        std::vector<char> piece(64u << 20);
        if (!f.seekg(at)) fail("cut off");
        for (int64_t done = 0; done < bytes;) {
            const int64_t k = std::min<int64_t>((int64_t) piece.size(), bytes - done);
            if (!f.read(piece.data(), k)) fail("cut off");
            if (cudaMemcpy((char*) p + done, piece.data(), (size_t) k, cudaMemcpyHostToDevice) != cudaSuccess) fail("the upload failed");
            done += k;
        }
        return p;
    };
    h.exact = put(e.exact_at, e.exact_bytes);
    h.vocab = vocab; h.format = e.format; h.base = e.base; h.shift = e.shift; h.tiles = (vocab + 31) / 32;
    h.coarse = put(e.coarse_at, e.coarse_bytes);
    return &h;
}

size_t head_780m_scratch_bytes(int vocab) { return (size_t) 8 * ((vocab + 31) / 32 + H::MOST) * 4 + 128; }

void head_780m(const Head780& h, int rows, const float* x, const void* xq, float* logits, float margin, void* scratch, void* stream, ZhMask ban) {
    if (rows < 1 || rows > 8) throw std::invalid_argument("head_780m: 1 to 8 rows");
    if (h.format != 25 && h.format != 26 && h.format != 28) throw std::invalid_argument("head_780m: unsupported format");
    if (!scratch || (reinterpret_cast<uintptr_t>(scratch) & 3u)) throw std::invalid_argument("head_780m: aligned private scratch required");
    auto* best = (float*) scratch;
    auto* list = (unsigned*) (best + 8 * h.tiles);
    auto* sync = (H::Sync*) (list + 8 * H::MOST);
    const H::Args k{x, xq, (const uint8_t*) h.coarse, (const uint8_t*) h.exact, trellis780m::trellis_tables(), h.base, h.shift, margin, h.tiles, h.vocab, logits, best, list, sync, ban};
    const int blocks = (h.tiles + H::W - 1) / H::W + H::SEL_W * rows + H::EXACT;
    const auto st = (cudaStream_t) stream;
#define ROWS(F, T) case T: H::head<F, T><<<blocks, H::NT, 0, st>>>(k); break;
#define CASE(F) case F: switch (rows) { ROWS(F, 1) ROWS(F, 2) ROWS(F, 3) ROWS(F, 4) ROWS(F, 5) ROWS(F, 6) ROWS(F, 7) ROWS(F, 8) } break;
    switch (h.format) { CASE(25) CASE(26) CASE(28) }
#undef CASE
#undef ROWS
}

}  // namespace strata::kernels
