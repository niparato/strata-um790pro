// What holds the trellis kernel back at 3 and 4 bits a pair: the arithmetic, the number of reads on the way, or the clock?  (a study, nothing of the engine uses this file)
//   "cached": every wave works on the same tile, so the weights come from the L2: the speed of the arithmetic alone
//   "ahead 2": the wave asks for two chunks in advance instead of one
//   "quads": one look into the table gives four weights (2 s new bits a step, a window of L bits, a table of 2^L x 4 bytes)
#include "../../src/kernels/780m/trellis_core.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace trellis780m;

// tile_rows with the reads AHEAD chunks in advance, and with the window of `quads` when L > 0 (K = 2 S new bits a step for four weights)
template <int S, int L>
__device__ __forceinline__ unsigned entry4(const unsigned (&D)[2 * S + 1], int t) {
    const int begin = (t + 1) * 2 * S + 32 - L, w = begin >> 5, sh = begin & 31;
    constexpr unsigned mask = ((1u << L) - 1) << 2;
    if (sh + L <= 32) return (sh >= 2 ? D[w] >> (sh - 2) : D[w] << (2 - sh)) & mask;
    return __builtin_amdgcn_alignbit(D[w + 1], D[w], (unsigned) (sh - 2)) & mask;
}

template <int S, int R, int L, int AHEAD>
__device__ __forceinline__ void rows(Bytes w, int tile, int tiles, int n, const int TR_CONST* const (&x)[R], const unsigned char* tab, Sum (&acc)[R]) {
    const unsigned lane = threadIdx.x & 31;
    const int chunks = chunks_of(n);
    const Bytes codes = w + (size_t) tile * 128;
    const size_t code_step = (size_t) tiles * 128, step = (size_t) tiles * chunk_bytes(S);
    Bytes p = w + codes_region(n, tiles) + (size_t) tile * chunk_bytes(S);
    Chunk<S> next[AHEAD];
#pragma unroll
    for (int i = 0; i < AHEAD; ++i) next[i].load(p + i * step, lane);
    p += (AHEAD - 1) * step;
    unsigned code = 0, code_next = *(const unsigned TR_GLOBAL*) (codes + 4 * lane), prev = 0;
#pragma clang loop unroll(disable)
    for (int c = 0; c < chunks; ++c) {
        unsigned D[2 * S + 1];
        D[0] = prev;
#pragma unroll
        for (int i = 0; i < 2 * S; ++i) D[1 + i] = next[0].v[i >> 2][i & 3];
#pragma unroll
        for (int i = 0; i + 1 < AHEAD; ++i) next[i] = next[i + 1];
        p += step;
        if (c + AHEAD < chunks) next[AHEAD - 1].load(p, lane);
        if ((c & 3) == 0) {
            code = code_next;
            if (c + 4 < chunks) code_next = *(const unsigned TR_GLOBAL*) (codes + (size_t) (c / 4 + 1) * code_step + 4 * lane);
        }
        float a[R];
#pragma unroll
        for (int r = 0; r < R; ++r) a[r] = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int r = 0; r < R; ++r) TR_AFTER(a[r]);
#pragma unroll
            for (int i = 1; i <= 2 * S; ++i) if ((i - 1) * 32 / S / 16 == j) TR_AFTER(D[i]);
            int wv[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if constexpr (L > 0) {
                    wv[k] = *(const int*) (tab + entry4<S, L>(D, 8 * j + k));
                } else {
                    const int t = 16 * j + 2 * k;
                    const H2 h = {*(const uint16_t*) (tab + entry<S>(D, t)), *(const uint16_t*) (tab + entry<S>(D, t + 1))};
                    wv[k] = __builtin_bit_cast(int, h);
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int TR_CONST* xb = x[r] + (4 * c + j) * 9;
                const I8 xq = *(const I8u TR_CONST*) (xb + 1);
                int s = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) s = dot(wv[k], xq[k], s);
                a[r] = __builtin_fmaf(half_lo((unsigned) xb[0]), (float) s, a[r]);
            }
        }
        const float scale = __builtin_amdgcn_exp2f((float) ((code >> (8 * (c & 3))) & 255u) * 0.03125f);
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r].add_product(scale, a[r]);
        prev = D[2 * S];
    }
}

// W waves share a table of TAB bytes; all tiles of the matrix, or (cached) `times` times the same tile
template <int S, int R, int L, int AHEAD, int W>
__global__ void __launch_bounds__(32 * W) product(Bytes w, const int* __restrict__ x, const uint8_t* __restrict__ tables, float* __restrict__ y, int n, int tiles, int times) {
    constexpr int TAB = L > 0 ? 4 << L : 8192, EACH = TAB / 16 / (32 * W);
    __shared__ alignas(16) unsigned char tab[TAB];
#pragma unroll
    for (int i = 0; i < EACH; ++i) ((U4*) tab)[threadIdx.x * EACH + i] = ((const U4 TR_GLOBAL*) tables)[threadIdx.x * EACH + i];
    __syncthreads();
    const int wave = __builtin_amdgcn_readfirstlane((int) (threadIdx.x >> 5)), tile = times ? 0 : blockIdx.x * W + wave;
    if (tile >= tiles) return;
    const auto xs = (const int TR_CONST*) x;
    const int TR_CONST* xr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) xr[r] = xs + (size_t) r * (n / 32) * 9;
    Sum acc[R];
#pragma clang loop unroll(disable)
    for (int k = 0; k < (times ? times : 1); ++k) rows<S, R, L, AHEAD>(w, tile, tiles, n, xr, tab, acc);
    const int row = (blockIdx.x * W + wave) * 32 + (threadIdx.x & 31);
#pragma unroll
    for (int r = 0; r < R; ++r) y[(size_t) r * tiles * 32 + row] = acc[r].value();
}

static void need(bool ok, const char* what) { if (!ok) { std::printf("FAILED: %s\n", what); std::exit(1); } }

static std::string clock_file() {
    for (int card = 0; card < 3; ++card)
        for (int h = 0; h < 12; ++h) {
            const std::string p = "/sys/class/drm/card" + std::to_string(card) + "/device/hwmon/hwmon" + std::to_string(h) + "/freq1_input";
            if (std::ifstream(p)) return p;
        }
    return "none";
}

int main() {
    const int n = 2560, rows_ = 10240, tiles = rows_ / 32;
    cudaStream_t st;
    need(cudaStreamCreate(&st) == cudaSuccess, "stream");
    std::mt19937 rng(3);
    const size_t most = packed_bytes(n, tiles, 8);
    const int copies = 30;
    uint8_t *w = nullptr, *tab = nullptr;
    float* y = nullptr;
    int* x = nullptr;
    need(cudaMalloc((void**) &w, most * copies) == cudaSuccess && cudaMalloc((void**) &tab, 65536) == cudaSuccess && cudaMalloc((void**) &y, 4 * 8 * 10240 * 2) == cudaSuccess &&
         cudaMalloc((void**) &x, (size_t) n / 32 * 36 * 8) == cudaSuccess, "memory");
    std::vector<uint32_t> r(most / 4);
    for (auto& v : r) v = rng();
    for (int c = 0; c < copies; ++c) need(cudaMemcpy(w + most * c, r.data(), most, cudaMemcpyHostToDevice) == cudaSuccess, "upload");
    need(cudaMemcpy(tab, r.data(), 65536, cudaMemcpyHostToDevice) == cudaSuccess, "table");
    std::vector<uint8_t> xh((size_t) n / 32 * 36 * 8);
    for (auto& v : xh) v = (uint8_t) rng();
    for (size_t b = 0; b < xh.size(); b += 36) { xh[b] = 0; xh[b + 1] = 0x20; }
    need(cudaMemcpy(x, xh.data(), xh.size(), cudaMemcpyHostToDevice) == cudaSuccess, "x");
    const std::string freq = clock_file();
    std::printf("clock file: %s\n", freq.c_str());

    const auto measure = [&](const char* name, int S, int R, double weights, auto&& launch) {
        std::atomic<bool> stop{false};
        double sum = 0; int count = 0;
        std::thread t([&] { while (!stop) { std::ifstream f(freq); double hz = 0; if (f >> hz) { sum += hz / 1e6; ++count; } std::this_thread::sleep_for(std::chrono::milliseconds(5)); } });
        std::vector<double> ms;
        for (int rep = 0; rep < 12; ++rep) {
            need(cudaStreamSynchronize(st) == cudaSuccess, "sync");
            const auto t0 = std::chrono::steady_clock::now();
            launch();
            need(cudaStreamSynchronize(st) == cudaSuccess && cudaPeekAtLastError() == cudaSuccess, "pass");
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        stop = true; t.join();
        std::sort(ms.begin(), ms.end());
        std::printf("%-22s s %d, %d rows: %7.2f ms, %6.0f G weights/s, %5.1f GB/s of streams; clock %4.0f MHz\n", name, S, R, ms[6], weights / ms[6] / 1e6, weights * S / 16 / ms[6] / 1e6, count ? sum / count : 0);
        std::fflush(stdout);
    };
    const double all = (double) n * rows_;
    const int TIMES = 40;
#define RUN(NAME, S, R, L, AHEAD, W)                                                                                                                        \
    measure(NAME " from memory", S, R, all * copies, [&] { for (int c = 0; c < copies; ++c) product<S, R, L, AHEAD, W><<<tiles / W, 32 * W, 0, st>>>((Bytes) (w + most * c), x, tab, y, n, tiles, 0); }); \
    measure(NAME " cached", S, R, all * TIMES, [&] { product<S, R, L, AHEAD, W><<<tiles / W, 32 * W, 0, st>>>((Bytes) w, x, tab, y, n, tiles, TIMES); });
    RUN("pairs", 3, 3, 0, 1, 4)
    RUN("pairs", 4, 3, 0, 1, 4)
    RUN("pairs", 4, 1, 0, 1, 4)
    RUN("pairs", 6, 3, 0, 1, 4)
    RUN("pairs, ahead 2", 3, 3, 0, 2, 4)
    RUN("pairs, ahead 2", 4, 3, 0, 2, 4)
    RUN("quads L 12", 3, 3, 12, 1, 4)
    RUN("quads L 12", 4, 3, 12, 1, 4)
    RUN("quads L 12", 3, 1, 12, 1, 4)
    RUN("quads L 12", 3, 8, 12, 1, 4)
    RUN("quads L 12, ahead 2", 3, 3, 12, 2, 4)
    RUN("quads L 13", 3, 3, 13, 1, 8)
    RUN("quads L 13", 4, 3, 13, 1, 8)
    RUN("quads L 14", 4, 3, 14, 1, 8)
    std::printf("RESULT trellis_limits: done\n");
}
