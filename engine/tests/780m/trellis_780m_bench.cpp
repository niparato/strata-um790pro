// How near to the speed of the memory is the trellis kernel?  Random bits (every pattern is a valid matrix), many copies of a matrix in one pass, so that nothing stays in a cache.
//   trellis_bench [s ...]        ms per pass and share of a plain read of the same bytes, medians of 9 interleaved passes
#include "strata/kernels/trellis_780m.hpp"
#include "../../src/kernels/780m/shape.hpp"
#include "strata/quant/trellis.hpp"
#include "../../tools780m/kbench/roof.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace K = strata::kernels;

static void need(bool ok, const char* what) { if (!ok) { std::printf("FAILED: %s\n", what); std::exit(1); } }

int main(int argc, char** argv) {
    struct Shape { int n_in, n_out, per_launch; };
    namespace S = K::shape780m;
    const Shape shapes[] = {{S::N, S::C, 1}, {S::N, S::N, 2}, {S::N, 3*S::N, 2}, {3*S::N, S::N, 1}, {4096, S::N, 1}, {S::N, 49152, 1}, {S::D, S::LR, 1}, {S::N, S::FF, 1}, {S::FF, S::N, 1}, {2304, 1152, 2}, {1152, 2304, 1}, {3072, 2304, 1}};
    std::vector<int> rates;
    for (int i = 1; i < argc; ++i) rates.push_back(std::atoi(argv[i]));
    if (rates.empty()) rates = {3, 4, 6, 8, 26, 28};
    cudaStream_t st;
    need(cudaStreamCreate(&st) == cudaSuccess, "stream");
    std::mt19937 rng(3);
    unsigned* sink = nullptr;
    float* scales = nullptr;
    int max_in = 0;
    for (const auto& h : shapes) max_in = std::max(max_in, h.n_in);
    need(cudaMalloc((void**) &scales, (size_t) max_in / 32 * 8 * 4) == cudaSuccess, "scales");
    need(cudaMalloc((void**) &sink, 4096) == cudaSuccess, "sink");
    const auto run = [&](auto&& f) {
        need(cudaStreamSynchronize(st) == cudaSuccess, "sync");
        const auto t = std::chrono::steady_clock::now();
        f();
        need(cudaStreamSynchronize(st) == cudaSuccess && cudaPeekAtLastError() == cudaSuccess, "pass");
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };
    for (const Shape& h : shapes)
        for (const int s : rates) {
            const size_t bytes = strata::quant::trellis::matrix_bytes(h.n_in, h.n_out, s);
            const int copies = (int) std::max<size_t>(h.per_launch, (size_t) (320e6 / (double) bytes)) / h.per_launch * h.per_launch;
            uint8_t* w = nullptr;
            float* y = nullptr;
            void* x = nullptr;
            const size_t xb = (size_t) h.n_in / 32 * 36 * 8;
            need(cudaMalloc((void**) &w, bytes * copies) == cudaSuccess && cudaMalloc((void**) &y, (size_t) h.n_out * 8 * 4 * h.per_launch) == cudaSuccess && cudaMalloc(&x, xb) == cudaSuccess, "memory");
            std::vector<uint32_t> r(bytes / 4);
            for (auto& v : r) v = rng();
            for (int c = 0; c < copies; ++c) need(cudaMemcpy(w + bytes * c, r.data(), bytes / 4 * 4, cudaMemcpyHostToDevice) == cudaSuccess, "upload");
            std::vector<uint8_t> xh(xb);
            for (auto& v : xh) v = (uint8_t) rng();
            for (size_t b = 0; b < xb; b += 36) { xh[b] = 0; xh[b + 1] = 0x20; }      // fp16 scale 2^-7
            need(cudaMemcpy(x, xh.data(), xb, cudaMemcpyHostToDevice) == cudaSuccess, "x");
            const int Rs[] = {1, 2, 3, 4, 6, 8};
            std::vector<double> t[8];
            const auto pass = [&](int R, bool planar = false) {      // planar: the block drafter's form of the activations (any bytes will do)
                return run([&] {
                    for (int c = 0; c < copies; c += h.per_launch) {
                        K::TrellisMatrix m[4];
                        for (int k = 0; k < h.per_launch; ++k) m[k] = {w + bytes * (c + k), y + (size_t) k * h.n_out * 8, h.n_out, s, 1e-3f};
                        need(K::trellis_mmvq(m, h.per_launch, x, h.n_in, R, st, planar ? scales : nullptr), "launch");
                    }
                });
            };
            std::vector<float> dh((size_t) h.n_in / 32 * 8, 0.01f);
            need(cudaMemcpy(scales, dh.data(), dh.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "scales");
            const auto roof = [&] {       // the better of two ways to read
                double best = 1e9;
                for (const int shape : {0, 3}) best = std::min(best, run([&] { for (int c = 0; c < copies; c += h.per_launch) kb::roof_launch(shape, w + bytes * c, nullptr, nullptr, 1, 0, bytes * h.per_launch, sink, st); }));
                return best;
            };
            pass(1); roof();
            for (int rep = 0; rep < 9; ++rep) {
                for (int i = 0; i < 6; ++i) t[i].push_back(pass(Rs[i]));
                t[6].push_back(roof());
                t[7].push_back(pass(8, true));
            }
            double med[8];
            for (int i = 0; i < 8; ++i) { std::sort(t[i].begin(), t[i].end()); med[i] = t[i][4]; }
            std::printf("%5d -> %5d  f %2d  %3d x %5.1f MB: read %6.2f ms = %4.1f GB/s |", h.n_in, h.n_out, s, copies, (double) bytes / 1e6, med[6], (double) bytes * copies / med[6] / 1e6);
            for (int i = 0; i < 6; ++i) std::printf("  %d rows %6.2f (%.2f)", Rs[i], med[i], med[6] / med[i]);
            std::printf("  8 of the drafter %6.2f\n", med[7]);
            std::fflush(stdout);
            cudaFree(w); cudaFree(y); cudaFree(x);
        }
    std::printf("RESULT trellis_bench: done (in brackets: share of the plain read)\n");
}
