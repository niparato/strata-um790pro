// The output head in one launch (src/kernels/780m/head.cu).
//   head_test test            random matrices, 1 to 8 rows, all logits against the host's arithmetic
//   head_test bench [file]    ms for the whole vocabulary, random matrices or a real file
#include "strata/kernels/head_780m.hpp"
#include "strata/quant/trellis.hpp"
#include "../../tools780m/kbench/ref.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;
namespace T = strata::quant::trellis;
#include "../../src/kernels/780m/shape.hpp"
constexpr int N = K::shape780m::N, ROW = N + N / 32 * 2;
constexpr float SHIFT = 0.25f;

static void need(bool ok, const char* what) { if (!ok) { std::printf("FAILED: %s\n", what); std::exit(1); } }
template <class V> static V* device(size_t count, const V* from = nullptr) {
    V* p = nullptr;
    need(cudaMalloc((void**) &p, count * sizeof(V)) == cudaSuccess, "memory");
    if (from) need(cudaMemcpy(p, from, count * sizeof(V), cudaMemcpyHostToDevice) == cudaSuccess, "upload");
    return p;
}
template <class V> static std::vector<V> host(const V* p, size_t count) {
    std::vector<V> v(count);
    need(cudaMemcpy(v.data(), p, count * sizeof(V), cudaMemcpyDeviceToHost) == cudaSuccess, "download");
    return v;
}
struct Model { int vocab, format; float base; std::vector<uint8_t> coarse, exact; };
static Model model(std::mt19937& rng, int vocab, int f, const char* path) {
    Model m{vocab, f, 3e-4f, std::vector<uint8_t>(T::matrix_bytes(N, vocab, f)), std::vector<uint8_t>((size_t) vocab * ROW)};
    for (auto& b : m.coarse) b = (uint8_t) rng();
    for (size_t c = 0; c < (size_t) (vocab + 31) / 32 * 32 * T::chunks_per_row(N); ++c) m.coarse[c] &= 63;
    for (auto& b : m.exact) b = (uint8_t) rng();
    for (int v = 0; v < vocab; ++v)
        for (int k = 0; k < N / 32; ++k) { const uint16_t h = kb::to_half(1e-4f * (float) (1 + rng() % 8)); std::memcpy(&m.exact[(size_t) v * ROW + N + 2 * (size_t) k], &h, 2); }
    struct Header { char magic[8]; int32_t n, vocab, format; float base, shift; int32_t zero; int64_t coarse_at, coarse_bytes, exact_at, exact_bytes; } h{{'H', 'E', 'A', 'D', '7', '8', '0', '1'}, N, vocab, f, m.base, SHIFT, 0, 4096, (int64_t) m.coarse.size(), 0, (int64_t) m.exact.size()};
    h.exact_at = (4096 + h.coarse_bytes + 4095) / 4096 * 4096;
    std::ofstream o(path, std::ios::binary);
    o.write((const char*) &h, sizeof h); o.seekp(h.coarse_at); o.write((const char*) m.coarse.data(), (std::streamsize) m.coarse.size()); o.seekp(h.exact_at); o.write((const char*) m.exact.data(), (std::streamsize) m.exact.size());
    return m;
}
struct Rows { std::vector<float> x; std::vector<uint8_t> q; };
static Rows activations(std::mt19937& rng, int rows) {
    Rows a{std::vector<float>((size_t) rows * N), std::vector<uint8_t>((size_t) rows * (N / 32 * 36))};
    std::normal_distribution<float> nd;
    for (size_t b = 0; b < a.x.size() / 32; ++b) {
        float most = 0;
        for (size_t j = 0; j < 32; ++j) { a.x[32 * b + j] = b % 17 == 0 ? 0.0f : b % 17 == 1 ? (j & 1 ? -3.0f : 3.0f) : b % 17 == 2 ? (j == 7 ? 20.0f : 0.0f) : nd(rng); most = std::max(most, std::fabs(a.x[32 * b + j])); }
        const uint16_t s = kb::to_half(most / 127);
        std::memcpy(&a.q[36 * b], &s, 2);
        for (size_t j = 0; j < 32; ++j) a.q[36 * b + 4 + j] = (uint8_t) (int8_t) std::clamp((int) std::lrintf(most > 0 ? a.x[32 * b + j] / (most / 127) : 0.0f), -127, 127);
    }
    return a;
}

static void review_streams(const K::Head780& h, std::mt19937& rng) {
    const int rows[2] = {3, 8};
    const size_t bytes = K::head_780m_scratch_bytes(h.vocab);
    cudaStream_t st[2]; cudaGraph_t graph[2]; cudaGraphExec_t exec[2];
    uint8_t* scratch[2]; float *out[2], *dx[2][2]; uint8_t* dq[2][2];
    std::vector<float> expected[2][2];
    for (int j = 0; j < 2; ++j) {
        need(cudaStreamCreate(&st[j]) == cudaSuccess, "review stream");
        scratch[j] = device<uint8_t>(bytes); out[j] = device<float>((rows[j] + 1) * h.vocab);
        need(cudaMemset(scratch[j], 0, bytes) == cudaSuccess && cudaMemset(out[j], 0x5a, (rows[j] + 1) * h.vocab * 4) == cudaSuccess, "review setup");
        for (int p = 0; p < 2; ++p) {
            const Rows in = activations(rng, rows[j]);
            dx[j][p] = device<float>(in.x.size(), in.x.data()); dq[j][p] = device<uint8_t>(in.q.size(), in.q.data());
            K::head_780m(h, rows[j], dx[j][p], dq[j][p], out[j], 2.0f, scratch[j], st[j]);
            need(cudaStreamSynchronize(st[j]) == cudaSuccess, "review serial");
            expected[j][p] = host(out[j], (rows[j] + 1) * h.vocab);
        }
    }
    auto check = [&](int p) {
        for (int j = 0; j < 2; ++j) {
            need(cudaStreamSynchronize(st[j]) == cudaSuccess, "review concurrent");
            const auto got = host(out[j], (rows[j] + 1) * h.vocab);
            need(!std::memcmp(got.data(), expected[j][p].data(), got.size() * 4), "review head output/guard");
        }
    };
    for (int i = 0; i < 40; ++i) {
        for (int j = 0; j < 2; ++j) K::head_780m(h, rows[j], dx[j][i & 1], dq[j][i & 1], out[j], 2.0f, scratch[j], st[j]);
        check(i & 1);
    }
    for (int j = 0; j < 2; ++j) {
        need(cudaStreamBeginCapture(st[j], hipStreamCaptureModeGlobal) == cudaSuccess, "review capture");
        K::head_780m(h, rows[j], dx[j][0], dq[j][0], out[j], 2.0f, scratch[j], st[j]);
        need(cudaStreamEndCapture(st[j], &graph[j]) == cudaSuccess && cudaGraphInstantiate(&exec[j], graph[j], nullptr, nullptr, 0) == cudaSuccess, "review instantiate");
    }
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 2; ++j) need(cudaGraphLaunch(exec[j], st[j]) == cudaSuccess, "review replay");
        check(0);
    }
    for (int j = 0; j < 2; ++j) {
        cudaGraphExecDestroy(exec[j]); cudaGraphDestroy(graph[j]); cudaStreamDestroy(st[j]); cudaFree(scratch[j]); cudaFree(out[j]);
        for (int p = 0; p < 2; ++p) { cudaFree(dx[j][p]); cudaFree(dq[j][p]); }
    }
    std::puts("REVIEW head: cached wrong shapes rejected; 40 alternating two-stream launches and 5 paired graph replays bitwise match serial, with guards");
}

static int test(const char* path, int f) {
    std::mt19937 rng(7);
    const int vocab = 24820;                               // not a multiple of 32
    const Model m = model(rng, vocab, f, path);
    const K::Head780* h = K::head_780m_load(path, N, vocab);
    need(h != nullptr, "load");
    need(K::head_780m_load(path, N - 512, vocab) == nullptr, "cached head rejects wrong input width");
    need(K::head_780m_load(path, N, vocab + 1) == nullptr, "cached head rejects wrong vocabulary");
    const size_t scratch_bytes = K::head_780m_scratch_bytes(vocab);
    auto* scratch = device<uint8_t>(scratch_bytes);
    need(cudaMemset(scratch, 0, scratch_bytes) == cudaSuccess, "clear head scratch");
    // the two matrices as numbers
    std::vector<float> cw((size_t) vocab * N), ew((size_t) vocab * N);
    std::vector<uint8_t> codes; std::vector<uint32_t> bits;
    for (int v = 0; v < vocab; ++v) {
        T::read_row(m.coarse.data(), N, vocab, f, v, codes, bits);
        T::decode_row(bits.data(), codes.data(), m.base, N, f, &cw[(size_t) v * N]);
        for (int i = 0; i < N; ++i) ew[(size_t) v * N + (size_t) i] = (float) ((int8_t) m.exact[(size_t) v * ROW + (size_t) i] * kb::half_at(&m.exact[(size_t) v * ROW + N + 2 * (size_t) (i / 32)]));
    }
    for (int rows = 1; rows <= 8; ++rows)
        for (const float margin : {0.5f, 2.0f, 3.5f}) {
            const Rows a = activations(rng, rows);
            const size_t n = (size_t) rows;
            auto* dx = device<float>(a.x.size(), a.x.data());
            auto* dq = device<uint8_t>(a.q.size(), a.q.data());
            auto* dl = device<float>((n + 1) * (size_t) vocab);
            std::vector<float> got((n + 1) * (size_t) vocab), first;
            size_t again_exact = 0;
            for (int again = 0; again < 12; ++again) {
                need(cudaMemset(dl, 0x5a, got.size() * 4) == cudaSuccess, "fill");
                K::head_780m(*h, rows, dx, dq, dl, margin, scratch, nullptr);
                need(cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess && cudaMemcpy(got.data(), dl, got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "launch");
                if (again == 0) first = got;
                need(std::memcmp(first.data(), got.data(), got.size() * 4) == 0, "another result the next time");
            }
            double worst_c = 0, worst_e = 0;
            for (size_t t = 0; t < n; ++t) {
                std::vector<double> c((size_t) vocab);
                std::vector<double> xq((size_t) N);
                for (size_t i = 0; i < N; ++i) xq[i] = kb::half_at(&a.q[t * (N / 32 * 36) + i / 32 * 36]) * (int8_t) a.q[t * (N / 32 * 36) + i / 32 * 36 + 4 + i % 32];
                double best = -1e30;
                for (int v = 0; v < vocab; ++v) {
                    double s = 0;
                    for (size_t i = 0; i < N; ++i) s += (double) cw[(size_t) v * N + i] * xq[i];
                    s -= SHIFT;
                    c[(size_t) v] = s;
                    best = std::max(best, s);
                }
                for (int v = 0; v < vocab; ++v) {
                    const double d = c[(size_t) v] - (best - margin), g = got[t * (size_t) vocab + (size_t) v];
                    if (std::fabs(d) < 1e-4) continue;         // either is right
                    if (d < 0) { worst_c = std::max(worst_c, std::fabs(g - c[(size_t) v])); continue; }
                    double s = 0;
                    for (size_t i = 0; i < N; ++i) s += (double) ew[(size_t) v * N + i] * a.x[t * N + i];
                    worst_e = std::max(worst_e, std::fabs(g - s));
                    ++again_exact;
                }
            }
            for (int v = 0; v < vocab; ++v) need(__builtin_bit_cast(uint32_t, got[n * (size_t) vocab + (size_t) v]) == 0x5a5a5a5au, "something behind the logits was written");
            std::printf("format %d, %d rows, margin %.1f: %zu tokens a row computed again, worst coarse logit %.1e, worst exact one %.1e off\n", f, rows, margin, again_exact / n, worst_c, worst_e);
            need(worst_c < 2e-5 && worst_e < 2e-5, "too far from the host's arithmetic");
            need(cudaFree(dx) == cudaSuccess && cudaFree(dq) == cudaSuccess && cudaFree(dl) == cudaSuccess, "free");
        }
    review_streams(*h, rng);
    cudaFree(scratch);
    std::printf("RESULT head_test format %d: ok\n", f);
    return 0;
}

static int bench(const char* path, int f, bool real) {
    std::mt19937 rng(3);
    const int vocab = K::shape780m::G.n_vocab;
    if (!real) (void) model(rng, vocab, f, path);
    const K::Head780* h = K::head_780m_load(path, N, vocab);
    need(h != nullptr, "load");
    const size_t scratch_bytes = K::head_780m_scratch_bytes(vocab);
    auto* scratch = device<uint8_t>(scratch_bytes);
    need(cudaMemset(scratch, 0, scratch_bytes) == cudaSuccess, "clear head scratch");
    const double bytes = (double) T::matrix_bytes(N, vocab, h->format);
    std::printf("format %d: %.0f MB, %.2f ms at 82 GB/s\n", h->format, bytes / 1e6, bytes / 82e6);
    cudaStream_t st;
    need(cudaStreamCreate(&st) == cudaSuccess, "stream");
    auto* dl = device<float>((size_t) 8 * vocab);
    for (const int rows : {1, 2, 3, 4, 6, 8}) {
        const Rows a = activations(rng, rows);
        auto* dx = device<float>(a.x.size(), a.x.data());
        auto* dq = device<uint8_t>(a.q.size(), a.q.data());
        std::vector<double> ms;
        for (int rep = 0; rep < 60; ++rep) {
            need(cudaStreamSynchronize(st) == cudaSuccess, "sync");
            const auto t0 = std::chrono::steady_clock::now();
            K::head_780m(*h, rows, dx, dq, dl, 1.0f, scratch, st);
            need(cudaStreamSynchronize(st) == cudaSuccess && cudaGetLastError() == cudaSuccess, "launch");
            if (rep > 4) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        std::printf("%d rows: %.2f ms (fastest %.2f)\n", rows, ms[ms.size() / 2], ms[0]);
        need(cudaFree(dx) == cudaSuccess && cudaFree(dq) == cudaSuccess, "free");
    }
    std::printf("RESULT head_test bench: done\n");
    return 0;
}

int main(int argc, char** argv) {
    const bool time = argc > 1 && !std::strcmp(argv[1], "bench"), real = time && argc > 2 && std::strlen(argv[2]) > 2;
    const int f = argc > 2 && !real ? std::atoi(argv[2]) : 26;
    const std::string path = real ? argv[2] : "head_test.bin";
    const int r = time ? bench(path.c_str(), f, real) : test(path.c_str(), f);
    if (!real) std::remove(path.c_str());
    return r;
}
