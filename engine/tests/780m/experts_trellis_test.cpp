// The routed experts in the trellis code (src/kernels/780m/experts_trellis.cu).
//   experts_trellis_test           random experts and plans against the host's arithmetic
//   experts_trellis_test bench     ms for the experts of a whole window (48 layers), with the overlaps of real windows, beside production's kernel on IQ2_XXS / Q2_0
#include "strata/kernels/experts_780m.hpp"
#include "strata/quant/trellis.hpp"
#include "../../tools780m/kbench/ref.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;
namespace T = strata::quant::trellis;
#include "../../src/kernels/780m/shape.hpp"
namespace S = K::shape780m;
void q4exp_fill(const K::NativeExpertLayout&, uint8_t*, size_t, int, uint32_t, void*);
constexpr int N = S::N, FF = S::FF, TOP = S::K;
constexpr int H_BYTES = ((FF / 32 * 36 + 127) / 128) * 128;

static void need(bool ok, const char* what) { if (!ok) { std::printf("FAILED: %s\n", what); std::exit(1); } }
template <class V> static V* device(size_t count, const V* from = nullptr) {
    V* p = nullptr;
    need(cudaMalloc((void**) &p, count * sizeof(V)) == cudaSuccess, "memory");
    if (from) {
        const auto status = cudaMemcpy(p, from, count * sizeof(V), cudaMemcpyHostToDevice);
        if (status != cudaSuccess) std::fprintf(stderr, "upload %zu bytes: %s\n", count * sizeof(V), cudaGetErrorString(status));
        need(status == cudaSuccess, "upload");
    }
    return p;
}

static K::NativeExpertLayout layout(int fg, int fd) {
    K::NativeExpertLayout L;
    L.gu_type = 100 + fg; L.d_type = 100 + fd; L.n_embd = N; L.n_ff = FF;
    L.gu_row = T::matrix_bytes(N, FF, fg) / FF; L.d_row = T::matrix_bytes(FF, N, fd) / N;
    L.up_off = L.gu_row * FF; L.down_off = 2 * L.up_off; L.tail_off = L.down_off + L.d_row * N; L.bytes = L.tail_off + 16;
    return L;
}

// 1 to `most` rows for every group, as a window's plan has them
struct Plan { std::vector<int32_t> start, dst, tok; std::vector<int> expert; };
static Plan plan(std::mt19937& rng, int rows, int groups, int each_row) {
    Plan p;
    std::vector<std::vector<int>> who((size_t) groups);
    for (int r = 0; r < rows; ++r)                         // every row takes `each_row` different experts, those of the rows before more often
        for (int k = 0; k < each_row;) { const int g = (int) (rng() % (unsigned) groups); auto& w = who[(size_t) g]; if (w.empty() || w.back() != r) { w.push_back(r); ++k; } }
    int at = 0;
    for (int g = 0; g < groups; ++g) {
        if (who[(size_t) g].empty()) continue;
        p.expert.push_back(g); p.start.push_back(at);
        for (const int r : who[(size_t) g]) { p.tok.push_back(r); p.dst.push_back(at++); }
    }
    p.start.push_back(at);
    return p;
}

static std::vector<uint8_t> activations(std::mt19937& rng, int rows) {
    std::vector<uint8_t> q((size_t) rows * N / 32 * 36);
    std::normal_distribution<float> nd;
    for (size_t b = 0; b < q.size(); b += 36) {
        const uint16_t s = kb::to_half(0.5f / 127 * (0.5f + std::fabs(nd(rng))));
        std::memcpy(&q[b], &s, 2);
        for (int j = 0; j < 32; ++j) q[b + 4 + (size_t) j] = (uint8_t) (int8_t) (b / 36 % 17 == 0 ? 0 : b / 36 % 17 == 1 ? (j & 1 ? -127 : 127) : b / 36 % 17 == 2 ? (j == 7 ? 127 : 0) : std::clamp((int) std::lrintf(45 * nd(rng)), -127, 127));
    }
    return q;
}

static int test(int first = 1, int last = 8) {
    need(first >= 1 && first <= last && last <= 8,"test row range");
    std::mt19937 rng(11);
    double worst = 0, worst_q = 0;
    const int pairs[][2] = {{26, 28}, {28, 28}, {27, 5}, {4, 4}, {3, 25}, {25, 26}, {5, 6}, {8, 27}, {6, 7}, {7, 8}, {28, 3}, {28, 5}, {27, 28}, {5, 5}, {6, 6}, {7, 7}, {8, 8}};
    for (const auto& f : pairs)
        for (int rows = 1; rows <= 8; ++rows) {
            const K::NativeExpertLayout L = layout(f[0], f[1]);
            const int groups = TOP + (rows == 1 ? 0 : rows == 3 ? 4 : 8);
            const Plan p = plan(rng, rows, groups, TOP);
            const int entries = p.start.back(), used = (int) p.expert.size();
            std::vector<uint8_t> blobs(L.bytes * (size_t) groups);
            for (auto& b : blobs) b = (uint8_t) rng();
            for (int e = 0; e < groups; ++e) {
                // scale codes of 0 to 2 octaves, bases that give outputs near 1
                uint8_t* const b = &blobs[L.bytes * (size_t) e];
                for (const auto& [at, n, m] : {std::tuple<size_t, int, int>{0, N, FF}, {L.up_off, N, FF}, {L.down_off, FF, N}})
                    for (size_t c = 0; c < (size_t) (m + 31) / 32 * 32 * T::chunks_per_row(n); ++c) b[at + c] &= 63;
                const float tail[4] = {4e-4f, 5e-4f, 3e-4f, 0};
                std::memcpy(b + L.tail_off, tail, 16);
            }
            const std::vector<uint8_t> xq = activations(rng, rows);
            // Consume the same random data in split runs; only partition GPU/reference work.
            if (rows < first || rows > last) continue;
            auto* dblob = device<uint8_t>(blobs.size(), blobs.data());
            std::vector<unsigned long long> ptr;
            for (const int e : p.expert) ptr.push_back((unsigned long long) (dblob + L.bytes * (size_t) e));
            const int32_t count = used;
            auto *dptr = device<unsigned long long>(ptr.size(), ptr.data());
            auto *ds = device<int32_t>(p.start.size(), p.start.data()), *dn = device<int32_t>(1, &count), *dd = device<int32_t>(p.dst.size(), p.dst.data()), *dt = device<int32_t>(p.tok.size(), p.tok.data());
            auto* dx = device<uint8_t>(xq.size(), xq.data());
            auto* scratch = device<uint8_t>((size_t) entries * 1024 + 256);
            auto* out = device<float>((size_t) (entries + 1) * N);
            std::vector<float> got((size_t) (entries + 1) * N);
            need(cudaMemset(out, 0x5a, got.size() * 4) == cudaSuccess && cudaMemset(scratch, 0, (size_t) entries * 1024 + 256) == cudaSuccess, "fill");
            need(K::experts_trellis_780m(L, dptr, ds, dn, dd, dt, groups + 3, dx, scratch, out, nullptr), "the formats are refused");
            need(cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess, "launch");
            need(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "download");
            std::vector<uint8_t> hq((size_t) entries * FF / 32 * 36);
            need(cudaMemcpy(hq.data(), scratch, hq.size(), cudaMemcpyDeviceToHost) == cudaSuccess, "download");
            std::vector<uint8_t> codes; std::vector<uint32_t> bits;
            std::vector<float> w((size_t) N);
            for (int g = 0; g < used; ++g) {
                const uint8_t* const b = &blobs[L.bytes * (size_t) p.expert[(size_t) g]];
                float tail[4];
                std::memcpy(tail, b + L.tail_off, 16);
                for (int c = p.start[(size_t) g]; c < p.start[(size_t) g + 1]; ++c) {
                    const uint8_t* const x = &xq[(size_t) p.tok[(size_t) c] * N / 32 * 36];
                    std::vector<double> h((size_t) FF), y((size_t) N);
                    for (int m = 0; m < 2; ++m)
                        for (int r = 0; r < FF; ++r) {
                            T::read_row(b + (m ? L.up_off : 0), N, FF, f[0], r, codes, bits);
                            T::decode_row(bits.data(), codes.data(), tail[m], N, f[0], w.data());
                            double s = 0;
                            for (int i = 0; i < N; ++i) s += (double) w[(size_t) i] * kb::half_at(x + i / 32 * 36) * (double) (int8_t) x[i / 32 * 36 + 4 + i % 32];
                            h[(size_t) r] = m ? h[(size_t) r] * s : s / (1 + std::exp(-s));
                        }
                    // the hidden values in blocks of 32: the device's int8 must be at most one step from these
                    std::vector<float> hd((size_t) FF);
                    for (int k = 0; k < FF / 32; ++k) {
                        double a = 0;
                        for (int j = 0; j < 32; ++j) a = std::max(a, std::fabs(h[(size_t) (32 * k + j)]));
                        const uint8_t* const q = &hq[((size_t) c * FF / 32 + k) * 36];
                        float d;
                        std::memcpy(&d, q, 4);
                        need(std::fabs(d - a / 127) <= 1e-5 * a, "a scale of the hidden values");
                        for (int j = 0; j < 32; ++j) {
                            const double v = (double) (int8_t) q[4 + j];
                            worst_q = std::max(worst_q, std::fabs(v - (a > 0 ? h[(size_t) (32 * k + j)] / (a / 127) : 0)));
                            hd[(size_t) (32 * k + j)] = (float) (v * d);
                        }
                    }
                    double err = 0, sum = 0;
                    for (int r = 0; r < N; ++r) {          // down with the device's own hidden values
                        T::read_row(b + L.down_off, FF, N, f[1], r, codes, bits);
                        T::decode_row(bits.data(), codes.data(), tail[2], FF, f[1], w.data());
                        double s = 0, size = 0;
                        for (int i = 0; i < FF; ++i) { const double v = (double) w[(size_t) i] * hd[(size_t) i]; s += v; size += std::fabs(v); }
                        const double e = std::fabs(got[(size_t) p.dst[(size_t) c] * N + r] - s);
                        worst = std::max(worst, e / (size + 1e-30));
                        err += e * e; sum += s * s;
                    }
                    need(std::isfinite(err), "a number");
                }
            }
            for (int i = 0; i < N; ++i) need(__builtin_bit_cast(uint32_t, got[(size_t) entries * N + i]) == 0x5a5a5a5au, "something behind the output was written");
            std::printf("formats %d / %d, %d rows, %d experts, %d entries: worst output %.2e of the sum of the products, hidden values at most %.3f steps from the exact ones\n", f[0], f[1], rows, used, entries, worst, worst_q);
            std::fflush(stdout);
            need(worst < 1e-6 && worst_q < 0.51, "too far from the host's arithmetic");
            cudaFree(dblob); cudaFree(dptr); cudaFree(ds); cudaFree(dn); cudaFree(dd); cudaFree(dt); cudaFree(dx); cudaFree(scratch); cudaFree(out);
        }
    std::printf("RESULT experts_trellis_test: ok\n");
    return 0;
}

// a prompt's rows through the other entry point must give the same bits as a window with the same experts, tokens and activations; and the matrices as FP16 the host's values
static int prompt_test() {
    std::mt19937 rng(23);
    for (const auto& f : {std::pair{26, 28}, std::pair{28, 28}, std::pair{27, 5}, std::pair{4, 3}}) {
        const K::NativeExpertLayout L = layout(f.first, f.second);
        const int experts = 40, tokens = 60;
        std::vector<uint8_t> blobs(L.bytes * (size_t) experts);
        for (auto& b : blobs) b = (uint8_t) rng();
        for (int e = 0; e < experts; ++e) {
            uint8_t* const b = &blobs[L.bytes * (size_t) e];
            for (const auto& [at, n, m] : {std::tuple<size_t, int, int>{0, N, FF}, {L.up_off, N, FF}, {L.down_off, FF, N}})
                for (size_t c = 0; c < (size_t) m * T::chunks_per_row(n); ++c) b[at + c] &= 63;
            const float tail[4] = {4e-4f, 5e-4f, 3e-4f, 0};
            std::memcpy(b + L.tail_off, tail, 16);
        }
        auto* dblob = device<uint8_t>(blobs.size(), blobs.data());
        // expert e has 0, 1, 2, ... rows, some none
        std::vector<int32_t> off{0}, src;
        std::vector<const uint8_t*> at;
        std::vector<unsigned long long> ptr;
        std::vector<int32_t> start, dst;
        for (int e = 0; e < experts; ++e) {
            const int n = e % 5 == 2 ? 0 : e < 24 ? (int) (rng() % 12) : (int) (rng() % 40);
            at.push_back(n ? dblob + L.bytes * (size_t) e : nullptr);
            if (n) { ptr.push_back((unsigned long long) at.back()); start.push_back(off.back()); }
            for (int i = 0; i < n; ++i) { dst.push_back((int32_t) src.size()); src.push_back((int32_t) (rng() % tokens)); }
            off.push_back(off.back() + n);
        }
        start.push_back(off.back());
        const int rows = off.back(), used = (int) ptr.size();
        const std::vector<uint8_t> xq = activations(rng, tokens);
        std::vector<uint8_t> xa((size_t) tokens * N / 64 * 80);
        for (size_t b = 0; b < (size_t) tokens * N / 32; ++b) {
            uint8_t* const to = &xa[b / 2 * 80];
            std::memcpy(to + 32 * (b & 1), &xq[b * 36 + 4], 32);
            const float d[2] = {(float) kb::half_at(&xq[b * 36]), 0};
            std::memcpy(to + 64 + 8 * (b & 1), d, 8);
        }
        auto *dx = device<uint8_t>(xq.size(), xq.data()), *da = device<uint8_t>(xa.size(), xa.data());
        auto *doff = device<int32_t>(off.size(), off.data()), *dsrc = device<int32_t>(src.size(), src.data()), *ds = device<int32_t>(start.size(), start.data()), *dd = device<int32_t>(dst.size(), dst.data()), *dn = device<int32_t>(1, &used);
        auto* dptr = device<unsigned long long>(ptr.size(), ptr.data());
        auto *h1 = device<uint8_t>((size_t) rows * 800 + 64), *h2 = device<uint8_t>((size_t) rows * 800 + 64);
        auto *y1 = device<float>((size_t) (rows + 1) * N), *y2 = device<float>((size_t) (rows + 1) * N);
        need(cudaMemset(y1, 0x5a, (size_t) (rows + 1) * N * 4) == cudaSuccess && cudaMemset(y2, 0x5a, (size_t) (rows + 1) * N * 4) == cudaSuccess, "fill");
        need(K::experts_trellis_780m(L, dptr, ds, dn, dd, dsrc, used, dx, h1, y1, nullptr), "the window's call");
        need(K::experts_trellis_prompt_780m(L, at.data(), experts, doff, dsrc, da, h2, y2, nullptr), "the prompt's call");
        need(cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess, "launch");
        std::vector<uint32_t> a((size_t) (rows + 1) * N), b(a.size());
        need(cudaMemcpy(a.data(), y1, a.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess && cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "download");
        size_t other = 0;
        for (size_t i = 0; i < a.size(); ++i) other += a[i] != b[i];
        for (int i = 0; i < N; ++i) need(b[(size_t) rows * N + i] == 0x5a5a5a5au, "something behind the prompt's output was written");
        auto* f16 = device<uint16_t>((size_t) 2 * FF * N);
        std::vector<uint16_t> g((size_t) 2 * FF * N);
        size_t wrong = 0;
        for (int m = 0; m < 3; ++m) {                      // gate and up interleaved, down
            const uint8_t* const w = dblob + (m == 0 ? 0 : m == 1 ? L.up_off : L.down_off);
            const int n = m < 2 ? N : FF, r = m < 2 ? FF : N, stride = m < 2 ? 2 * N : FF, fm = m < 2 ? f.first : f.second;
            need(K::trellis_to_f16(fm, w, (const float*) (dblob + L.tail_off) + m, n, r, f16 + (m == 1 ? N : 0), stride, nullptr) && cudaDeviceSynchronize() == cudaSuccess, "as FP16");
            need(cudaMemcpy(g.data(), f16, g.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "download");
            const uint8_t* const host = blobs.data() + (w - dblob);
            float base;
            std::memcpy(&base, blobs.data() + L.tail_off + 4 * m, 4);
            std::vector<uint8_t> codes; std::vector<uint32_t> bits; std::vector<float> v((size_t) n);
            for (int i = 0; i < r; i += 7) {
                T::read_row(host, n, r, fm, i, codes, bits);
                T::decode_row(bits.data(), codes.data(), base, n, fm, v.data());
                for (int j = 0; j < n; ++j) {
                    const uint16_t x = g[(m == 1 ? (size_t) N : 0) + (size_t) i * stride + j];
                    wrong += std::abs((int) x - (int) kb::to_half(v[(size_t) j])) > 1;      // (the last bit of the scale may differ)
                }
            }
        }
        std::printf("formats %d / %d, a prompt with %d rows of %d experts: %zu of %zu output values have other bits than the window's; as FP16: %zu wrong values\n", f.first, f.second, rows, used, other, a.size(), wrong);
        need(other == 0 && wrong == 0, "the prompt's experts");
        cudaFree(dblob); cudaFree(dx); cudaFree(da); cudaFree(doff); cudaFree(dsrc); cudaFree(ds); cudaFree(dd); cudaFree(dn); cudaFree(dptr); cudaFree(h1); cudaFree(h2); cudaFree(y1); cudaFree(y2); cudaFree(f16);
    }
    std::printf("RESULT experts_trellis_test prompt: ok\n");
    return 0;
}

// the plan of a window whose rows take ten of `groups` experts each, as the engine makes it: experts in the order in which they are met, dst = row * 10 + rank, tok = row
static Plan window_plan(std::mt19937& rng, int rows, int groups) {
    std::vector<int> chosen;
    for (int r = 0; r < rows; ++r) {
        std::vector<int> all((size_t) groups);
        for (int g = 0; g < groups; ++g) all[(size_t) g] = g;
        std::shuffle(all.begin(), all.end(), rng);
        chosen.insert(chosen.end(), all.begin(), all.begin() + TOP);
    }
    Plan p;
    for (const int e : chosen) if (std::find(p.expert.begin(), p.expert.end(), e) == p.expert.end()) p.expert.push_back(e);
    for (const int e : p.expert) {
        p.start.push_back((int) p.dst.size());
        for (int i = 0; i < rows * TOP; ++i) if (chosen[(size_t) i] == e) { p.dst.push_back(i); p.tok.push_back(i / TOP); }
    }
    p.start.push_back((int) p.dst.size());
    return p;
}

// one launch for everything: the weighted sums of what the separate launches give, always the same bits
static int fused_test() {
    std::mt19937 rng(31);
    for (const auto& f : {std::pair{26, 28}, std::pair{27, 28}, std::pair{28, 28}, std::pair{28, 5},
                          std::pair{5, 5}, std::pair{5, 6}, std::pair{5, 7}, std::pair{5, 8},
                          std::pair{6, 5}, std::pair{6, 6}, std::pair{6, 7}, std::pair{6, 8},
                          std::pair{7, 5}, std::pair{7, 6}, std::pair{7, 7}, std::pair{7, 8},
                          std::pair{8, 5}, std::pair{8, 6}, std::pair{8, 7}, std::pair{8, 8}}) {
        const int fg = f.first, fd = f.second;
        const K::NativeExpertLayout L = layout(fg, fd);
        for (int rows = 1; rows <= 8; ++rows) for (bool all_shared : {false,true}) {
            const int groups = all_shared ? TOP : TOP + (TOP / 2) * (rows - 1) + (rows > 4 ? TOP - 1 : 0), entries = TOP * rows;
            const Plan p = window_plan(rng, rows, groups);
            std::vector<uint8_t> blobs(L.bytes * (size_t) groups);
            for (auto& b : blobs) b = (uint8_t) rng();
            for (int e = 0; e < groups; ++e) {
                uint8_t* const b = &blobs[L.bytes * (size_t) e];
                for (const auto& [at, n, m] : {std::tuple<size_t, int, int>{0, N, FF}, {L.up_off, N, FF}, {L.down_off, FF, N}})
                    for (size_t c = 0; c < (size_t) m * T::chunks_per_row(n); ++c) b[at + c] &= 63;
                const float tail[4] = {4e-4f, 5e-4f, 3e-4f, 0};
                std::memcpy(b + L.tail_off, tail, 16);
            }
            auto* dblob = device<uint8_t>(blobs.size(), blobs.data());
            std::vector<unsigned long long> ptr;
            for (const int e : p.expert) ptr.push_back((unsigned long long) (dblob + L.bytes * (size_t) e));
            const int32_t count = (int32_t) p.expert.size();
            auto *dptr = device<unsigned long long>(ptr.size(), ptr.data());
            auto *ds = device<int32_t>(p.start.size(), p.start.data()), *dn = device<int32_t>(1, &count), *dd = device<int32_t>(p.dst.size(), p.dst.data()), *dt = device<int32_t>(p.tok.size(), p.tok.data());
            const std::vector<uint8_t> xq = activations(rng, rows);
            auto* dx = device<uint8_t>(xq.size(), xq.data());
            std::vector<float> w((size_t) entries), sh((size_t) rows * N);
            std::normal_distribution<float> nd;
            for (auto& v : w) v = 0.05f + 0.02f * std::fabs(nd(rng));
            for (auto& v : sh) v = 0.1f * nd(rng);
            auto *dw = device<float>(w.size(), w.data()), *dsh = device<float>(sh.size(), sh.data());
            auto *h1 = device<uint8_t>((size_t) entries * H_BYTES + 256), *h2 = device<uint8_t>((size_t) entries * H_BYTES + 256);
            auto *parts = device<float>((size_t) entries * N), *out = device<float>((size_t) (rows + 1) * N);
            auto* counters = device<unsigned>(128);
            need(K::experts_trellis_780m(L, dptr, ds, dn, dd, dt, entries, dx, h1, parts, nullptr) && cudaDeviceSynchronize() == cudaSuccess, "the separate launches");
            std::vector<float> y((size_t) entries * N), first, got((size_t) (rows + 1) * N);
            need(cudaMemcpy(y.data(), parts, y.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "download");
            for (int again = 0; again < 60; ++again) {
                need(cudaMemset(counters, 0, 512) == cudaSuccess && cudaMemset(out, 0x5a, got.size() * 4) == cudaSuccess && cudaMemset(h2, 0x7f, (size_t) entries * H_BYTES) == cudaSuccess, "fill");
                const K::ExpertsFused780 a{dptr, ds, dn, dd, dt, entries, rows, dx, h2, dw, dsh, out, counters};
                need(K::experts_trellis_fused_780m(L, a, nullptr), "the formats are refused");
                need(cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess && cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "the fused launch");
                if (again == 0) {
                    first = got;
                    double worst = 0;
                    for (int r = 0; r < rows; ++r)
                        for (int i = 0; i < N; ++i) {
                            double s = sh[(size_t) r * N + i], size = std::fabs(s);
                            for (int k = 0; k < TOP; ++k) { const double v = (double) w[(size_t) (TOP * r + k)] * y[(size_t) (TOP * r + k) * N + i]; s += v; size += std::fabs(v); }
                            worst = std::max(worst, std::fabs(got[(size_t) r * N + i] - s) / size);
                        }
                    std::printf("formats %d / %d in one launch, %d rows, %d experts: worst output %.2e of the sum of the sizes\n", fg, fd, rows, count, worst);
                    need(worst < 1e-6, "another sum than that of the separate launches");
                }
                need(std::memcmp(first.data(), got.data(), got.size() * 4) == 0, "another result the next time");
            }
            std::vector<uint8_t> hidden_separate((size_t)entries*FF/32*36), hidden_fused((size_t)entries*H_BYTES);
            need(cudaMemcpy(hidden_separate.data(),h1,hidden_separate.size(),cudaMemcpyDeviceToHost) == cudaSuccess && cudaMemcpy(hidden_fused.data(),h2,hidden_fused.size(),cudaMemcpyDeviceToHost) == cudaSuccess,"hidden download");
            for (int c = 0; c < entries; ++c) need(std::memcmp(hidden_separate.data()+(size_t)c*FF/32*36,hidden_fused.data()+(size_t)c*H_BYTES,FF/32*36) == 0,"hidden integer arithmetic differs");
            unsigned long long hash = 14695981039346656037ull;
            for (size_t i = 0; i < (size_t)rows*N; ++i) { hash ^= __builtin_bit_cast(uint32_t, first[i]); hash *= 1099511628211ull; }
            std::printf("BITS formats=%d/%d rows=%d all_shared=%d hash=%016llx\n",fg,fd,rows,(int)all_shared,hash);
            for (int i = 0; i < N; ++i) need(__builtin_bit_cast(uint32_t, got[(size_t) rows * N + i]) == 0x5a5a5a5au, "something behind the output was written");
            for (void* q : {(void*) dblob, (void*) dptr, (void*) ds, (void*) dn, (void*) dd, (void*) dt, (void*) dx, (void*) dw, (void*) dsh, (void*) h1, (void*) h2, (void*) parts, (void*) out, (void*) counters}) need(cudaFree(q) == cudaSuccess, "free");
        }
    }
    std::printf("RESULT experts_trellis_test fused: ok\n");
    return 0;
}

// Whole windows, distinct weight storage per layer; separate and fused interleaved.
static int q4bench(bool all_shared = false, int first = 1, int last = 8, bool trial = false) {
    need(first >= 1 && first <= last && last <= 8, "bench row range");
    std::mt19937 rng(5);
    constexpr int layers = S::G.n_layers;
    cudaStream_t st;
    const auto created = cudaStreamCreate(&st);
    if (created != cudaSuccess) std::fprintf(stderr, "cudaStreamCreate: %s (%d)\n", cudaGetErrorString(created), (int)created);
    need(created == cudaSuccess, "stream");
    cudaEvent_t begin, end;
    need(cudaEventCreate(&begin) == cudaSuccess && cudaEventCreate(&end) == cudaSuccess, "events");
    for (int rows = first; rows <= last; ++rows) {
        if (trial && rows != 1 && rows != 2 && rows != 3 && rows != 5 && rows != 8) continue;
        std::mt19937 plan_rng(5+rows);
        std::vector<Plan> plans;
        int experts = 0;
        size_t passes = 0, passes8 = 0, over4 = 0;
        const double unique[] = {0,1,1.8125,2.5625,3.25,3.875,4.4375,5,5.5};
        for (int l = 0; l < layers; ++l) {
            const int target = all_shared ? TOP : (int)std::floor(TOP*unique[rows] + (l&1)*0.5);
            Plan p;
            std::vector<int> chosen, previous;
            int fresh = 0;
            for (int r = 0; r < rows; ++r) {
                const int add = r == 0 ? TOP : (target-TOP)*r/(rows-1) - (target-TOP)*(r-1)/(rows-1);
                std::shuffle(previous.begin(),previous.end(),plan_rng);
                std::vector<int> current(previous.begin(),previous.begin()+(TOP-add));
                for (int k = 0; k < add; ++k) current.push_back(fresh++);
                std::shuffle(current.begin(),current.end(),plan_rng);
                chosen.insert(chosen.end(),current.begin(),current.end()); previous = current;
            }
            for (int e = 0; e < target; ++e) {
                p.expert.push_back(e); p.start.push_back((int)p.dst.size());
                for (int i = 0; i < rows*TOP; ++i) if (chosen[i] == e) { p.dst.push_back(i); p.tok.push_back(i/TOP); }
            }
            p.start.push_back((int)p.dst.size());
            plans.push_back(p);
            experts += (int) p.expert.size();
            for (size_t g = 0; g < p.expert.size(); ++g) {
                const int n = p.start[g+1] - p.start[g];
                passes += (n+3)/4; passes8 += (n+7)/8; over4 += n > 4;
            }
        }
        std::vector<std::pair<int,int>> formats = {{28,5}, {27,28}, {28,28}, {26,28}};
        for (int fg = 5; fg <= 8; ++fg) for (int fd = 5; fd <= 8; ++fd) formats.emplace_back(fg,fd);
        for (const auto& f : formats) {
            if (trial && f != std::pair{28,5} && f != std::pair{27,28} && f != std::pair{5,5} && f != std::pair{8,8}) continue;
            const auto L = layout(f.first, f.second);
            const size_t stride = (L.bytes+255)/256*256;
            auto* mem = device<uint8_t>(stride * experts);
            q4exp_fill(L,mem,stride,experts,rng(),st);
            need(cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess,"fill weights");
            for (int e : {0,experts-1}) {
                int tag = -1;
                need(cudaMemcpy(&tag,mem+stride*e+(size_t)FF*T::chunks_per_row(N),sizeof(tag),cudaMemcpyDeviceToHost) == cudaSuccess && tag == e,"distinct weight tag");
            }
            std::vector<unsigned long long> ptr;
            std::vector<int32_t> start, dst, tok, count;
            std::vector<size_t> ap, as, ae;
            for (const auto& p : plans) {
                ap.push_back(ptr.size()); as.push_back(start.size()); ae.push_back(dst.size());
                for (size_t g = 0; g < p.expert.size(); ++g) ptr.push_back((unsigned long long)(mem+stride*ptr.size()));
                start.insert(start.end(),p.start.begin(),p.start.end());
                dst.insert(dst.end(),p.dst.begin(),p.dst.end()); tok.insert(tok.end(),p.tok.begin(),p.tok.end());
                count.push_back((int)p.expert.size());
            }
            auto* dp = device<unsigned long long>(ptr.size(),ptr.data());
            auto *ds = device<int32_t>(start.size(),start.data()), *dd = device<int32_t>(dst.size(),dst.data()), *dt = device<int32_t>(tok.size(),tok.data()), *dn = device<int32_t>(count.size(),count.data());
            const auto x = activations(rng,rows);
            auto* dx = device<uint8_t>(x.size(),x.data());
            auto* hidden = device<uint8_t>((size_t)rows*TOP*H_BYTES+256);
            auto* parts = device<float>((size_t)rows*TOP*N);
            std::vector<float> weights(rows*TOP, 1.0f/TOP), shared(rows*N, 0.125f);
            auto *dw = device<float>(weights.size(),weights.data()), *sh = device<float>(shared.size(),shared.data()), *out = device<float>(shared.size());
            auto* counters = device<unsigned>(128*layers);
            std::vector<double> ms[2];
            for (int rep = rows == 1 && f.first == 28 && f.second == 5 ? -40 : rows <= 2 || all_shared ? -16 : -4; rep < 10; ++rep) for (int order = 0; order < 2; ++order) {
                const int fused = (order + rep + 40) % 2;
                need(cudaMemsetAsync(counters,0,512*layers,st) == cudaSuccess && cudaEventRecord(begin,st) == cudaSuccess, "begin");
                for (int l = 0; l < layers; ++l) {
                    const K::ExpertsFused780 a{dp+ap[l],ds+as[l],dn+l,dd+ae[l],dt+ae[l],rows*TOP,rows,dx,hidden,dw,sh,out,counters+128*l};
                    need(fused ? K::experts_trellis_fused_780m(L,a,st) : K::experts_trellis_780m(L,a.grp_ptr,a.grp_start,a.n_groups,a.ent_dst,a.ent_tok,a.cap_groups,dx,hidden,parts,st), "launch");
                }
                need(cudaEventRecord(end,st) == cudaSuccess && cudaEventSynchronize(end) == cudaSuccess && cudaGetLastError() == cudaSuccess, "end");
                float elapsed;
                need(cudaEventElapsedTime(&elapsed,begin,end) == cudaSuccess, "elapsed");
                if (rep > 0) ms[fused].push_back(elapsed);
            }
            std::vector<float> sums(shared.size()), reference((size_t)rows*TOP*N);
            need(cudaMemcpy(sums.data(),out,sums.size()*sizeof(float),cudaMemcpyDeviceToHost) == cudaSuccess && cudaMemcpy(reference.data(),parts,reference.size()*sizeof(float),cudaMemcpyDeviceToHost) == cudaSuccess,"bench outputs");
            double worst = 0;
            for (int r = 0; r < rows; ++r) for (int i = 0; i < N; ++i) {
                const float got = sums[(size_t)r*N+i];
                need(std::isfinite(got),"nonfinite bench output");
                double sum = shared[(size_t)r*N+i], size = std::fabs(sum);
                for (int k = 0; k < TOP; ++k) { const double v = (double)weights[r*TOP+k]*reference[((size_t)r*TOP+k)*N+i]; sum += v; size += std::fabs(v); }
                worst = std::max(worst,std::fabs(got-sum)/size);
            }
            need(worst < 1e-6,"bench weighted sum differs");
            std::printf("BENCH_CHECK rows=%d formats=%d/%d worst=%.2e\n",rows,f.first,f.second,worst);
            for (auto& v : ms) std::sort(v.begin(),v.end());
            const double bytes = (double)L.bytes*experts, roof = bytes/82e6;
            std::printf("Q4EXP rows=%d formats=%d/%d experts=%.3f passes=%.3f bytes=%.0f roof_ms=%.5f separate_ms=%.5f fused_ms=%.5f GBs=%.3f efficiency=%.4f fused_min=%.5f fused_max=%.5f\n",rows,f.first,f.second,(double)experts/layers,(double)passes/layers,bytes,roof,ms[0][4],ms[1][4],bytes/ms[1][4]/1e6,roof/ms[1][4],ms[1].front(),ms[1].back());
            std::printf("REUSE rows=%d formats=%d/%d over4=%zu experts=%d passes4=%zu passes8=%zu stride=%zu distinct_data=1\n",rows,f.first,f.second,over4,experts,passes,passes8,stride);
            std::fflush(stdout);
            for (void* p : {(void*)mem,(void*)dp,(void*)ds,(void*)dd,(void*)dt,(void*)dn,(void*)dx,(void*)hidden,(void*)parts,(void*)dw,(void*)sh,(void*)out,(void*)counters}) need(cudaFree(p) == cudaSuccess,"free");
        }
    }
    need(cudaEventDestroy(begin) == cudaSuccess && cudaEventDestroy(end) == cudaSuccess && cudaStreamDestroy(st) == cudaSuccess,"destroy");
    return 0;
}

static int bench() {
    std::mt19937 rng(5);
    cudaStream_t st;
    need(cudaStreamCreate(&st) == cudaSuccess, "stream");
    struct Kind { const char* name; K::NativeExpertLayout L; };
    K::NativeExpertLayout now;                              // production: IQ2_XXS, Q2_0
    now.gu_type = 16; now.d_type = 42; now.n_embd = N; now.n_ff = FF; now.gu_row = (N / 256) * 66; now.d_row = (FF / 64) * 18; now.up_off = now.gu_row * FF; now.down_off = 2 * now.up_off; now.bytes = now.down_off + now.d_row * N;
    const std::vector<Kind> kinds = {{"IQ2_XXS / Q2_0 (production)", now}, {"26 / 26", layout(26, 26)}, {"26 / 28", layout(26, 28)}, {"27 / 28", layout(27, 28)}, {"28 / 28", layout(28, 28)}, {"27 / 5", layout(27, 5)}, {"4 / 4", layout(4, 4)}};
    struct Shape { int rows, experts; };                    // distinct experts scaled with the geometry's top-k
    for (const Shape h : {Shape{1, TOP}, Shape{2, 2*TOP-2}, Shape{3, 3*TOP-4}, Shape{4, 4*TOP-7}, Shape{8, 6*TOP-4}}) {
        constexpr int LAYERS = S::G.n_layers;
        std::vector<Plan> plans;
        int most = 0, experts = 0;
        for (int l = 0; l < LAYERS; ++l) { plans.push_back(plan(rng, h.rows, h.experts, TOP)); most = std::max(most, plans.back().start.back()); experts += (int) plans.back().expert.size(); }
        std::printf("%d rows, %.1f experts a layer:\n", h.rows, (double) experts / LAYERS);
        for (const Kind& k : kinds) {
            const size_t stride = (k.L.bytes + 255) / 256 * 256, total = stride * (size_t) experts;
            auto* mem = device<uint8_t>(total);
            std::vector<uint32_t> r(stride / 4);
            for (auto& v : r) v = rng();
            if (k.L.gu_type < 100) {
                const uint16_t scale = kb::to_half(1e-4f);
                for (size_t at = 0; at < k.L.down_off; at += 66) std::memcpy((uint8_t*)r.data() + at, &scale, 2);
                for (size_t at = k.L.down_off; at < k.L.bytes; at += 18) std::memcpy((uint8_t*)r.data() + at, &scale, 2);
            }
            for (int e = 0; e < experts; ++e) {
                if (k.L.tail_off) { const float t[4] = {1e-6f, 1e-6f, 1e-6f, 0}; std::memcpy((uint8_t*) r.data() + k.L.tail_off, t, 16); }
                need(cudaMemcpy(mem + stride * (size_t) e, r.data(), stride, cudaMemcpyHostToDevice) == cudaSuccess, "upload");
            }
            std::vector<unsigned long long> ptr;
            std::vector<int32_t> start, dst, tok, n;
            std::vector<size_t> at_p, at_s, at_e;
            int e = 0;
            for (const Plan& p : plans) {
                at_p.push_back(ptr.size()); at_s.push_back(start.size()); at_e.push_back(dst.size());
                for (size_t i = 0; i < p.expert.size(); ++i) ptr.push_back((unsigned long long) (mem + stride * (size_t) e++));
                start.insert(start.end(), p.start.begin(), p.start.end()); dst.insert(dst.end(), p.dst.begin(), p.dst.end()); tok.insert(tok.end(), p.tok.begin(), p.tok.end());
                n.push_back((int32_t) p.expert.size());
            }
            auto *dptr = device<unsigned long long>(ptr.size(), ptr.data());
            auto *ds = device<int32_t>(start.size(), start.data()), *dd = device<int32_t>(dst.size(), dst.data()), *dt = device<int32_t>(tok.size(), tok.data()), *dn = device<int32_t>(n.size(), n.data());
            const std::vector<uint8_t> xq = activations(rng, h.rows);
            auto* dx = device<uint8_t>(xq.size(), xq.data());
            auto* scratch = device<uint8_t>((size_t) most * 1024 + 256);
            auto* out = device<float>((size_t) most * N);
            auto *weights = device<float>((size_t) most), *shared = device<float>((size_t) h.rows * N), *sums = device<float>((size_t) h.rows * N);
            auto* counters = device<unsigned>(128 * LAYERS);
            need(cudaMemset(weights, 0, (size_t) most * 4) == cudaSuccess && cudaMemset(shared, 0, (size_t) h.rows * N * 4) == cudaSuccess, "clear sum inputs");
            const bool can_fuse = k.L.d_type == 128 && k.L.gu_type >= 126;
            std::vector<double> ms[4];                             // 3: one launch, with the weighted sum
            for (int rep = 0; rep < 8; ++rep)
                for (int phase = 0; phase < (can_fuse ? 4 : 3); ++phase) {
                    need(cudaMemset(counters, 0, 512 * LAYERS) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess, "sync");
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int l = 0; l < LAYERS; ++l) {
                        if (phase == 3) {
                            const K::ExpertsFused780 a{dptr + at_p[(size_t) l], ds + at_s[(size_t) l], dn + l, dd + at_e[(size_t) l], dt + at_e[(size_t) l], h.rows * TOP, h.rows, dx, scratch, weights, shared, sums, counters + 128 * l};
                            need(K::experts_trellis_fused_780m(k.L, a, st), "launch");
                            continue;
                        }
                        const auto call = [&](auto&& f) { return f(k.L, dptr + at_p[(size_t) l], ds + at_s[(size_t) l], dn + l, dd + at_e[(size_t) l], dt + at_e[(size_t) l], (int64_t) h.rows * TOP, dx, scratch, out, st, phase); };
                        need(k.L.gu_type > 100 ? call([](auto... a) { return K::experts_trellis_780m(a...); }) : call([](auto... a) { return K::experts_780m(a..., 0); }), "launch");
                    }
                    need(cudaStreamSynchronize(st) == cudaSuccess && cudaGetLastError() == cudaSuccess, "run");
                    if (rep) ms[phase].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                }
            for (auto& v : ms) std::sort(v.begin(), v.end());
            const double read = (double) k.L.bytes * experts;
            std::printf("   %-30s %.2f GB: %6.2f ms = %4.1f GB/s, roof %.2f ms at 82 GB/s   (gate and up alone %6.2f, down alone %6.2f)", k.name, read / 1e9, ms[0][3], read / ms[0][3] / 1e6, read / 82e6, ms[1][3], ms[2][3]);
            if (can_fuse) std::printf("   ONE LAUNCH with the sum %6.2f ms = %4.1f GB/s", ms[3][3], read / ms[3][3] / 1e6);
            std::printf("\n");
            std::fflush(stdout);
            cudaFree(mem); cudaFree(dptr); cudaFree(ds); cudaFree(dd); cudaFree(dt); cudaFree(dn); cudaFree(dx); cudaFree(scratch); cudaFree(out); cudaFree(weights); cudaFree(shared); cudaFree(sums); cudaFree(counters);
        }
    }
    std::printf("RESULT experts_trellis_test bench: done\n");
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && (!std::strcmp(argv[1],"q4bench") || !std::strcmp(argv[1],"q4share") || !std::strcmp(argv[1],"q4trial")))
        return q4bench(!std::strcmp(argv[1],"q4share"),argc > 2 ? std::atoi(argv[2]) : 1,argc > 3 ? std::atoi(argv[3]) : 8,!std::strcmp(argv[1],"q4trial"));
    if (argc > 1 && !std::strcmp(argv[1],"ordinary")) return test(argc > 2 ? std::atoi(argv[2]) : 1,argc > 3 ? std::atoi(argv[3]) : 8);
    if (argc > 1 && !std::strcmp(argv[1],"prompt")) return prompt_test();
    return argc > 1 && !std::strcmp(argv[1],"bench") ? bench() : argc > 1 && !std::strcmp(argv[1],"fused") ? fused_test() : test() || prompt_test() || fused_test();
}
