// The hyper-connection read of a window in one launch (src/kernels/780m/hc_trellis.cu).
//   hc_trellis_test test            random matrices of every hidden size and format, 1 to 8 rows, against the host's arithmetic (with the same rounding of the activations to int8)
//   hc_trellis_test bench <file>    ms for the reads of a window with the matrices of a real file ("HCTREL01"), beside the three launches with the GGUF's Q8_0 matrices
#include "hctrellis_ref.hpp"
#include "strata/kernels/hc_780m.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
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
namespace SH = K::shape780m;
constexpr int N = SH::N, S = SH::HC, D = SH::D, LR = SH::LR;

namespace strata::kernels { void gpu_stamp(unsigned long long*, int, void*) {} }      // (the engine's profile, not linked here)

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
static std::vector<uint8_t> random_matrix(std::mt19937& rng, int n, int rows, int f) {
    std::vector<uint8_t> w(T::matrix_bytes(n, rows, f));
    for (auto& b : w) b = (uint8_t) rng();
    for (size_t c = 0; c < (size_t) (rows + 31) / 32 * 32 * T::chunks_per_row(n); ++c) w[c] &= 63;      // scales within two octaves
    return w;
}
// blocks of 32 rounded to int8 as the kernels do it
static void round_image(std::vector<double>& x) {
    for (size_t b = 0; b < x.size(); b += 32) {
        double most = 0;
        for (int i = 0; i < 32; ++i) most = std::max(most, std::fabs(x[b + (size_t) i]));
        if (most > 0) for (int i = 0; i < 32; ++i) x[b + (size_t) i] = std::round(x[b + (size_t) i] / (most / 127)) * (most / 127);
    }
}

struct Window {      // what the reads of a window work on
    int rows;
    float *R, *bo, *inj, *norm, *rs, *lo, *out, *mixed, *scratch;
    uint16_t* inject;
    uint8_t* q8;
    std::vector<float> hR, hbo, hinj, hnorm;
    std::vector<uint16_t> hinject;
    Window(std::mt19937& rng, int n, int kind = 0) : rows(n) {
        std::normal_distribution<float> nd;
        hR.resize((size_t) n * D); hbo.resize((size_t) n * N); hinj.resize((size_t) n * S); hnorm.resize(D); hinject.resize((size_t) S * D);
        for (size_t i = 0; i < hR.size(); ++i) hR[i] = nd(rng) * (i % 701 == 5 ? 30.0f : 1.0f);          // some values far out, as in the real streams
        for (auto& v : hbo) v = 0.5f * nd(rng);
        for (auto& v : hinj) v = 3.0f * nd(rng);
        for (auto& v : hnorm) v = 0.8f + 0.2f * nd(rng);
        for (auto& v : hinject) { const float f = 0.01f * nd(rng); uint32_t b; std::memcpy(&b, &f, 4); v = (uint16_t) (b >> 16); }
        if (kind) {
            for (size_t i = 0; i < hR.size(); ++i)
                hR[i] = kind == 1 ? 0.0f : kind == 2 ? (i & 1 ? -3.0f : 3.0f) : kind == 3 ? (i % N == 7 ? 30.0f : 0.0f) : kind == 5 ? 3.0f : (i & 1 ? -1.0f : 1.0f) * (i / 32 & 1 ? 16.0f : 1.0f);
            std::fill(hbo.begin(), hbo.end(), 0.0f);
        }
        R = device<float>(hR.size() + D);
        need(cudaMemcpy(R, hR.data(), hR.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "R upload"); bo = device<float>(hbo.size(), hbo.data()); inj = device<float>(hinj.size(), hinj.data()); norm = device<float>(D, hnorm.data()); inject = device<uint16_t>(hinject.size(), hinject.data());
        rs = device<float>((size_t) (n + 1) * S); lo = device<float>((size_t) n * LR); out = device<float>((size_t) (n + 1) * S); mixed = device<float>((size_t) (n + 1) * N); q8 = device<uint8_t>((size_t) (n + 1) * (N / 32) * 36);
        scratch = device<float>((size_t) n * D + 1024);
    }
    void args(K::FusedGrArgs* a, const void* down, const void* up, bool last) const {
        for (int t = 0; t < rows; ++t) {
            a[t] = K::FusedGrArgs{};
            a[t].R = a[t].R_out = R + (size_t) t * D; a[t].apply = true; a[t].bo_prev = bo + (size_t) t * N; a[t].inj_prev = inj + (size_t) t * S; a[t].w_norm = norm; a[t].w_inject = last ? nullptr : inject;
            a[t].eps = 1e-6f; a[t].lo = lo + (size_t) t * LR; a[t].rs = rs + (size_t) t * S; a[t].inject_out = out + (size_t) t * S; a[t].mixed = mixed + (size_t) t * N;
            a[t].q8_down = (const uint8_t*) down; a[t].q8_up = (const uint8_t*) up; a[t].q8_mixed = q8 + (size_t) t * (N / 32) * 36;
        }
    }
    void free() { for (void* p : {(void*) R, (void*) bo, (void*) inj, (void*) norm, (void*) inject, (void*) rs, (void*) lo, (void*) out, (void*) mixed, (void*) q8, (void*) scratch}) need(cudaFree(p) == cudaSuccess, "free"); }
};

static void read(const Window& w, const void* down, const void* up, bool last, void* stream) {
    K::FusedGrArgs a[8];
    w.args(a, down, up, last);
    bool q8 = false;
    need(K::hc_780m_read(a, w.rows, w.scratch, stream, nullptr, 0, q8) && q8, "hc_780m_read refuses");
}

static int test() {
    std::mt19937 rng(5);
    const float base_d = 2e-5f, base_u = 4e-3f;
    for (const auto [fd, fu] : {std::pair{8,8}, std::pair{6,8}, std::pair{6,7}, std::pair{5,6}})
        for (int hidden = 64; hidden <= LR; hidden += 64)
            for (int rows = 1; rows <= 8; ++rows)
                for (int kind = 0; kind < (hidden == LR ? 6 : 1); ++kind) {
                const std::vector<uint8_t> wd = random_matrix(rng, D, hidden, fd), wu = random_matrix(rng, hidden, D, fu);
                auto *dd = device<uint8_t>(wd.size(), wd.data()), *du = device<uint8_t>(wu.size(), wu.data()), *kd = device<uint8_t>(16), *ku = device<uint8_t>(16);
                need(K::hc_780m_trellis(kd, ku, {dd, du, hidden, fd, fu, base_d, base_u}), "hc_780m_trellis refuses");
                const hctrellis_ref::Matrix md(wd.data(), D, hidden, fd, base_d), mu(wu.data(), hidden, D, fu, base_u);
                Window w(rng, rows, kind);
                const size_t n = (size_t) rows;
                std::vector<float> first;
                for (int again = 0; again < 40; ++again) {                  // the counters come back to zero, and every time the same bits
                    const bool last = again == 39;                          // the final mixer has no inject
                    need(cudaMemcpy(w.R, w.hR.data(), w.hR.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess && cudaMemset(w.R + n * D, 0x5a, D * 4) == cudaSuccess && cudaMemset(w.mixed, 0x5a, (n + 1) * N * 4) == cudaSuccess &&
                         cudaMemset(w.rs, 0x5a, (n + 1) * S * 4) == cudaSuccess && cudaMemset(w.out, 0x5a, (n + 1) * S * 4) == cudaSuccess && cudaMemset(w.q8, 0x5a, (n + 1) * (N / 32 * 36)) == cudaSuccess, "fill");
                    read(w, kd, ku, last, nullptr);
                    need(cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess, "launch");
                    const auto mixed = host(w.mixed, (n + 1) * N);
                    for (int i = 0; i < N; ++i) need(__builtin_bit_cast(uint32_t, mixed[n * N + (size_t) i]) == 0x5a5a5a5au, "something behind the output was written");
                    if (again > 0) { need(std::memcmp(first.data(), mixed.data(), n * N * 4) == 0, "another result the next time"); if (!last) continue; }
                    first = mixed;
                    const auto R = host(w.R, (n + 1) * D), rs = host(w.rs, (n + 1) * S), out = host(w.out, (n + 1) * S);
                    const auto q8 = host(w.q8, (n + 1) * (N / 32 * 36));
                    double eR = 0, ers = 0, eo = 0, em = 0, pm = 0, worst = 0, eq = 0;
                    for (size_t t = 0; t < n; ++t) {
                        std::vector<double> x(D), image(D), lo((size_t) hidden), rr(S);
                        double inj[S] = {}, size[S] = {};
                        for (int c = 0; c < S; ++c) {
                            const double gate = 2 / (1 + std::exp(-0.25 * w.hinj[t * S + (size_t) c]));
                            double ss = 0;
                            for (int i = 0; i < N; ++i) {
                                const size_t at = (size_t) c * N + (size_t) i;
                                const double v = w.hR[t * D + at] + w.hbo[t * N + (size_t) i] * gate;
                                eR = std::max(eR, std::fabs(R[t * D + at] - v) / (1 + std::fabs(v)));
                                ss += v * v;
                                image[at] = v * w.hnorm[at];
                            }
                            rr[(size_t) c] = 1 / std::sqrt(ss / N + 1e-6);
                            ers = std::max(ers, std::fabs(rs[t * S + (size_t) c] / rr[(size_t) c] - 1));
                            for (int i = 0; i < N; ++i) {
                                const size_t at = (size_t) c * N + (size_t) i;
                                x[at] = image[at] * rr[(size_t) c];
                                for (int q = 0; q < S; ++q) { const double v = x[at] * kb::from_bf16(w.hinject[(size_t) q * D + at]); inj[q] += v; size[q] += std::fabs(v); }
                            }
                        }
                        for (int q = 0; q < S; ++q) if (!last) {
                            if (size[q] == 0) need(out[t*S+(size_t)q]==0,"nonzero inject of zero input");
                            else eo = std::max(eo, std::fabs(out[t * S + (size_t) q] - inj[q]) / size[q]);
                        }
                        round_image(image);
                        for (int c = 0; c < S; ++c) for (int i = 0; i < N; ++i) image[(size_t) (c * N + i)] *= rr[(size_t) c];
                        for (int k = 0; k < hidden; ++k) { const double v = 0.25 * md.dot(k, image.data()); lo[(size_t) k] = v / (1 + std::exp(-v)); }
                        round_image(lo);
                        for (int i = 0; i < N; ++i) {
                            double v = 0;
                            for (int c = 0; c < S; ++c) v += 0.25 * x[(size_t) (c * N + i)] / (1 + std::exp(-mu.dot(c * N + i, lo.data())));
                            const double e = mixed[t * N + (size_t) i] - v;
                            em += e * e; pm += v * v; worst = std::max(worst, std::fabs(e));
                        }
                        for (int b = 0; b < N / 32; ++b) {                  // the q8_1 image is that of `mixed`
                            float most = 0;
                            for (int i = 0; i < 32; ++i) most = std::max(most, std::fabs(mixed[t * N + (size_t) (32 * b + i)]));
                            const uint8_t* const q = &q8[t * (N / 32 * 36) + 36 * (size_t) b];
                            need(std::fabs(kb::half_at(q) - most / 127) <= 1e-3 * most / 127, "the scale of the q8_1 image");
                            for (int i = 0; i < 32; ++i) {
                                if (most == 0) need(q[4+i] == 0, "nonzero image of zero block");
                                else eq = std::max(eq, std::fabs((double) (int8_t) q[4 + i] - mixed[t * N + (size_t) (32 * b + i)] / (most / 127)));
                            }
                        }
                    }
                    if (again == 0 || last)
                        std::printf("formats %d / %d, %d hidden values, %d rows, kind %d%s: R %.1e, rs %.1e, inject %.1e, mixed %.1e of its size (worst value %.1e), image %.3f steps\n", fd, fu, hidden, rows, kind, last ? " (no inject)" : "", eR, ers, eo, pm == 0 ? std::sqrt(em) : std::sqrt(em / pm), worst, eq);
                    need(eR < 1e-6 && ers < 1e-5 && eo < 1e-5 && (pm == 0 ? em == 0 : std::sqrt(em / pm) < 2e-4) && eq < 0.51, "too far from the host's arithmetic");
                    for (int i = 0; i < D; ++i) need(__builtin_bit_cast(uint32_t, R[n * D + (size_t) i]) == 0x5a5a5a5au, "something behind R was written");
                    for (int i = 0; i < S; ++i) need(__builtin_bit_cast(uint32_t, rs[n * S + (size_t) i]) == 0x5a5a5a5au && (last || __builtin_bit_cast(uint32_t, out[n * S + (size_t) i]) == 0x5a5a5a5au), "something behind rs or inject_out was written");
                    for (int i = 0; i < N / 32 * 36; ++i) need(q8[n * (N / 32 * 36) + (size_t) i] == 0x5a, "something behind the q8_1 image was written");
                }
                w.free();
                for (void* p : {(void*) dd, (void*) du, (void*) kd, (void*) ku}) need(cudaFree(p) == cudaSuccess, "free");
            }
    std::printf("RESULT hc_trellis_test: ok\n");
    return 0;
}

static int bench(const char* path) {
    struct Entry { char name[64]; int32_t hidden, fd, fu, zero; float base_d, base_u; int64_t at, down, up; };
    std::ifstream f;
    int32_t count = 2 * SH::G.n_layers + 1;
    std::vector<Entry> index;
    static_assert(sizeof(Entry) == 112);
    if (path) {
        f.open(path, std::ios::binary);
        char magic[8];
        need(f.read(magic, 8) && !std::memcmp(magic, "HCTREL01", 8) && f.read((char*) &count, 4) && count > 0, "the file");
        index.resize((size_t) count);
        need((bool) f.read((char*) index.data(), (std::streamsize) (index.size() * sizeof(Entry))), "the file's index");
    } else {
        index.resize((size_t) count);
        for (auto& e : index) { e.hidden = LR; e.fd = 6; e.fu = 8; e.base_d = 2e-5f; e.base_u = 4e-3f; e.down = T::matrix_bytes(D, LR, 6); e.up = T::matrix_bytes(LR, D, 8); }
    }
    std::mt19937 rng(3);
    struct Half { uint8_t *kd, *ku, *od, *ou; };
    std::vector<Half> halves;
    double bytes = 0, hidden = 0;
    std::vector<uint8_t> q((size_t) D * LR / 32 * 34);
    for (auto& b : q) b = (uint8_t) (rng() & 15);
    const uint16_t s = kb::to_half(1e-4f);
    for (size_t b = 0; b < q.size(); b += 34) std::memcpy(&q[b], &s, 2);
    setenv("STRATA_780M_HC", "1", 1);
    for (const Entry& e : index) {
        std::vector<uint8_t> raw((size_t) (e.down + e.up));
        if (path) need(f.seekg(e.at) && f.read((char*) raw.data(), (std::streamsize) raw.size()), "the file's matrices");
        else {
            const auto d = random_matrix(rng, D, e.hidden, e.fd), u = random_matrix(rng, e.hidden, D, e.fu);
            std::copy(d.begin(), d.end(), raw.begin()); std::copy(u.begin(), u.end(), raw.begin() + e.down);
        }
        auto* m = device<uint8_t>(raw.size(), raw.data());
        Half h{device<uint8_t>(16), device<uint8_t>(16), device<uint8_t>(q.size(), q.data()), device<uint8_t>(q.size(), q.data())};
        need(K::hc_780m_trellis(h.kd, h.ku, {m, m + e.down, e.hidden, e.fd, e.fu, e.base_d, e.base_u}), "hc_780m_trellis refuses");
        need(K::hc_780m_pack(h.od, D, LR) && K::hc_780m_pack(h.ou, LR, D), "hc_780m_pack");
        halves.push_back(h);
        bytes += (double) raw.size();
        hidden += e.hidden;
    }
    std::printf("%d half layers, %.0f hidden values on average, %.1f MB: %.2f ms at 82 GB/s\n", count, hidden / count, bytes / 1e6, bytes / 82e6);
    cudaStream_t st;
    need(cudaStreamCreate(&st) == cudaSuccess, "stream");
    for (const int rows : {1, 2, 3, 4, 6, 8}) {
        Window w(rng, rows);
        std::vector<double> ms[2];
        for (int rep = 0; rep < 31; ++rep)
            for (int kind = 0; kind < 2; ++kind) {
                need(cudaMemcpy(w.R, w.hR.data(), w.hR.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess, "reset");
                const auto t0 = std::chrono::steady_clock::now();
                for (const Half& h : halves) read(w, kind ? h.kd : h.od, kind ? h.ku : h.ou, false, st);
                need(cudaStreamSynchronize(st) == cudaSuccess && cudaGetLastError() == cudaSuccess, "launch");
                if (rep) ms[kind].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
        for (auto& v : ms) std::sort(v.begin(), v.end());
        std::printf("%d rows: three launches with Q8_0 %.2f ms, one launch %.2f ms (fastest %.2f and %.2f), %.1f us a read\n", rows, ms[0][ms[0].size() / 2], ms[1][ms[1].size() / 2], ms[0][0], ms[1][0], 1000 * ms[1][ms[1].size() / 2] / count);
        std::fflush(stdout);
        w.free();
    }
    std::printf("RESULT hc_trellis_test bench: done\n");
    return 0;
}

int main(int argc, char** argv) {
    setenv("STRATA_780M_HC", "1", 1);
    return argc > 1 && !std::strcmp(argv[1], "bench") ? bench(argc > 2 ? argv[2] : nullptr) : test();
}
