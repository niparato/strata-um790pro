// The recurrent half of a layer in one launch (src/kernels/780m/mixer.cu).
//   mixer_test test     windows of 1 to 8 rows with accepted and rejected rows, random matrices: every output against the separate launches, the output matrix against the host's arithmetic
//   mixer_test bench [b|c]    all recurrent layers in order, interleaved medians; test [b|c] checks both shapes
#include "strata/kernels/dense56_780m.hpp"
#include "strata/kernels/mixer_780m.hpp"
#include "strata/kernels/trellis_780m.hpp"
#include "strata/kernels/verify_kernels.hpp"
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
namespace S = K::shape780m;
constexpr int N = S::N, C = S::C, HK = S::HK, HV = S::HV, ZV = S::ZV;
static int FQ = 6, FZ = 5, FO = 7;
#ifdef Q4MIX_COMPARE
namespace strata::kernels {
void gdn_mixer_780m_before(int, const GdnMixer780&, const void*, const void*, const void*, void*);
}
static bool before = false;
#endif
#ifdef Q4MIX_TIMELINE
namespace strata::kernels { void gdn_mixer_780m_timeline(); }
#endif
constexpr size_t STATE = (size_t) 128 * HV * 128;

static void need(bool ok, const char* what) { if (!ok) { std::printf("FAILED: %s\n", what); std::exit(1); } }
template <class V> static V* device(size_t count, const V* from = nullptr) {
    V* p = nullptr;
    need(cudaMalloc((void**) &p, count * sizeof(V)) == cudaSuccess, "memory");
    if (from) need(cudaMemcpy(p, from, count * sizeof(V), cudaMemcpyHostToDevice) == cudaSuccess, "upload");
    else need(cudaMemset(p, 0, count * sizeof(V)) == cudaSuccess, "zero");
    return p;
}
template <class V> static std::vector<V> host(const V* p, size_t count) {
    std::vector<V> v(count);
    need(cudaMemcpy(v.data(), p, count * sizeof(V), cudaMemcpyDeviceToHost) == cudaSuccess, "download");
    return v;
}
template <class V> static void put(V* p, const std::vector<V>& v) { need(cudaMemcpy(p, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice) == cudaSuccess, "upload"); }

struct Layer {
    uint8_t* key[3];                                       // the addresses that stand for the GGUF's q/k/v, z and output matrices
    std::vector<uint8_t> w[3];
    float base[3] = {4e-5f, 5e-5f, 3e-5f};
    uint16_t *alpha, *beta;
    float *dt, *ssm_a, *conv, *gamma;
};
static const int kIn[3] = {N, N, ZV}, kOut[3] = {C, ZV, N};
static int kF[3] = {FQ, FZ, FO};
static std::vector<Layer> layers(std::mt19937& rng, int count, const char* path) {
    struct Entry { char name[64]; int32_t f, n, rows; float base; int64_t at, bytes; };
    std::vector<Layer> ls((size_t) count);
    std::vector<Entry> index;
    int64_t at = 12 + (int64_t) (3 * ls.size() * sizeof(Entry));
    std::normal_distribution<float> nd;
    for (int l = 0; l < count; ++l) {
        Layer& y = ls[(size_t) l];
        for (int i = 0; i < 3; ++i) {
            y.w[i].resize(T::matrix_bytes(kIn[i], kOut[i], kF[i]));
            for (auto& b : y.w[i]) b = (uint8_t) rng();
            for (size_t c = 0; c < (size_t) kOut[i] * T::chunks_per_row(kIn[i]); ++c) y.w[i][c] &= 63;
            Entry e{};
            std::snprintf(e.name, 64, "l%d.%d", l, i);
            e.f = kF[i]; e.n = kIn[i]; e.rows = kOut[i]; e.base = y.base[i]; e.at = at; e.bytes = (int64_t) y.w[i].size();
            at += e.bytes;
            index.push_back(e);
        }
        std::vector<uint16_t> a((size_t) HV * N), b((size_t) HV * N);
        for (auto* v : {&a, &b}) for (auto& x : *v) { const float f = 0.01f * nd(rng); uint32_t u; std::memcpy(&u, &f, 4); x = (uint16_t) (u >> 16); }
        std::vector<float> dt((size_t) HV), sa((size_t) HV), conv((size_t) C * 4), gm(128);
        for (auto& x : dt) x = -2 + nd(rng);
        for (auto& x : sa) x = -0.02f - 0.01f * std::fabs(nd(rng));
        for (auto& x : conv) x = 0.25f + 0.2f * nd(rng);
        for (auto& x : gm) x = 1 + 0.1f * nd(rng);
        y.alpha = device<uint16_t>(a.size(), a.data()); y.beta = device<uint16_t>(b.size(), b.data());
        y.dt = device<float>(HV, dt.data()); y.ssm_a = device<float>(HV, sa.data()); y.conv = device<float>(conv.size(), conv.data()); y.gamma = device<float>(128, gm.data());
    }
    {
        std::ofstream o(path, std::ios::binary);
        const int32_t n = (int32_t) index.size();
        o.write("TRELLIS1", 8); o.write((const char*) &n, 4); o.write((const char*) index.data(), (std::streamsize) (index.size() * sizeof(Entry)));
        for (const Layer& l : ls) for (const auto& w : l.w) o.write((const char*) w.data(), (std::streamsize) w.size());
    }
    for (int l = 0; l < count; ++l) {
        Layer& y = ls[(size_t) l];
        for (int i = 0; i < 3; ++i) {
            y.key[i] = device<uint8_t>(16);
            char name[64];
            std::snprintf(name, 64, "l%d.%d", l, i);
            need(K::trellis_dense_pack(name, y.key[i], kIn[i], kOut[i]), "the file's matrix");
        }
        for (int rows = 0; rows <= 9; ++rows) {
            const bool eligible = rows >= 1 && rows <= 8 && !(HV == 32 && (rows == 5 || rows == 6));
            need(K::gdn_mixer_780m_ready(rows, y.key[0], y.key[1], y.key[2]) == eligible, "matrix/row dispatch eligibility");
        }
    }
    K::gdn_mixer_780m_prepare();
    return ls;
}

struct Run {                                               // one way to compute the windows: its state and its outputs
    float *state, *hist, *qkv, *h, *gate, *beta, *z, *out, *y;
    uint8_t* yq;
    unsigned* sync;
    K::Gdn780mBank bank[2];
    Run() {
        sync = device<unsigned>(128);
        need(cudaMemset(sync, 0, 512) == cudaSuccess, "clear mixer sync");
        state = device<float>(STATE); hist = device<float>((size_t) C * 3); qkv = device<float>(9 * (size_t) C); h = device<float>(9 * (size_t) C); gate = device<float>(9 * HV); beta = device<float>(9 * HV);
        z = device<float>(9 * (size_t) ZV); out = device<float>(9 * (size_t) N); y = device<float>(9 * (size_t) ZV); yq = device<uint8_t>(9 * (size_t) ZV / 32 * 36);
        for (auto& b : bank) {
            b = {device<float>(16 * HK * 128), device<float>(16 * HV * 128), device<float>(16 * HV)};
            need(cudaMemset(b.k, 0, 16 * HK * 128 * 4) == cudaSuccess && cudaMemset(b.delta, 0, 16 * HV * 128 * 4) == cudaSuccess && cudaMemset(b.g, 0, 16 * HV * 4) == cudaSuccess, "clear banks");
        }
        need(cudaMemset(hist, 0, (size_t) C * 3 * 4) == cudaSuccess, "clear history");
    }
};
struct Input { std::vector<float> x; std::vector<uint8_t> q; };
static Input input(std::mt19937& rng, int rows) {
    Input a{std::vector<float>((size_t) rows * N), std::vector<uint8_t>((size_t) rows * N / 32 * 36)};
    std::normal_distribution<float> nd;
    for (size_t b = 0; b < a.x.size() / 32; ++b) {
        float most = 0;
        for (int j = 0; j < 32; ++j) { a.x[32 * b + (size_t) j] = b % 17 == 0 ? 0.0f : b % 17 == 1 ? (j & 1 ? -3.0f : 3.0f) : b % 17 == 2 ? (j == 7 ? 20.0f : 0.0f) : nd(rng); most = std::max(most, std::fabs(a.x[32 * b + (size_t) j])); }
        const uint16_t s = kb::to_half(most / 127);
        std::memcpy(&a.q[36 * b], &s, 2);
        for (int j = 0; j < 32; ++j) a.q[36 * b + 4 + (size_t) j] = (uint8_t) (int8_t) std::clamp((int) std::lrintf(most > 0 ? a.x[32 * b + (size_t) j] / (most / 127) : 0.0f), -127, 127);
    }
    return a;
}

static void separate(const Layer& l, Run& r, const float* x, const uint8_t* xq, int rows, const K::Gdn780mControl* ctl, cudaStream_t st) {
    const K::Dense56Out m[] = {{l.key[0], r.qkv, C}, {l.key[1], r.z, ZV}};
    need(K::dense56_mmvq_n(m, 2, xq, N, rows, st), "q/k/v and z");
    K::gdn_conv_l2_multi(r.hist, r.qkv, l.conv, r.h, C, 2 * HK, 1e-5f, rows, st, 0, false);
    K::gdn_ab_multi(x, l.alpha, l.beta, l.dt, l.ssm_a, r.gate, r.beta, N, HV, rows, st);
    K::gdn_780m_window(r.state, r.h, C, r.gate, r.beta, r.z, l.gamma, 1e-5f, r.y, r.yq, HK, HV, rows, ctl, r.bank[0], r.bank[1], st);
    need(K::dense56_mmvq(l.key[2], r.yq, r.out, ZV, N, rows, st), "the output matrix");
}
static void fused(const Layer& l, Run& r, const float* x, const uint8_t* xq, int rows, const K::Gdn780mControl* ctl, cudaStream_t st) {
    const K::GdnMixer780 a{x, xq, l.alpha, l.beta, l.dt, l.ssm_a, r.hist, l.conv, r.state, l.gamma, 1e-5f, ctl, r.bank[0], r.bank[1], r.qkv, r.h, r.gate, r.beta, r.z, r.out, r.y};
#ifdef Q4MIX_COMPARE
    if (before) { K::gdn_mixer_780m_before(rows, a, l.key[0], l.key[1], l.key[2], st); return; }
#endif
    K::gdn_mixer_780m(rows, a, l.key[0], l.key[1], l.key[2], r.sync, st);
}
static double far(const std::vector<float>& a, const std::vector<float>& b, size_t n) {      // root of the share of the squares
    double e = 0, p = 0;
    for (size_t i = 0; i < n; ++i) { need(std::isfinite(a[i]) && std::isfinite(b[i]), "a number"); e += ((double) a[i] - b[i]) * ((double) a[i] - b[i]); p += (double) a[i] * a[i]; }
    return std::sqrt(e / (p + 1e-300));
}

static void review_streams(const std::vector<Layer>& ls, std::mt19937& rng) {
    Run r[2];
    cudaStream_t st[2];
    cudaGraph_t graph[2]; cudaGraphExec_t exec[2];
    auto* ctl = device<K::Gdn780mControl>(1);
    put(ctl, std::vector<K::Gdn780mControl>{{0, 0, 0}});
    const int rows[2] = {3, 8};
    float* dx[2][2]; uint8_t* dq[2][2];
    std::vector<float> expected[2][2];
    for (int j = 0; j < 2; ++j) {
        need(cudaStreamCreate(&st[j]) == cudaSuccess && cudaMemset(r[j].state, 0, STATE * 4) == cudaSuccess, "review setup");
        need(cudaMemset(r[j].out + rows[j] * N, 0x5a, N * 4) == cudaSuccess, "review guard");
        for (int p = 0; p < 2; ++p) {
            const Input in = input(rng, rows[j]);
            dx[j][p] = device<float>(in.x.size(), in.x.data()); dq[j][p] = device<uint8_t>(in.q.size(), in.q.data());
            fused(ls[j], r[j], dx[j][p], dq[j][p], rows[j], ctl, st[j]);
            need(cudaStreamSynchronize(st[j]) == cudaSuccess, "review serial");
            expected[j][p] = host(r[j].out, (rows[j] + 1) * N);
        }
    }
    auto check = [&](int p) {
        for (int j = 0; j < 2; ++j) {
            need(cudaStreamSynchronize(st[j]) == cudaSuccess, "review concurrent");
            const auto got = host(r[j].out, (rows[j] + 1) * N);
            need(!std::memcmp(got.data(), expected[j][p].data(), got.size() * 4), "review mixer output/guard");
        }
    };
    for (int i = 0; i < 40; ++i) {
        for (int j = 0; j < 2; ++j) fused(ls[j], r[j], dx[j][i & 1], dq[j][i & 1], rows[j], ctl, st[j]);
        check(i & 1);
    }
    for (int j = 0; j < 2; ++j) {
        need(cudaStreamBeginCapture(st[j], hipStreamCaptureModeGlobal) == cudaSuccess, "review capture");
        fused(ls[j], r[j], dx[j][0], dq[j][0], rows[j], ctl, st[j]);
        need(cudaStreamEndCapture(st[j], &graph[j]) == cudaSuccess && cudaGraphInstantiate(&exec[j], graph[j], nullptr, nullptr, 0) == cudaSuccess, "review instantiate");
    }
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 2; ++j) need(cudaGraphLaunch(exec[j], st[j]) == cudaSuccess, "review replay");
        check(0);
    }
    for (int j = 0; j < 2; ++j) {
        cudaGraphExecDestroy(exec[j]); cudaGraphDestroy(graph[j]); cudaStreamDestroy(st[j]);
        for (int p = 0; p < 2; ++p) { cudaFree(dx[j][p]); cudaFree(dq[j][p]); }
    }
    cudaFree(ctl);
    std::puts("REVIEW mixer: 40 alternating two-stream launches and 5 paired graph replays bitwise match serial, with guards");
}

static int test(const char* path) {
    std::mt19937 rng(77);
    const std::vector<Layer> ls = layers(rng, 2, path);
    Run a, b;
#ifdef Q4MIX_COMPARE
    Run old;
#endif
    std::normal_distribution<float> nd;
    {
        std::vector<float> s(STATE), h((size_t) C * 3);
        for (auto& v : s) v = 0.01f * nd(rng);
        for (auto& v : h) v = nd(rng);
        for (Run* r : {&a, &b}) { put(r->state, s); put(r->hist, h); }
#ifdef Q4MIX_COMPARE
        put(old.state, s); put(old.hist, h);
#endif
    }
    auto* ctl = device<K::Gdn780mControl>(1);
    int pending = 0, bank = 0;
    double worst[7] = {}, worst_out = 0, worst_image = 0;
    for (int w = 0; w < 64; ++w) {
        const int rows = w < 8 ? w + 1 : 1 + (int) (rng() % 8), accepted = (int) (rng() % (unsigned) (rows + 1)), merge = pending + rows > 16;
        const Layer& l = ls[(size_t) w & 1];
        const Input in = input(rng, rows);
        auto* dx = device<float>(in.x.size(), in.x.data());
        auto* dq = device<uint8_t>(in.q.size(), in.q.data());
        put(ctl, std::vector<K::Gdn780mControl>{{pending, merge, bank}});
        for (float* p : {b.out + (size_t) rows * N, b.h + (size_t) rows * C, b.qkv + (size_t) rows * C}) need(cudaMemset(p, 0x5a, N * 4) == cudaSuccess, "guard");
        separate(l, a, dx, dq, rows, ctl, nullptr);
#ifdef Q4MIX_COMPARE
        before = true;
        fused(l, old, dx, dq, rows, ctl, nullptr);
        before = false;
#endif
        fused(l, b, dx, dq, rows, ctl, nullptr);
        need(cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess, "launch");
        const size_t n = (size_t) rows;
#ifdef Q4MIX_COMPARE
        const struct { const float *a, *b; size_t count; } exact[] = {
            {old.qkv, b.qkv, n * C}, {old.h, b.h, n * C}, {old.gate, b.gate, n * HV}, {old.beta, b.beta, n * HV},
            {old.z, b.z, n * ZV}, {old.out, b.out, n * N}, {old.y, b.y, n * HV * 64}, {old.state, b.state, STATE},
            {old.bank[0].delta, b.bank[0].delta, 16 * HV * 128}, {old.bank[1].delta, b.bank[1].delta, 16 * HV * 128},
            {old.bank[0].k, b.bank[0].k, 16 * HK * 128}, {old.bank[1].k, b.bank[1].k, 16 * HK * 128},
            {old.bank[0].g, b.bank[0].g, 16 * HV}, {old.bank[1].g, b.bank[1].g, 16 * HV}, {old.hist, b.hist, 3 * C}};
        for (auto v : exact) {
            const auto x = host(v.a, v.count), y = host(v.b, v.count);
            need(std::memcmp(x.data(), y.data(), v.count * sizeof(float)) == 0, "not bit identical to the initial mixer");
        }
#endif
        const struct { float *p, *q; size_t each; } same[] = {{a.qkv, b.qkv, C}, {a.h, b.h, C}, {a.gate, b.gate, HV}, {a.beta, b.beta, HV}, {a.z, b.z, ZV}, {a.out, b.out, N}, {a.state, b.state, STATE / n}};
        for (int i = 0; i < 7; ++i) worst[i] = std::max(worst[i], far(host(same[i].p, n * same[i].each), host(same[i].q, n * same[i].each), n * same[i].each));
        for (const float* p : {b.out + n * N, b.h + n * C, b.qkv + n * C}) for (const float v : host(p, N)) need(__builtin_bit_cast(uint32_t, v) == 0x5a5a5a5au, "something behind an output was written");
        {   // the int8 image of the recurrence's output, and the output matrix times it
            const auto y = host(a.y, n * ZV), out = host(b.out, n * N);
            const auto im = host((const uint8_t*) b.y, n * HV * 256);
            std::vector<uint8_t> codes; std::vector<uint32_t> bits; std::vector<float> wt((size_t) ZV);
            for (size_t t = 0; t < n; ++t) {
                std::vector<double> v((size_t) ZV);
                for (int i = 0; i < ZV; ++i) {
                    const uint8_t* const p = &im[t * HV * 256 + (size_t) (i / 128) * 256 + (size_t) (i % 128 / 32) * 36];
                    float d;
                    std::memcpy(&d, p, 4);
                    v[(size_t) i] = (double) d * (int8_t) p[4 + i % 32];
                    worst_image = std::max(worst_image, d > 0 ? std::fabs(v[(size_t) i] - y[t * ZV + (size_t) i]) / d : 0.0);
                }
                for (int r = 0; r < N; r += 97) {
                    T::read_row(l.w[2].data(), ZV, N, FO, r, codes, bits);
                    T::decode_row(bits.data(), codes.data(), l.base[2], ZV, FO, wt.data());
                    double s = 0, size = 0;
                    for (int i = 0; i < ZV; ++i) { const double q = (double) wt[(size_t) i] * v[(size_t) i]; s += q; size += std::fabs(q); }
                    worst_out = std::max(worst_out, std::fabs(out[t * N + (size_t) r] - s) / size);
                }
            }
        }
        if (merge) { bank ^= 1; pending = 0; }
        pending += accepted;
        if (w == 31 || w == 63) {                              // the pairs go into the state
            put(ctl, std::vector<K::Gdn780mControl>{{pending, 0, bank}});
#ifdef Q4MIX_COMPARE
            K::gdn_780m_settle(old.state, HK, HV, ctl, old.bank[0], old.bank[1], nullptr);
#endif
            for (Run* r : {&a, &b}) K::gdn_780m_settle(r->state, HK, HV, ctl, r->bank[0], r->bank[1], nullptr);
            need(cudaDeviceSynchronize() == cudaSuccess, "settle");
            const double s = far(host(a.state, STATE), host(b.state, STATE), STATE);
            std::printf("%d windows: the settled states differ by %.1e\n", w + 1, s);
            need(s < 1e-4, "the states");
            pending = 0;
        }
        need(cudaFree(dx) == cudaSuccess && cudaFree(dq) == cudaSuccess, "free");
    }
    std::printf("64 windows, against the separate launches: q/k/v %.1e, behind the convolution %.1e, gate %.1e, beta %.1e, z %.1e, output %.1e (its activations are rounded a little differently), state %.1e;\n"
                "image of the recurrence's output at most %.3f steps off, output matrix %.1e of the sum of the products\n", worst[0], worst[1], worst[2], worst[3], worst[4], worst[5], worst[6], worst_image, worst_out);
    need(worst[0] < 1e-6 && worst[1] < 1e-5 && worst[2] < 1e-5 && worst[3] < 1e-5 && worst[4] < 1e-6 && worst[5] < 2e-3 && worst[6] < 1e-4 && worst_image < 0.6 && worst_out < 1e-6, "too far from the separate launches");
    // the same launch again and again: the same bits, and nobody waits for ever
    for (int rows = 1; rows <= 8; ++rows) {
        const Input in = input(rng, rows);
        auto* dx = device<float>(in.x.size(), in.x.data());
        auto* dq = device<uint8_t>(in.q.size(), in.q.data());
        put(ctl, std::vector<K::Gdn780mControl>{{0, 0, 0}});
        std::vector<float> first;
        for (int again = 0; again < 40; ++again) {
            fused(ls[0], b, dx, dq, rows, ctl, nullptr);
            need(cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess, "launch");
            const auto o = host(b.out, (size_t) rows * N);
            if (again == 0) first = o;
            need(std::memcmp(first.data(), o.data(), o.size() * 4) == 0, "another result the next time");
        }
        need(cudaFree(dx) == cudaSuccess && cudaFree(dq) == cudaSuccess, "free");
    }
#ifdef Q4MIX_COMPARE
    std::printf("Initial mixer comparison: bit identical outputs, image, state, history and both pending banks, all 64 windows\n");
#endif
    review_streams(ls, rng);
    std::printf("RESULT mixer_test: ok\n");
    return 0;
}

static int bench(const char* path, bool merge) {
    constexpr int LAYERS = S::G.n_gdn_layers();
    std::mt19937 rng(8);
    const std::vector<Layer> ls = layers(rng, LAYERS, path);
    Run r;
    std::vector<float*> states;
    for (int l = 0; l < LAYERS; ++l) {
        states.push_back(device<float>(STATE));
        need(cudaMemset(states.back(), 0, STATE * 4) == cudaSuccess, "clear state");
    }
    auto* ctl = device<K::Gdn780mControl>(1);
    put(ctl, std::vector<K::Gdn780mControl>{{6, (int) merge, 0}});
    std::normal_distribution<float> nd;
    std::vector<float> keys(16 * HK * 128), delta(16 * HV * 128), gates(16 * HV, 0.98f);
    for (auto& v : keys) v = nd(rng) / std::sqrt(128.0f);
    for (auto& v : delta) v = nd(rng) * 0.05f;
    put(r.bank[0].k, keys); put(r.bank[0].delta, delta); put(r.bank[0].g, gates);
    cudaStream_t st;
    need(cudaStreamCreate(&st) == cudaSuccess, "stream");
    double bytes = (double) STATE * 4 * (merge ? 3 : 1);
    for (int i = 0; i < 3; ++i) bytes += (double) ls[0].w[i].size();
    bytes += 4.0 * HV * N + 4.0 * C * 7 + 4.0 * (HV * 2 + 128);
    std::printf("%d layers, merge=%d, weights/state/gates/history %.6f MB: %.4f ms at 82 GB/s (excludes intermediate and pending-bank traffic)\n", LAYERS, (int) merge, LAYERS * bytes / 1e6, LAYERS * bytes / 82e6);
    const Input warm = input(rng, 3);
    auto* wx = device<float>(warm.x.size(), warm.x.data());
    auto* wq = device<uint8_t>(warm.q.size(), warm.q.data());
    for (int rep = 0; rep < 100; ++rep)
        for (int l = 0; l < LAYERS; ++l) { r.state = states[(size_t) l]; fused(ls[(size_t) l], r, wx, wq, 3, ctl, st); }
    need(cudaStreamSynchronize(st) == cudaSuccess, "warmup");
    need(cudaFree(wx) == cudaSuccess && cudaFree(wq) == cudaSuccess, "free warmup");
    for (int rows = 1; rows <= 8; ++rows) {
        const Input in = input(rng, rows);
        auto* dx = device<float>(in.x.size(), in.x.data());
        auto* dq = device<uint8_t>(in.q.size(), in.q.data());
#ifdef Q4MIX_COMPARE
        constexpr int variants = 2, rounds = 13;
#else
        constexpr int variants = 3, rounds = 25;
#endif
        std::vector<double> ms[variants];
        for (int rep = 0; rep < rounds; ++rep)
            for (int order = 0; order < variants; ++order) {
                const int kind = (order + rep) % variants;
#ifdef Q4MIX_COMPARE
                before = !kind;
#endif
                need(cudaStreamSynchronize(st) == cudaSuccess, "sync");
                const auto t0 = std::chrono::steady_clock::now();
                for (int l = 0; l < LAYERS; ++l) {
                    r.state = states[(size_t) l];
#ifdef Q4MIX_COMPARE
                    fused(ls[(size_t) l], r, dx, dq, rows, ctl, st);
#else
                    const Layer& layer = ls[(size_t) l];
                    const bool use_fused = kind == 1 || (kind == 2 && K::gdn_mixer_780m_ready(rows, layer.key[0], layer.key[1], layer.key[2]));
                    if (use_fused) fused(layer, r, dx, dq, rows, ctl, st);
                    else separate(ls[(size_t) l], r, dx, dq, rows, ctl, st);
#endif
                }
                need(cudaStreamSynchronize(st) == cudaSuccess && cudaGetLastError() == cudaSuccess, "launch");
                if (rep >= 4) ms[kind].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
        for (auto& v : ms) std::sort(v.begin(), v.end());
#ifdef Q4MIX_COMPARE
        const double old = ms[0][ms[0].size() / 2], now = ms[1][ms[1].size() / 2];
        std::printf("%d rows: before %.4f ms, now %.4f ms, layer %.2f us, roof %.2f%%, gain %.2f%% (fastest %.4f and %.4f)\n", rows, old, now, now * 1000 / LAYERS, 100 * LAYERS * bytes / 82e6 / now, 100 * (old / now - 1), ms[0][0], ms[1][0]);
        for (int kind = 0; kind < 2; ++kind) { std::printf("samples %d:", kind); for (double v : ms[kind]) std::printf(" %.4f", v); std::printf("\n"); }
#else
        std::printf("%d rows: separate launches %.2f ms, one launch %.2f ms (fastest %.2f and %.2f)\n", rows, ms[0][ms[0].size() / 2], ms[1][ms[1].size() / 2], ms[0][0], ms[1][0]);
        std::printf("dispatch %d rows: separate %.6f ms, fused %.6f ms, selected %.6f ms; %zu interleaved samples each\n", rows, ms[0][ms[0].size()/2], ms[1][ms[1].size()/2], ms[2][ms[2].size()/2], ms[0].size());
#endif
        std::fflush(stdout);
        need(cudaFree(dx) == cudaSuccess && cudaFree(dq) == cudaSuccess, "free");
    }
    std::printf("RESULT mixer_test bench: done\n");
    return 0;
}

int main(int argc, char** argv) {
    const char* path = "mixer_test.trellis";
    setenv("STRATA_780M_TRELLIS", path, 1);
    if (argc > 2 && !std::strcmp(argv[2], "c")) { FQ = 5; FZ = 28; FO = 6; kF[0] = FQ; kF[1] = FZ; kF[2] = FO; }
    std::printf("shape N=%d C=%d HK=%d HV=%d formats=%d,%d,%d\n", N, C, HK, HV, FQ, FZ, FO);
#ifdef Q4MIX_TIMELINE
    if (argc > 1 && !std::strcmp(argv[1], "timeline")) {
        std::mt19937 rng(8);
        const auto ls = layers(rng, 1, path);
        Run r;
        need(cudaMemset(r.state, 0, STATE * 4) == cudaSuccess, "clear timeline state");
        const int rows = argc > 3 ? std::atoi(argv[3]) : 3;
        need(rows >= 1 && rows <= 8, "timeline rows");
        const Input in = input(rng, rows);
        auto* dx = device<float>(in.x.size(), in.x.data());
        auto* dq = device<uint8_t>(in.q.size(), in.q.data());
        auto* ctl = device<K::Gdn780mControl>(1);
        put(ctl, std::vector<K::Gdn780mControl>{{6, 0, 0}});
        for (int rep = 0; rep < 100; ++rep) fused(ls[0], r, dx, dq, rows, ctl, nullptr);
        need(cudaDeviceSynchronize() == cudaSuccess, "timeline launch");
        K::gdn_mixer_780m_timeline();
        std::remove(path);
        return 0;
    }
#endif
    const bool bench_mode = argc > 1 && (!std::strcmp(argv[1], "bench") || !std::strcmp(argv[1], "bench-merge"));
    const int r = bench_mode ? bench(path, !std::strcmp(argv[1], "bench-merge")) : test(path);
    std::remove(path);
    return r;
}
