// The router, the plan and the shared expert of a decode window in one launch (src/kernels/780m/moe_front.cu).
//   moe_front_test           random matrices and rows against the host's arithmetic, every output
//   moe_front_test bench     ms a window (48 layers), beside moe_780m with the GGUF's formats (which leaves the plan to another launch)
#include "strata/kernels/dense56_780m.hpp"
#include "strata/kernels/moe_780m.hpp"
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
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace K = strata::kernels;
namespace T = strata::quant::trellis;
#include "../../src/kernels/780m/shape.hpp"
namespace S = K::shape780m;
constexpr int N = S::N, FF = S::FF, NE = S::NE, TOP = S::K;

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

static bool router_trellis = false;
// ---- the matrices of one layer
struct Layer {
    std::vector<uint8_t> trouter;
    float router_base = 2e-4f;
    std::vector<uint8_t> w[3];                             // gate, up, down as files have them
    float base[3] = {4e-4f, 5e-4f, 3e-4f};
    std::vector<uint16_t> router, row;                     // BF16
    uint16_t *drouter, *drow;
    uint8_t* key[3];                                       // the addresses that stand for the GGUF's matrices
};
static uint16_t bf16(float f) { uint32_t b; std::memcpy(&b, &f, 4); return (uint16_t) (b >> 16); }
static float from_bf16(uint16_t v) { const uint32_t b = (uint32_t) v << 16; float f; std::memcpy(&f, &b, 4); return f; }

static Layer random_layer(std::mt19937& rng, int f) {
    Layer l;
    for (int i = 0; i < 3; ++i) {
        const int n = i < 2 ? N : FF, m = i < 2 ? FF : N;
        l.w[i].resize(T::matrix_bytes(n, m, f));
        for (auto& b : l.w[i]) b = (uint8_t) rng();
        for (size_t c = 0; c < (size_t) m * T::chunks_per_row(n); ++c) l.w[i][c] &= 63;   // scales within two octaves
    }
    if (router_trellis) {
        l.trouter.resize(T::matrix_bytes(N,NE,8));
        for (auto& b : l.trouter) b = (uint8_t) rng();
        for (size_t c=0;c<(size_t)NE*T::chunks_per_row(N);++c) l.trouter[c] &= 63;
    }
    std::normal_distribution<float> nd;
    l.router.resize((size_t) NE * N);
    for (auto& v : l.router) v = bf16(0.02f * nd(rng));
    l.row.resize(N);
    for (auto& v : l.row) v = bf16(0.02f * nd(rng));
    return l;
}
// the layers as a file of trellis matrices, and the device's side
static void load(std::vector<Layer>& layers, int f, const char* path) {
    struct Entry { char name[64]; int32_t f, n, rows; float base; int64_t at, bytes; };
    std::vector<Entry> index;
    int64_t at = 12 + (int64_t) ((router_trellis ? 4 : 3) * layers.size() * sizeof(Entry));
    for (size_t l = 0; l < layers.size(); ++l) {
        for (int i = 0; i < 3; ++i) {
            Entry e{};
            std::snprintf(e.name, 64, "m%zu.%d", l, i);
            e.f = f; e.n = i < 2 ? N : FF; e.rows = i < 2 ? FF : N; e.base = layers[l].base[i]; e.at = at; e.bytes = (int64_t) layers[l].w[i].size();
            at += e.bytes;
            index.push_back(e);
        }
        if (router_trellis) {
            Entry e{}; std::snprintf(e.name,64,"m%zu.r",l);
            e.f=8; e.n=N; e.rows=NE; e.base=layers[l].router_base; e.at=at; e.bytes=(int64_t)layers[l].trouter.size();
            at+=e.bytes; index.push_back(e);
        }
    }
    {
        std::ofstream o(path, std::ios::binary);
        const int32_t count = (int32_t) index.size();
        o.write("TRELLIS1", 8); o.write((const char*) &count, 4); o.write((const char*) index.data(), (std::streamsize) (index.size() * sizeof(Entry)));
        for (const Layer& l : layers) {
            for (const auto& w : l.w) o.write((const char*) w.data(), (std::streamsize) w.size());
            if (router_trellis) o.write((const char*)l.trouter.data(),(std::streamsize)l.trouter.size());
        }
    }
    for (size_t l = 0; l < layers.size(); ++l) {
        Layer& y = layers[l];
        y.drouter = device<uint16_t>(y.router.size(), y.router.data());
        y.drow = device<uint16_t>(y.row.size(), y.row.data());
        for (int i = 0; i < 3; ++i) {
            y.key[i] = device<uint8_t>(16);
            char name[64];
            std::snprintf(name, 64, "m%zu.%d", l, i);
            need(K::trellis_dense_pack(name, y.key[i], i < 2 ? N : FF, i < 2 ? FF : N), "the file's matrix");
        }
        if (router_trellis) {
            char name[64]; std::snprintf(name,64,"m%zu.r",l);
            need(K::trellis_dense_pack(name,y.drouter,N,NE),"trellis router pack");
        }
        need(!K::moe_front_780m_ready(y.drouter, y.key[0], y.key[1], y.key[2]) && K::moe_front_780m_prepare(y.drouter, y.key[0], y.key[1], y.key[2]) && K::moe_front_780m_ready(y.drouter, y.key[0], y.key[1], y.key[2]), "prepare");
    }
}

struct Rows { std::vector<float> x; std::vector<uint8_t> q; };
static Rows activations(std::mt19937& rng, int rows, int kind = 0) {
    Rows a{std::vector<float>((size_t) rows * N), std::vector<uint8_t>((size_t) rows * N / 32 * 36)};
    std::normal_distribution<float> nd;
    std::uniform_real_distribution<float> exponent(-27,-13);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < N / 32; ++b) {
            float* const x = &a.x[(size_t) r * N + 32 * (size_t) b];
            float most = 0;
            const float scale = kind==4 ? 127*std::exp2(exponent(rng)) : 0;
            for (int j = 0; j < 32; ++j) {
                x[j] = kind==1 ? 3 : kind==2 ? (j&1?-3:3) : kind==3 ? 0 : kind==4 ? scale*(j==0?1.0f:std::tanh(nd(rng))) : b % 17 == 0 ? 0.0f : b % 17 == 1 ? (j & 1 ? -3.0f : 3.0f) : nd(rng) * (j == 7 && b % 13 == 0 ? 20.0f : 1.0f);
                most = std::max(most, std::fabs(x[j]));
            }
            uint8_t* const q = &a.q[((size_t) r * N / 32 + b) * 36];
            const uint16_t s = kb::to_half(most / 127);
            std::memcpy(q, &s, 2);
            for (int j = 0; j < 32; ++j) q[4 + j] = (uint8_t) (int8_t) std::clamp((int) std::lrintf(most > 0 ? x[j] / (most / 127) : 0.0f), -127, 127);
        }
    return a;
}

static std::vector<double> product(const uint8_t* m, int n, int rows, int f, float base, const std::vector<double>& x, bool absolute = false) {   // m times x
    std::vector<double> y((size_t) rows);
    std::vector<uint8_t> codes; std::vector<uint32_t> bits; std::vector<float> w((size_t) n);
    for (int r = 0; r < rows; ++r) {
        T::read_row(m, n, rows, f, r, codes, bits);
        T::decode_row(bits.data(), codes.data(), base, n, f, w.data());
        double s = 0;
        for (int i = 0; i < n; ++i) {
            const double term = (double) w[(size_t) i] * x[(size_t) i];
            s += absolute ? std::fabs(term) : term;
        }
        y[(size_t) r] = s;
    }
    return y;
}

static void review_streams(const std::vector<Layer>& layers, std::mt19937& rng) {
    const int rows[2] = {3, 8};
    cudaStream_t st[2]; cudaGraph_t graph[2]; cudaGraphExec_t exec[2];
    K::MoeFront780 m[2]{}; unsigned* sync[2]; float* storage[2];
    float* dx[2][2]; uint8_t* dq[2][2];
    std::vector<float> expected[2][2], logits[2][2]; std::vector<int32_t> plan[2][2];
    std::vector<int32_t> slots(NE); std::iota(slots.begin(), slots.end(), 0);
    auto* resident = device<int32_t>(NE, slots.data());
    for (int j = 0; j < 2; ++j) {
        need(cudaStreamCreate(&st[j]) == cudaSuccess, "review stream");
        m[j].gate_inp = layers[j].drow; m[j].resident = resident; m[j].cache_base = (const uint8_t*) 0x1000000; m[j].blob = 8192; m[j].capx = 8 * TOP;
        storage[j] = device<float>((rows[j] + 1) * NE + 32);
        m[j].logits = storage[j] + 1; m[j].g = m[j].logits + rows[j] * NE; // deliberately shares the last logits cache line
        m[j].weights = device<float>((rows[j] + 1) * TOP); m[j].ids = device<int32_t>((rows[j] + 1) * TOP);
        m[j].hidden = device<uint8_t>(rows[j] * (FF / 32 * 36) + 128); m[j].shared = device<float>((rows[j] + 1) * N);
        m[j].plan = device<int32_t>(4096); m[j].plan_err = device<uint32_t>(1); sync[j] = device<unsigned>(2);
        need(cudaMemset(sync[j], 0, 8) == cudaSuccess && cudaMemset(m[j].plan_err, 0, 4) == cudaSuccess && cudaMemset(m[j].shared, 0x5a, (rows[j] + 1) * N * 4) == cudaSuccess, "review setup");
        for (int p = 0; p < 2; ++p) {
            const Rows in = activations(rng, rows[j]);
            dx[j][p] = device<float>(in.x.size(), in.x.data()); dq[j][p] = device<uint8_t>(in.q.size(), in.q.data());
            m[j].x = dx[j][p]; m[j].xq = dq[j][p];
            need(cudaMemsetAsync(m[j].plan, 0, 4096 * 4, st[j]) == cudaSuccess, "review plan reset");
            K::moe_front_780m(rows[j], m[j], layers[j].drouter, layers[j].key[0], layers[j].key[1], layers[j].key[2], sync[j], st[j]);
            need(cudaStreamSynchronize(st[j]) == cudaSuccess, "review serial");
            expected[j][p] = host(m[j].shared, (rows[j] + 1) * N); logits[j][p] = host(m[j].logits, rows[j] * NE + rows[j]); plan[j][p] = host(m[j].plan, 4096);
        }
    }
    for (int kind = 0; kind < 2; ++kind) {
        auto bad = m[0];
        if (kind == 0) bad.hidden = (uint8_t*) bad.hidden + 4; else bad.shared = (float*) bad.hidden + 1;
        bool rejected = false;
        try { K::moe_front_780m(rows[0], bad, layers[0].drouter, layers[0].key[0], layers[0].key[1], layers[0].key[2], sync[0], st[0]); } catch (const std::invalid_argument&) { rejected = true; }
        need(rejected, "review rejects hidden alignment/cache-line alias");
    }
    auto launch = [&](int j, int p) {
        m[j].x = dx[j][p]; m[j].xq = dq[j][p];
        need(cudaMemsetAsync(m[j].plan, 0, 4096 * 4, st[j]) == cudaSuccess, "review plan reset");
        K::moe_front_780m(rows[j], m[j], layers[j].drouter, layers[j].key[0], layers[j].key[1], layers[j].key[2], sync[j], st[j]);
    };
    auto check = [&](int p) {
        for (int j = 0; j < 2; ++j) {
            need(cudaStreamSynchronize(st[j]) == cudaSuccess, "review concurrent");
            const auto got = host(m[j].shared, (rows[j] + 1) * N), log = host(m[j].logits, rows[j] * NE + rows[j]); const auto got_plan = host(m[j].plan, 4096); const auto count = host(sync[j], 2);
            need(!std::memcmp(got.data(), expected[j][p].data(), got.size() * 4) && !std::memcmp(log.data(), logits[j][p].data(), log.size() * 4) && !std::memcmp(got_plan.data(), plan[j][p].data(), 4096 * 4), "review shared/logits/gate/plan/guard");
            need(count[0] == 0 && count[1] == 0, "review counters reset");
        }
    };
    for (int i = 0; i < 40; ++i) { for (int j = 0; j < 2; ++j) launch(j, i & 1); check(i & 1); }
    for (int j = 0; j < 2; ++j) {
        need(cudaStreamBeginCapture(st[j], hipStreamCaptureModeGlobal) == cudaSuccess, "review capture"); launch(j, 0);
        need(cudaStreamEndCapture(st[j], &graph[j]) == cudaSuccess && cudaGraphInstantiate(&exec[j], graph[j], nullptr, nullptr, 0) == cudaSuccess, "review instantiate");
    }
    for (int i = 0; i < 5; ++i) { for (int j = 0; j < 2; ++j) need(cudaGraphLaunch(exec[j], st[j]) == cudaSuccess, "review replay"); check(0); }
    for (int j = 0; j < 2; ++j) {
        cudaGraphExecDestroy(exec[j]); cudaGraphDestroy(graph[j]); cudaStreamDestroy(st[j]);
        for (void* p : {(void*) storage[j], (void*) m[j].weights, (void*) m[j].ids, m[j].hidden, (void*) m[j].shared, (void*) m[j].plan, (void*) m[j].plan_err, (void*) sync[j]}) cudaFree(p);
        for (int p = 0; p < 2; ++p) { cudaFree(dx[j][p]); cudaFree(dq[j][p]); }
    }
    cudaFree(resident);
    std::puts("REVIEW MoE: hidden alias rejected, gate/logits cache-line sharing valid; 40 alternating two-stream launches and 5 paired graph replays bitwise match serial");
}

static int test(const char* path, int f) {
    std::mt19937 rng(101 + (unsigned) f);
    std::vector<Layer> layers;
    for (int l = 0; l < 2; ++l) layers.push_back(random_layer(rng, f));
    load(layers, f, path);
    std::vector<int32_t> slot(NE);
    std::iota(slot.begin(), slot.end(), 0);
    std::shuffle(slot.begin(), slot.end(), rng);
    std::vector<unsigned long long> off(NE);
    for (int i = 0; i < NE; ++i) off[(size_t) i] = 4096ull * (unsigned) i + 128;
    auto* doff = device<unsigned long long>(NE, off.data());
    for (int rows = 1; rows <= 8; ++rows) for (int kind=0;kind<5;++kind) {
        const Rows a = activations(rng, rows, kind);
        const size_t n = (size_t) rows;
        const long long capx = 8 * TOP;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        auto* dx = device<float>(a.x.size(), a.x.data());
        auto* dq = device<uint8_t>(a.q.size(), a.q.data());
        auto* dense_logits = router_trellis ? device<float>(n*NE) : nullptr;
        // every output with a guard row behind it
        auto *logits = device<float>((n + 1) * NE), *weights = device<float>((n + 1) * TOP), *g = device<float>(n + 1), *shared = device<float>((n + 1) * N);
        auto* ids = device<int32_t>((n + 1) * TOP);
        auto* hidden = device<uint8_t>(n * (FF / 32 * 36) + 64);
        auto* plan = device<int32_t>((size_t) (ptr_off + 4 * capx + capx + 1 + 8));
        auto* perr = device<uint32_t>(1);
        auto* sync = device<unsigned>(2);
        need(cudaMemset(sync, 0, 8) == cudaSuccess, "clear front sync");
        std::vector<int32_t> chosen;                           // by the second layer
        for (int again = 0; again < 4; ++again) {              // several launches: the counters come back to zero
            const Layer& l = layers[(size_t) again & 1];
            const bool hole = again == 3;                      // one of the chosen experts is not resident
            std::vector<int32_t> res = slot;
            if (hole) res[(size_t) chosen[chosen.size() / 2]] = -1;
            auto* dres = device<int32_t>(NE, res.data());
            need(cudaMemset(logits, 0x5a, (n + 1) * NE * 4) == cudaSuccess && cudaMemset(weights, 0x5a, (n + 1) * TOP * 4) == cudaSuccess && cudaMemset(g, 0x5a, (n + 1) * 4) == cudaSuccess &&
                 cudaMemset(shared, 0x5a, (n + 1) * N * 4) == cudaSuccess && cudaMemset(ids, 0x5a, (n + 1) * TOP * 4) == cudaSuccess && cudaMemset(hidden, 0x5a, n * (FF / 32 * 36) + 64) == cudaSuccess &&
                 cudaMemset(plan, 0x5a, (size_t) (ptr_off + 4 * capx + capx + 9) * 4) == cudaSuccess && cudaMemset(perr, 0, 4) == cudaSuccess, "fill");
            const K::MoeFront780 m{dx, dq, l.drow, dres, (const uint8_t*) 0x1000000, again & 1 ? doff : nullptr, 8192, logits, weights, g, ids, hidden, shared, plan, capx, perr, nullptr};
            K::moe_front_780m(rows, m, l.drouter, l.key[0], l.key[1], l.key[2], sync, nullptr);
            need(cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess, "launch");
            const auto hl = host(logits, (n + 1) * NE);
            if (router_trellis) {
                need(K::dense56_mmvq(l.drouter,dq,dense_logits,N,NE,rows,nullptr),"F8 dense baseline");
                const auto baseline=host(dense_logits,n*NE);
                need(!std::memcmp(baseline.data(),hl.data(),n*NE*4),"F8 router differs from existing dense F8 kernel");
            }
            const auto hw = host(weights, (n + 1) * TOP);
            const auto hg = host(g, n + 1);
            const auto hs = host(shared, (n + 1) * N);
            for (const auto* values : {&hl,&hw,&hg,&hs}) for(float v:*values) need(std::isfinite(v),"nonfinite output");
            const auto hi = host(ids, (n + 1) * TOP);
            const auto hh = host(hidden, n * (FF / 32 * 36) + 64);
            const auto hp = host(plan, (size_t) (ptr_off + 4 * capx + capx + 9));
            need(host(perr, 1)[0] == (hole ? 1u : 0u), "the error word");
            if (again == 1) chosen.assign(hi.begin(), hi.begin() + (long) (n * TOP));
            double worst_l = 0, worst_g = 0, worst_w = 0, worst_h = 0, worst_s = 0;
            for (int r = 0; r < rows; ++r) {
                const float* const x = &a.x[(size_t) r * N];
                std::vector<double> xq(N);
                for (int i = 0; i < N; ++i) { const uint8_t* const q = &a.q[((size_t) r * N / 32 + i / 32) * 36]; xq[(size_t) i] = (double) kb::half_at(q) * (double) (int8_t) q[4 + i % 32]; }
                if (router_trellis) {
                    const auto ref=product(l.trouter.data(),N,NE,8,l.router_base,xq);
                    const auto mag=product(l.trouter.data(),N,NE,8,l.router_base,xq,true);
                    for (int e=0;e<NE;++e) {
                        if (mag[e]==0) need(hl[(size_t)r*NE+e]==0,"nonzero F8 logit of zero input");
                        else worst_l=std::max(worst_l,std::fabs(hl[(size_t)r*NE+e]-ref[e])/mag[e]);
                    }
                } else for (int e = 0; e < NE; ++e) {           // the router, rounded to Q8_0
                    double s = 0, size = 0;
                    for (int b = 0; b < N / 32; ++b) {
                        float w[32], most = 0;
                        for (int j = 0; j < 32; ++j) { w[j] = from_bf16(l.router[(size_t) e * N + 32 * (size_t) b + (size_t) j]); most = std::max(most, std::fabs(w[j])); }
                        const float d = most / 127.0f, inv = d != 0 ? 1.0f / d : 0.0f;
                        const uint16_t half = kb::to_half(d);
                        const double dh = kb::half_at((const uint8_t*) &half);
                        for (int j = 0; j < 32; ++j) { const double v = dh * std::roundf(w[j] * inv) * xq[(size_t) (32 * b + j)]; s += v; size += std::fabs(v); }
                    }
                    if(size==0) need(hl[(size_t)r*NE+e]==0,"nonzero Q8 logit of zero input");
                    else worst_l = std::max(worst_l, std::fabs(hl[(size_t) r * NE + e] - s) / size);
                }
                std::vector<int> order(NE);
                std::iota(order.begin(), order.end(), 0);
                const float* const lr = &hl[(size_t) r * NE];
                std::stable_sort(order.begin(), order.end(), [&](int p, int q) { return lr[p] > lr[q]; });
                double sum = 0;
                for (int k = 0; k < TOP; ++k) sum += std::exp((double) lr[order[(size_t) k]] - lr[order[0]]);
                for (int k = 0; k < TOP; ++k) {
                    need(hi[(size_t) r * TOP + k] == order[(size_t) k], "another expert than the logits say");
                    worst_w = std::max(worst_w, std::fabs(hw[(size_t) r * TOP + k] - std::exp((double) lr[order[(size_t) k]] - lr[order[0]]) / sum));
                }
                double gate = 0, gs = 0;
                for (int i = 0; i < N; ++i) { const double v = (double) from_bf16(l.row[(size_t) i]) * x[i]; gate += v; gs += std::fabs(v); }
                if(gs==0) need(hg[(size_t)r]==0,"nonzero gate of zero input");
                else worst_g = std::max(worst_g, std::fabs(hg[(size_t) r] - gate) / gs);
                // the shared expert: hidden values within one step, `down` from the device's own hidden values
                const std::vector<double> hgate = product(l.w[0].data(), N, FF, f, l.base[0], xq), hup = product(l.w[1].data(), N, FF, f, l.base[1], xq);
                std::vector<double> hd(FF);
                for (int k = 0; k < FF / 32; ++k) {
                    double most = 0, h[32];
                    for (int j = 0; j < 32; ++j) { const double v = hgate[(size_t) (32 * k + j)]; h[j] = v / (1 + std::exp(-v)) * hup[(size_t) (32 * k + j)]; most = std::max(most, std::fabs(h[j])); }
                    const uint8_t* const q = &hh[(size_t) r * (FF / 32 * 36) + 36 * (size_t) k];
                    float d;
                    std::memcpy(&d, q, 4);
                    need(std::fabs(d - most / 127) <= 1e-5 * most, "a scale of the hidden values");
                    for (int j = 0; j < 32; ++j) {
                        const double v = (double)(int8_t)q[4+j];
                        if(most==0) need(v==0,"nonzero hidden image of zero input");
                        else worst_h=std::max(worst_h,std::fabs(v-h[j]/(most/127)));
                        hd[(size_t)(32*k+j)]=v*d;
                    }
                }
                const std::vector<double> y = product(l.w[2].data(), FF, N, f, l.base[2], hd);
                double top = 0;
                for (const double v : y) top = std::max(top, std::fabs(v));
                const double sg = 1 / (1 + std::exp(-(double) hg[(size_t) r]));
                for (int i = 0; i < N; ++i) {
                    if(top==0) need(hs[(size_t)r*N+i]==0,"nonzero shared output of zero input");
                    else worst_s = std::max(worst_s, std::fabs(hs[(size_t) r * N + i] - sg * y[(size_t) i]) / (top * sg));
                }
            }
            // the plan
            if (hole) need(hp[0] == 0 && hp[1] == 0 && hp[2] == 0, "a plan in spite of the missing expert");
            else {
                std::vector<int> experts, start, dst, tok;
                for (int i = 0; i < rows * TOP; ++i) if (std::find(experts.begin(), experts.end(), hi[(size_t) i]) == experts.end()) experts.push_back(hi[(size_t) i]);
                for (const int e : experts) {
                    start.push_back((int) dst.size());
                    for (int i = 0; i < rows * TOP; ++i) if (hi[(size_t) i] == e) { dst.push_back(i); tok.push_back(i / TOP); }
                }
                start.push_back((int) dst.size());
                need(hp[0] == (int) experts.size() && hp[1] == rows * TOP && hp[2] == 0 && hp[(size_t) (ptr_off + 4 * capx)] == rows * TOP, "the plan's counts");
                for (size_t i = 0; i < start.size(); ++i) need(hp[4 + i] == start[i], "the plan's starts");
                for (size_t i = 0; i < dst.size(); ++i) need(hp[4 + (size_t) capx + 1 + i] == dst[i] && hp[4 + 2 * (size_t) capx + 1 + i] == tok[i], "the plan's entries");
                for (size_t i = 0; i < experts.size(); ++i) {
                    unsigned long long p;
                    std::memcpy(&p, &hp[(size_t) ptr_off + 2 * i], 8);
                    const int s = slot[(size_t) experts[i]];
                    need(p == 0x1000000ull + (again & 1 ? off[(size_t) s] : 8192ull * (unsigned) s), "the plan's addresses");
                }
                // At full capacity the next word belongs to the next live array, not to a guard.
                const int after_start = start.size() == (size_t)capx + 1 ? dst[0] : 0x5a5a5a5a;
                const int after_dst = dst.size() == (size_t)capx ? tok[0] : 0x5a5a5a5a;
                need(hp[4 + start.size()] == after_start && hp[4 + (size_t) capx + 1 + dst.size()] == after_dst, "something behind the plan was written");
                for(size_t i=0;i<8;++i) need(hp[(size_t)(ptr_off+5*capx+1)+i]==0x5a5a5a5a,"plan allocation guard");
            }
            for (size_t i = 0; i < NE; ++i) need(__builtin_bit_cast(uint32_t, hl[n * NE + i]) == 0x5a5a5a5au, "something behind the logits was written");
            for (size_t i = 0; i < N; ++i) need(__builtin_bit_cast(uint32_t, hs[n * N + i]) == 0x5a5a5a5au, "something behind the output was written");
            for (size_t i = 0; i < TOP; ++i) need(hi[n * TOP + i] == 0x5a5a5a5a && __builtin_bit_cast(uint32_t, hw[n * TOP + i]) == 0x5a5a5a5au, "something behind the experts was written");
            for (size_t i = 0; i < 64; ++i) need(hh[n * (FF / 32 * 36) + i] == 0x5a, "something behind the hidden values was written");
            need(__builtin_bit_cast(uint32_t, hg[n]) == 0x5a5a5a5au, "something behind the gates was written");
            if (again == 0)
                std::printf("format %d, %d rows, input %d, router %s: worst logit %.1e and gate %.1e of the sum of the products, weight %.1e, hidden values %.3f steps, output %.1e of the largest\n", f, rows, kind, router_trellis?"F8":"Q8_0", worst_l, worst_g, worst_w, worst_h, worst_s);
            need(worst_l < 1e-6 && worst_g < 1e-6 && worst_w < 1e-5 && worst_h < 0.52 && worst_s < 1e-5, "too far from the host's arithmetic");
            cudaFree(dres);
        }
        if (dense_logits) need(cudaFree(dense_logits)==cudaSuccess,"free dense baseline");
        cudaFree(dx); cudaFree(dq); cudaFree(logits); cudaFree(weights); cudaFree(g); cudaFree(shared); cudaFree(ids); cudaFree(hidden); cudaFree(plan); cudaFree(perr); cudaFree(sync);
    }
    review_streams(layers, rng);
    std::printf("RESULT moe_front_test format %d: ok\n", f);
    return 0;
}

static int published_test() {
    setenv("STRATA_780M_MOE", "1", 1);
    std::mt19937 rng(321);
    Layer l = random_layer(rng, 7);
    l.drouter = device<uint16_t>(l.router.size(), l.router.data());
    l.drow = device<uint16_t>(l.row.size(), l.row.data());
    std::vector<uint8_t> w[3];
    uint8_t* dw[3];
    for (int m = 0; m < 3; ++m) {
        w[m].resize((size_t)N * FF / 32 * 34);
        for (auto& v : w[m]) v = (uint8_t)rng();
        const uint16_t d = kb::to_half(1e-3f);
        for (size_t b = 0; b < w[m].size(); b += 34) std::memcpy(w[m].data()+b, &d, 2);
        dw[m] = device<uint8_t>(w[m].size(), w[m].data());
        need(K::moe_780m_pack(dw[m], 8, m < 2 ? N : FF, m < 2 ? FF : N), "published pack");
    }
    auto mul = [&](int m, const std::vector<double>& x) {
        const int ni = m < 2 ? N : FF, no = m < 2 ? FF : N;
        std::vector<double> y(no);
        for (int r=0; r<no; ++r) for (int i=0; i<ni; ++i) {
            const auto* p = w[m].data() + ((size_t)r*(ni/32)+i/32)*34;
            y[r] += kb::half_at(p) * (double)(int8_t)p[2+i%32] * x[i];
        }
        return y;
    };
    for (int rows=1; rows<=8; ++rows) {
        const Rows a = activations(rng, rows);
        auto* dx = device<float>(a.x.size(), a.x.data()); auto* dq = device<uint8_t>(a.q.size(), a.q.data());
        auto *logits=device<float>((rows+1)*NE), *weights=device<float>((rows+1)*TOP), *g=device<float>(rows+1), *out=device<float>((rows+1)*N);
        auto* ids=device<int32_t>((rows+1)*TOP); auto* h=device<uint8_t>((rows+1)*(FF/32*36));
        const size_t parts=(size_t)rows*(N/512)*(NE+8);
        auto* scratch=device<float>(parts+1+64);
        double worst_l=0, worst_w=0, worst_g=0, worst_h=0, worst_y=0;
        for (int rep=0; rep<4; ++rep) {
            for (auto [p, n] : {std::pair{logits,(size_t)(rows+1)*NE}, {weights,(size_t)(rows+1)*TOP}, {g,(size_t)rows+1}, {out,(size_t)(rows+1)*N}, {scratch,parts+1+64}}) need(cudaMemset(p,0x5a,n*4)==cudaSuccess,"published guard");
            need(cudaMemset(h,0x5a,(rows+1)*(FF/32*36))==cudaSuccess && cudaMemset(ids,0x5a,(rows+1)*TOP*4)==cudaSuccess,"published guard");
            K::moe_780m(rows,dx,dq,l.drouter,l.drow,dw[0],dw[1],dw[2],logits,weights,g,ids,scratch,h,out,nullptr);
            need(cudaDeviceSynchronize()==cudaSuccess && cudaGetLastError()==cudaSuccess,"published launch");
            const auto hl=host(logits,(size_t)(rows+1)*NE), hw=host(weights,(size_t)(rows+1)*TOP), hg=host(g,(size_t)rows+1), hy=host(out,(size_t)(rows+1)*N), hs=host(scratch,parts+1+64);
            const auto hi=host(ids,(size_t)(rows+1)*TOP); const auto hh=host(h,(size_t)(rows+1)*(FF/32*36));
            for (size_t i=parts+1; i<hs.size(); ++i) need(__builtin_bit_cast(uint32_t,hs[i])==0x5a5a5a5au,"published scratch guard");
            need(hs[parts]==0,"published counter reset");
            for (int r=0; r<rows; ++r) {
                std::vector<int> order(NE); std::iota(order.begin(),order.end(),0);
                for (int e=0; e<NE; ++e) {
                    double s=0, mag=0;
                    for (int i=0; i<N; ++i) { const double v=(double)from_bf16(l.router[(size_t)e*N+i])*a.x[(size_t)r*N+i]; s+=v; mag+=std::fabs(v); }
                    worst_l=std::max(worst_l,std::fabs(hl[(size_t)r*NE+e]-s)/(mag+1e-30));
                }
                std::stable_sort(order.begin(),order.end(),[&](int x,int y){return hl[(size_t)r*NE+x]>hl[(size_t)r*NE+y];});
                double sum=0; for(int k=0;k<TOP;++k) sum+=std::exp((double)hl[(size_t)r*NE+order[k]]-hl[(size_t)r*NE+order[0]]);
                for(int k=0;k<TOP;++k) { need(hi[r*TOP+k]==order[k],"published top-k"); worst_w=std::max(worst_w,std::fabs(hw[r*TOP+k]-std::exp((double)hl[(size_t)r*NE+order[k]]-hl[(size_t)r*NE+order[0]])/sum)); }
                double gate=0, mag=0; for(int i=0;i<N;++i) { const double v=(double)from_bf16(l.row[i])*a.x[(size_t)r*N+i]; gate+=v; mag+=std::fabs(v); }
                worst_g=std::max(worst_g,std::fabs(hg[r]-gate)/(mag+1e-30));
                std::vector<double> x(N), hd(FF);
                for(int i=0;i<N;++i) { const auto* p=a.q.data()+((size_t)r*N/32+i/32)*36; x[i]=kb::half_at(p)*(int8_t)p[4+i%32]; }
                const auto ga=mul(0,x), up=mul(1,x);
                for(int k=0;k<FF/32;++k) {
                    double v[32], most=0;
                    for(int j=0;j<32;++j) { const int i=32*k+j; v[j]=ga[i]/(1+std::exp(-ga[i]))*up[i]; most=std::max(most,std::fabs(v[j])); }
                    const auto* p=hh.data()+((size_t)r*FF/32+k)*36;
                    const double d=kb::half_at(p);
                    const uint16_t expected=kb::to_half((float)(most/127));
                    need(std::fabs(d-kb::half_at((const uint8_t*)&expected))<=1e-5*most,"published hidden scale");
                    // Codes use the unrounded float scale; only the stored scale is FP16.
                    for(int j=0;j<32;++j) { worst_h=std::max(worst_h,std::fabs((int8_t)p[4+j]-(most>0?v[j]/(most/127):0))); hd[32*k+j]=d*(int8_t)p[4+j]; }
                }
                const auto y=mul(2,hd); double most=0; for(double v:y) most=std::max(most,std::fabs(v));
                const double sg=1/(1+std::exp(-gate));
                for(int i=0;i<N;++i) worst_y=std::max(worst_y,std::fabs(hy[(size_t)r*N+i]-sg*y[i])/(most*sg+1e-30));
            }
            for(auto [p,n] : {std::pair{hl.data()+rows*NE,NE},{hw.data()+rows*TOP,TOP},{hg.data()+rows,1},{hy.data()+rows*N,N}}) for(int i=0;i<n;++i) need(__builtin_bit_cast(uint32_t,p[i])==0x5a5a5a5au,"published output guard");
            for(int i=0;i<TOP;++i) need(hi[rows*TOP+i]==0x5a5a5a5a,"published ids guard");
            for(int i=0;i<FF/32*36;++i) need(hh[(size_t)rows*(FF/32*36)+i]==0x5a,"published hidden guard");
        }
        std::printf("published Q8_0, %d rows: router %.1e, weights %.1e, gate %.1e, hidden %.3f steps, output %.1e\n",rows,worst_l,worst_w,worst_g,worst_h,worst_y);
        need(worst_l<1e-6 && worst_w<1e-5 && worst_g<1e-6 && worst_h<0.52 && worst_y<1e-5,"published host arithmetic");
        for(void* p:{(void*)dx,(void*)dq,(void*)logits,(void*)weights,(void*)g,(void*)out,(void*)ids,(void*)h,(void*)scratch}) cudaFree(p);
    }
    for(auto* p:dw) { K::moe_780m_unpack(p); cudaFree(p); }
    cudaFree(l.drouter); cudaFree(l.drow);
    std::printf("RESULT published moe_780m: ok\n"); return 0;
}

static int bench(const char* path, int f) {
    constexpr int LAYERS = S::G.n_layers;
    std::mt19937 rng(9);
    std::vector<Layer> layers;
    for (int l = 0; l < LAYERS; ++l) layers.push_back(random_layer(rng, f));
    load(layers, f, path);
    const double bytes = LAYERS * ((double) NE * N / 32 * 34 + 3.0 * T::matrix_bytes(N, FF, f));
    std::printf("%s: %.1f MB, %.2f ms at 82 GB/s\n", strata::core::kGeometryName, bytes / 1e6, bytes / 82e6);
    // the same layers in the GGUF's formats for moe_780m: Q8_0 blocks with small scales
    setenv("STRATA_780M_MOE", "1", 1);
    struct Old { uint8_t* w[3]; };
    std::vector<Old> old;
    for (int l = 0; l < LAYERS; ++l) {
        Old o{};
        for (int i = 0; i < 3; ++i) {
            std::vector<uint8_t> q((size_t) N * FF / 32 * 34);
            for (auto& b : q) b = (uint8_t) rng();
            const uint16_t s = kb::to_half(1e-4f);
            for (size_t b = 0; b < q.size(); b += 34) std::memcpy(&q[b], &s, 2);
            o.w[i] = device<uint8_t>(q.size(), q.data());
            need(K::moe_780m_pack(o.w[i], 8, i < 2 ? N : FF, i < 2 ? FF : N), "moe_780m's pack");
        }
        old.push_back(o);
    }
    cudaStream_t st;
    need(cudaStreamCreate(&st) == cudaSuccess, "stream");
    std::vector<int32_t> slot(NE);
    std::iota(slot.begin(), slot.end(), 0);
    auto* dres = device<int32_t>(NE, slot.data());
    const long long capx = 8 * TOP;
    auto *logits = device<float>(8 * NE), *weights = device<float>(8 * TOP), *g = device<float>(16), *shared = device<float>(8 * N), *scratch = device<float>(8 * (N / 512) * (NE + 8) + 64);
    auto* ids = device<int32_t>(8 * TOP);
    auto* hidden = device<uint8_t>(8 * (FF / 32 * 36) + 64);
    auto* plan = device<int32_t>(4096);
    auto* sync = device<unsigned>(2);
    need(cudaMemset(sync, 0, 8) == cudaSuccess, "clear front sync");
    for (const int rows : {1, 2, 3, 4, 6, 8}) {
        const Rows a = activations(rng, rows);
        auto* dx = device<float>(a.x.size(), a.x.data());
        auto* dq = device<uint8_t>(a.q.size(), a.q.data());
        std::vector<double> ms[2];
        for (int round = 0; round < 41; ++round)
            for (int kind = 0; kind < 2; ++kind) {
                need(cudaStreamSynchronize(st) == cudaSuccess, "wait");
                const auto t0 = std::chrono::steady_clock::now();
                for (int l = 0; l < LAYERS; ++l) {
                    const Layer& y = layers[(size_t) l];
                    if (kind == 0) K::moe_780m(rows, dx, dq, y.drouter, y.drow, old[(size_t) l].w[0], old[(size_t) l].w[1], old[(size_t) l].w[2], logits, weights, g, ids, scratch, hidden, shared, st);
                    else {
                        const K::MoeFront780 m{dx, dq, y.drow, dres, (const uint8_t*) 0x1000000, nullptr, 8192, logits, weights, g, ids, hidden, shared, plan, capx, nullptr, nullptr};
                        K::moe_front_780m(rows, m, y.drouter, y.key[0], y.key[1], y.key[2], sync, st);
                    }
                }
                need(cudaStreamSynchronize(st) == cudaSuccess && cudaGetLastError() == cudaSuccess, "launch");
                if (round > 0) ms[kind].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
        for (auto& v : ms) std::sort(v.begin(), v.end());
        std::printf("format %d, %d rows, %d layers: moe_780m %.2f ms (without the plan), moe_front_780m %.2f ms (fastest %.2f and %.2f)\n", f, rows, LAYERS, ms[0][ms[0].size() / 2], ms[1][ms[1].size() / 2], ms[0][0], ms[1][0]);
        std::fflush(stdout);
        cudaFree(dx); cudaFree(dq);
    }
    return 0;
}

int main(int argc, char** argv) {
    const bool time = argc > 1 && std::string(argv[1]) == "bench";
    const int f = argc > 2 ? std::atoi(argv[2]) : 7;
    router_trellis = argc > 3 && std::atoi(argv[3]) == 8;
    const std::string path = "moe_front_test." + std::to_string(f) + ".trellis";
    setenv("STRATA_780M_TRELLIS", path.c_str(), 1);            // (read once a process: one format a run)
    const int r = time ? bench(path.c_str(), f) : published_test() || test(path.c_str(), f);
    std::remove(path.c_str());
    return r;
}
