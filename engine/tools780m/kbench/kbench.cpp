// kbench - times and checks the decode kernels of the 780M fork, one family at a time, on the real weights.
//
//   kbench [--model folder or shard 1] [--cases qkv,head] [--variants mine] [--rows 1,2,3,4,6,8] [--reps 9]
//          [--overlap 0.3] [--stream] [--no-check] [--no-time] [--csv file]
//   cases: qkv ssm_out gate attn_q attn_kv attn_out head sh_gu sh_down hc moe exp_xxs exp_s, and exp_xxs_gu, exp_xxs_down,
//   exp_s_gu, exp_s_down for the two parts of the expert step, and gdn_in = qkv + gate, qsa_in = q + k + v
//
// A pass = every layer's weights of one family, in layer order, with one step per place where the engine launches: nothing
// is still cached when it is read again. All variants and the roof (the same bytes, only read and xored) run interleaved as
// captured graphs, like the engine's window (--stream: plain launches); the table has the median over --reps rounds.
// Before that every output of every variant is compared with the host reference (ref.hpp) for five kinds of activations.
#include "kbench.hpp"
#include "ref.hpp"
#include "roof.hpp"
#include "strata_api.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <utility>

std::vector<kb::Variant>& kb::variants() { static std::vector<Variant> v; return v; }

namespace {

using namespace kb;
constexpr int MAXT = 8, N = 2560, K = 10, LAYERS = 48, KINDS = 5;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
cudaStream_t g_stream;
void sync() { ck(cudaStreamSynchronize(g_stream), "stream"); ck(cudaGetLastError(), "launch"); }

struct Dev {   // a device allocation
    void* p = nullptr;
    Dev() = default;
    explicit Dev(size_t bytes) { ck(cudaMalloc(&p, bytes), "cudaMalloc"); }
    Dev(const void* host, size_t bytes) : Dev(bytes) { ck(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice), "upload"); }
    Dev(Dev&& o) noexcept : p(std::exchange(o.p, nullptr)) {}
    Dev& operator=(Dev&& o) noexcept { std::swap(p, o.p); return *this; }
    ~Dev() { if (p) (void) cudaFree(p); }
    float* f(size_t at = 0) const { return (float*) p + at; }
    uint8_t* b(size_t at = 0) const { return (uint8_t*) p + at; }
};
void to_host(void* h, const void* d, size_t bytes) { ck(cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost, g_stream), "copy back"); }
void poison(const Dev& d, size_t bytes) { ck(cudaMemsetAsync(d.p, 0xff, bytes, g_stream), "memset"); }   // NaN where a kernel does not write

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v;
    std::stringstream in(s);
    for (std::string t; std::getline(in, t, ',');) if (!t.empty()) v.push_back(t);
    return v;
}

struct {
    std::string model = "/srv/strata/models/UD-IQ1_S", csv;
    std::set<std::string> cases, variants;
    std::vector<int> rows = {1, 2, 3, 4, 6, 8};
    int reps = 9;
    // Experts a row adds that no earlier row of the window has: measured with STRATA_ROUTE_STATS=1 on this file (869 prompt
    // tokens of code, 500 generated). --overlap x: every row adds 10 (1 - x).
    double fresh[MAXT] = {10, 6.6, 5.9, 5.2, 4.7, 4.5, 4.6, 4.2};
    bool stream = false, check = true, time = true;
} g;

std::unique_ptr<strata::GgufModel> g_model;
struct Host { const strata::TensorInfo* t = nullptr; const uint8_t* p = nullptr; };
Host tensor(const std::string& name) {
    size_t shard = 0;
    Host h;
    h.t = g_model->find(name, &shard);
    if (h.t) h.p = g_model->shard(shard).tensor_data(*h.t);
    return h;
}
Host need(const std::string& name) {
    const Host h = tensor(name);
    if (!h.t) throw std::runtime_error("the model has no " + name);
    return h;
}

// ------------------------------------------------------------------------------------------------- activations
const char* const kKinds[KINDS] = {"random", "all max", "alternating", "zeros", "denormal scales"};
void activations(int kind, float* x, size_t n, unsigned seed) {
    std::mt19937 rng(seed * 97 + kind);
    std::normal_distribution<float> nd;
    std::uniform_real_distribution<float> e(-27.0f, -13.0f);   // q8_1 scales from fp16 zero over its subnormals to its first normals
    float s = 1;
    for (size_t i = 0; i < n; ++i) {
        if (kind == 4 && i % 32 == 0) s = 127 * std::exp2(e(rng));
        switch (kind) {
            case 0: x[i] = nd(rng); break;
            case 1: x[i] = 3; break;
            case 2: x[i] = i & 1 ? -3 : 3; break;
            case 3: x[i] = 0; break;
            default: x[i] = s * (i % 32 == 0 ? 1.0f : std::tanh(nd(rng)));
        }
    }
}
// the floats of every kind, MAXT rows of `n` each, and their q8_1 images
struct Input {
    int n;
    Dev x, xq;
    Input(int n_, unsigned seed) : n(n_), x(floats() * 4), xq(floats() / 32 * 36) {
        std::vector<float> h(floats());
        for (int k = 0; k < KINDS; ++k) activations(k, &h[at(k)], (size_t) MAXT * n, seed);
        ck(cudaMemcpy(x.p, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "x");
        for (int k = 0; k < KINDS; ++k) strata_default().quantize(x.f(at(k)), q(k), n, MAXT, g_stream);
        sync();
    }
    size_t floats() const { return (size_t) KINDS * MAXT * n; }
    size_t at(int kind) const { return (size_t) kind * MAXT * n; }
    uint8_t* q(int kind) const { return xq.b(at(kind) / 32 * 36); }
    std::vector<Act> acts() const {
        std::vector<uint8_t> h(floats() / 32 * 36);
        to_host(h.data(), xq.p, h.size());
        sync();
        std::vector<Act> a;
        for (int k = 0; k < KINDS; ++k) a.emplace_back(&h[at(k) / 32 * 36], n, MAXT);
        return a;
    }
};

// ------------------------------------------------------------------------------------------------- timing
struct Pass {
    std::string name;
    std::function<void()> before, launch;   // before: neither timed nor captured
    std::vector<double> ms;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    Pass(std::string n, std::function<void()> b, std::function<void()> l) : name(std::move(n)), before(std::move(b)), launch(std::move(l)) {}
    double med() const { auto v = ms; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
    double lo() const { return *std::min_element(ms.begin(), ms.end()); }
    double hi() const { return *std::max_element(ms.begin(), ms.end()); }
};

void measure(std::vector<Pass>& passes) {
    if (!g.stream)
        for (Pass& p : passes) {
            if (p.before) p.before();
            sync();
            ck(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal), "begin capture");
            p.launch();
            ck(cudaStreamEndCapture(g_stream, &p.graph), "end capture");
            ck(cudaGraphInstantiate(&p.exec, p.graph, nullptr, nullptr, 0), "instantiate");
        }
    for (int rep = -1; rep < g.reps; ++rep)   // round -1 loads code and wakes the clocks; which variant goes first moves on
        for (size_t i = 0; i < passes.size(); ++i) {
            Pass& p = passes[(i + (size_t) (rep + 1)) % passes.size()];
            if (p.before) p.before();
            sync();
            const auto t0 = std::chrono::steady_clock::now();
            if (p.exec) ck(cudaGraphLaunch(p.exec, g_stream), "graph launch");
            else p.launch();
            sync();
            if (rep >= 0) p.ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
    for (Pass& p : passes)
        if (p.exec) { (void) cudaGraphExecDestroy(p.exec); (void) cudaGraphDestroy(p.graph); }
}

// ------------------------------------------------------------------------------------------------- results
struct Check {
    Err err[KINDS];
    size_t differ = 0;   // steps whose outputs are not the yardstick's bits
    std::string like;    // the yardstick
    bool done = false;
    double worst() const { double w = 0; for (const Err& e : err) w = std::max(w, e.back); return w; }
};
struct Line { std::string c, variant; int rows; double ms, lo, hi, bytes, roof; Check k; };
std::vector<Line> g_lines;
std::map<std::string, std::map<std::pair<std::string, int>, Check>> g_checks;   // case -> (variant, rows)
bool g_failed = false;
int g_roof_shape = 0;

bool case_on(const std::string& c) { return g.cases.empty() || g.cases.count(c); }

// The existing kernel a variant is compared with: for the hyper-connections "default" reads other weights than the file's,
// so a kernel that reads the file's is held against "hc_q8".
std::string yardstick(const std::string& c, const Variant& v) { return c == "hc" && !v.bf16 ? "hc_q8" : "default"; }

// the variants of one kind that take part in a case, the ones to compare with first (they are always there)
template <class F> std::vector<const Variant*> of_case(const std::string& c, F Variant::*fn) {
    std::vector<const Variant*> v;
    for (const Variant& x : variants()) {
        const auto only = split(x.only);
        if (!(x.*fn) || (!only.empty() && !std::count(only.begin(), only.end(), c))) continue;
        if (x.name == yardstick(c, x) || g.variants.empty() || g.variants.count(x.name)) v.push_back(&x);
    }
    std::stable_partition(v.begin(), v.end(), [&](const Variant* x) { return x->name == yardstick(c, *x); });
    return v;
}
void enter(const Variant& v) { if (v.enter) v.enter(); }

void header(const std::string& c, const std::string& what) {
    std::printf("\n== %s: %s\n"
                "                                                                          | random activations: deviation | worst of 5 kinds\n"
                "rows  variant             median      fastest slowest  weights    of roof | of terms      rms     rel err | of terms  bits\n", c.c_str(), what.c_str());
}
void report(const std::string& c, const std::string& check_of, int rows, double bytes, const std::vector<Pass>& passes) {   // passes[0] is the roof
    const double roof = passes[0].med();
    for (const Pass& p : passes) {
        Line l{c, p.name, rows, p.med(), p.lo(), p.hi(), bytes, roof, {}};
        auto& checks = g_checks[check_of];
        if (const auto it = checks.find({p.name, rows}); it != checks.end()) l.k = it->second;
        std::printf("%4d  %-16s %9.3f ms  %+5.1f%% %+5.1f%%  %6.1f GB/s  %5.1f%%", rows, p.name.c_str(), l.ms, 100 * (l.lo / l.ms - 1), 100 * (l.hi / l.ms - 1),
                    bytes / l.ms / 1e6, 100 * roof / l.ms);
        if (l.k.done) std::printf(" | %8.1e %8.1e    %8.1e | %8.1e  %s", l.k.err[0].back, l.k.err[0].rms(), l.k.err[0].rel, l.k.worst(), (l.k.differ ? "not " + l.k.like : "= " + l.k.like).c_str());
        std::printf("\n");
        g_lines.push_back(std::move(l));
    }
}

// Judged for each kind of activations on its own. A variant fails when an output is not finite, not written or not zero
// where it must be, or when its largest deviation (as a share of the summed magnitudes) is more than twice the yardstick's
// on the same or on the random activations. The same for the root mean square, where a float's rounding (1.2e-7) is always
// allowed. The experts' yardstick is not exact: like llama.cpp's CUDA kernels, Strata's i-quant dots truncate sum * scale / 8 to
// an integer (1.6e-5 of the terms in gate and up), which rounds about one code of h in a thousand the other way.
void verdict(const std::string& c) {
    const auto& m = g_checks[c];
    for (const auto& [key, k] : m) {
        const auto d = m.find({k.like, key.second});
        for (int i = 0; i < KINDS && k.done && d != m.end(); ++i) {
            const double base = std::max(d->second.err[i].back, d->second.err[0].back), rms = std::max(d->second.err[i].rms(), d->second.err[0].rms());
            if (k.err[i].bad == 0 && k.err[i].back <= 2 * base && k.err[i].rms() <= std::max(2 * rms, 1.2e-7)) continue;
            g_failed = true;
            std::printf("CHECK FAILED: %s, %d rows, %s, activations: %s: %zu wrong or missing outputs, largest deviation %.2e, rms %.2e (%s %.2e, %.2e)\n", c.c_str(),
                        key.second, key.first.c_str(), kKinds[i], k.err[i].bad, k.err[i].back, k.err[i].rms(), k.like.c_str(), base, rms);
        }
    }
}
[[noreturn]] void not_covered(const Variant& v) { throw std::runtime_error(v.name + " does not cover this case (leave the check on and it is skipped)"); }

// ------------------------------------------------------------------------------------------------- y = W x
struct MmvqCase { const char* name; std::vector<const char*> tensors; };   // the tensors of one case read the same activations
const MmvqCase kMmvq[] = {
    {"qkv", {"attn_qkv"}}, {"ssm_out", {"ssm_out"}}, {"gate", {"attn_gate"}}, {"attn_q", {"attn_q"}}, {"attn_kv", {"attn_k", "attn_v"}},
    {"attn_out", {"attn_output"}}, {"head", {"output"}}, {"sh_gu", {"ffn_gate_shexp", "ffn_up_shexp"}}, {"sh_down", {"ffn_down_shexp"}},
    {"gdn_in", {"attn_qkv", "attn_gate"}}, {"qsa_in", {"attn_q", "attn_k", "attn_v"}},   // what one launch could read together
};

void run_mmvq(const MmvqCase& c) {
    struct M { Mat m; const uint8_t* host; Dev dev; std::vector<double> y, s; };   // y, s: the reference, [kind][column][row]
    std::vector<std::vector<M>> steps;
    std::vector<int> layer;   // of each step
    double bytes = 0;
    for (int l = 0; l < LAYERS; ++l) {
        std::vector<M> step;
        for (const std::string t : c.tensors) {
            if (t == "output" && l > 0) continue;
            const Host h = tensor(t == "output" ? "output.weight" : "blk." + std::to_string(l) + "." + t + ".weight");
            if (!h.t) continue;
            Mat m{(int) h.t->type, (int) h.t->shape[0], (int) h.t->shape[1], 0, nullptr, nullptr, nullptr};
            m.bytes = row_bytes(m.type, m.n_in) * m.n_out;
            bytes += (double) m.bytes;
            Dev d(h.p, m.bytes);
            m.gguf = m.w = d.p;
            step.push_back({m, h.p, std::move(d), {}, {}});
        }
        if (step.empty()) continue;
        steps.push_back(std::move(step));
        layer.push_back(l);
    }
    if (steps.empty()) { std::printf("\n== %s: not in this model\n", c.name); return; }
    const Mat& a0 = steps[0][0].m;
    const Input in(a0.n_in, 1);
    size_t out = 0;
    for (const M& m : steps[0]) out += (size_t) m.m.n_out * MAXT;
    const Dev y(out * 4), sink(4);

    struct V { const Variant* v; std::vector<std::vector<Mat>> mats; std::vector<Dev> own; std::set<int> no; };
    std::vector<V> vs;
    for (const Variant* v : of_case(c.name, &Variant::mmvq)) {
        V x{v, {}, {}, {}};
        enter(*v);
        for (const auto& st : steps) {
            x.mats.emplace_back();
            float* at = y.f();
            for (const M& m : st) {
                Mat a = m.m;
                if (v->pack) { const auto p = v->pack(a, m.host); x.own.emplace_back(p.data(), p.size()); a.w = x.own.back().p; }
                a.y = at;
                at += (size_t) a.n_out * MAXT;
                if (v->load) v->load(a);
                x.mats.back().push_back(a);
            }
        }
        vs.push_back(std::move(x));
    }
    auto launch = [&](const V& v, size_t s, int kind, int nc) {
        return v.v->mmvq({v.mats[s].data(), (int) v.mats[s].size(), nc, layer[s], in.x.f(in.at(kind)), in.q(kind), g_stream});
    };
    char what[200];
    std::snprintf(what, sizeof what, "%s %d -> %d, %zu steps of %zu matrices, %.1f MB a pass", strata::gguf_type_name(a0.type), a0.n_in, a0.n_out, steps.size(),
                  steps[0].size(), bytes / 1e6);
    header(c.name, what);

    if (g.check) {
        const std::vector<Act> act = in.acts();
        for (auto& st : steps) for (M& m : st) {
            const size_t no = m.m.n_out, rb = row_bytes(m.m.type, in.n);
            m.y.resize(KINDS * MAXT * no);
            m.s.resize(m.y.size());
            parallel((no + 63) / 64, [&](size_t chunk) {
                std::vector<int8_t> q(in.n);
                std::vector<double> f(in.n / 16), mn(in.n / 16);
                for (size_t r = chunk * 64; r < std::min(no, chunk * 64 + 64); ++r) {
                    decode_row(m.m.type, m.host + r * rb, in.n, q.data(), f.data(), mn.data());
                    for (size_t i = 0; i < KINDS * MAXT; ++i) dot_row(q.data(), f.data(), mn.data(), act[i / MAXT], (int) (i % MAXT), m.y[i * no + r], m.s[i * no + r]);
                }
            });
        }
        std::vector<float> got(out), def(out);
        for (int nc : g.rows) for (int k = 0; k < KINDS; ++k) for (size_t s = 0; s < steps.size(); ++s) for (V& v : vs) {
            if (v.no.count(nc)) continue;
            enter(*v.v);
            poison(y, out * 4);
            if (!launch(v, s, k, nc)) { v.no.insert(nc); continue; }
            to_host(got.data(), y.p, out * 4);
            sync();
            if (v.v->name == "default") def = got;
            Check& res = g_checks[c.name][{v.v->name, nc}];
            res.done = true;
            res.like = "default";
            size_t base = 0;
            for (const M& m : steps[s]) {
                const size_t no = m.m.n_out;
                for (size_t i = 0; i < nc * no; ++i) {
                    const size_t r = k * MAXT * no + i;
                    res.err[k].add(got[base + i], m.y[r], m.s[r]);
                }
                res.differ += std::memcmp(&got[base], &def[base], nc * no * 4) != 0;
                base += no * MAXT;
            }
        }
        verdict(c.name);
    }
    if (g.time)
        for (int nc : g.rows) {
            std::vector<Pass> passes;
            passes.emplace_back("(roof)", nullptr, [&] {
                for (const auto& st : steps) for (const M& m : st) roof_launch(g_roof_shape, m.dev.p, nullptr, nullptr, 1, 0, m.m.bytes, (unsigned*) sink.p, g_stream);
            });
            for (const V& v : vs)
                if (!v.no.count(nc))
                    passes.emplace_back(v.v->name, v.v->enter, [&, nc] { for (size_t s = 0; s < steps.size(); ++s) if (!launch(v, s, 0, nc)) not_covered(*v.v); });
            measure(passes);
            report(c.name, c.name, nc, bytes, passes);
        }
    for (const V& v : vs)
        if (v.v->unload) {
            enter(*v.v);
            for (const auto& st : v.mats) for (const Mat& m : st) v.v->unload(m);
        }
}

// ------------------------------------------------------------------------------------------------- hyper-connections
double sigm(double v) { return 1 / (1 + std::exp(-v)); }

void run_hc() {
    constexpr int D = 4 * N, LR = 320;
    const size_t mb = row_bytes(8, D) * LR;   // down and up are the same number of bytes
    struct S { Host norm, down, up, inject; Dev dnorm, dinject, ddown, dup, down16, up16; };
    std::vector<S> steps;
    for (int l = 0; l < LAYERS; ++l) for (const char* half : {"attn", "ffn"}) {
        const std::string p = "blk." + std::to_string(l) + ".hc_" + half + "_";
        S s{need(p + "norm.weight"), need(p + "down.weight"), need(p + "up.weight"), need(p + "inject.weight"), {}, {}, {}, {}, {}, {}};
        if (s.down.t->type != 8 || s.up.t->type != 8 || s.inject.t->type != 30 || s.norm.t->type != 0) throw std::runtime_error(p + "*: other types than expected");
        s.dnorm = Dev(s.norm.p, D * 4);
        s.dinject = Dev(s.inject.p, 4 * D * 2);
        s.ddown = Dev(s.down.p, mb);
        s.dup = Dev(s.up.p, mb);
        for (int w = 0; w < 2; ++w) {   // what the packer makes of them: BF16
            std::vector<uint16_t> f((size_t) D * LR);
            const uint8_t* q = w ? s.up.p : s.down.p;
            parallel(LR, [&](size_t r) {
                for (size_t i = r * D / 32; i < (r + 1) * D / 32; ++i)
                    for (int k = 0; k < 32; ++k) f[i * 32 + k] = to_bf16((float) half_at(q + 34 * i) * (float) (int8_t) q[34 * i + 2 + k]);
            });
            (w ? s.up16 : s.down16) = Dev(f.data(), f.size() * 2);
        }
        steps.push_back(std::move(s));
    }
    const double bytes = 2.0 * (double) mb * (double) steps.size();
    std::vector<float> R((size_t) KINDS * MAXT * D), bo((size_t) KINDS * MAXT * N), inj(MAXT * 4);
    activations(0, inj.data(), inj.size(), 4);
    for (int k = 0; k < KINDS; ++k) {
        activations(k, &R[(size_t) k * MAXT * D], (size_t) MAXT * D, 2);
        activations(k, &bo[(size_t) k * MAXT * N], (size_t) MAXT * N, 3);
    }
    const Dev dR0(R.data(), R.size() * 4), dbo(bo.data(), bo.size() * 4), dinj(inj.data(), inj.size() * 4);
    const Dev dR(MAXT * D * 4), lo(MAXT * LR * 4), rs(MAXT * 16), io(MAXT * 16), mix(MAXT * N * 4), scratch(MAXT * D * 4 + 65536), mq(MAXT * N / 32 * 36), mq2(MAXT * N / 32 * 36),
        cnt(N / 32 * 4), sink(4), stamps(steps.size() * 4 * 8);
    ck(cudaMemset(cnt.p, 0, N / 32 * 4), "memset");
    auto reset = [&](int kind) { ck(cudaMemcpyAsync(dR.p, dR0.f((size_t) kind * MAXT * D), MAXT * D * 4, cudaMemcpyDeviceToDevice, g_stream), "reset R"); };

    struct V { const Variant* v; std::vector<std::pair<Dev, Dev>> own; std::set<int> no; };
    std::vector<V> vs;
    for (const Variant* v : of_case("hc", &Variant::hc)) {
        V x{v, {}, {}};
        enter(*v);
        if (v->pack)
            for (const S& s : steps) {
                const auto d = v->pack({8, D, LR, mb, s.ddown.p, s.ddown.p, nullptr}, s.down.p), u = v->pack({8, LR, D, mb, s.dup.p, s.dup.p, nullptr}, s.up.p);
                x.own.emplace_back(Dev(d.data(), d.size()), Dev(u.data(), u.size()));
            }
        vs.push_back(std::move(x));
    }
    auto launch = [&](const V& v, size_t i, int kind, int rows, unsigned long long* st) {
        const S& s = steps[i];
        HcStep h{};
        h.rows = rows; h.layer = (int) i / 2; h.half = (int) i % 2;
        h.R = dR.f(); h.bo_prev = dbo.f((size_t) kind * MAXT * N); h.inj_prev = dinj.f();
        h.norm = s.dnorm.f(); h.down = s.ddown.p; h.up = s.dup.p; h.down_bf16 = (uint16_t*) s.down16.p; h.up_bf16 = (uint16_t*) s.up16.p; h.inject = (uint16_t*) s.dinject.p;
        h.w_down = v.own.empty() ? h.down : v.own[i].first.p;
        h.w_up = v.own.empty() ? h.up : v.own[i].second.p;
        h.next = i + 1 == steps.size() ? nullptr : v.own.empty() ? steps[i + 1].ddown.p : v.own[i + 1].first.p;
        h.lo = lo.f(); h.rs = rs.f(); h.inject_out = io.f(); h.mixed = mix.f(); h.scratch = scratch.f(); h.mixed_q8 = mq.p; h.q8_cnt = cnt.p; h.stamps = st; h.stream = g_stream;
        return v.v->hc(h);
    };
    char what[240];
    std::snprintf(what, sizeof what, "Q8_0 down 10240 -> 320 and up 320 -> 10240 with norm, inject and the pending write, %zu reads, %.1f MB a pass (the BF16 variants read %.1f MB for the same)",
                  steps.size(), bytes / 1e6, bytes / 34 * 64 / 1e6);
    header("hc", what);

    const V *base_tr = nullptr, *early_tr = nullptr;
    for (const V& v : vs) { if (v.v->name == "hctrellis") base_tr = &v; if (v.v->name == "hctrellis_before") early_tr = &v; }
    if (base_tr && early_tr) {
        auto capture = [&](const V& v, size_t i, int kind, int rows) {
            enter(*v.v); reset(kind);
            poison(mix, MAXT * N * 4); poison(io, MAXT * 16); poison(rs, MAXT * 16); poison(mq, MAXT * N / 32 * 36);
            if (!launch(v, i, kind, rows, nullptr)) throw std::runtime_error("trellis variant did not launch");
            std::vector<uint8_t> out((size_t)rows * (D * 4 + N * 4 + 32 + N / 32 * 36));
            size_t at = 0;
            auto get = [&](const void* src, size_t n) { to_host(out.data() + at, src, n); at += n; };
            get(dR.p, (size_t)rows * D * 4); get(rs.p, rows * 16); get(io.p, rows * 16);
            get(mix.p, (size_t)rows * N * 4); get(mq.p, (size_t)rows * N / 32 * 36);
            sync(); return out;
        };
        for (int rows : g.rows) for (size_t i = 0; i < steps.size(); ++i) for (int rep = 0; rep < 40; ++rep)
            if (capture(*base_tr, i, rep % KINDS, rows) != capture(*early_tr, i, rep % KINDS, rows))
                throw std::runtime_error("hctrellis_before differs from hctrellis: rows " + std::to_string(rows) + ", read " + std::to_string(i) + ", repetition " + std::to_string(rep));
        std::printf("hctrellis_before: 40 bit-identical comparisons per read and row (R, rs, inject, mixed, q8_1)\n");
    }
    if (g.check) {
        struct Ref { double R[D], Rs[D], mix[N], mixs[N], inj[4], injs[4]; };
        std::vector<Ref> ref(MAXT);
        std::vector<float> m(MAXT * N), n(MAXT * 4), r(MAXT * D);
        std::map<std::pair<std::string, int>, std::vector<float>> def;
        for (int k = 0; k < KINDS; ++k) for (size_t i = 0; i < steps.size(); ++i) {
            const uint16_t* wi = (const uint16_t*) steps[i].inject.p;
            const float* wn = (const float*) steps[i].norm.p;
            parallel(MAXT, [&](size_t t) {
                Ref& o = ref[t];
                const float *R0 = &R[((size_t) k * MAXT + t) * D], *b0 = &bo[((size_t) k * MAXT + t) * N];
                std::vector<double> xn(D), low(LR), f(D / 16), mn(D / 16);
                std::vector<int8_t> q(D);
                for (int c = 0; c < 4; ++c) {
                    const double gw = 2 * sigm(inj[t * 4 + c] / 4.0);
                    double sq = 0;
                    for (int d = c * N; d < (c + 1) * N; ++d) {
                        o.R[d] = R0[d] + b0[d - c * N] * gw;
                        o.Rs[d] = std::fabs(R0[d]) + std::fabs(b0[d - c * N] * gw);
                        sq += o.R[d] * o.R[d];
                    }
                    for (int d = c * N; d < (c + 1) * N; ++d) xn[d] = o.R[d] * wn[d] / std::sqrt(sq / N + 1e-6);
                }
                for (int c = 0; c < 4; ++c) {
                    o.inj[c] = o.injs[c] = 0;
                    for (int d = 0; d < D; ++d) { const double v = from_bf16(wi[c * D + d]) * xn[d]; o.inj[c] += v; o.injs[c] += std::fabs(v); }
                }
                for (int j = 0; j < LR; ++j) {
                    decode_row(8, steps[i].down.p + j * row_bytes(8, D), D, q.data(), f.data(), mn.data());
                    double s = 0;
                    for (int d = 0; d < D; ++d) s += q[d] * f[d / 16] * xn[d];
                    low[j] = s / 4 * sigm(s / 4);
                }
                for (int d = 0; d < N; ++d) o.mix[d] = o.mixs[d] = 0;
                for (int d = 0; d < D; ++d) {
                    decode_row(8, steps[i].up.p + d * row_bytes(8, LR), LR, q.data(), f.data(), mn.data());
                    double s = 0;
                    for (int j = 0; j < LR; ++j) s += q[j] * f[j / 16] * low[j];
                    o.mix[d % N] += xn[d] * sigm(s) / 4;
                    o.mixs[d % N] += std::fabs(xn[d]) / 4;   // the terms with their gates open
                }
            });
            for (int nc : g.rows) for (V& v : vs) {
                if (v.no.count(nc)) continue;
                enter(*v.v);
                reset(k);
                poison(mix, MAXT * N * 4);
                poison(io, MAXT * 16);
                poison(mq, MAXT * N / 32 * 36);
                if (!launch(v, i, k, nc, nullptr)) { v.no.insert(nc); continue; }
                to_host(m.data(), mix.p, m.size() * 4);
                to_host(n.data(), io.p, n.size() * 4);
                to_host(r.data(), dR.p, r.size() * 4);
                if (v.v->image) {
                    std::vector<uint8_t> q((size_t) nc * N / 32 * 36), want(q.size());
                    strata_default().quantize(mix.f(), mq2.p, N, nc, g_stream);
                    to_host(q.data(), mq.p, q.size());
                    to_host(want.data(), mq2.p, q.size());
                    sync();
                    if (q != want) { g_failed = true; std::printf("CHECK FAILED: hc, %d rows, %s, activations: %s, read %zu: not the quantizer's q8_1 image\n", nc, v.v->name.c_str(), kKinds[k], i); }
                }
                sync();
                Check& res = g_checks["hc"][{v.v->name, nc}];
                res.done = true;
                res.like = yardstick("hc", *v.v);
                Err side;   // inject and R: only against their terms, they cancel
                for (int t = 0; t < nc; ++t) {
                    for (int d = 0; d < N; ++d) res.err[k].add(m[t * N + d], ref[t].mix[d], ref[t].mixs[d]);
                    for (int c = 0; c < 4; ++c) side.add(n[t * 4 + c], ref[t].inj[c], ref[t].injs[c]);
                    for (int d = 0; d < D; ++d) side.add(r[t * D + d], ref[t].R[d], ref[t].Rs[d]);
                }
                side.rel = 0;
                res.err[k].add(side);
                std::vector<float> all(m.begin(), m.begin() + nc * N);
                all.insert(all.end(), n.begin(), n.begin() + nc * 4);
                all.insert(all.end(), r.begin(), r.begin() + nc * D);
                if (v.v->name == res.like) def[{res.like, nc}] = all;
                res.differ += def[{res.like, nc}].size() != all.size() || std::memcmp(all.data(), def[{res.like, nc}].data(), all.size() * 4) != 0;
            }
        }
        verdict("hc");
    }
    if (!g.time) return;
    for (int nc : g.rows) {
        std::vector<Pass> passes;
        passes.emplace_back("(roof)", nullptr, [&] {
            for (const S& s : steps) for (const Dev* d : {&s.ddown, &s.dup}) roof_launch(g_roof_shape, d->p, nullptr, nullptr, 1, 0, mb, (unsigned*) sink.p, g_stream);
        });
        for (const V& v : vs)
            if (!v.no.count(nc))
                passes.emplace_back(v.v->name, [&] { enter(*v.v); reset(0); },
                                    [&, nc] { for (size_t i = 0; i < steps.size(); ++i) if (!launch(v, i, 0, nc, nullptr)) not_covered(*v.v); });
        measure(passes);
        report("hc", "hc", nc, bytes, passes);
        for (const V& v : vs) {   // where the time goes, from GPU time stamps (each one is a small launch of its own)
            if (v.no.count(nc)) continue;
            enter(*v.v);
            std::vector<double> part[3];
            for (int rep = 0; rep < 5; ++rep) {
                reset(0);
                ck(cudaMemsetAsync(stamps.p, 0, steps.size() * 32, g_stream), "memset");
                for (size_t i = 0; i < steps.size(); ++i) {
                    auto* st = (unsigned long long*) stamps.p + 4 * i;
                    strata_default().stamp(st, 0, g_stream);
                    launch(v, i, 0, nc, st);
                    strata_default().stamp(st, 3, g_stream);
                }
                std::vector<unsigned long long> h(steps.size() * 4);
                to_host(h.data(), stamps.p, h.size() * 8);
                sync();
                for (int p = 0; p < 3; ++p) {
                    double sum = 0;
                    for (size_t i = 0; i < steps.size(); ++i) sum += ((double) h[4 * i + p + 1] - (double) h[4 * i + p]) / 1e6;
                    part[p].push_back(sum);
                }
                if (h[1] == 0) part[0].clear();   // this variant does not set stamps
            }
            if (part[0].empty()) continue;
            for (auto& p : part) std::sort(p.begin(), p.end());
            std::printf("      %-16s parts by GPU stamps: norm %.2f ms, down %.2f ms, up %.2f ms a pass\n", v.v->name.c_str(), part[0][2], part[1][2], part[2][2]);
        }
    }
}

// ------------------------------------------------------------------------------------------------- router and shared expert
void run_moe() {
    constexpr int FF = 640, NE = 512;
    const size_t mb = row_bytes(8, N) * FF, rb = (size_t) NE * N * 2;   // gate, up and down are the same number of bytes
    struct S { Host router, ginp, w[3]; std::vector<uint16_t> router16, ginp16; Dev drouter, dginp, d[3]; };
    std::vector<S> steps;
    for (int l = 0; l < LAYERS; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".ffn_";
        S s{need(p + "gate_inp.weight"), need(p + "gate_inp_shexp.weight"), {need(p + "gate_shexp.weight"), need(p + "up_shexp.weight"), need(p + "down_shexp.weight")}, {}, {}, {}, {}, {}};
        for (const Host& h : s.w) if (h.t->type != 8) throw std::runtime_error(p + "*_shexp: not Q8_0");
        auto bf16 = [](const Host& h, size_t n) {   // F32 or BF16 in the file, BF16 in the engine
            std::vector<uint16_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = h.t->type == 30 ? ((const uint16_t*) h.p)[i] : to_bf16(((const float*) h.p)[i]);
            return v;
        };
        s.router16 = bf16(s.router, (size_t) NE * N);
        s.ginp16 = bf16(s.ginp, N);
        s.drouter = Dev(s.router16.data(), rb);
        s.dginp = Dev(s.ginp16.data(), N * 2);
        for (int i = 0; i < 3; ++i) s.d[i] = Dev(s.w[i].p, mb);
        steps.push_back(std::move(s));
    }
    const double bytes = (double) (rb + 3 * mb) * (double) steps.size();
    const Input in(N, 7);
    const Dev logits(MAXT * NE * 4), weights(MAXT * K * 4), gs(MAXT * 4), out(MAXT * N * 4), ids(MAXT * K * 4), go(MAXT * FF * 4), uo(MAXT * FF * 4), hq(MAXT * FF / 32 * 36),
        scratch(MAXT * 8192 * 4), cnt(80 * 4), sink(4);
    ck(cudaMemset(cnt.p, 0, 80 * 4), "memset");
    struct V { const Variant* v; std::vector<std::array<Dev, 3>> own; std::set<int> no; };
    std::vector<V> vs;
    for (const Variant* v : of_case("moe", &Variant::moe)) {
        V x{v, {}, {}};
        enter(*v);
        if (v->pack)
            for (const S& s : steps) {
                std::array<Dev, 3> o;
                for (int i = 0; i < 3; ++i) { const auto p = v->pack({8, i < 2 ? N : FF, i < 2 ? FF : N, mb, s.d[i].p, s.d[i].p, nullptr}, s.w[i].p); o[(size_t) i] = Dev(p.data(), p.size()); }
                x.own.push_back(std::move(o));
            }
        vs.push_back(std::move(x));
    }
    auto launch = [&](const V& v, size_t i, int kind, int rows) {
        const S& s = steps[i];
        MoeStep m{};
        m.rows = rows; m.layer = (int) i; m.x = in.x.f(in.at(kind)); m.xq = in.q(kind);
        m.router = (uint16_t*) s.drouter.p; m.gate_inp = (uint16_t*) s.dginp.p; m.gate = s.d[0].p; m.up = s.d[1].p; m.down = s.d[2].p;
        m.w_gate = v.own.empty() ? m.gate : v.own[i][0].p; m.w_up = v.own.empty() ? m.up : v.own[i][1].p; m.w_down = v.own.empty() ? m.down : v.own[i][2].p;
        m.logits = logits.f(); m.weights = weights.f(); m.g = gs.f(); m.out = out.f(); m.ids = (int32_t*) ids.p; m.gate_out = go.f(); m.up_out = uo.f(); m.hq = hq.p;
        m.scratch = scratch.f(); m.count = (unsigned*) cnt.p; m.stream = g_stream;
        return v.v->moe(m);
    };
    char what[240];
    std::snprintf(what, sizeof what, "router BF16 2560 -> 512 with its top 10, and the shared expert Q8_0 2560 -> 640 (two) -> 2560, %zu layers, %.1f MB a pass", steps.size(), bytes / 1e6);
    header("moe", what);

    if (g.check) {
        const std::vector<Act> act = in.acts();
        std::vector<float> x(in.floats());
        to_host(x.data(), in.x.p, x.size() * 4);
        sync();
        // the reference of every layer, kind and row
        struct Ref { std::vector<double> lg, lgs, y, s; std::vector<int> ids; std::vector<double> w; double g, gs; };
        std::vector<Ref> ref(steps.size() * KINDS * MAXT);
        parallel(ref.size(), [&](size_t j) {
            const size_t i = j / (KINDS * MAXT), kt = j % (KINDS * MAXT);
            const int kind = (int) (kt / MAXT), t = (int) (kt % MAXT);
            const S& s = steps[i];
            const float* xx = &x[kt * N];
            Ref& r = ref[j];
            auto dot = [&](const uint16_t* w, double& y, double& m) { y = m = 0; for (int d = 0; d < N; ++d) { const double v = (double) from_bf16(w[d]) * xx[d]; y += v; m += std::fabs(v); } };
            r.lg.resize(NE); r.lgs.resize(NE);
            for (int e = 0; e < NE; ++e) dot(&s.router16[(size_t) e * N], r.lg[e], r.lgs[e]);
            dot(s.ginp16.data(), r.g, r.gs);
            std::vector<int> order(NE);
            for (int e = 0; e < NE; ++e) order[e] = e;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return r.lg[a] > r.lg[b]; });
            r.ids.assign(order.begin(), order.begin() + K);
            double sum = 0;
            for (int e : r.ids) sum += std::exp(r.lg[e] - r.lg[r.ids[0]]);
            for (int e : r.ids) r.w.push_back(std::exp(r.lg[e] - r.lg[r.ids[0]]) / sum);
            std::vector<int8_t> q(N);
            std::vector<double> f(N / 16), mn(N / 16);
            std::vector<float> h(FF);
            double y[2], m;
            for (int j2 = 0; j2 < FF; ++j2) {
                for (int b = 0; b < 2; ++b) {
                    decode_row(8, s.w[b].p + j2 * row_bytes(8, N), N, q.data(), f.data(), mn.data());
                    dot_row(q.data(), f.data(), mn.data(), act[kind], t, y[b], m);
                    y[b] = (float) y[b];
                }
                h[j2] = (float) (y[0] * sigm(y[0]) * y[1]);
            }
            std::vector<uint8_t> hb(FF / 32 * 36);
            quantize_q8_1(h.data(), FF, hb.data());
            const Act ha(hb.data(), FF, 1);
            r.y.resize(N); r.s.resize(N);
            for (int d = 0; d < N; ++d) {
                decode_row(8, s.w[2].p + d * row_bytes(8, FF), FF, q.data(), f.data(), mn.data());
                dot_row(q.data(), f.data(), mn.data(), ha, 0, r.y[d], r.s[d], std::exp2(-25));   // as for the routed experts
            }
        });
        std::vector<float> lg(MAXT * NE), w(MAXT * K), gg(MAXT), o(MAXT * N);
        std::vector<int32_t> id(MAXT * K);
        std::map<int, std::vector<float>> def;
        for (int nc : g.rows) for (int k = 0; k < KINDS; ++k) for (size_t i = 0; i < steps.size(); ++i) for (V& v : vs) {
            if (v.no.count(nc)) continue;
            enter(*v.v);
            for (const Dev* d : {&logits, &weights, &gs, &out, &ids}) poison(*d, d == &logits ? MAXT * NE * 4 : d == &out ? MAXT * N * 4 : d == &gs ? MAXT * 4 : MAXT * K * 4);
            if (!launch(v, i, k, nc)) { v.no.insert(nc); continue; }
            to_host(lg.data(), logits.p, lg.size() * 4); to_host(w.data(), weights.p, w.size() * 4); to_host(gg.data(), gs.p, MAXT * 4); to_host(o.data(), out.p, o.size() * 4); to_host(id.data(), ids.p, id.size() * 4);
            sync();
            Check& res = g_checks["moe"][{v.v->name, nc}];
            res.done = true;
            res.like = "default";
            Err side;   // the router: against its terms
            for (int t = 0; t < nc; ++t) {
                const Ref& r = ref[(i * KINDS + (size_t) k) * MAXT + (size_t) t];
                for (int d = 0; d < N; ++d) res.err[k].add(o[t * N + d], r.y[d], r.s[d]);
                for (int e = 0; e < NE; ++e) side.add(lg[t * NE + e], r.lg[e], r.lgs[e]);
                side.add(gg[t], r.g, r.gs);
                for (int j = 0; j < K; ++j) {
                    // another expert only where the two logits are equal to a float's accuracy, or their softmax values are:
                    // the router compares those, and exp() makes the same float of two logits less than about 2e-7 apart
                    const int e = id[t * K + j], want = r.ids[j];
                    const bool ok = e >= 0 && e < NE && (e == want || std::fabs(r.lg[e] - r.lg[want]) <= 1e-6 * (r.lgs[e] + r.lgs[want]) + 3e-7);
                    if (!ok || !(std::fabs(w[t * K + j] - r.w[j]) <= 1e-5 + 4e-6 * (r.lgs[want]))) ++side.bad;
                }
            }
            side.rel = 0;
            res.err[k].add(side);
            std::vector<float> all(o.begin(), o.begin() + nc * N);
            all.insert(all.end(), lg.begin(), lg.begin() + nc * NE);
            if (v.v->name == "default") def[nc] = all;
            res.differ += all != def[nc];
        }
        verdict("moe");
    }
    if (!g.time) return;
    for (int nc : g.rows) {
        std::vector<Pass> passes;
        passes.emplace_back("(roof)", nullptr, [&] {
            for (const S& s : steps) {
                roof_launch(g_roof_shape, s.drouter.p, nullptr, nullptr, 1, 0, rb, (unsigned*) sink.p, g_stream);
                for (const Dev& d : s.d) roof_launch(g_roof_shape, d.p, nullptr, nullptr, 1, 0, mb, (unsigned*) sink.p, g_stream);
            }
        });
        for (const V& v : vs)
            if (!v.no.count(nc)) passes.emplace_back(v.v->name, v.v->enter, [&, nc] { for (size_t i = 0; i < steps.size(); ++i) if (!launch(v, i, 0, nc)) not_covered(*v.v); });
        measure(passes);
        report("moe", "moe", nc, bytes, passes);
    }
}

// ------------------------------------------------------------------------------------------------- routed experts
void run_experts(const std::string& name, int gu_type) {
    if (!case_on(name) && !case_on(name + "_gu") && !case_on(name + "_down")) return;
    constexpr int FF = 640, ENT = MAXT * K;
    struct L {
        int layer;
        std::vector<int> ids, pick;        // the distinct experts; row r's experts are pick[10 r .. 10 r + 9]
        std::vector<uint8_t> blobs;
        Dev arena;
        std::vector<double> y, s;          // the reference, [kind][entry][output]
        std::map<int, Dev> plan;
        std::map<int, int> ng;
    };
    std::vector<L> layers;
    std::mt19937 rng(11);
    ExpStep lay{};
    int other = 0;
    for (int l = 0; l < LAYERS; ++l) {
        Host t[3];
        const char* const role[3] = {"gate", "up", "down"};
        for (int r = 0; r < 3; ++r) t[r] = need("blk." + std::to_string(l) + ".ffn_" + role[r] + "_exps.weight");
        if ((int) t[0].t->type != gu_type) continue;
        if ((int) t[1].t->type != gu_type) { ++other; continue; }   // a layer with two types (18 in the original UD-IQ1_S): the engine has no kernel for it
        const size_t gu = row_bytes(gu_type, N) * FF, dn = row_bytes((int) t[2].t->type, FF) * N;
        lay.gate_type = lay.up_type = gu_type; lay.down_type = (int) t[2].t->type; lay.n_embd = N; lay.n_ff = FF;
        lay.up_off = gu; lay.down_off = 2 * gu; lay.blob_bytes = 2 * gu + dn;
        L x;
        x.layer = l;
        // the routing: 10 different experts a row, on average g.fresh[row] of them new to the window
        for (int row = 0; row < MAXT; ++row)
            for (std::set<int> mine; (int) mine.size() < K;) {
                const bool old = row > 0 && std::uniform_real_distribution<>(0, 10)(rng) >= g.fresh[row];
                const int e = old ? x.pick[rng() % (size_t) (row * K)] : (int) (rng() % 512);
                if (mine.count(e) || (!old && std::count(x.ids.begin(), x.ids.end(), e))) continue;
                mine.insert(e);
                x.pick.push_back(e);
                if (!old) x.ids.push_back(e);
            }
        x.blobs.resize(x.ids.size() * lay.blob_bytes);
        parallel(x.ids.size(), [&](size_t i) {
            uint8_t* b = &x.blobs[i * lay.blob_bytes];
            std::memcpy(b, t[0].p + x.ids[i] * gu, gu);
            std::memcpy(b + gu, t[1].p + x.ids[i] * gu, gu);
            std::memcpy(b + 2 * gu, t[2].p + x.ids[i] * dn, dn);
        });
        layers.push_back(std::move(x));
    }
    if (layers.empty()) { std::printf("\n== %s: not in this model\n", name.c_str()); return; }
    const size_t slot = (lay.blob_bytes + 255) & ~(size_t) 255;   // the engine's slots are 256-byte aligned too
    auto upload = [&](const L& x, const Variant* v) {   // v: with its own arrangement of a blob
        std::vector<uint8_t> a(x.ids.size() * slot);
        parallel(x.ids.size(), [&](size_t i) {
            const uint8_t* b = &x.blobs[i * lay.blob_bytes];
            std::vector<uint8_t> p = v ? v->pack_blob(lay, b) : std::vector<uint8_t>(b, b + lay.blob_bytes);
            p.resize(slot);
            std::memcpy(&a[i * slot], p.data(), slot);
        });
        return Dev(a.data(), a.size());
    };
    // the plan of T rows as the engine's resident_plan writes it, groups by first appearance: [ptr | start | n | dst | tok]
    auto plan = [&](const L& x, int T, const Dev& arena, int& ng) {
        const int cap = T * K;
        std::vector<int> order;
        for (int j = 0; j < cap; ++j) if (!std::count(order.begin(), order.end(), x.pick[j])) order.push_back(x.pick[j]);
        ng = (int) order.size();
        std::vector<uint64_t> h((size_t) cap * 3 + 2);
        auto* ptr = (unsigned long long*) h.data();
        auto *start = (int32_t*) (ptr + cap), *n = start + cap + 1, *dst = n + 1, *tok = dst + cap;
        int e = 0;
        for (int i = 0; i < ng; ++i) {
            ptr[i] = (unsigned long long) arena.b((size_t) (std::find(x.ids.begin(), x.ids.end(), order[i]) - x.ids.begin()) * slot);
            start[i] = e;
            for (int j = 0; j < cap; ++j) if (x.pick[j] == order[i]) { dst[e] = j; tok[e++] = j / K; }
        }
        start[ng] = e;
        *n = ng;
        return Dev(h.data(), h.size() * 8);
    };
    const Input in(N, 5);
    const Dev scratch(strata_default().expert_scratch(ENT, FF)), dout((size_t) ENT * N * 4), sink(4);
    for (L& a : layers) {
        a.arena = upload(a, nullptr);
        for (int T : g.rows) a.plan[T] = plan(a, T, a.arena, a.ng[T]);
    }
    struct V { const Variant* v; std::vector<Dev> arena; std::vector<std::map<int, Dev>> plan; std::set<int> no; };
    std::vector<V> vs;
    for (const Variant* v : of_case(name, &Variant::experts)) {
        V q{v, {}, {}, {}};
        enter(*v);
        if (v->pack_blob)
            for (const L& a : layers) {
                q.arena.push_back(upload(a, v));
                q.plan.emplace_back();
                for (int T : g.rows) { int ng; q.plan.back()[T] = plan(a, T, q.arena.back(), ng); }
            }
        vs.push_back(std::move(q));
    }
    auto step = [&](const uint8_t* p, size_t i, int kind, int T, int phase) {
        ExpStep s = lay;
        s.rows = T; s.cap = T * K; s.layer = layers[i].layer; s.phase = phase;
        s.grp_ptr = (const unsigned long long*) p;
        s.grp_start = (const int32_t*) (s.grp_ptr + s.cap);
        s.n_groups = s.grp_start + s.cap + 1;
        s.ent_dst = s.n_groups + 1;
        s.ent_tok = s.ent_dst + s.cap;
        s.x = in.x.f(in.at(kind)); s.xq = in.q(kind);
        s.scratch = scratch.p; s.out = dout.f(); s.stream = g_stream;
        return s;
    };
    auto launch = [&](const V& v, size_t i, int kind, int T, int phase) {
        return v.v->experts(step((v.plan.empty() ? layers[i].plan.at(T) : v.plan[i].at(T)).b(), i, kind, T, phase));
    };
    std::printf("\n== %s: gate and up %s, down %s, %zu layers (%d with two types left out), blob %zu bytes\n   distinct experts a layer:",
                name.c_str(), strata::gguf_type_name(gu_type), strata::gguf_type_name(lay.down_type), layers.size(), other, lay.blob_bytes);
    std::map<int, double> groups;
    for (int T : g.rows) {
        for (const L& a : layers) groups[T] += a.ng.at(T);
        std::printf("  %d rows %.1f (%.0f MB a pass)", T, groups[T] / (double) layers.size(), groups[T] * (double) lay.blob_bytes / 1e6);
    }
    std::printf("\n");

    if (g.check) {
        const std::vector<Act> act = in.acts();
        std::vector<std::pair<int, int>> jobs;   // (layer, expert)
        for (size_t i = 0; i < layers.size(); ++i) {
            layers[i].y.resize((size_t) KINDS * ENT * N);
            layers[i].s.resize(layers[i].y.size());
            for (size_t e = 0; e < layers[i].ids.size(); ++e) jobs.emplace_back((int) i, (int) e);
        }
        parallel(jobs.size(), [&](size_t job) {
            L& a = layers[jobs[job].first];
            const uint8_t* b = &a.blobs[jobs[job].second * lay.blob_bytes];
            std::vector<int> ents;
            for (int j = 0; j < ENT; ++j) if (a.pick[j] == a.ids[jobs[job].second]) ents.push_back(j);
            const size_t ne = ents.size() * KINDS;   // (entry, kind) pairs
            std::vector<int8_t> q(N);
            std::vector<double> f(N / 16), mn(N / 16);
            std::vector<float> h(ne * 2 * FF);       // [pair][gate rows, up rows]
            double s;
            for (int r = 0; r < 2 * FF; ++r) {
                decode_row(gu_type, b + r * row_bytes(gu_type, N), N, q.data(), f.data(), mn.data());
                for (size_t p = 0; p < ne; ++p) {
                    double y;
                    dot_row(q.data(), f.data(), mn.data(), act[p % KINDS], ents[p / KINDS] / K, y, s);
                    h[p * 2 * FF + r] = (float) y;
                }
            }
            std::vector<Act> ha;
            std::vector<uint8_t> hq(FF / 32 * 36);
            for (size_t p = 0; p < ne; ++p) {
                float* gu = &h[p * 2 * FF];
                for (int j = 0; j < FF; ++j) gu[j] = (float) (gu[j] * sigm(gu[j]) * gu[FF + j]);
                quantize_q8_1(gu, FF, hq.data());
                ha.emplace_back(hq.data(), FF, 1);
            }
            for (int r = 0; r < N; ++r) {
                decode_row(lay.down_type, b + lay.down_off + r * row_bytes(lay.down_type, FF), FF, q.data(), f.data(), mn.data());
                for (size_t p = 0; p < ne; ++p) {
                    const size_t o = ((p % KINDS) * ENT + ents[p / KINDS]) * N + r;
                    // h's block scale is rounded to fp16, whose subnormals are 2^-24 apart: a scale that lies between two of
                    // them may go either way with the last bit of h, so half a step of it is no error of the kernel
                    dot_row(q.data(), f.data(), mn.data(), ha[p], 0, a.y[o], a.s[o], std::exp2(-25));
                }
            }
        });
        std::vector<float> got((size_t) ENT * N), def(got.size());
        for (int T : g.rows) for (int k = 0; k < KINDS; ++k) for (size_t i = 0; i < layers.size(); ++i) for (V& v : vs) {
            if (v.no.count(T)) continue;
            enter(*v.v);
            poison(dout, got.size() * 4);
            if (!launch(v, i, k, T, 0)) { v.no.insert(T); continue; }
            to_host(got.data(), dout.p, got.size() * 4);
            sync();
            if (v.v->name == "default") def = got;
            Check& res = g_checks[name][{v.v->name, T}];
            res.done = true;
            res.like = "default";
            const size_t n = (size_t) T * K * N, r = (size_t) k * ENT * N;
            for (size_t o = 0; o < n; ++o) res.err[k].add(got[o], layers[i].y[r + o], layers[i].s[r + o]);
            res.differ += std::memcmp(got.data(), def.data(), n * 4) != 0;
        }
        verdict(name);
    }
    if (!g.time) return;
    const struct { const char *tail, *what; size_t off, len; } parts[] = {
        {"", "the whole step", 0, lay.blob_bytes}, {"_gu", "gate, up, SwiGLU and the q8_1 image of h", 0, lay.down_off}, {"_down", "down", lay.down_off, lay.blob_bytes - lay.down_off}};
    for (int ph = 0; ph < 3; ++ph) {
        if (!case_on(name + parts[ph].tail)) continue;
        header(name + parts[ph].tail, parts[ph].what);
        for (int T : g.rows) {
            std::vector<Pass> passes;
            passes.emplace_back("(roof)", nullptr, [&, T, ph] {
                for (size_t i = 0; i < layers.size(); ++i) {
                    const ExpStep s = step(layers[i].plan.at(T).b(), i, 0, T, 0);
                    roof_launch(g_roof_shape, nullptr, s.grp_ptr, s.n_groups, s.cap, parts[ph].off, parts[ph].len, (unsigned*) sink.p, g_stream);
                }
            });
            for (const V& v : vs) {
                if (v.no.count(T)) continue;
                enter(*v.v);
                if (ph > 0 && !launch(v, 0, 0, T, ph)) continue;   // a kernel that has no separate parts
                passes.emplace_back(v.v->name, v.v->enter, [&, T, ph] { for (size_t i = 0; i < layers.size(); ++i) if (!launch(v, i, 0, T, ph)) not_covered(*v.v); });
            }
            measure(passes);
            report(name + parts[ph].tail, name, T, groups[T] * (double) parts[ph].len, passes);
        }
    }
}

// ------------------------------------------------------------------------------------------------- the machine, the summary
void machine() {
    cudaDeviceProp p;
    ck(cudaGetDeviceProperties(&p, 0), "device");
    std::printf("%s, %d workgroup processors, %d MHz; timed as %s\n", p.name, p.multiProcessorCount, p.clockRate / 1000, g.stream ? "plain launches on a stream" : "captured graphs, like the engine's window");
    const size_t bytes = (size_t) 512 << 20;
    const Dev buf(bytes), sink(4);
    ck(cudaMemset(buf.p, 0x5a, bytes), "memset");
    std::vector<Pass> passes;
    for (int i = 0; i < kRoofShapes + 3; ++i) passes.emplace_back(roof_shapes[i], nullptr, [&, i] { roof_launch(i, buf.p, nullptr, nullptr, 1, 0, bytes, (unsigned*) sink.p, g_stream); });
    measure(passes);
    for (int i = 0; i < kRoofShapes + 3; ++i) {
        std::printf("roof: one read of 512 MiB, %-24s %6.2f ms = %5.1f GB/s\n", roof_shapes[i], passes[i].med(), (double) bytes / passes[i].med() / 1e6);
        if (i < kRoofShapes && passes[i].med() < passes[g_roof_shape].med()) g_roof_shape = i;
    }
    const bool as_asked = g.stream;
    for (const bool stream : {true, false}) {
        g.stream = stream;
        std::vector<Pass> e;
        for (const int n : {1000, 2000}) e.emplace_back("", nullptr, [n] { for (int i = 0; i < n; ++i) empty_launch(g_stream); });
        measure(e);
        std::printf("launch: an empty kernel costs %.2f us %s\n", e[1].med() - e[0].med(), stream ? "as a plain launch" : "inside a captured graph");
    }
    g.stream = as_asked;
}

// Per family: what the serving configuration costs, and what 90 % of the roof would save.
void summary(int T) {
    std::printf("\n== a %d-row window, one line a family; the savings are what a kernel at 90%% of the roof would win\n%-13s %8s %8s | %-16s %8s %7s | %-16s %8s %7s | %12s %12s\n", T, "case", "MB", "roof ms", "now",
                "ms", "of roof", "fastest variant", "ms", "of roof", "against now", "ag. fastest");
    std::set<std::string> seen;
    double tot[5] = {};
    for (const Line& a : g_lines) {
        if (a.rows != T || !seen.insert(a.c).second) continue;
        const Line *now = nullptr, *best = nullptr;
        for (const Line& l : g_lines) {
            if (l.c != a.c || l.rows != T || l.variant == "(roof)") continue;
            if (l.variant == (a.c == "head" ? "serve+q6packed" : "serve") || (l.variant == "default" && !now)) now = &l;
            if (!best || l.ms < best->ms) best = &l;
        }
        if (!now) continue;
        const double s1 = std::max(0.0, now->ms - a.roof / 0.9), s2 = std::max(0.0, best->ms - a.roof / 0.9);
        std::printf("%-13s %8.1f %8.2f | %-16s %8.2f %6.1f%% | %-16s %8.2f %6.1f%% | %9.2f ms %9.2f ms\n", a.c.c_str(), a.bytes / 1e6, a.roof, now->variant.c_str(), now->ms, 100 * a.roof / now->ms,
                    best->variant.c_str(), best->ms, 100 * a.roof / best->ms, s1, s2);
        if (a.c.starts_with("exp_") && (a.c.ends_with("_gu") || a.c.ends_with("_down"))) continue;   // parts of the line above
        const double add[5] = {a.roof, now->ms, best->ms, s1, s2};
        for (int i = 0; i < 5; ++i) tot[i] += add[i];
    }
    std::printf("%-13s %8s %8.2f | %-16s %8.2f %6.1f%% | %-16s %8.2f %6.1f%% | %9.2f ms %9.2f ms\n", "sum", "", tot[0], "", tot[1], 100 * tot[0] / tot[1], "", tot[2], 100 * tot[0] / tot[2], tot[3], tot[4]);
}

void write_csv() {
    std::FILE* f = std::fopen(g.csv.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + g.csv);
    std::fprintf(f, "case,rows,variant,ms_median,ms_min,ms_max,weight_bytes,gb_per_s,roof_ms,share_of_roof,random_err_over_terms,random_rms,random_rel_err,worst_err_over_terms,compared_with,steps_with_other_bits\n");
    for (const Line& l : g_lines)
        std::fprintf(f, "%s,%d,%s,%.4f,%.4f,%.4f,%.0f,%.2f,%.4f,%.4f,%.3e,%.3e,%.3e,%.3e,%s,%zu\n", l.c.c_str(), l.rows, l.variant.c_str(), l.ms, l.lo, l.hi, l.bytes, l.bytes / l.ms / 1e6, l.roof,
                     l.roof / l.ms, l.k.err[0].back, l.k.err[0].rms(), l.k.err[0].rel, l.k.worst(), l.k.like.c_str(), l.k.differ);
    std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) try {
    setvbuf(stdout, nullptr, _IOLBF, 1 << 16);
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { if (++i >= argc) throw std::runtime_error(a + " needs a value"); return std::string(argv[i]); };
        auto set = [&] { const auto v = split(next()); return std::set<std::string>(v.begin(), v.end()); };
        if (a == "--model") g.model = next();
        else if (a == "--cases") g.cases = set();
        else if (a == "--variants") g.variants = set();
        else if (a == "--rows") { g.rows.clear(); for (const auto& r : split(next())) g.rows.push_back(std::clamp(std::stoi(r), 1, MAXT)); }
        else if (a == "--reps") g.reps = std::max(1, std::stoi(next()));
        else if (a == "--overlap") { const double o = std::stod(next()); for (int r = 1; r < MAXT; ++r) g.fresh[r] = 10 * (1 - o); }
        else if (a == "--stream") g.stream = true;
        else if (a == "--no-check") g.check = false;
        else if (a == "--no-time") g.time = false;
        else if (a == "--csv") g.csv = next();
        else throw std::runtime_error("unknown option " + a);
    }
    if (std::filesystem::is_directory(g.model))
        for (const auto& f : std::filesystem::directory_iterator(g.model))
            if (f.path().string().find("-00001-of-") != std::string::npos) { g.model = f.path().string(); break; }
    g_model = std::make_unique<strata::GgufModel>(strata::GgufModel::open(g.model));
    ck(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking), "stream");
    std::printf("kbench: %s\n", g.model.c_str());
    if (g.time) machine();
    auto guarded = [](const char* what, const std::function<void()>& f) {   // one broken case does not cost the others their numbers
        try { f(); } catch (const std::exception& e) { std::printf("ERROR in %s: %s\n", what, e.what()); g_failed = true; }
    };
    for (const auto& c : kMmvq)   // (the "_in" cases repeat others: only when asked for)
        if (case_on(c.name) && !(g.cases.empty() && std::string(c.name).ends_with("_in"))) guarded(c.name, [&] { run_mmvq(c); });
    if (case_on("hc")) guarded("hc", run_hc);
    if (case_on("moe")) guarded("moe", run_moe);
    guarded("exp_xxs", [] { run_experts("exp_xxs", 16); });
    guarded("exp_s", [] { run_experts("exp_s", 22); });
    if (g.time) for (const int T : g.rows) if (T == 2 || T == 4 || g.rows.size() == 1) summary(T);
    if (!g.csv.empty()) write_csv();
    std::printf("\nkbench: %s\n", g_failed ? "CHECK FAILED, see above" : g.check ? "every checked output is fine" : "not checked");
    std::fflush(stdout);
    std::_Exit(g_failed);   // without tearing down the copies of the engine library in an undefined order
} catch (const std::exception& e) {
    std::printf("kbench: ERROR: %s\n", e.what());
    std::fflush(stdout);
    std::_Exit(2);
}
