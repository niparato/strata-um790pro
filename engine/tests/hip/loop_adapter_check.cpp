// The looped adapter's arithmetic on the real weights, for tests/hip/loop_adapter_ref.py to compare with its own NumPy version.
//   loop_adapter_check FILE.safetensors PASSES IN.bin ROWS OUT.bin
// IN.bin: floats, ROWS x 10240 anchor, ROWS x 10240 state, ROWS x 6144 x.  OUT.bin: one float block per "name rows cols" line on stdout.
#include <hip/hip_runtime.h>
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(call) do { const auto e = (call); if (e != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e)); std::exit(2); } } while (0)

template <class T> T* dev(size_t n) { void* p = nullptr; CHECK(hipMalloc(&p, n * sizeof(T))); return (T*) p; }

int main(int argc, char** argv) {
    using namespace strata::kernels;
    if (argc != 6) { std::fprintf(stderr, "usage: loop_adapter_check FILE.safetensors PASSES IN.bin ROWS OUT.bin\n"); return 2; }
    const strata::core::ModelGeometry g;
    const int passes = std::atoi(argv[2]);
    const int64_t n = std::atoll(argv[4]), D = g.hc_dim(), W = 2 * D + 6144;
    std::string err;
    if (!loop_adapter_load(argv[1], passes, g, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    const LoopAdapter& la = loop_adapter();
    std::vector<float> in((size_t) (n * W));
    std::FILE* f = std::fopen(argv[3], "rb");
    if (f == nullptr || std::fread(in.data(), 4, in.size(), f) != in.size()) { std::fprintf(stderr, "cannot read %s\n", argv[3]); return 2; }
    std::fclose(f);
    std::FILE* out = std::fopen(argv[5], "wb");
    hipStream_t st;
    CHECK(hipStreamCreate(&st));
    strata::prefill::Gemm gemm;
    if (!gemm.init(st, 1 << 22, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    const bool f16 = strata::prefill::prompt_f16();   // as Prefill::init sets the prompt path up on this card
    gemm.set_f16_io(f16);
    strata::prefill::set_act_f16(f16);
    float *anchor = dev<float>(n * D), *state = dev<float>(n * D), *m_prev = dev<float>(n * D), *x = dev<float>(n * 6144), *R = dev<float>(n * D), *y = dev<float>(n * 12288);
    float *tmp = dev<float>(n * 320), *delta = dev<float>(n * D), *u = dev<float>(n * D);
    uint16_t *tmp16 = dev<uint16_t>(n * 320), *x16 = dev<uint16_t>(n * 6144);
    CHECK(hipMemcpy(anchor, in.data(), (size_t) (n * D) * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(state, in.data() + n * D, (size_t) (n * D) * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(x, in.data() + 2 * n * D, (size_t) (n * 6144) * 4, hipMemcpyHostToDevice));
    f32_to_f16_bulk(x, x16, n * 6144, st);
    auto emit = [&](const std::string& name, const float* p, int64_t rows, int64_t cols) {
        std::vector<float> h((size_t) (rows * cols));
        CHECK(hipStreamSynchronize(st));
        CHECK(hipMemcpy(h.data(), p, h.size() * 4, hipMemcpyDeviceToHost));
        std::fwrite(h.data(), 4, h.size(), out);
        std::printf("%s %lld %lld\n", name.c_str(), (long long) rows, (long long) cols);
    };
    const std::vector<LoopStep> sched = loop_schedule(g, 0, g.n_layers);
    for (const LoopStep& s : sched) {
        if (s.pass == 0) continue;
        const int i = (int) s.layer - la.core_start;
        if (i != 0 && i != 3 && s.layer != la.core_end - 1) continue;
        const std::string at = "p" + std::to_string(s.pass) + ".i" + std::to_string(i);
        for (int prompt = 0; prompt < 2; ++prompt) {   // the decode GEMVs (at most 4 rows), the prompt GEMMs; `anchor` is R at a layer that only mixes
            const int64_t m = prompt ? n : std::min<int64_t>(n, 4);
            CHECK(hipMemcpyDtoDAsync(R, anchor, (size_t) (m * D) * 4, st));
            const LoopRows kind = !prompt ? LoopRows::F32 : f16 ? LoopRows::F16 : LoopRows::Bf16;
            CHECK(hipMemcpyDtoDAsync(m_prev, state, (size_t) (m * D) * 4, st));
            if (i != 0) {   // the state's normalised rows, as the core's first layer leaves them
                loop_norm(state, u, kind, tmp, m, st);
                copy_from_mapped(m_prev, (const float*) u, m * D / (prompt ? 2 : 1), st);
            }
            loop_step_begin(s, prompt ? R : anchor, m_prev, R, m, kind, u, tmp, tmp16, delta,
                            [&](const void* a, const uint16_t* w, float* o, int n_out, int n_in) {
                                if (prompt) gemm.bf16((const uint16_t*) a, w, o, m, n_out, n_in);
                                else bf16_gemv_fp32_mmvf_multi((const float*) a, n_in, w, o, n_out, n_in, n_out, (int) m, st);
                            },
                            [&](const float* a, uint16_t* b, int64_t k) { strata::prefill::to_bf16(a, b, k, st); }, st);
            emit(at + (prompt ? ".prompt" : ".decode"), R, m, D);
        }
    }
    for (const LoopStep& s : sched) {   // one layer of each type per pass, and of the coda
        const int64_t rel = s.pass > 0 ? s.layer - la.core_start : s.layer - la.core_end;
        if ((rel != 0 && rel != 3) || (s.pass == 0 && s.layer < la.core_end)) continue;
        for (int t = 0; t < (int) LoopTarget::Count; ++t) {
            const LoopLora* l = la.lora(s.pass, s.layer, (LoopTarget) t);
            if (l == nullptr) continue;
            for (int half = 0; half < 2; ++half) {
                CHECK(hipMemsetAsync(y, 0, (size_t) (n * l->n_out) * 4, st));
                loop_lora_add({{l, y, l->n_out}}, half ? (const void*) x16 : x, half != 0, 6144, n, half != 0, st);
                emit("lora.p" + std::to_string(s.pass) + ".l" + std::to_string(s.layer) + ".t" + std::to_string(t) + (half ? ".f16" : ".f32"), y, n, l->n_out);
            }
        }
    }
    std::fclose(out);
    if (std::getenv("LOOP_TIME") != nullptr) {   // what the pieces cost: microseconds a call, 400 calls in a row on one stream
        auto time = [&](const std::string& what, int64_t rows, int reps, const auto& f) {
            for (int i = 0; i < 20; ++i) f();
            CHECK(hipStreamSynchronize(st));
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) f();
            CHECK(hipStreamSynchronize(st));
            std::fprintf(stderr, "TIME %-28s %5lld rows %9.2f us\n", what.c_str(), (long long) rows,
                         std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps);
        };
        const LoopStep first = [&] { for (const LoopStep& s : sched) if (s.pass == 1) return s; return sched[0]; }();
        LoopStep later = first;
        ++later.layer;
        for (const int64_t m : {(int64_t) 1, (int64_t) 2, (int64_t) 4, n}) {
            const bool prompt = m > 8;
            const int reps = prompt ? 40 : 400;
            const LoopRows kind = !prompt ? LoopRows::F32 : f16 ? LoopRows::F16 : LoopRows::Bf16;
            auto proj = [&](const void* a, const uint16_t* w, float* o, int n_out, int n_in) {
                if (prompt) gemm.bf16((const uint16_t*) a, w, o, m, n_out, n_in);
                else bf16_gemv_fp32_mmvf_multi((const float*) a, n_in, w, o, n_out, n_in, n_out, (int) m, st);
            };
            auto to16 = [&](const float* a, uint16_t* b, int64_t k) { strata::prefill::to_bf16(a, b, k, st); };
            time("entry + first mixer", m, reps, [&] { loop_step_begin(first, anchor, m_prev, R, m, kind, u, tmp, tmp16, delta, proj, to16, st); });
            time("a later layer's mixer", m, reps, [&] { loop_step_begin(later, anchor, m_prev, R, m, kind, u, tmp, tmp16, delta, proj, to16, st); });
            time("  norm", m, reps, [&] { loop_norm(state, u, kind, tmp, m, st); });
            time("  product a", m, reps, [&] { proj(u, la.mixer[1].a, tmp, la.rank, (int) D); });
            time("  product b", m, reps, [&] { proj(prompt ? (const void*) tmp16 : tmp, la.mixer[1].b, delta, (int) D, la.rank); });
            time("  mix", m, reps, [&] { loop_mix(delta, R, 1, 1, m, st); });
            auto lo = [&](int layer, LoopTarget t, int64_t at) { const LoopLora* l = la.lora(1, la.core_start + layer, t); return LoopTo{l, y + at, 12288}; };
            using LT = LoopTarget;
            time("LoRAs: GDN inputs", m, reps, [&] { loop_lora_add({lo(0, LT::Qkv, 0), lo(0, LT::Z, 0), lo(0, LT::Alpha, 0), lo(0, LT::Beta, 0)}, x, false, 6144, m, false, st); });
            time("LoRA: GDN output", m, reps, [&] { loop_lora_add({lo(0, LT::Out, 0)}, x, false, 6144, m, false, st); });
            time("LoRAs: attention inputs", m, reps, [&] { loop_lora_add({lo(3, LT::K, 0), lo(3, LT::V, 0), lo(3, LT::Q, 0)}, x, false, 6144, m, false, st); });
            time("LoRA: router", m, reps, [&] { loop_lora_add({lo(0, LT::Router, 0)}, x, false, 6144, m, false, st); });
            time("LoRAs: shared gate, up", m, reps, [&] { loop_lora_add({lo(0, LT::ShGate, 0), lo(0, LT::ShUp, 0)}, x, false, 6144, m, false, st); });
            time("LoRA: shared down", m, reps, [&] { loop_lora_add({lo(0, LT::ShDown, 0)}, x, false, 6144, m, false, st); });
        }
    }
    return 0;
}
