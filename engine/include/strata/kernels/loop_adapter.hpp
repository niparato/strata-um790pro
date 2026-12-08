// include/strata/kernels/loop_adapter.hpp - the looped Qwen3.8-Flash-Next adapter (--loop-adapter, --loop-passes).
//
// The layers of a middle range, the core, run `passes` times.  A pass after the first starts from the core's own input (the
// anchor) with a little of the last pass's output mixed in, every core layer of it begins with a low-rank message from that
// output, and the pass carries LoRAs and a recurrent / K/V state of its own.  The base weights and the experts are the ones
// the first pass reads, through the same calls: a faster dense kernel speeds up every pass.
//
// After github.com/alesha-pro/Strata (MIT, a264c208c..110d2e4c1), for one GPU, with the GDN LoRAs in the GGUF's head order.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/kernels/elementwise.hpp"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace strata::kernels {

enum class LoopTarget { Qkv, Z, Alpha, Beta, Out, Q, K, V, O, Router, ShGate, ShUp, ShDown, Count };

constexpr int kLoraRank = 16;
/// One LoRA: y += (x . a^T) . b^T, the pass's gate and alpha / rank already in b.
struct LoopLora {
    const uint16_t* a = nullptr;   ///< BF16 [kLoraRank][n_in]
    const uint16_t* b = nullptr;   ///< BF16 [n_out][kLoraRank]
    int n_in = 0, n_out = 0;       ///< n_out 0: there is none
};

/// One message: delta = (rows / rms . a^T) . b^T, the norm's own weights already in a.
struct LoopMessage {
    const uint16_t* a = nullptr;   ///< BF16 [rank][hc_dim]
    const uint16_t* b = nullptr;   ///< BF16 [hc_dim][rank]
};

struct LoopAdapter {
    int passes = 1;                       ///< 1: no adapter
    int core_start = 0, core_end = 0;     ///< the core's layers [core_start, core_end)
    int rank = 0;                         ///< of the messages
    int n_embd = 0, hc = 0;
    LoopMessage from_state, from_anchor;  ///< the entry's two halves; they share `from_state.b`
    const float* state_norm = nullptr;    ///< [hc_dim]: the norm weights of the state the entry mixes in
    std::vector<LoopMessage> mixer;       ///< [core layer]
    std::vector<const float*> state_gate, entry_gate;   ///< [pass - 1], [hc_dim] each
    std::vector<const float*> mixer_gate, mixer_scale;  ///< [(pass - 1) * core layers + core layer]
    std::vector<LoopLora> core_lora;      ///< [((pass - 1) * core layers + core layer) * Count + target]
    std::vector<LoopLora> coda_lora;      ///< [(layer - core_end) * Count + target]: the layers behind the core
    uint64_t bytes = 0;                   ///< on the GPU
    uint64_t digest = 0;                  ///< of the weights as folded for `passes`

    bool on() const { return passes > 1; }
    /// null: this step has no LoRA there
    const LoopLora* lora(int pass, int64_t layer, LoopTarget t) const;
};
const LoopAdapter& loop_adapter();

/// Reads FILE.safetensors and the FILE.json beside it, and puts the weights of `passes` >= 2 passes on the current GPU.
bool loop_adapter_load(const std::string& path, int passes, const core::ModelGeometry& g, std::string& err);

/// One layer run of a window or a prompt chunk, in order.  Without an adapter: every layer once.
struct LoopStep {
    int64_t layer = 0;
    int pass = 0;
    int64_t slot = 0;         ///< its GDN or QSA state: the layer's own on pass 0, behind all of those on the later ones
    bool last = true;         ///< the layer's last run (what a tap of the layer reads)
    bool materialize = false; ///< its FFN write is applied at once, not folded into the next step's read
};
std::vector<LoopStep> loop_schedule(const core::ModelGeometry& g, int64_t layer_lo, int64_t layer_hi);
/// the state slots the later passes add, of one type
int64_t loop_extra_slots(const core::ModelGeometry& g, bool qsa);

/// One output of the LoRAs below (`lora` null: nothing)
struct LoopTo {
    const LoopLora* lora;
    float* y;
    int64_t ldy;
};
/// y[t][o] += the LoRA's delta for up to 4 outputs of the same input rows, any number of rows, in two launches.  `x_f16`: the
/// rows are FP16 bits (the prompt path's), else FP32.  `side`: the caller runs beside the main stream (the shared expert's
/// fork) and needs scratch of its own.
void loop_lora_add(std::initializer_list<LoopTo> to, const void* x, bool x_f16, int64_t ldx, int64_t n, bool side, void* stream);

/// gate = softplus(alpha + dt) * ssm_a, beta = sigmoid(beta): the end of gdn_ab_multi, for a layer with LoRAs on either
void loop_gdn_gates(const float* alpha, const float* beta, const float* dt, const float* ssm_a, float* gate, float* beta_out, int h_v, int n, void* stream);

// ---- what a step of a later pass does before the layer itself
/// the rows the caller's dense product reads: FP32 (the decode GEMV), or the prompt path's 16-bit image
enum class LoopRows { F32, Bf16, F16 };
/// u[t] = x[t] / rms per stream; inv[t][c] = 1 / rms
void loop_norm(const float* x, void* u, LoopRows kind, float* inv, int64_t n, void* stream);
void loop_entry(const float* anchor, const float* m_prev, const float* inv_state, const float* inv_anchor, const float* delta, float* R, int pass, int64_t n, void* stream);
void loop_mix(const float* delta, float* R, int pass, int core_layer, int64_t n, void* stream);

/// The rows a step of a later pass starts from.  `R` holds the layer before's output, except at the core's first layer: there
/// it is only written (it may be `anchor` itself), and `m_prev`, the last pass's output, is replaced by its normalised rows,
/// which the mixers of the whole pass read.  proj(x, w, y, n_out, n_in) is the caller's dense product y = x . w^T on BF16
/// weights: the decode GEMV or the prompt GEMM.  Scratch per row: u and delta hc_dim, tmp 2 (rank + hc) floats, and for 16-bit
/// rows tmp16 (rank), which to16(tmp, tmp16, count) fills.
template <class Proj, class To16>
void loop_step_begin(const LoopStep& s, const float* anchor, float* m_prev, float* R, int64_t n, LoopRows kind, void* u,
                     float* tmp, uint16_t* tmp16, float* delta, Proj&& proj, To16&& to16, void* stream) {
    const LoopAdapter& la = loop_adapter();
    if (s.pass == 0) return;
    const int D = la.n_embd * la.hc, r = la.rank;
    auto up = [&](const uint16_t* b) {
        if (kind != LoopRows::F32) to16(tmp, tmp16, n * r);
        proj(kind != LoopRows::F32 ? (const void*) tmp16 : tmp, b, delta, D, r);
    };
    if (s.layer == la.core_start) {
        float *inv_s = tmp + n * r, *inv_a = inv_s + n * la.hc, *tmp2 = inv_a + n * la.hc;
        loop_norm(m_prev, u, kind, inv_s, n, stream);
        proj(u, la.from_state.a, tmp, r, D);
        loop_norm(anchor, delta, kind, inv_a, n, stream);   // delta is free until `up`
        proj(delta, la.from_anchor.a, tmp2, r, D);
        add_inplace(tmp, tmp2, n * r, stream);
        up(la.from_state.b);
        loop_entry(anchor, m_prev, inv_s, inv_a, delta, R, s.pass, n, stream);
        copy_from_mapped(m_prev, (const float*) u, n * D / (kind == LoopRows::F32 ? 1 : 2), stream);
    }
    const int i = (int) s.layer - la.core_start;
    proj(m_prev, la.mixer[(size_t) i].a, tmp, r, D);
    up(la.mixer[(size_t) i].b);
    loop_mix(delta, R, s.pass, i, n, stream);
}

}  // namespace strata::kernels
