// The routed experts of a decode window on the Radeon 780M: src/kernels/780m/experts.cu.
#pragma once
#include "strata/kernels/iq_kernels.hpp"

namespace strata::kernels {

/// native_expert_grouped's step (same arguments, same plan, same output rows) for gate/up IQ2_XXS or IQ2_S and down Q2_0 with
/// the compiled n_embd and n_ff. `scratch` as for that call. phase: 0 the whole step, 1 gate/up only, 2 down only (timing).
/// false, with nothing launched: another shape or type.
bool experts_780m(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                  const int32_t* ent_tok, int64_t cap_groups, const void* xq, void* scratch, float* out, void* stream, int phase = 0, int opt = 0);
/// The same for experts in the trellis code (types 100 + f of strata/quant/trellis.hpp, blobs with the three bases behind them at tail_off): src/kernels/780m/experts_trellis.cu. `out` and the plan as above.
bool experts_trellis_780m(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                          const int32_t* ent_tok, int64_t cap_groups, const void* xq, void* scratch, float* out, void* stream, int phase = 0);
/// The whole window in one launch: out[row] = shared[row] + sum over its ranks of weights[row * top_k + rank] * expert. rows: 1 to 8.
/// The plan as above, ent_tok: the row, ent_dst: row * top_k + rank. hidden: round_up(n_ff / 32 * 36, 128) bytes an entry, at a multiple of 128.
/// counters: one per expert of the plan, all zero (moe_front_780m sees to that).
/// false, with nothing launched: an unsupported format pair (supported: 26..28/28, 28/5, and every gate/up and down pair in 5..8).
struct ExpertsFused780 {
    const unsigned long long* grp_ptr;
    const int32_t *grp_start, *n_groups, *ent_dst, *ent_tok;
    int cap_groups, rows;
    const void* xq;
    void* hidden;
    const float *weights, *shared;
    float* out;
    unsigned* counters;
};
bool experts_trellis_fused_780m(const NativeExpertLayout& L, const ExpertsFused780& a, void* stream);
/// The same experts for a prompt: experts 0 .. count - 1 at blobs[e] (device pointers, only read when the expert has rows), expert e the rows off[e] .. off[e + 1] - 1 of `dm` (float, n_embd a row), row i with the activations of token
/// src[i] in `xa` (prefill::fused::quantize_act_native). ha: n_ff/32*36 bytes a row for the hidden values.
constexpr int kTrellisPromptExperts = 128;
bool experts_trellis_prompt_780m(const NativeExpertLayout& L, const uint8_t* const* blobs, int count, const int32_t* off, const int32_t* src, const void* xa, void* ha, float* dm, void* stream);
/// A matrix of the format f (rows x n) as FP16 at dst, its rows `stride` values apart. base: on the device.
bool trellis_to_f16(int f, const void* matrix, const float* base, int n, int rows, uint16_t* dst, int stride, void* stream);
/// An expert's blob in the order the TILE kernels want (the same number of bytes, a pure permutation).
void experts_780m_pack(const NativeExpertLayout& L, const uint8_t* blob, uint8_t* out);

}  // namespace strata::kernels
