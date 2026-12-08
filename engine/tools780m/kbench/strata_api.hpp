// What libkb_strata.so hands out: the engine's own decode kernels, linked from the engine's object files. Strata reads its
// switches from the environment once per process, so every set of switches gets its own copy of the library
// (variants/strata.cpp), and all of them run side by side in one measurement.
#pragma once
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/shared_expert.hpp"

namespace kb {
struct StrataApi {
    decltype(&strata::kernels::native_quantize_q8_1) quantize;
    decltype(&strata::kernels::native_mmvq) mmvq;
    decltype(&strata::kernels::native_mmvq_pair) mmvq_pair;
    decltype(&strata::kernels::native_mmvq_set_multi_exact) mmvq_exact;
    decltype(&strata::kernels::native_q6_k_pack) q6_pack;
    decltype(&strata::kernels::native_q6_k_unpack) q6_unpack;
    decltype(&strata::kernels::fused_gr_check) gr_check;
    decltype(&strata::kernels::fused_gr_read_multi) gr_read;
    decltype(&strata::kernels::native_expert_layout) expert_layout;
    decltype(&strata::kernels::native_expert_grouped) experts;
    decltype(&strata::kernels::native_expert_set_mode) experts_mode;
    decltype(&strata::kernels::native_expert_scratch_bytes) expert_scratch;
    decltype(&strata::kernels::bf16_gemv_fp32_mmvf) bf16;
    decltype(&strata::kernels::bf16_gemv_fp32_mmvf_multi) bf16_multi;
    decltype(&strata::kernels::bf16_gemv_fp32_mmvf_multi_aux) bf16_aux;
    decltype(&strata::kernels::native_router_top10) top10;
    decltype(&strata::kernels::native_router_top10_multi) top10_multi;
    decltype(&strata::kernels::shared_expert_multi) shared;
    decltype(&strata::kernels::shared_expert_set_native_bf16) shared_bf16;
    void (*stamp)(unsigned long long* buf, int i, void* stream);
};
const StrataApi& strata_default();   // the copy without any switch (variants/strata.cpp)
}  // namespace kb
