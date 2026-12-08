#include "strata_api.hpp"

#include "strata/kernels/verify_kernels.hpp"

namespace K = strata::kernels;

extern "C" __attribute__((visibility("default"))) const kb::StrataApi* kb_strata_api() {
    static const kb::StrataApi api{K::native_quantize_q8_1, K::native_mmvq, K::native_mmvq_pair, K::native_mmvq_set_multi_exact, K::native_q6_k_pack,
                                   K::native_q6_k_unpack,
                                   K::fused_gr_check, K::fused_gr_read_multi, K::native_expert_layout, K::native_expert_grouped,
                                   K::native_expert_set_mode, K::native_expert_scratch_bytes,
                                   K::bf16_gemv_fp32_mmvf, K::bf16_gemv_fp32_mmvf_multi, K::bf16_gemv_fp32_mmvf_multi_aux, K::native_router_top10,
                                   K::native_router_top10_multi, K::shared_expert_multi, K::shared_expert_set_native_bf16, K::gpu_stamp};
    return &api;
}
