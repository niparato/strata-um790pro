// The recurrent half of a layer of a decode window on the Radeon 780M, behind the hyper-connection read, in one launch: src/kernels/780m/mixer.cu.
// q/k/v, z, the convolution, the gates alpha and beta, the recurrence with its pending pairs (gdn_780m.hpp) and the output matrix; the three big matrices in the trellis code (STRATA_780M_TRELLIS).
#pragma once
#include "strata/kernels/gdn_780m.hpp"

#include <cstdint>

namespace strata::kernels {

struct GdnMixer780 {
    const float* x;                        // rows x n_embd: the layer's input
    const void* xq;                        // its q8_1 image
    const uint16_t *w_alpha, *w_beta;      // BF16, ssm_v_heads x n_embd
    const float *dt, *ssm_a;               // ssm_v_heads each
    const float *hist, *conv;              // ssm_conv_channels x 3 history; ssm_conv_channels x 4 convolution
    float* state;                          // 128 x ssm_v_heads x 128
    const float* gamma;                    // 128
    float eps;
    const Gdn780mControl* ctl;
    Gdn780mBank bank0, bank1;
    // out: rows x ssm_conv_channels twice, rows x ssm_v_heads twice, rows x ssm_value_dim, rows x n_embd
    float *qkv, *h, *gate, *beta, *z, *out;
    void* y;                               // scratch, rows x (ssm_v_heads * 256) bytes at a multiple of 128: recurrence output as int8
};
/// The matrices (GGUF addresses) are encoded in compiled trellis formats, and rows are eligible for fusion.
/// q4_lite's measured 5/6-row losses stay on the caller's existing separate path.
bool gdn_mixer_780m_ready(int rows, const void* qkv, const void* z, const void* out);
/// At loading time, before any graph is captured.
void gdn_mixer_780m_prepare();
/// 1 to 8 rows, of matrices that are ready. sync: 512 bytes, 128-byte aligned, zeroed once before first use; private to this caller/stream.
void gdn_mixer_780m(int rows, const GdnMixer780& a, const void* qkv, const void* z, const void* out, unsigned* sync, void* stream);

}  // namespace strata::kernels
