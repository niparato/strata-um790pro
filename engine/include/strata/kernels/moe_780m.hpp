#pragma once
#include <cstdint>
namespace strata::kernels {
bool moe_780m_pack(const void* weights, int type, int n_in, int n_out);
void moe_780m_unpack(const void* weights);
bool moe_780m_ready(const void* gate, const void* up, const void* down);
/// scratch: rows * (n_embd/512) * (n_expert+8) + 1 floats, including the counter.
void moe_780m(int rows, const float* x, const void* xq, const uint16_t* router, const uint16_t* gate_inp,
              const void* gate, const void* up, const void* down, float* logits, float* weights, float* g, int32_t* ids,
              float* scratch, void* hq, float* out, void* stream);

/// The same and the window's plan in one launch (src/kernels/780m/moe_front.cu), when the shared expert is there in the trellis code (STRATA_780M_TRELLIS, all three matrices in the same format, 5 through 8).
/// The router is rounded to Q8_0, or uses its F8 trellis matrix when registered by trellis_dense_pack before prepare.
struct MoeFront780 {
    const float* x;                        // rows x n_embd
    const void* xq;                        // their q8_1 image
    const uint16_t* gate_inp;              // BF16, one row of n_embd
    // the experts on the device, as resident_plan takes them: slot of every expert, then its place
    const int32_t* resident;
    const uint8_t* cache_base;
    const unsigned long long* slot_off;    // null: slot * blob
    long long blob;
    // out
    float *logits, *weights, *g;           // rows x n_expert, rows x K, rows (the shared expert's gate before its sigmoid)
    int32_t* ids;                          // rows x K
    void* hidden;                          // rows x (n_ff/32*36) bytes: the shared expert's hidden values
    float* shared;                         // rows x n_embd, times the sigmoid already
    int32_t* plan;                         // resident_plan's
    long long capx;
    uint32_t* plan_err;                    // 1 when an expert was not resident (the plan is empty then)
    unsigned* counters;                    // or null: rows x K counters that are set to zero, for experts_trellis_fused_780m
};
/// At loading time. `router`: the GGUF's BF16 matrix on the device; gate, up, down: the addresses under which the trellis matrices are. false: this layer has none.
bool moe_front_780m_prepare(const void* router, const void* gate, const void* up, const void* down);
void moe_front_780m_forget(const void* router);
bool moe_front_780m_ready(const void* router, const void* gate, const void* up, const void* down);
/// 1 to 8 rows, of matrices that are ready. sync: two unsigned words, zeroed once before first use, private to this caller/stream.
/// hidden must be 128-byte aligned and share no 128-byte cache line with another argument.
void moe_front_780m(int rows, const MoeFront780& a, const void* router, const void* gate, const void* up, const void* down, unsigned* sync, void* stream);
}
