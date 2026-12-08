#pragma once

#include <cstdint>

namespace strata::kernels {

// One control record per graph launch, accessible on the device.
struct Gdn780mControl {
    int32_t pending;
    int32_t merge;
    int32_t bank;
};

// Each bank holds 16 rows: k[16,h_k,128], delta[16,h_v,128], g[16,h_v].
struct Gdn780mBank {
    float* k;
    float* delta;
    float* g;
};

void gdn_780m_window(float* state, const float* h, int channels, const float* gate, const float* beta,
                     const float* z, const float* gamma, float eps, float* y, void* q8,
                     int h_k, int h_v, int T, const Gdn780mControl* control,
                     Gdn780mBank bank0, Gdn780mBank bank1, void* stream);
void gdn_780m_settle(float* state, int h_k, int h_v, const Gdn780mControl* control,
                     Gdn780mBank bank0, Gdn780mBank bank1, void* stream);

}  // namespace strata::kernels
