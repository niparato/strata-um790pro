#include "gdn_core.cuh"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace strata::kernels {
namespace {

struct Q81 { half2 ds; int8_t qs[32]; };

__device__ __forceinline__ void store_q8(Q81* out, size_t i, float x) {
#pragma clang fp contract(off)
    float a = fabsf(x), sum = x;
#pragma unroll
    for (int d = 16; d; d >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, d, 32));
#pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d, 32);
    const float scale = q8_1_finite(q81_div(a, 127.0f));
    out[i / 32].qs[i % 32] = q8_1_quant(x, scale, a);
    if (i % 32 == 0) out[i / 32].ds = q8_1_ds(scale, sum);
}

template<int T>
__global__ __launch_bounds__(128) void window(float* state, const float* h, int C, const float* gate, const float* beta,
                       const float* z, const float* gamma, float eps, float* y, Q81* q8,
                       int hk, int hv, const Gdn780mControl* ctl, Gdn780mBank b0, Gdn780mBank b1) {
    __shared__ float sums[T][4];
    const int head = blockIdx.x, col = threadIdx.x;
    window_head<T, false>(head, col, sums, state, h, C, gate, beta, z, gamma, eps, hk, hv, ctl, b0, b1, [] {}, [&](int t, float v) {
        const size_t at = ((size_t) t * hv + head) * 128;
        st(y + at, 4u * col, v);
        if (q8) store_q8(q8, at + col, v);
    });
}

__global__ __launch_bounds__(128) void settle(float* state, int hk, int hv, const Gdn780mControl* ctl, Gdn780mBank b0, Gdn780mBank b1) {
    const int head = blockIdx.x;
    const volatile int* cv = (const volatile int*) ctl;
    const int pending = __builtin_amdgcn_readfirstlane(cv[0]);
    const int bank = __builtin_amdgcn_readfirstlane(cv[2]);
    merge_rows(state, Where{head, head % hk, hk, hv, 4u * threadIdx.x}, pending, bank ? b1 : b0);
}
}  // namespace

void gdn_780m_window(float* state, const float* h, int C, const float* gate, const float* beta,
                     const float* z, const float* gamma, float eps, float* y, void* q8,
                     int hk, int hv, int T, const Gdn780mControl* ctl,
                     Gdn780mBank b0, Gdn780mBank b1, void* stream) {
#define LAUNCH(TN) window<TN><<<hv, 128, 0, (cudaStream_t) stream>>>(state, h, C, gate, beta, z, gamma, eps, y, (Q81*) q8, hk, hv, ctl, b0, b1)
    switch (T) {
        case 1: LAUNCH(1); break; case 2: LAUNCH(2); break;
        case 3: LAUNCH(3); break; case 4: LAUNCH(4); break;
        case 5: LAUNCH(5); break; case 6: LAUNCH(6); break;
        case 7: LAUNCH(7); break; case 8: LAUNCH(8); break;
    }
#undef LAUNCH
}
void gdn_780m_settle(float* state, int hk, int hv, const Gdn780mControl* ctl,
                     Gdn780mBank b0, Gdn780mBank b1, void* stream) {
    settle<<<hv, 128, 0, (cudaStream_t) stream>>>(state, hk, hv, ctl, b0, b1);
}
}  // namespace strata::kernels
