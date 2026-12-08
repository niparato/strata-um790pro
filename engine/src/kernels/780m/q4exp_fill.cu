// Untimed synthetic-weight initialization for the standalone expert benchmark.
#include <cuda_runtime.h>
#include <cstdint>
#include "strata/kernels/iq_kernels.hpp"

namespace {
__global__ void fill(strata::kernels::NativeExpertLayout L, uint8_t* mem, size_t stride, uint32_t seed) {
    const unsigned e = blockIdx.x;
    auto* dst = reinterpret_cast<uint32_t*>(mem + stride*e);
    const size_t gu = L.n_ff*((L.n_embd+127)/128), down = L.n_embd*((L.n_ff+127)/128);
    for (size_t j = threadIdx.x; j < stride/4; j += blockDim.x) {
        const size_t at = 4*j;
        uint32_t v = (uint32_t)j + 0x9e3779b9u*(e+1) + seed;
        v ^= v >> 16; v *= 0x7feb352du; v ^= v >> 15; v *= 0x846ca68bu; v ^= v >> 16;
        if (at < gu || (at >= L.up_off && at < L.up_off+gu) || (at >= L.down_off && at < L.down_off+down)) v &= 0x3f3f3f3fu;
        if (at == gu) v = e; // A distinct compressed-weight tag in every layer/expert blob.
        if (at >= L.tail_off && at < L.tail_off+16)
            v = at == L.tail_off ? __builtin_bit_cast(uint32_t,4e-4f) : at == L.tail_off+4 ? __builtin_bit_cast(uint32_t,5e-4f) : at == L.tail_off+8 ? __builtin_bit_cast(uint32_t,3e-4f) : 0;
        dst[j] = v;
    }
}
}

void q4exp_fill(const strata::kernels::NativeExpertLayout& L, uint8_t* mem, size_t stride, int experts, uint32_t seed, void* stream) {
    fill<<<experts,256,0,(cudaStream_t)stream>>>(L,mem,stride,seed);
}
