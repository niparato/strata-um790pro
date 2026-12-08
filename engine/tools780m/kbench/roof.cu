// The roof: kernels that only read the weights and xor them, launched exactly where the measured kernel is (one launch per
// matrix, or per group of experts). Also an empty kernel, for the cost of a launch.
#include "roof.hpp"

#include <cuda_runtime.h>

namespace {

// a block reads CHUNK contiguous bytes with 8 waves: each takes CHUNK / 8 of them, LANE bytes per lane and load
template <class T, int CHUNK, bool NT = false>
__global__ void __launch_bounds__(256) read_kernel(const uint8_t* base, const unsigned long long* ptrs, const int32_t* n_ptrs, size_t off,
                                                   size_t bytes, unsigned* sink) {
    if (ptrs != nullptr) {
        if ((int) blockIdx.y >= *n_ptrs) return;
        base = (const uint8_t*) ptrs[blockIdx.y];
    }
    constexpr int WAVE = CHUNK / 8, IT = WAVE / (32 * (int) sizeof(T));
    const size_t at = (size_t) blockIdx.x * CHUNK + (threadIdx.x >> 5) * WAVE;
    const T* p = (const T*) (base + off + at) + (threadIdx.x & 31);
    unsigned acc = 0;
    if (at + WAVE <= bytes) {
#pragma unroll 8
        for (int i = 0; i < IT; ++i) {
            T v;
            if constexpr (NT) v = __builtin_nontemporal_load(p + i * 32);
            else v = p[i * 32];
            const unsigned* w = (const unsigned*) &v;
#pragma unroll
            for (int k = 0; k < (int) (sizeof(T) / 4); ++k) acc ^= w[k];
        }
    } else {   // the tail of the matrix
        for (int i = 0; i < IT; ++i)
            if (at + ((size_t) i * 32 + (threadIdx.x & 31) + 1) * sizeof(T) <= bytes) acc ^= *(const unsigned*) (p + i * 32);
    }
    if (acc == 0x5bd1e995u) *sink = acc;   // keeps the loads
}

__global__ void empty_kernel() {}

template <class T, int CHUNK, bool NT = false>
void go(const uint8_t* base, const unsigned long long* ptrs, const int32_t* n, int cap, size_t off, size_t bytes, unsigned* sink, void* stream) {
    const dim3 grid((unsigned) ((bytes + CHUNK - 1) / CHUNK), (unsigned) cap);
    read_kernel<T, CHUNK, NT><<<grid, 256, 0, (cudaStream_t) stream>>>(base, ptrs, n, off, bytes, sink);
}

}  // namespace

// the first four are the roof; the others show what a hint to the caches is worth
const char* const kb::roof_shapes[kb::kRoofShapes + 3] = {"16 B a lane, 4 KB a wave", "4 B a lane, 4 KB a wave", "16 B a lane, 1 KB a wave", "4 B a lane, 1 KB a wave",
                                                          "4 B, 4 KB, non-temporal", "4 B, 1 KB, non-temporal", "4 B, 2 KB, non-temporal"};

void kb::roof_launch(int shape, const void* base, const unsigned long long* ptrs, const int32_t* n, int cap, size_t off, size_t bytes, unsigned* sink,
                     void* stream) {
    const auto* b = (const uint8_t*) base;
    switch (shape) {
        case 0: go<uint4, 32768>(b, ptrs, n, cap, off, bytes, sink, stream); break;
        case 1: go<unsigned, 32768>(b, ptrs, n, cap, off, bytes, sink, stream); break;
        case 2: go<uint4, 8192>(b, ptrs, n, cap, off, bytes, sink, stream); break;
        case 4: go<unsigned, 32768, true>(b, ptrs, n, cap, off, bytes, sink, stream); break;
        case 5: go<unsigned, 8192, true>(b, ptrs, n, cap, off, bytes, sink, stream); break;
        case 6: go<unsigned, 16384, true>(b, ptrs, n, cap, off, bytes, sink, stream); break;
        default: go<unsigned, 8192>(b, ptrs, n, cap, off, bytes, sink, stream); break;
    }
}

void kb::empty_launch(void* stream) { empty_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(); }
