// Inkling 2 Mini's routed experts in the trellis code: the plan, the launches and the weighted sum. The kernels are in experts_trellis.cuh.
#include "experts_trellis.cuh"

#include "strata/kernels/experts_ink_780m.hpp"

#include <cstddef>

namespace trellis780m {

using strata::kernels::InkPlan780;
using strata::kernels::kInkEntries;
using strata::kernels::kInkN;
using strata::kernels::kInkTop;

// The experts in the order in which they are met first, an expert's entries in the order of the rows
__global__ void __launch_bounds__(kInkEntries) ink_plan(const int32_t* ids, int n, const unsigned long long* blobs, InkPlan780* p) {
    __shared__ int32_t id[kInkEntries], lead[kInkEntries];
    const int i = threadIdx.x;
    if (i < n) id[i] = ids[i];
    __syncthreads();
    int e = 0, first = i, rank = 0, same = 0, before = 0, all = 0;
    if (i < n) {
        e = id[i];
        for (int j = 0; j < n; ++j) {
            const bool eq = id[j] == e;
            if (eq && j < first) first = j;
            rank += eq && j < i;
            same += eq;
        }
        lead[i] = first == i ? same << 16 | 1 : 0;             // entries and one expert
    }
    __syncthreads();
    if (i >= n) return;                                        // (behind the barrier: lanes of one wave may not meet different ones)
    for (int j = 0; j < n; ++j) { if (j < first) before += lead[j]; all += lead[j]; }
    if (first == i) { p->blob[before & 0xffff] = blobs[e]; p->start[before & 0xffff] = before >> 16; }
    p->dst[(before >> 16) + rank] = i;
    p->tok[(before >> 16) + rank] = i / kInkTop;
    if (i == 0) { p->start[all & 0xffff] = n; p->groups = all & 0xffff; p->entries = n; }
}

__global__ void __launch_bounds__(128) ink_sum(const float* __restrict__ parts, const float* __restrict__ weights, float* __restrict__ out) {
    const int row = blockIdx.y, i = blockIdx.x * 128 + threadIdx.x;
    float s = 0;
#pragma unroll
    for (int k = 0; k < kInkTop; ++k) s = fmaf(parts[(size_t) (row * kInkTop + k) * kInkN + i], weights[row * kInkTop + k], s);
    out[row * kInkN + i] = s;
}

}  // namespace trellis780m

namespace strata::kernels {
namespace K = trellis780m;

size_t ink_expert_bytes(int fg, int fd) {
    if (!quant::trellis::known(fg) || !quant::trellis::known(fd)) return 0;
    return 2 * quant::trellis::matrix_bytes(kInkN, kInkFF, fg) + quant::trellis::matrix_bytes(kInkFF, kInkN, fd) + 16;
}

bool ink_experts_780m(int rows, const InkExperts780& a, void* stream) {
    if (rows < 1 || rows > kInkRows || (a.fg != 5 && a.fg != 6 && (a.fg < 26 || a.fg > 28)) || (a.fd != 5 && a.fd != 6 && a.fd != 7 && (a.fd < 26 || a.fd > 28))) return false;
    static_assert(K::Inkling::N == kInkN && K::Inkling::FF == kInkFF);
    const auto st = (cudaStream_t) stream;
    const auto* const p = (const uint8_t*) a.plan;
    const K::WindowPlan plan{(const unsigned long long*) (p + offsetof(InkPlan780, blob)), (const int32_t*) (p + offsetof(InkPlan780, start)), (const int32_t*) (p + offsetof(InkPlan780, groups)),
                             (const int32_t*) (p + offsetof(InkPlan780, dst)), (const int32_t*) (p + offsetof(InkPlan780, tok))};
    const size_t up_off = quant::trellis::matrix_bytes(kInkN, kInkFF, a.fg), down_off = 2 * up_off, tail_off = down_off + quant::trellis::matrix_bytes(kInkFF, kInkN, a.fd);
    K::ink_plan<<<1, kInkEntries, 0, st>>>(a.ids, rows * kInkTop, a.blobs, a.plan);
    switch (a.fg) {
#define CASE(F) case F: K::gate_up<K::Inkling, F><<<dim3(K::GU_TILES<K::Inkling> / K::Inkling::GW, rows * kInkTop), 32 * K::Inkling::GW, 0, st>>>(plan, a.xq, K::trellis_tables(), up_off, tail_off, (int*) a.hidden); break;
        CASE(5) CASE(6) CASE(26) CASE(27) CASE(28)
#undef CASE
    }
    switch (a.fd) {
#define CASE(F) case F: K::down<K::Inkling, F, K::WindowPlan, 4><<<dim3(K::D_TILES<K::Inkling> / 4, 4), 128, 0, st>>>(plan, K::trellis_tables(), down_off, tail_off, (const int*) a.hidden, a.parts); break;
        CASE(5) CASE(6) CASE(7) CASE(26) CASE(27) CASE(28)
#undef CASE
    }
    K::ink_sum<<<dim3(kInkN / 128, rows), 128, 0, st>>>(a.parts, a.weights, a.out);
    return true;
}

}  // namespace strata::kernels
