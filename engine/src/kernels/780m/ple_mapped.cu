#include "ple_mapped.hpp"
#include "strata/kernels/ngram.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::kernels {
namespace {
__device__ uint64_t realtime() {
    uint64_t t;
    asm volatile("s_sendmsg_rtn_b64 %0, sendmsg(MSG_RTN_GET_REALTIME)\n\ts_waitcnt lgkmcnt(0)" : "=s"(t) :: "memory");
    return t;
}
template <bool Trace>
__global__ void gather(const uint8_t* table, uint64_t table_rows, const uint32_t* rows, float* out, uint64_t* trace) {
    const int r = blockIdx.x, e = threadIdx.x;
    if constexpr (Trace) if (e == 0) trace[3*r] = trace[3*r+1] = realtime(); // No inter-WG wait.
    if (e < PLE_HEAD_DIM / 2) {
        const uint32_t row = rows[r];
        const int index = (e / 16) * 32 + (e & 15);
        if (row >= table_rows) {
            out[r * PLE_HEAD_DIM + index] = 0.0f;
            out[r * PLE_HEAD_DIM + index + 16] = 0.0f;
        }
        else {
            const uint8_t* b = table + (uint64_t) row * PLE_ROW_BYTES + (e / 16) * 18;
            const int j = e & 15;
            const float d = __half2float(__ushort_as_half((uint16_t) (b[0] | (b[1] << 8))));
            const uint8_t q = b[2 + j];
            constexpr int8_t codes[] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
            out[r * PLE_HEAD_DIM + index] = d * (float) codes[q & 15];
            out[r * PLE_HEAD_DIM + index + 16] = d * (float) codes[q >> 4];
        }
    }
    if constexpr (Trace) {
        __syncthreads();
        if (e == 0) trace[3*r+2] = realtime();
    }
}
}
void ple_mapped_iq4nl(const uint8_t* table, uint64_t table_rows, const uint32_t* rows,
                      int count, float* out, void* stream) {
    if (count > 0) gather<false><<<count, ((PLE_HEAD_DIM / 2 + 31) / 32) * 32, 0, (cudaStream_t) stream>>>(table, table_rows, rows, out, nullptr);
}
void ple_mapped_iq4nl_timeline(const uint8_t* table, uint64_t table_rows, const uint32_t* rows,
                               int count, float* out, uint64_t* trace, void* stream) {
    if (count > 0) gather<true><<<count, ((PLE_HEAD_DIM / 2 + 31) / 32) * 32, 0, (cudaStream_t) stream>>>(table, table_rows, rows, out, trace);
}
}
