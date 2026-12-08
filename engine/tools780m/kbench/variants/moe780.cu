#include "../kbench.hpp"
#include "../../../src/kernels/780m/moe.cu"
namespace {
bool run_moe780(const kb::MoeStep& s) {
    const hcx::MoeArgs a{s.x, (const uint8_t*)s.xq, s.router, s.gate_inp, (const uint8_t*)s.w_gate,
                         (const uint8_t*)s.w_up, (const uint8_t*)s.w_down, s.logits, s.weights, s.g, s.ids,
                         s.scratch, (uint8_t*)s.hq, s.out, s.count};
    if (cudaMemsetAsync(s.count, 0, sizeof(unsigned), (cudaStream_t)s.stream) != cudaSuccess) return false;
#define MOE_CASE(T) case T: strata::kernels::launch<T, false>(a, (cudaStream_t)s.stream); return true;
    switch (s.rows) { MOE_CASE(1) MOE_CASE(2) MOE_CASE(3) MOE_CASE(4) MOE_CASE(5) MOE_CASE(6) MOE_CASE(7) MOE_CASE(8) }
#undef MOE_CASE
    return false;
}
kb::Register moe780({.name = "moe780", .moe = run_moe780,
    .pack = [](const kb::Mat& m, const uint8_t* w) { return hcx::pack(w, m.n_in, m.n_out, 640, false); }});
}
