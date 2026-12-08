#include "../kbench.hpp"
#include "../strata_api.hpp"
#include "../../../src/kernels/780m/hc.cu"
namespace strata::kernels {
void gpu_stamp(unsigned long long* p, int i, void* stream) { kb::strata_default().stamp(p, i, stream); }
bool hc_trellis_takes(const HcTrellis&) { return false; }      // (the one-launch read has a bench of its own: tests/780m/hc_trellis_test.cpp)
void hc_trellis_read(const FusedGrArgs&, int, float*, void*, const HcTrellis&) {}
}
namespace {
bool run_hc780(const kb::HcStep& s) {
    const hcx::Args a{s.R, s.bo_prev, s.inj_prev, s.norm, (const uint8_t*)s.w_down, (const uint8_t*)s.w_up,
                      s.inject, s.lo, s.rs, s.inject_out, s.mixed, (uint8_t*)s.mixed_q8, s.scratch,
                      nullptr, (unsigned*)s.q8_cnt, 1e-6f, (const uint8_t*)s.next};
    if (cudaMemsetAsync(s.q8_cnt, 0, sizeof(unsigned), (cudaStream_t)s.stream) != cudaSuccess) return false;
#define HC_CASE(T) case T: strata::kernels::launch<T>(a, (cudaStream_t)s.stream, s.stamps, 1); return true;
    switch (s.rows) { HC_CASE(1) HC_CASE(2) HC_CASE(3) HC_CASE(4) HC_CASE(5) HC_CASE(6) HC_CASE(7) HC_CASE(8) }
#undef HC_CASE
    return false;
}
kb::Register hc780({.name = "hc780", .hc = run_hc780,
    .pack = [](const kb::Mat& m, const uint8_t* w) { return hcx::pack(w, m.n_in, m.n_out, m.n_in == hcx::D ? 640 : 320, true); }, .image = true});
}
