// src/kernels/780m/experts.cu in the bench
// kbench flags: -mllvm -amdgpu-enable-vopd=0
#include "../../../src/kernels/780m/experts.cu"
#include "../kbench.hpp"

namespace {

auto layout(const kb::ExpStep& s) {
    strata::kernels::NativeExpertLayout L;
    L.gu_type = s.gate_type; L.d_type = s.down_type; L.n_embd = s.n_embd; L.n_ff = s.n_ff;
    L.gu_row = s.up_off / s.n_ff; L.up_off = s.up_off; L.down_off = s.down_off; L.bytes = s.blob_bytes;
    return L;
}
auto go(int opt) {
    return [opt](const kb::ExpStep& s) {
        return s.gate_type == s.up_type && strata::kernels::experts_780m(layout(s), s.grp_ptr, s.grp_start, s.n_groups, s.ent_dst, s.ent_tok, s.cap, s.xq, s.scratch, s.out, s.stream, s.phase, opt);
    };
}

kb::Register r0({.name = "e780", .experts = go(0)});

}  // namespace
