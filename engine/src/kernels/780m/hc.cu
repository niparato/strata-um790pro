#include "strata/kernels/hc_780m.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <unordered_map>
#include <utility>
#include <vector>

using strata::kernels::q8_1_ds;
using strata::kernels::q8_1_finite;
using strata::kernels::q8_1_quant;
#define V_LS
#define V_PF 16
#include "hcx_core.cuh"

namespace strata::kernels {
namespace {
struct Packed { void* p; int n_in, n_out; };
std::unordered_map<const void*, Packed>& packed() { static std::unordered_map<const void*, Packed> m; return m; }
bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_780M_HC");
        if (!v || v[0] != '1') return false;
        int dev = 0; cudaDeviceProp p{};
        return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess && gfx_arch_is(p.gcnArchName, "gfx1103");
    }();
    return on;
}
int hc_bits() {
    static const int b = [] {
        const char* v = std::getenv("STRATA_780M_HC_BITS");
        if (!v || !*v) return 8;
        const int x = std::atoi(v);
        return (x == 4 || x == 5 || x == 6) ? x : 8;
    }();
    return b;
}
template<int T, int BITS> void launch_b(const hcx::Args& a, cudaStream_t s, unsigned long long* stamps, int i) {
    if (stamps) { gpu_stamp(stamps, i, s); }
    hcx::down_kernel<T, shape780m::HC_COLS, hcx::DPP, true, 1, true, false, BITS><<<shape780m::D / shape780m::HC_COLS, hcx::DOWN_NT, 0, s>>>(a);
    if (stamps) { gpu_stamp(stamps, i + 1, s); }
    hcx::up_kernel<T, shape780m::HC_COLS, hcx::DPP, hcx::READY_LDS, 1, true, false, BITS><<<shape780m::D / 128, 128, 0, s>>>(a);
}
template<int T> void launch(const hcx::Args& a, cudaStream_t s, unsigned long long* stamps, int i) {
    switch (hc_bits()) {
        case 4: launch_b<T, 4>(a, s, stamps, i); break;
        case 5: launch_b<T, 5>(a, s, stamps, i); break;
        case 6: launch_b<T, 6>(a, s, stamps, i); break;
        default: launch_b<T, 8>(a, s, stamps, i); break;
    }
}
}
namespace {
std::unordered_map<const void*, std::pair<const void*, HcTrellis>>& trellis() { static std::unordered_map<const void*, std::pair<const void*, HcTrellis>> m; return m; }
}
bool hc_780m_trellis(const void* q8_down, const void* q8_up, const HcTrellis& m) {
    if (!enabled() || !q8_down || !q8_up || !hc_trellis_takes(m)) return false;
    trellis()[q8_down] = {q8_up, m};
    return true;
}
bool hc_780m_pack(const void* w, int n_in, int n_out) {
    if (!enabled() || !w || !((n_in == shape780m::D && n_out == shape780m::LR) || (n_in == shape780m::LR && n_out == shape780m::D)) || packed().count(w)) return false;
    const size_t bytes = (size_t)n_in * n_out / 32 * 34;
    std::vector<uint8_t> host(bytes);
    if (cudaMemcpy(host.data(), w, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    const auto tile = hcx::pack_bits(host.data(), n_in, n_out, n_in == shape780m::D ? shape780m::HC_COLS : shape780m::LR, true, hc_bits());
    void* p = nullptr;
    if (cudaMalloc(&p, tile.size()) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (cudaMemcpy(p, tile.data(), tile.size(), cudaMemcpyHostToDevice) != cudaSuccess) { (void)cudaFree(p); return false; }
    packed()[w] = {p, n_in, n_out};
    return true;
}
void hc_780m_unpack(const void* w) {
    trellis().erase(w);
    const auto it = packed().find(w);
    if (it != packed().end()) { (void)cudaFree(it->second.p); packed().erase(it); }
}
bool hc_780m_read(const FusedGrArgs* a, int rows, float* scratch, void* stream, unsigned long long* stamps, int si, bool& q8) {
    if (!enabled() || rows < 1 || rows > 8 || !scratch || !a[0].apply || a[0].R != a[0].R_out || a[0].q8_inject || a[0].s_down || a[0].s_up) return false;
    const auto down = packed().find(a[0].q8_down), up = packed().find(a[0].q8_up);
    const auto tr = trellis().find(a[0].q8_down);
    const bool code = tr != trellis().end() && tr->second.first == a[0].q8_up;
    if (!code && (down == packed().end() || up == packed().end() || down->second.n_in != shape780m::D || up->second.n_in != shape780m::LR)) return false;
    q8 = a[0].q8_mixed != nullptr;
    for (int t = 0; t < rows; ++t) {
        const auto& x = a[t];
        if (!x.apply || x.R != a[0].R + t * shape780m::D || x.R_out != x.R || x.bo_prev != a[0].bo_prev + t * shape780m::N ||
            x.inj_prev != a[0].inj_prev + t * 4 || x.lo != a[0].lo + t * shape780m::LR || x.rs != a[0].rs + t * 4 ||
            x.mixed != a[0].mixed + t * shape780m::N || x.w_norm != a[0].w_norm || x.q8_down != a[0].q8_down ||
            x.q8_up != a[0].q8_up || x.q8_inject || x.s_down || x.s_up || x.w_inject != a[0].w_inject || x.eps != a[0].eps ||
            (x.w_inject && x.inject_out != a[0].inject_out + t * 4) ||
            (q8 ? x.q8_mixed != a[0].q8_mixed + t * (shape780m::N / 32) * 36 : x.q8_mixed != nullptr)) return false;
    }
    if (code) {
        if (stamps) { gpu_stamp(stamps, si, (cudaStream_t)stream); gpu_stamp(stamps, si + 1, (cudaStream_t)stream); }
        hc_trellis_read(a[0], rows, scratch, stream, tr->second.second);
        return true;
    }
    auto* count = (unsigned*)(scratch + (shape780m::D / shape780m::HC_COLS) * (shape780m::LR + 8) * rows);
    cudaStream_t s = (cudaStream_t)stream;
    if (cudaMemsetAsync(count, 0, sizeof(*count), s) != cudaSuccess) return false;
    const hcx::Args args{a[0].R_out, a[0].bo_prev, a[0].inj_prev, a[0].w_norm, (const uint8_t*)down->second.p,
                         (const uint8_t*)up->second.p, a[0].w_inject, a[0].lo, a[0].rs, a[0].inject_out,
                         a[0].mixed, q8 ? a[0].q8_mixed : nullptr, scratch, nullptr, count, a[0].eps, nullptr};
#define HC_CASE(T) case T: launch<T>(args, s, stamps, si); break;
    switch (rows) { HC_CASE(1) HC_CASE(2) HC_CASE(3) HC_CASE(4) HC_CASE(5) HC_CASE(6) HC_CASE(7) HC_CASE(8) }
#undef HC_CASE
    return true;
}
}
