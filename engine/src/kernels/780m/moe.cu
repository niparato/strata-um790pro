#include "strata/kernels/moe_780m.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <unordered_map>
#include <vector>

using strata::kernels::q8_1_ds;
using strata::kernels::q8_1_finite;
using strata::kernels::q8_1_quant;
#define V_LS
#include "shx_core.cuh"

namespace strata::kernels {
namespace {
std::unordered_map<const void*, void*>& packed() { static std::unordered_map<const void*, void*> m; return m; }
bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_780M_MOE");
        if (!v || v[0] != '1') return false;
        int dev = 0; cudaDeviceProp p{};
        return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess && gfx_arch_is(p.gcnArchName, "gfx1103");
    }();
    return on;
}
int sh_bits() {
    static const int b = [] {
        const char* v = std::getenv("STRATA_780M_SH_BITS");
        if (!v || !*v) return 8;
        const int x = std::atoi(v);
        return (x == 4 || x == 5 || x == 6) ? x : 8;
    }();
    return b;
}
template<int T, int BITS> void launch_b(const hcx::MoeArgs& a, cudaStream_t s) {
    hcx::moe_front_kernel<T, 1, true, true, true, BITS><<<hcx::ROUTER_BLOCKS + hcx::SH_BLOCKS, 256, 0, s>>>(a);
    hcx::sh_down_kernel<T, 1, true, true, BITS><<<shape780m::N / 128, 128, 0, s>>>(a);
}
template<int T> void launch(const hcx::MoeArgs& a, cudaStream_t s) {
    switch (sh_bits()) {
        case 4: launch_b<T, 4>(a, s); break;
        case 5: launch_b<T, 5>(a, s); break;
        case 6: launch_b<T, 6>(a, s); break;
        default: launch_b<T, 8>(a, s); break;
    }
}
}
bool moe_780m_pack(const void* w, int type, int n_in, int n_out) {
    if (!enabled() || !w || type != 8 || !((n_in == shape780m::N && n_out == shape780m::FF) || (n_in == shape780m::FF && n_out == shape780m::N)) || packed().count(w)) return false;
    const size_t bytes = (size_t)n_in * n_out / 32 * 34;
    std::vector<uint8_t> host(bytes);
    if (cudaMemcpy(host.data(), w, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    const auto tile = hcx::pack_bits(host.data(), n_in, n_out, shape780m::HC_COLS, false, sh_bits());
    void* p = nullptr;
    if (cudaMalloc(&p, tile.size()) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (cudaMemcpy(p, tile.data(), tile.size(), cudaMemcpyHostToDevice) != cudaSuccess) { (void)cudaFree(p); return false; }
    packed()[w] = p;
    return true;
}
void moe_780m_unpack(const void* w) {
    const auto it = packed().find(w);
    if (it != packed().end()) { (void)cudaFree(it->second); packed().erase(it); }
}
bool moe_780m_ready(const void* gate, const void* up, const void* down) {
    return enabled() && packed().count(gate) && packed().count(up) && packed().count(down);
}
void moe_780m(int rows, const float* x, const void* xq, const uint16_t* router, const uint16_t* gate_inp,
              const void* gate, const void* up, const void* down, float* logits, float* weights, float* g, int32_t* ids,
              float* scratch, void* hq, float* out, void* stream) {
    auto* count = (unsigned*)(scratch + rows * hcx::R_CHUNKS * hcx::R_PART);
    const auto s = (cudaStream_t)stream;
    (void)cudaMemsetAsync(count, 0, sizeof(*count), s);
    const hcx::MoeArgs args{x, (const uint8_t*)xq, router, gate_inp, (const uint8_t*)packed().at(gate),
                            (const uint8_t*)packed().at(up), (const uint8_t*)packed().at(down), logits, weights, g,
                            ids, scratch, (uint8_t*)hq, out, count};
#define MOE_CASE(T) case T: launch<T>(args, s); break;
    switch (rows) { MOE_CASE(1) MOE_CASE(2) MOE_CASE(3) MOE_CASE(4) MOE_CASE(5) MOE_CASE(6) MOE_CASE(7) MOE_CASE(8) }
#undef MOE_CASE
}
}
