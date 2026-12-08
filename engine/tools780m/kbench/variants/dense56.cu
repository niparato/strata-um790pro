// The 780M fork's Q5_K / Q6_K kernels (src/kernels/780m/dense56.cu): the orders and options they were chosen from.
#include "../../../src/kernels/780m/dense56.cu"
#include "../kbench.hpp"

#include <map>
#include <stdexcept>

namespace {

using namespace dense56;
std::map<std::pair<const void*, int>, void*> g_packed;   // (gguf bytes, tiles a group) -> the packed copy

void load(const kb::Mat& m, int group) {
    void*& p = g_packed[{m.gguf, group}];
    if (p != nullptr || !covered(m.type, m.n_in)) return;
    if (cudaMalloc(&p, packed_bytes(m.type, m.n_in, m.n_out)) != cudaSuccess) throw std::runtime_error("dense56: no memory");
    pack(m.type, m.gguf, p, m.n_in, m.n_out, group, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) throw std::runtime_error("dense56: packing failed");
}
void unload(const kb::Mat& m, int group) {
    const auto it = g_packed.find({m.gguf, group});
    if (it == g_packed.end()) return;
    (void) cudaFree(it->second);
    g_packed.erase(it);
}

template <int G, int O>
bool go(const kb::MmvqStep& s) {
    for (int i = 0; i < s.n_mat; ++i) {
        const kb::Mat& m = s.m[i];
        if (!covered(m.type, m.n_in)) return false;
        launch<G, O>(m.type, g_packed.at({m.gguf, G}), s.xq, m.y, m.n_in, m.n_out, s.ncols, (cudaStream_t) s.stream);
    }
    return true;
}
template <int G, int O>
bool together(const kb::MmvqStep& s) {
    Part p[3];
    for (int i = 0; i < s.n_mat; ++i) p[i] = {(const uint8_t*) g_packed.at({s.m[i].gguf, G}), s.m[i].y, s.m[i].n_out, (s.m[i].n_out + 31) / 32};
    if (s.m[0].type == Q5 && s.m[1].type == Q6) launch_n<Q5, Q6, G, O>(p, s.n_mat, s.xq, s.m[0].n_in, s.ncols, (cudaStream_t) s.stream);
    else if (s.m[0].type == Q6 && s.m[1].type == Q6) launch_n<Q6, Q6, G, O>(p, s.n_mat, s.xq, s.m[0].n_in, s.ncols, (cudaStream_t) s.stream);
    else return false;
    return true;
}

template <int G, int O>
void variant(const char* name, bool one = false) {
    kb::Variant v{.name = name, .only = "qkv,ssm_out,gate,attn_q,attn_kv,attn_out,head,gdn_in,qsa_in", .mmvq = go<G, O>};
    if (one) { v.only = "attn_kv,gdn_in,qsa_in"; v.mmvq = together<G, O>; }
    v.load = [](const kb::Mat& m) { load(m, G); };
    v.unload = [](const kb::Mat& m) { unload(m, G); };
    kb::Register r(v);
}
constexpr int ALL = 1 << 30;
bool d780(const kb::MmvqStep& s) {
    if (s.n_mat > 1 && together<ALL, 2>(s)) return true;
    return go<ALL, 2>(s);
}
kb::Register registered({.name = "d780", .only = "qkv,ssm_out,gate,attn_q,attn_kv,attn_out,head,gdn_in,qsa_in", .mmvq = d780,
                         .load = [](const kb::Mat& m) { load(m, ALL); },
                         .unload = [](const kb::Mat& m) { unload(m, ALL); }});

}  // namespace
