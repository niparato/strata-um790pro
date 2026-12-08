// Flash-Next's routed experts in the trellis code: the launches. The kernels are in experts_trellis.cuh.
#include <cstdlib>
#include "experts_trellis.cuh"


namespace strata::kernels {
namespace K = trellis780m;
#define FORMATS(CASE) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8) CASE(25) CASE(26) CASE(27) CASE(28)

static bool takes(const NativeExpertLayout& L) {
    return quant::trellis::known(L.gu_type - 100) && quant::trellis::known(L.d_type - 100) && L.n_embd == K::Flash::N && L.n_ff == K::Flash::FF && !L.gu_nib && !L.had_block && L.tail_off != 0;
}

bool experts_trellis_780m(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, const void* xq, void* scratch,
                          float* out, void* stream, int phase) {
    if (!takes(L)) return false;
    const auto st = (cudaStream_t) stream;
    const K::WindowPlan plan{grp_ptr, grp_start, n_groups, ent_dst, ent_tok};
    if (phase != 2) switch (L.gu_type - 100) {
#define CASE(F) case F: K::gate_up<K::Flash, F><<<dim3(K::GU_TILES<K::Flash> / K::Flash::GW, (unsigned) cap_groups), 32 * K::Flash::GW, 0, st>>>(plan, xq, K::trellis_tables(), L.up_off, L.tail_off, (int*) scratch); break;
        FORMATS(CASE)
#undef CASE
    }
    if (phase != 1) switch (L.d_type - 100) {
#define CASE(F) case F: K::down<K::Flash, F, K::WindowPlan, 4><<<dim3(K::D_TILES<K::Flash> / 4, 4), 128, 0, st>>>(plan, K::trellis_tables(), L.down_off, L.tail_off, (const int*) scratch, out); break;
        FORMATS(CASE)
#undef CASE
    }
    return true;
}

bool experts_trellis_fused_780m(const NativeExpertLayout& L, const ExpertsFused780& a, void* stream) {
    if (!takes(L) || a.rows < 1 || a.rows > 8) return false;
    const int fg = L.gu_type - 100, fd = L.d_type - 100;
    if (!((fd == 28 && fg >= 26 && fg <= 28) || (fg == 28 && fd == 5) || (fg >= 5 && fg <= 8 && fd >= 5 && fd <= 8))) return false;
    static const float gain = [] { const char* e = std::getenv("STRATA_780M_EXPERT_GAIN"); return e ? (float) std::atof(e) : 1.0f; }();
    const K::FusedArgs k{{a.grp_ptr, a.grp_start, a.n_groups, a.ent_dst, a.ent_tok}, a.xq, K::trellis_tables(), L.up_off, L.down_off, L.tail_off, (int*) a.hidden, a.weights, a.shared, a.out, a.counters, a.cap_groups, a.rows, gain};
    const int blocks = a.cap_groups * (K::GU_TILES<K::Flash> / K::Flash::GW) + K::D_TILES<K::Flash>;
#define LAUNCH(G, D) if (a.rows <= 4) K::experts_fused<K::Flash, G, D, 4><<<blocks, 32 * K::Flash::GW, 0, (cudaStream_t) stream>>>(k); else K::experts_fused<K::Flash, G, D, 8><<<blocks, 32 * K::Flash::GW, 0, (cudaStream_t) stream>>>(k)
    if (fd == 28) switch (fg) {
#define CASE(F) case F: LAUNCH(F, 28); break;
        CASE(26) CASE(27) CASE(28)
#undef CASE
    } else if (fg == 28) { LAUNCH(28, 5); }
    else switch (fg) {
#define DOWN(G, D) case D: LAUNCH(G, D); break;
#define GATE(G) case G: switch (fd) { DOWN(G, 5) DOWN(G, 6) DOWN(G, 7) DOWN(G, 8) } break;
        GATE(5) GATE(6) GATE(7) GATE(8)
#undef GATE
#undef DOWN
    }
#undef LAUNCH
    return true;
}

bool experts_trellis_prompt_780m(const NativeExpertLayout& L, const uint8_t* const* blobs, int count, const int32_t* off, const int32_t* src, const void* xa, void* ha, float* dm, void* stream) {
    if (!takes(L) || count < 1 || count > kTrellisPromptExperts) return false;
    const auto st = (cudaStream_t) stream;
    K::PromptPlan plan;
    for (int e = 0; e < kTrellisPromptExperts; ++e) plan.blobs[e] = e < count ? blobs[e] : nullptr;
    plan.count = count; plan.off = off; plan.src = src;
    switch (L.gu_type - 100) {
#define CASE(F) case F: K::gate_up<K::Flash, F><<<dim3(K::GU_TILES<K::Flash> / K::Flash::GW, (unsigned) count), 32 * K::Flash::GW, 0, st>>>(plan, xa, K::trellis_tables(), L.up_off, L.tail_off, (int*) ha); break;
        FORMATS(CASE)
#undef CASE
    }
    switch (L.d_type - 100) {
#define CASE(F) case F: K::down<K::Flash, F, K::PromptPlan, -4><<<dim3(K::D_TILES<K::Flash> / 4, (unsigned) (count + 3) / 4), 128, 0, st>>>(plan, K::trellis_tables(), L.down_off, L.tail_off, (const int*) ha, dm); break;
        FORMATS(CASE)
#undef CASE
    }
    return true;
}

bool trellis_to_f16(int f, const void* matrix, const float* base, int n, int rows, uint16_t* dst, int stride, void* stream) {
    if (!quant::trellis::known(f) || n % 64 != 0 || (f >= 20 && n % 128 != 0)) return false;
    switch (f) {
#define CASE(F) case F: K::to_f16<F><<<((rows + 31) / 32 + 3) / 4, 128, 0, (cudaStream_t) stream>>>((const uint8_t*) matrix, base, n, rows, dst, stride, K::trellis_tables()); break;
        FORMATS(CASE)
#undef CASE
    }
    return true;
}
#undef FORMATS

}  // namespace strata::kernels
