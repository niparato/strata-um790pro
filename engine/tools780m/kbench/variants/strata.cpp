// Strata's existing decode paths as variants. "default" is the engine with no switch set, "serve" what our server sets
// (setup/40_serve.sh). A switch set is one copy of libkb_strata.so loaded under that environment.
#include "../kbench.hpp"
#include "../strata_api.hpp"

#include <dlfcn.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>

namespace {

using Env = std::vector<std::pair<std::string, std::string>>;

struct Lib {
    std::string name;
    Env env;
    bool exact = true;   // false: upstream's other multi-column layout (native_mmvq_set_multi_exact)
    const kb::StrataApi* api = nullptr;

    void enter() {
        for (auto it = environ; *it != nullptr;) {   // (unsetenv moves the rest down)
            const std::string e = *it;
            if (e.rfind("STRATA_", 0) == 0) unsetenv(e.substr(0, e.find('=')).c_str());
            else ++it;
        }
        for (const auto& [k, v] : env) setenv(k.c_str(), v.c_str(), 1);
        if (api != nullptr) return;
        const auto self = std::filesystem::canonical("/proc/self/exe").parent_path() / "libkb_strata.so";
        const std::string copy = "/tmp/kb_strata." + std::to_string(getpid()) + "." + name + ".so";
        std::filesystem::copy_file(self, copy, std::filesystem::copy_options::overwrite_existing);
        void* h = dlopen(copy.c_str(), RTLD_NOW | RTLD_LOCAL);
        std::filesystem::remove(copy);
        auto get = h ? (const kb::StrataApi* (*) ()) dlsym(h, "kb_strata_api") : nullptr;
        if (get == nullptr) { std::fprintf(stderr, "kbench: %s\n", dlerror()); std::exit(1); }
        api = get();
        api->mmvq_exact(exact);
        api->gr_check();   // the verifier's start does this: the card's bitwise check that picks the hyper-connection read
    }
};

Lib& default_lib() { static Lib l{"default", {}, true, nullptr}; return l; }

struct Opt { bool pair = false, q6_packed = false, qfuse = false, hc = false, hc_q8 = false, experts = false, mmvq = false, moe = false; std::string only; };

void add(std::shared_ptr<Lib> l, const char* name, Opt o) {
    kb::Variant v;
    v.name = name;
    v.only = o.only;
    v.bf16 = o.hc && !o.hc_q8;
    v.enter = [l] { l->enter(); };
    if (o.mmvq)
        v.mmvq = [l, o](const kb::MmvqStep& s) {
            const kb::Mat& a = s.m[0];
            if (o.pair && s.n_mat == 2 && a.type == s.m[1].type && a.n_out == s.m[1].n_out &&
                l->api->mmvq_pair(a.type, a.gguf, s.m[1].gguf, s.xq, a.y, s.m[1].y, a.n_in, a.n_out, s.ncols, s.stream))
                return true;
            for (int i = 0; i < s.n_mat; ++i)
                l->api->mmvq(s.m[i].type, s.m[i].gguf, s.xq, s.m[i].y, s.m[i].n_in, s.m[i].n_out, s.ncols, s.stream);
            return true;
        };
    if (o.q6_packed) {   // the engine packs its two heads only (native_head.cpp); here every Q6_K matrix the kernel takes
        v.load = [l](const kb::Mat& m) { if (m.type == 14) l->api->q6_pack(m.gguf, m.n_in, m.n_out, "kbench matrix"); };
        v.unload = [l](const kb::Mat& m) { if (m.type == 14) l->api->q6_unpack(m.gguf); };
    }
    if (o.hc)
        v.hc = [l, o](const kb::HcStep& s) {
            strata::kernels::FusedGrArgs a[strata::kernels::kFusedGrMaxT];
            for (int t = 0; t < s.rows; ++t) {
                a[t].R = a[t].R_out = s.R + (size_t) t * 10240;
                a[t].apply = true;
                a[t].bo_prev = s.bo_prev + (size_t) t * 2560;
                a[t].inj_prev = s.inj_prev + (size_t) t * 4;
                a[t].w_norm = s.norm;
                a[t].w_down = s.down_bf16;
                a[t].w_up = s.up_bf16;
                a[t].w_inject = s.inject;
                if (o.hc_q8) { a[t].q8_down = (const uint8_t*) s.down; a[t].q8_up = (const uint8_t*) s.up; }
                if (o.qfuse) { a[t].q8_mixed = (uint8_t*) s.mixed_q8 + (size_t) t * 80 * 36; a[t].q8_cnt = (unsigned*) s.q8_cnt; }
                a[t].lo = s.lo + (size_t) t * 320;
                a[t].rs = s.rs + (size_t) t * 4;
                a[t].inject_out = s.inject_out + (size_t) t * 4;
                a[t].mixed = s.mixed + (size_t) t * 2560;
            }
            l->api->gr_read(a, s.rows, s.scratch, s.stream, s.stamps, 1);
            return true;
        };
    if (o.experts)
        v.experts = [l](const kb::ExpStep& s) {
            if (s.gate_type != s.up_type) return false;
            l->api->experts_mode(-1, s.phase);
            l->api->experts(l->api->expert_layout(s.gate_type, s.down_type, s.n_embd, s.n_ff), s.grp_ptr, s.grp_start, s.n_groups, s.ent_dst,
                            s.ent_tok, s.cap, s.cap, s.xq, s.scratch, s.out, s.stream, 0);
            return true;
        };
    if (o.moe)
        v.moe = [l, o](const kb::MoeStep& s) {   // the launches of verify.cpp for a window of 2 to 8 rows; lfuse_on() for `serve`
            const auto& k = *l->api;
            k.shared_bf16(true);
            if (s.rows == 1) {
                k.bf16(s.x, s.router, s.logits, 2560, 512, s.stream);
                k.top10(s.logits, s.ids, s.weights, s.stream);
                k.bf16(s.x, s.gate_inp, s.g, 2560, 1, s.stream);
            } else {
                if (!(o.pair && k.bf16_aux(s.x, 2560, s.router, s.logits, 512, 2560, 512, s.rows, s.gate_inp, s.g, 1, s.stream))) {
                    k.bf16_multi(s.x, 2560, s.router, s.logits, 512, 2560, 512, s.rows, s.stream);
                    k.bf16_multi(s.x, 2560, s.gate_inp, s.g, 1, 2560, 1, s.rows, s.stream);
                }
                k.top10_multi(s.logits, s.ids, s.weights, s.rows, s.stream);
            }
            strata::kernels::NativeSharedWeights w;
            w.gate_type = w.up_type = w.down_type = 8;
            w.gate_data = s.gate; w.up_data = s.up; w.down_data = s.down; w.q8_1 = s.hq;
            k.shared(s.rows, s.x, nullptr, w, s.gate_inp, s.gate_out, s.up_out, s.g, s.out, 2560, 640, s.stream, s.xq, o.pair ? 3 : 1, nullptr);
            return true;
        };
    kb::variants().push_back(std::move(v));
}

auto lib(const char* name, Env e) { return std::make_shared<Lib>(Lib{name, std::move(e), true, nullptr}); }

const bool registered = [] {
    const std::string q6 = "gate,attn_q,attn_kv,attn_out,head,qsa_in", kq = "qkv,ssm_out," + q6;
    const auto def = std::shared_ptr<Lib>(&default_lib(), [](Lib*) {});
    add(def, "default", {.hc = true, .experts = true, .mmvq = true, .moe = true});
    // what setup/40_serve.sh sets that reaches these kernels; its STRATA_Q6_PACKED acts on the head alone
    const Env serve = {{"STRATA_TSUM", "1"}, {"STRATA_MMVF_ROWS", "1"}, {"STRATA_LFUSE", "1"}, {"STRATA_QFUSE", "1"}};
    const auto sv = lib("serve", serve);
    add(sv, "serve", {.pair = true, .qfuse = true, .hc = true, .experts = true, .mmvq = true, .moe = true, .only = "qkv,ssm_out,gate,attn_q,attn_kv,attn_out,sh_gu,sh_down,hc,exp_xxs,exp_s,moe,gdn_in,qsa_in"});
    Env packed = serve;
    packed.push_back({"STRATA_Q6_PACKED", "1"});
    add(lib("q6packed", packed), "serve+q6packed", {.q6_packed = true, .mmvq = true, .only = q6});
    const auto fast = lib("fastdec", {{"STRATA_HIP_FAST_DEC", "1"}});
    add(fast, "fastdec", {.hc = true, .mmvq = true, .only = kq + ",hc"});
    add(lib("fastdec_kq", {{"STRATA_HIP_FAST_DEC", "1"}, {"STRATA_RDNA_KQ_ALL", "1"}}), "fastdec+kq_all", {.mmvq = true, .only = "qkv,ssm_out"});
    for (const char* r : {"1", "4", "8"})
        add(lib((std::string("b6rows") + r).c_str(), {{"STRATA_B6_MMVQ_ROWS", r}}), (std::string("b6_rows") + r).c_str(), {.mmvq = true, .only = kq});
    const auto generic = lib("generic", {});
    generic->exact = false;
    add(generic, "not_exact", {.mmvq = true, .only = kq + ",sh_gu,sh_down"});
    add(def, "hc_q8", {.hc = true, .hc_q8 = true});
    add(sv, "serve+hc_q8", {.qfuse = true, .hc = true, .hc_q8 = true});
    add(lib("hcq8pfs", {{"STRATA_TSUM", "1"}, {"STRATA_GR_Q8_PFS", "1"}}), "hc_q8+tsum+pfs", {.hc = true, .hc_q8 = true});
    add(lib("hcup16", {{"STRATA_TSUM", "1"}, {"STRATA_GR_Q8_PFS", "1"}, {"STRATA_GR_Q8_UP_COLS", "16"}}), "hc_q8+tsum+pfs+up16", {.hc = true, .hc_q8 = true});
    Env pfs = serve;
    pfs.push_back({"STRATA_GR_Q8_PFS", "1"});
    add(lib("servepfs", pfs), "serve+hc_q8+pfs", {.qfuse = true, .hc = true, .hc_q8 = true});
    // the engine's default on this chip is layout 8; 1 is for 64-lane waves (gfx906) and wrong here, 2, 3, 5 and 7 win at most 0.1 ms
    for (const char* m : {"0", "4", "6"})
        add(lib((std::string("expmode") + m).c_str(), {{"STRATA_EXP_MODE", m}}), (std::string("exp_mode") + m).c_str(), {.experts = true});
    add(lib("expdec", {{"STRATA_EXP_MODE", "0"}, {"STRATA_EXPDEC", "1"}}), "expdec", {.experts = true});
    return true;
}();

}  // namespace

const kb::StrataApi& kb::strata_default() {
    if (default_lib().api == nullptr) default_lib().enter();
    return *default_lib().api;
}
