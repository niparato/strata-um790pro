#include "../kbench.hpp"
#include "../strata_api.hpp"
#include "../../../src/kernels/780m/trellis.cu"
#define hc_trellis_takes hc_trellis_bench_takes
#define hc_trellis_read hc_trellis_bench_read
#include "../../../src/kernels/780m/hc_trellis.cu"
#undef hc_trellis_takes
#undef hc_trellis_read
using strata::kernels::q8_1_ds;
using strata::kernels::q8_1_finite;
using strata::kernels::q8_1_quant;
#define V_LS
#define V_PF 16
#include "../../../src/kernels/780m/hcx_core.cuh"
#include <fstream>
#include <map>
#include <stdexcept>

namespace {
struct Entry { int hidden, fd, fu; float bd, bu; uint64_t at, nd, nu; };
std::map<std::string, Entry> entries;
std::ifstream file;
int packed_index = 0;
void init() {
    if (file.is_open()) return;
    const char* path = std::getenv("HCTRELLIS_BENCH_FILE");
    if (!path || !*path) throw std::runtime_error("hctrellis bench needs HCTRELLIS_BENCH_FILE");
    file.open(path, std::ios::binary);
    file.seekg(0, std::ios::end); const auto end = file.tellg(); file.seekg(0);
    char magic[8]; int count;
    file.read(magic, 8); file.read((char*)&count, 4);
    if (!file || std::memcmp(magic, "HCTREL01", 8) || count < 0 || count > 96) throw std::runtime_error("bad HCTREL01 header");
    for (int i = 0; i < count; ++i) {
        char name[64]; int reserved; Entry e;
        file.read(name, 64); file.read((char*)&e.hidden, 4); file.read((char*)&e.fd, 4); file.read((char*)&e.fu, 4);
        file.read((char*)&reserved, 4); file.read((char*)&e.bd, 4); file.read((char*)&e.bu, 4);
        file.read((char*)&e.at, 8); file.read((char*)&e.nd, 8); file.read((char*)&e.nu, 8);
        namespace Q = strata::quant::trellis;
        if (!file || !std::memchr(name, 0, 64) || reserved || e.hidden < 64 || e.hidden > 320 || e.hidden % 64 ||
            (e.fd != 6 && e.fd != 8) || e.fu != 8 ||
            e.nd != Q::matrix_bytes(10240, e.hidden, e.fd) || e.nu != Q::matrix_bytes(e.hidden, 10240, e.fu) ||
            end < 0 || e.at < 12u + (uint64_t)count * 112 || e.at > (uint64_t)end ||
            e.nd > (uint64_t)end - e.at || e.nu > (uint64_t)end - e.at - e.nd || !entries.emplace(name, e).second)
            throw std::runtime_error("bad HCTREL01 entry");
    }
    uint64_t bytes = (uint64_t)(96 - entries.size()) * 2 * 10240 * 320 / 32 * 34;
    for (const auto& [n, e] : entries) { (void)n; bytes += e.nd + e.nu; }
    std::printf("hctrellis: %llu bytes per window, roof at 82 GB/s %.3f ms\n", (unsigned long long)bytes, bytes / 82e6);
}
std::string name(int layer, int half) { return "blk." + std::to_string(layer) + (half ? ".hc_ffn" : ".hc_attn"); }
std::vector<uint8_t> pack(const kb::Mat& m, const uint8_t* w) {
    init();
    const int i = packed_index++ % 192, step = i / 2;
    const auto it = entries.find(name(step / 2, step % 2));
    if (it == entries.end()) return hcx::pack(w, m.n_in, m.n_out, m.n_in == hcx::D ? 640 : 320, true);
    const Entry& e = it->second;
    const size_t n = (size_t)(i % 2 ? e.nu : e.nd);
    std::vector<uint8_t> out(n);
    file.seekg((std::streamoff)(e.at + (i % 2 ? e.nd : 0)));
    file.read((char*)out.data(), n);
    if (!file) throw std::runtime_error("short HCTREL01 data");
    return out;
}
bool run(const kb::HcStep& s, bool before) {
    if (s.stamps) { kb::strata_default().stamp(s.stamps, 1, s.stream); kb::strata_default().stamp(s.stamps, 2, s.stream); }
    const auto it = entries.find(name(s.layer, s.half));
    if (it == entries.end()) {
        const hcx::Args a{s.R, s.bo_prev, s.inj_prev, s.norm, (const uint8_t*)s.w_down, (const uint8_t*)s.w_up,
                          s.inject, s.lo, s.rs, s.inject_out, s.mixed, (uint8_t*)s.mixed_q8, s.scratch,
                          nullptr, (unsigned*)s.q8_cnt, 1e-6f, (const uint8_t*)s.next};
        if (cudaMemsetAsync(s.q8_cnt, 0, sizeof(unsigned), (cudaStream_t)s.stream) != cudaSuccess) return false;
#define CASE(T) case T: hcx::down_kernel<T,640,hcx::DPP,true,1,true,false><<<16,352,0,(cudaStream_t)s.stream>>>(a); hcx::up_kernel<T,640,hcx::DPP,hcx::READY_LDS,1,true,false><<<80,128,0,(cudaStream_t)s.stream>>>(a); return true;
        switch (s.rows) { CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8) }
#undef CASE
        return false;
    }
    const Entry& e = it->second;
    strata::kernels::HcTrellis m{s.w_down, s.w_up, e.hidden, e.fd, e.fu, e.bd, e.bu};
    strata::kernels::FusedGrArgs a{};
    a.R_out = s.R; a.bo_prev = s.bo_prev; a.inj_prev = s.inj_prev; a.w_norm = s.norm; a.w_inject = s.inject;
    a.lo = s.lo; a.rs = s.rs; a.inject_out = s.inject_out; a.mixed = s.mixed; a.q8_mixed = (uint8_t*)s.mixed_q8; a.eps = 1e-6f;
    if (!before) strata::kernels::hc_trellis_bench_read(a, s.rows, s.scratch, s.stream, m);
    else {
        namespace H = trellis780m::hc;
        auto* p = (int*)s.scratch;
        auto* count = (unsigned*)(((uintptr_t)(p + s.rows * (H::X_ROW + H::L_ROW + 16)) + 127) & ~(uintptr_t)127);
        if (cudaMemsetAsync(count, 0, 2 * sizeof(unsigned), (cudaStream_t)s.stream) != cudaSuccess) return false;
        const H::Args k{s.R, s.bo_prev, s.inj_prev, s.norm, s.inject, (const uint8_t*)m.down, (const uint8_t*)m.up,
                        trellis780m::trellis_tables(), m.base_d, m.base_u, 1e-6f, m.hidden, s.lo, s.rs, s.inject_out, s.mixed,
                        (uint8_t*)s.mixed_q8, p, p + s.rows * H::X_ROW, (float*)(p + s.rows * (H::X_ROW + H::L_ROW)), count};
        if (m.fd == 6) H::launch<6,8,false>(k, s.rows, (cudaStream_t)s.stream);
        else H::launch<8,8,false>(k, s.rows, (cudaStream_t)s.stream);
    }
    return true;
}
void enter() { strata::kernels::trellis_prepare(); trellis780m::hc::ready.store(true, std::memory_order_release); }
const bool registered = [] {
    if (std::getenv("HCTRELLIS_BENCH_FILE")) {
        kb::variants().push_back({.name = "hctrellis", .hc = [](const kb::HcStep& s) { return run(s, false); }, .pack = pack, .enter = enter, .image = true});
        kb::variants().push_back({.name = "hctrellis_before", .hc = [](const kb::HcStep& s) { return run(s, true); }, .pack = pack, .enter = enter, .image = true});
    }
    return true;
}();
}
