// STRATA_780M_DENSE56: native_mmvq on a packed matrix against the host decoders of kbench (tools780m/kbench/ref.hpp), on random blocks,
// for 1 to 9 columns and row counts that do not fill a tile. Every column must be the bits of a single-column call, the launch over
// several matrices the bits of one call each, and nothing may be written behind the outputs.
#include "../../tools780m/kbench/ref.hpp"
#include "strata/kernels/dense56_780m.hpp"
#include "../../src/kernels/780m/shape.hpp"
#include <chrono>
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <random>

namespace K = strata::kernels;
namespace {

constexpr int COLS = 9, GUARD = 64;
int failures = 0;
void need(bool ok, const char* what) { if (!ok) { std::printf("FAILED: %s\n", what); std::exit(1); } }
void* dev(size_t bytes) { void* p = nullptr; need(cudaMalloc(&p, bytes) == cudaSuccess, "cudaMalloc"); return p; }

struct Mat {
    int type, n_in, n_out;
    std::vector<uint8_t> host;
    void* w;
    Mat(int t, int ni, int no, std::mt19937& rng) : type(t), n_in(ni), n_out(no), host(kb::row_bytes(t, ni) * no), w(dev(host.size())) {
        for (auto& b : host) b = (uint8_t) rng();
        const int bb = kb::block_bytes(t);
        for (size_t at = 0; at < host.size(); at += bb)   // finite block scales
            for (int o : {(t == 12 || t == 13) ? 0 : 208, (t == 12 || t == 13) ? 2 : 208}) {
                const uint16_t h = kb::to_half(std::ldexp(1.0f + (rng() & 1023) / 1024.0f, -10 + (int) (rng() % 5)) * (rng() & 1 ? 1 : -1));
                std::memcpy(&host[at + o], &h, 2);
            }
        need(cudaMemcpy(w, host.data(), host.size(), cudaMemcpyHostToDevice) == cudaSuccess, "upload");
        need(K::dense56_pack(t, w, ni, no), "dense56_pack (STRATA_780M_DENSE56=1 and a gfx1103 are needed)");
    }
    ~Mat() { K::dense56_unpack(w); (void) cudaFree(w); }
};

std::vector<float> fetch(const float* y, size_t n) {
    std::vector<float> h(n);
    need(cudaDeviceSynchronize() == cudaSuccess && cudaMemcpy(h.data(), y, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "fetch");
    return h;
}

}  // namespace

int main(int argc, char** argv) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess || !K::dense56_enabled()) { std::printf("skipped: no gfx1103 or STRATA_780M_DENSE56 is not 1\n"); return 77; }
    std::mt19937 rng(7);
    cudaStream_t cs;      // the stock kernels refuse the default stream
    need(cudaStreamCreate(&cs) == cudaSuccess, "cudaStreamCreate");
    if (argc > 1 && std::string(argv[1]) == "bench") {
        constexpr int N = K::shape780m::N, O = K::shape780m::C;
        std::vector<float> x(8 * N, 0.125f);
        auto* dx = (float*) dev(x.size() * 4);
        void* xq = dev(K::native_q8_1_bytes(N, 8));
        auto* y = (float*) dev((size_t) 8 * O * 4);
        need(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "upload");
        K::native_quantize_q8_1(dx, xq, N, 8, cs);
        for (int type : {12, 13, 14}) {
            Mat m(type, N, O, rng);
            const double bytes = kb::row_bytes(type, N) * (double) O;
            std::printf("type %d, %d -> %d: %.1f MB, %.3f ms at 82 GB/s\n", type, N, O, bytes / 1e6, bytes / 82e6);
            for (int rows = 1; rows <= 8; ++rows) {
                std::vector<double> ms;
                for (int rep = 0; rep < 10; ++rep) {
                    need(cudaStreamSynchronize(cs) == cudaSuccess, "sync");
                    const auto start = std::chrono::steady_clock::now();
                    need(K::dense56_mmvq(m.w, xq, y, N, O, rows, cs), "launch");
                    need(cudaStreamSynchronize(cs) == cudaSuccess && cudaGetLastError() == cudaSuccess, "run");
                    if (rep) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
                }
                std::sort(ms.begin(), ms.end());
                std::printf("%d rows: %.3f ms\n", rows, ms[ms.size() / 2]);
            }
        }
        cudaFree(dx); cudaFree(xq); cudaFree(y); cudaStreamDestroy(cs);
        return 0;
    }
    for (const int n_in : {512, K::shape780m::N, K::shape780m::ZV}) {
        std::vector<float> x((size_t) COLS * n_in);
        std::normal_distribution<float> nd;
        for (size_t i = 0; i < x.size(); ++i) x[i] = i / n_in == 1 ? (i & 1 ? -3.0f : 3.0f) : i / n_in == 2 ? 0.0f : nd(rng);
        auto* dx = (float*) dev(x.size() * 4);
        const size_t qb = K::native_q8_1_bytes(n_in, 1);
        void* xq = dev(qb * COLS);
        need(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "x");
        K::native_quantize_q8_1(dx, xq, n_in, COLS, cs);
        std::vector<uint8_t> hq(qb * COLS);
        need(cudaDeviceSynchronize() == cudaSuccess && cudaMemcpy(hq.data(), xq, hq.size(), cudaMemcpyDeviceToHost) == cudaSuccess, "xq");
        const kb::Act act(hq.data(), n_in, COLS);
        const Mat m[6] = {{12, n_in, 777, rng}, {12, n_in, 222, rng}, {13, n_in, 1000, rng}, {14, n_in, 333, rng}, {14, n_in, 64, rng}, {14, n_in, 1, rng}};
        std::vector<float> one[6];   // the single-column calls
        for (int i = 0; i < 6; ++i) {
            const size_t n = (size_t) COLS * m[i].n_out;
            auto* y = (float*) dev((n + GUARD) * 4);
            for (int c = 0; c < COLS; ++c) K::native_mmvq(m[i].type, m[i].w, (uint8_t*) xq + c * qb, y + (size_t) c * m[i].n_out, n_in, m[i].n_out, 1, cs);
            one[i] = fetch(y, n);
            double worst = 0;
            kb::Err e;
            std::vector<int8_t> q(n_in);
            std::vector<double> f(n_in / 16), mn(n_in / 16);
            for (int r = 0; r < m[i].n_out; ++r) {
                kb::decode_row(m[i].type, &m[i].host[r * kb::row_bytes(m[i].type, n_in)], n_in, q.data(), f.data(), mn.data());
                for (int c = 0; c < COLS; ++c) { double v, s; kb::dot_row(q.data(), f.data(), mn.data(), act, c, v, s); e.add(one[i][(size_t) c * m[i].n_out + r], v, s); }
            }
            worst = e.back;
            const bool ok = e.bad == 0 && worst < 2.4e-7;   // two roundings of a float, as a share of the summed magnitudes
            std::printf("%s %d -> %d: largest deviation %.1e of the terms, rms %.1e%s\n", m[i].type == 12 ? "Q4_K" : m[i].type == 13 ? "Q5_K" : "Q6_K", n_in, m[i].n_out, worst, e.rms(), ok ? "" : "  FAILED");
            failures += !ok;
            for (int nc = 2; nc <= COLS; ++nc) {
                need(cudaMemset(y, 0x5a, (n + GUARD) * 4) == cudaSuccess, "memset");
                K::native_mmvq(m[i].type, m[i].w, xq, y, n_in, m[i].n_out, nc, cs);
                const auto got = fetch(y, n + GUARD);
                const size_t k = (size_t) nc * m[i].n_out;
                bool same = std::memcmp(got.data(), one[i].data(), k * 4) == 0;
                for (size_t j = k; j < got.size(); ++j) same &= __builtin_bit_cast(uint32_t, got[j]) == 0x5a5a5a5au;
                if (!same) { std::printf("  %d columns are not the single-column bits, or something behind them was written  FAILED\n", nc); ++failures; }
            }
            (void) cudaFree(y);
        }
        for (int first : {0, 1, 2, 3})   // Q4+Q4, Q4+Q5, Q5+Q6+Q6, Q6+Q6+Q6
            for (int n : {2, 3}) {
                if (first <= 1 && n == 3) continue;
                for (int nc = 1; nc <= 8; ++nc) {
                    K::Dense56Out o[3];
                    for (int i = 0; i < n; ++i) o[i] = {m[first + i].w, (float*) dev((size_t) nc * m[first + i].n_out * 4), m[first + i].n_out};
                    need(K::dense56_mmvq_n(o, n, xq, n_in, nc, cs), "dense56_mmvq_n");
                    bool same = true;
                    for (int i = 0; i < n; ++i) {
                        const size_t k = (size_t) nc * o[i].n_out;
                        same &= std::memcmp(fetch(o[i].y, k).data(), one[first + i].data(), k * 4) == 0;
                        (void) cudaFree(o[i].y);
                    }
                    if (!same) { std::printf("  first=%d %d matrices in one launch, %d columns: other bits than one call each  FAILED\n", first, n, nc); ++failures; }
                }
            }
        // Also test Q5_K + Q4_K fusion (used by GDN attn_qkv=Q5_K + attn_gate=Q4_K)
        for (int nc = 1; nc <= 8; ++nc) {
            K::Dense56Out o[2] = {
                {m[2].w, (float*) dev((size_t) nc * m[2].n_out * 4), m[2].n_out},
                {m[0].w, (float*) dev((size_t) nc * m[0].n_out * 4), m[0].n_out},
            };
            need(K::dense56_mmvq_n(o, 2, xq, n_in, nc, cs), "dense56_mmvq_n Q5+Q4");
            bool same = std::memcmp(fetch(o[0].y, (size_t) nc * o[0].n_out).data(), one[2].data(), (size_t) nc * o[0].n_out * 4) == 0 &&
                        std::memcmp(fetch(o[1].y, (size_t) nc * o[1].n_out).data(), one[0].data(), (size_t) nc * o[1].n_out * 4) == 0;
            (void) cudaFree(o[0].y); (void) cudaFree(o[1].y);
            if (!same) { std::printf("  Q5+Q4 2 matrices in one launch, %d columns: other bits than one call each  FAILED\n", nc); ++failures; }
        }
        // Q8_0 parity check when STRATA_780M_DENSE8=1: compare dense56 Q8 against stock native_q8_0_mmvq (unpacked)
        if (const char* d8 = std::getenv("STRATA_780M_DENSE8"); d8 && d8[0] == '1') {
            const int no = 333;
            const size_t rb = (size_t) (n_in / 32) * 34;
            std::vector<uint8_t> h8(rb * no);
            for (auto& b : h8) b = (uint8_t) rng();
            for (size_t at = 0; at < h8.size(); at += 34) {
                const uint16_t h = kb::to_half(std::ldexp(1.0f + (rng() & 1023) / 1024.0f, -10 + (int) (rng() % 5)) * (rng() & 1 ? 1 : -1));
                std::memcpy(&h8[at], &h, 2);
            }
            void* w8 = dev(h8.size());
            need(cudaMemcpy(w8, h8.data(), h8.size(), cudaMemcpyHostToDevice) == cudaSuccess, "q8 upload");
            auto* y_ref = (float*) dev((size_t) COLS * no * 4);
            auto* y_got = (float*) dev((size_t) COLS * no * 4);
            K::native_mmvq(8, w8, xq, y_ref, n_in, no, COLS, cs);
            const auto ref8 = fetch(y_ref, (size_t) COLS * no);
            need(K::dense56_pack(8, w8, n_in, no), "dense56_pack Q8");
            K::native_mmvq(8, w8, xq, y_got, n_in, no, COLS, cs);
            const auto got8 = fetch(y_got, (size_t) COLS * no);
            double maxd = 0, maxr = 0;
            for (size_t k = 0; k < ref8.size(); ++k) {
                const double d = std::fabs((double) got8[k] - (double) ref8[k]);
                if (d > maxd) maxd = d;
                if (std::fabs((double) ref8[k]) > maxr) maxr = std::fabs((double) ref8[k]);
            }
            const bool ok8 = maxd < 1e-4 * std::max(1.0, maxr);
            std::printf("Q8_0 %d -> %d: max_diff %.3e (max_ref %.3e)%s\n", n_in, no, maxd, maxr, ok8 ? "" : "  FAILED");
            failures += !ok8;
            // Also test back-to-back HIP graph overwrite of xq (tests RDNA3 K$ scalar cache coherency!)
            auto* dx2 = (float*) dev((size_t) 3 * n_in * 4);
            std::vector<float> x2((size_t) 3 * n_in);
            for (auto& v : x2) v = nd(rng);
            need(cudaMemcpy(dx2, x2.data(), x2.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "x2");
            auto* y_g1 = (float*) dev((size_t) 3 * no * 4);
            auto* y_g2 = (float*) dev((size_t) 3 * no * 4);
            // Reference outside graph
            K::native_quantize_q8_1(dx2, xq, n_in, 3, cs);
            K::native_mmvq(8, w8, xq, y_ref, n_in, no, 3, cs);
            const auto ref_x2 = fetch(y_ref, (size_t) 3 * no);
            // Capture graph: quantize(dx)->mmvq(y_g1)->quantize(dx2)->mmvq(y_g2) on SAME xq buffer!
            cudaGraph_t gr; cudaGraphExec_t exec;
            need(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal) == cudaSuccess, "begin capture");
            K::native_quantize_q8_1(dx, xq, n_in, 3, cs);
            K::native_mmvq(8, w8, xq, y_g1, n_in, no, 3, cs);
            K::native_quantize_q8_1(dx2, xq, n_in, 3, cs);
            K::native_mmvq(8, w8, xq, y_g2, n_in, no, 3, cs);
            need(cudaStreamEndCapture(cs, &gr) == cudaSuccess, "end capture");
            need(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0) == cudaSuccess, "instantiate");
            need(cudaGraphLaunch(exec, cs) == cudaSuccess && cudaGraphLaunch(exec, cs) == cudaSuccess, "graph launch");
            const auto got_g2 = fetch(y_g2, (size_t) 3 * no);
            double maxdg = 0;
            for (size_t k = 0; k < ref_x2.size(); ++k) maxdg = std::max(maxdg, std::fabs((double) got_g2[k] - (double) ref_x2[k]));
            const bool okg = maxdg == 0.0;
            std::printf("Q8_0 %d -> %d HIP graph K$ coherency: max_diff %.3e%s\n", n_in, no, maxdg, okg ? "" : "  FAILED");
            failures += !okg;
            cudaGraphExecDestroy(exec); cudaGraphDestroy(gr);
            K::dense56_unpack(w8);
            cudaFree(w8); cudaFree(y_ref); cudaFree(y_got); cudaFree(dx2); cudaFree(y_g1); cudaFree(y_g2);
        }
        (void) cudaFree(dx);
        (void) cudaFree(xq);
    }
    std::printf(failures ? "%d FAILURES\n" : "dense56_parity: ok\n", failures);
    return failures != 0;
}
