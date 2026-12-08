#include "strata/kernels/gdn_780m.hpp"
#include "../../src/kernels/780m/shape.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;
namespace {
void check(cudaError_t e) { if (e != cudaSuccess) { std::fprintf(stderr, "GPU: %s\n", cudaGetErrorString(e)); std::exit(1); } }
template<class T> struct Buffer {
    T* p = nullptr;
    size_t n;
    explicit Buffer(size_t n_) : n(n_) { check(cudaMalloc((void**) &p, n * sizeof(T))); }
    ~Buffer() { check(cudaFree(p)); }
    void put(const std::vector<T>& v) { check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get() const { std::vector<T> v(n); check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};
struct Bank {
    Buffer<float> k, d, g;
    Bank(int hk, int hv) : k(32 * hk * 128), d(32 * hv * 128), g(32 * hv) {}
    K::Gdn780mBank arg() { return {k.p, d.p, g.p}; }
};

int bench() {
    constexpr int hk=K::shape780m::HK, hv=K::shape780m::HV, C=K::shape780m::C, V=hv*128, N=128*V, L=K::shape780m::G.n_gdn_layers();
    Buffer<float> states((size_t)L*N), h(8*C), gate(8*hv), beta(8*hv), z(8*V), gamma(128), y(8*V);
    Buffer<unsigned char> q(8*V/32*36);
    Buffer<int32_t> keep(1);
    Buffer<K::Gdn780mControl> ctl(1);
    Bank b0(hk,hv), b1(hk,hv);
    check(cudaMemset(states.p,0,(size_t)L*N*sizeof(float)));
    check(cudaMemset(h.p,0,8*C*sizeof(float)));
    check(cudaMemset(gate.p,0,8*hv*sizeof(float)));
    check(cudaMemset(beta.p,0,8*hv*sizeof(float)));
    check(cudaMemset(z.p,0,8*V*sizeof(float)));
    check(cudaMemset(gamma.p,0,128*sizeof(float)));
    check(cudaMemset(b0.k.p,0,b0.k.n*sizeof(float)));
    check(cudaMemset(b0.d.p,0,b0.d.n*sizeof(float)));
    check(cudaMemset(b0.g.p,0,b0.g.n*sizeof(float)));
    check(cudaMemset(b1.k.p,0,b1.k.n*sizeof(float)));
    check(cudaMemset(b1.d.p,0,b1.d.n*sizeof(float)));
    check(cudaMemset(b1.g.p,0,b1.g.n*sizeof(float)));
    std::printf("%d layers, %.1f MB state read: %.3f ms at 82 GB/s (commit/merge also write state)\n", L, (double)L*N*4/1e6, (double)L*N*4/82e6);
    cudaEvent_t start, end; check(cudaEventCreate(&start)); check(cudaEventCreate(&end));
    for (int T : {1,2,3,4,8}) {
        keep.put({T});
        std::vector<float> times[5];
        for (int repeat=0; repeat<6; ++repeat) {
            for (int mode=0; mode<5; ++mode) {
                ctl.put({{8, mode==3, 0}});
                check(cudaEventRecord(start));
                for (int l=0; l<L; ++l) {
                    float* s = states.p+(size_t)l*N;
                    if (mode==0) K::gdn_step_norm_multi(s,h.p,C,gate.p,beta.p,z.p,gamma.p,1e-5f,y.p,hk,hv,T,nullptr,nullptr,0,q.p);
                    if (mode==1) K::gdn_step_norm_multi(s,h.p,C,gate.p,beta.p,z.p,gamma.p,1e-5f,y.p,hk,hv,T,keep.p,nullptr,T,nullptr);
                    if (mode==2 || mode==3) K::gdn_780m_window(s,h.p,C,gate.p,beta.p,z.p,gamma.p,1e-5f,y.p,q.p,hk,hv,T,ctl.p,b0.arg(),b1.arg(),nullptr);
                    if (mode==4) K::gdn_780m_settle(s,hk,hv,ctl.p,b0.arg(),b1.arg(),nullptr);
                }
                check(cudaEventRecord(end)); check(cudaEventSynchronize(end));
                float ms; check(cudaEventElapsedTime(&ms,start,end));
                if (repeat) times[mode].push_back(ms);
            }
        }
        std::printf("T=%d", T);
        const char* names[] = {"old", "commit", "window", "merge", "settle"};
        for (int mode=0; mode<5; ++mode) {
            std::sort(times[mode].begin(),times[mode].end());
            const float ms=times[mode][2], gbps=(float)((double)L*N*4 / (ms*1e6));
            std::printf(" %s=%.3fms(%.1fGB/s read)", names[mode],ms,gbps);
        }
        std::printf("\n");
    }
    check(cudaEventDestroy(start)); check(cudaEventDestroy(end)); return 0;
}
}
int main(int argc, char** argv) {
    setenv("STRATA_GDN_SPLIT", "1", 1);
    if (argc == 2 && std::string(argv[1]) == "--bench") return bench();
    constexpr int hk = K::shape780m::HK, hv = K::shape780m::HV, C = K::shape780m::C, N = 128 * hv * 128, V = hv * 128;
    std::mt19937 rng(12345);
    std::normal_distribution<float> normal;
    Buffer<float> old(N), state(N), h(8*C), gate(8*hv), beta(8*hv), z(8*V), gamma(128), y0(8*V), y1(8*V);
    Buffer<unsigned char> q0(8*V/32*36), q1(8*V/32*36), qref(8*V/32*36);
    Buffer<int32_t> keep(1);
    Buffer<K::Gdn780mControl> ctl(1);
    Bank b0(hk,hv), b1(hk,hv);
    std::vector<float> init(N), hg(128, 1.0f);
    for (auto& x : init) x = normal(rng) * 0.01f;
    old.put(init); state.put(init); gamma.put(hg);
    cudaStream_t quant_stream; check(cudaStreamCreate(&quant_stream));
    int pending = 0, bank = 0;
    float worst_y = 0, worst_s = 0;
    for (int w = 0; w < 48; ++w) {
        const int T = w < 8 ? w + 1 : 1 + rng()%8, accepted = rng()%(T+1), merge = pending + T > 32;
        std::vector<float> hh(T*C), gg(T*hv), bb(T*hv), zz(T*V);
        for (int t=0; t<T; ++t) {
            for (int i=0; i<2*hk*128; ++i) hh[t*C+i] = normal(rng) * 0.088f;
            for (int i=2*hk*128; i<C; ++i) hh[t*C+i] = normal(rng) * 0.1f;
        }
        for (auto& x : gg) x = -0.05f;
        for (auto& x : bb) x = 0.5f;
        for (size_t i=0; i<zz.size(); ++i) zz[i] = i % 17 == 0 ? 0.0f : i % 17 == 1 ? 10.0f : normal(rng);
        h.put(hh); gate.put(gg); beta.put(bb); z.put(zz);
        ctl.put({{pending, merge, bank}});
        K::gdn_step_norm_multi(old.p,h.p,C,gate.p,beta.p,z.p,gamma.p,1e-5f,y0.p,hk,hv,T,nullptr,nullptr,0,q0.p);
        K::gdn_780m_window(state.p,h.p,C,gate.p,beta.p,z.p,gamma.p,1e-5f,y1.p,q1.p,hk,hv,T,ctl.p,b0.arg(),b1.arg(),nullptr);
        check(cudaDeviceSynchronize());
        K::native_quantize_q8_1(y1.p, qref.p, V, T, quant_stream);
        check(cudaStreamSynchronize(quant_stream));
        auto qgot=q1.get(), qwant=qref.get();
        if (!std::equal(qgot.begin(), qgot.begin() + T*V/32*36, qwant.begin())) {
            std::fprintf(stderr, "q8 differs from quantization of the new output at window %d\n", w);
            return 1;
        }
        auto a=y0.get(), b=y1.get();
        for (int i=0; i<T*V; ++i) worst_y = std::max(worst_y, std::abs(a[i]-b[i]));
        keep.put({accepted});
        K::gdn_step_norm_multi(old.p,h.p,C,gate.p,beta.p,z.p,gamma.p,1e-5f,y0.p,hk,hv,T,keep.p,nullptr,T,nullptr);
        if (merge) { bank ^= 1; pending = 0; }
        pending += accepted;
        if (w == 23 || w == 47) {
            ctl.put({{pending, 0, bank}});
            K::gdn_780m_settle(state.p,hk,hv,ctl.p,b0.arg(),b1.arg(),nullptr);
            check(cudaDeviceSynchronize());
            a=old.get(); b=state.get();
            for (int i=0; i<N; ++i) worst_s = std::max(worst_s, std::abs(a[i]-b[i]));
            pending = 0;
        }
    }
    check(cudaStreamDestroy(quant_stream));
    std::printf("48 windows: worst output %.8g, settled state %.8g\n", worst_y, worst_s);
    if (worst_y > 1e-4f || worst_s > 1e-5f) return 1;

    // Strict bit-exact T-invariance test: 96 tokens run as T=1 vs mixed T=1..3 (capped at 32-token merge boundary)
    // must produce bitwise identical y, q8_1, and settled state at every token.
    {
        constexpr int NT = 96;
        std::vector<float> hh(NT * C), gg(NT * hv), bb(NT * hv), zz(NT * V);
        for (int t = 0; t < NT; ++t) {
            for (int i = 0; i < 2 * hk * 128; ++i) hh[t * C + i] = normal(rng) * 0.088f;
            for (int i = 2 * hk * 128; i < C; ++i) hh[t * C + i] = normal(rng) * 0.1f;
        }
        for (auto& x : gg) x = -0.05f - 0.02f * std::abs(normal(rng));
        for (auto& x : bb) x = 0.5f;
        for (size_t i = 0; i < zz.size(); ++i) zz[i] = normal(rng);

        auto run_seq = [&](bool multi, std::vector<float>& out_y, std::vector<unsigned char>& out_q, std::vector<float>& out_s) {
            state.put(init);
            int pend = 0, bnk = 0, pos = 0;
            out_y.assign(NT * V, 0.0f);
            out_q.assign(NT * V / 32 * 36, 0);
            while (pos < NT) {
                int T = multi ? (1 + (pos % 3)) : 1;
                if (pos + T > NT) T = NT - pos;
                if (pend > 0 && pend < 32 && pend + T > 32) T = 32 - pend;
                const int mrg = pend >= 32 || pend + T > 32;
                std::vector<float> hsub(hh.begin() + pos * C, hh.begin() + (pos + T) * C);
                std::vector<float> gsub(gg.begin() + pos * hv, gg.begin() + (pos + T) * hv);
                std::vector<float> bsub(bb.begin() + pos * hv, bb.begin() + (pos + T) * hv);
                std::vector<float> zsub(zz.begin() + pos * V, zz.begin() + (pos + T) * V);
                h.put(hsub); gate.put(gsub); beta.put(bsub); z.put(zsub);
                ctl.put({{pend, mrg, bnk}});
                K::gdn_780m_window(state.p, h.p, C, gate.p, beta.p, z.p, gamma.p, 1e-5f, y1.p, q1.p, hk, hv, T, ctl.p, b0.arg(), b1.arg(), nullptr);
                check(cudaDeviceSynchronize());
                auto gy = y1.get();
                auto gq = q1.get();
                std::copy(gy.begin(), gy.begin() + T * V, out_y.begin() + pos * V);
                std::copy(gq.begin(), gq.begin() + T * V / 32 * 36, out_q.begin() + pos * V / 32 * 36);
                if (mrg) { bnk ^= 1; pend = 0; }
                pend += T;
                pos += T;
            }
            if (pend > 0) {
                ctl.put({{pend, 0, bnk}});
                K::gdn_780m_settle(state.p, hk, hv, ctl.p, b0.arg(), b1.arg(), nullptr);
                check(cudaDeviceSynchronize());
            }
            out_s = state.get();
        };
        std::vector<float> y_t1, y_tm, s_t1, s_tm;
        std::vector<unsigned char> q_t1, q_tm;
        run_seq(false, y_t1, q_t1, s_t1);
        run_seq(true,  y_tm, q_tm, s_tm);
        float max_dy = 0.0f, max_ds = 0.0f;
        for (size_t i = 0; i < y_t1.size(); ++i) max_dy = std::max(max_dy, std::abs(y_t1[i] - y_tm[i]));
        for (size_t i = 0; i < s_t1.size(); ++i) max_ds = std::max(max_ds, std::abs(s_t1[i] - s_tm[i]));
        const bool bit_y = (y_t1 == y_tm), bit_q = (q_t1 == q_tm), bit_s = (s_t1 == s_tm);
        std::printf("T-invariance (64 tokens, T=1 vs T=1..3): max_dy=%.8g max_ds=%.8g bit_exact=(y:%d q:%d s:%d)\n",
                    max_dy, max_ds, (int) bit_y, (int) bit_q, (int) bit_s);
        if (!bit_y || !bit_q || !bit_s) return 1;
    }
    return 0;
}
