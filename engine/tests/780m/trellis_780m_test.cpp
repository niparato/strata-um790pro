#include "strata/kernels/trellis_780m.hpp"
#include "../../src/kernels/780m/shape.hpp"
#include <set>
#include "strata/quant/trellis.hpp"
#include "../../tools780m/kbench/ref.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;
namespace T = strata::quant::trellis;
void check(bool ok, const char* what) { if (!ok) { std::printf("FAILED: %s\n", what); std::exit(1); } }
struct Buffer {
    uint8_t* raw; size_t size;
    explicit Buffer(size_t n) : size(n) { check(cudaMalloc((void**)&raw, n + 128) == cudaSuccess, "malloc"); check(cudaMemset(raw, 0x5a, n + 128) == cudaSuccess, "guard init"); }
    ~Buffer() { cudaFree(raw); }
    void* data() { return raw + 64; }
    void put(const void* p) { check(cudaMemcpy(data(), p, size, cudaMemcpyHostToDevice) == cudaSuccess, "upload"); }
    void get(void* p) { check(cudaMemcpy(p, data(), size, cudaMemcpyDeviceToHost) == cudaSuccess, "download"); }
    void guard() { uint8_t b[64]; for (size_t at : {size_t(0), size + 64}) { check(cudaMemcpy(b, raw + at, 64, cudaMemcpyDeviceToHost) == cudaSuccess, "guard copy"); for (uint8_t c : b) check(c == 0x5a, "guard overwritten"); } }
};
int main() {
    std::mt19937 rng(7123);
    double worst = 0;
    namespace S = K::shape780m;
    for (int n : std::set<int>{S::LR, S::FF, S::N, S::D, S::C, S::ZV, 320, 640, 1152, 2304, 2560, 3072, 4096, 7680, 10240}) for (int s : {3, 4, 5, 6, 7, 8, 25, 26, 27, 28}) {
        if (s > 8 && n % 128) continue;
        constexpr int rows = 33, Rmax = 8;
        std::vector<uint8_t> packed(T::matrix_bytes(n, rows, s));
        for (auto& b : packed) b = (uint8_t)rng();
        const size_t nc = T::chunks_per_row(n), nw = nc * T::chunk_dwords(s);
        // Force the extreme codes and an all-ones stream in rows 0 and 1.
        std::vector<uint8_t> src(rows * nc), c0;
        std::vector<uint32_t> b0;
        for (int r : {0, 1}) {
            T::read_row(packed.data(), n, rows, s, r, c0, b0);
            std::fill(c0.begin(), c0.end(), r ? 255 : 0);
            if (r) std::fill(b0.begin(), b0.end(), ~0u);
            T::write_row(packed.data(), n, rows, s, r, c0.data(), b0.data());
        }
        Buffer w(packed.size()), x((size_t)Rmax*n/32*36), y((size_t)Rmax*rows*4);
        w.put(packed.data());
        std::vector<uint8_t> q((size_t)Rmax*n/32*36);
        std::vector<float> got(Rmax*rows);
        std::vector<int8_t> weights((size_t)rows*n);
        for (int r=0; r<rows; ++r) {
            T::read_row(packed.data(), n, rows, s, r, c0, b0);
            check(c0.size() == nc && b0.size() == nw, "row");
            std::copy(c0.begin(), c0.end(), src.begin() + r * nc);
            T::decode_row_i8(b0.data(), n, s, weights.data()+(size_t)r*n);
        }
        for (int kind=0; kind<5; ++kind) {
            for (int c=0; c<Rmax; ++c) for (int b=0; b<n/32; ++b) {
                uint8_t* p = q.data()+((size_t)c*(n/32)+b)*36;
                uint16_t scale = kb::to_half(kind == 1 && b == 0 ? 100.0f : 0.0078125f); std::memcpy(p,&scale,2); p[2]=p[3]=0;
                for (int j=0; j<32; ++j) p[4+j] = (uint8_t)(int8_t)(kind==0 ? (int)(rng()%255)-127 : kind==1 ? (b==0 && j==0 ? 127 : 0) : kind==2 ? (j&1 ? -127 : 127) : kind==3 ? 0 : -127);
            }
            x.put(q.data());
            K::TrellisMatrix mat{w.data(), (float*)y.data(), rows, s, 0.001f};
            for (int R=1; R<=8; ++R) {
                check(cudaMemset(y.data(),0x5a,y.size)==cudaSuccess,"poison");
                check(K::trellis_mmvq(&mat,1,x.data(),n,R,nullptr),"launch");
                check(cudaDeviceSynchronize()==cudaSuccess,"kernel"); y.get(got.data());
                for (int c=0; c<R; ++c) for (int r=0; r<rows; ++r) {
                    double ref=0, magnitude=0;
                    for (int b=0; b<n/32; ++b) {
                        const uint8_t* p=q.data()+((size_t)c*(n/32)+b)*36;
                        int dot=0; for(int j=0;j<32;++j) dot += (int)weights[(size_t)r*n+b*32+j]*(int)(int8_t)p[4+j];
                        double v=dot*kb::half_at(p)*(double)mat.base*std::exp2((double)src[(size_t)r*nc+b/4]/32.0);
                        ref+=v; magnitude+=std::abs(v);
                    }
                    double err=std::abs(got[(size_t)c*rows+r]-ref)/(magnitude ? magnitude : 1);
                    worst=std::max(worst,err);
                    if (!std::isfinite(got[(size_t)c*rows+r]) || err>=2.4e-7) { std::printf("FAILED n=%d s=%d kind=%d R=%d row=%d err=%.9g\n",n,s,kind,R,r,err); return 1; }
                }
                if (kind == 0) {                       // the drafter's form of the same activations gives the same bits
                    std::vector<int8_t> pq((size_t)R*n); std::vector<float> pd((size_t)R*n/32), other(got.size());
                    for (int c=0;c<R;++c) for (int b=0;b<n/32;++b) {
                        const uint8_t* p=q.data()+((size_t)c*(n/32)+b)*36;
                        std::memcpy(&pq[(size_t)c*n+b*32],p+4,32); pd[(size_t)c*(n/32)+b]=(float)kb::half_at(p);
                    }
                    Buffer bq(pq.size()), bd(pd.size()*4);
                    bq.put(pq.data()); bd.put(pd.data());
                    check(cudaMemset(y.data(),0x5a,y.size)==cudaSuccess,"poison");
                    check(K::trellis_mmvq(&mat,1,bq.data(),n,R,nullptr,(const float*)bd.data()) && cudaDeviceSynchronize()==cudaSuccess,"planar launch");
                    y.get(other.data());
                    check(std::memcmp(other.data(),got.data(),got.size()*4)==0,"the drafter's form of the activations gives other bits");
                }
                for (size_t i=(size_t)R*rows;i<got.size();++i) check(__builtin_bit_cast(uint32_t,got[i])==0x5a5a5a5a,"output tail");
                y.guard(); x.guard(); w.guard();
            }
        }
        std::printf("n=%d s=%d worst=%.3g\n",n,s,worst); std::fflush(stdout);
    }
    std::printf("trellis test ok; worst %.3g\n",worst);
}
