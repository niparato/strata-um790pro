#include "strata/kernels/hc_780m.hpp"
#include "strata/quant/trellis.hpp"
#include "../../src/kernels/780m/shape.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace K = strata::kernels;
namespace Q = strata::quant::trellis;
namespace S = strata::kernels::shape780m;
constexpr int N=S::N, D=S::D, H=S::LR, B=N/32*36;
namespace strata::kernels { void gpu_stamp(unsigned long long*, int, void*) {} }
static void need(bool b, const char* s) { if (!b) { std::fprintf(stderr,"FAILED: %s\n",s); std::exit(1); } }
template<class T> T* dev(size_t n) { T* p; need(cudaMalloc((void**)&p,n*sizeof(T)) == cudaSuccess,"malloc"); return p; }
struct W {
    float *r=dev<float>(3*D), *bo=dev<float>(3*N), *norm=dev<float>(D), *shared=dev<float>(64), *lo=dev<float>(3*H+32), *mix=dev<float>(3*N), *scratch=dev<float>(3*D);
    uint16_t* inject=dev<uint16_t>(4*D); unsigned char* q=dev<unsigned char>(3*B);
    K::FusedGrArgs a{};
    W() { a.R_out=r; a.lo=lo; a.bo_prev=bo; a.inj_prev=shared; a.rs=shared+12; a.inject_out=shared+24; a.w_norm=norm; a.w_inject=inject; a.mixed=mix; a.q8_mixed=q; }
    void reset(cudaStream_t s, int pattern=0x3f) {
        need(cudaMemsetAsync(r,pattern,3*D*4,s)==cudaSuccess && cudaMemsetAsync(bo,pattern,3*N*4,s)==cudaSuccess && cudaMemsetAsync(norm,0x3f,D*4,s)==cudaSuccess && cudaMemsetAsync(shared,0,256,s)==cudaSuccess && cudaMemsetAsync(lo,0x5a,(3*H+32)*4,s)==cudaSuccess && cudaMemsetAsync(inject,0,4*D*2,s)==cudaSuccess && cudaMemsetAsync(scratch,0x5a,3*D*4,s)==cudaSuccess,"reset");
    }
};
int main() {
    auto nd=Q::matrix_bytes(D,H,6), nu=Q::matrix_bytes(H,D,8);
    auto d=dev<unsigned char>(nd), u=dev<unsigned char>(nu);
    need(cudaMemset(d,0x17,nd)==cudaSuccess && cudaMemset(u,0x17,nu)==cudaSuccess,"weights");
    K::HcTrellis m{d,u,H,6,8,0.001f,0.001f}; need(K::hc_trellis_takes(m),"takes");
    W a,b; cudaStream_t s,t; need(cudaStreamCreate(&s)==cudaSuccess && cudaStreamCreate(&t)==cudaSuccess,"streams");
    auto rejects=[&](const K::FusedGrArgs& x,int n,float* p,const K::HcTrellis& v) { try { K::hc_trellis_read(x,n,p,s,v); } catch(const std::invalid_argument&) { return true; } return false; };
    need(rejects(a.a,0,a.scratch,m) && rejects(a.a,9,a.scratch,m) && rejects(a.a,3,nullptr,m),"rows/null");
    auto bad=m; bad.fd=7; need(rejects(a.a,3,a.scratch,bad),"format"); bad=m; bad.hidden=63; need(rejects(a.a,3,a.scratch,bad),"hidden");
    auto x=a.a; x.inj_prev=nullptr; need(rejects(x,3,a.scratch,m),"inj_prev"); x=a.a; x.inject_out=nullptr; need(rejects(x,3,a.scratch,m),"inject_out");
    a.reset(s); K::hc_trellis_read(a.a,3,a.scratch,s,m); need(cudaStreamSynchronize(s)==cudaSuccess,"serial");
    std::vector<float> hidden(3*H+32); need(cudaMemcpy(hidden.data(),a.lo,hidden.size()*4,cudaMemcpyDeviceToHost)==cudaSuccess,"lo download");
    for (int i=0;i<3*H;++i) need(std::isfinite(hidden[i]) && hidden[i] != 0.0f,"lo output");
    for (int i=3*H;i<3*H+32;++i) { unsigned bits; std::memcpy(&bits,&hidden[i],4); need(bits==0x5a5a5a5a,"lo guard"); }
    std::vector<float> expected(3*N); need(cudaMemcpy(expected.data(),a.mix,expected.size()*4,cudaMemcpyDeviceToHost)==cudaSuccess,"reference");
    std::vector<float> cases[3];
    for (int p=0;p<3;++p) { a.reset(s,0x3d+p); K::hc_trellis_read(a.a,3,a.scratch,s,m); need(cudaStreamSynchronize(s)==cudaSuccess,"changing serial"); cases[p].resize(3*N); need(cudaMemcpy(cases[p].data(),a.mix,3*N*4,cudaMemcpyDeviceToHost)==cudaSuccess,"changing reference"); }
    need(std::memcmp(cases[0].data(),cases[1].data(),3*N*4)!=0 && std::memcmp(cases[1].data(),cases[2].data(),3*N*4)!=0,"distinct inputs produce distinct outputs");
    for(int i=0;i<40;++i) {
        a.reset(s,0x3d+i%3); b.reset(t,0x3d+(i+1)%3); K::hc_trellis_read(a.a,3,a.scratch,s,m); K::hc_trellis_read(b.a,3,b.scratch,t,m);
        need(cudaStreamSynchronize(s)==cudaSuccess && cudaStreamSynchronize(t)==cudaSuccess,"concurrent");
        std::vector<float> out(expected.size());
        need(cudaMemcpy(out.data(),a.mix,out.size()*4,cudaMemcpyDeviceToHost)==cudaSuccess && !std::memcmp(out.data(),cases[i%3].data(),out.size()*4),"stream A");
        need(cudaMemcpy(out.data(),b.mix,out.size()*4,cudaMemcpyDeviceToHost)==cudaSuccess && !std::memcmp(out.data(),cases[(i+1)%3].data(),out.size()*4),"stream B");
    }
    cudaGraph_t g; cudaGraphExec_t exec;
    need(cudaStreamBeginCapture(s,hipStreamCaptureModeGlobal)==cudaSuccess,"capture begin");
    K::hc_trellis_read(a.a,3,a.scratch,s,m);
    need(cudaStreamEndCapture(s,&g)==cudaSuccess && cudaGraphInstantiate(&exec,g,nullptr,nullptr,0)==cudaSuccess,"capture end");
    for(int i=0;i<5;++i) { a.reset(s,0x3d+i%3); need(cudaGraphLaunch(exec,s)==cudaSuccess && cudaStreamSynchronize(s)==cudaSuccess,"graph replay"); std::vector<float> out(expected.size()); need(cudaMemcpy(out.data(),a.mix,out.size()*4,cudaMemcpyDeviceToHost)==cudaSuccess && !std::memcmp(out.data(),cases[i%3].data(),out.size()*4),"graph result"); }
    std::puts("RESULT review: invalid inputs rejected; 40 concurrent streams and 5 captured replays with changing inputs match serial");
}
