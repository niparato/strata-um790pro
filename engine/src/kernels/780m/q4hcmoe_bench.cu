// Component and fusion bench, with the original front test's weights and input helpers.
#include "hc_moe_front.hpp"
#include "shape.hpp"
#define main front_test_main
#include "../../../tests/780m/moe_front_test.cpp"
#undef main
namespace H = strata::kernels::shape780m;
namespace strata::kernels { bool hc_trellis_takes(const HcTrellis&); void hc_trellis_read(const FusedGrArgs&,int,float*,void*,const HcTrellis&); }
namespace strata::kernels { void gpu_stamp(unsigned long long*, int, void*) {} }

#ifdef Q4_COMPARE
namespace strata::kernels {
decltype(hc_trellis_takes) hc_trellis_takes_before;
decltype(hc_trellis_read) hc_trellis_read_before;
decltype(moe_front_780m_prepare) moe_front_780m_prepare_before;
decltype(moe_front_780m) moe_front_780m_before;
decltype(hc_moe_front_780m) hc_moe_front_780m_before;
}
constexpr int KINDS = 6;
#else
constexpr int KINDS = 3;
#endif
struct HcRows {
    int rows;
    std::vector<float> initial, original_bo;
    float *r, *bo, *inj, *norm, *rs, *lo, *out, *mixed, *scratch;
    uint8_t* q;
    unsigned* sync;
    uint16_t* inject;
    HcRows(std::mt19937& rng, int n) : rows(n) {
        auto x = activations(rng,n);
        initial.resize((size_t)n*H::D);
        for (int t=0;t<n;++t) for (int c=0;c<4;++c) for (int i=0;i<N;++i)
            initial[t*H::D+c*N+i] = x.x[t*N+i] * (0.5f+0.3f*c);
        original_bo=x.x;
        r=device<float>(initial.size()+32);
        bo=device<float>(x.x.size(),x.x.data());
        std::vector<float> hn(H::D,1), hi(n*4,0.1f);
        norm=device<float>(hn.size(),hn.data()); inj=device<float>(hi.size(),hi.data());
        std::vector<uint16_t> wi(4*H::D,bf16(0.001f)); inject=device<uint16_t>(wi.size(),wi.data());
        rs=device<float>(n*4+32); lo=device<float>(n*H::LR+32); out=device<float>(n*4+32);
        mixed=device<float>(n*N+32); q=device<uint8_t>(n*N/32*36+128);
        scratch=device<float>(n*H::D+1024);
        sync=device<unsigned>(2);
        need(cudaMemset(sync,0,2*sizeof(unsigned))==cudaSuccess,"clear front sync");
    }
    void adversarial(int kind) {
        auto b=original_bo;
        for(size_t i=0;i<initial.size();++i) {
            const int t=i/H::D,c=i/N%4,j=i%N;
            initial[i]=kind==0?original_bo[t*N+j]*(0.5f+0.3f*c):kind==1?3.0f:kind==2?(j&1?-3.0f:3.0f):kind==3?0.0f:127*std::exp2(-27.0f+(j/32)%15)*(j%32==0?1.0f:std::tanh(original_bo[t*N+j]));
        }
        if(kind) std::fill(b.begin(),b.end(),0);
        need(cudaMemcpy(bo,b.data(),b.size()*4,cudaMemcpyHostToDevice)==cudaSuccess,"adversarial bo");
    }
    K::FusedGrArgs args() const {
        K::FusedGrArgs a{};
        a.R=a.R_out=r; a.bo_prev=bo; a.inj_prev=inj; a.w_norm=norm; a.w_inject=inject;
        a.rs=rs; a.lo=lo; a.inject_out=out; a.mixed=mixed; a.q8_mixed=q; a.eps=1e-6f;
        return a;
    }
    void reset(cudaStream_t st) const { need(cudaMemcpyAsync(r,initial.data(),initial.size()*4,cudaMemcpyHostToDevice,st)==cudaSuccess,"reset"); }
    void free() { for(void* p : {(void*)r,(void*)bo,(void*)inj,(void*)norm,(void*)rs,(void*)lo,(void*)out,(void*)mixed,(void*)scratch,(void*)q,(void*)inject,(void*)sync}) need(cudaFree(p)==cudaSuccess,"free HC"); }
};
struct HC { uint8_t *d,*u; K::HcTrellis m; };
static HC matrix(std::mt19937& rng,int f) {
    HC h{};
    const int fd=f,fu=f+1;
    for(int i=0;i<2;++i) {
        int n=i?H::LR:H::D, m=i?H::D:H::LR,fmt=i?fu:fd;
        std::vector<uint8_t> w(T::matrix_bytes(n,m,fmt));
        for(auto& v:w) v=(uint8_t)rng();
        for(size_t j=0;j<(size_t)m*T::chunks_per_row(n);++j) w[j]&=63;
        (i?h.u:h.d)=device<uint8_t>(w.size(),w.data());
    }
    h.m={h.d,h.u,H::LR,fd,fu,2e-5f,4e-3f};
    return h;
}
static void run(int kind,int rows,const HcRows& x,const HC& h,const Layer& l,const K::MoeFront780& b,cudaStream_t st) {
#ifdef Q4_COMPARE
    if(kind>=3) {
        if(kind==4 && K::hc_moe_front_780m_before(x.args(),rows,x.scratch,h.m,b,l.drouter,l.key[0],l.key[1],l.key[2],st)) return;
        if(kind!=5) K::hc_trellis_read_before(x.args(),rows,x.scratch,st,h.m);
        K::moe_front_780m_before(rows,b,l.drouter,l.key[0],l.key[1],l.key[2],x.sync,st);
        return;
    }
#endif
    if(kind==1 && K::hc_moe_front_780m(x.args(),rows,x.scratch,h.m,b,l.drouter,l.key[0],l.key[1],l.key[2],st)) return;
    if(kind!=2) K::hc_trellis_read(x.args(),rows,x.scratch,st,h.m);
    K::moe_front_780m(rows,b,l.drouter,l.key[0],l.key[1],l.key[2],x.sync,st);
}
static void snapshot(std::vector<uint8_t>& all,const void* p,size_t bytes,size_t guard=128) {
    size_t at=all.size(); all.resize(at+bytes+guard);
    need(cudaMemcpy(all.data()+at,p,bytes+guard,cudaMemcpyDeviceToHost)==cudaSuccess,"snapshot");
    for(size_t i=at+bytes;i<all.size();++i) need(all[i]==0x5a,"output guard");
}
static int experiment(int f,const char* path) {
    std::mt19937 rng(43);
    std::vector<Layer> layers; std::vector<HC> hc;
    for(int l=0;l<S::G.n_layers;++l) { layers.push_back(random_layer(rng,f)); hc.push_back(matrix(rng,f)); }
    load(layers,f,path);
    for (const auto& h : hc) need(K::hc_trellis_takes(h.m),"HC prepare");
#ifdef Q4_COMPARE
    for (const auto& h : hc) need(K::hc_trellis_takes_before(h.m),"before HC prepare");
    for (const auto& l : layers) need(K::moe_front_780m_prepare_before(l.drouter,l.key[0],l.key[1],l.key[2]),"before prepare");
#endif
    std::vector<int32_t> resident(NE); std::iota(resident.begin(),resident.end(),0);
    auto* res=device<int32_t>(NE,resident.data());
    const long long capx=8*TOP, po=((4+(capx+1)+2*capx)+1)&~1ll;
    auto *logits=device<float>(8*NE+32), *weights=device<float>(8*TOP+32), *gate=device<float>(8+32), *shared=device<float>(8*N+32);
    auto* ids=device<int32_t>(8*TOP+32); auto* hidden=device<uint8_t>(8*(FF/32*36)+128);
    const size_t plan_words=po+5*capx+9;
    auto* plan=device<int32_t>(plan_words);
    cudaStream_t st; need(cudaStreamCreate(&st)==cudaSuccess,"stream");
    const size_t front_bytes=(router_trellis ? T::matrix_bytes(N,NE,8) : (size_t)NE*N/32*34)+3*T::matrix_bytes(N,FF,f)+N*2;
    const size_t hc_bytes=T::matrix_bytes(H::D,H::LR,f)+T::matrix_bytes(H::LR,H::D,f+1);
    for(int rows=1;rows<=8;++rows) {
        HcRows x(rng,rows);
        K::MoeFront780 b{x.mixed,x.q,layers[0].drow,res,(const uint8_t*)0x1000000,nullptr,8192,
                        logits,weights,gate,ids,hidden,shared,plan,capx,nullptr,nullptr};
        std::vector<uint8_t> reference;
        for(int input=0;input<5;++input) for(int kind=0;kind<2;++kind) {
            x.adversarial(input);
            x.reset(st);
            for(auto [p,bytes]:std::initializer_list<std::pair<void*,size_t>>{
                {x.r+x.initial.size(),128},{x.rs,(size_t)(rows*4+32)*4},{x.lo,(size_t)(rows*H::LR+32)*4},
                {x.out,(size_t)(rows*4+32)*4},{x.mixed,(size_t)(rows*N+32)*4},{x.q,(size_t)rows*N/32*36+128},
                {logits,(8*NE+32)*4},{weights,(8*TOP+32)*4},{gate,(8+32)*4},{ids,(8*TOP+32)*4},
                {hidden,8*FF/32*36+128},{shared,(8*N+32)*4},{plan,plan_words*4}})
                need(cudaMemset(p,0x5a,bytes)==cudaSuccess,"output fill");
            run(kind,rows,x,hc[0],layers[0],b,st);
            need(cudaStreamSynchronize(st)==cudaSuccess && cudaGetLastError()==cudaSuccess,"fusion correctness");
            std::vector<uint8_t> got;
            snapshot(got,x.r,(size_t)rows*H::D*4); snapshot(got,x.rs,rows*4*4); snapshot(got,x.lo,rows*H::LR*4);
            snapshot(got,x.out,rows*4*4); snapshot(got,x.mixed,rows*N*4); snapshot(got,x.q,rows*N/32*36);
            snapshot(got,logits,rows*NE*4); snapshot(got,weights,rows*TOP*4); snapshot(got,gate,rows*4);
            snapshot(got,ids,rows*TOP*4); snapshot(got,hidden,rows*FF/32*36); snapshot(got,shared,rows*N*4); snapshot(got,plan,(plan_words-8)*4,32);
            if(kind==0) reference=got;
            else {
                if (got != reference) {
                    const size_t at = std::mismatch(got.begin(), got.end(), reference.begin()).first - got.begin();
                    std::printf("Mismatch rows=%d input=%d byte=%zu expected=%02x got=%02x\n", rows, input, at, reference[at], got[at]);
                    if (at + 4 <= got.size()) {
                        float a, b;
                        std::memcpy(&a, reference.data() + at / 4 * 4, 4);
                        std::memcpy(&b, got.data() + at / 4 * 4, 4);
                        std::printf("Aligned floats: reference=%.9g selected=%.9g\n", a, b);
                    }
                }
                need(got==reference,"fusion differs from HC16 + front");
            }
        }
        x.adversarial(0);
        std::printf("CHECK selected set %c rows %d: all HC/front outputs and guards bit-identical on 5 inputs (%s)\n",f==6?'b':'c',rows,rows==1?"fused":"ordinary split fallback");
        cudaGraph_t graphs[KINDS]; cudaGraphExec_t exec[KINDS];
        for(int kind=0;kind<KINDS;++kind) {
            need(cudaStreamBeginCapture(st,hipStreamCaptureModeGlobal)==cudaSuccess,"capture");
            for(size_t l=0;l<layers.size();++l) { b.gate_inp=layers[l].drow; run(kind,rows,x,hc[l],layers[l],b,st); }
            need(cudaStreamEndCapture(st,&graphs[kind])==cudaSuccess && cudaGraphInstantiate(&exec[kind],graphs[kind],nullptr,nullptr,0)==cudaSuccess,"graph");
        }
        cudaEvent_t start,end; need(cudaEventCreate(&start)==cudaSuccess && cudaEventCreate(&end)==cudaSuccess,"events");
        x.reset(st);
        for(int warm=0;warm<256;++warm) need(cudaGraphLaunch(exec[0],st)==cudaSuccess,"wake clocks");
        need(cudaStreamSynchronize(st)==cudaSuccess,"warmup");
        std::vector<float> ms[KINDS];
        for(int round=0;round<12;++round) for(int order=0;order<KINDS;++order) {
            int kind=(order+round)%KINDS; x.reset(st);
            need(cudaEventRecord(start,st)==cudaSuccess && cudaGraphLaunch(exec[kind],st)==cudaSuccess && cudaEventRecord(end,st)==cudaSuccess && cudaEventSynchronize(end)==cudaSuccess,"timing");
            float t; need(cudaEventElapsedTime(&t,start,end)==cudaSuccess,"elapsed"); if(round>=3) ms[kind].push_back(t);
        }
        for(auto& v:ms) std::sort(v.begin(),v.end());
        std::printf("BENCH FRONT set %c rows %d bytes/front %zu roof_front_us %.3f bytes/pair %zu roof_pair_us %.3f split_us %.3f selected_us %.3f front_us %.3f gain_pct %.2f split_lo %.3f split_hi %.3f selected_lo %.3f selected_hi %.3f\n",f==6?'b':'c',rows,front_bytes,front_bytes/82000.0,front_bytes+hc_bytes,(front_bytes+hc_bytes)/82000.0,ms[0][4]*1000/layers.size(),ms[1][4]*1000/layers.size(),ms[2][4]*1000/layers.size(),100*(ms[0][4]/ms[1][4]-1),ms[0].front()*1000/layers.size(),ms[0].back()*1000/layers.size(),ms[1].front()*1000/layers.size(),ms[1].back()*1000/layers.size());
#ifdef Q4_COMPARE
        for(int k=0;k<3;++k) std::printf("COMPARE FRONT set %c rows %d kind %d before_us %.3f after_us %.3f gain_pct %.2f before_lo %.3f before_hi %.3f after_lo %.3f after_hi %.3f\n",f==6?'b':'c',rows,k,ms[k+3][4]*1000/layers.size(),ms[k][4]*1000/layers.size(),100*(ms[k+3][4]/ms[k][4]-1),ms[k+3].front()*1000/layers.size(),ms[k+3].back()*1000/layers.size(),ms[k].front()*1000/layers.size(),ms[k].back()*1000/layers.size());
#endif
        std::fflush(stdout);
        for(int i=0;i<KINDS;++i) need(cudaGraphExecDestroy(exec[i])==cudaSuccess && cudaGraphDestroy(graphs[i])==cudaSuccess,"graph free");
        need(cudaEventDestroy(start)==cudaSuccess && cudaEventDestroy(end)==cudaSuccess,"event free"); x.free();
    }
    return 0;
}
int main(int argc,char**argv) {
    int f=argc>1?std::atoi(argv[1]):6;
    router_trellis=argc>2 && std::atoi(argv[2])==8;
    std::printf("ROUTER %s\n",router_trellis?"trellis F8":"Q8_0");
    std::string path="q4hcmoe."+std::to_string(f)+".trellis";
    setenv("STRATA_780M_TRELLIS",path.c_str(),1);
    int result=experiment(f,path.c_str()); std::remove(path.c_str()); return result;
}
