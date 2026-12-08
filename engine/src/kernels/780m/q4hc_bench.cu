// Synthetic q4_lite windows; the original test supplies allocation and input helpers.
#include "shape.hpp"
#define hc hc_bench
#define hc_trellis_args hc_bench_args
#define hc_trellis_takes hc_bench_takes
#define hc_trellis_read hc_bench_read
#include "hc_trellis.cu"
#undef hc_trellis_args
#undef hc_trellis_takes
#undef hc_trellis_read
#undef hc
#define main hc_test_main
#include "../../../tests/780m/hc_trellis_test.cpp"
#undef main
namespace H = trellis780m::hc_bench;
#ifdef Q4_COMPARE
namespace strata::kernels {
bool hc_trellis_takes(const HcTrellis&);
void hc_trellis_read(const FusedGrArgs&,int,float*,void*,const HcTrellis&);
bool hc_trellis_takes_before(const HcTrellis&);
void hc_trellis_read_before(const FusedGrArgs&,int,float*,void*,const HcTrellis&);
}
#endif
static H::Args args(const Window& w, const uint8_t* d, const uint8_t* u) {
    auto* s = (int*)w.scratch;
    auto* count = (unsigned*)(((uintptr_t)(s+w.rows*(H::X_ROW+H::L_ROW+16+(H::N==2048 && w.rows==8?40:0)))+127)&~(uintptr_t)127);
    return {w.R,w.bo,w.inj,w.norm,w.inject,d,u,trellis780m::trellis_tables(),2e-5f,4e-3f,1e-6f,LR,
            w.lo,w.rs,w.out,w.mixed,w.q8,s,s+w.rows*H::X_ROW,(float*)(s+w.rows*(H::X_ROW+H::L_ROW)),count};
}
template<int FD,int FU> static void enqueue(const H::Args& a,int rows,cudaStream_t st) {
    need(cudaMemsetAsync(a.count,0,H::N==2048 && rows==8?36:8,st)==cudaSuccess,"counter clear");
    H::launch<FD,FU>(a,rows,st);
}
template<int FD,int FU> static void bench_set() {
    std::mt19937 rng(17);
    std::vector<std::pair<uint8_t*,uint8_t*>> weights;
    const size_t bytes=T::matrix_bytes(D,LR,FD)+T::matrix_bytes(LR,D,FU);
    for(int i=0;i<2*SH::G.n_layers+1;++i) {
        auto d=random_matrix(rng,D,LR,FD),u=random_matrix(rng,LR,D,FU);
        weights.emplace_back(device<uint8_t>(d.size(),d.data()),device<uint8_t>(u.size(),u.data()));
    }
    cudaStream_t st; need(cudaStreamCreate(&st)==cudaSuccess,"stream");
    for(int rows=1;rows<=8;++rows) {
        Window w(rng,rows);
#ifdef Q4_COMPARE
        cudaGraph_t before_graph; cudaGraphExec_t before_exec;
        K::HcTrellis matrix{weights[0].first,weights[0].second,LR,FD,FU,2e-5f,4e-3f};
        need(K::hc_trellis_takes_before(matrix),"before prepare");
        need(cudaStreamBeginCapture(st,hipStreamCaptureModeGlobal)==cudaSuccess,"before capture");
        for(auto [d,u]:weights) {
            K::FusedGrArgs a[8]; w.args(a,d,u,false); matrix.down=d; matrix.up=u;
            K::hc_trellis_read_before(a[0],rows,w.scratch,st,matrix);
        }
        need(cudaStreamEndCapture(st,&before_graph)==cudaSuccess && cudaGraphInstantiate(&before_exec,before_graph,nullptr,nullptr,0)==cudaSuccess,"before graph");
        std::vector<float> before_times;
#endif
        cudaGraph_t graph; cudaGraphExec_t exec;
        need(cudaStreamBeginCapture(st,hipStreamCaptureModeGlobal)==cudaSuccess,"capture");
        for(auto [d,u]:weights) enqueue<FD,FU>(args(w,d,u),rows,st);
        need(cudaStreamEndCapture(st,&graph)==cudaSuccess && cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0)==cudaSuccess,"graph");
        cudaEvent_t start,end; need(cudaEventCreate(&start)==cudaSuccess && cudaEventCreate(&end)==cudaSuccess,"events");
        for(int warm=0;warm<256;++warm) need(cudaGraphLaunch(exec,st)==cudaSuccess,"wake clocks");
        need(cudaStreamSynchronize(st)==cudaSuccess,"warmup");
        std::vector<float> times;
        for(int round=0;round<12;++round) {
#ifdef Q4_COMPARE
          for(int order=0;order<2;++order) {
            bool before=(order+round)%2;
#endif
            need(cudaMemcpyAsync(w.R,w.hR.data(),w.hR.size()*4,cudaMemcpyHostToDevice,st)==cudaSuccess,"reset");
            need(cudaEventRecord(start,st)==cudaSuccess && cudaGraphLaunch(
#ifdef Q4_COMPARE
                before?before_exec:
#endif
                exec,st)==cudaSuccess && cudaEventRecord(end,st)==cudaSuccess && cudaEventSynchronize(end)==cudaSuccess,"time");
            float ms; need(cudaEventElapsedTime(&ms,start,end)==cudaSuccess,"elapsed");
            if(round>=3) {
#ifdef Q4_COMPARE
                if(before) before_times.push_back(ms); else
#endif
                times.push_back(ms);
            }
#ifdef Q4_COMPARE
          }
#endif
        }
        std::sort(times.begin(),times.end());
#ifdef Q4_COMPARE
        std::sort(before_times.begin(),before_times.end());
        std::printf("COMPARE HC %d/%d rows %d before_us %.3f after_us %.3f gain_pct %.2f before_lo %.3f before_hi %.3f after_lo %.3f after_hi %.3f\n",FD,FU,rows,before_times[4]*1000/weights.size(),times[4]*1000/weights.size(),100*(before_times[4]/times[4]-1),before_times.front()*1000/weights.size(),before_times.back()*1000/weights.size(),times.front()*1000/weights.size(),times.back()*1000/weights.size());
        need(cudaGraphExecDestroy(before_exec)==cudaSuccess && cudaGraphDestroy(before_graph)==cudaSuccess,"before free");
#endif
        std::printf("BENCH HC %d/%d rows %d reads %zu bytes/read %zu roof_us %.3f W16_us %.3f lo_us %.3f hi_us %.3f (selected HC geometry)\n",FD,FU,rows,weights.size(),bytes,bytes/82000.0,times[4]*1000/weights.size(),times.front()*1000/weights.size(),times.back()*1000/weights.size());
#ifdef Q4HC_TRACE
        const int blocks=(H::N==2048 && rows==8?2:1)*H::WRITE+LR/32+N/128;
        auto* trace=device<unsigned long long>(3*blocks);
        need(cudaMemset(trace,0,3*blocks*8)==cudaSuccess,"trace clear");
        auto a=args(w,weights[0].first,weights[0].second); a.trace=trace;
        enqueue<FD,FU>(a,rows,st); need(cudaStreamSynchronize(st)==cudaSuccess,"trace sync");
        auto v=host(trace,3*blocks);
        for(int b=0;b<blocks;++b) std::printf("TRACE %d/%d rows %d W16 block %d start %llu wait %llu end %llu\n",FD,FU,rows,b,v[3*b],v[3*b+1],v[3*b+2]);
        need(cudaFree(trace)==cudaSuccess,"trace free");
#endif
        std::fflush(stdout);
        need(cudaGraphExecDestroy(exec)==cudaSuccess && cudaGraphDestroy(graph)==cudaSuccess,"graph free");
        need(cudaEventDestroy(start)==cudaSuccess && cudaEventDestroy(end)==cudaSuccess,"event free"); w.free();
    }
    for(auto [d,u]:weights) need(cudaFree(d)==cudaSuccess && cudaFree(u)==cudaSuccess,"weights free");
    need(cudaStreamDestroy(st)==cudaSuccess,"stream free");
}
#ifdef Q4_COMPARE
// The same rounded-image host reference as hc_trellis_test, with a twice-before bound.
template<int FD,int FU> static void check_rounding() {
    std::mt19937 rng(91);
    double error[2][4]{};
    for(int hidden=64;hidden<=LR;hidden+=64) {
        auto wd=random_matrix(rng,D,hidden,FD),wu=random_matrix(rng,hidden,D,FU);
        auto* dd=device<uint8_t>(wd.size(),wd.data()); auto* du=device<uint8_t>(wu.size(),wu.data());
        K::HcTrellis m{dd,du,hidden,FD,FU,2e-5f,4e-3f};
        need(K::hc_trellis_takes(m) && K::hc_trellis_takes_before(m),"rounding prepare");
        hctrellis_ref::Matrix md(wd.data(),D,hidden,FD,m.base_d),mu(wu.data(),hidden,D,FU,m.base_u);
        for(int kind=0;kind<6;++kind) {
            Window w(rng,8,kind);
            std::vector<double> refR(8*D),refRs(8*S),refOut(8*S),refMixed(8*N),outScale(8*S);
            for(int t=0;t<8;++t) {
                std::vector<double> image(D),x(D),lo(hidden);
                for(int c=0;c<S;++c) {
                    double ss=0,gate=2/(1+std::exp(-0.25*w.hinj[t*S+c]));
                    for(int i=0;i<N;++i) {int at=c*N+i; double v=w.hR[t*D+at]+w.hbo[t*N+i]*gate;refR[t*D+at]=v;ss+=v*v;image[at]=v*w.hnorm[at];}
                    refRs[t*S+c]=1/std::sqrt(ss/N+1e-6);
                    for(int i=0;i<N;++i) x[c*N+i]=image[c*N+i]*refRs[t*S+c];
                }
                for(int q=0;q<S;++q) for(int i=0;i<D;++i) {double v=x[i]*kb::from_bf16(w.hinject[q*D+i]);refOut[t*S+q]+=v;outScale[t*S+q]+=std::fabs(v);}
                round_image(image);
                for(int c=0;c<S;++c) for(int i=0;i<N;++i) image[c*N+i]*=refRs[t*S+c];
                for(int k=0;k<hidden;++k) {double v=0.25*md.dot(k,image.data());lo[k]=v/(1+std::exp(-v));}
                round_image(lo);
                for(int i=0;i<N;++i) for(int c=0;c<S;++c) refMixed[t*N+i]+=0.25*x[c*N+i]/(1+std::exp(-mu.dot(c*N+i,lo.data())));
            }
            double mixedScale=0; for(double v:refMixed) mixedScale=std::max(mixedScale,std::fabs(v));
            std::vector<int> image;
            for(int impl=0;impl<2;++impl) {
                K::FusedGrArgs a[8]; w.args(a,dd,du,false);
                need(cudaMemcpy(w.R,w.hR.data(),w.hR.size()*4,cudaMemcpyHostToDevice)==cudaSuccess,"rounding reset");
                if(!impl) K::hc_trellis_read_before(a[0],8,w.scratch,nullptr,m); else K::hc_trellis_read(a[0],8,w.scratch,nullptr,m);
                need(cudaDeviceSynchronize()==cudaSuccess,"rounding sync");
                auto R=host(w.R,8*D),rs=host(w.rs,8*S),out=host(w.out,8*S),mixed=host(w.mixed,8*N);
                auto q=host((int*)w.scratch,8*H::X_ROW);
                if(!impl) image=q; else need(q==image,"WRITE changed integer activation images");
                for(size_t i=0;i<R.size();++i) error[impl][0]=std::max(error[impl][0],std::fabs(R[i]-refR[i])/(1+std::fabs(refR[i])));
                for(size_t i=0;i<rs.size();++i) {
                    error[impl][1]=std::max(error[impl][1],std::fabs(rs[i]/refRs[i]-1));
                    if(outScale[i]) error[impl][2]=std::max(error[impl][2],std::fabs(out[i]-refOut[i])/outScale[i]); else need(out[i]==0,"zero inject");
                }
                for(size_t i=0;i<mixed.size();++i) {
                    if(mixedScale) error[impl][3]=std::max(error[impl][3],std::fabs(mixed[i]-refMixed[i])/mixedScale); else need(mixed[i]==0,"zero mixed");
                }
            }
            w.free();
        }
        need(cudaFree(dd)==cudaSuccess && cudaFree(du)==cudaSuccess,"rounding free");
    }
    for(int i=0;i<4;++i) {
        std::printf("ROUNDING %d/%d metric %d before %.9e after %.9e ratio %.4f\n",FD,FU,i,error[0][i],error[1][i],error[1][i]/error[0][i]);
        need(error[1][i]<=2*error[0][i],"more than twice baseline deviation");
    }
}
#endif
int main(int argc,char**) {
    strata::kernels::trellis_prepare();
#ifdef Q4_COMPARE
    if(argc>1) {check_rounding<6,7>();check_rounding<5,6>();check_rounding<6,8>();check_rounding<8,8>();return 0;}
#endif
    bench_set<6,7>(); bench_set<5,6>(); return 0;
}
