#include "strata/kernels/ngram.hpp"
#include "strata/kernels/elementwise.hpp"
#include "../../src/kernels/780m/ple_mapped.hpp"
#include <cuda_runtime.h>
#include <hip/hip_runtime_api.h>
#include <sys/mman.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
extern "C" void q4host_aql_snapshot() __attribute__((weak));
using namespace strata::kernels;
#define CK(x) do { auto ck_error = (x); if (ck_error != cudaSuccess) { std::fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(ck_error)); std::exit(1); } } while(0)
using Clock = std::chrono::steady_clock;
static double us(Clock::time_point t) { return std::chrono::duration<double,std::micro>(Clock::now()-t).count(); }
static int launches() {
    float *h=nullptr,*m=nullptr,*d=nullptr;
    CK(cudaHostAlloc((void**)&h,128,cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void**)&m,h,0));
    CK(cudaMalloc((void**)&d,256)); std::memset(h,0,128);
    cudaStream_t stream; CK(cudaStreamCreate(&stream));
    cudaGraph_t graph; cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    for(int k=0;k<160;++k) copy_from_mapped(d+32*(k&1),k?d+32*((k-1)&1):m,32,stream);
    CK(cudaStreamEndCapture(stream,&graph)); CK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    cudaEvent_t b,e; CK(cudaEventCreate(&b)); CK(cudaEventCreate(&e));
    std::vector<double> wall[2],api[2],device[2];
    for(int rep=-1;rep<9;++rep) for(int k=0;k<2;++k) {
        const int spin=(k+(rep&1))&1; double w=0,a=0,g=0;
        for(int n=0;n<100;++n) {
            for(int j=0;j<32;++j) h[j]=(float)(n+13*j+10*rep);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            auto t=Clock::now(); CK(cudaEventRecord(b,stream)); auto ta=Clock::now();
            CK(cudaGraphLaunch(exec,stream)); a+=us(ta); CK(cudaEventRecord(e,stream));
            if(spin) { cudaError_t q; do { q=cudaEventQuery(e); } while(q==cudaErrorNotReady); CK(q); }
            else CK(cudaEventSynchronize(e));
            w+=us(t); float ms=0; CK(cudaEventElapsedTime(&ms,b,e)); g+=ms*1000;
        }
        float got[32]; CK(cudaMemcpy(got,d+32,128,cudaMemcpyDeviceToHost));
        if(std::memcmp(got,h,128)) { std::fprintf(stderr,"160-node transfer mismatch\n"); return 1; }
        if(rep>=0) { wall[spin].push_back(w/100); api[spin].push_back(a/100); device[spin].push_back(g/100); }
    }
    for(int a=0;a<2;++a) {
        for(auto* v:{&wall[a],&api[a],&device[a]}) std::sort(v->begin(),v->end());
        std::printf("160 dependent copy kernels, wait=%s: median wall %.3f us, launch API %.3f us, GPU bracket %.3f us; 9x100 interleaved\n",a?"query-spin":"event-sync",wall[a][4],api[a][4],device[a][4]);
    }
    if(q4host_aql_snapshot) {
        CK(cudaGraphLaunch(exec,stream)); q4host_aql_snapshot(); CK(cudaStreamSynchronize(stream));
    }
    CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(graph)); CK(cudaEventDestroy(b)); CK(cudaEventDestroy(e));
    CK(cudaStreamDestroy(stream)); CK(cudaFree(d)); CK(cudaFreeHost(h)); return 0;
}
int main(int argc, char** argv) {
    if (argc>1 && std::strcmp(argv[1],"--launch")==0) return launches();
    if (argc > 2 && std::strcmp(argv[1], "--table") == 0) {
        PleIoOptions io; io.mode=PleIo::Mmap; io.lock=true;
        PleTable table; std::string err;
        if (!table.open(argv[2],err,io)) { std::fprintf(stderr,"%s\n",err.c_str()); return 1; }
        const auto* device=table.device_iq4nl(err);
        if (!device) { std::fprintf(stderr,"%s\n",err.c_str()); return 1; }
        if (table.device_iq4nl(err)!=device || table.unlock() || !table.locked()) {
            std::fprintf(stderr,"registered table lost its residency or cached pointer\n"); return 1;
        }
        uint32_t *ids=nullptr,*di=nullptr; float* out=nullptr;
        CK(cudaHostAlloc((void**)&ids,128*4,cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void**)&di,ids,0));
        CK(cudaMalloc((void**)&out,8*NG_N_EMBD*4));
        std::vector<float> got(8*NG_N_EMBD),want(got.size());
        std::mt19937 gen(124);
        for(int T=1;T<=8;++T) for(int round=0;round<9;++round) {
            for(int j=0;j<T*16;++j) ids[j]=gen()%table.rows();
            ids[0]=0; ids[1]=(uint32_t)table.rows()-1; ids[2]=(uint32_t)table.rows();
            ple_mapped_iq4nl(device,table.rows(),di,T*16,out,nullptr);
            CK(cudaDeviceSynchronize()); CK(cudaMemcpy(got.data(),out,T*NG_N_EMBD*4,cudaMemcpyDeviceToHost));
            for(int j=0;j<T*16;++j) table.read_row(ids[j],want.data()+j*PLE_HEAD_DIM);
            if(std::memcmp(got.data(),want.data(),T*NG_N_EMBD*4)) { std::fprintf(stderr,"real table mismatch T=%d\n",T); return 1; }
        }
        CK(cudaFreeHost(ids)); CK(cudaFree(out));
        std::printf("PASS PleTable registration/lifetime: %llu bytes, locked=%d, T=1..8, 9 rounds, exact real rows and bounds\n",(unsigned long long)table.table_bytes(),table.locked());
        return 0;
    }
    const bool bench = argc > 1;
    const uint64_t nr = bench ? 160000000 : 65536;
    const size_t bytes = nr * PLE_ROW_BYTES;
    auto* table = (uint8_t*) mmap(nullptr, bytes, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    if (table == MAP_FAILED) return 1;
    int huge = madvise(table, bytes, MADV_HUGEPAGE);
    std::memset(table, 0x88, bytes);
    std::mt19937 rng(438);
    for (uint64_t r=0; r<65536; ++r) for (int b=0; b<PLE_HEAD_DIM/32; ++b) {
        auto* p=table+r*PLE_ROW_BYTES+b*18;
        p[0]=(uint8_t)r; p[1]=(uint8_t)(r>>8);
        for(int j=2;j<18;++j) p[j]=(uint8_t)rng();
    }
    CK(hipHostRegister(table, bytes, hipHostRegisterMapped));
    uint8_t* dt=nullptr;
    CK(hipHostGetDevicePointer((void**)&dt,table,0));
    float *host=nullptr,*mapped=nullptr,*out=nullptr;
    uint32_t *ids=nullptr,*di=nullptr;
    CK(cudaHostAlloc((void**)&host,8*NG_N_EMBD*4,cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&mapped,host,0));
    CK(cudaHostAlloc((void**)&ids,128*4,cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&di,ids,0));
    CK(cudaMalloc((void**)&out,8*NG_N_EMBD*4));
    cudaStream_t stream; CK(cudaStreamCreate(&stream));
    std::vector<float> got(8*NG_N_EMBD);
    size_t compared=0;
    for(int T=1;T<=8;++T) {
        const int count=T*PLE_N_HEADS;
        // Every half pattern, each block position; EOS/missing-token hash cases are covered by ple_parity.
        for(uint32_t r=0;r<=65536;r+=count) {
            for(int j=0;j<count;++j) ids[j]=r+j<65536?r+j:(uint32_t)nr;
            ple_mapped_iq4nl(dt,nr,di,count,out,stream);
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(got.data(),out,count*PLE_HEAD_DIM*4,cudaMemcpyDeviceToHost));
            for(int j=0;j<count;++j) {
                if(ids[j]<nr) iq4nl_dequant_row(table+(uint64_t)ids[j]*PLE_ROW_BYTES,host+j*PLE_HEAD_DIM);
                else std::memset(host+j*PLE_HEAD_DIM,0,PLE_HEAD_DIM*4);
            }
            for(int j=0;j<count*PLE_HEAD_DIM;++j) {
                if(std::memcmp(&got[j],&host[j],4) && !(std::isnan(got[j])&&std::isnan(host[j]))) {
                    std::fprintf(stderr,"mismatch T=%d row=%u element=%d got=%g want=%g\n",T,r,j,got[j],host[j]); return 1;
                }
            }
            compared+=(size_t)count*PLE_HEAD_DIM;
        }
    }
    std::printf("PASS dim=%d all T=1..8, %zu values, every fp16 scale, random codes, invalid tail; exact except NaN payloads\n",PLE_HEAD_DIM,compared);
    if(bench) {
        std::printf("resident bytes=%zu hugepage advice=%d; medians of 9 interleaved rounds, 1000 windows/round\n",bytes,huge);
        for(int T=1;T<=8;++T) {
            cudaGraph_t graphs[2]; cudaGraphExec_t exec[2];
            const int count=T*PLE_N_HEADS;
            for(int a=0;a<2;++a) {
                CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
                if(a) ple_mapped_iq4nl(dt,nr,di,count,out,stream);
                else copy_from_mapped(out,mapped,(int64_t)T*NG_N_EMBD,stream);
                CK(cudaStreamEndCapture(stream,&graphs[a]));
                CK(cudaGraphInstantiate(&exec[a],graphs[a],nullptr,nullptr,0));
            }
            std::vector<double> times[2];
            for(int round=-1;round<9;++round) {
                double sums[2]={};
                for(int w=0;w<1000;++w) {
                    for(int j=0;j<count;++j) ids[j]=rng()%nr;
                    for(int k=0;k<2;++k) {
                        const int a=(k+w+round+1)&1;
                        const auto t=Clock::now();
                        if(!a) for(int j=0;j<count;++j) iq4nl_dequant_row(table+(uint64_t)ids[j]*PLE_ROW_BYTES,host+j*PLE_HEAD_DIM);
                        CK(cudaGraphLaunch(exec[a],stream));
                        CK(cudaStreamSynchronize(stream));
                        sums[a]+=us(t);
                    }
                }
                if(round>=0) for(int a=0;a<2;++a) times[a].push_back(sums[a]/1000);
            }
            for(auto& v:times) std::sort(v.begin(),v.end());
            const size_t payload=(size_t)count*PLE_ROW_BYTES;
            const size_t total=payload+(size_t)count*(sizeof(uint32_t)+PLE_HEAD_DIM*sizeof(float));
            std::printf("T=%d CPU-gather+graph %.3f us GPU-gather+graph %.3f us delta %.3f us payload bytes %zu total bytes %zu roof payload %.4f us total %.4f us\n",T,times[0][4],times[1][4],times[0][4]-times[1][4],payload,total,payload/82000.0,total/82000.0);
            cudaEvent_t begin,end; CK(cudaEventCreate(&begin)); CK(cudaEventCreate(&end));
            std::vector<float> gpu;
            for(int rep=0;rep<9;++rep) {
                for(int j=0;j<count;++j) ids[j]=rng()%nr;
                CK(cudaEventRecord(begin,stream));
                CK(cudaGraphLaunch(exec[1],stream)); CK(cudaEventRecord(end,stream));
                CK(cudaEventSynchronize(end)); float ms=0; CK(cudaEventElapsedTime(&ms,begin,end)); gpu.push_back(ms*1000);
            }
            std::sort(gpu.begin(),gpu.end()); std::printf("T=%d GPU event bracket %.3f us (includes dispatch)\n",T,gpu[4]);
            CK(cudaEventDestroy(begin)); CK(cudaEventDestroy(end));
            if (std::strcmp(argv[1],"--timeline")==0 && (T==3 || T==8)) {
                uint64_t* trace=nullptr; CK(cudaMalloc((void**)&trace,count*3*sizeof(uint64_t)));
                for (int rep=0;rep<4;++rep) ple_mapped_iq4nl_timeline(dt,nr,di,count,out,trace,stream);
                CK(cudaStreamSynchronize(stream));
                std::vector<uint64_t> stamps(count*3);
                CK(cudaMemcpy(stamps.data(),trace,stamps.size()*sizeof(uint64_t),cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(got.data(),out,count*PLE_HEAD_DIM*4,cudaMemcpyDeviceToHost));
                for(int j=0;j<count;++j) iq4nl_dequant_row(table+(uint64_t)ids[j]*PLE_ROW_BYTES,host+j*PLE_HEAD_DIM);
                for(int j=0;j<count*PLE_HEAD_DIM;++j) if(std::memcmp(&got[j],&host[j],4) && !(std::isnan(got[j])&&std::isnan(host[j]))) return 1;
                int khz=0; CK(hipDeviceGetAttribute(&khz,hipDeviceAttributeWallClockRate,0));
                if(khz<=0) return 1;
                const uint64_t origin=*std::min_element(stamps.begin(),stamps.end());
                std::printf("WG TIMELINE T=%d realtime clock %d kHz; debug barriers/stores perturb this launch\n",T,khz);
                for(int j=0;j<count;++j) {
                    if(stamps[3*j]!=stamps[3*j+1] || stamps[3*j+2]<stamps[3*j]) return 1;
                    std::printf("WG %d start %.3f after-wait %.3f end %.3f us\n",j,(stamps[3*j]-origin)*1000.0/khz,(stamps[3*j+1]-origin)*1000.0/khz,(stamps[3*j+2]-origin)*1000.0/khz);
                }
                CK(cudaFree(trace));
            }
            for(int a=0;a<2;++a) { CK(cudaGraphExecDestroy(exec[a])); CK(cudaGraphDestroy(graphs[a])); }
        }
    }
    CK(cudaStreamDestroy(stream)); CK(cudaFree(out)); CK(cudaFreeHost(host)); CK(cudaFreeHost(ids));
    CK(hipHostUnregister(table)); munmap(table,bytes);
}
