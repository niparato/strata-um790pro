// Debug-only launch timeline; timestamps are the gfx11 100 MHz real-time clock.
#define main q4exp_parity_main
#include "../../../tests/780m/experts_trellis_test.cpp"
#undef main
constexpr int TRACE_BLOCKS = 4096;
__device__ unsigned long long q4trace[TRACE_BLOCKS * 3];
#define Q4EXP_TRACE(point) do { if (threadIdx.x == 0) q4trace[3 * blockIdx.x + point] = __builtin_amdgcn_s_sendmsg_rtnl(0x83); } while (0)
#include "experts_trellis.cuh"

__global__ void blob_read(const uint8_t* mem, size_t stride, size_t bytes, unsigned* out) {
    using V = trellis780m::U4;
    V sum = {};
    for (size_t i = (size_t)blockIdx.x*blockDim.x+threadIdx.x; i < 20*bytes/16; i += (size_t)gridDim.x*blockDim.x) {
        const size_t b = (7*(i/(bytes/16))+3)%20, at = i%(bytes/16);
        sum ^= __builtin_nontemporal_load((const V TR_GLOBAL*)(mem+b*stride+16*at));
    }
    out[blockIdx.x*blockDim.x+threadIdx.x] = sum.x ^ sum.y ^ sum.z ^ sum.w;
}

static void layouts() {
    constexpr size_t bytes = 1024*1024;
    const size_t strides[] = {bytes,bytes+128,bytes+4096,2*bytes};
    auto* mem = device<uint8_t>(40*bytes);
    need(cudaMemset(mem,37,40*bytes) == cudaSuccess,"layout fill");
    auto* out = device<unsigned>(128*128);
    cudaEvent_t start,end;
    need(cudaEventCreate(&start) == cudaSuccess && cudaEventCreate(&end) == cudaSuccess,"events");
    std::vector<double> ms[4];
    for (int rep = 0; rep < 12; ++rep) for (int order = 0; order < 4; ++order) {
        int k = (order+rep)%4;
        need(cudaEventRecord(start) == cudaSuccess,"start");
        for (int j = 0; j < 20; ++j) blob_read<<<128,128>>>(mem,strides[k],bytes,out);
        need(cudaEventRecord(end) == cudaSuccess && cudaEventSynchronize(end) == cudaSuccess,"end");
        float t;
        need(cudaEventElapsedTime(&t,start,end) == cudaSuccess,"elapsed");
        if (rep >= 3) ms[k].push_back(t/20);
    }
    for (int k = 0; k < 4; ++k) {
        std::sort(ms[k].begin(),ms[k].end());
        std::printf("LAYOUT blob_bytes=%zu blobs=20 stride=%zu median_ms=%.6f GBs=%.3f roof_ms=%.6f\n",bytes,strides[k],ms[k][4],20*bytes/ms[k][4]/1e6,20*bytes/82e6);
    }
    need(cudaFree(mem) == cudaSuccess && cudaFree(out) == cudaSuccess && cudaEventDestroy(start) == cudaSuccess && cudaEventDestroy(end) == cudaSuccess,"free");
}

int main() {
    layouts();
    std::mt19937 rng(43);
    for (int rows : {1,2,3,8}) for (int fd : {5,28}) {
        const auto L = layout(28,fd);
        const int pool = rows == 1 ? TOP : rows == 2 ? 24 : rows == 3 ? 40 : 72;
        const auto p = window_plan(rng,rows,pool);
        const int groups = (int)p.expert.size(), entries = rows*TOP;
        std::vector<uint8_t> blobs(L.bytes*groups);
        for (auto& b : blobs) b = (uint8_t)rng();
        for (int g = 0; g < groups; ++g) {
            auto* b = blobs.data()+L.bytes*g;
            for (const auto& [at,n,m] : {std::tuple<size_t,int,int>{0,N,FF},{L.up_off,N,FF},{L.down_off,FF,N}})
                for (size_t c = 0; c < (size_t)m*T::chunks_per_row(n); ++c) b[at+c] &= 63;
            const float tail[] = {4e-4f,5e-4f,3e-4f,0};
            std::memcpy(b+L.tail_off,tail,16);
        }
        auto* mem = device<uint8_t>(blobs.size(),blobs.data());
        std::vector<unsigned long long> ptr;
        for (int g = 0; g < groups; ++g) ptr.push_back((unsigned long long)(mem+L.bytes*g));
        auto* dp = device<unsigned long long>(ptr.size(),ptr.data());
        auto *ds = device<int32_t>(p.start.size(),p.start.data()), *dd = device<int32_t>(p.dst.size(),p.dst.data()), *dt = device<int32_t>(p.tok.size(),p.tok.data()), *dn = device<int32_t>(1,&groups);
        const auto x = activations(rng,rows);
        auto* dx = device<uint8_t>(x.size(),x.data());
        auto* hidden = device<int>((size_t)entries*H_BYTES/4);
        std::vector<float> w(entries,1.0f/TOP);
        auto *dw = device<float>(w.size(),w.data()), *out = device<float>((size_t)rows*N);
        auto* counter = device<unsigned>(entries);
        trellis780m::FusedArgs a{{dp,ds,dn,dd,dt},dx,trellis780m::trellis_tables(),L.up_off,L.down_off,L.tail_off,hidden,dw,nullptr,out,counter,entries,rows,1};
        constexpr int GROUPS = trellis780m::GU_TILES<trellis780m::Flash> / S::GW;
        const int blocks = entries*GROUPS + trellis780m::D_TILES<trellis780m::Flash>;
        need(blocks <= TRACE_BLOCKS, "trace buffer overflow");
        for (int rep = 0; rep < 10; ++rep) {
            need(cudaMemset(counter,0,entries*sizeof(unsigned)) == cudaSuccess && cudaMemset(out,0x7f,(size_t)rows*N*sizeof(float)) == cudaSuccess,"clear");
#define TRACE_LAUNCH(D, R) trellis780m::experts_fused<trellis780m::Flash,28,D,R><<<blocks,32*S::GW>>>(a)
            if (rows <= 4) { if (fd == 5) TRACE_LAUNCH(5,4); else TRACE_LAUNCH(28,4); }
            else { if (fd == 5) TRACE_LAUNCH(5,8); else TRACE_LAUNCH(28,8); }
#undef TRACE_LAUNCH
            need(cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess,"trace launch");
        }
        std::vector<float> result((size_t)rows*N);
        need(cudaMemcpy(result.data(),out,result.size()*sizeof(float),cudaMemcpyDeviceToHost) == cudaSuccess,"output download");
        for (float v : result) need(std::isfinite(v),"a down tile was omitted or nonfinite");
        std::vector<unsigned long long> stamps(TRACE_BLOCKS*3);
        need(cudaMemcpyFromSymbol(stamps.data(),q4trace,stamps.size()*8) == cudaSuccess,"trace download");
        unsigned long long origin = stamps[0];
        for (int b = 1; b < blocks; ++b) origin = std::min(origin, stamps[3*b]);
        std::printf("TRACE width=%d rows=%d formats=28/%d experts=%d waves=%d groups_per_expert=%d blocks=%d ticks_per_us=100\n",N,rows,fd,groups,S::GW,GROUPS,blocks);
        for (int b = 0; b < blocks; ++b) {
            const char* kind = b >= entries*GROUPS ? "DOWN" : b/GROUPS < groups ? "GU" : "IDLE";
            need(stamps[3*b] && stamps[3*b] <= stamps[3*b+1] && stamps[3*b+1] <= stamps[3*b+2],"missing or unordered group stamps");
            std::printf("WG %d %s start=%.2f ready=%.2f end=%.2f us\n",b,kind,(stamps[3*b]-origin)/100.0,(stamps[3*b+1]-origin)/100.0,(stamps[3*b+2]-origin)/100.0);
        }
        for (void* q : {(void*)mem,(void*)dp,(void*)ds,(void*)dd,(void*)dt,(void*)dn,(void*)dx,(void*)hidden,(void*)dw,(void*)out,(void*)counter}) need(cudaFree(q) == cudaSuccess,"free");
    }
}
