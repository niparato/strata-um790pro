// Format-28 head encoder. Adapted from the project's trellis feedback encoder.
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include "strata/quant/trellis.hpp"
namespace Q = strata::quant::trellis;
constexpr int V=4, s=8, S=16, B=256, block=128;
struct Code {
    float unit;
    alignas(32) float a[V][4096], a2[V][4096];
    alignas(64) float T[4096*2*V];
    Code() {
        uint32_t u=0x3d0ea71e; std::memcpy(&unit,&u,4);
        for(int i=0;i<4096;++i) {
            unsigned rev=0; for(int j=0;j<12;++j) rev=(rev<<1)|((i>>j)&1);
            for(int v=0;v<V;++v) { a[v][i]=Q::kQuadTable[3][rev][v]*unit; a2[v][i]=a[v][i]*a[v][i]; }
        }
        for(int n8=0;n8<S;n8+=8) for(int j=0;j<B;++j) for(int v=0;v<V;++v) for(int l=0;l<8;++l) {
            float* t=&T[((size_t)(n8/8)*B+j)*2*V*8];
            t[v*8+l]=a2[v][j*S+n8+l]; t[(V+v)*8+l]=a[v][j*S+n8+l];
        }
    }
};
struct Batch { std::vector<float> cost,best,G; std::vector<int32_t> arg; std::vector<uint8_t> from; };
static void search(const Code& c,int m,const float* x,const float* g,int stride,int steps,int keep,const int* start,uint16_t* win,int win_stride,int* last,Batch& w) {
    constexpr int PART=64;
    w.cost.assign((size_t)m*S,1e30f); w.best.resize((size_t)m*S); w.arg.resize((size_t)m*8); w.from.resize((size_t)steps*m*S); w.G.resize((size_t)m*2*V);
    for(int r=0;r<m;++r) w.cost[(size_t)r*S+(start[r]&(S-1))]=0;
    const __m256i bytes=_mm256_setr_epi8(0,4,8,12,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,4,8,12,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
    for(int t=0;t<steps;++t) {
        for(int r=0;r<m;++r) for(int v=0;v<V;++v) {
            const float gv=g[(size_t)r*stride+V*t+v],xv=x[(size_t)r*stride+V*t+v];
            w.G[(size_t)(r*2*V+v)]=gv; w.G[(size_t)(r*2*V+V+v)]=-2*gv*xv;
        }
        for(int n8=0;n8<S;n8+=8) for(int j0=0;j0<B;j0+=PART) {
            const int j1=std::min(B,j0+PART);
            for(int r=0;r<m;++r) {
                const float *const cost=&w.cost[(size_t)r*S],*T=&c.T[((size_t)(n8/8)*B+j0)*2*V*8],*const Gr=&w.G[(size_t)r*2*V];
                float* const best_at=&w.best[(size_t)r*S+n8]; int32_t* const arg_at=&w.arg[(size_t)r*8];
                __m256 best=j0?_mm256_loadu_ps(best_at):_mm256_set1_ps(1e35f);
                __m256i arg=j0?_mm256_loadu_si256((const __m256i*)arg_at):_mm256_setzero_si256(),J=_mm256_set1_epi32(j0);
                const __m256i one=_mm256_set1_epi32(1); __m256 G[2*V];
                for(int v=0;v<2*V;++v) G[v]=_mm256_set1_ps(Gr[v]);
                for(int j=j0;j<j1;++j,T+=2*V*8) {
                    __m256 e=_mm256_set1_ps(cost[(j*S+n8)>>s]);
                    for(int v=0;v<2*V;++v) e=_mm256_fmadd_ps(G[v],_mm256_load_ps(T+8*v),e);
                    arg=_mm256_blendv_epi8(arg,J,_mm256_castps_si256(_mm256_cmp_ps(e,best,_CMP_LT_OQ))); best=_mm256_min_ps(e,best); J=_mm256_add_epi32(J,one);
                }
                _mm256_storeu_ps(best_at,best); _mm256_storeu_si256((__m256i*)arg_at,arg);
                if(j1==B) { const __m256i p=_mm256_shuffle_epi8(arg,bytes); const uint32_t lo=(uint32_t)_mm256_extract_epi32(p,0),hi=(uint32_t)_mm256_extract_epi32(p,4); uint8_t* f=&w.from[((size_t)t*m+r)*S+n8]; std::memcpy(f,&lo,4); std::memcpy(f+4,&hi,4); }
            }
        }
        std::swap(w.cost,w.best);
    }
    for(int r=0;r<m;++r) {
        int st=(int)(std::min_element(&w.cost[(size_t)r*S],&w.cost[(size_t)r*S]+S)-&w.cost[(size_t)r*S]); last[r]=0;
        for(int t=steps-1;t>=0;--t) { const int wi=st|(w.from[((size_t)t*m+r)*S+(size_t)st]<<(12-s)); if(t<keep) { win[(size_t)r*win_stride+t]=(uint16_t)wi; if(t==keep-1) last[r]=wi; } st=wi>>s; }
    }
}
static float scale_base(const float* X,int rows,int n) {
    float lo=1e30f,hi=0;
    for(int r=0;r<rows;++r) for(int b=0;b<n;b+=block) { float p=0; int e=std::min(n,b+block); for(int i=b;i<e;++i) p+=X[(size_t)r*n+i]*X[(size_t)r*n+i]; p=std::sqrt(p/(float)(e-b)); lo=std::min(lo,p); hi=std::max(hi,p); }
    return std::max({lo/3,hi*2/std::exp2(255/32.0f),1e-12f});
}
static uint8_t scale_code(float x,float base) { return (uint8_t)std::max(0,std::min(255,(int)std::lrintf(32*std::log2(x/base)))); }
static void encode(const Code& c,int n,const float* X,int rows,float base,std::vector<uint16_t>& win,std::vector<uint8_t>& code) {
    constexpr int look=6,WIDE=block+V*look; const int nb=(n+block-1)/block;
    win.resize((size_t)rows*n/V); code.assign((size_t)rows*nb,0);
    std::vector<int> state((size_t)rows,0),end((size_t)rows); static thread_local Batch w;
    std::vector<float> t((size_t)rows*WIDE),g((size_t)rows*WIDE),sc((size_t)rows);
    for(int b=0;b<nb;++b) {
        const int lo=b*block,hi=std::min(n,lo+block),len=hi-lo,ext=std::min(n,hi+V*look); std::vector<uint8_t> k0((size_t)rows);
        for(int r=0;r<rows;++r) {
            const float* x=X+(size_t)r*n; float p=0,q=0;
            for(int i=lo;i<hi;++i) { const float gi=1.0f+1e-12f,v=x[i]; p+=gi*v*v; q+=gi; }
            k0[(size_t)r]=scale_code(std::sqrt(p/q),base); sc[(size_t)r]=base*std::exp2(k0[(size_t)r]/32.0f);
            float *tr=&t[(size_t)r*WIDE],*gr=&g[(size_t)r*WIDE],mx=0,k=sc[(size_t)r];
            for(int i=lo;i<ext;++i) { const float gi=1.0f+1e-12f; tr[i-lo]=x[i]/k; gr[i-lo]=gi*k*k; mx=std::max(mx,gr[i-lo]); }
            for(int i=0;i<ext-lo;++i) gr[i]/=mx;
        }
        search(c,rows,t.data(),g.data(),WIDE,(ext-lo)/V,(hi-lo)/V,state.data(),&win[(size_t)lo/V],n/V,end.data(),w);
        for(int r=0;r<rows;++r) {
            const float *tr=&t[(size_t)r*WIDE],*gr=&g[(size_t)r*WIDE]; float a=0,e=0;
            for(int i=0;i<len;i+=V) { int wi=win[((size_t)r*n+lo+i)/V]; float p1=0,p2=0; for(int v=0;v<V;++v) { p1+=gr[i+v]*tr[i+v]*c.a[v][wi]; p2+=gr[i+v]*c.a2[v][wi]; } a+=p1; e+=p2; }
            code[(size_t)r*nb+b]=a>0&&e>0?scale_code(sc[(size_t)r]*a/e,base):k0[(size_t)r]; state[(size_t)r]=end[(size_t)r];
        }
    }
}
extern "C" float head_encode(const float* W,int rows,int n,uint8_t* out) {
    if(rows%32 || n%128) return 0;
    Code c; const size_t size=Q::matrix_bytes(n,rows,28); std::memset(out,0,size); const float base=scale_base(W,rows,n);
#pragma omp parallel for schedule(dynamic,1)
    for(int r0=0;r0<rows;r0+=16) {
        int m=std::min(16,rows-r0),nb=n/block,D=Q::chunk_dwords(28); std::vector<uint16_t> win; std::vector<uint8_t> code;
        encode(c,n,W+(size_t)r0*n,m,base,win,code); std::vector<uint32_t> bits((size_t)nb*D);
        for(int r=0;r<m;++r) {
            std::fill(bits.begin(),bits.end(),0u);
            for(int st=0;st<n/V;++st) { const uint32_t v=win[((size_t)r*n)/V+st]; for(int i=0;i<s;++i) { size_t at=(size_t)st*s+(s-1-i); bits[at>>5]|=((v>>i)&1u)<<(at&31); } }
            Q::write_row(out,n,rows,28,r0+r,&code[(size_t)r*nb],bits.data());
        }
    }
    return base*c.unit;
}
