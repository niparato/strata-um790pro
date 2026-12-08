// Exact Cholesky GPTQ and Hessian-weighted Q5_K / Q6_K quantizer (MIT).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <thread>
#include <vector>
static inline int nearest_int(float fval) { float val=fval+12582912.f; int i; memcpy(&i,&val,sizeof(int)); return (i&0x007fffff)-0x00400000; }
static inline uint16_t fp32_to_fp16(float f) { _Float16 h=(_Float16)f; uint16_t u; memcpy(&u,&h,2); return u; }
static inline float fp16_to_fp32(uint16_t u) { _Float16 h; memcpy(&h,&u,2); return (float)h; }
#pragma pack(push,1)
struct block_q8_0 { uint16_t d; int8_t qs[32]; };
struct block_q4_K { uint16_t d,dmin; uint8_t scales[12],qs[128]; };
struct block_q5_K { uint16_t d,dmin; uint8_t scales[12],qh[32],qs[128]; };
struct block_q6_K { uint8_t ql[128],qh[64]; int8_t scales[16]; uint16_t d; };
#pragma pack(pop)
static_assert(sizeof(block_q8_0)==34 && sizeof(block_q5_K)==176 && sizeof(block_q6_K)==210);
static inline void get_scale_min_k4(int j,const uint8_t* q,uint8_t* d,uint8_t* m) {
    if(j<4) { *d=q[j]&63; *m=q[j+4]&63; }
    else { *d=(q[j+4]&0xF)|((q[j-4]>>6)<<4); *m=(q[j+4]>>4)|((q[j]>>6)<<4); }
}
static float make_qkx2_quants(int n,int nmax,const float* x,const float* weights,uint8_t* L,float* the_min,uint8_t* Laux,float rmin,float rdelta,int nstep) {
    float mn=x[0],mx=x[0],sum_w=weights[0],sum_x=sum_w*x[0];
    for(int i=1;i<n;++i) { if(x[i]<mn) mn=x[i]; if(x[i]>mx) mx=x[i]; float w=weights[i]; sum_w+=w; sum_x+=w*x[i]; }
    if(mn>0) mn=0;
    if(mx==mn) { for(int i=0;i<n;++i) L[i]=0; *the_min=-mn; return 0.f; }
    float iscale=nmax/(mx-mn),scale=1.f/iscale,best_error=0.f;
    for(int i=0;i<n;++i) { int l=std::max(0,std::min(nmax,nearest_int(iscale*(x[i]-mn)))); L[i]=(uint8_t)l; float diff=scale*l+mn-x[i]; best_error+=weights[i]*diff*diff; }
    for(int is=0;is<=nstep;++is) {
        iscale=(rmin+rdelta*is+nmax)/(mx-mn); float sum_l=0,sum_l2=0,sum_xl=0;
        for(int i=0;i<n;++i) { int l=std::max(0,std::min(nmax,nearest_int(iscale*(x[i]-mn)))); Laux[i]=(uint8_t)l; float w=weights[i]; sum_l+=w*l; sum_l2+=w*l*l; sum_xl+=w*l*x[i]; }
        float D=sum_w*sum_l2-sum_l*sum_l;
        if(D>0) {
            float ts=(sum_w*sum_xl-sum_x*sum_l)/D,tm=(sum_l2*sum_x-sum_l*sum_xl)/D;
            if(tm>0) { tm=0; ts=sum_xl/sum_l2; }
            float cur=0; for(int i=0;i<n;++i) { float diff=ts*Laux[i]+tm-x[i]; cur+=weights[i]*diff*diff; }
            if(cur<best_error) { memcpy(L,Laux,n); best_error=cur; scale=ts; mn=tm; }
        }
    }
    *the_min=-mn; return scale;
}
static float make_qx_quants_w(int n,int nmax,const float* x,const float* weights,int8_t* L) {
    float mx=0,amax=0;
    for(int i=0;i<n;++i) { float ax=fabsf(x[i]); if(ax>amax) { amax=ax; mx=x[i]; } }
    if(amax<1e-15f) { memset(L,0,n); return 0.f; }
    float iscale=-nmax/mx,sumlx=0,suml2=0;
    for(int i=0;i<n;++i) { int l=std::max(-nmax,std::min(nmax-1,nearest_int(iscale*x[i]))); L[i]=(int8_t)(l+nmax); float w=weights[i]; sumlx+=w*x[i]*l; suml2+=w*l*l; }
    float scale=suml2>0?sumlx/suml2:0.f, best=scale*sumlx;
    for(int is=-9;is<=9;++is) {
        if(is==0) continue; iscale=-(nmax+0.1f*is)/mx; sumlx=suml2=0;
        for(int i=0;i<n;++i) { int l=std::max(-nmax,std::min(nmax-1,nearest_int(iscale*x[i]))); float w=weights[i]; sumlx+=w*x[i]*l; suml2+=w*l*l; }
        if(suml2>0 && sumlx*sumlx>best*suml2) { for(int i=0;i<n;++i) { int l=std::max(-nmax,std::min(nmax-1,nearest_int(iscale*x[i]))); L[i]=(int8_t)(l+nmax); } scale=sumlx/suml2; best=scale*sumlx; }
    }
    return scale;
}
extern "C" void dequant_q8_0(const uint8_t* src,float* dst,int64_t n_blocks_32,int n_threads) {
    auto* in=(const block_q8_0*)src; std::vector<std::thread> ts;
    for(int t=0;t<n_threads;++t) ts.emplace_back([=]() { int64_t a=n_blocks_32*t/n_threads,b=n_blocks_32*(t+1)/n_threads; for(int64_t i=a;i<b;++i) { float d=fp16_to_fp32(in[i].d); float* o=dst+i*32; for(int j=0;j<32;++j) o[j]=d*in[i].qs[j]; } });
    for(auto& th:ts) th.join();
}
extern "C" void gptq_q6_K_matrix(float* __restrict__ W,int n_out,int n_in,const float* __restrict__ U,const float* __restrict__ h_diag,uint8_t* __restrict__ dst,int n_threads) {
    const int nsb=n_in/256; auto* out=(block_q6_K*)dst; std::vector<std::thread> ts;
    for(int t=0;t<n_threads;++t) ts.emplace_back([=]() {
        int r0=n_out*t/n_threads,r1=n_out*(t+1)/n_threads; int8_t L[256]; float scales[16],err[256],wsub[16];
        for(int r=r0;r<r1;++r) { float* w=W+(size_t)r*n_in;
            for(int sb=0;sb<nsb;++sb) { const int b=sb*256; block_q6_K* y=&out[(size_t)r*nsb+sb]; float max_scale=0,max_abs=0;
                for(int ib=0;ib<16;++ib) { for(int i=0;i<16;++i) wsub[i]=h_diag[b+16*ib+i]+1e-12f; scales[ib]=make_qx_quants_w(16,32,w+b+16*ib,wsub,L+16*ib); if(fabsf(scales[ib])>max_abs) { max_abs=fabsf(scales[ib]); max_scale=scales[ib]; } }
                if(max_abs<1e-15f) { memset(y,0,sizeof(block_q6_K)); for(int j=0;j<256;++j) { err[j]=w[b+j]/U[(size_t)(b+j)*n_in+(b+j)]; w[b+j]=0.f; } }
                else {
                    float iscale=-128.f/max_scale; y->d=fp32_to_fp16(1.f/iscale); float d0=fp16_to_fp32(y->d);
                    for(int ib=0;ib<16;++ib) y->scales[ib]=(int8_t)std::max(-128,std::min(127,nearest_int(iscale*scales[ib])));
                    for(int j=0;j<256;++j) { float d=d0*y->scales[j>>4],val=w[b+j]; int q=0; float what=0.f; if(d!=0.f) { q=std::max(-32,std::min(31,nearest_int(val/d))); what=d*q; } L[j]=(int8_t)(q+32); w[b+j]=what; const float* urow=U+(size_t)(b+j)*n_in; float e=(val-what)/urow[b+j]; err[j]=e; for(int k=j+1;k<256;++k) w[b+k]-=e*urow[b+k]; }
                    uint8_t *ql=y->ql,*qh=y->qh;
                    for(int j=0;j<256;j+=128) { for(int l=0;l<32;++l) { uint8_t q1=L[j+l]&0xF,q2=L[j+l+32]&0xF,q3=L[j+l+64]&0xF,q4=L[j+l+96]&0xF; ql[l]=q1|(q3<<4); ql[l+32]=q2|(q4<<4); qh[l]=(L[j+l]>>4)|((L[j+l+32]>>4)<<2)|((L[j+l+64]>>4)<<4)|((L[j+l+96]>>4)<<6); } ql+=64; qh+=32; }
                }
                if(b+256<n_in) for(int j=0;j<256;++j) { float e=err[j]; const float* urow=U+(size_t)(b+j)*n_in; for(int k=b+256;k<n_in;++k) w[k]-=e*urow[k]; }
            }
        }
    });
    for(auto& th:ts) th.join();
}
extern "C" void gptq_q4_K_matrix(float* __restrict__ W,int n_out,int n_in,const float* __restrict__ U,const float* __restrict__ h_diag,uint8_t* __restrict__ dst,int n_threads) {
    const int nsb=n_in/256; auto* out=(block_q4_K*)dst; std::vector<std::thread> ts;
    for(int t=0;t<n_threads;++t) ts.emplace_back([=]() {
        int r0=n_out*t/n_threads,r1=n_out*(t+1)/n_threads; uint8_t L[256],Laux[32]; float mins[8],scales[8],wsub[32],err[256];
        for(int r=r0;r<r1;++r) { float* w=W+(size_t)r*n_in;
            for(int sb=0;sb<nsb;++sb) { const int b=sb*256; block_q4_K* y=&out[(size_t)r*nsb+sb]; float max_scale=0,max_min=0;
                for(int j=0;j<8;++j) { for(int l=0;l<32;++l) wsub[l]=h_diag[b+32*j+l]+1e-12f; scales[j]=make_qkx2_quants(32,15,w+b+32*j,wsub,L+32*j,&mins[j],Laux,-0.5f,0.1f,15); if(scales[j]>max_scale) max_scale=scales[j]; if(mins[j]>max_min) max_min=mins[j]; }
                float inv_s=max_scale>0?63.f/max_scale:0.f,inv_m=max_min>0?63.f/max_min:0.f;
                for(int j=0;j<8;++j) { uint8_t ls=(uint8_t)std::max(0,std::min(63,nearest_int(inv_s*scales[j]))),lm=(uint8_t)std::max(0,std::min(63,nearest_int(inv_m*mins[j]))); if(j<4) { y->scales[j]=ls; y->scales[j+4]=lm; } else { y->scales[j+4]=(ls&0xF)|((lm&0xF)<<4); y->scales[j-4]|=((ls>>4)<<6); y->scales[j]|=((lm>>4)<<6); } }
                y->d=fp32_to_fp16(max_scale/63.f); y->dmin=fp32_to_fp16(max_min/63.f); float d_sub[8],dm_sub[8];
                for(int j=0;j<8;++j) { uint8_t sc,m; get_scale_min_k4(j,y->scales,&sc,&m); d_sub[j]=fp16_to_fp32(y->d)*sc; dm_sub[j]=fp16_to_fp32(y->dmin)*m; }
                for(int j=0;j<256;++j) { int g=j>>5; float d=d_sub[g],dm=dm_sub[g],val=w[b+j]; int q=0; float what=-dm; if(d!=0.f) { q=std::max(0,std::min(15,nearest_int((val+dm)/d))); what=d*q-dm; } L[j]=(uint8_t)q; w[b+j]=what; const float* urow=U+(size_t)(b+j)*n_in; float e=(val-what)/urow[b+j]; err[j]=e; for(int k=j+1;k<256;++k) w[b+k]-=e*urow[b+k]; }
                uint8_t* ql=y->qs; for(int n=0;n<256;n+=64) { for(int j=0;j<32;++j) ql[j]=(uint8_t)((L[n+j]&0xF)|((L[n+j+32]&0xF)<<4)); ql+=32; }
                if(b+256<n_in) for(int j=0;j<256;++j) { float e=err[j]; const float* urow=U+(size_t)(b+j)*n_in; for(int k=b+256;k<n_in;++k) w[k]-=e*urow[k]; }
            }
        }
    });
    for(auto& th:ts) th.join();
}
extern "C" void gptq_q5_K_matrix(float* __restrict__ W,int n_out,int n_in,const float* __restrict__ U,const float* __restrict__ h_diag,uint8_t* __restrict__ dst,int n_threads) {
    const int nsb=n_in/256; auto* out=(block_q5_K*)dst; std::vector<std::thread> ts;
    for(int t=0;t<n_threads;++t) ts.emplace_back([=]() {
        int r0=n_out*t/n_threads,r1=n_out*(t+1)/n_threads; uint8_t L[256],Laux[32]; float mins[8],scales[8],wsub[32],err[256];
        for(int r=r0;r<r1;++r) { float* w=W+(size_t)r*n_in;
            for(int sb=0;sb<nsb;++sb) { const int b=sb*256; block_q5_K* y=&out[(size_t)r*nsb+sb]; float max_scale=0,max_min=0;
                for(int j=0;j<8;++j) { for(int l=0;l<32;++l) wsub[l]=h_diag[b+32*j+l]+1e-12f; scales[j]=make_qkx2_quants(32,31,w+b+32*j,wsub,L+32*j,&mins[j],Laux,-0.5f,0.1f,15); if(scales[j]>max_scale) max_scale=scales[j]; if(mins[j]>max_min) max_min=mins[j]; }
                float inv_s=max_scale>0?63.f/max_scale:0.f, inv_m=max_min>0?63.f/max_min:0.f;
                for(int j=0;j<8;++j) { uint8_t ls=(uint8_t)std::max(0,std::min(63,nearest_int(inv_s*scales[j]))),lm=(uint8_t)std::max(0,std::min(63,nearest_int(inv_m*mins[j]))); if(j<4) { y->scales[j]=ls; y->scales[j+4]=lm; } else { y->scales[j+4]=(ls&0xF)|((lm&0xF)<<4); y->scales[j-4]|=((ls>>4)<<6); y->scales[j]|=((lm>>4)<<6); } }
                y->d=fp32_to_fp16(max_scale/63.f); y->dmin=fp32_to_fp16(max_min/63.f); float d_sub[8],dm_sub[8];
                for(int j=0;j<8;++j) { uint8_t sc,m; get_scale_min_k4(j,y->scales,&sc,&m); d_sub[j]=fp16_to_fp32(y->d)*sc; dm_sub[j]=fp16_to_fp32(y->dmin)*m; }
                for(int j=0;j<256;++j) { int g=j>>5; float d=d_sub[g],dm=dm_sub[g],val=w[b+j]; int q=0; float what=-dm; if(d!=0.f) { q=std::max(0,std::min(31,nearest_int((val+dm)/d))); what=d*q-dm; } L[j]=(uint8_t)q; w[b+j]=what; const float* urow=U+(size_t)(b+j)*n_in; float e=(val-what)/urow[b+j]; err[j]=e; for(int k=j+1;k<256;++k) w[b+k]-=e*urow[b+k]; }
                memset(y->qh,0,32); uint8_t m1=1,m2=2,*ql=y->qs;
                for(int n=0;n<256;n+=64) { for(int j=0;j<32;++j) { int l1=L[n+j]; if(l1>15) { l1-=16; y->qh[j]|=m1; } int l2=L[n+j+32]; if(l2>15) { l2-=16; y->qh[j]|=m2; } ql[j]=(uint8_t)(l1|(l2<<4)); } m1<<=2; m2<<=2; ql+=32; }
                if(b+256<n_in) for(int j=0;j<256;++j) { float e=err[j]; const float* urow=U+(size_t)(b+j)*n_in; for(int k=b+256;k<n_in;++k) w[k]-=e*urow[k]; }
            }
        }
    });
    for(auto& th:ts) th.join();
}
