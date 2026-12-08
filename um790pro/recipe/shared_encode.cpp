// Hessian-weighted shared-expert encoder.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
static inline uint16_t f32_to_f16(float f) { _Float16 h=(_Float16)f; uint16_t u; std::memcpy(&u,&h,2); return u; }
static inline float f16_to_f32(uint16_t u) { _Float16 h; std::memcpy(&h,&u,2); return (float)h; }
static inline int nearest_i(float v) { return v>=0.f?(int)(v+0.5f):(int)(v-0.5f); }
extern "C" void gptq_sh5_matrix(const float* W_in,int rows,int cols,const float* U,const float* hd,uint8_t* dst_q8,float* W_out,int nthreads) {
    const int nblk=cols/32; const size_t row_bytes=(size_t)nblk*34;
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for(int r=0;r<rows;++r) {
        float row[2048]; std::memcpy(row,W_in+(size_t)r*cols,(size_t)cols*sizeof(float)); uint8_t* out=dst_q8+(size_t)r*row_bytes;
        for(int b=0;b<nblk;++b) {
            const int c0=b*32; float x[32],w[32],amax=0.f,mx=0.f;
            for(int j=0;j<32;++j) { x[j]=row[c0+j]; w[j]=hd?hd[c0+j]:1.f; const float ax=std::fabs(x[j]); if(ax>amax) { amax=ax; mx=x[j]; } }
            int8_t best_q[32]; float best_scale=0.f;
            if(amax<1e-15f) std::memset(best_q,0,32);
            else {
                float best_obj=-1.f;
                for(int is=-12;is<=12;++is) {
                    const float iscale=-(16.f+0.1f*(float)is)/mx; double sumlx=0.0,suml2=0.0; int8_t qt[32];
                    for(int j=0;j<32;++j) { int q=nearest_i(iscale*x[j]); if(q< -16) q=-16; if(q>15) q=15; qt[j]=(int8_t)q; const double wj=(double)w[j]; sumlx+=wj*(double)x[j]*(double)q; suml2+=wj*(double)(q*q); }
                    if(suml2>0.0) { const float d_try=f16_to_f32(f32_to_f16((float)(sumlx/suml2))); const float obj=(float)(2.0*(double)d_try*sumlx-(double)d_try*(double)d_try*suml2); if(obj>best_obj) { best_obj=obj; best_scale=d_try; std::memcpy(best_q,qt,32); } }
                }
            }
            const uint16_t dh=f32_to_f16(best_scale); const float d=f16_to_f32(dh); const float inv_d=(std::fabs(d)>1e-20f)?(1.f/d):0.f; float err_blk[32];
            for(int j=0;j<32;++j) {
                const int col=c0+j; const float val=row[col]; int q=(inv_d!=0.f)?nearest_i(val*inv_d):0; if(q< -16) q=-16; if(q>15) q=15; best_q[j]=(int8_t)q; const float dq=d*(float)q;
                if(W_out) W_out[(size_t)r*cols+col]=dq;
                if(U) { const float u_jj=U[(size_t)col*cols+col]; const float e=(val-dq)/u_jj; err_blk[j]=e; const float* urow=U+(size_t)col*cols; for(int k=j+1;k<32;++k) row[c0+k]-=e*urow[c0+k]; }
            }
            if(U && c0+32<cols) for(int j=0;j<32;++j) { const float e=err_blk[j]; const float* urow=U+(size_t)(c0+j)*cols; for(int k=c0+32;k<cols;++k) row[k]-=e*urow[k]; }
            uint8_t* bp=out+(size_t)b*34; std::memcpy(bp,&dh,2); std::memcpy(bp+2,best_q,32);
        }
    }
}
