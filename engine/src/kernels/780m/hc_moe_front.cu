// HC producers precede their consumers; each chain preloads before its wait.
#define HC_DEVICE_ONLY
#include "hc_trellis.cu"
#undef HC_DEVICE_ONLY
#define FRONT_DEVICE_ONLY
#include "moe_front.cu"
#undef FRONT_DEVICE_ONLY

namespace trellis780m {
template<int FD, int FU, int F, int RF = 0>
__global__ void __launch_bounds__(512) hc_moe_front(const hc::Args h, const front::Args f) {
    const int blocks = hc::WRITE + h.hidden / 32 + hc::UP;
    if (blockIdx.x < blocks) hc::hc_body<FD,FU,1,true,true>(h);
    else front::moe_front_body<F,1,true,RF,512>(f, blockIdx.x - blocks);
}
void hc_moe_front_launch(const hc::Args& h, const front::Args& f, int format, cudaStream_t st) {
    const int blocks = hc::WRITE + h.hidden / 32 + hc::UP + front::BLOCKS;
    if (f.router_base > 0) {
        if (format == 6) hc_moe_front<6,7,6,8><<<blocks,512,0,st>>>(h,f);
        else hc_moe_front<5,6,5,8><<<blocks,512,0,st>>>(h,f);
    } else {
        if (format == 6) hc_moe_front<6,7,6><<<blocks,512,0,st>>>(h,f);
        else hc_moe_front<5,6,5><<<blocks,512,0,st>>>(h,f);
    }
}
}
