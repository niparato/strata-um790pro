#include "strata/kernels/zh_ban.hpp"
#include <cuda_runtime.h>
#include <cfloat>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace strata::kernels;
static void ck(cudaError_t e) { if(e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
int main(int argc, char** argv) {
    if(argc != 2) return 2;
    std::ifstream f(argv[1], std::ios::binary);
    struct Header { char magic[8]; uint32_t vocab, states, bytes, meta; } h{};
    f.read((char*)&h, sizeof h); f.seekg(h.meta, std::ios::cur);
    std::vector<uint16_t> tr(h.states * 256);
    std::vector<uint32_t> offsets(h.vocab + 1), bits((size_t)h.states * ((h.vocab+31)/32));
    std::vector<uint8_t> bytes(h.bytes);
    f.read((char*)tr.data(), tr.size()*2); f.read((char*)offsets.data(), offsets.size()*4);
    f.read((char*)bytes.data(), bytes.size()); f.read((char*)bits.data(), bits.size()*4);
    if(!f) return 2;
    zh_load(argv[1], h.vocab);
    ZhContext c; c.init(8);
    std::vector<float> in((size_t)8*h.vocab), out(in.size());
    for(size_t i=0;i<in.size();++i) in[i] = i%3 == 0 ? 1e30f : i%3 == 1 ? -1e30f : (float)(i%300);
    float* d=nullptr; ck(cudaMalloc((void**)&d,in.size()*4));
    long long checked=0;
    for(unsigned s=0;s<h.states;++s) {
        c.stage_prefix(s); c.chain(nullptr,true,nullptr);
        ck(cudaMemcpy(d,in.data(),h.vocab*4,cudaMemcpyHostToDevice));
        c.apply(d,1,h.vocab,nullptr,nullptr,true);
        ck(cudaMemcpy(out.data(),d,h.vocab*4,cudaMemcpyDeviceToHost));
        for(unsigned i=0;i<h.vocab;++i) {
            float want = (bits[(size_t)s*((h.vocab+31)/32)+i/32]>>(i%32)&1) ? -FLT_MAX : in[i];
            if(out[i]!=want) { std::cerr<<"mask mismatch "<<s<<" "<<i<<"\n"; return 1; }
            ++checked;
        }
    }
    int32_t tok[8];
    for(int n=1;n<=8;++n) {
        for(int t=0;t<n;++t) tok[t]=(int)((h.vocab-1-t*7127)%h.vocab);
        zh_request(true); c.stage(tok,n,0);
        ck(cudaMemcpy(d,in.data(),n*(size_t)h.vocab*4,cudaMemcpyHostToDevice));
        c.apply(d,n,h.vocab,nullptr,nullptr);
        ck(cudaMemcpy(out.data(),d,n*(size_t)h.vocab*4,cudaMemcpyDeviceToHost));
        int s=0;
        for(int t=0;t<n;++t) {
            for(unsigned j=offsets[tok[t]];j<offsets[tok[t]+1];++j) s=tr[s*256+bytes[j]]&0x7fff;
            for(unsigned i=0;i<h.vocab;++i) {
                size_t at=(size_t)t*h.vocab+i;
                float want=(bits[(size_t)s*((h.vocab+31)/32)+i/32]>>(i%32)&1) ? -FLT_MAX : in[at];
                if(out[at]!=want) return 1;
                ++checked;
            }
        }
        zh_request(false); c.stage(tok,n,0);
        ck(cudaMemcpy(d,in.data(),n*(size_t)h.vocab*4,cudaMemcpyHostToDevice));
        c.apply(d,n,h.vocab,nullptr,nullptr);
        ck(cudaMemcpy(out.data(),d,n*(size_t)h.vocab*4,cudaMemcpyDeviceToHost));
        if(std::memcmp(in.data(),out.data(),n*(size_t)h.vocab*4)) return 1;
    }
    ck(cudaFree(d));
    std::cout<<"PASS "<<h.states<<" prefix states, rows 1..8, "<<checked<<" exact logits; off byte-identical\n";
}
