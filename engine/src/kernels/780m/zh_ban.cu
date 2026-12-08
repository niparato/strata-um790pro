#include "strata/kernels/zh_ban.hpp"
#include <cuda_runtime.h>
#include <cfloat>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstring>

namespace strata::kernels {
namespace {
struct Table {
    int vocab = 0, words = 0;
    uint32_t* bits = nullptr;
    uint16_t* trans = nullptr;
    uint32_t* offsets = nullptr;
    uint8_t* bytes = nullptr;
    std::vector<uint16_t> ht;
    std::vector<uint32_t> ho;
    std::vector<uint8_t> hb;
    std::vector<int> prefix;
    bool enabled = true;
} table;
void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(std::string("zh ban: ") + cudaGetErrorString(e)); }
template<class T> void read(std::ifstream& f, std::vector<T>& v, size_t n) {
    v.resize(n);
    if (!f.read((char*)v.data(), n * sizeof(T))) throw std::runtime_error("zh ban: truncated file");
}
template<class T> void upload(T*& p, const std::vector<T>& v) {
    check(cudaMalloc((void**)&p, v.size() * sizeof(T)));
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
}
int advance(int s, int token) {
    if (s < 0) return -1;
    if (token < 0 || token >= table.vocab) throw std::runtime_error("zh ban: token outside vocabulary");
    for (unsigned i = table.ho[token]; i < table.ho[token + 1]; ++i) s = table.ht[s * 256 + table.hb[i]] & 0x7fff;
    return s;
}
__global__ void chain_state(int32_t* states, const int32_t* base, const int32_t* tok, bool first,
                            const uint16_t* trans, const uint32_t* offsets, const uint8_t* bytes) {
    int s = first ? base[0] : states[0];
    if (!first && s >= 0) {
        const int id = tok[0];
        for (unsigned i = offsets[id]; i < offsets[id + 1]; ++i) s = trans[s * 256 + bytes[i]] & 0x7fff;
    }
    states[0] = s;
}
__global__ void mask_logits(float* logits, int vocab, ZhMask m, const int32_t* ids) {
    const int t = blockIdx.y, s = m.states[t];
    if (s < 0) return;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += gridDim.x * blockDim.x) {
        const int id = ids ? ids[i] : i;
        if ((m.bits[(size_t)s * m.words + id / 32] >> (id % 32)) & 1) logits[(size_t)t * vocab + i] = -FLT_MAX;
    }
}
}
void zh_load(const char* path, int vocab) {
    if (!path || !*path || table.bits) return;
    std::ifstream f(path, std::ios::binary);
    struct Header { char magic[8]; uint32_t vocab, states, bytes, metadata; } h{};
    if (!f.read((char*)&h, sizeof h) || std::memcmp(h.magic, "ZHBAN001", 8) || h.vocab != (unsigned)vocab ||
        !h.states || h.states >= 0x8000 || h.bytes > (1u << 28) || h.metadata > (1u << 20))
        throw std::runtime_error("zh ban: invalid file or vocabulary");
    f.seekg(h.metadata, std::ios::cur);
    read(f, table.ht, (size_t)h.states * 256);
    read(f, table.ho, (size_t)vocab + 1);
    read(f, table.hb, h.bytes);
    std::vector<uint32_t> bits;
    table.vocab = vocab; table.words = (vocab + 31) / 32;
    read(f, bits, (size_t)h.states * table.words);
    if (table.ho.front() || table.ho.back() != h.bytes) throw std::runtime_error("zh ban: invalid offsets");
    for (int i = 0; i < vocab; ++i) if (table.ho[i] > table.ho[i + 1]) throw std::runtime_error("zh ban: unordered offsets");
    for (auto t : table.ht) if ((t & 0x7fff) >= h.states) throw std::runtime_error("zh ban: invalid transition");
    upload(table.bits, bits); upload(table.trans, table.ht); upload(table.offsets, table.ho); upload(table.bytes, table.hb);
}
void zh_request(bool enabled) { table.enabled = enabled; table.prefix.clear(); }
int zh_prefix(int64_t pos) {
    if (!table.bits || !table.enabled) return -1;
    return pos >= 0 && (size_t)pos < table.prefix.size() ? table.prefix[(size_t)pos] : 0;
}
void zh_note(const int32_t* tokens, int n, int64_t pos) {
    if (!table.bits || pos < 0) return;
    int s = zh_prefix(pos);
    if ((size_t)(pos + n + 1) > table.prefix.size()) table.prefix.resize(pos + n + 1, 0);
    for (int t = 0; t < n; ++t) table.prefix[pos + t + 1] = s = advance(s, tokens[t]);
}
ZhContext::~ZhContext() { if (host_) cudaFreeHost(host_); if (device_) cudaFree(device_); }
void ZhContext::init(int rows) {
    if (!table.bits || host_) return;
    check(cudaHostAlloc((void**)&host_, rows * sizeof(int32_t), cudaHostAllocMapped));
    check(cudaHostGetDevicePointer((void**)&mapped_, host_, 0));
    check(cudaMalloc((void**)&device_, rows * sizeof(int32_t)));
    for (int i = 0; i < rows; ++i) host_[i] = -1;
}
void ZhContext::stage(const int32_t* tokens, int n, int64_t pos) {
    if (!host_) return;
    zh_note(tokens, n, pos);
    for (int t = 0; t < n; ++t) host_[t] = zh_prefix(pos + t + 1);
}
void ZhContext::stage_prefix(int state) { if (host_) host_[0] = state; }
void ZhContext::chain(const int32_t* tok, bool first, void* stream) {
    if (host_) chain_state<<<1, 1, 0, (cudaStream_t)stream>>>(device_, mapped_, tok, first, table.trans, table.offsets, table.bytes);
}
ZhMask ZhContext::mask(int row) const { return {table.bits, mapped_ ? mapped_ + row : nullptr, table.words}; }
void ZhContext::apply(float* logits, int rows, int vocab, const int32_t* ids, void* stream, bool chained) const {
    if (!host_) return;
    ZhMask m = mask(); if (chained) m.states = device_;
    mask_logits<<<dim3(32, rows), 256, 0, (cudaStream_t)stream>>>(logits, vocab, m, ids);
}
}
