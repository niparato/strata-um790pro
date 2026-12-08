#pragma once
#include <cstdint>

namespace strata::kernels {
struct ZhMask {
    const uint32_t* bits = nullptr;
    const int32_t* states = nullptr;
    int words = 0;
};
// Loaded before graph capture. A missing/invalid explicitly requested file is fatal.
void zh_load(const char* path, int vocab);
void zh_request(bool enabled);
void zh_note(const int32_t* tokens, int n, int64_t pos);
int zh_prefix(int64_t pos);

class ZhContext {
public:
    ~ZhContext();
    void init(int rows);
    void stage(const int32_t* tokens, int n, int64_t pos);
    void stage_prefix(int state);
    // MTP: initial prefix is already after its anchor; later steps consume tok[0].
    void chain(const int32_t* tok, bool first, void* stream);
    ZhMask mask(int row = 0) const;
    void apply(float* logits, int rows, int vocab, const int32_t* ids, void* stream, bool chained = false) const;
private:
    int32_t *host_ = nullptr, *mapped_ = nullptr, *device_ = nullptr;
};
}
