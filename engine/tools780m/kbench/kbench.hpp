// kbench - one decode kernel family at a time, on the real weights of the GGUF (Radeon 780M, gfx1103).
//
// A NEW KERNEL is one file in variants/: write the kernel, register it, run ./build.sh. It is then timed interleaved
// with Strata's own paths and compared with the host reference. Example: variants/q8_row.cu.
//
//     static bool go(const kb::MmvqStep& s) { for (...) my_kernel<<<...>>>(...); return true; }
//     static kb::Register r({.name = "mine", .only = "qkv,ssm_out", .mmvq = go});
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace kb {

struct Mat {            // y = W x for one GGUF matrix: n_out rows of n_in values
    int type, n_in, n_out;   // ggml type id: 8 Q8_0, 13 Q5_K, 14 Q6_K, 16 IQ2_XXS, 22 IQ2_S, 42 Q2_0
    size_t bytes;
    const void* gguf;        // device: the file's bytes
    const void* w;           // device: what the variant's pack() made of them (== gguf without pack)
    float* y;                // device: column j at y + j * n_out
};

// The matrices one launch site reads with the same activations (gate + up of the shared expert, k + v of the attention;
// everything else has one matrix). One launch may take them all.
struct MmvqStep {
    const Mat* m;
    int n_mat, ncols, layer;
    const float* x;          // device: ncols x n_in, the activations before quantization
    const void* xq;          // device: their q8_1 image, n_in / 32 blocks a column: {fp16 d, fp16 sum of the floats, int8 q[32]}
    void* stream;
};

// One hyper-connection read (strata/kernels/fused_gr.hpp has the formulas). R, bo_prev, inj_prev, mixed ... hold `rows` rows.
struct HcStep {
    int rows, layer, half;
    float *R;                // rows x 4 x 2560, updated in place: R += bo_prev * 2 sigmoid(inj_prev / 4)
    const float *bo_prev, *inj_prev;          // rows x 2560, rows x 4
    const float* norm;                        // 4 x 2560
    const void *down, *up;                    // the file's Q8_0: 320 rows of 10240, 10240 rows of 320
    const void *w_down, *w_up;                // what pack() made of them
    const void* next;                         // w_down of the read after this one, or null: a launch may load its first bytes ahead
    const uint16_t *down_bf16, *up_bf16;      // the packer's rounding of the same matrices
    const uint16_t* inject;                   // BF16, 4 rows of 10240
    float *lo, *rs, *inject_out, *mixed;      // out: rows x 320, rows x 4, rows x 4, rows x 2560
    float* scratch;                           // rows x 4 x 2560 floats
    void *mixed_q8, *q8_cnt;                  // optional out (STRATA_QFUSE): mixed's q8_1 image, 80 zeroed counters
    unsigned long long* stamps;               // null, or 4 slots for strata::kernels::gpu_stamp: [1] after the norm, [2] after down
    void* stream;
};

// The MoE block beside its routed experts: the router (512 BF16 rows) and its ten experts, the shared expert's gate value, and
// the shared expert. `out` is before that gate is applied (the engine's combine does it).
struct MoeStep {
    int rows, layer;
    const float* x;                           // rows x 2560
    const void* xq;                           // its q8_1 image
    const uint16_t *router, *gate_inp;        // BF16: 512 rows of 2560, one row
    const void *gate, *up, *down;             // the file's Q8_0: 640 rows of 2560 (two), 2560 rows of 640
    const void *w_gate, *w_up, *w_down;       // what pack() made of them
    float *logits, *weights, *g, *out;        // out: rows x 512, rows x 10, rows, rows x 2560
    int32_t* ids;                             // out: rows x 10
    float *gate_out, *up_out;                 // scratch: rows x 640 each
    void* hq;                                 // scratch: rows x 20 q8_1 blocks
    float* scratch;                           // rows x 8192 floats
    unsigned* count;                          // 80 zeroed counters
    void* stream;
};

// The routed experts of one layer, as the engine's all-resident plan hands them over: group g is one expert's blob
// [gate | up | down] at grp_ptr[g]; its entries grp_start[g] .. grp_start[g + 1] read row ent_tok[e]'s activations and
// write row ent_dst[e] of `out`. Every array is on the device, and so is the group count: a launch is sized for `cap`.
struct ExpStep {
    int gate_type, up_type, down_type, n_embd, n_ff;
    size_t up_off, down_off, blob_bytes;
    int rows, cap, layer;                     // cap = rows * 10 = the entries; n_groups <= cap
    int phase;                                // 0 all; timing of a part: 1 gate/up until the quantized h, 2 down
    const unsigned long long* grp_ptr;
    const int32_t *grp_start, *n_groups, *ent_dst, *ent_tok;
    const float* x;
    const void* xq;                           // rows x 80 q8_1 blocks
    void* scratch;                            // native_expert_scratch_bytes(cap, n_ff)
    float* out;                               // cap x 2560
    void* stream;
};

// A launch function only launches on `stream`: no waiting, no allocation, no copies (it is recorded into a graph, as the
// engine does). It returns false when it does not cover this shape, type or row count. Set the one or ones that apply.
struct Variant {
    std::string name;
    std::string only;                         // comma-separated case names; empty = every case of its kind
    std::function<bool(const MmvqStep&)> mmvq;
    std::function<bool(const HcStep&)> hc;
    std::function<bool(const ExpStep&)> experts;
    std::function<bool(const MoeStep&)> moe;
    // optional: another arrangement of one matrix's bytes / of one expert's blob, made on the host at load time
    std::function<std::vector<uint8_t>(const Mat&, const uint8_t* gguf)> pack;
    std::function<std::vector<uint8_t>(const ExpStep& layout, const uint8_t* blob)> pack_blob;
    std::function<void()> enter;              // runs before each use outside the timed part (Strata's switches: environment)
    std::function<void(const Mat&)> load, unload;   // a matrix has been uploaded / is about to be freed
    bool bf16 = false;                        // hyper-connections: reads the BF16 rounding, so its deviation is judged by "default", not "hc_q8"
    bool image = false;                       // hyper-connections: writes mixed_q8 (checked: the bytes the engine's quantizer makes of `mixed`)
};

std::vector<Variant>& variants();
struct Register {
    explicit Register(Variant v) { variants().push_back(std::move(v)); }
};

}  // namespace kb
