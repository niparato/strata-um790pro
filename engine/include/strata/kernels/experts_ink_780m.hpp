// Inkling 2 Mini's routed experts in our trellis code (strata/quant/trellis.hpp) for a window of 1 to 8 rows on the Radeon 780M: src/kernels/780m/experts_trellis_ink.cu.
//
// An expert is one piece of memory: gate, up (1152 rows of 2304 each) and down (2304 rows of 1152), every matrix as trellis.hpp lays it out, then four floats: the bases of gate, up and down, and 0.
#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::kernels {

constexpr int kInkN = 2304, kInkFF = 1152, kInkTop = 8, kInkRows = 8, kInkEntries = kInkRows * kInkTop;

/// Bytes of an expert with gate and up in the format fg and down in fd (3 to 8, 25 to 28), without padding; 0: no such formats. Put experts at multiples of 128 bytes.
size_t ink_expert_bytes(int fg, int fd);

/// Which expert for which rows: expert g (0 .. groups - 1) for the entries start[g] .. start[g + 1] - 1, entry c is the activation row tok[c] and the place dst[c] = row * 8 + rank. Made and read on the device.
struct InkPlan780 {
    int32_t groups, entries, start[kInkEntries + 1], dst[kInkEntries], tok[kInkEntries];
    unsigned long long blob[kInkEntries];
};

struct InkExperts780 {
    int fg, fd;                            // formats of this layer
    const unsigned long long* blobs;       // the addresses of the layer's 128 experts (the table lies on the device)
    const int32_t* ids;                    // rows x 8: the chosen experts
    const float* weights;                  // rows x 8
    const void* xq;                        // rows x 2304 activations as q8_1 blocks {fp16 scale, fp16 (not read), int8[32]}
    InkPlan780* plan;                      // scratch
    void* hidden;                          // scratch, rows x 8 x 1296 bytes
    float* parts;                          // scratch, rows x 8 x 2304 floats: the experts' outputs
    float* out;                            // rows x 2304: their weighted sums, added in the order of the ranks
};
/// Four launches. false, with nothing launched: formats that are not compiled in (gate and up 5, 6, 26, 27, 28; down 5, 6, 7, 26, 27, 28) or a bad number of rows. Call strata::kernels::trellis_prepare() at loading time.
bool ink_experts_780m(int rows, const InkExperts780& a, void* stream);

}  // namespace strata::kernels
