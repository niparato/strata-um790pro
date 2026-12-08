#pragma once
#include "strata/kernels/fused_gr.hpp"

namespace strata::kernels {
bool hc_780m_pack(const void* weights, int n_in, int n_out);
void hc_780m_unpack(const void* weights);
bool hc_780m_read(const FusedGrArgs* a, int rows, float* scratch, void* stream,
                  unsigned long long* stamps, int stamp_i0, bool& q8);

/// A half layer's matrices in the trellis code (strata/quant/trellis.hpp), on the device: `down` has `hidden` rows (64 to the compiled HC rank, a multiple of 64) of hc*n_embd inputs in the format fd, `up` hc*n_embd rows of `hidden` inputs in the format fu.
struct HcTrellis { const void *down, *up; int hidden, fd, fu; float base_d, base_u; };
/// From now on hc_780m_read takes them for the half layer whose Q8_0 matrices are at q8_down and q8_up, in one launch (src/kernels/780m/hc_trellis.cu). At loading time, before any graph is captured; the matrices stay the caller's.
/// false: formats (fd 6 or 8, fu 8) or a size that are not compiled in.
bool hc_780m_trellis(const void* q8_down, const void* q8_up, const HcTrellis& m);
bool hc_trellis_takes(const HcTrellis& m);
/// Call hc_trellis_takes before graph capture to initialize tables. Scratch has rows*hc*n_embd floats, is 128-byte aligned, and is exclusive to this invocation until its stream completes. If lo is non-null, its first hidden entries per compiled-HC-rank row are written.
void hc_trellis_read(const FusedGrArgs& a, int rows, float* scratch, void* stream, const HcTrellis& m);
}
