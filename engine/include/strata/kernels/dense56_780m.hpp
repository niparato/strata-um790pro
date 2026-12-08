// The dense Q5_K and Q6_K products of a decode window on the Radeon 780M: src/kernels/780m/dense56.cu.
//
// STRATA_780M_DENSE56=1 (default off; gfx1103 only). A matrix is packed once, at load time, into a second copy of the same bytes in
// another order; native_mmvq on the original pointer then reads that copy. The GGUF blocks stay for the prompt path.
// Integer dot products and scales are those of the format, the float sums are taken in another order than the
// native kernels do: not the same last bits, every column of a call is the same bits for any number of columns.
#pragma once
#include <string>

namespace strata::kernels {

struct Dense56Out { const void* weights; float* y; int n_out; };
#if defined(STRATA_780M)
bool dense56_enabled();
/// Packs one matrix of GGUF blocks on the device. false: switched off, another type, n_in not a multiple of 512, or no memory.
bool dense56_pack(int ggml_type, const void* weights, int n_in, int n_out);
/// STRATA_780M_TRELLIS=<file> (made by quant/fn/tie_dense.py of the parent repository): matrices in our own trellis code (strata/quant/trellis.hpp) that take the place of the GGUF's in the decode window.
/// The same two calls below find them under the address of the GGUF blocks, which stay for the prompt path. false: no such variable, or the file does not have this tensor. Throws when the file does not fit.
bool trellis_dense_pack(const std::string& name, const void* weights, int n_in, int n_out);
/// The matrix that trellis_dense_pack put under `weights`. false: none of this size.
bool trellis_dense_find(const void* weights, int n_in, int n_out, struct TrellisMatrix& m);
/// Before the caller frees `weights`; nothing happens when it was never packed.
void dense56_unpack(const void* weights);
/// native_mmvq on a packed matrix. false, with nothing launched, when it is not packed.
bool dense56_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);

/// Two or three matrices that read the same activations, in one launch (at most 8 columns): the first Q5_K or Q6_K, the others Q6_K.
/// false, with nothing launched, when that does not apply.
bool dense56_mmvq_n(const Dense56Out* m, int n, const void* x_q8_1, int n_in, int ncols, void* stream);
#else   // another chip's build
inline bool dense56_enabled() { return false; }
inline bool dense56_pack(int, const void*, int, int) { return false; }
inline bool trellis_dense_pack(const std::string&, const void*, int, int) { return false; }
inline void dense56_unpack(const void*) {}
inline bool dense56_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
inline bool dense56_mmvq_n(const Dense56Out*, int, const void*, int, int, void*) { return false; }
#endif

}  // namespace strata::kernels
