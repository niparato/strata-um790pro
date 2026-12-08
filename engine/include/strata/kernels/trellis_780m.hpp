// Products of matrices in the trellis code (strata/quant/trellis.hpp: formats f, tiles of 32 rows) on the Radeon 780M: src/kernels/780m/trellis.cu. Called through dense56_mmvq (STRATA_780M_TRELLIS).
#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// The tables on the device. Every launch of the trellis kernels needs them; the first call copies them there, which a graph that is being captured does not allow: so at loading time.
void trellis_prepare();

struct TrellisMatrix {
    const void* tiles;         // on the device, in the order of the files
    float* y;                  // R columns of n_out floats
    int n_out, f;
    float base;
};
/// x: R (1 to 8) columns of q8_1 blocks {fp16 scale, fp16 sum, int8[32]}, as in dense56. All (1 to 4) matrices have n_in inputs, a multiple of 64 (of 128 for the formats with four weights a step).
/// With `scales` x is the block drafter's form instead (df2_quant_rows): int8[n_in] a column, and n_in / 32 floats a column in scales.
/// Returns false without launching on bad arguments.
bool trellis_mmvq(const TrellisMatrix* matrices, int count, const void* x, int n_in, int R, void* stream, const float* scales = nullptr);

}  // namespace strata::kernels
