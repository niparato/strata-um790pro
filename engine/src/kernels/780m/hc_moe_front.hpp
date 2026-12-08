// Fused q4_lite HC read, router/plan and shared expert on gfx1103.
#pragma once
#include "strata/kernels/hc_780m.hpp"
#include "strata/kernels/moe_780m.hpp"

namespace strata::kernels {
// Prepare the HC and front matrices with their existing prepare/takes calls first.
// Front x/xq must be HC mixed/q8_mixed. Scratch has the HC read's size,
// 128-byte alignment, non-overlap and exclusive-use contract; all front outputs
// must also be disjoint from it and from the HC's live arguments.
// Only the measured winning one-row q4_lite path is provided. Other row counts,
// shapes/formats and unprepared front matrices return false without launching;
// callers then use the ordinary HC read followed by moe_front_780m.
bool hc_moe_front_780m(const FusedGrArgs& hc, int rows, float* scratch, const HcTrellis& m,
                      const MoeFront780& front, const void* router, const void* gate,
                      const void* up, const void* down, void* stream);
}
