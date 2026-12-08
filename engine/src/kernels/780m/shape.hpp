// Compile-time contracts shared by the gfx1103 kernels and their tests.
#pragma once
#include "strata/core/geometry.hpp"

namespace strata::kernels::shape780m {
inline constexpr auto G = core::kCompiledGeometry;
inline constexpr int N = G.n_embd, HC = G.hc, D = HC * N, LR = G.hc_lr;
inline constexpr int FF = G.n_ff, NE = G.n_expert, K = G.n_expert_used;
inline constexpr int HK = G.ssm_k_heads, HV = G.ssm_v_heads;
inline constexpr int C = G.ssm_conv_channels, ZV = G.ssm_value_dim;
inline constexpr int GW = FF / 128; // four gate/up groups, equal tiles per wave
inline constexpr int ROUTER_COLS = N / 4;
inline constexpr int HC_COLS = N / 4;
inline constexpr int L_ROW = ((LR / 32 * 9 + 31) / 32) * 32;
static_assert(N % 512 == 0, "780M projections need whole 512-column blocks");
static_assert(HC == 4 && LR % 64 == 0, "780M hyper-connections need four streams and whole 64-value hidden blocks");
static_assert(D % (128 * 16) == 0 && N % (32 * 16) == 0, "780M HC gives each of 16 waves equal chunks within a stream");
static_assert(FF == G.n_ff_shexp && FF % 128 == 0 && (GW == 4 || GW == 5), "780M experts need four equal groups of four or five waves");
static_assert(NE % 64 == 0 && K <= 32, "780M router needs whole 64-expert groups and a wave-sized selection");
static_assert(G.ssm_state_size == 128 && G.ssm_d_conv == 4, "780M GDN needs 128-wide heads and four convolution taps");
static_assert((HV == 32 || HV == 48) && HV % HK == 0, "780M mixer supports 32 or 48 value heads in whole K-head groups");
static_assert(C == 128 * (2 * HK + HV) && ZV == 128 * HV, "780M GDN projections must match the head layout");
static_assert(ROUTER_COLS % 128 == 0 && HC_COLS % 32 == 0, "780M router and HC pieces must contain whole quantization blocks");
}
