// The output head of a decode window on the Radeon 780M: all tokens from a coarse copy of the matrix in the trellis code, then the best ones again exactly, in one launch: src/kernels/780m/head.cu.
// STRATA_780M_HEAD=<file>: "HEAD7801", int32 inputs (compiled n_embd), vocabulary, format (25, 26 or 28), float base, float shift (taken off the coarse logits), int32 0, int64 offset and bytes of the coarse matrix (strata/quant/trellis.hpp), of the exact rows (int8[n_embd] and n_embd/32 FP16 scales a token);
// made by quant/fn/encode_head.py of the parent repository.
#pragma once
#include "strata/kernels/zh_ban.hpp"
#include <cstddef>
#include <string>

namespace strata::kernels {

struct Head780 {
    void *coarse = nullptr, *exact = nullptr;
    int vocab = 0, format = 0, tiles = 0;
    float base = 0, shift = 0;
};
/// The file on the current device, once a process. At loading time, before any graph is captured. Throws when the file does not fit.
const Head780* head_780m_load(const std::string& path, int n_in, int vocab);
/// Caller-owned device scratch, private to its stream, zeroed once before first use (including before capture).
size_t head_780m_scratch_bytes(int vocab);
/// rows 1 to 8: x rows x n_embd floats, xq their q8_1 image, logits rows x vocabulary. The tokens whose coarse logit is less than `margin` below the best one get their exact logit.
void head_780m(const Head780& h, int rows, const float* x, const void* xq, float* logits, float margin, void* scratch, void* stream, ZhMask ban = {});

}  // namespace strata::kernels
