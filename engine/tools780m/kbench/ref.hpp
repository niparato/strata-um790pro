// The host reference: plain decoders of the GGUF bytes (integers and scales apart) and exact integer dot products, scaled
// and summed in double. Written from the format definitions, independent of Strata's kernels.
#pragma once
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace kb {

inline double half(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp((double) m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(1024.0 + m, e - 25);
    return h & 0x8000 ? -v : v;
}
inline double half_at(const uint8_t* p) { uint16_t h; std::memcpy(&h, p, 2); return half(h); }
inline uint16_t to_half(float f) { return __builtin_bit_cast(uint16_t, (_Float16) f); }
inline uint16_t to_bf16(float f) {   // round to nearest even, as the packer and ggml do
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
inline float from_bf16(uint16_t b) { const uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }

inline int block_values(int type) { return type == 8 ? 32 : type == 42 ? 64 : 256; }
inline int block_bytes(int type) {
    switch (type) {
        case 8: return 34;
        case 12: return 144;
        case 13: return 176;
        case 14: return 210;
        case 16: return 66;
        case 22: return 82;
        case 42: return 18;
        default: throw std::runtime_error("kbench has no reference for ggml type " + std::to_string(type));
    }
}
inline size_t row_bytes(int type, int n_in) { return (size_t) (n_in / block_values(type)) * block_bytes(type); }

// One row: value i = q[i] * f[i / 16] - m[i / 16].
inline void decode_row(int type, const uint8_t* p, int n, int8_t* q, double* f, double* m) {
    const int bv = block_values(type), bb = block_bytes(type);
    std::fill(m, m + n / 16, 0.0);
    for (int b = 0; b < n / bv; ++b, p += bb, q += bv, f += bv / 16, m += bv / 16) switch (type) {
        case 8:
            f[0] = f[1] = half_at(p);
            std::memcpy(q, p + 2, 32);
            break;
        case 42:
            for (int g = 0; g < 4; ++g) f[g] = half_at(p);
            for (int i = 0; i < 64; ++i) q[i] = (int8_t) (((p[2 + i / 4] >> (2 * (i % 4))) & 3) - 1);
            break;
        case 14: {   // ql[128] (4 low bits), qh[64] (2 high bits), int8 scales[16], fp16 d; two halves of 128 values
            const double d = half_at(p + 208);
            for (int g = 0; g < 16; ++g) f[g] = d * (int8_t) p[192 + g];
            for (int h = 0; h < 2; ++h)
                for (int part = 0; part < 4; ++part)
                    for (int l = 0; l < 32; ++l) {
                        const int lo = p[64 * h + 32 * (part & 1) + l], hi = p[128 + 32 * h + l];
                        q[128 * h + 32 * part + l] = (int8_t) ((((part & 2) ? lo >> 4 : lo & 15) | (((hi >> (2 * part)) & 3) << 4)) - 32);
                    }
            break;
        }
        case 12: {   // fp16 d, dmin, scales[12] (8 scales and 8 minimums of 6 bits), qs[128] (4 bits)
            const double d = half_at(p), dmin = half_at(p + 2);
            const uint8_t *s = p + 4, *ql = p + 16;
            for (int j = 0; j < 8; ++j) {
                const int ls = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
                const int lm = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
                f[2 * j] = f[2 * j + 1] = d * ls;
                m[2 * j] = m[2 * j + 1] = dmin * lm;
                for (int l = 0; l < 32; ++l) {
                    const int lo = ql[32 * (j / 2) + l];
                    q[32 * j + l] = (int8_t) ((j & 1) ? (lo >> 4) : (lo & 15));
                }
            }
            break;
        }
        case 13: {   // fp16 d, dmin, scales[12] (8 scales and 8 minimums of 6 bits), qh[32] (1 high bit), qs[128] (4 low bits)
            const double d = half_at(p), dmin = half_at(p + 2);
            const uint8_t *s = p + 4, *qh = p + 16, *ql = p + 48;
            for (int j = 0; j < 8; ++j) {
                const int ls = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
                const int lm = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
                f[2 * j] = f[2 * j + 1] = d * ls;
                m[2 * j] = m[2 * j + 1] = dmin * lm;
                for (int l = 0; l < 32; ++l) {
                    const int lo = ql[32 * (j / 2) + l];
                    q[32 * j + l] = (int8_t) (((j & 1) ? lo >> 4 : lo & 15) | (((qh[l] >> j) & 1) << 4));
                }
            }
            break;
        }
        case 16: {   // fp16 d, 8 x {4 grid indices, 4 x 7-bit sign index + 4-bit scale}
            const double d = half_at(p);
            for (int j = 0; j < 8; ++j) {
                uint32_t sg;
                std::memcpy(&sg, p + 2 + 8 * j + 4, 4);
                f[2 * j] = f[2 * j + 1] = d * (0.5 + (sg >> 28)) * 0.25;
                for (int k = 0; k < 4; ++k) {
                    const uint64_t grid = iq2xxs_grid[p[2 + 8 * j + k]];
                    const uint8_t sb = ksigns_iq2xs[(sg >> (7 * k)) & 127];
                    for (int i = 0; i < 8; ++i) {
                        const int v = (int) ((grid >> (8 * i)) & 255);
                        q[32 * j + 8 * k + i] = (int8_t) ((sb >> i) & 1 ? -v : v);
                    }
                }
            }
            break;
        }
        default: {   // 22: fp16 d, qs[32] + signs[32], qh[8] (2 more index bits), scales[8] (4 bits per 16 values)
            const double d = half_at(p);
            for (int g = 0; g < 16; ++g) f[g] = d * (0.5 + ((p[74 + g / 2] >> (4 * (g & 1))) & 15)) * 0.25;
            for (int k = 0; k < 32; ++k) {
                const uint64_t grid = iq2s_grid[p[2 + k] | (((p[66 + k / 4] >> (2 * (k % 4))) & 3) << 8)];
                for (int i = 0; i < 8; ++i) {
                    const int v = (int) ((grid >> (8 * i)) & 255);
                    q[8 * k + i] = (int8_t) ((p[34 + k] >> i) & 1 ? -v : v);
                }
            }
        }
    }
}

// q8_1 activations as the kernels read them (blocks of 36 bytes), with the integer sum of every 16 values
struct Act {
    int n = 0, cols = 0;
    std::vector<int8_t> q;
    std::vector<int32_t> sum;
    std::vector<double> d;
    Act() = default;
    Act(const uint8_t* blocks, int n_in, int ncols) : n(n_in), cols(ncols), q((size_t) n_in * ncols), sum(q.size() / 16), d(q.size() / 32) {
        for (size_t b = 0; b < d.size(); ++b) {
            d[b] = half_at(blocks + 36 * b);
            std::memcpy(&q[32 * b], blocks + 36 * b + 4, 32);
        }
        for (size_t i = 0; i < q.size(); ++i) sum[i / 16] += q[i];
    }
};

// y = row . x for one column; s = the sum of the magnitudes of what was added (the scale the error is judged against).
// d_slack: how far the activations' block scales may be off in a correct kernel (the expert's h, see run_experts).
inline void dot_row(const int8_t* q, const double* f, const double* m, const Act& x, int col, double& y, double& s, double d_slack = 0) {
    const int8_t* a = &x.q[(size_t) col * x.n];
    const int32_t* sum = &x.sum[(size_t) col * (x.n / 16)];
    const double* d = &x.d[(size_t) col * (x.n / 32)];
    y = s = 0;
    for (int g = 0; g < x.n / 16; ++g) {
        int32_t t = 0;
        for (int i = 0; i < 16; ++i) t += (int32_t) q[16 * g + i] * a[16 * g + i];
        const double u = d[g / 2] * f[g] * t, v = d[g / 2] * m[g] * sum[g];
        y += u - v;
        s += std::fabs(u) + std::fabs(v) + d_slack * std::fabs(f[g] * t);
    }
}

// the host form of native_quantize_q8_1 (strata/kernels/q8_1_finite.hpp) on n floats
inline void quantize_q8_1(const float* x, int n, uint8_t* out) {
    for (int b = 0; b < n / 32; ++b, x += 32, out += 36) {
        float amax = 0, sum = 0;
        for (int i = 0; i < 32; ++i) { amax = std::max(amax, std::fabs(x[i])); sum += x[i]; }
        const float d = std::min(amax / 127.0f, 65504.0f);
        const uint16_t h[2] = {to_half(d), to_half(std::clamp(sum, -65504.0f, 65504.0f))};
        std::memcpy(out, h, 4);
        for (int i = 0; i < 32; ++i) out[4 + i] = (uint8_t) (int8_t) (amax == 0 ? 0 : std::clamp(std::round(x[i] / d), -127.0f, 127.0f));
    }
}

template <class F> void parallel(size_t n, F&& f) {
    std::atomic<size_t> next{0};
    std::vector<std::thread> t;
    for (unsigned i = 0; i < std::max(1u, std::thread::hardware_concurrency()); ++i)
        t.emplace_back([&] { for (size_t k; (k = next++) < n;) f(k); });
    for (auto& x : t) x.join();
}

// the deviation of a kernel's floats from the reference
struct Err {
    double rel = 0, back = 0;    // the largest |y - ref| / |ref|, and / the sum of the magnitudes of the terms
    double e2 = 0, s2 = 0;       // sums of the squares of |y - ref| and of those sums
    size_t bad = 0;              // not finite, or not zero where every term is zero
    double rms() const { return s2 > 0 ? std::sqrt(e2 / s2) : 0; }
    void add(float y, double ref, double s) {
        if (!std::isfinite(y)) { ++bad; return; }
        const double e = std::fabs((double) y - ref);
        if (s == 0) { bad += e != 0; return; }
        back = std::max(back, e / s);
        e2 += e * e;
        s2 += s * s;
        if (ref != 0) rel = std::max(rel, e / std::fabs(ref));
    }
    void add(const Err& o) { rel = std::max(rel, o.rel); back = std::max(back, o.back); e2 += o.e2; s2 += o.s2; bad += o.bad; }
};

}  // namespace kb
