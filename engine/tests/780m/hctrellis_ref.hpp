#pragma once
#include "strata/quant/trellis.hpp"
#include "strata/core/geometry.hpp"
#include "../../tools780m/kbench/ref.hpp"
#include <cmath>
#include <cstdint>
#include <vector>

namespace hctrellis_ref {
constexpr int N = strata::core::kCompiledGeometry.n_embd, C = strata::core::kCompiledGeometry.hc, D = N * C;
namespace tr = strata::quant::trellis;

struct Matrix {
    int n, rows;
    std::vector<double> w;
    Matrix(const uint8_t* data, int inputs, int outputs, int format, double base)
        : n(inputs), rows(outputs), w((size_t)inputs * outputs) {
        std::vector<uint8_t> codes;
        std::vector<uint32_t> bits;
        std::vector<int8_t> q(inputs);
        for (int r = 0; r < outputs; ++r) {
            tr::read_row(data, inputs, outputs, format, r, codes, bits);
            tr::decode_row_i8(bits.data(), inputs, format, q.data());
            for (int i = 0; i < inputs; ++i)
                w[(size_t)r * inputs + i] = q[i] * base * std::exp2((double)codes[i / 128] / 32.0);
        }
    }
    Matrix(const uint8_t* data, int inputs, int outputs)
        : n(inputs), rows(outputs), w((size_t)inputs * outputs) {
        for (int r = 0; r < outputs; ++r) for (int b = 0; b < inputs / 32; ++b) {
            const uint8_t* p = data + ((size_t)r * (inputs / 32) + b) * 34;
            const double scale = kb::half_at(p);
            for (int i = 0; i < 32; ++i) w[(size_t)r * inputs + b * 32 + i] = (int8_t)p[2 + i] * scale;
        }
    }
    double dot(int row, const double* x) const {
        double s = 0;
        const double* p = w.data() + (size_t)row * n;
        for (int i = 0; i < n; ++i) s += p[i] * x[i];
        return s;
    }
};

struct Result {
    std::vector<double> R, R_scale, rs, lo, inject, inject_scale, mixed, mixed_scale;
    std::vector<uint8_t> q8;
};

inline double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline Result read(int rows, const float* R, const float* bo, const float* prev,
                   const float* norm, const uint16_t* inject, double eps,
                   const Matrix& down, const Matrix& up) {
    const int hidden = down.rows;
    Result y;
    y.R.resize((size_t)rows * D); y.R_scale.resize(y.R.size()); y.rs.resize(rows * C);
    y.lo.resize((size_t)rows * hidden); y.inject.resize(rows * C); y.inject_scale.resize(y.inject.size());
    y.mixed.resize((size_t)rows * N); y.mixed_scale.resize(y.mixed.size()); y.q8.resize((size_t)rows * N / 32 * 36);
    std::vector<double> x(D);
    std::vector<float> mixed(N);
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < C; ++c) {
            const double gate = 2 * sigmoid(prev[t * C + c] * 0.25);
            double ss = 0;
            for (int d = 0; d < N; ++d) {
                const int i = c * N + d;
                const double v = R[(size_t)t * D + i] + bo[(size_t)t * N + d] * gate;
                y.R[(size_t)t * D + i] = v;
                y.R_scale[(size_t)t * D + i] = std::fabs(R[(size_t)t * D + i]) + std::fabs(bo[(size_t)t * N + d] * gate);
                ss += v * v;
            }
            const double rs = 1 / std::sqrt(ss / N + eps);
            y.rs[t * C + c] = rs;
            for (int d = 0; d < N; ++d) {
                const int i = c * N + d;
                x[i] = y.R[(size_t)t * D + i] * norm[i] * rs;
            }
        }
        for (int k = 0; k < hidden; ++k) {
            const double v = down.dot(k, x.data()) * 0.25;
            y.lo[(size_t)t * hidden + k] = v * sigmoid(v);
        }
        if (inject) for (int c = 0; c < C; ++c) {
            double s = 0, magnitude = 0;
            for (int i = 0; i < D; ++i) {
                const double term = kb::from_bf16(inject[c * D + i]) * x[i];
                s += term;
                magnitude += std::fabs(term);
            }
            y.inject[t * C + c] = s;
            y.inject_scale[t * C + c] = magnitude;
        }
        for (int d = 0; d < N; ++d) {
            double s = 0, magnitude = 0;
            for (int c = 0; c < C; ++c) {
                const int i = c * N + d;
                s += x[i] * sigmoid(up.dot(i, y.lo.data() + (size_t)t * hidden));
                magnitude += std::fabs(x[i]);
            }
            y.mixed_scale[(size_t)t * N + d] = magnitude * 0.25;
            y.mixed[(size_t)t * N + d] = s * 0.25;
            mixed[d] = (float)(s * 0.25);
        }
        kb::quantize_q8_1(mixed.data(), N, y.q8.data() + (size_t)t * N / 32 * 36);
    }
    return y;
}
}
