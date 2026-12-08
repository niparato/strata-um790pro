#include "hctrellis_ref.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    namespace h = hctrellis_ref;
    namespace tr = strata::quant::trellis;
    std::mt19937 rng(7123);
    for (int n : {64, 128, 192, 256, 320}) for (int f : {5, 6, 7, 8, 25, 26, 27, 28}) {
        if (f >= 25 && n % 128) continue;
        constexpr int out = 33;
        std::vector<uint8_t> packed(tr::matrix_bytes(n, out, f));
        for (uint8_t& b : packed) b = (uint8_t)rng();
        h::Matrix mat(packed.data(), n, out, f, 0.125);
        std::vector<uint8_t> codes;
        std::vector<uint32_t> bits;
        for (int r = 0; r < out; ++r) {
            tr::read_row(packed.data(), n, out, f, r, codes, bits);
            const int v = tr::step_weights(f), k = tr::step_bits(f);
            for (int i = 0; i < n; ++i) {
                const int q = tr::entry(f, tr::window(bits.data(), i / v, k), i % v);
                const double want = q * 0.125 * std::exp2((double)codes[i / 128] / 32.0);
                if (mat.w[(size_t)r * n + i] != want) return 11;
            }
        }
    }
    {
        constexpr int n = 320, out = 3;
        std::vector<uint8_t> q((size_t)n * out / 32 * 34);
        for (size_t b = 0; b < q.size() / 34; ++b) {
            const uint16_t scale = kb::to_half((float)(b + 1) / 64);
            std::memcpy(q.data() + b * 34, &scale, 2);
            for (int i = 0; i < 32; ++i) q[b * 34 + 2 + i] = (uint8_t)(int8_t)(i - 16);
        }
        h::Matrix mat(q.data(), n, out);
        for (int r = 0; r < out; ++r) for (int i = 0; i < n; ++i) {
            const size_t b = (size_t)r * (n / 32) + i / 32;
            const double want = kb::half_at(q.data() + b * 34) * (i % 32 - 16);
            if (mat.w[(size_t)r * n + i] != want) return 12;
        }
    }
    constexpr int hidden = 64, rows = 8;
    std::vector<uint8_t> d(tr::matrix_bytes(h::D, hidden, 5));
    std::vector<uint8_t> u(tr::matrix_bytes(hidden, h::D, 6));
    h::Matrix down(d.data(), h::D, hidden, 5, 0);
    h::Matrix up(u.data(), hidden, h::D, 6, 0);
    std::vector<float> R(rows * h::D, 1), bo(rows * h::N, 1), prev(rows * h::C, 0), norm(h::D, 1);
    std::vector<uint16_t> inject(h::C * h::D, kb::to_bf16(1));
    for (int n = 1; n <= rows; ++n) {
        auto y = h::read(n, R.data(), bo.data(), prev.data(), norm.data(), inject.data(), 0, down, up);
        for (double v : y.R) if (v != 2) return 1;
        for (double v : y.rs) if (v != 0.5) return 2;
        for (double v : y.lo) if (v != 0) return 3;
        for (double v : y.mixed) if (v != 0.5) return 4;
        for (double v : y.inject) if (v != h::D) return 5;
        for (size_t b = 0; b < y.q8.size() / 36; ++b) {
            const uint8_t* q = y.q8.data() + 36 * b;
            if (kb::half_at(q + 2) != 16) return 6;
            for (int i = 0; i < 32; ++i) if ((int8_t)q[4 + i] != 127) return 7;
        }
    }
    {
        std::vector<uint8_t> qd((size_t)h::D * hidden / 32 * 34), qu((size_t)hidden * h::D / 32 * 34);
        const uint16_t scale = kb::to_half(1.0f / h::D);
        for (size_t b = 0; b < qd.size() / 34; ++b) {
            std::memcpy(qd.data() + b * 34, &scale, 2);
            std::fill(qd.begin() + b * 34 + 2, qd.begin() + (b + 1) * 34, 1);
        }
        h::Matrix qdown(qd.data(), h::D, hidden), qup(qu.data(), hidden, h::D);
        auto y = h::read(1, R.data(), bo.data(), prev.data(), norm.data(), inject.data(), 0, qdown, qup);
        const double v = kb::half(scale) * h::D * 0.25;
        for (int k = 0; k < hidden; ++k) if (std::fabs(y.lo[k] - v * h::sigmoid(v)) > 1e-12) return 13;
        for (double x : y.mixed) if (x != 0.5) return 14;
    }
    std::fill(R.begin(), R.end(), 0);
    std::fill(bo.begin(), bo.end(), 0);
    auto zero = h::read(rows, R.data(), bo.data(), prev.data(), norm.data(), inject.data(), 1e-6, down, up);
    for (double v : zero.mixed) if (v != 0) return 8;
    for (double v : zero.inject) if (v != 0) return 9;
    for (uint8_t v : zero.q8) if (v != 0) return 10;
    std::puts("hctrellis host reference smoke test passed (rows 1..8)");
}
