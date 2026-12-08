// Synthetic 2000-token study, not a replacement for model KL or the FP32 state.
// Normalised Gaussian q/k, v sigma 0.1, sigmoid beta, exp(-0.005..-0.05) decay.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static void round_state(std::vector<float>& s, bool per_row) {
    for (int r = 0; r < 128; r += per_row ? 1 : 128) {
        const int begin = r * 128, end = (r + (per_row ? 1 : 128)) * 128;
        float most = 0;
        for (int i = begin; i < end; ++i) most = std::max(most, std::fabs(s[i]));
        const float scale = most > 0 ? most : 1;
        for (int i = begin; i < end; ++i) s[i] = (float) (_Float16) (s[i] / scale) * scale;
    }
}

int main() {
    for (int merge : {1, 16}) {
        std::mt19937 rng(210);
        std::normal_distribution<float> normal;
        std::uniform_real_distribution<float> decay(0.005f, 0.05f);
        double err[2] = {}, power = 0, state_err[2] = {}, state_power = 0;
        double worst[2] = {};
        for (int head = 0; head < 32; ++head) {
            std::array<std::vector<float>, 3> s;
            for (auto& v : s) v.resize(128 * 128);
            for (int token = 0; token < 2000; ++token) {
                float k[128], q[128], v[128], kn = 0, qn = 0;
                for (int i = 0; i < 128; ++i) {
                    k[i] = normal(rng); q[i] = normal(rng); v[i] = 0.1f * normal(rng);
                    kn += k[i] * k[i]; qn += q[i] * q[i];
                }
                for (int i = 0; i < 128; ++i) { k[i] /= std::sqrt(kn); q[i] /= std::sqrt(qn); }
                const float g = std::exp(-decay(rng)), beta = 1 / (1 + std::exp(-normal(rng)));
                float out[3][128] = {};
                for (int kind = 0; kind < 3; ++kind) {
                    float kv[128] = {};
                    for (int r = 0; r < 128; ++r)
                        for (int c = 0; c < 128; ++c) kv[c] = std::fma(k[r], s[kind][128 * r + c], kv[c]);
                    float delta[128];
                    for (int c = 0; c < 128; ++c) delta[c] = (v[c] - g * kv[c]) * beta;
                    for (int r = 0; r < 128; ++r)
                        for (int c = 0; c < 128; ++c) {
                            float& x = s[kind][128 * r + c];
                            x = std::fma(k[r], delta[c], g * x);
                            out[kind][c] = std::fma(q[r], x, out[kind][c]);
                        }
                    if (kind && (token + 1) % merge == 0) round_state(s[kind], kind == 2);
                }
                for (int c = 0; c < 128; ++c) {
                    power += (double) out[0][c] * out[0][c];
                    for (int kind = 0; kind < 2; ++kind) {
                        const double e = out[kind + 1][c] - out[0][c];
                        err[kind] += e * e;
                        worst[kind] = std::max(worst[kind], std::fabs(e) / std::sqrt(128.0));
                    }
                }
            }
            for (int i = 0; i < 128 * 128; ++i) {
                state_power += (double) s[0][i] * s[0][i];
                for (int kind = 0; kind < 2; ++kind) {
                    const double e = s[kind + 1][i] - s[0][i];
                    state_err[kind] += e * e;
                }
            }
        }
        for (int kind = 0; kind < 2; ++kind)
            std::printf("2000 tokens x 32 heads, FP16/%s, merge=%d: output relative RMS %.6g, max abs raw/sqrt128 %.6g, final state relative RMS %.6g; stored %d vs 2097152 bytes/layer\n",
                kind ? "row" : "head", merge, std::sqrt(err[kind] / power), worst[kind], std::sqrt(state_err[kind] / state_power), 1048576 + 4 * 32 * (kind ? 128 : 1));
    }
}
