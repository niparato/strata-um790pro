// src/kernels/cuda/loop_adapter.cu - see include/strata/kernels/loop_adapter.hpp.
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "../../image/vae/safetensors_lite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace strata::kernels {
namespace {

constexpr int kCount = (int) LoopTarget::Count;
constexpr int kMaxParts = 4;      // LoRAs of one input
constexpr int kLoraRows = 4096;   // rows per launch pair: the size of the scratch below
constexpr float kEps = 1e-6f;

LoopAdapter g_la;
float* g_tmp[2] = {};   // [kLoraRows][kMaxParts][kLoraRank]: the main stream's, the side stream's

// ---------------------------------------------------------------- the checkpoint

struct Checkpoint {
    image::StFile file;
    std::vector<unsigned char> data;
    bool has(const std::string& name) const { return file.tensors.count(name) != 0; }
    /// the tensor's rows x cols values; `rows` == 0 takes what is there
    std::vector<float> get(const std::string& name, int64_t rows, int64_t cols, int64_t* got_rows = nullptr) const {
        const auto it = file.tensors.find(name);
        if (it == file.tensors.end()) throw std::runtime_error("no tensor " + name);
        const image::StTensor& t = it->second;
        const int64_t r = t.shape.size() == 2 ? t.shape[0] : 1, c = t.shape.empty() ? 0 : t.shape.back();
        if (t.dtype != "F32" || t.shape.size() > 2 || c != cols || (rows != 0 && r != rows) || t.end - t.begin != (uint64_t) (r * c) * 4)
            throw std::runtime_error(name + " is not an F32 tensor of the expected shape");
        std::vector<float> v((size_t) (r * c));
        std::memcpy(v.data(), data.data() + t.begin, v.size() * 4);
        if (got_rows != nullptr) *got_rows = r;
        return v;
    }
};

/// a number of the .json beside the checkpoint (its keys are unique); `def` when it is null
double json_number(const std::string& text, const char* key, const double* def = nullptr) {
    const size_t k = text.find("\"" + std::string(key) + "\"");
    const size_t colon = k == std::string::npos ? k : text.find(':', k);
    if (colon != std::string::npos) {
        char* end = nullptr;
        const double v = std::strtod(text.c_str() + colon + 1, &end);
        if (end != text.c_str() + colon + 1) return v;
    }
    if (def != nullptr) return *def;
    throw std::runtime_error(std::string("the .json beside it has no number \"") + key + "\"");
}

/// The GPU image: one allocation, the pointers filled in once its address is known.
struct Image {
    std::vector<uint8_t> bytes;
    std::vector<std::pair<const void**, size_t>> ptrs;
    template <class P, class T>
    void put(const P*& dst, const std::vector<T>& v) {
        ptrs.push_back({(const void**) &dst, bytes.size()});
        const auto* s = reinterpret_cast<const uint8_t*>(v.data());
        bytes.insert(bytes.end(), s, s + v.size() * sizeof(T));
        bytes.resize((bytes.size() + 255) & ~(size_t) 255);
    }
};

std::vector<uint16_t> to_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = bf16_from_f32(v[i]);
    return o;
}

/// the rows of `a` times the weights of the norm that its input goes through
std::vector<float> scaled(std::vector<float> a, const std::vector<float>& w) {
    for (size_t i = 0; i < a.size(); ++i) a[i] *= w[i % w.size()];
    return a;
}

struct Target {
    const char* name;
    bool v_in;       // the value heads are the input's columns, not the output's rows
    int v_first;     // where they begin
    int v_width;     // numbers per head (0: no value heads)
};

/// the row of a per-pass table: the checkpoint has more rows than passes, its t_max (0: none) and its end are the limits
int table_row(int i, int64_t rows, int t_max) {
    const int64_t cap = t_max >= 2 ? std::min<int64_t>(rows - 1, t_max - 2) : rows - 1;
    return (int) std::min<int64_t>(i, cap);
}

void load(const std::string& path, int passes, const core::ModelGeometry& g) {
    LoopAdapter la;
    la.passes = passes;
    la.n_embd = (int) g.n_embd;
    la.hc = (int) g.hc;
    const int64_t D = g.hc_dim();

    const size_t dot = path.rfind(".safetensors");
    std::ifstream js(path.substr(0, dot) + ".json");
    const std::string text((std::istreambuf_iterator<char>(js)), std::istreambuf_iterator<char>());
    if (dot == std::string::npos || text.empty()) throw std::runtime_error("needs FILE.safetensors with FILE.json beside it");
    const double none = 0.0;
    la.core_start = (int) json_number(text, "core_start");
    la.core_end = (int) json_number(text, "core_end");
    const int coda = (int) json_number(text, "coda_lora_layers"), t_max = (int) json_number(text, "t_max", &none);
    const float alpha = (float) json_number(text, "lora_alpha");
    if (text.find("\"gated_workspace\"") == std::string::npos || text.find("\"per_pass_conditioning\": true") == std::string::npos)
        throw std::runtime_error("only mode \"gated_workspace\" with per_pass_conditioning is known");
    if (la.core_start < 2 || la.core_end <= la.core_start || la.core_end + coda > g.n_layers || la.core_end >= g.n_layers)
        throw std::runtime_error("its core does not fit this model's layers");
    const int core = la.core_end - la.core_start;

    Checkpoint ck;
    std::string e = image::st_read_header(path, ck.file);
    if (e.empty()) e = image::st_read_all(path, ck.file, ck.data);
    if (!e.empty()) throw std::runtime_error(e);

    // base[j] + pass_table[pass - 1][j] + rem_table[passes left][j], as the training code folds them
    auto folded = [&](const std::string& base, const std::string& pass_t, const std::string& rem_t, int64_t cols, int p) {
        std::vector<float> v = base.empty() ? std::vector<float>((size_t) cols, 1.0f) : ck.get(base, 1, cols);
        int64_t rows = 0;
        const std::vector<float> a = ck.get(pass_t, 0, cols, &rows), b = ck.get(rem_t, rows, cols);
        const size_t ra = (size_t) table_row(p - 1, rows, t_max) * (size_t) cols, rb = (size_t) table_row(passes - 1 - p, rows, t_max) * (size_t) cols;
        for (size_t j = 0; j < v.size(); ++j) v[j] += a[ra + j] + b[rb + j];
        return v;
    };

    Image img;
    int64_t rank = 0;
    const std::string we = "workspace_entry.";
    {   // entry_a takes [norm(state) | norm(anchor)]: kept as its two halves, so that one scratch row holds either input
        const std::vector<float> a = ck.get(we + "entry_a", 0, 2 * D, &rank);
        std::vector<float> h[2];
        for (int64_t r = 0; r < rank; ++r)
            for (int k = 0; k < 2; ++k) h[k].insert(h[k].end(), a.begin() + (2 * r + k) * D, a.begin() + (2 * r + k + 1) * D);
        la.rank = (int) rank;
        if (2 * (rank + g.hc) > g.hc_lr) throw std::runtime_error("its message rank does not fit the engine's scratch");
        img.put(la.state_norm, ck.get(we + "norm_s.weight", 1, D));
        img.put(la.from_state.a, to_bf16(scaled(h[0], ck.get(we + "norm_s.weight", 1, D))));
        img.put(la.from_anchor.a, to_bf16(scaled(h[1], ck.get(we + "norm_a.weight", 1, D))));
        img.put(la.from_state.b, to_bf16(ck.get(we + "entry_b", D, rank)));
    }
    la.mixer.resize((size_t) core);
    for (int i = 0; i < core; ++i) {
        const std::string m = "core_steps." + std::to_string(i) + ".mixer.";
        img.put(la.mixer[(size_t) i].a, to_bf16(scaled(ck.get(m + "mix_a", rank, D), ck.get(m + "norm.weight", 1, D))));
        img.put(la.mixer[(size_t) i].b, to_bf16(ck.get(m + "mix_b", D, rank)));
    }
    la.state_gate.resize((size_t) (passes - 1));
    la.entry_gate.resize((size_t) (passes - 1));
    la.mixer_gate.resize((size_t) ((passes - 1) * core));
    la.mixer_scale.resize((size_t) ((passes - 1) * core));
    for (int p = 1; p < passes; ++p) {
        std::vector<float> gs = folded(we + "g_state_base", we + "g_state_pass", we + "g_state_rem", D, p);
        for (float& v : gs) v = std::tanh(v);
        img.put(la.state_gate[(size_t) (p - 1)], gs);
        img.put(la.entry_gate[(size_t) (p - 1)], folded(we + "g_mix_base", we + "g_mix_pass", we + "g_mix_rem", D, p));
        for (int i = 0; i < core; ++i) {
            const std::string m = "core_steps." + std::to_string(i) + ".mixer.";
            const size_t k = (size_t) ((p - 1) * core + i);
            img.put(la.mixer_gate[k], folded(m + "gamma", m + "gamma_pass", m + "gamma_rem", D, p));
            img.put(la.mixer_scale[k], folded(m + "delta_kappa", m + "dkappa_pass", m + "dkappa_rem", D, p));
        }
    }

    // ---- the LoRAs.  The checkpoint keeps the original model's order of the GDN value heads: grouped by the key head they
    // belong to.  The GGUF - and the recurrence, head % h_k - has them tiled (llama.cpp's converter reorders v, z, alpha, beta
    // and the columns out reads), so the LoRA's rows and columns go through the same permutation.
    const int S = (int) g.ssm_state_size, HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, rep = HV / HK;
    const Target targets[kCount] = {
        {"linear_attn.in_proj_qkv", false, 2 * HK * S, S}, {"linear_attn.in_proj_z", false, 0, S}, {"linear_attn.in_proj_a", false, 0, 1},
        {"linear_attn.in_proj_b", false, 0, 1}, {"linear_attn.out_proj", true, 0, S}, {"self_attn.q_proj", false, 0, 0},
        {"self_attn.k_proj", false, 0, 0}, {"self_attn.v_proj", false, 0, 0}, {"self_attn.o_proj", false, 0, 0}, {"mlp.gate", false, 0, 0},
        {"mlp.shared_expert.gate_proj", false, 0, 0}, {"mlp.shared_expert.up_proj", false, 0, 0}, {"mlp.shared_expert.down_proj", false, 0, 0}};
    const int64_t N = g.n_embd, qsa_w = g.n_head * g.head_dim, kv_w = g.n_head_kv * g.head_dim;
    const int64_t dims[kCount][2] = {{N, g.ssm_conv_channels}, {N, g.ssm_value_dim}, {N, HV}, {N, HV}, {g.ssm_value_dim, N}, {N, 2 * qsa_w}, {N, kv_w},
                                     {N, kv_w}, {qsa_w, N}, {N, g.n_expert}, {N, g.n_ff_shexp}, {N, g.n_ff_shexp}, {g.n_ff_shexp, N}};
    // `to`: the LoRA's place in each pass that runs it; `per_pass`: each with that pass's gate (the layers behind the core: one, no gate)
    auto lora = [&](const std::string& prefix, int t, bool per_pass, const std::vector<LoopLora*>& to) {
        const std::string nm = prefix + targets[t].name;
        if (!ck.has(nm + ".lora_a")) return 0;
        const int64_t n_in = dims[t][0], n_out = dims[t][1];
        int64_t r = 0;
        std::vector<float> a = ck.get(nm + ".lora_a", 0, n_in, &r), b = ck.get(nm + ".lora_b", n_out, r);
        if (r != kLoraRank) throw std::runtime_error(nm + ": LoRA rank " + std::to_string(r));
        if (const Target& v = targets[t]; v.v_width != 0) {
            auto source = [&](int64_t i) {   // the original index of the GGUF's i-th value
                const int64_t h = i / v.v_width;
                return (h % HK * rep + h / HK) * v.v_width + i % v.v_width;
            };
            const std::vector<float> a0 = a, b0 = b;
            for (int64_t i = 0; i < (int64_t) HV * v.v_width; ++i)
                for (int64_t k = 0; k < r; ++k) {
                    if (v.v_in) a[(size_t) (k * n_in + i)] = a0[(size_t) (k * n_in + source(i))];
                    else b[(size_t) ((v.v_first + i) * r + k)] = b0[(size_t) ((v.v_first + source(i)) * r + k)];
                }
        }
        img.put(to[0]->a, to_bf16(a));
        for (size_t p = 0; p < to.size(); ++p) {
            const std::vector<float> gate = per_pass ? folded("", nm + ".pass_delta", nm + ".rem_delta", r, (int) p + 1) : std::vector<float>((size_t) r, 1.0f);
            std::vector<float> be(b.size());
            for (size_t i = 0; i < b.size(); ++i) be[i] = b[i] * (gate[i % (size_t) r] * (alpha / (float) r));
            img.put(to[p]->b, to_bf16(be));
            to[p]->n_in = (int) n_in; to[p]->n_out = (int) n_out;
        }
        return 1;
    };
    la.core_lora.resize((size_t) ((passes - 1) * core * kCount));
    la.coda_lora.resize((size_t) (coda * kCount));
    for (int64_t l = la.core_start; l < la.core_end + coda; ++l) {
        const int i = (int) l - la.core_start, j = i - core;
        int found = 0;
        for (int t = 0; t < kCount; ++t) {
            std::vector<LoopLora*> to;
            if (j >= 0) to.push_back(&la.coda_lora[(size_t) (j * kCount + t)]);
            else for (int p = 1; p < passes; ++p) to.push_back(&la.core_lora[(size_t) (((p - 1) * core + i) * kCount + t)]);
            found += lora(j >= 0 ? "coda." + std::to_string(j) + "." : "core_steps." + std::to_string(i) + ".layer.", t, j < 0, to);
        }
        // the engine asks for one of them and takes the rest as given
        if (found != 0 && found != (l % g.qsa_interval == g.qsa_interval - 1 ? 8 : 9)) throw std::runtime_error("layer " + std::to_string(l) + " has only some of its LoRAs");
    }

    la.digest = 1469598103934665603ull;
    for (size_t i = 0; i < img.bytes.size(); i += 8) {   // (the image is padded to 256 bytes)
        uint64_t w;
        std::memcpy(&w, img.bytes.data() + i, 8);
        la.digest = (la.digest ^ w) * 1099511628211ull;
    }
    uint8_t* base = nullptr;
    la.bytes = img.bytes.size() + 2 * kLoraRows * kMaxParts * kLoraRank * sizeof(float);
    if (cudaMalloc((void**) &base, la.bytes) != cudaSuccess || cudaMemcpy(base, img.bytes.data(), img.bytes.size(), cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("no GPU memory for " + std::to_string(la.bytes >> 20) + " MiB");
    for (const auto& [ptr, off] : img.ptrs) *ptr = base + off;
    for (int p = 1; p + 1 < passes; ++p)   // the passes share `a`
        for (int k = 0; k < core * kCount; ++k) la.core_lora[(size_t) (p * core * kCount + k)].a = la.core_lora[(size_t) k].a;
    g_tmp[0] = (float*) (base + img.bytes.size());
    g_tmp[1] = g_tmp[0] + kLoraRows * kMaxParts * kLoraRank;
    g_la = std::move(la);
}

// ---------------------------------------------------------------- kernels

__device__ __forceinline__ float lane_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float value(float v) { return v; }
__device__ __forceinline__ float value(uint16_t v) { return __half2float(__ushort_as_half(v)); }
__device__ __forceinline__ void put(float& d, float v, bool) { d = v; }
__device__ __forceinline__ void put(uint16_t& d, float v, bool f16) { d = f16 ? __half_as_ushort(__float2half_rn(v)) : bf16_from_f32(v); }

// grid (streams, rows), 256 threads
template <class Out>
__global__ void loop_norm_kernel(const float* __restrict__ x, Out* __restrict__ u, float* __restrict__ inv, int n_embd, bool f16) {
    const size_t row = (size_t) blockIdx.y * gridDim.x + blockIdx.x;
    x += row * n_embd; u += row * n_embd;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) s += x[i] * x[i];
    s = lane_sum(s);
    __shared__ float part[8];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    s = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) s += part[k];
    const float r = rsqrtf(s / (float) n_embd + kEps);
    if (threadIdx.x == 0) inv[row] = r;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) put(u[i], x[i] * r, f16);
}

__global__ void loop_entry_kernel(const float* anchor, const float* __restrict__ m_prev, const float* __restrict__ w, const float* __restrict__ inv_s,
                                  const float* __restrict__ inv_a, const float* __restrict__ delta, const float* __restrict__ gs, const float* __restrict__ gm,
                                  float* R, int n_embd, int hc) {
    const int D = n_embd * hc, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= D) return;
    const size_t t = blockIdx.y, at = t * D + j, c = t * hc + j / n_embd;
    const float a = anchor[at], s_hat = m_prev[at] * inv_s[c] * w[j] / inv_a[c];   // the state at the anchor's size
    R[at] = a + gs[j] * (s_hat - a) + gm[j] * delta[at];
}

__global__ void loop_mix_kernel(const float* __restrict__ delta, const float* __restrict__ g, const float* __restrict__ dk, float* __restrict__ R, int D) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= D) return;
    const size_t at = (size_t) blockIdx.y * D + j;
    R[at] = R[at] + dk[j] * R[at] + g[j] * delta[at];
}

/// What loop_lora_add's two launches do: up to kMaxParts LoRAs of one input
struct LoraJob {
    int parts = 0, n_in = 0;
    int first[kMaxParts + 1] = {};   // the second launch's first block of each
    int n_out[kMaxParts] = {};
    const uint16_t *a[kMaxParts] = {}, *b[kMaxParts] = {};
    float* y[kMaxParts] = {};
    long long ldy[kMaxParts] = {};
};

// tmp[t][part][r] = x[t] . a[part][r]: grid (parts, rows), 256 threads, each on every 256th pair of inputs
template <class In>
__global__ void loop_lora_a_kernel(const LoraJob j, const In* __restrict__ x, long long ldx, float* __restrict__ tmp) {
    const int pairs = j.n_in / 2;
    const uint32_t* a = reinterpret_cast<const uint32_t*>(j.a[blockIdx.x]);
    x += (size_t) blockIdx.y * ldx;
    float acc[kLoraRank];
#pragma unroll
    for (int r = 0; r < kLoraRank; ++r) acc[r] = 0.0f;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        uint32_t w[kLoraRank];
#pragma unroll
        for (int r = 0; r < kLoraRank; ++r) w[r] = a[(size_t) r * pairs + p];
        const float v0 = value(x[2 * p]), v1 = value(x[2 * p + 1]);
#pragma unroll
        for (int r = 0; r < kLoraRank; ++r) acc[r] = fmaf(f32_from_bf16((uint16_t) (w[r] >> 16)), v1, fmaf(f32_from_bf16((uint16_t) w[r]), v0, acc[r]));
    }
    __shared__ float part[kLoraRank][8];
#pragma unroll
    for (int r = 0; r < kLoraRank; ++r) {
        const float s = lane_sum(acc[r]);
        if ((threadIdx.x & 31) == 0) part[r][threadIdx.x >> 5] = s;
    }
    __syncthreads();
    if (threadIdx.x >= kLoraRank) return;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) s += part[threadIdx.x][k];
    tmp[((size_t) blockIdx.y * j.parts + blockIdx.x) * kLoraRank + threadIdx.x] = s;
}

// grid (blocks of 256 outputs of all parts, rows), 256 threads: a thread's 16 weights are two 16-byte loads
__global__ void loop_lora_b_kernel(const LoraJob j, const float* __restrict__ tmp) {
    int p = 0;
    while ((int) blockIdx.x >= j.first[p + 1]) ++p;
    const int o = ((int) blockIdx.x - j.first[p]) * blockDim.x + threadIdx.x;
    if (o >= j.n_out[p]) return;
    const uint4* w = reinterpret_cast<const uint4*>(j.b[p] + (size_t) o * kLoraRank);
    const float4* t = reinterpret_cast<const float4*>(tmp + ((size_t) blockIdx.y * j.parts + p) * kLoraRank);
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < kLoraRank / 8; ++k) {
        const uint4 v = w[k];
        const float4 t0 = t[2 * k], t1 = t[2 * k + 1];
        s += t0.x * f32_from_bf16((uint16_t) v.x) + t0.y * f32_from_bf16((uint16_t) (v.x >> 16)) + t0.z * f32_from_bf16((uint16_t) v.y) + t0.w * f32_from_bf16((uint16_t) (v.y >> 16)) +
             t1.x * f32_from_bf16((uint16_t) v.z) + t1.y * f32_from_bf16((uint16_t) (v.z >> 16)) + t1.z * f32_from_bf16((uint16_t) v.w) + t1.w * f32_from_bf16((uint16_t) (v.w >> 16));
    }
    j.y[p][(size_t) blockIdx.y * j.ldy[p] + o] += s;
}

__global__ void loop_gdn_gates_kernel(const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                      float* __restrict__ gate, float* __restrict__ beta_out, int h_v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * h_v) return;
    const float v = alpha[i] + dt[i % h_v];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[i % h_v];
    beta_out[i] = 1.0f / (1.0f + __expf(-beta[i]));
}

unsigned blocks(int64_t n) { return (unsigned) ((n + 255) / 256); }
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

const LoopAdapter& loop_adapter() { return g_la; }

const LoopLora* LoopAdapter::lora(int pass, int64_t layer, LoopTarget t) const {
    const LoopLora* l = nullptr;
    const int core = core_end - core_start;
    if (pass > 0) l = &core_lora[(size_t) (((pass - 1) * core + (int) layer - core_start) * kCount + (int) t)];
    else if (on() && layer >= core_end && (layer - core_end + 1) * kCount <= (int64_t) coda_lora.size()) l = &coda_lora[(size_t) ((layer - core_end) * kCount + (int) t)];
    return l != nullptr && l->n_out > 0 ? l : nullptr;
}

bool loop_adapter_load(const std::string& path, int passes, const core::ModelGeometry& g, std::string& err) {
    try {
        if (passes < 2 || passes > 8) throw std::runtime_error("--loop-passes takes 2..8");
        load(path, passes, g);
    } catch (const std::exception& e) {
        err = "--loop-adapter " + path + ": " + e.what();
        return false;
    }
    return true;
}

int64_t loop_extra_slots(const core::ModelGeometry& g, bool qsa) {
    const int64_t q = g_la.core_end / g.qsa_interval - g_la.core_start / g.qsa_interval;
    return (g_la.passes - 1) * (qsa ? q : g_la.core_end - g_la.core_start - q);
}

std::vector<LoopStep> loop_schedule(const core::ModelGeometry& g, int64_t layer_lo, int64_t layer_hi) {
    const LoopAdapter& la = g_la;
    std::vector<LoopStep> out;
    auto run = [&](int64_t l, int p) {
        const bool q = l % g.qsa_interval == g.qsa_interval - 1;
        auto before = [&](int64_t x) { return q ? x / g.qsa_interval : x - x / g.qsa_interval; };   // layers of its type below x
        LoopStep s;
        s.layer = l;
        s.pass = p;
        s.slot = p == 0 ? before(l) : before(g.n_layers) + (p - 1) * loop_extra_slots(g, q) / (la.passes - 1) + before(l) - before(la.core_start);
        if (la.on()) {
            s.last = p == la.passes - 1 || l < la.core_start || l >= la.core_end;
            s.materialize = p > 0 || l == la.core_start - 1 || l == la.core_end - 1;
        }
        out.push_back(s);
    };
    for (int64_t l = layer_lo; l < layer_hi; ++l) {
        run(l, 0);
        if (la.on() && l == la.core_end - 1)
            for (int p = 1; p < la.passes; ++p)
                for (int64_t c = la.core_start; c < la.core_end; ++c) run(c, p);
    }
    return out;
}

void loop_lora_add(std::initializer_list<LoopTo> to, const void* x, bool x_f16, int64_t ldx, int64_t n, bool side, void* stream) {
    LoraJob j;
    for (const LoopTo& t : to) {
        if (t.lora == nullptr) continue;
        if (j.parts == kMaxParts || (j.parts > 0 && j.n_in != t.lora->n_in)) throw std::runtime_error("loop_lora_add: up to 4 LoRAs of one input");
        const int p = j.parts++;
        j.n_in = t.lora->n_in;
        j.a[p] = t.lora->a; j.b[p] = t.lora->b; j.y[p] = t.y; j.ldy[p] = t.ldy; j.n_out[p] = t.lora->n_out;
        j.first[p + 1] = j.first[p] + (int) blocks(t.lora->n_out);
    }
    if (j.parts == 0) return;
    const cudaStream_t st = (cudaStream_t) stream;
    float* const tmp = g_tmp[side ? 1 : 0];
    for (int64_t t = 0; t < n; t += kLoraRows) {
        const unsigned m = (unsigned) std::min<int64_t>(kLoraRows, n - t);
        const dim3 ga((unsigned) j.parts, m), gb((unsigned) j.first[j.parts], m);
        if (x_f16) loop_lora_a_kernel<uint16_t><<<ga, 256, 0, st>>>(j, (const uint16_t*) x + t * ldx, ldx, tmp);
        else loop_lora_a_kernel<float><<<ga, 256, 0, st>>>(j, (const float*) x + t * ldx, ldx, tmp);
        loop_lora_b_kernel<<<gb, 256, 0, st>>>(j, tmp);
        for (int p = 0; p < j.parts; ++p) j.y[p] += m * j.ldy[p];
    }
    check("loop_lora_add");
}

void loop_gdn_gates(const float* alpha, const float* beta, const float* dt, const float* ssm_a, float* gate, float* beta_out, int h_v, int n, void* stream) {
    loop_gdn_gates_kernel<<<blocks((int64_t) n * h_v), 256, 0, (cudaStream_t) stream>>>(alpha, beta, dt, ssm_a, gate, beta_out, h_v, n);
    check("loop_gdn_gates");
}

void loop_norm(const float* x, void* u, LoopRows kind, float* inv, int64_t n, void* stream) {
    const dim3 grid((unsigned) g_la.hc, (unsigned) n);
    if (kind == LoopRows::F32) loop_norm_kernel<float><<<grid, 256, 0, (cudaStream_t) stream>>>(x, (float*) u, inv, g_la.n_embd, false);
    else loop_norm_kernel<uint16_t><<<grid, 256, 0, (cudaStream_t) stream>>>(x, (uint16_t*) u, inv, g_la.n_embd, kind == LoopRows::F16);
    check("loop_norm");
}

void loop_entry(const float* anchor, const float* m_prev, const float* inv_state, const float* inv_anchor, const float* delta, float* R, int pass, int64_t n, void* stream) {
    loop_entry_kernel<<<dim3(blocks(g_la.n_embd * g_la.hc), (unsigned) n), 256, 0, (cudaStream_t) stream>>>(
        anchor, m_prev, g_la.state_norm, inv_state, inv_anchor, delta, g_la.state_gate[(size_t) (pass - 1)], g_la.entry_gate[(size_t) (pass - 1)], R, g_la.n_embd, g_la.hc);
    check("loop_entry");
}

void loop_mix(const float* delta, float* R, int pass, int core_layer, int64_t n, void* stream) {
    const size_t k = (size_t) ((pass - 1) * (g_la.core_end - g_la.core_start) + core_layer);
    loop_mix_kernel<<<dim3(blocks(g_la.n_embd * g_la.hc), (unsigned) n), 256, 0, (cudaStream_t) stream>>>(delta, g_la.mixer_gate[k], g_la.mixer_scale[k], R, g_la.n_embd * g_la.hc);
    check("loop_mix");
}

}  // namespace strata::kernels
