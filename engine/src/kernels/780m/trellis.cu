// Matrix-vector products of the trellis code (strata/quant/trellis.hpp) for the Radeon 780M: the launches; the inner loop is trellis_core.cuh.
#include "trellis_core.cuh"

#include "strata/kernels/trellis_780m.hpp"
#include "strata/kernels/trellis_file.hpp"
#include "strata/quant/trellis.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace trellis780m {

struct Part { const uint8_t* w; float* y; float base; int n_out, tiles; };
struct Acts { const void* x; const float* d; };                // q8_1 blocks (d: null), or the drafter's int8 rows and their scales
template <class X> __device__ __forceinline__ typename X::Row row_of(const Acts& a, int r, int n);
template <> __device__ __forceinline__ Q81::Row row_of<Q81>(const Acts& a, int r, int n) { return (const int TR_CONST*) a.x + (size_t) r * Q81::ROW(n); }
template <> __device__ __forceinline__ Planar::Row row_of<Planar>(const Acts& a, int r, int n) { return {(const int TR_CONST*) a.x + (size_t) r * (n / 4), (const float TR_CONST*) a.d + (size_t) r * (n / 32)}; }

// A work-group of W waves shares one table; every wave takes K tiles of 32 rows, one after the other.
template <int F, int R, int W, int K, class X>
__global__ void __launch_bounds__(32 * W) matvec(Part a, Part b, Part c, Part d, Acts x, const uint8_t* __restrict__ tables, int n) {
    __shared__ alignas(16) unsigned char tab[Fmt<F>::TAB];
    load_table<F, 32 * W>(tab, tables, threadIdx.x);
    __syncthreads();
    const int wave = __builtin_amdgcn_readfirstlane((int) (threadIdx.x >> 5));
    const unsigned lane = threadIdx.x & 31;
    typename X::Row xr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) xr[r] = row_of<X>(x, r, n);
    const auto part = [&](int tile, Part& p) {                 // the matrix of a tile of the whole launch, and its tile there; -1: there is none
        p = a;
        if (tile >= p.tiles) { tile -= p.tiles; p = b; }
        if (tile >= p.tiles) { tile -= p.tiles; p = c; }
        if (tile >= p.tiles) { tile -= p.tiles; p = d; }
        return tile < p.tiles ? tile : -1;
    };
    Part p, q;
    int tile = part(blockIdx.x * K * W + wave, p), then = -1;
    if (tile < 0) return;
    Ahead<F> ahead;
    ahead.ask((Bytes) p.w, tile, p.tiles, n, lane);
#pragma clang loop unroll(disable)
    for (int k = 0; k < K; ++k) {
        Sum acc[R];
        if (K > 1) then = k + 1 < K ? part((blockIdx.x * K + k + 1) * W + wave, q) : -1;
        tile_rows<F, R, X>((Bytes) p.w, tile, p.tiles, n, xr, tab, ahead, acc, [&](Ahead<F>& h) { if (K > 1 && then >= 0) h.ask((Bytes) q.w, then, q.tiles, n, lane); });
        const int row = tile * 32 + lane;
        if (row < p.n_out)
#pragma unroll
            for (int r = 0; r < R; ++r) ((float TR_GLOBAL*) p.y)[(size_t) r * p.n_out + row] = p.base * acc[r].value();
        if (then < 0) return;
        p = q;
        tile = then;
    }
}

const uint8_t* trellis_tables() {
    static const uint8_t* const t = [] {
        namespace Q = strata::quant::trellis;
        uint8_t* p = nullptr;
        std::vector<unsigned char> h(TABLES);
        std::memcpy(h.data(), Q::kTrellisTable, 6 * 8192);
        std::memcpy(h.data() + 6 * 8192, Q::kQuadTable, 4 * 16384);
        if (cudaMalloc((void**) &p, h.size()) != cudaSuccess || cudaMemcpy(p, h.data(), h.size(), cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("trellis: no memory for the tables");
        return p;
    }();
    return t;
}

template <int F, int W, int K>
void launch(const Part (&p)[4], const Acts& x, int n, int R, cudaStream_t st) {
    const int tiles = p[0].tiles + p[1].tiles + p[2].tiles + p[3].tiles, groups = (tiles + W * K - 1) / (W * K);
    switch (R) {
#define CASE(NR)                                                                                                                         \
    case NR:                                                                                                                             \
        if (x.d) matvec<F, NR, W, K, Planar><<<groups, 32 * W, 0, st>>>(p[0], p[1], p[2], p[3], x, trellis_tables(), n);                  \
        else matvec<F, NR, W, K, Q81><<<groups, 32 * W, 0, st>>>(p[0], p[1], p[2], p[3], x, trellis_tables(), n);                         \
        break;
        CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
    }
}

template <int W, int K>
void launch_f(int f, const Part (&p)[4], const Acts& x, int n, int R, cudaStream_t st) {
    switch (f) {
#define CASE(F) case F: launch<F, W, K>(p, x, n, R, st); break;
        CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8) CASE(25) CASE(26) CASE(27) CASE(28)
#undef CASE
    }
}

}  // namespace trellis780m

namespace strata::kernels {

bool trellis_mmvq(const TrellisMatrix* m, int count, const void* x, int n, int R, void* stream, const float* scales) {
    using trellis780m::Part;
    namespace Q = strata::quant::trellis;
    if (m == nullptr || x == nullptr || count < 1 || count > 4 || n <= 0 || n % 64 != 0 || R < 1 || R > 8) return false;
    for (int i = 0; i < count; ++i)
        if (m[i].tiles == nullptr || m[i].y == nullptr || m[i].n_out <= 0 || !Q::known(m[i].f) || (m[i].f >= 20 && n % 128 != 0)) return false;
    bool done[4] = {};
    for (int i = 0; i < count; ++i) {                  // matrices of the same format go together
        if (done[i]) continue;
        Part p[4] = {};
        int k = 0;
        for (int j = i; j < count; ++j)
            if (m[j].f == m[i].f) { p[k++] = {(const uint8_t*) m[j].tiles, m[j].y, m[j].base, m[j].n_out, (m[j].n_out + 31) / 32}; done[j] = true; }
        // short rows: a wave takes several tiles, or the table in shared memory would be half of what it reads
        if (n >= 1152) trellis780m::launch_f<4, 1>(m[i].f, p, {x, scales}, n, R, (cudaStream_t) stream);
        else trellis780m::launch_f<4, 4>(m[i].f, p, {x, scales}, n, R, (cudaStream_t) stream);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

void trellis_prepare() { (void) trellis780m::trellis_tables(); }

TrellisFile::TrellisFile(const std::string& path) : path_(path), file_(path, std::ios::binary) {
    char magic[8];
    int32_t count = 0;
    if (!file_.read(magic, 8) || std::memcmp(magic, "TRELLIS1", 8) != 0 || !file_.read((char*) &count, 4) || count < 1 || count > 100000) throw std::runtime_error(path + " is not a file of trellis matrices");
    index_.resize((size_t) count);
    if (!file_.read((char*) index_.data(), (std::streamsize) (index_.size() * sizeof(Entry)))) throw std::runtime_error(path + " is cut off");
}

const TrellisFile::Entry* TrellisFile::find(const std::string& name) const {
    const auto it = std::find_if(index_.begin(), index_.end(), [&](const Entry& e) { return name == e.name; });
    return it == index_.end() ? nullptr : &*it;
}

TrellisMatrix TrellisFile::load(const std::string& name, int n_in, int n_out) {
    const auto fail = [&](const char* what) { throw std::runtime_error(path_ + ": " + name + ": " + what); };
    const Entry* const e = find(name);
    if (e == nullptr) fail("is not there");
    if (e->n != n_in || e->rows != n_out || !quant::trellis::known(e->f) || e->bytes != (int64_t) quant::trellis::matrix_bytes(n_in, n_out, e->f)) fail("another size than the model's matrix");
    trellis_prepare();
    std::vector<uint8_t> raw((size_t) e->bytes);
    if (!file_.seekg(e->at) || !file_.read((char*) raw.data(), (std::streamsize) raw.size())) fail("the file is cut off");
    void* p = nullptr;
    if (cudaMalloc(&p, raw.size()) != cudaSuccess || cudaMemcpy(p, raw.data(), raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) fail("no memory for it");
    return {p, nullptr, n_out, e->f, e->base};
}

}  // namespace strata::kernels
