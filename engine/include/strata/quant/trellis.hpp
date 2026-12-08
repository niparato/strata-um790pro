// The trellis code of the 780M fork: matrices with 1.25 to 4 bits a weight, about 40 % less squared error than ggml's formats of the same size, and half of it again with an encoder that knows the inputs
// (quant/trellis and quant/fn in the parent repository).
//
// A format number f: 3 .. 8 = pairs, f new bits for every two weights; 25 .. 28 = quads, f - 20 new bits for every four weights (half the looks into the table, which is what limits the GPU; 2 to 6 % more error at the same size).
// The bits a weight are f / 2 (pairs) or (f - 20) / 4 (quads) and 1/16 for the scale codes. In a GGUF file the type is 100 + f.
//
// A row has n weights (a multiple of 64, for quads of 128), V = 2 or 4 a step, k = f or f - 20 new bits a step:
//   bits    one stream of n / V * k bits, lowest bit first. Step t (t = 0 .. n / V - 1) owns the bits t * k .. t * k + k - 1. Its window is the 12 bits that END with them: bits (t + 1) * k - 12 .. (t + 1) * k - 1,
//           where bits before the start of the row are 0. The weights V t .. V t + V - 1 are the entry [window] of the format's table (int8) times the scale of their chunk.
//   codes   one byte c for every chunk of 128 weights (the last chunk may be 64 long): scale = base * 2^(c / 32); base is one float for a whole matrix (one expert).
//
// In files and in the GPU's memory a matrix lies in TILES of 32 rows (rows filled up with zeros to a multiple of 32), so that the 32 lanes of a wave read side by side. C = chunks of a row, W = 4 n_dwords of a chunk's bits:
//   first the codes: for every four chunks a dword a row (the first chunk's code lowest), all tiles one after the other; then for each of the last C % 4 chunks a byte a row, all tiles one after the other
//   then the bits: chunk 0 of all tiles, chunk 1 of all tiles, ...  A chunk of a tile: the rows' first 16 bytes side by side, then their next 16 bytes, ...; then a piece of 8 and a piece of 4 bytes a row where that is left.
// So a matrix has exactly rows * C * (1 + 4 chunk_dwords(f)) bytes. An expert tensor of a GGUF file holds the matrices of its experts one after the other, each in this order.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::quant::trellis {

constexpr int kWindow = 12, kBlock = 128, kTile = 32;

#include "strata/quant/trellis_tables.inc"

constexpr bool known(int f) { return (f >= 3 && f <= 8) || (f >= 25 && f <= 28); }
constexpr int step_weights(int f) { return f >= 20 ? 4 : 2; }
constexpr int step_bits(int f) { return f >= 20 ? f - 20 : f; }
constexpr int chunk_dwords(int f) { return kBlock / step_weights(f) * step_bits(f) / 32; }      // the stream of 128 weights
inline int entry(int f, uint32_t window, int v) { return f >= 20 ? kQuadTable[f - 25][window][v] : kTrellisTable[f - 3][window][v]; }

inline size_t chunks_per_row(int64_t n) { return (size_t) ((n + kBlock - 1) / kBlock); }
/// Bytes of a matrix in a file or a slot: tiles of 32 rows.
inline size_t matrix_bytes(int64_t n, int64_t rows, int f) { return (size_t) ((rows + kTile - 1) / kTile * kTile) * chunks_per_row(n) * (size_t) (1 + 4 * chunk_dwords(f)); }

/// Where a tiled matrix keeps dword i of the bits of chunk c of a row, and the code of that chunk (byte offsets)
inline size_t bits_at(int64_t n, int64_t rows, int f, int64_t row, size_t c, int i) {
    const size_t tiles = (size_t) ((rows + kTile - 1) / kTile), tile = (size_t) row / kTile, lane = (size_t) row % kTile, C = chunks_per_row(n);
    const int D = chunk_dwords(f), whole = D / 4 * 4;
    const size_t chunk = tiles * kTile * C + (c * tiles + tile) * kTile * 4 * (size_t) D;
    if (i < whole) return chunk + (size_t) (i / 4) * 16 * kTile + lane * 16 + (size_t) (i % 4) * 4;
    if (i < whole + (D & 2)) return chunk + (size_t) whole * 4 * kTile + lane * 8 + (size_t) (i - whole) * 4;
    return chunk + (size_t) (D - 1) * 4 * kTile + lane * 4;
}
inline size_t code_at(int64_t n, int64_t rows, int64_t row, size_t c) {
    const size_t tiles = (size_t) ((rows + kTile - 1) / kTile), tile = (size_t) row / kTile, lane = (size_t) row % kTile, full = chunks_per_row(n) / 4;
    if (c / 4 < full) return (c / 4 * tiles + tile) * 4 * kTile + lane * 4 + c % 4;
    return full * tiles * 4 * kTile + ((c - 4 * full) * tiles + tile) * kTile + lane;
}

/// One row out of a tiled matrix: the codes of its chunks and its stream (chunks_per_row * chunk_dwords dwords)
inline void read_row(const uint8_t* matrix, int64_t n, int64_t rows, int f, int64_t row, std::vector<uint8_t>& codes, std::vector<uint32_t>& bits) {
    const size_t C = chunks_per_row(n);
    const int D = chunk_dwords(f);
    codes.resize(C); bits.resize(C * (size_t) D);
    for (size_t c = 0; c < C; ++c) {
        codes[c] = matrix[code_at(n, rows, row, c)];
        for (int i = 0; i < D; ++i) std::memcpy(&bits[c * (size_t) D + (size_t) i], matrix + bits_at(n, rows, f, row, c, i), 4);
    }
}
inline void write_row(uint8_t* matrix, int64_t n, int64_t rows, int f, int64_t row, const uint8_t* codes, const uint32_t* bits) {
    const size_t C = chunks_per_row(n);
    const int D = chunk_dwords(f);
    for (size_t c = 0; c < C; ++c) {
        matrix[code_at(n, rows, row, c)] = codes[c];
        for (int i = 0; i < D; ++i) std::memcpy(matrix + bits_at(n, rows, f, row, c, i), &bits[c * (size_t) D + (size_t) i], 4);
    }
}

/// The window of step t of one row.
inline uint32_t window(const uint32_t* bits, int t, int k) {
    const int end = (t + 1) * k, begin = end - kWindow;
    uint32_t w = 0;
    for (int b = begin < 0 ? 0 : begin; b < end; ++b) w |= ((bits[b >> 5] >> (b & 31)) & 1u) << (b - begin);
    return w;
}
/// One row as integers in units of the chunks' scales (the reference for every kernel).
inline void decode_row_i8(const uint32_t* bits, int64_t n, int f, int8_t* q) {
    const int V = step_weights(f), k = step_bits(f);
    for (int t = 0; t < (int) (n / V); ++t) {
        const uint32_t w = window(bits, t, k);
        for (int v = 0; v < V; ++v) q[V * t + v] = (int8_t) entry(f, w, v);
    }
}
inline float scale_of(uint8_t code, float base) { return base * std::exp2((float) code * (1.0f / 32.0f)); }
inline void decode_row(const uint32_t* bits, const uint8_t* codes, float base, int64_t n, int f, float* y) {
    const int V = step_weights(f), k = step_bits(f);
    for (int t = 0; t < (int) (n / V); ++t) {
        const uint32_t w = window(bits, t, k);
        const float sc = scale_of(codes[V * t / kBlock], base);
        for (int v = 0; v < V; ++v) y[V * t + v] = (float) entry(f, w, v) * sc;
    }
}

}  // namespace strata::quant::trellis
