#!/usr/bin/env python3
"""Add router-probability recording to a private copy of the engine source."""
import sys
from pathlib import Path
p = Path(sys.argv[1]) / 'src/prefill/prefill.cpp'
s = p.read_text()
changes = [
    ('''    std::vector<uint16_t> all((size_t) (T * ld)), take((size_t) (rows * n));
    cudaDeviceSynchronize();
    cudaMemcpy(all.data(), X, all.size() * 2, cudaMemcpyDeviceToHost);
    for (int64_t r = 0; r < rows; ++r) std::memcpy(&take[(size_t) (r * n)], &all[(size_t) (r * every * ld)], (size_t) n * 2);''',
     '''    if (T <= 0 || n <= 0 || ld < n) throw std::runtime_error("STRATA_DUMP_DENSE: invalid recorded stage dimensions");
    const size_t bytes = kind == 2 ? sizeof(float) : sizeof(uint16_t);
    std::vector<uint8_t> all((size_t) ((T - 1) * ld + n) * bytes), take((size_t) (rows * n) * bytes);
    if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpy(all.data(), X, all.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
        throw std::runtime_error("STRATA_DUMP_DENSE: cannot synchronize/copy recorded stage");
    for (int64_t r = 0; r < rows; ++r) std::memcpy(&take[(size_t) (r * n) * bytes], &all[(size_t) (r * every * ld) * bytes], (size_t) n * bytes);'''),
    ('std::fwrite(take.data(), 2, take.size(), f) != take.size()', 'std::fwrite(take.data(), 1, take.size(), f) != take.size()'),
    ('void dump_moe_rows(int64_t l, const float* mixed, const int32_t* ids, int64_t T,',
     'void dump_moe_rows(int64_t l, const float* mixed, const int32_t* ids, const float* probs, int64_t T,'),
    ('dump_moe_rows(l, m.mixed, ids_h, T, N, K)', 'dump_moe_rows(l, m.mixed, ids_h, m.w, T, N, K)'),
    ('dump_moe_rows(l, m.mixed, lb.ids + t0 * K, T, N, K)', 'dump_moe_rows(l, m.mixed, lb.ids + t0 * K, lb.w + t0 * K, T, N, K)'),
    ('        throw std::runtime_error("STRATA_DUMP_MOE_INPUT: cannot write " + name);\n}\nbool native_proj',
     '''        throw std::runtime_error("STRATA_DUMP_MOE_INPUT: cannot write " + name);
    std::vector<float> p((size_t) T * K);
    if (cudaMemcpy(p.data(), probs, p.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        throw std::runtime_error("STRATA_DUMP_MOE_INPUT: cannot copy router probabilities");
    f = std::fopen((name + ".probs").c_str(), "ab");
    if (!f) throw std::runtime_error("STRATA_DUMP_MOE_INPUT: cannot open router probabilities");
    const int64_t phdr[3] = {T, K, 2};
    const bool ok = std::fwrite(phdr, sizeof phdr, 1, f) == 1 && std::fwrite(p.data(), sizeof(float), p.size(), f) == p.size();
    if (std::fclose(f) != 0 || !ok) throw std::runtime_error("STRATA_DUMP_MOE_INPUT: cannot write router probabilities");
}
bool native_proj'''),
]
for old, new in changes:
    if s.count(old) != 1:
        raise RuntimeError('recorder patch context not found exactly once: ' + old[:80])
    s = s.replace(old, new, 1)
p.write_text(s)
