// A file of matrices in the trellis code (made by quant/fn/tie_dense.py of the parent repository), and its matrices on the GPU.
#pragma once
#include "strata/kernels/trellis_780m.hpp"

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace strata::kernels {

/// "TRELLIS1", int32 count, then for every matrix char name[64], int32 format, inputs, rows, float base, int64 offset, bytes; the matrices as strata/quant/trellis.hpp describes them.
class TrellisFile {
public:
    explicit TrellisFile(const std::string& path);                                              ///< throws when it is not such a file
    bool has(const std::string& name) const { return find(name) != nullptr; }
    /// The matrix on the current device (the caller frees `tiles`), with its output pointer empty. Throws when its size is another one or the file is cut off.
    TrellisMatrix load(const std::string& name, int n_in, int n_out);

private:
    struct Entry { char name[64]; int32_t f, n, rows; float base; int64_t at, bytes; };
    const Entry* find(const std::string& name) const;
    std::string path_;
    std::ifstream file_;
    std::vector<Entry> index_;
};

}  // namespace strata::kernels
