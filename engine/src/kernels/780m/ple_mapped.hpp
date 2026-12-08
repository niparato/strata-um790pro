#pragma once
#include <cstdint>
namespace strata::kernels {
void ple_mapped_iq4nl(const uint8_t* table, uint64_t table_rows, const uint32_t* rows,
                      int count, float* out, void* stream);
// Debug-only work-group stamps: start, after wait (there is none), all waves finished.
void ple_mapped_iq4nl_timeline(const uint8_t* table, uint64_t table_rows, const uint32_t* rows,
                               int count, float* out, uint64_t* trace, void* stream);
}
