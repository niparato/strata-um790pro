#pragma once
#include <cstddef>
#include <cstdint>

namespace kb {
constexpr int kRoofShapes = 4;
extern const char* const roof_shapes[kRoofShapes + 3];
// Reads `bytes` bytes from base + off, or from each of the first *n of the `cap` pointers.
void roof_launch(int shape, const void* base, const unsigned long long* ptrs, const int32_t* n, int cap, size_t off, size_t bytes, unsigned* sink,
                 void* stream);
void empty_launch(void* stream);
}  // namespace kb
