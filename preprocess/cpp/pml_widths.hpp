#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

// Structured rectilinear cells are numbered with x fastest.
template <typename Coordinate>
std::array<double, 6> physical_pml_widths(int64_t nx, int64_t ny, int64_t nz,
                                          std::array<int64_t, 6> counts, int64_t nodes,
                                          Coordinate coordinate) {
    const int64_t sizes[] = {nx, ny, nz};
    const int64_t strides[] = {1, nx, nx * ny};
    std::array<double, 6> widths{};
    for (int face = 0; face < 6; ++face) {
        const int axis = face / 2;
        if (counts[face] == 0)
            continue;
        if (counts[face] < 0 || counts[face] > sizes[axis])
            throw std::invalid_argument("Invalid PML layer count");
        double lower = std::numeric_limits<double>::infinity();
        double upper = -lower;
        for (int64_t cell = 0; cell < nx * ny * nz; ++cell) {
            const auto index = cell / strides[axis] % sizes[axis];
            const auto depth = face % 2 ? sizes[axis] - 1 - index : index;
            if (depth >= counts[face])
                continue;
            for (int64_t node = 0; node < nodes; ++node) {
                const double value = coordinate(cell, node, axis);
                lower = std::min(lower, value);
                upper = std::max(upper, value);
            }
        }
        widths[face] = upper - lower;
    }
    return widths;
}
