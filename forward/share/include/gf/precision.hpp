#pragma once

namespace gf {
#ifdef GF_DOUBLE_PRECISION
using Real = double;
#else
using Real = float;
#endif
inline constexpr bool single_precision = sizeof(Real) == sizeof(float);
}  // namespace gf
