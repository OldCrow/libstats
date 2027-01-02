#pragma once

// Internal: quantiles of power-law tails, scale · base^(±1/k).
//
// base^(1/k) by pow alone carries the rounding of 1/k times log(base), and exp(log(base)/k) the
// rounding of its exponent. Both reach hundreds of ulps once the result is far from 1 (#334).
// Below, the exponent's rounding is measured and put back, and a power outside the normal range is
// split in two, so that only the product with the scale decides whether the result is in range.

#include "libstats/core/constants.h"
#include "portable_fma.h"

#include <cmath>
#include <limits>

namespace stats {
namespace detail {

/// scale · (base + base_lo)^(sign/k) for scale, base, k > 0, |base_lo| at most an ulp of base and
/// sign = ±1. base_lo carries what rounding removed from base: 1 − p for a small p, say.
inline double scaled_root(double scale, double base, double k, double sign = ONE,
                          double base_lo = ZERO_DOUBLE) noexcept {
    const double e = sign / k;
    if (!std::isfinite(e))
        return scale * std::pow(base, e);
    // 1/k = e + r/k with r = sign − e·k exactly.
    const double log_correction =
        (fma_portable(-e, k, sign) / k) * std::log(base) + e * std::log1p(base_lo / base);
    const double power = std::pow(base, e);
    if (power >= std::numeric_limits<double>::min() && std::isfinite(power))
        return scale * (power * std::exp(log_correction));
    const double half = std::pow(base, HALF * e);
    return ((scale * half) * std::exp(log_correction)) * half;
}

}  // namespace detail
}  // namespace stats
