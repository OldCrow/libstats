#pragma once

// Mean and sum of squared deviations of a sample, one algorithm for every size (#283).
//
// Two passes over the data. The first estimates the mean from differences to the first value, so
// constant data gives a deviation of exactly 0. The second sums the deviations from that estimate
// and their squares, and corrects both results for the estimate's rounding error.
//
// The bits depend on the data alone: the sums use a fixed number of lanes and fixed blocks, added
// in a fixed order, whatever vector width the compiler picks. That needs floating-point
// contraction off, as it is for all of libstats. The block sums keep rounding error from growing
// with the sample size as a single running sum's does.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>

namespace stats::detail {

// Compares the values themselves: a variance computed from equal values can round to above 0.
[[nodiscard]] inline bool allEqual(std::span<const double> x) noexcept {
    return std::all_of(x.begin(), x.end(), [&](double v) { return v == x.front(); });
}

// A power of two near the largest |x|, 1 for all zeros. Dividing finite data by it changes no bits,
// and keeps the squares a fit forms inside double's range whatever the data's units: squares of
// values past 1e154 overflow, and of values below 1e-154 vanish.
[[nodiscard]] inline double powerOfTwoUnit(std::span<const double> x) noexcept {
    double largest = 0.0;
    for (double v : x)
        largest = std::max(largest, std::abs(v));
    return largest > 0.0 ? std::ldexp(1.0, std::ilogb(largest)) : 1.0;
}

struct SampleMoments {
    double mean;
    double sumSquares;  // Σ(x − mean)²
};

struct DeviationSums {
    double sum;
    double squares;
};

// Σ(x − origin) and Σ(x − origin)².
[[nodiscard]] inline DeviationSums deviationSums(std::span<const double> x,
                                                 double origin) noexcept {
    constexpr std::size_t kLanes = 8;
    constexpr std::size_t kBlock = 1024;  // a multiple of kLanes

    DeviationSums total{0.0, 0.0};
    for (std::size_t start = 0; start < x.size(); start += kBlock) {
        const std::span<const double> block = x.subspan(start, std::min(kBlock, x.size() - start));
        std::array<double, kLanes> sum{}, squares{};
        std::size_t i = 0;
        for (; i + kLanes <= block.size(); i += kLanes) {
            for (std::size_t j = 0; j < kLanes; ++j) {
                const double d = block[i + j] - origin;
                sum[j] += d;
                squares[j] += d * d;
            }
        }
        for (std::size_t j = 0; i + j < block.size(); ++j) {
            const double d = block[i + j] - origin;
            sum[j] += d;
            squares[j] += d * d;
        }
        for (std::size_t width = kLanes / 2; width > 0; width /= 2) {
            for (std::size_t j = 0; j < width; ++j) {
                sum[j] += sum[j + width];
                squares[j] += squares[j + width];
            }
        }
        total.sum += sum[0];
        total.squares += squares[0];
    }
    return total;
}

// x must not be empty.
[[nodiscard]] inline SampleMoments sampleMoments(std::span<const double> x) noexcept {
    const double n = static_cast<double>(x.size());
    const double estimate = x.front() + deviationSums(x, x.front()).sum / n;
    const DeviationSums d = deviationSums(x, estimate);
    const double correction = d.sum / n;
    return {estimate + correction, d.squares - d.sum * correction};
}

}  // namespace stats::detail
