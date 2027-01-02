#pragma once

// AQ-7: simd.h removed — no SIMD types are used in safety.h declarations.
#include "math_constants.h"
#include "statistical_constants.h"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>  // SIZE_MAX, uintptr_t (required explicitly on libstdc++)
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

/**
 * @file safety.h
 * @brief Numerical stability utilities and a debug check for overlapping ranges
 *
 * ## Design Pattern for Safety Functions
 *
 * This module uses a dual-layer approach for mathematical safety functions:
 *
 * 1. **Scalar Functions (inline)**: Small, frequently-used functions like safe_log(),
 *    safe_exp(), safe_sqrt() are implemented as inline functions in this header
 *    for maximum performance. These handle edge cases and provide numerically
 *    stable versions of standard math functions.
 *
 * 2. **Vector Functions (compiled)**: Larger, more complex functions like
 *    vector_safe_log(), vector_safe_exp(), vector_safe_sqrt() are implemented
 *    in safety.cpp. These functions:
 *    - Use SIMD optimization for large arrays
 *    - Fall back to scalar implementations for small arrays
 *    - Call the inline scalar functions to ensure consistent behavior
 *    - Handle memory layout and chunking for optimal performance
 *
 * This design ensures that:
 * - Single-value operations are fast (inlined)
 * - Array operations are optimized (vectorized when beneficial)
 * - Behavior is consistent between scalar and vector operations
 * - Code duplication is minimized
 */

namespace stats {
namespace detail {

//==============================================================================
// OVERLAPPING RANGES
//==============================================================================

/**
 * @brief Test whether two same-length ranges share any storage
 * @param first Start of the first range
 * @param second Start of the second range
 * @param count Number of elements in each range
 * @return true if the two ranges overlap
 *
 * Compares addresses as integers rather than pointers: relational comparison of
 * pointers into unrelated objects is unspecified.
 */
template <typename T, typename U>
[[nodiscard]] inline bool spans_overlap(const T* first, const U* second,
                                        std::size_t count) noexcept {
    if (first == nullptr || second == nullptr || count == 0) {
        return false;
    }

    const uintptr_t first_begin = reinterpret_cast<uintptr_t>(first);
    const uintptr_t first_end = first_begin + count * sizeof(T);
    const uintptr_t second_begin = reinterpret_cast<uintptr_t>(second);
    const uintptr_t second_end = second_begin + count * sizeof(U);

    return first_begin < second_end && second_begin < first_end;
}

/**
 * @brief Debug-only check that compiles to nothing in release builds
 */
#ifdef NDEBUG
    #define LIBSTATS_ASSERT_NO_OVERLAP(in_ptr, out_ptr, count, context)                            \
        do {                                                                                       \
        } while (false)
#else
    #define LIBSTATS_ASSERT_NO_OVERLAP(in_ptr, out_ptr, count, context)                            \
        assert(!stats::detail::spans_overlap((in_ptr), (out_ptr), (count)) &&                      \
               "Input and output ranges must not overlap in " context)
#endif

//==============================================================================
// NUMERICAL SAFETY AND VALIDATION
//==============================================================================

/**
 * @brief Check if a value is finite and valid for computation
 * @param value Value to check
 * @param name Variable name for error messages
 * @throws std::runtime_error if value is not finite
 */
inline void check_finite(double value, const std::string& name = "value") {
    if (!std::isfinite(value)) {
        throw std::runtime_error("Value " + name + " is not finite: " + std::to_string(value));
    }
}

/**
 * @brief Clamp probability to valid range [MIN_PROBABILITY, MAX_PROBABILITY]
 * @param prob Probability to clamp
 * @return Clamped probability; NaN for NaN
 */
inline double clamp_probability(double prob) noexcept {
    if (std::isnan(prob))
        return prob;
    if (prob <= 0.0)
        return detail::MIN_PROBABILITY;
    if (prob >= 1.0)
        return detail::MAX_PROBABILITY;
    return prob;
}

/**
 * @brief Clamp log probability to valid range
 * @param log_prob Log probability to clamp
 * @return Clamped log probability; NaN for NaN
 */
inline double clamp_log_probability(double log_prob) noexcept {
    if (std::isnan(log_prob))
        return log_prob;
    if (log_prob > 0.0)
        return detail::MAX_LOG_PROBABILITY;
    if (log_prob < detail::MIN_LOG_PROBABILITY) {
        return detail::MIN_LOG_PROBABILITY;
    }
    return log_prob;
}

/**
 * @brief Safe logarithm that handles edge cases
 * @param value Value to take logarithm of
 * @return Safe logarithm, clamped to valid range; NaN for NaN
 */
inline double safe_log(double value) noexcept {
    if (value <= 0.0) {
        return detail::MIN_LOG_PROBABILITY;
    }
    if (std::isinf(value)) {
        // +inf is the mathematically correct log of +inf.
        // Returning DBL_MAX would silently mislead isinf() checks downstream.
        return std::numeric_limits<double>::infinity();
    }
    return std::log(value);
}

/**
 * @brief Safe exponential that handles edge cases
 * @param value Value to exponentiate
 * @return Safe exponential, clamped to valid range; NaN for NaN
 */
inline double safe_exp(double value) noexcept {
    if (std::isnan(value))
        return value;
    if (value < detail::MIN_LOG_PROBABILITY) {
        // True IEEE 754 underflow: exp(value) is mathematically 0. Returning
        // MIN_PROBABILITY would silently inflate near-zero probabilities and
        // corrupt mixture weights and likelihood sums.
        return 0.0;
    }
    if (value > detail::LOG_EXP_OVERFLOW_THRESHOLD) {  // Prevent overflow
        return std::numeric_limits<double>::max();
    }

    double result = std::exp(value);
    // Underflow that slipped past the early guard: std::exp returned 0 for a
    // finite, representable input. This is correct IEEE arithmetic, not an error.
    if (result == 0.0 && std::isfinite(value)) {
        return 0.0;
    }
    return result;
}

/**
 * @brief Safe square root that handles edge cases
 * @param value Value to take square root of
 * @return Safe square root, returns 0 for negative inputs; NaN for NaN
 */
inline double safe_sqrt(double value) noexcept {
    if (value < 0.0) {
        return 0.0;
    }
    if (std::isinf(value)) {
        return std::numeric_limits<double>::max();
    }
    return std::sqrt(value);
}

//==============================================================================
// VECTORIZED SAFETY FUNCTIONS
//==============================================================================

// =============================================================================
// DEFERRED: Vectorized safety batch operations
// These seven functions have no callers in the current codebase.
// They are intended for future log-space SIMD pipelines in distributions
// that use safe_log/safe_exp/safe_sqrt heavily (e.g. Pareto, LogNormal,
// Weibull, Rayleigh log-space batch paths).
//
// Prerequisite for all: integration with the VectorOps pipeline pattern
//   (scalar_func / batch_func / parallel_func lambdas) so that
//   *BatchUnsafeImpl() can call them alongside vector_log/vector_exp.
//   Currently VectorOps handles safe_log/exp inline; a dedicated safe-vector
//   primitive is only worth adding when a distribution's hot path becomes
//   bottlenecked by the scalar safety check overhead at large batch sizes.
//
// Implementation in: src/safety.cpp (stubs; forward to scalar safe_* loops).
// =============================================================================
void vector_safe_log(std::span<const double> input, std::span<double> output) noexcept;
void vector_safe_exp(std::span<const double> input, std::span<double> output) noexcept;
void vector_safe_sqrt(std::span<const double> input, std::span<double> output) noexcept;
void vector_clamp_probability(std::span<const double> input, std::span<double> output) noexcept;
void vector_clamp_log_probability(std::span<const double> input, std::span<double> output) noexcept;

// Dispatch helpers for the above (deferred alongside the functions themselves):
[[nodiscard]] bool should_use_vectorized_safety(std::size_t size) noexcept;
[[nodiscard]] std::size_t vectorized_safety_threshold() noexcept;

}  // namespace detail
}  // namespace stats
