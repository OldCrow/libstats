#include "libstats/core/safety.h"

#include "batch_scratch.h"
#include "libstats/core/math_constants.h"
#include "libstats/core/statistical_constants.h"
#include "libstats/platform/simd.h"

#include <algorithm>
#include <cmath>

/**
 * @file safety.cpp
 * @brief Implementation of vectorized safety functions with SIMD optimization
 *
 * This file implements the vectorized versions of safety functions declared in safety.h.
 * These functions are designed to work efficiently with arrays of data using SIMD
 * when beneficial, while maintaining consistency with their scalar counterparts.
 *
 * ## Implementation Strategy
 *
 * Each vectorized function follows this pattern:
 * 1. Size validation: Ensure input and output arrays match
 * 2. Threshold check: Use SIMD only for arrays >= VECTORIZED_THRESHOLD (32 elements)
 * 3. SIMD processing: Process data in SIMD-width chunks when beneficial
 * 4. Scalar fallback: Use inline scalar functions for remainder and small arrays
 *
 * This ensures optimal performance across different array sizes while maintaining
 * behavioral consistency with the inline scalar functions in safety.h.
 */

namespace stats {
namespace detail {

//==============================================================================
// VECTORIZED SAFETY FUNCTIONS IMPLEMENTATION
//==============================================================================

// Minimum array size threshold for vectorized operations
constexpr std::size_t VECTORIZED_THRESHOLD = 32;

bool should_use_vectorized_safety(std::size_t size) noexcept {
    return size >= VECTORIZED_THRESHOLD && arch::simd::SIMDPolicy::shouldUseSIMD(size);
}

std::size_t vectorized_safety_threshold() noexcept {
    return VECTORIZED_THRESHOLD;
}

void vector_safe_log(std::span<const double> input, std::span<double> output) noexcept {
    if (input.size() != output.size()) {
        return;  // Size mismatch - fail silently in noexcept function
    }

    const std::size_t size = input.size();

    if (should_use_vectorized_safety(size)) {
        // vector_log gives NaN or -inf for a value <= 0; safe_log gives MIN_LOG_PROBABILITY, and
        // NaN only for NaN. Telling them apart needs the input, so the logs go through a stack
        // buffer: the caller may pass one array as both. +inf gives +inf in both.
        alignas(64) double logs[batch_scratch::kChunkCapacity];
        batch_scratch::forEachChunk(size, [&](std::size_t off, std::size_t n) {
            arch::simd::VectorOps::vector_log(input.data() + off, logs, n);
            for (std::size_t k = 0; k < n; ++k)
                output[off + k] = input[off + k] <= 0.0 ? detail::MIN_LOG_PROBABILITY : logs[k];
        });
        return;
    }

    for (std::size_t i = 0; i < size; ++i) {
        output[i] = safe_log(input[i]);
    }
}

void vector_safe_exp(std::span<const double> input, std::span<double> output) noexcept {
    if (input.size() != output.size()) {
        return;  // Size mismatch - fail silently in noexcept function
    }

    const std::size_t size = input.size();

    // Scalar loop: safe_exp has clamping behaviour (underflow→0,
    // overflow→max()) that differs by more than 1 ULP from the raw SIMD exp
    // at extreme magnitudes.  A fixup loop after vector_exp would negate the
    // throughput gain for typical use (mostly normal-range probabilities)
    // without an authoritative threshold from profiling.
    for (std::size_t i = 0; i < size; ++i) {
        output[i] = safe_exp(input[i]);
    }
}

void vector_safe_sqrt(std::span<const double> input, std::span<double> output) noexcept {
    if (input.size() != output.size()) {
        return;  // Size mismatch - fail silently in noexcept function
    }

    const std::size_t size = input.size();

    // For now, use single-pass scalar processing
    // Future optimization: implement SIMD-accelerated safe_sqrt in simd_avx.cpp etc.
    for (std::size_t i = 0; i < size; ++i) {
        output[i] = safe_sqrt(input[i]);
    }
}

void vector_clamp_probability(std::span<const double> input, std::span<double> output) noexcept {
    if (input.size() != output.size()) {
        return;  // Size mismatch - fail silently in noexcept function
    }

    const std::size_t size = input.size();
    for (std::size_t i = 0; i < size; ++i) {
        output[i] = clamp_probability(input[i]);
    }
}

void vector_clamp_log_probability(std::span<const double> input,
                                  std::span<double> output) noexcept {
    if (input.size() != output.size()) {
        return;  // Size mismatch - fail silently in noexcept function
    }

    const std::size_t size = input.size();
    for (std::size_t i = 0; i < size; ++i) {
        output[i] = clamp_log_probability(input[i]);
    }
}

}  // namespace detail
}  // namespace stats
