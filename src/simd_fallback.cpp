// Scalar fallback implementations - no SIMD instructions
// These implementations work on any CPU and serve as the baseline

#include "libstats/common/simd_implementation_common.h"

#include <algorithm>
#include <cmath>

namespace stats {
namespace simd {
namespace ops {

//========== Fallback Implementations (Scalar) ==========

double VectorOps::dot_product_fallback(const double* a, const double* b,
                                       std::size_t size) noexcept {
    double sum = detail::ZERO_DOUBLE;
    for (std::size_t i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void VectorOps::vector_add_fallback(const double* a, const double* b, double* result,
                                    std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i) {
        result[i] = a[i] + b[i];
    }
}

void VectorOps::vector_subtract_fallback(const double* a, const double* b, double* result,
                                         std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i) {
        result[i] = a[i] - b[i];
    }
}

void VectorOps::vector_multiply_fallback(const double* a, const double* b, double* result,
                                         std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i) {
        result[i] = a[i] * b[i];
    }
}

void VectorOps::scalar_multiply_fallback(const double* a, double scalar, double* result,
                                         std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i) {
        result[i] = a[i] * scalar;
    }
}

void VectorOps::scalar_add_fallback(const double* a, double scalar, double* result,
                                    std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i) {
        result[i] = a[i] + scalar;
    }
}

void VectorOps::vector_exp_fallback(const double* values, double* results,
                                    std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i) {
        results[i] = std::exp(values[i]);
    }
}

void VectorOps::vector_log_fallback(const double* values, double* results,
                                    std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i) {
        results[i] = std::log(values[i]);
    }
}

void VectorOps::vector_pow_fallback(const double* base, double exponent, double* results,
                                    std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i) {
        results[i] = std::pow(base[i], exponent);
    }
}

void VectorOps::vector_erf_fallback(const double* values, double* results,
                                    std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i) {
        results[i] = std::erf(values[i]);
    }
}

void VectorOps::vector_pow_elementwise_fallback(const double* base, const double* exponent,
                                                double* results, std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i) {
        results[i] = std::pow(base[i], exponent[i]);
    }
}

void VectorOps::vector_cos_fallback(const double* values, double* results,
                                    std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i) {
        results[i] = std::cos(values[i]);
    }
}

void VectorOps::vector_sin_fallback(const double* values, double* results,
                                    std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i) {
        results[i] = std::sin(values[i]);
    }
}

//========== Helper Functions with Platform-Aware Optimization ==========

bool VectorOps::should_use_simd(std::size_t size) noexcept {
    // Delegate to the centralized SIMD policy
    return arch::simd::SIMDPolicy::shouldUseSIMD(size);
}

std::size_t VectorOps::min_simd_size() noexcept {
    // Return platform-adaptive minimum size, ensuring it's at least as large as the vector width
    std::size_t platform_min = stats::arch::get_min_simd_size();
    std::size_t vector_width = double_vector_width();
    return std::max(platform_min, vector_width);
}

bool VectorOps::supports_vectorization() noexcept {
// Check if any form of vectorization is available
// This includes SIMD or platform-specific optimizations
#if defined(LIBSTATS_HAS_AVX512) || defined(LIBSTATS_HAS_AVX2) || defined(LIBSTATS_HAS_AVX) ||     \
    defined(LIBSTATS_HAS_SSE2) || defined(LIBSTATS_HAS_NEON)
    return true;
#else
    // Even without SIMD, we can provide vectorization through
    // optimized scalar implementations and compiler auto-vectorization
    return true;
#endif
}

std::size_t VectorOps::double_vector_width() noexcept {
    // Return platform-optimal SIMD register width for double precision
    return stats::arch::get_optimal_simd_block_size();
}

}  // namespace ops
}  // namespace simd
}  // namespace stats

#define LIBSTATS_BATCH_KERNELS_TABLE kBatchKernelsFallback
#include "batch_kernels.inc"
