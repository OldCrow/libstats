// Scalar fallback implementations - no SIMD instructions
// These implementations work on any CPU and serve as the baseline

#include "libstats/common/simd_implementation_common.h"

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
    // The size from which should_use_simd() says yes.
    return arch::simd::SIMDPolicy::getMinThreshold();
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
    // The register width of the instruction set in use. get_optimal_simd_block_size() is a tuning
    // constant per vendor (48 on Apple Silicon, 4 on an AVX-512 CPU).
    return arch::simd::SIMDPolicy::getOptimalBlockSize();
}

}  // namespace ops
}  // namespace simd
}  // namespace stats

#define LIBSTATS_BATCH_KERNELS_TABLE kBatchKernelsFallback
#include "batch_kernels.inc"
