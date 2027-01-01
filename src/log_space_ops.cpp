#include "libstats/core/log_space_ops.h"

#include "batch_scratch.h"
#include "libstats/core/math_constants.h"
#include "libstats/core/safety.h"
#include "libstats/core/statistical_constants.h"
#include "libstats/platform/simd.h"
#include "libstats/platform/simd_policy.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace stats {

// =============================================================================
// CORE LOG-SPACE OPERATIONS
// =============================================================================

double LogSpaceOps::logSumExp(double logA, double logB) noexcept {
    // A NaN propagates, as in logSumExpArray (isLogZero would count it as log-zero).
    if (std::isnan(logA) || std::isnan(logB)) {
        return logA + logB;
    }
    if (logA == LOG_ZERO) {
        return logB;
    }
    if (logB == LOG_ZERO) {
        return logA;
    }

    // Ensure logA >= logB for numerical stability
    if (logA < logB) {
        std::swap(logA, logB);
    }

    if (std::isinf(logA)) {
        return logA;  // +inf: with two of them the difference would be NaN
    }

    double diff = logB - logA;  // diff is in (-inf, 0]

    // If the difference is too large, the smaller term is negligible
    if (diff < LOG_SUM_THRESHOLD) {
        return logA;
    }

    // Always use the numerically-exact direct computation.
    // The lookup table (1024 points over [-50,0], step ~0.049) only achieves
    // ~6e-5 interpolation accuracy — insufficient for the 1e-9 tolerances
    // required by log-space arithmetic tests and downstream callers.
    return logA + std::log1p(std::exp(diff));
}

double LogSpaceOps::logSumExpArray(const double* logValues, std::size_t size) noexcept {
    if (size == 0) {
        return LOG_ZERO;
    }

    if (size == 1) {
        return logValues[0];
    }

    // logSumExpArrayFallback is partial-SIMD: VectorOps::scalar_add +
    // VectorOps::vector_exp vectorise the expensive shift+exponentiate step;
    // the horizontal reduction is a scalar loop (no vector_hadd primitive yet).
    // Gate to promote to full-SIMD: implement vector_hadd across all five
    // SIMD backends (SSE2/AVX/AVX2/NEON/AVX-512) once logSumExpArray becomes
    // a measured bottleneck or a second caller needs a reduction primitive.
    if constexpr (arch::simd::has_simd_support()) {
        if (arch::simd::SIMDPolicy::shouldUseSIMD(size)) {
            return logSumExpArrayFallback(logValues, size);
        }
    }
    return logSumExpArrayScalar(logValues, size);
}

void LogSpaceOps::precomputeLogMatrix(const double* probMatrix, double* logMatrix, std::size_t rows,
                                      std::size_t cols) noexcept {
    const std::size_t total_size = rows * cols;

    // Use SIMD for large matrices
    if constexpr (arch::simd::has_simd_support()) {
        if (arch::simd::SIMDPolicy::shouldUseSIMD(total_size)) {
            // vector_log gives NaN for a negative value; safeLog gives log-zero, and NaN only for
            // NaN. Telling them apart needs the input, so the logs go through a stack buffer: the
            // caller may pass one matrix as both.
            alignas(64) double logs[detail::batch_scratch::kChunkCapacity];
            detail::batch_scratch::forEachChunk(total_size, [&](std::size_t off, std::size_t n) {
                arch::simd::VectorOps::vector_log(probMatrix + off, logs, n);
                for (std::size_t k = 0; k < n; ++k)
                    logMatrix[off + k] = probMatrix[off + k] <= 0.0 ? LOG_ZERO : logs[k];
            });
            return;
        }
    }

    // Scalar fallback
    for (std::size_t i = 0; i < total_size; ++i) {
        logMatrix[i] = safeLog(probMatrix[i]);
    }
}

void LogSpaceOps::logMatrixVectorMultiply(const double* logMatrix, const double* logVector,
                                          double* result, std::size_t rows,
                                          std::size_t cols) noexcept {
    // Initialize result vector
    for (std::size_t i = 0; i < rows; ++i) {
        result[i] = LOG_ZERO;
    }

    // Perform matrix-vector multiplication in log space
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            const std::size_t matrix_idx = i * cols + j;
            const double logProduct = logMatrix[matrix_idx] + logVector[j];

            result[i] = logSumExp(result[i], logProduct);
        }
    }
}

void LogSpaceOps::logMatrixVectorMultiplyTransposed(const double* logMatrix,
                                                    const double* logVector, double* result,
                                                    std::size_t rows, std::size_t cols) noexcept {
    // Initialize result vector
    for (std::size_t j = 0; j < cols; ++j) {
        result[j] = LOG_ZERO;
    }

    // Perform transposed matrix-vector multiplication in log space
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            const std::size_t matrix_idx = i * cols + j;
            const double logProduct = logMatrix[matrix_idx] + logVector[i];

            result[j] = logSumExp(result[j], logProduct);
        }
    }
}

// =============================================================================
// PARTIAL-SIMD IMPLEMENTATION (shift+exp via VectorOps; reduction scalar)
// =============================================================================

namespace {
// The largest value, or NaN when any element is NaN: NaN propagates, as through every scalar and
// batch method of the library (docs/PARALLEL_BATCH_PROCESSING_GUIDE.md). Before, the scalar path
// skipped a NaN and the SIMD path (n >= the SIMD minimum) returned a finite wrong value
// (docs/SIMD_THREADING_AUDIT.md S2).
double maxOrNaN(const double* v, std::size_t size) noexcept {
    double m = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < size; ++i) {
        if (std::isnan(v[i]))
            return v[i];
        if (v[i] > m)
            m = v[i];
    }
    return m;
}
}  // namespace

double LogSpaceOps::logSumExpArrayFallback(const double* logValues, std::size_t size) noexcept {
    const double max_val = maxOrNaN(logValues, size);
    if (std::isnan(max_val)) {
        return max_val;
    }

    if (std::isinf(max_val) && max_val < 0) {
        return LOG_ZERO;
    }

    // Shift by -max_val and exponentiate using SIMD, then reduce scalar, a chunk at a time through
    // a stack buffer (leaves the caller's data alone, and allocates nothing: batch_scratch.h). The
    // sum runs over the elements in the same order as one unchunked pass, so it is the same sum.
    alignas(64) double scratch[detail::batch_scratch::kChunkCapacity];
    double sum_exp = detail::ZERO_DOUBLE;
    detail::batch_scratch::forEachChunk(size, [&](std::size_t off, std::size_t n) {
        arch::simd::VectorOps::scalar_add(logValues + off, -max_val, scratch, n);
        arch::simd::VectorOps::vector_exp(scratch, scratch, n);
        // Horizontal sum — scalar because no vector_hadd primitive exists yet. Infinite inputs are
        // skipped, as in logSumExpArrayScalar (with max_val = +inf, inf - inf would be NaN).
        for (std::size_t i = 0; i < n; ++i) {
            if (std::isfinite(logValues[off + i]))
                sum_exp += scratch[i];
        }
    });

    return detail::safe_log(sum_exp) + max_val;
}

double LogSpaceOps::logSumExpArrayScalar(const double* logValues, std::size_t size) noexcept {
    // Find the maximum value for numerical stability
    const double max_val = maxOrNaN(logValues, size);
    if (std::isnan(max_val)) {
        return max_val;
    }

    // Handle the case where all values are -infinity
    if (std::isinf(max_val) && max_val < 0) {
        return LOG_ZERO;
    }

    // Compute sum of exp(logValues[i] - max_val)
    double sum_exp = detail::ZERO_DOUBLE;
    for (std::size_t i = 0; i < size; ++i) {
        double val = logValues[i];
        if (std::isfinite(val)) {
            sum_exp += std::exp(val - max_val);
        }
    }

    return detail::safe_log(sum_exp) + max_val;
}

// =============================================================================
// INTEGRATION WITH EXISTING SIMD INFRASTRUCTURE
// =============================================================================
//
// LogSpaceOps integrates with the existing arch::simd::VectorOps infrastructure
// rather than implementing its own platform-specific SIMD code.
// This ensures consistency and leverages the well-tested SIMD implementations.

}  // namespace stats
