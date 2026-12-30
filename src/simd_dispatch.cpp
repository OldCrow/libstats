#include "libstats/common/distribution_impl_common.h"  // SIMD + parallel (AQ-7)
// Main SIMD dispatch logic — NO SIMD intrinsics in this file.
// The dispatch table (makeDispatchTable) is the single change point for tier selection:
//   Adding a new SIMD tier: edit makeDispatchTable() only.
//   Adding a new op: add a pointer to DispatchTable (simd.h), set it in
//   makeDispatchTable(), add a 2-line public method in the section below.

#include "batch_kernels.h"
#include "batch_scratch.h"
#include "libstats/core/math_constants.h"
#include "libstats/core/statistical_constants.h"
#include "libstats/platform/cpu_detection.h"
#include "libstats/platform/platform_constants.h"
#include "libstats/platform/simd.h"
#include "libstats/platform/simd_policy.h"
#include "simd_gates.h"

#include <algorithm>
#include <cmath>
#include <corvus/corvus.h>
#include <cstdint>  // uintptr_t (required explicitly on libstdc++)
#include <cstring>
#include <limits>
#include <span>
#include <string>

namespace stats {
namespace simd {
namespace ops {

using stats::detail::batch_scratch::forWholeVectors;

namespace {
// erf on every x86 tier is corvus (v3.0.0): 1.3x (AVX2) to 2.7x (AVX-512) faster than the retired
// musl-derived tier kernels (docs/bench-evidence/). corvus picks its tier from its own CPUID;
// LIBSTATS_MAX_SIMD_TIER caps a fetched corvus at build time (cmake/FindOrFetchCorvus.cmake) but
// not a system one. NEON keeps vector_erf_neon, which is faster than corvus there.
[[maybe_unused]] void vector_erf_corvus(const double* values, double* results,
                                        std::size_t size) noexcept {
    corvus::erf(std::span<const double>{values, size}, std::span<double>{results, size});
}

// Elements before the first 32-byte boundary of out, on the AVX tier only; else 0
// (batch_kernels.h, kAlignedHeadMin).
std::size_t alignedHead([[maybe_unused]] bool align_output, [[maybe_unused]] const double* out,
                        [[maybe_unused]] std::size_t size) noexcept {
#ifdef LIBSTATS_HAS_AVX
    if (align_output && size >= stats::detail::kAlignedHeadMin)
        return (32 - reinterpret_cast<std::uintptr_t>(out) % 32) % 32 / sizeof(double);
#endif
    return 0;
}

// forWholeVectors, the head first.
template <class Kernel>
void forAlignedVectors(bool align_output, std::size_t width, const double* x, double* out,
                       std::size_t size, const Kernel& kernel) {
    const std::size_t head = alignedHead(align_output, out, size);
    if (head != 0)
        forWholeVectors(width, x, out, head, kernel);
    forWholeVectors(width, x + head, out + head, size - head, kernel);
}

// Copies n > 0 elements into a block and repeats the last up to a multiple of width, for the
// reason forWholeVectors gives. Returns the padded count.
std::size_t copyPadded(const double* from, double* to, std::size_t n, std::size_t width) noexcept {
    const std::size_t padded = (n + width - 1) & ~(width - 1);
    std::copy_n(from, n, to);
    std::fill(to + n, to + padded, from[n - 1]);
    return padded;
}
}  // namespace

//==============================================================================
// makeDispatchTable — selects the best available SIMD tier at process startup.
// Tiers are tested best-first; the first available tier wins and is returned.
// The #ifdef guards remain here (not in the call sites) because the backend
// functions are conditionally compiled. This is the ONLY function that needs
// editing when a new SIMD tier is added to the library.
//==============================================================================

// clang-format off  // Aligned dispatch-table assignments: column alignment is intentional
//                    // and improves readability of the tier-selection ladder.
VectorOps::DispatchTable VectorOps::makeDispatchTable() noexcept {
    DispatchTable t{};

    // Tier: Fallback (always available) — populated first as the safe default.
    t.width = 1;
    t.dot_product = dot_product_fallback;
    t.vector_add = vector_add_fallback;
    t.vector_subtract = vector_subtract_fallback;
    t.vector_multiply = vector_multiply_fallback;
    t.scalar_multiply = scalar_multiply_fallback;
    t.scalar_add = scalar_add_fallback;
    t.vector_exp = vector_exp_fallback;
    t.vector_log = vector_log_fallback;
    t.vector_pow = vector_pow_fallback;
    t.vector_pow_elementwise = vector_pow_elementwise_fallback;
    t.vector_erf = vector_erf_fallback;
    t.vector_cos = vector_cos_fallback;
    t.vector_sin = vector_sin_fallback;

#ifdef LIBSTATS_HAS_NEON
    if (stats::arch::supports_neon()) {
        t.width = 2;
        t.dot_product = dot_product_neon;
        t.vector_add = vector_add_neon;
        t.vector_subtract = vector_subtract_neon;
        t.vector_multiply = vector_multiply_neon;
        t.scalar_multiply = scalar_multiply_neon;
        t.scalar_add = scalar_add_neon;
        t.vector_exp = vector_exp_neon;
        t.vector_log = vector_log_neon;
        t.vector_pow = vector_pow_neon;
        t.vector_pow_elementwise = vector_pow_elementwise_neon;
        t.vector_erf = vector_erf_neon;
        t.vector_cos = vector_cos_neon;
        t.vector_sin = vector_sin_neon;
        return t;  // ARM: NEON is the only SIMD tier
    }
#endif

    // x86 tiers: tested best-first; each overwrites the previous on success.
    // AVX512 ⊃ AVX2 ⊃ AVX ⊃ SSE2, so testing from worst to best and
    // overwriting means we always land on the highest available tier.
#ifdef LIBSTATS_HAS_SSE2
    if (stats::arch::supports_sse2()) {
        t.width = 2;
        t.dot_product = dot_product_sse2;
        t.vector_add = vector_add_sse2;
        t.vector_subtract = vector_subtract_sse2;
        t.vector_multiply = vector_multiply_sse2;
        t.scalar_multiply = scalar_multiply_sse2;
        t.scalar_add = scalar_add_sse2;
        t.vector_exp = vector_exp_sse2;
        t.vector_log = vector_log_sse2;
        t.vector_pow = vector_pow_sse2;
        t.vector_pow_elementwise = vector_pow_elementwise_sse2;
        t.vector_erf = vector_erf_corvus;  // SSE2 and every tier above it
        t.vector_cos = vector_cos_sse2;
        t.vector_sin = vector_sin_sse2;
    }
#endif

#ifdef LIBSTATS_HAS_AVX
    if (stats::arch::supports_avx()) {
        t.width = 4;
        t.dot_product = dot_product_avx;
        t.vector_add = vector_add_avx;
        t.vector_subtract = vector_subtract_avx;
        t.vector_multiply = vector_multiply_avx;
        t.scalar_multiply = scalar_multiply_avx;
        t.scalar_add = scalar_add_avx;
        t.vector_exp = vector_exp_avx;
        t.vector_log = vector_log_avx;
        t.vector_pow = vector_pow_avx;
        t.vector_pow_elementwise = vector_pow_elementwise_avx;
        t.vector_cos = vector_cos_avx;
        t.vector_sin = vector_sin_avx;
        t.align_output = true;
    }
#endif

#ifdef LIBSTATS_HAS_AVX2
    // FMA is a separate CPUID bit from AVX2; simd_avx2.cpp assumes both.
    if (stats::arch::simd_gates::avx2Tier()) {
        t.width = 4;
        t.dot_product = dot_product_avx2;
        t.vector_add = vector_add_avx2;
        t.vector_subtract = vector_subtract_avx2;
        t.vector_multiply = vector_multiply_avx2;
        t.scalar_multiply = scalar_multiply_avx2;
        t.scalar_add = scalar_add_avx2;
        t.vector_exp = vector_exp_avx2;
        t.vector_log = vector_log_avx2;
        t.vector_pow = vector_pow_avx2;
        t.vector_pow_elementwise = vector_pow_elementwise_avx2;
        t.align_output = false;
        t.vector_cos = vector_cos_avx2;
        t.vector_sin = vector_sin_avx2;
    }
#endif

#ifdef LIBSTATS_HAS_AVX512
    // simd_avx512.cpp uses AVX-512DQ intrinsics (_mm512_cvtepi64_pd, _mm512_andnot_pd, ...),
    // so F alone is not enough to run these kernels without SIGILL.
    if (stats::arch::simd_gates::avx512Tier()) {
        t.width = 8;
        t.dot_product = dot_product_avx512;
        t.vector_add = vector_add_avx512;
        t.vector_subtract = vector_subtract_avx512;
        t.vector_multiply = vector_multiply_avx512;
        t.scalar_multiply = scalar_multiply_avx512;
        t.scalar_add = scalar_add_avx512;
        t.vector_exp = vector_exp_avx512;
        t.vector_log = vector_log_avx512;
        t.vector_pow = vector_pow_avx512;
        t.vector_pow_elementwise = vector_pow_elementwise_avx512;
        t.align_output = false;
        t.vector_cos = vector_cos_avx512;
        t.vector_sin = vector_sin_avx512;
    }
#endif

    return t;
}

// clang-format on
const VectorOps::DispatchTable& VectorOps::getDispatchTable() noexcept {
    static const DispatchTable table = makeDispatchTable();
    return table;
}

//==============================================================================
// Public interface — each method: one dispatch table call, at any size. Where the tier's tail would
// call libm, forWholeVectors keeps the rest of the batch in the vector code. The arithmetic
// operations round the same either way, and pow has no vector form.
//==============================================================================

// Not elementwise: a short sum keeps its scalar order.
double VectorOps::dot_product(const double* a, const double* b, std::size_t size) noexcept {
    if (!arch::simd::SIMDPolicy::shouldUseSIMD(size))
        return dot_product_fallback(a, b, size);
    return getDispatchTable().dot_product(a, b, size);
}

void VectorOps::vector_add(const double* a, const double* b, double* result,
                           std::size_t size) noexcept {
    const DispatchTable& table = getDispatchTable();
    const std::size_t head = alignedHead(table.align_output, result, size);
    if (head != 0)
        table.vector_add(a, b, result, head);
    table.vector_add(a + head, b + head, result + head, size - head);
}

void VectorOps::vector_subtract(const double* a, const double* b, double* result,
                                std::size_t size) noexcept {
    const DispatchTable& table = getDispatchTable();
    const std::size_t head = alignedHead(table.align_output, result, size);
    if (head != 0)
        table.vector_subtract(a, b, result, head);
    table.vector_subtract(a + head, b + head, result + head, size - head);
}

void VectorOps::vector_multiply(const double* a, const double* b, double* result,
                                std::size_t size) noexcept {
    const DispatchTable& table = getDispatchTable();
    const std::size_t head = alignedHead(table.align_output, result, size);
    if (head != 0)
        table.vector_multiply(a, b, result, head);
    table.vector_multiply(a + head, b + head, result + head, size - head);
}

void VectorOps::scalar_multiply(const double* a, double scalar, double* result,
                                std::size_t size) noexcept {
    const DispatchTable& table = getDispatchTable();
    const std::size_t head = alignedHead(table.align_output, result, size);
    if (head != 0)
        table.scalar_multiply(a, scalar, result, head);
    table.scalar_multiply(a + head, scalar, result + head, size - head);
}

void VectorOps::scalar_add(const double* a, double scalar, double* result,
                           std::size_t size) noexcept {
    const DispatchTable& table = getDispatchTable();
    const std::size_t head = alignedHead(table.align_output, result, size);
    if (head != 0)
        table.scalar_add(a, scalar, result, head);
    table.scalar_add(a + head, scalar, result + head, size - head);
}

void VectorOps::vector_exp(const double* values, double* results, std::size_t size) noexcept {
    const DispatchTable& table = getDispatchTable();
    forAlignedVectors(table.align_output, table.width, values, results, size, table.vector_exp);
}

void VectorOps::vector_log(const double* values, double* results, std::size_t size) noexcept {
    const DispatchTable& table = getDispatchTable();
    forAlignedVectors(table.align_output, table.width, values, results, size, table.vector_log);
}

// log1p(x) = log(u) − ((u − 1) − x)/u, u = 1 + x: u − 1 is exact for u in [½, 2], and the
// correction restores the part of x that rounding u lost, to first order. Built on the dispatched
// vector_log, so every tier gets it (corvus::log1p replaces it from v3.0.0). Each block copies x
// first, so results may alias values; the correction is a batch kernel (batch_kernels.inc), and
// only in a block that holds a rare edge (±0 with its sign, x ≤ −1, +inf, NaN, where the correction
// breaks) does a second pass hand it to std::log1p.
void VectorOps::vector_log1p(const double* values, double* results, std::size_t size) noexcept {
    constexpr std::size_t kBlock = 256;
    const std::size_t width = getDispatchTable().width;
    alignas(64) double x[kBlock];
    alignas(64) double u[kBlock];
    alignas(64) double log_u[kBlock];
    for (std::size_t start = 0; start < size; start += kBlock) {
        const std::size_t n = std::min(kBlock, size - start);
        const std::size_t padded = copyPadded(values + start, x, n, width);
        double* out = results + start;
        scalar_add(x, 1.0, u, padded);
        vector_log(u, log_u, padded);
        const bool ordinary =
            stats::detail::batchKernels().log1p_finish(log_u, u, x, log_u, padded);
        std::copy_n(log_u, n, out);
        if (ordinary) [[likely]]
            continue;
        for (std::size_t i = 0; i < n; ++i) {
            const double xi = x[i];
            if (!(xi > -1.0 && xi < std::numeric_limits<double>::infinity() && xi != 0.0))
                out[i] = std::log1p(xi);
        }
    }
}

// expm1(x) below |x| = ½: x·(1 + x/2! + … + x¹⁵/16!), whose terms fall at least as 1/(2k) and
// whose sixteenth is below 3e-18 relative (1.0 ulp measured); no cancellation. From ½ the
// dispatched vector_exp less 1, where 1 − e^x or e^x − 1 is at least 0.39 of the result's size.
// Built as vector_log1p is: the block copy of x keeps in-place calls legal, the kernel computes
// both forms and selects one, and a block that holds ±0 (with its sign), ±inf or NaN hands them to
// std::expm1.
void VectorOps::vector_expm1(const double* values, double* results, std::size_t size) noexcept {
    constexpr std::size_t kBlock = 256;
    const std::size_t width = getDispatchTable().width;
    alignas(64) double x[kBlock];
    alignas(64) double e[kBlock];
    for (std::size_t start = 0; start < size; start += kBlock) {
        const std::size_t n = std::min(kBlock, size - start);
        const std::size_t padded = copyPadded(values + start, x, n, width);
        double* out = results + start;
        vector_exp(x, e, padded);
        const bool ordinary = stats::detail::batchKernels().expm1_finish(e, x, e, padded, 1.0);
        std::copy_n(e, n, out);
        if (ordinary) [[likely]]
            continue;
        for (std::size_t i = 0; i < n; ++i) {
            const double xi = x[i];
            if (!(std::isfinite(xi) && xi != 0.0))
                out[i] = std::expm1(xi);
        }
    }
}

void VectorOps::vector_pow(const double* base, double exponent, double* results,
                           std::size_t size) noexcept {
    getDispatchTable().vector_pow(base, exponent, results, size);
}

void VectorOps::vector_pow_elementwise(const double* base, const double* exponent, double* results,
                                       std::size_t size) noexcept {
    getDispatchTable().vector_pow_elementwise(base, exponent, results, size);
}

void VectorOps::vector_erf(const double* values, double* results, std::size_t size) noexcept {
#ifdef LIBSTATS_HAS_NEON
    const DispatchTable& table = getDispatchTable();
    forWholeVectors(table.width, values, results, size, table.vector_erf);
#else
    const DispatchTable& table = getDispatchTable();
    const std::size_t head = alignedHead(table.align_output, results, size);
    if (head != 0)
        table.vector_erf(values, results, head);
    table.vector_erf(values + head, results + head, size - head);  // corvus: any place, one result
#endif
}

void VectorOps::vector_cos(const double* values, double* results, std::size_t size) noexcept {
    const DispatchTable& table = getDispatchTable();
    forAlignedVectors(table.align_output, table.width, values, results, size, table.vector_cos);
}

void VectorOps::vector_sin(const double* values, double* results, std::size_t size) noexcept {
    const DispatchTable& table = getDispatchTable();
    forAlignedVectors(table.align_output, table.width, values, results, size, table.vector_sin);
}

//========== Runtime Information Functions ==========

std::string VectorOps::get_active_simd_level() noexcept {
    // Return the highest SIMD level currently available at runtime
#ifdef LIBSTATS_HAS_AVX512
    if (stats::arch::simd_gates::avx512Tier()) {
        return "AVX-512";
    }
#endif

#ifdef LIBSTATS_HAS_AVX2
    if (stats::arch::simd_gates::avx2Tier()) {
        return "AVX2";
    }
#endif

#ifdef LIBSTATS_HAS_AVX
    if (stats::arch::supports_avx()) {
        return "AVX";
    }
#endif

#ifdef LIBSTATS_HAS_SSE2
    if (stats::arch::supports_sse2()) {
        return "SSE2";
    }
#endif

#ifdef LIBSTATS_HAS_NEON
    if (stats::arch::supports_neon()) {
        return "NEON";
    }
#endif

    return "Scalar";
}

bool VectorOps::is_simd_available() noexcept {
    return get_active_simd_level() != "Scalar";
}

std::size_t VectorOps::get_optimal_block_size() noexcept {
    return stats::arch::get_optimal_simd_block_size();
}

//========== Enhanced Platform-Aware Dispatch Utilities ==========

namespace {
/// Internal utility: Check if memory alignment is beneficial for current platform
inline bool is_alignment_beneficial(const void* ptr1, const void* ptr2 = nullptr,
                                    const void* ptr3 = nullptr) noexcept {
    const std::size_t alignment = stats::arch::get_optimal_alignment();

    bool aligned = (reinterpret_cast<uintptr_t>(ptr1) % alignment) == detail::ZERO_INT;
    if (ptr2) {
        aligned = aligned && ((reinterpret_cast<uintptr_t>(ptr2) % alignment) == detail::ZERO_INT);
    }
    if (ptr3) {
        aligned = aligned && ((reinterpret_cast<uintptr_t>(ptr3) % alignment) == detail::ZERO_INT);
    }

    return aligned;
}

/// Internal utility: Get platform-specific cache optimization threshold
inline std::size_t get_cache_optimization_threshold() noexcept {
    const auto thresholds = stats::arch::get_cache_thresholds();
    return thresholds.l1_optimal_size / detail::FOUR_INT;  // Use quarter of L1 as threshold
}

/// Internal utility: Choose optimal SIMD path based on data characteristics
template <typename Operation>
inline bool should_use_advanced_simd(std::size_t size, const void* ptr1, const void* ptr2 = nullptr,
                                     const void* ptr3 = nullptr) noexcept {
    // Basic size check
    if (!arch::simd::SIMDPolicy::shouldUseSIMD(size)) {
        return false;
    }

    // For very large datasets, always use SIMD regardless of alignment
    const std::size_t cache_threshold = get_cache_optimization_threshold();
    if (size >= cache_threshold) {
        return true;
    }

    // For medium datasets, check alignment benefits
    if (size >= stats::arch::simd::OPT_MEDIUM_DATASET_MIN_SIZE &&
        is_alignment_beneficial(ptr1, ptr2, ptr3)) {
        return true;
    }

// For high-end SIMD (AVX-512), use for smaller aligned datasets
#ifdef LIBSTATS_HAS_AVX512
    if (stats::arch::simd_gates::avx512Tier() &&
        size >= stats::arch::simd::OPT_AVX512_MIN_ALIGNED_SIZE &&
        is_alignment_beneficial(ptr1, ptr2, ptr3)) {
        return true;
    }
#endif

// For Apple Silicon, be more aggressive with SIMD usage
#if defined(LIBSTATS_APPLE_SILICON)
    if (size >= stats::arch::simd::OPT_APPLE_SILICON_AGGRESSIVE_THRESHOLD) {
        return true;
    }
#endif

    return size >= stats::arch::get_min_simd_size();
}
}  // namespace

//========== Enhanced Public Interface Functions ==========

bool VectorOps::should_use_vectorized_path(std::size_t size, const void* data1, const void* data2,
                                           const void* data3) noexcept {
    // Early return for null pointer - always use scalar path
    if (!data1) {
        return false;
    }
    return should_use_advanced_simd<void>(size, data1, data2, data3);
}

std::string VectorOps::get_platform_optimization_info() noexcept {
    const auto thresholds = stats::arch::get_cache_thresholds();

    std::string info = "Platform: ";

#if defined(LIBSTATS_APPLE_SILICON)
    info += "Apple Silicon (";
#elif defined(__aarch64__) || defined(_M_ARM64)
    info += "ARM64 (";
#elif defined(__x86_64__) || defined(_M_X64)
    info += "x86_64 (";
#elif defined(__i386) || defined(_M_IX86)
    info += "x86_32 (";
#else
    info += "Unknown (";
#endif

    info += get_active_simd_level() + "), ";
    info += "SIMD Width: " + std::to_string(double_vector_width()) + ", ";
    info += "Min SIMD Size: " + std::to_string(min_simd_size()) + ", ";
    info += "L1 Cache Elements: " + std::to_string(thresholds.l1_optimal_size);

    return info;
}

}  // namespace ops
}  // namespace simd
}  // namespace stats

namespace stats::detail {

extern const BatchKernels kBatchKernelsFallback;
extern const BatchKernels kBatchKernelsNeon;
extern const BatchKernels kBatchKernelsSse2;
extern const BatchKernels kBatchKernelsAvx;
extern const BatchKernels kBatchKernelsAvx2;
extern const BatchKernels kBatchKernelsAvx512;

// The tiers and their tests are VectorOps::makeDispatchTable's, best first.
static const BatchKernels& selectBatchKernels() noexcept {
#ifdef LIBSTATS_HAS_NEON
    if (stats::arch::supports_neon())
        return kBatchKernelsNeon;
#endif
#ifdef LIBSTATS_HAS_AVX512
    if (stats::arch::simd_gates::avx512Tier())
        return kBatchKernelsAvx512;
#endif
#ifdef LIBSTATS_HAS_AVX2
    if (stats::arch::simd_gates::avx2Tier())
        return kBatchKernelsAvx2;
#endif
#ifdef LIBSTATS_HAS_AVX
    if (stats::arch::supports_avx())
        return kBatchKernelsAvx;
#endif
#ifdef LIBSTATS_HAS_SSE2
    if (stats::arch::supports_sse2())
        return kBatchKernelsSse2;
#endif
    return kBatchKernelsFallback;
}

const BatchKernels& batchKernels() noexcept {
    static const BatchKernels& kernels = selectBatchKernels();
    return kernels;
}

}  // namespace stats::detail
