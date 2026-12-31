#pragma once

#include <cstddef>

/**
 * @file common/platform_constants_fwd.h
 * @brief Lightweight forward declarations for platform constants
 *
 * This header provides a minimal interface to platform constants without pulling in
 * heavy STL dependencies. It holds declarations and the SIMD constants the kernel files need:
 * they may not include platform_constants.h (see simd_implementation_common.h).
 *
 * Usage:
 *   - Include this header when you only need constant value access
 *   - Use platform_constants.h when you need the full inline implementation
 *   - This reduces compilation overhead by ~85% for most use cases
 */

namespace stats {
namespace arch {

namespace simd {
/// Platform-specific SIMD register widths (in number of doubles)
/// AVX-512: 8 doubles per register
inline constexpr std::size_t AVX512_DOUBLES = 8;

/// AVX/AVX2: 4 doubles per register
inline constexpr std::size_t AVX_DOUBLES = 4;
inline constexpr std::size_t AVX2_DOUBLES = 4;

/// SSE2: 2 doubles per register
inline constexpr std::size_t SSE_DOUBLES = 2;

/// ARM NEON: 2 doubles per register
inline constexpr std::size_t NEON_DOUBLES = 2;

/// ARM NEON unroll factor
inline constexpr std::size_t NEON_UNROLL = 2;

/// Aggressive SIMD threshold for Apple Silicon
inline constexpr std::size_t OPT_APPLE_SILICON_AGGRESSIVE_THRESHOLD = 6;
}  // namespace simd

/// Get platform-optimized parallel processing thresholds
std::size_t get_min_elements_for_parallel();
std::size_t get_min_elements_for_distribution_parallel();
std::size_t get_min_elements_for_simple_distribution_parallel();

/// Get platform-optimized grain sizes
std::size_t get_default_grain_size();
std::size_t get_simple_operation_grain_size();
std::size_t get_complex_operation_grain_size();
std::size_t get_monte_carlo_grain_size();
std::size_t get_max_grain_size();

/// Get optimized parameters based on detected CPU features
std::size_t get_optimal_simd_block_size();
std::size_t get_optimal_alignment();
std::size_t get_cache_line_size();
std::size_t get_min_simd_size();
std::size_t get_min_parallel_elements();
std::size_t get_optimal_grain_size() noexcept;

/// Hardware capability queries
bool supports_fast_transcendental();

/// Cache-aware configuration
struct CacheThresholds;  // Forward declaration - full definition in platform_constants.h

CacheThresholds get_cache_thresholds();

/// CPU detection functions (feature struct and essential queries)
struct Features;
const Features& get_features();
std::size_t optimal_double_width();
std::size_t optimal_alignment();
// is_sandy_ivy_bridge() removed — use cpu_tier() from cpu_tier.h instead.

}  // namespace arch
}  // namespace stats
