#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

/**
 * @file common/cpu_detection_fwd.h
 * @brief Lightweight forward declarations for CPU detection (definitions out-of-line)
 *
 * This header provides a minimal interface to CPU detection capabilities without
 * pulling in heavy system-specific dependencies and complex detection logic.
 *
 * Benefits:
 *   - Eliminates ~90% of compilation overhead for basic CPU queries
 *   - Removes platform-specific header dependencies (cpuid.h, sys/sysctl.h, etc.)
 *   - Hides complex CPU detection implementation behind clean interface
 *   - Provides essential CPU capability queries without full feature detection
 */

namespace stats {
namespace arch {

/// Forward declarations for CPU information structures
struct CPUFeatures;      // Full definition in cpu_detection.h
struct CacheInfo;        // Full definition in cpu_detection.h
struct TopologyInfo;     // Full definition in cpu_detection.h
struct PerformanceInfo;  // Full definition in cpu_detection.h

/// Essential CPU capability queries (implementation hidden)
const CPUFeatures& get_cpu_features() noexcept;
std::string get_cpu_vendor() noexcept;
std::string get_cpu_brand() noexcept;
std::string get_features_string() noexcept;
std::string get_best_simd_level() noexcept;

/// SIMD instruction set support queries (implementation hidden)
bool cpu_supports_sse2() noexcept;
bool cpu_supports_sse4_1() noexcept;
bool cpu_supports_avx() noexcept;
bool cpu_supports_avx2() noexcept;
bool cpu_supports_fma() noexcept;
bool cpu_supports_avx512() noexcept;
bool cpu_supports_neon() noexcept;
bool cpu_supports_sve() noexcept;

/// The same queries as cpu_detection.h declares them, for the SIMD kernel files
bool supports_sse2();
bool supports_avx();
bool supports_avx2();
bool supports_fma();
bool supports_avx512();
bool supports_avx512dq();
bool supports_avx512bw();
bool supports_avx512vl();
bool supports_neon();

/// Optimal configuration queries (implementation hidden)
std::size_t get_optimal_cpu_double_width() noexcept;
std::size_t get_optimal_cpu_float_width() noexcept;
std::size_t get_optimal_cpu_alignment() noexcept;

/// Cache information queries (implementation hidden)
std::size_t get_l1_cache_size() noexcept;
std::size_t get_l2_cache_size() noexcept;
std::size_t get_l3_cache_size() noexcept;
std::size_t get_cpu_cache_line_size() noexcept;

/// CPU topology queries (implementation hidden)
std::uint32_t get_cpu_logical_cores() noexcept;
std::uint32_t get_cpu_physical_cores() noexcept;
bool cpu_has_hyperthreading() noexcept;

/// Performance monitoring queries (implementation hidden)
bool cpu_has_perf_counters() noexcept;
bool cpu_has_rdtsc() noexcept;
bool cpu_has_invariant_tsc() noexcept;
std::uint64_t get_cpu_tsc_frequency() noexcept;

}  // namespace arch
}  // namespace stats

// Simplified CPU detection macros (platform-independent)
#define LIBSTATS_CPU_SUPPORTS_AVX() (stats::arch::cpu_supports_avx())
#define LIBSTATS_CPU_SUPPORTS_AVX2() (stats::arch::cpu_supports_avx2())
#define LIBSTATS_CPU_SUPPORTS_NEON() (stats::arch::cpu_supports_neon())
#define LIBSTATS_CPU_OPTIMAL_ALIGNMENT() (stats::arch::get_optimal_cpu_alignment())
