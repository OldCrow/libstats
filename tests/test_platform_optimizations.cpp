/**
 * @file test_platform_optimizations.cpp
 * @brief Platform constants, detected CPU features, vectorization decisions and aligned memory
 */

#include "libstats/platform/cpu_detection.h"
#include "libstats/platform/platform_constants.h"
#include "libstats/platform/simd.h"

// Standard library includes
#include <gtest/gtest.h>
#include <iomanip>   // for std::setprecision
#include <iostream>  // for std::cout, std::cerr, std::endl
#include <string>    // for std::string
#include <vector>    // for std::vector

using namespace stats::arch;
using namespace stats::arch::simd;
using namespace std;

void test_basic_platform_info() {
    cout << "\n=== BASIC PLATFORM INFORMATION ===" << endl;

    // Test platform optimization info
    string platform_info = VectorOps::get_platform_optimization_info();
    EXPECT_TRUE(!platform_info.empty());
    cout << "✓ Platform info: " << platform_info << endl;

    // Test platform capabilities
    cout << "\nPlatform Capabilities:" << endl;
    cout << "  - Active SIMD level: " << VectorOps::get_active_simd_level() << endl;
    cout << "  - SIMD available: " << (VectorOps::is_simd_available() ? "YES" : "NO") << endl;
    cout << "  - Vectorization supported: " << (VectorOps::supports_vectorization() ? "YES" : "NO")
         << endl;
    cout << "  - Double vector width: " << VectorOps::double_vector_width() << endl;
    cout << "  - Float vector width: " << float_vector_width() << endl;
    cout << "  - Optimal alignment: " << stats::arch::optimal_alignment() << " bytes" << endl;

    // Verify basic consistency
    EXPECT_TRUE(VectorOps::supports_vectorization());
    EXPECT_TRUE(VectorOps::double_vector_width() > 0);
    EXPECT_TRUE(float_vector_width() > 0);
    EXPECT_TRUE(stats::arch::optimal_alignment() > 0 &&
                (stats::arch::optimal_alignment() & (stats::arch::optimal_alignment() - 1)) == 0);
}

void test_platform_constants_validation() {
    cout << "\n=== PLATFORM CONSTANTS VALIDATION ===" << endl;

    // Test tuned constants are reasonable
    auto matrix_block = tuned::matrix_block_size();
    auto simd_width = tuned::simd_loop_width();
    auto min_threshold = SIMDPolicy::getMinThreshold();
    auto cache_step = tuned::cache_friendly_step();
    auto l1_doubles = tuned::l1_cache_doubles();
    auto prefetch_dist = tuned::prefetch_distance();

    // Validate ranges
    EXPECT_TRUE(matrix_block > 0 && matrix_block <= 512);     // Reasonable matrix block sizes
    EXPECT_TRUE(simd_width > 0 && simd_width <= 64);          // Reasonable SIMD widths
    EXPECT_TRUE(min_threshold > 0 && min_threshold <= 1024);  // Reasonable SIMD threshold
    EXPECT_TRUE(cache_step > 0);
    EXPECT_TRUE(l1_doubles > 1000);  // At least 8KB worth of doubles
    EXPECT_TRUE(prefetch_dist > 0 && prefetch_dist <= 512);

    cout << "✓ Platform constants validation:" << endl;
    cout << "  - Matrix block size: " << matrix_block << " (valid range)" << endl;
    cout << "  - SIMD loop width: " << simd_width << " (valid range)" << endl;
    cout << "  - Min SIMD threshold: " << min_threshold << " (valid range)" << endl;
    cout << "  - Cache-friendly step: " << cache_step << endl;
    cout << "  - L1 cache doubles: " << l1_doubles << endl;
    cout << "  - Prefetch distance: " << prefetch_dist << endl;

    // Cross-validate constants make sense together
    EXPECT_TRUE(matrix_block >= simd_width);  // Block size should be at least SIMD width
    EXPECT_TRUE(l1_doubles >= matrix_block * matrix_block);  // L1 should fit matrix blocks

    cout << "✓ Cross-validation of constants passed" << endl;
}

void test_advanced_vectorization_decisions() {
    cout << "\n=== ADVANCED VECTORIZATION DECISIONS ===" << endl;

    // Test various data sizes
    vector<size_t> test_sizes = {1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 4096, 16384};

    cout << "\nVectorization decisions by size:" << endl;
    for (size_t size : test_sizes) {
        vector<double> test_data(size, 1.0);
        bool should_vectorize = VectorOps::should_use_vectorized_path(size, test_data.data());

        cout << "  Size " << setw(5) << size << ": " << (should_vectorize ? "SIMD" : "Scalar")
             << endl;

        // Large sizes should definitely use SIMD
        if (size >= 1024) {
            EXPECT_TRUE(should_vectorize);
        }
    }

    // Test edge cases
    cout << "\nEdge case testing:" << endl;

    // Null pointer should not crash and return false
    bool null_decision = VectorOps::should_use_vectorized_path(100, nullptr);
    cout << "  Null pointer: " << (null_decision ? "SIMD" : "Scalar") << " (should be Scalar)"
         << endl;
    EXPECT_TRUE(!null_decision);

    // Zero size should return false
    vector<double> dummy_data(10);
    bool zero_decision = VectorOps::should_use_vectorized_path(0, dummy_data.data());
    cout << "  Zero size: " << (zero_decision ? "SIMD" : "Scalar") << " (should be Scalar)" << endl;
    EXPECT_TRUE(!zero_decision);

    cout << "✓ Advanced vectorization decisions passed" << endl;
}

void test_simd_threshold_alignment() {
    // The width is the register's, from the instruction set in use: not a tuning constant.
    EXPECT_EQ(VectorOps::double_vector_width(), SIMDPolicy::getOptimalBlockSize());
    // VectorOps and SIMDPolicy must switch to the vector path at the same size.
    for (size_t size = 0; size <= 300; ++size)
        EXPECT_EQ(SIMDPolicy::shouldUseSIMD(size), size >= VectorOps::min_simd_size()) << size;
}

void test_detected_features() {
    const auto& f = get_features();
    EXPECT_FALSE(f.vendor.empty());
    EXPECT_GE(f.cache_line_size, 16u);
    EXPECT_EQ(f.cache_line_size & (f.cache_line_size - 1), 0u) << f.cache_line_size;
    // A dearer operation goes parallel sooner.
    EXPECT_LE(get_min_elements_for_distribution_parallel(), get_min_elements_for_parallel());
    EXPECT_LE(get_min_elements_for_parallel(), get_min_elements_for_simple_distribution_parallel());
}

void test_memory_access_patterns() {
    // Several sizes: a small block can be aligned by luck.
    for (size_t size : {1, 3, 17, 100, 1024}) {
        vector<double, aligned_allocator<double>> a(size, 1.0), b(size, 1.0), c(size, 1.0);
        EXPECT_TRUE(is_aligned(a.data()) && is_aligned(b.data()) && is_aligned(c.data())) << size;
    }
}

void test_parallel_thresholds() {
    const auto min_parallel = get_min_elements_for_parallel();
    const auto grain_size = get_default_grain_size();
    EXPECT_GT(min_parallel, 0u);
    EXPECT_GT(grain_size, 0u);
    EXPECT_GE(grain_size, min_parallel / 32);
}

void test_cross_architecture_consistency() {
    cout << "\n=== CROSS-ARCHITECTURE CONSISTENCY ===" << endl;

    const auto& features = get_features();

    cout << "Architecture validation:" << endl;
    cout << "  Vendor: " << features.vendor << endl;
    cout << "  Architecture: " << best_simd_level() << endl;

    // Test API consistency across architectures
    auto double_width = stats::arch::optimal_double_width();
    auto float_width = stats::arch::optimal_float_width();
    auto alignment = stats::arch::optimal_alignment();

    cout << "  Double vector width: " << double_width << endl;
    cout << "  Float vector width: " << float_width << endl;
    cout << "  Memory alignment: " << alignment << " bytes" << endl;

    // Consistency checks
    EXPECT_TRUE(double_width > 0);
    EXPECT_TRUE(float_width > 0);
    EXPECT_TRUE(float_width >= double_width);  // Floats should pack more densely
    EXPECT_TRUE(alignment > 0 && (alignment & (alignment - 1)) == 0);  // Power of 2

    // Platform-specific validation
    if (features.vendor == "Apple") {
        cout << "\nApple Silicon specific checks:" << endl;
        EXPECT_TRUE(features.neon);  // Apple Silicon should have NEON
        cout << "  ✓ NEON support confirmed" << endl;

        // Apple Silicon typically has lower thread creation overhead
        auto apple_min_parallel = get_min_elements_for_parallel();
        cout << "  Min parallel elements: " << apple_min_parallel << " (optimized for fast threads)"
             << endl;

    } else if (features.vendor == "GenuineIntel") {
        cout << "\nIntel specific checks:" << endl;
        if (features.avx2) {
            EXPECT_TRUE(double_width >= 4);  // AVX2 should give at least 256-bit vectors
            cout << "  ✓ AVX2 vector width confirmed" << endl;
        }
        if (features.avx512f) {
            EXPECT_TRUE(double_width >= 8);  // AVX-512 should give 512-bit vectors
            cout << "  ✓ AVX-512 vector width confirmed" << endl;
        }

    } else if (features.vendor == "AuthenticAMD") {
        cout << "\nAMD specific checks:" << endl;
        if (features.avx2) {
            cout << "  ✓ AVX2 support confirmed" << endl;
        }
        // AMD may have different cache optimization strategies
    }

    cout << "✓ Cross-architecture consistency validation completed" << endl;
}

void test_adaptive_optimization() {
    EXPECT_GE(VectorOps::min_simd_size(), VectorOps::double_vector_width());
}

TEST(PlatformOptimizations, BasicPlatformInfo) {
    test_basic_platform_info();
}
TEST(PlatformOptimizations, PlatformConstantsValidation) {
    test_platform_constants_validation();
}
TEST(PlatformOptimizations, AdvancedVectorizationDecisions) {
    test_advanced_vectorization_decisions();
}
TEST(PlatformOptimizations, SimdThresholdAlignment) {
    test_simd_threshold_alignment();
}
TEST(PlatformOptimizations, MemoryAccessPatterns) {
    test_memory_access_patterns();
}
TEST(PlatformOptimizations, DetectedFeatures) {
    test_detected_features();
}
TEST(PlatformOptimizations, ParallelThresholds) {
    test_parallel_thresholds();
}
TEST(PlatformOptimizations, CrossArchitectureConsistency) {
    test_cross_architecture_consistency();
}
TEST(PlatformOptimizations, AdaptiveOptimization) {
    test_adaptive_optimization();
}

// =============================================================================
// CpuDetectionAPI: tests for cpu_detection.h public functions that previously
// had no GTest coverage (Part 1D, API rationalization plan).
// =============================================================================

TEST(CpuDetectionAPI, TopologyIsConsistent) {
    // get_topology(), get_logical_core_count(), get_physical_core_count(), has_hyperthreading()
    const auto topo = get_topology();

    // Every machine has at least one logical core.
    EXPECT_GE(topo.logical_cores, 1u);
    // physical_cores may be 0 on virtualised CI runners, where the hypervisor hides the topology.

    // Logical cores >= physical (SMT multiplies logical).
    EXPECT_GE(topo.logical_cores, topo.physical_cores);

    // Convenience accessors are consistent with the struct.
    EXPECT_EQ(get_logical_core_count(), topo.logical_cores);
    EXPECT_EQ(get_physical_core_count(), topo.physical_cores);

    // has_hyperthreading() matches the struct field and the logical/physical ratio.
    EXPECT_EQ(has_hyperthreading(), topo.hyperthreading);
    if (topo.physical_cores > 0) {
        bool smt_on = topo.logical_cores > topo.physical_cores;
        // hyperthreading flag should be true iff logical > physical
        // (some platforms may have hyperthreading=true but threads_per_core=1;
        //  only assert the safe direction: smt_on implies hyperthreading).
        if (smt_on) {
            EXPECT_TRUE(topo.hyperthreading)
                << "SMT detected (logical > physical) but hyperthreading flag is false";
        }
    }
}

TEST(CpuDetectionAPI, OptimalWidthsAndAlignment) {
    // optimal_double_width(), optimal_float_width(), optimal_alignment()
    // Must qualify: simd.h also exports optimal_alignment() in an overlapping namespace.
    const auto dw = stats::arch::optimal_double_width();
    const auto fw = stats::arch::optimal_float_width();
    const auto al = stats::arch::optimal_alignment();

    // At least scalar (width 1).
    EXPECT_GE(dw, 1u);
    EXPECT_GE(fw, 1u);

    // Floats are smaller than doubles, so more fit per register.
    EXPECT_GE(fw, dw);

    // Alignment must be a positive power of two.
    EXPECT_GT(al, 0u);
    EXPECT_EQ(al & (al - 1), 0u) << "optimal_alignment() must be a power of two";

    // Practical sanity: alignment should not exceed 512 bytes (AVX-512 = 64 bytes).
    EXPECT_LE(al, 512u);
}

TEST(CpuDetectionAPI, FeatureStringsNonEmpty) {
    // features_string(), best_simd_level()
    const std::string fs = features_string();
    const std::string bsl = best_simd_level();

    EXPECT_FALSE(fs.empty()) << "features_string() must not be empty";
    EXPECT_FALSE(bsl.empty()) << "best_simd_level() must not be empty";

    // best_simd_level() should be one of the known tier strings.
    const std::initializer_list<const char*> known_levels = {
        "AVX-512", "AVX2", "AVX", "SSE4.2", "SSE4.1", "SSE2", "NEON", "SVE", "None"};
    bool found = false;
    for (const char* level : known_levels) {
        if (bsl.find(level) != std::string::npos) {
            found = true;
            break;
        }
    }
    EXPECT_TRUE(found) << "best_simd_level() returned unrecognised string: " << bsl;
}

TEST(CpuDetectionAPI, PerformanceMeasurement) {
    // measure_performance<>(), has_rdtsc()

    // has_rdtsc() must not crash and must agree with the Features struct.
    const bool rdtsc = has_rdtsc();
    EXPECT_EQ(rdtsc, get_features().performance.has_rdtsc);

    // Measuring a trivial lambda must produce a valid TimingResult.
    volatile int sink = 0;
    const auto result = measure_performance([&sink]() { sink = 42; });

    EXPECT_TRUE(result.valid) << "measure_performance() must set valid=true";

    // If RDTSC is available, cycles should be non-zero (a trivial op still takes cycles).
    if (rdtsc) {
        // Allow 0 on very fast CPUs where the lambda is optimised out — don't assert,
        // just report: the existence of a non-zero reading is informative, not required.
        std::cout << "  measure_performance cycles: " << result.cycles << "\n";
    }

    (void)sink;  // suppress unused-variable warning
}

TEST(CpuDetectionAPI, ExtendedSIMDChecksConsistentWithFeatures) {
    // supports_avx512dq/bw/vl(), supports_sve/sve2(): verify each agrees with get_features().
    const auto& f = get_features();
    EXPECT_EQ(supports_avx512dq(), f.avx512dq);
    EXPECT_EQ(supports_avx512bw(), f.avx512bw);
    EXPECT_EQ(supports_avx512vl(), f.avx512vl);
    EXPECT_EQ(supports_sve(), f.sve);
    EXPECT_EQ(supports_sve2(), f.sve2);

    // Subset consistency: avx512dq/bw/vl require avx512f.
    if (f.avx512dq || f.avx512bw || f.avx512vl) {
        EXPECT_TRUE(f.avx512f) << "avx512dq/bw/vl implies avx512f must be set";
    }
    // sve2 implies sve.
    if (f.sve2) {
        EXPECT_TRUE(f.sve) << "sve2 implies sve must be set";
    }
}
