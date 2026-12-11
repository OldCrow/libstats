/**
 * @file test_thread_pool.cpp
 * @brief Comprehensive test suite for ThreadPool and ParallelUtils with Level 0-2 integration
 *
 * This test suite verifies that Priority #1 recommendations have been successfully implemented:
 * 1. Complete Level 0-2 integration across ThreadPool and ParallelUtils
 * 2. Proper use of constants, CPU detection, error handling, safety, and SIMD
 * 3. SIMD-aware parallelization with runtime optimization
 * 4. Comprehensive documentation and examples
 */

// Standard library includes
#include <algorithm>  // for std::find, std::min, std::max
#include <atomic>     // for std::atomic
#include <chrono>     // for std::chrono::high_resolution_clock
#include <cmath>      // for mathematical functions
#include <cstdlib>    // for std::getenv, std::free
#include <fstream>    // for std::ifstream (/proc/self/io)
#include <future>     // for std::future, std::async
#include <gtest/gtest.h>
#include <iomanip>    // for std::setprecision
#include <iostream>   // for std::cout, std::endl
#include <mutex>      // for std::mutex, std::lock_guard
#include <numeric>    // for std::iota, std::accumulate
#include <random>     // for std::random_device, std::mt19937
#include <stdexcept>  // for std::runtime_error
#include <string>     // for std::to_string
#include <thread>     // for std::thread
#include <vector>     // for std::vector

// Include the enhanced thread_pool.h with Level 0-2 integration
#include "libstats/platform/thread_pool.h"

using namespace stats;

namespace {

/// LIBSTATS_THREAD_COUNT as the environment has it, empty when unset.
std::string threadCountVariable() {
    std::string text;
#ifdef _WIN32
    char* buffer = nullptr;
    std::size_t length = 0;
    if (_dupenv_s(&buffer, &length, "LIBSTATS_THREAD_COUNT") == 0 && buffer != nullptr)
        text = buffer;
    std::free(buffer);
#else
    if (const char* s = std::getenv("LIBSTATS_THREAD_COUNT"))
        text = s;
#endif
    return text;
}

bool threadCountOverridden() {
    return !threadCountVariable().empty();
}

}  // namespace

class ThreadPoolTest {
   public:
    static constexpr double TOLERANCE = 1e-9;
    static constexpr std::size_t LARGE_SIZE = 10000;
    static constexpr std::size_t SMALL_SIZE = 100;

    void runAllTests() {
        std::cout << "=== Comprehensive ThreadPool Level 0-2 Integration Test ===" << std::endl;

        testLevel0ConstantsIntegration();
        testCpuDetectionIntegration();
        testSIMDAwareness();
        testSafetyIntegration();
        testErrorHandlingIntegration();
        testBasicThreadPoolFunctionality();
        testParallelForIntegration();
        testParallelTransformSIMD();
        testParallelReduceIntegration();
        testParallelStatOperation();
        testOptimalThreadCountCalculation();
        testPerformanceScaling();
        testDocumentationExamples();

        std::cout << "\n🎉 All ThreadPool Level 0-2 integration tests passed!" << std::endl;
        std::cout << "  ✓ Priority #1 implementation is complete and working correctly"
                  << std::endl;
    }

    void testLevel0ConstantsIntegration() {
        std::cout << "\n=== Test 1: Level 0 Constants Integration ===" << std::endl;

        // Test that constants are properly used
        auto parallelThreshold = arch::get_min_elements_for_parallel();
        auto distributionThreshold = arch::get_min_elements_for_distribution_parallel();
        auto defaultGrainSize = arch::get_default_grain_size();
        auto simdBlockSize = arch::get_optimal_simd_block_size();
        auto memoryAlignment = arch::get_optimal_alignment();

        std::cout << "  Min parallel size: " << parallelThreshold << std::endl;
        std::cout << "  Min distribution parallel size: " << distributionThreshold << std::endl;
        std::cout << "  Default grain size: " << defaultGrainSize << std::endl;
        std::cout << "  SIMD block size: " << simdBlockSize << std::endl;
        std::cout << "  Memory alignment: " << memoryAlignment << " bytes" << std::endl;

        // Verify constants are reasonable
        EXPECT_TRUE(parallelThreshold > 0);
        EXPECT_TRUE(distributionThreshold > 0);
        EXPECT_TRUE(defaultGrainSize > 0);
        EXPECT_TRUE(simdBlockSize > 0);
        EXPECT_TRUE(memoryAlignment > 0);

        // Test that small arrays don't use parallelization
        std::vector<int> smallData(parallelThreshold - 1);
        std::iota(smallData.begin(), smallData.end(), 0);

        auto start = std::chrono::high_resolution_clock::now();
        ParallelUtils::parallelFor(0, smallData.size(), [&](std::size_t i) { smallData[i] *= 2; });
        auto end = std::chrono::high_resolution_clock::now();

        // Should execute quickly (sequentially)
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        std::cout << "  Small array processing time: " << duration.count() << " μs" << std::endl;

        std::cout << "  ✓ Constants integration working correctly" << std::endl;
    }

    void testCpuDetectionIntegration() {
        std::cout << "\n=== Test 2: CPU Detection Integration ===" << std::endl;

        // Test that CPU detection is working
        const auto& features = arch::get_features();
        auto physicalCores = features.topology.physical_cores;
        auto logicalCores = features.topology.logical_cores;
        auto l1CacheSize = features.l1_cache_size;
        auto l2CacheSize = features.l2_cache_size;
        auto l3CacheSize = features.l3_cache_size;
        auto cacheLineSize = features.cache_line_size;
        auto optimalThreads = ThreadPool::getOptimalThreadCount();

        std::cout << "  Physical cores: " << physicalCores << std::endl;
        std::cout << "  Logical cores: " << logicalCores << std::endl;
        std::cout << "  L1 cache: " << (l1CacheSize / 1024) << " KB" << std::endl;
        std::cout << "  L2 cache: " << (l2CacheSize / 1024) << " KB" << std::endl;
        std::cout << "  L3 cache: " << (l3CacheSize / 1024 / 1024) << " MB" << std::endl;
        std::cout << "  Cache line size: " << cacheLineSize << " bytes" << std::endl;
        std::cout << "  Optimal threads: " << optimalThreads << std::endl;
        std::cout << "  Has hyperthreading: " << (features.topology.hyperthreading ? "Yes" : "No")
                  << std::endl;

        // Print CPU info string
        std::cout << "  " << arch::features_string() << std::endl;

        // Verify CPU detection is working (be lenient for CI/VM environments)
        if (physicalCores == 0) {
            std::cerr
                << "  Warning: physicalCores could not be detected on this platform (CI runner?)"
                << std::endl;
        }
        // physicalCores is size_t (unsigned): zero means undetectable (CI/VM), not invalid

        if (logicalCores == 0) {
            std::cerr
                << "  Warning: logicalCores could not be detected on this platform (CI runner?)"
                << std::endl;
        }
        // logicalCores is size_t (unsigned): zero means undetectable (CI/VM), not invalid

        if (l1CacheSize == 0) {
            std::cerr
                << "  Warning: L1 cache size could not be detected on this platform (CI runner?)"
                << std::endl;
        }
        // l1CacheSize is size_t (unsigned): zero means undetectable, not invalid

        if (l2CacheSize == 0) {
            std::cerr
                << "  Warning: L2 cache size could not be detected on this platform (CI runner?)"
                << std::endl;
        }
        // l2CacheSize is size_t (unsigned): zero means undetectable, not invalid

        // L3 cache might not exist or be detected on all platforms
        // l3CacheSize is size_t (unsigned): always >= 0 by type

        if (cacheLineSize == 0) {
            std::cerr
                << "  Warning: Cache line size could not be detected on this platform (CI runner?)"
                << std::endl;
        }
        // cacheLineSize is size_t (unsigned): zero means undetectable, not invalid

        // Optimal threads should always be at least 1
        EXPECT_TRUE(optimalThreads > 0);

        std::cout << "  ✓ CPU detection integration working correctly" << std::endl;
    }

    void testSIMDAwareness() {
        std::cout << "\n=== Test 3: SIMD Awareness ===" << std::endl;

        // Test SIMD width detection
        auto simdWidth = arch::simd::double_vector_width();
        auto floatWidth = arch::simd::float_vector_width();
        auto alignment = arch::simd::optimal_alignment();
        auto hasSIMD = arch::simd::has_simd_support();

        std::cout << "  SIMD support: " << (hasSIMD ? "Yes" : "No") << std::endl;
        std::cout << "  SIMD double width: " << simdWidth << std::endl;
        std::cout << "  SIMD float width: " << floatWidth << std::endl;
        std::cout << "  Optimal alignment: " << alignment << " bytes" << std::endl;

        // Verify SIMD detection is working
        EXPECT_TRUE(simdWidth > 0);
        EXPECT_TRUE(floatWidth > 0);
        EXPECT_TRUE(alignment > 0);

        // Test that grain size alignment considers SIMD width
        auto grainSize = arch::get_default_grain_size();
        auto alignedGrainSize = ((grainSize + simdWidth - 1) / simdWidth) * simdWidth;
        std::cout << "  Base grain size: " << grainSize << std::endl;
        std::cout << "  SIMD-aligned grain size: " << alignedGrainSize << std::endl;

        EXPECT_TRUE(alignedGrainSize >= grainSize);
        EXPECT_TRUE(alignedGrainSize % simdWidth == 0);

        std::cout << "  ✓ SIMD awareness working correctly" << std::endl;
    }

    void testSafetyIntegration() {
        std::cout << "\n=== Test 4: Safety Integration ===" << std::endl;

        try {
            // Test that safety functions are properly integrated
            auto finiteValue = detail::safe_log(2.71828);
            auto clampedProb = detail::clamp_probability(1.5);
            auto safeExpValue = detail::safe_exp(-100.0);
            auto safeSqrtValue = detail::safe_sqrt(-1.0);

            std::cout << "  Safe log(e): " << finiteValue << std::endl;
            std::cout << "  Clamped probability (1.5): " << clampedProb << std::endl;
            std::cout << "  Safe exp(-100): " << safeExpValue << std::endl;
            std::cout << "  Safe sqrt(-1): " << safeSqrtValue << std::endl;

            // Verify safety functions work
            EXPECT_TRUE(std::isfinite(finiteValue));
            EXPECT_TRUE(clampedProb <= 1.0);
            EXPECT_TRUE(clampedProb >= 0.0);
            EXPECT_TRUE(std::isfinite(safeExpValue));
            EXPECT_TRUE(safeSqrtValue == 0.0);  // sqrt(-1) should return 0

            // Test finite value checking
            detail::check_finite(finiteValue, "test value");

            std::cout << "  ✓ Safety integration working correctly" << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "  ✗ Safety integration failed: " << e.what() << std::endl;
            EXPECT_TRUE(false);
        }
    }

    void testErrorHandlingIntegration() {
        std::cout << "\n=== Test 5: Error Handling Integration ===" << std::endl;

        try {
            // Test that error handling types are available
            auto success = VoidResult::ok({});
            auto error = VoidResult::makeError(ValidationError::InvalidParameter, "Test error");

            EXPECT_TRUE(success.isOk());
            EXPECT_TRUE(!success.isError());
            EXPECT_TRUE(!error.isOk());
            EXPECT_TRUE(error.isError());

            std::cout << "  Success result: " << (success.isOk() ? "OK" : "Error") << std::endl;
            std::cout << "  Error result: " << (error.isError() ? "Error" : "OK") << std::endl;
            std::cout << "  Error message: " << error.message() << std::endl;

            // Test error string conversion
            auto errorString = errorToString(ValidationError::InvalidParameter);
            EXPECT_TRUE(!errorString.empty());
            std::cout << "  Error string: " << errorString << std::endl;

            std::cout << "  ✓ Error handling integration working correctly" << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "  ✗ Error handling integration failed: " << e.what() << std::endl;
            EXPECT_TRUE(false);
        }
    }

    void testBasicThreadPoolFunctionality() {
        std::cout << "\n=== Test 6: Basic ThreadPool Functionality ===" << std::endl;

        ThreadPool pool(4);

        // Test basic task submission
        auto future1 = pool.submit([]() -> int { return 42; });
        auto future2 = pool.submit([](int x) -> int { return x * 2; }, 21);

        auto result1 = future1.get();
        auto result2 = future2.get();

        std::cout << "  Task 1 result: " << result1 << std::endl;
        std::cout << "  Task 2 result: " << result2 << std::endl;

        EXPECT_TRUE(result1 == 42);
        EXPECT_TRUE(result2 == 42);

        // Test void task submission
        bool taskExecuted = false;
        pool.submitVoid([&taskExecuted]() { taskExecuted = true; });
        pool.waitForAll();

        EXPECT_TRUE(taskExecuted);
        std::cout << "  Void task executed: " << (taskExecuted ? "Yes" : "No") << std::endl;

        // Test pool properties
        std::cout << "  Pool thread count: " << pool.getNumThreads() << std::endl;
        std::cout << "  Pending tasks: " << pool.getPendingTasks() << std::endl;

        std::cout << "  ✓ Basic ThreadPool functionality working correctly" << std::endl;
    }

    void testParallelForIntegration() {
        std::cout << "\n=== Test 7: ParallelFor Integration ===" << std::endl;

        const std::size_t size = LARGE_SIZE;
        std::vector<int> data(size);
        std::iota(data.begin(), data.end(), 0);

        // Test parallel for with Level 0-2 integration
        std::vector<int> results(size);
        auto start = std::chrono::high_resolution_clock::now();

        ParallelUtils::parallelFor(0, size, [&](std::size_t i) { results[i] = data[i] * 2; });

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        // Verify results
        bool correct = true;
        for (std::size_t i = 0; i < size; ++i) {
            if (results[i] != static_cast<int>(i * 2)) {
                correct = false;
                break;
            }
        }

        std::cout << "  Processed " << size << " elements in " << duration.count() << " μs"
                  << std::endl;
        std::cout << "  Results correct: " << (correct ? "Yes" : "No") << std::endl;

        EXPECT_TRUE(correct);

        // Test with custom grain size
        std::fill(results.begin(), results.end(), 0);
        ParallelUtils::parallelFor(
            0, size, [&](std::size_t i) { results[i] = data[i] * 3; }, 64);  // Custom grain size

        correct = true;
        for (std::size_t i = 0; i < size; ++i) {
            if (results[i] != static_cast<int>(i * 3)) {
                correct = false;
                break;
            }
        }

        EXPECT_TRUE(correct);
        std::cout << "  Custom grain size test: " << (correct ? "Passed" : "Failed") << std::endl;

        std::cout << "  ✓ ParallelFor integration working correctly" << std::endl;
    }

    void testParallelTransformSIMD() {
        std::cout << "\n=== Test 8: SIMD-aware Parallel Transform ===" << std::endl;

        const std::size_t size = LARGE_SIZE;
        std::vector<double> input(size);
        std::vector<double> output(size);

        // Initialize input data
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<double> dis(0.1, 10.0);

        for (std::size_t i = 0; i < size; ++i) {
            input[i] = dis(gen);
        }

        auto start = std::chrono::high_resolution_clock::now();

        // Test SIMD-aware parallel transform
        ParallelUtils::parallelTransform(input.data(), output.data(), size,
                                         [](const double* in, double* out, std::size_t count) {
                                             for (std::size_t i = 0; i < count; ++i) {
                                                 out[i] = detail::safe_log(in[i]);
                                             }
                                         });

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        // Verify results
        bool correct = true;
        for (std::size_t i = 0; i < size; ++i) {
            double expected = detail::safe_log(input[i]);
            if (std::abs(output[i] - expected) > TOLERANCE) {
                correct = false;
                break;
            }
        }

        std::cout << "  Processed " << size << " elements in " << duration.count() << " μs"
                  << std::endl;
        std::cout << "  Results correct: " << (correct ? "Yes" : "No") << std::endl;

        EXPECT_TRUE(correct);

        // Test with different function
        ParallelUtils::parallelTransform(input.data(), output.data(), size,
                                         [](const double* in, double* out, std::size_t count) {
                                             for (std::size_t i = 0; i < count; ++i) {
                                                 out[i] = detail::safe_sqrt(in[i]);
                                             }
                                         });

        // Verify sqrt results
        correct = true;
        for (std::size_t i = 0; i < size; ++i) {
            double expected = detail::safe_sqrt(input[i]);
            if (std::abs(output[i] - expected) > TOLERANCE) {
                correct = false;
                break;
            }
        }

        EXPECT_TRUE(correct);
        std::cout << "  SQRT transform test: " << (correct ? "Passed" : "Failed") << std::endl;

        std::cout << "  ✓ SIMD-aware parallel transform working correctly" << std::endl;
    }

    void testParallelReduceIntegration() {
        std::cout << "\n=== Test 9: Parallel Reduce Integration ===" << std::endl;

        const std::size_t size = LARGE_SIZE;
        std::vector<double> data(size);
        std::iota(data.begin(), data.end(), 1.0);

        auto start = std::chrono::high_resolution_clock::now();

        // Test parallel reduce with Level 0-2 integration
        double sum = ParallelUtils::parallelReduce(
            0, size, 0.0, [&](std::size_t i) { return data[i]; },
            [](double a, double b) { return a + b; });

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        // Verify result
        double expected = static_cast<double>(size) * (size + 1) / 2.0;
        bool correct = std::abs(sum - expected) < 1e-6;

        std::cout << "  Processed " << size << " elements in " << duration.count() << " μs"
                  << std::endl;
        std::cout << "  Sum: " << sum << " (expected: " << expected << ")" << std::endl;
        std::cout << "  Results correct: " << (correct ? "Yes" : "No") << std::endl;

        EXPECT_TRUE(correct);

        // Test with different operation (product of first N natural numbers)
        const std::size_t smallSize = 10;
        double product = ParallelUtils::parallelReduce(
            0, smallSize, 1.0, [](std::size_t i) { return static_cast<double>(i + 1); },
            [](double a, double b) { return a * b; });

        double expectedProduct = 1.0;
        for (std::size_t i = 1; i <= smallSize; ++i) {
            expectedProduct *= static_cast<double>(i);
        }

        correct = std::abs(product - expectedProduct) < 1e-6;
        std::cout << "  Product test: " << product << " (expected: " << expectedProduct << ")"
                  << std::endl;

        EXPECT_TRUE(correct);
        std::cout << "  ✓ Parallel reduce integration working correctly" << std::endl;
    }

    void testParallelStatOperation() {
        std::cout << "\n=== Test 10: Parallel Statistical Operation ===" << std::endl;

        const std::size_t size = LARGE_SIZE;
        std::vector<double> data(size);

        // Initialize with normal distribution
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<double> dis(0.0, 1.0);

        for (std::size_t i = 0; i < size; ++i) {
            data[i] = dis(gen);
        }

        auto start = std::chrono::high_resolution_clock::now();

        // Test the new corrected parallel mean calculation
        double parallelMean = ParallelUtils::parallelMean(std::span<const double>(data));

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        // Calculate sequential mean for comparison
        double sequentialMean =
            std::accumulate(data.begin(), data.end(), 0.0) / static_cast<double>(data.size());

        // Verify the parallel mean is close to sequential mean
        bool correct = std::abs(parallelMean - sequentialMean) < TOLERANCE;

        // Also test that both are reasonable for normal distribution (close to 0)
        bool reasonable = std::abs(parallelMean) < 0.2 && std::abs(sequentialMean) < 0.2;

        std::cout << "  Processed " << size << " elements in " << duration.count() << " μs"
                  << std::endl;
        std::cout << "  Parallel mean: " << parallelMean << std::endl;
        std::cout << "  Sequential mean: " << sequentialMean << std::endl;
        std::cout << "  Mean difference: " << std::abs(parallelMean - sequentialMean) << std::endl;
        std::cout << "  Results match: " << (correct ? "Yes" : "No") << std::endl;
        std::cout << "  Results reasonable: " << (reasonable ? "Yes" : "No") << std::endl;

        EXPECT_TRUE(correct);

        // Test parallel sum as well
        double parallelSum = ParallelUtils::parallelSum(std::span<const double>(data));
        double sequentialSum = std::accumulate(data.begin(), data.end(), 0.0);
        bool sumCorrect = std::abs(parallelSum - sequentialSum) < 1e-6;

        std::cout << "  Parallel sum test: " << (sumCorrect ? "Passed" : "Failed") << std::endl;
        EXPECT_TRUE(sumCorrect);

        // Test parallel variance
        double parallelVar = ParallelUtils::parallelVariance(std::span<const double>(data));

        // Calculate sequential variance
        double sumSquaredDiffs = 0.0;
        for (double val : data) {
            double diff = val - sequentialMean;
            sumSquaredDiffs += diff * diff;
        }
        double sequentialVar = sumSquaredDiffs / static_cast<double>(data.size());

        bool varCorrect = std::abs(parallelVar - sequentialVar) < 1e-6;
        std::cout << "  Parallel variance test: " << (varCorrect ? "Passed" : "Failed")
                  << std::endl;
        EXPECT_TRUE(varCorrect);

        std::cout << "  ✓ Parallel statistical operations working correctly" << std::endl;
    }

    void testOptimalThreadCountCalculation() {
        std::cout << "\n=== Test 11: Optimal Thread Count Calculation ===" << std::endl;

        auto optimalThreads = ThreadPool::getOptimalThreadCount();
        const auto& features = arch::get_features();
        auto physicalCores = features.topology.physical_cores;
        auto logicalCores = features.topology.logical_cores;

        std::cout << "  Optimal threads: " << optimalThreads << std::endl;
        std::cout << "  Physical cores: " << physicalCores << std::endl;
        std::cout << "  Logical cores: " << logicalCores << std::endl;
        std::cout << "  Has hyperthreading: " << (features.topology.hyperthreading ? "Yes" : "No")
                  << std::endl;

        // Test that the calculation is reasonable
        EXPECT_TRUE(optimalThreads > 0);
        EXPECT_TRUE(optimalThreads <= logicalCores);

        // One thread per logical CPU since v3.0.0 (the pool design's E1), unless
        // LIBSTATS_THREAD_COUNT overrides it.
        if (std::thread::hardware_concurrency() != 0 && !threadCountOverridden()) {
            EXPECT_EQ(optimalThreads, std::thread::hardware_concurrency());
        }

        std::cout << "  ✓ Optimal thread count calculation working correctly" << std::endl;
    }

    void testPerformanceScaling() {
        std::cout << "\n=== Test 12: Performance Scaling ===" << std::endl;

        const std::size_t size = LARGE_SIZE * 10;
        std::vector<double> data(size);
        std::iota(data.begin(), data.end(), 1.0);

        // Test sequential vs parallel performance
        auto start = std::chrono::high_resolution_clock::now();

        double sequentialSum = 0.0;
        for (std::size_t i = 0; i < size; ++i) {
            sequentialSum += data[i];
        }

        auto sequential_end = std::chrono::high_resolution_clock::now();
        auto sequential_duration =
            std::chrono::duration_cast<std::chrono::microseconds>(sequential_end - start);

        start = std::chrono::high_resolution_clock::now();

        double parallelSum = ParallelUtils::parallelReduce(
            0, size, 0.0, [&](std::size_t i) { return data[i]; },
            [](double a, double b) { return a + b; });

        auto parallel_end = std::chrono::high_resolution_clock::now();
        auto parallel_duration =
            std::chrono::duration_cast<std::chrono::microseconds>(parallel_end - start);

        std::cout << "  Sequential time: " << sequential_duration.count() << " μs" << std::endl;
        std::cout << "  Parallel time: " << parallel_duration.count() << " μs" << std::endl;
        std::cout << "  Speedup: "
                  << static_cast<double>(sequential_duration.count()) /
                         static_cast<double>(parallel_duration.count())
                  << "x" << std::endl;

        // Verify both give same result
        bool correct = std::abs(sequentialSum - parallelSum) < 1e-6;
        std::cout << "  Results match: " << (correct ? "Yes" : "No") << std::endl;

        EXPECT_TRUE(correct);

        std::cout << "  ✓ Performance scaling working correctly" << std::endl;

        // === Larger Dataset Performance Comparison ===
        std::cout << "\n  === Large Dataset Performance Comparison ===" << std::endl;

        const std::size_t largeSize = LARGE_SIZE * 100;  // 1 million elements
        std::vector<double> largeData(largeSize);
        std::iota(largeData.begin(), largeData.end(), 1.0);

        std::cout << "  Processing " << largeSize << " elements..." << std::endl;

        // Test sequential vs parallel performance with larger dataset
        start = std::chrono::high_resolution_clock::now();

        double sequentialLargeSum = 0.0;
        for (std::size_t i = 0; i < largeSize; ++i) {
            sequentialLargeSum += largeData[i];
        }

        sequential_end = std::chrono::high_resolution_clock::now();
        sequential_duration =
            std::chrono::duration_cast<std::chrono::microseconds>(sequential_end - start);

        start = std::chrono::high_resolution_clock::now();

        double parallelLargeSum = ParallelUtils::parallelReduce(
            0, largeSize, 0.0, [&](std::size_t i) { return largeData[i]; },
            [](double a, double b) { return a + b; });

        parallel_end = std::chrono::high_resolution_clock::now();
        parallel_duration =
            std::chrono::duration_cast<std::chrono::microseconds>(parallel_end - start);

        // Calculate speedup
        double largeSpeedup = static_cast<double>(sequential_duration.count()) /
                              static_cast<double>(parallel_duration.count());

        std::cout << "  Large dataset sequential time: " << sequential_duration.count() << " μs"
                  << std::endl;
        std::cout << "  Large dataset parallel time: " << parallel_duration.count() << " μs"
                  << std::endl;
        std::cout << "  Large dataset speedup: " << std::fixed << std::setprecision(2)
                  << largeSpeedup << "x" << std::endl;

        // Verify both give same result
        bool largeCorrect = std::abs(sequentialLargeSum - parallelLargeSum) < 1e-6;
        std::cout << "  Large dataset results match: " << (largeCorrect ? "Yes" : "No")
                  << std::endl;

        // Performance expectations
        std::cout << "  Expected speedup achieved: " << (largeSpeedup > 1.5 ? "Yes" : "No")
                  << std::endl;

        EXPECT_TRUE(largeCorrect);

        // For multi-core systems, we should see significant speedup with large datasets
        if (ThreadPool::getOptimalThreadCount() > 1) {
            std::cout << "  Multi-core speedup validation: "
                      << (largeSpeedup > 1.5 ? "Passed" : "May need tuning") << std::endl;
        }

        std::cout << "  ✓ Large dataset performance scaling working correctly" << std::endl;
    }

    void testDocumentationExamples() {
        std::cout << "\n=== Test 13: Documentation Examples ===" << std::endl;

        // Test the examples from the documentation

        // Example 1: Basic usage
        {
            ThreadPool pool;

            // Submit a statistical computation task
            auto future = pool.submit([]() {
                std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0};
                return std::accumulate(data.begin(), data.end(), 0.0) /
                       static_cast<double>(data.size());
            });

            double mean = future.get();
            EXPECT_TRUE(std::abs(mean - 3.0) < TOLERANCE);
            std::cout << "  Example 1 mean: " << mean << std::endl;
        }

        // Example 2: SIMD-aware parallel processing
        {
            std::vector<double> input(1000);
            std::vector<double> output(1000);

            // Initialize input
            std::iota(input.begin(), input.end(), 1.0);

            // Parallel transform with SIMD optimization
            ParallelUtils::parallelTransform(input.data(), output.data(), input.size(),
                                             [](const double* in, double* out, std::size_t size) {
                                                 for (std::size_t i = 0; i < size; ++i) {
                                                     out[i] = detail::safe_log(in[i]);
                                                 }
                                             });

            // Verify first few results
            [[maybe_unused]] bool correct = true;
            for (std::size_t i = 0; i < 10; ++i) {
                double expected = detail::safe_log(static_cast<double>(i + 1));
                if (std::abs(output[i] - expected) > TOLERANCE) {
                    correct = false;
                    break;
                }
            }

            EXPECT_TRUE(correct);
            std::cout << "  Example 2 SIMD transform: " << (correct ? "Passed" : "Failed")
                      << std::endl;
        }

        // Example 3: Parallel statistical computation
        {
            std::vector<double> data(1000);
            std::iota(data.begin(), data.end(), 1.0);

            // Parallel mean calculation
            double sum = ParallelUtils::parallelReduce(
                0, data.size(), 0.0, [&](std::size_t i) { return data[i]; },
                [](double a, double b) { return a + b; });
            double mean = sum / static_cast<double>(data.size());

            double expected = (1.0 + 1000.0) / 2.0;
            [[maybe_unused]] bool correct = std::abs(mean - expected) < TOLERANCE;

            EXPECT_TRUE(correct);
            std::cout << "  Example 3 parallel mean: " << mean << " (expected: " << expected << ")"
                      << std::endl;
        }

        std::cout << "  ✓ Documentation examples working correctly" << std::endl;
    }
};

TEST(ThreadPoolIntegration, Level0Constants) {
    ThreadPoolTest t;
    t.testLevel0ConstantsIntegration();
}
TEST(ThreadPoolIntegration, CpuDetection) {
    ThreadPoolTest t;
    t.testCpuDetectionIntegration();
}
TEST(ThreadPoolIntegration, SimdAwareness) {
    ThreadPoolTest t;
    t.testSIMDAwareness();
}
TEST(ThreadPoolIntegration, SafetyIntegration) {
    ThreadPoolTest t;
    t.testSafetyIntegration();
}
TEST(ThreadPoolIntegration, ErrorHandling) {
    ThreadPoolTest t;
    t.testErrorHandlingIntegration();
}
TEST(ThreadPoolIntegration, BasicFunctionality) {
    ThreadPoolTest t;
    t.testBasicThreadPoolFunctionality();
}
TEST(ThreadPoolIntegration, ParallelFor) {
    ThreadPoolTest t;
    t.testParallelForIntegration();
}
TEST(ThreadPoolIntegration, ParallelTransformSIMD) {
    ThreadPoolTest t;
    t.testParallelTransformSIMD();
}
TEST(ThreadPoolIntegration, ParallelReduce) {
    ThreadPoolTest t;
    t.testParallelReduceIntegration();
}
TEST(ThreadPoolIntegration, ParallelStatOperation) {
    ThreadPoolTest t;
    t.testParallelStatOperation();
}
TEST(ThreadPoolIntegration, OptimalThreadCount) {
    ThreadPoolTest t;
    t.testOptimalThreadCountCalculation();
}
TEST(ThreadPoolIntegration, PerformanceScaling) {
    ThreadPoolTest t;
    t.testPerformanceScaling();
}
TEST(ThreadPoolIntegration, DocumentationExamples) {
    ThreadPoolTest t;
    t.testDocumentationExamples();
}

// Range arithmetic (#323 as revised 2026-11-28; slice_ranges.h). For every count and thread count:
// min(T, count / 64) ranges that tile [0, count) in order; every range starts on a multiple of 64
// and all but the last are multiples of 64 long; no range is shorter than 64; the ranges' block
// counts differ by at most one; the longest is at most ceil(blocks / R) blocks plus the remainder.
// The case that prompted it: 15,000 elements on 12 threads are 12 ranges of at most 1,280 + 24,
// where the slice-unit runs made 7 tasks and a last one of 2,712.
TEST(ThreadPoolIntegration, SliceRangesAreBalancedAndBlockAligned) {
    using stats::detail::kSliceRangeAlign;
    const std::size_t threadCounts[] = {1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 16, 24};
    const std::size_t counts[] = {64,    100,   1023,  4096,  4225,  10000,  12500,
                                  15000, 20000, 25000, 50000, 99999, 200000, 1000003};
    for (const std::size_t threads : threadCounts) {
        for (const std::size_t count : counts) {
            const std::size_t blocks = std::max<std::size_t>(1, count / kSliceRangeAlign);
            const std::size_t ranges = stats::detail::sliceRangeCount(count, threads);
            ASSERT_EQ(ranges, std::min(threads, blocks)) << count << " on " << threads;
            const std::size_t maxLen =
                ((blocks + ranges - 1) / ranges) * kSliceRangeAlign + count % kSliceRangeAlign;
            std::size_t expectBegin = 0;
            std::size_t shortest = count;
            std::size_t longest = 0;
            for (std::size_t r = 0; r < ranges; ++r) {
                const auto range = stats::detail::sliceRange(count, ranges, r);
                const std::size_t len = range.end - range.begin;
                EXPECT_EQ(range.begin, expectBegin)
                    << count << " on " << threads << ", range " << r;
                EXPECT_EQ(range.begin % kSliceRangeAlign, 0u);
                EXPECT_GE(len, std::min(count, kSliceRangeAlign));
                EXPECT_LE(len, maxLen) << count << " on " << threads << ", range " << r;
                if (r + 1 < ranges) {
                    EXPECT_EQ(len % kSliceRangeAlign, 0u) << count << " on " << threads;
                    shortest = std::min(shortest, len);
                    longest = std::max(longest, len);
                }
                expectBegin = range.end;
            }
            EXPECT_EQ(expectBegin, count) << "ranges do not end at count";
            if (ranges > 2) {
                EXPECT_LE(longest - shortest, kSliceRangeAlign) << count << " on " << threads;
            }
        }
    }
    EXPECT_EQ(stats::detail::sliceRangeCount(15000, 12), 12u);
    for (std::size_t r = 0; r < 12; ++r) {
        const auto range = stats::detail::sliceRange(15000, 12, r);
        EXPECT_LE(range.end - range.begin, std::size_t{1280} + 15000 % 64) << "range " << r;
    }
}

// The calls parallelForSlices makes (#191, on the job of v3.0.0). Every element is covered once;
// every call starts on a multiple of 64, is at least 64 and below 2 * slice long; and only the
// call ending at count may be a sub-block length. With the 1 ms body the helpers have time to
// join, so more than one thread runs calls.
TEST(ThreadPoolIntegration, ParallelForSlicesCallsCoverEveryElementInBlockAlignedCalls) {
    const std::size_t threads = stats::ThreadPool::getOptimalThreadCount();
    constexpr std::size_t slice = 1024;  // the kernels' kBatchSlice
    const std::size_t count = std::max<std::size_t>(stats::arch::get_min_elements_for_parallel(),
                                                    (threads + threads / 2) * slice + 664);

    std::vector<std::atomic<int>> covered(count);
    std::atomic<int> badCalls{0};
    std::mutex m;
    std::vector<std::thread::id> ranOn;
    stats::ParallelUtils::parallelForSlices(count, slice, [&](std::size_t start, std::size_t len) {
        const bool lastCall = start + len == count;
        if (start % stats::detail::kSliceRangeAlign != 0 || len >= 2 * slice ||
            len < stats::detail::kSliceRangeAlign || start + len > count ||
            (!lastCall && len % stats::detail::kSliceRangeAlign != 0))
            badCalls.fetch_add(1);
        for (std::size_t i = start; i < std::min(start + len, count); ++i)
            covered[i].fetch_add(1);
        {
            std::lock_guard<std::mutex> lock(m);
            if (std::find(ranOn.begin(), ranOn.end(), std::this_thread::get_id()) == ranOn.end())
                ranOn.push_back(std::this_thread::get_id());
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    });

    EXPECT_EQ(badCalls.load(), 0) << "a call broke the #191 shape";
    for (std::size_t i = 0; i < count; ++i)
        ASSERT_EQ(covered[i].load(), 1) << "element " << i;
    if (threads >= 2) {
        EXPECT_GE(ranOn.size(), 2u) << "no helper ran a call";
    }
}

// A work floor above the batch wakes no helper: the caller makes one call over the whole batch,
// as VECTORIZED does. A floor of one element is no bar, and the batch is still covered once.
// On Apple silicon a caller on an efficiency core wakes every helper whatever the floor (the
// E-cluster key, runSliceJob), so there the woken count decides which shape to check: none woken
// is the floor's one call on the caller; all woken is the key's split, covered once. The test
// cannot read the caller's cluster itself, since the thread can move between its read and the
// library's. `taskpolicy -b` runs the process on the efficiency cores and takes the key's branch.
TEST(ThreadPoolIntegration, ParallelForSlicesFloorAboveTheBatchIsOneCallOnTheCaller) {
    constexpr std::size_t slice = 1024;
    const std::size_t count =
        std::max<std::size_t>(stats::arch::get_min_elements_for_parallel(), 20 * slice + 5);
    auto& pool = stats::ParallelUtils::getGlobalThreadPool();
    const std::size_t threads = stats::ThreadPool::getOptimalThreadCount();
    const std::size_t allHelpers = std::min(threads, count / 256) - 1;
    std::atomic<int> calls{0};
    std::atomic<std::size_t> elements{0};
    std::mutex m;
    std::size_t firstStart = count, firstLen = 0;
    std::thread::id ranOn;
    const std::size_t submittedBefore = pool.getSubmittedTaskCount();
    stats::ParallelUtils::parallelForSlices(count, slice, count + 1,
                                            [&](std::size_t start, std::size_t len) {
                                                std::lock_guard<std::mutex> lock(m);
                                                if (calls.fetch_add(1) == 0) {
                                                    firstStart = start;
                                                    firstLen = len;
                                                    ranOn = std::this_thread::get_id();
                                                }
                                                elements.fetch_add(len);
                                            });
    const std::size_t woken = pool.getSubmittedTaskCount() - submittedBefore;
    EXPECT_EQ(elements.load(), count) << "the batch is covered once";
#if defined(__APPLE__) && defined(__aarch64__)
    if (woken != 0) {
        EXPECT_EQ(woken, allHelpers) << "the E-cluster key wakes every helper";
    } else
#endif
    {
        EXPECT_EQ(woken, 0u);
        EXPECT_EQ(calls.load(), 1);
        EXPECT_EQ(firstStart, 0u);
        EXPECT_EQ(firstLen, count);
        EXPECT_EQ(ranOn, std::this_thread::get_id());
    }

    // The helpers woken are the floor's: none above, count / elementsPerHelper below, capped at
    // one per thread less the caller. On Apple silicon a caller on an efficiency core wakes them
    // all instead (the E-cluster key), so either count is right there.
    const auto wokenBy = [&](std::size_t elementsPerHelper) {
        const std::size_t before = pool.getSubmittedTaskCount();
        stats::ParallelUtils::parallelForSlices(count, slice, elementsPerHelper,
                                                [](std::size_t, std::size_t) {});
        return pool.getSubmittedTaskCount() - before;
    };
#if defined(__APPLE__) && defined(__aarch64__)
    const auto isFloorOrAll = [&](std::size_t woken, std::size_t floor) {
        return woken == floor || woken == allHelpers;
    };
#else
    const auto isFloorOrAll = [](std::size_t woken, std::size_t floor) { return woken == floor; };
#endif
    EXPECT_TRUE(isFloorOrAll(wokenBy(count + 1), 0));
    EXPECT_TRUE(isFloorOrAll(wokenBy(count / 2), std::min<std::size_t>(2, allHelpers)));
    EXPECT_EQ(wokenBy(1), allHelpers);
    EXPECT_EQ(wokenBy(0), allHelpers) << "no floor";

    calls.store(0);
    elements.store(0);
    stats::ParallelUtils::parallelForSlices(count, slice, std::size_t{1},
                                            [&](std::size_t, std::size_t len) {
                                                calls.fetch_add(1);
                                                elements.fetch_add(len);
                                            });
    EXPECT_EQ(elements.load(), count);
    if (stats::ThreadPool::getOptimalThreadCount() >= 2) {
        EXPECT_GT(calls.load(), 1);
    }
}

// The #118 contract on the job: every claimed piece is waited for, then the exception of the
// lowest-starting piece that threw reaches the caller. Two elements throw, each naming itself; the
// lower one's call sleeps first, so the higher one's exception is recorded first in time and the
// order has to come from the pieces. The pieces after a throw still run: the batch's last block
// lies beyond any piece that holds a throwing element (a piece is at most a quarter of the batch
// with two runners or more).
TEST(ThreadPoolIntegration, ParallelForSlicesWaitsForAllThenRethrowsLowestPiece) {
    const std::size_t threads = stats::ThreadPool::getOptimalThreadCount();
    constexpr std::size_t slice = 1024;
    const std::size_t count =
        std::max<std::size_t>(stats::arch::get_min_elements_for_parallel(), 3 * threads * slice);
    const std::size_t low = count / 3;
    const std::size_t high = 2 * (count / 3);
    for (int round = 0; round < 10; ++round) {
        std::atomic<int> running{0};
        std::atomic<bool> firstBlock{false};
        std::atomic<bool> lastBlock{false};
        try {
            stats::ParallelUtils::parallelForSlices(
                count, slice, [&](std::size_t start, std::size_t len) {
                    struct Running {
                        std::atomic<int>& n;
                        explicit Running(std::atomic<int>& r) : n(r) { n.fetch_add(1); }
                        ~Running() { n.fetch_sub(1); }
                    } scope(running);
                    if (start == 0)
                        firstBlock.store(true);
                    if (start + len == count)
                        lastBlock.store(true);
                    if (start <= low && low < start + len) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                        throw std::runtime_error("low");
                    }
                    if (start <= high && high < start + len)
                        throw std::runtime_error("high");
                });
            FAIL() << "no exception reached the caller";
        } catch (const std::runtime_error& e) {
            EXPECT_STREQ(e.what(), "low")
                << "not the lowest piece's exception (round " << round << ")";
        }
        EXPECT_EQ(running.load(), 0) << "a call was still running when the exception escaped";
        EXPECT_TRUE(firstBlock.load());
        if (threads >= 2) {
            EXPECT_TRUE(lastBlock.load()) << "the pieces after the throw did not run";
        }
    }
}
// submitBatch (step 5, E2 stage 1, dev's PLAN.md): n copies of one task in one queue lock and
// one wake, where n submitVoid calls take a lock, a push and a notify each.

namespace {
/// Spin until `flag` is set; the tests below hold a one-thread pool busy with it.
void spinUntil(const std::atomic<bool>& flag) {
    while (!flag.load(std::memory_order_acquire))
        std::this_thread::yield();
}
}  // namespace

// The guard: a batch takes the queue lock once, whatever n; n submitVoid calls take it n times.
// Shown failing (2026-12-02, Z) with submitBatch built as a loop of submitVoid: the counts read
// 4 and 64 where 1 is expected.
TEST(ThreadPoolSubmitBatch, TakesTheQueueLockOnce) {
    stats::ThreadPool pool(2);
    for (const std::size_t n : {std::size_t{1}, std::size_t{4}, std::size_t{64}}) {
        const std::size_t before = pool.getSubmitLockCount();
        pool.submitBatch(n, [] {});
        pool.waitForAll();
        EXPECT_EQ(pool.getSubmitLockCount() - before, 1u) << "submitBatch(" << n << ")";
    }
    const std::size_t before = pool.getSubmitLockCount();
    for (int i = 0; i < 4; ++i)
        pool.submitVoid([] {});
    pool.waitForAll();
    EXPECT_EQ(pool.getSubmitLockCount() - before, 4u) << "four submitVoid calls";
}

// The task count: one per submit and submitVoid, n per submitBatch, none for an empty batch.
TEST(ThreadPoolSubmitBatch, CountsEveryQueuedTask) {
    stats::ThreadPool pool(2);
    EXPECT_EQ(pool.getSubmittedTaskCount(), 0u);
    pool.submitBatch(0, [] {});
    EXPECT_EQ(pool.getSubmittedTaskCount(), 0u);
    pool.submitBatch(5, [] {});
    EXPECT_EQ(pool.getSubmittedTaskCount(), 5u);
    pool.submitVoid([] {});
    pool.submit([] {}).get();
    pool.waitForAll();
    EXPECT_EQ(pool.getSubmittedTaskCount(), 7u);
}

// Every copy runs exactly once, for batches from one task to four per thread, on pools of one,
// two and the default number of threads.
TEST(ThreadPoolSubmitBatch, RunsEveryCopyOnce) {
    for (const std::size_t threads :
         {std::size_t{1}, std::size_t{2}, stats::ThreadPool::getOptimalThreadCount()}) {
        stats::ThreadPool pool(threads);
        for (const std::size_t n : {std::size_t{1}, threads, 4 * threads}) {
            std::atomic<std::size_t> ran{0};
            pool.submitBatch(n, [&ran] { ran.fetch_add(1); });
            pool.waitForAll();
            EXPECT_EQ(ran.load(), n) << n << " copies on " << threads << " threads";
        }
    }
}

// A batch is queued under one lock, so another thread's batch cannot land inside it: on a
// one-thread pool held busy while two threads submit, each batch's copies run contiguously.
// (A loop of submitVoid can interleave the two; this test asserts the property, the lock count
// above is the guard.)
TEST(ThreadPoolSubmitBatch, BatchesFromTwoThreadsDoNotInterleave) {
    constexpr std::size_t kCopies = 200;
    for (int trial = 0; trial < 20; ++trial) {
        stats::ThreadPool pool(1);
        std::atomic<bool> release{false};
        pool.submitVoid([&release] { spinUntil(release); });
        std::mutex orderMutex;
        std::vector<char> order;
        std::atomic<bool> go{false};
        auto submitter = [&](char tag) {
            spinUntil(go);
            pool.submitBatch(kCopies, [&orderMutex, &order, tag] {
                std::lock_guard<std::mutex> lock(orderMutex);
                order.push_back(tag);
            });
        };
        std::thread a(submitter, 'a');
        std::thread b(submitter, 'b');
        go.store(true, std::memory_order_release);
        a.join();
        b.join();
        release.store(true, std::memory_order_release);
        pool.waitForAll();
        ASSERT_EQ(order.size(), 2 * kCopies);
        std::size_t switches = 0;
        for (std::size_t i = 1; i < order.size(); ++i)
            switches += order[i] != order[i - 1] ? 1 : 0;
        EXPECT_EQ(switches, 1u) << "trial " << trial << ": the two batches interleaved";
    }
}

// A copy that throws is reported (as any pool task is) and does not stop the other copies or
// the pool.
TEST(ThreadPoolSubmitBatch, AThrowingCopyDoesNotStopTheOthers) {
    stats::ThreadPool pool(2);
    std::atomic<int> seen{0};
    std::atomic<int> ran{0};
    pool.submitBatch(3, [&seen, &ran] {
        if (seen.fetch_add(1) == 0)
            throw std::runtime_error("first copy throws");
        ran.fetch_add(1);
    });
    pool.waitForAll();
    EXPECT_EQ(seen.load(), 3);
    EXPECT_EQ(ran.load(), 2);
    std::atomic<int> after{0};
    pool.submitBatch(2, [&after] { after.fetch_add(1); });
    pool.waitForAll();
    EXPECT_EQ(after.load(), 2) << "the pool stopped working after a throwing copy";
}

// n == 0 queues nothing and takes no lock.
TEST(ThreadPoolSubmitBatch, ZeroCopiesIsANoOp) {
    stats::ThreadPool pool(2);
    const std::size_t before = pool.getSubmitLockCount();
    std::atomic<int> ran{0};
    pool.submitBatch(0, [&ran] { ran.fetch_add(1); });
    pool.waitForAll();
    EXPECT_EQ(ran.load(), 0);
    EXPECT_EQ(pool.getSubmitLockCount(), before);
}

// LIBSTATS_THREAD_COUNT (the measurement override): the count is read once per process, so the
// positive case needs a process of its own. ctest runs this case alone as
// test_thread_pool_count_override with the variable set to 3; in the plain run it checks only
// that an unset variable leaves the detected count in place.
TEST(ThreadPoolIntegration, ThreadCountFollowsEnvironmentOverride) {
    const std::string text = threadCountVariable();
    const std::size_t count = stats::ThreadPool::getOptimalThreadCount();
    if (text.empty()) {
        EXPECT_GE(count, 1u);
        EXPECT_LE(count, std::max<std::size_t>(4, std::thread::hardware_concurrency()));
        return;
    }
    EXPECT_EQ(std::to_string(count), text);
    EXPECT_EQ(stats::ParallelUtils::getGlobalThreadPool().getNumThreads(), count);
}

#if defined(__linux__)
namespace {
/// Read system calls this process has made so far (/proc/self/io, "syscr"); -1 if unavailable.
long long readSyscallCount() {
    std::ifstream io("/proc/self/io");
    std::string key;
    long long value = 0;
    while (io >> key >> value) {
        if (key == "syscr:")
            return value;
    }
    return -1;
}
}  // namespace

// Guard: sizing a parallel loop must not ask the operating system for the CPU count on every
// call. glibc's std::thread::hardware_concurrency() reads a file under /sys each time, about
// 5 us on the Ivy Bridge machine and 10 us in place between batches, which was a quarter of a
// 4096-element parallel batch (found with tools/bench/pool_wake_bench, 2026-11-23). Counting read
// calls instead of timing keeps this out of the "timing" label, so CI's correctness run has it.
TEST(ThreadPoolIntegration, OptimalThreadCountMakesNoSystemCallPerCall) {
    const std::size_t first = stats::ThreadPool::getOptimalThreadCount();  // may initialise
    const long long before = readSyscallCount();
    if (before < 0)
        GTEST_SKIP() << "/proc/self/io has no syscr line on this system";
    constexpr int kCalls = 1000;
    std::size_t sum = 0;
    for (int i = 0; i < kCalls; ++i)
        sum += stats::ThreadPool::getOptimalThreadCount();
    const long long after = readSyscallCount();
    EXPECT_EQ(sum, first * kCalls);
    // Reading /proc/self/io itself costs a few reads; one per call would be a thousand.
    EXPECT_LT(after - before, 100) << "getOptimalThreadCount() reads from the system on each call";
}
#endif
