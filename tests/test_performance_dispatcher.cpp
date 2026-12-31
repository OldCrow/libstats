#ifdef _MSC_VER
    #pragma warning(push)
    #pragma warning(disable : 4996)  // Suppress MSVC static analysis VRC003 warnings for GTest
#endif

// Use focused header for performance dispatcher testing
#include "libstats/core/dispatch_thresholds.h"
#include "libstats/core/performance_dispatcher.h"
// Standard library includes
#include <cmath>
#include <gtest/gtest.h>
#include <thread>  // for std::thread
#include <vector>  // for std::vector

using namespace stats::detail;

class PerformanceDispatcherTest : public ::testing::Test {};

class SystemCapabilitiesTest : public ::testing::Test {
   protected:
    const SystemCapabilities& capabilities = SystemCapabilities::current();
};

TEST_F(SystemCapabilitiesTest, BasicCapabilityDetection) {
    // Test that basic system info is detected
    EXPECT_GT(capabilities.logical_cores(), 0u);
    EXPECT_GT(capabilities.physical_cores(), 0u);
    EXPECT_LE(capabilities.physical_cores(), capabilities.logical_cores());

    // Cache sizes should be reasonable (non-zero for most systems)
    EXPECT_GT(capabilities.l1_cache_size(), 0u);

    // Should have some form of SIMD on modern systems (but fallback gracefully)
    [[maybe_unused]] bool has_any_simd = capabilities.has_sse2() || capabilities.has_avx() ||
                                         capabilities.has_avx2() || capabilities.has_avx512() ||
                                         capabilities.has_neon();
}

// Each row's choice turns where count x cost reaches the work figure, for all 27 rows, and for no
// batch does AUTO pick SCALAR.
TEST_F(PerformanceDispatcherTest, EveryRowTurnsParallelAtTheWorkFigure) {
    const PerformanceDispatcher dispatcher;
    const SystemCapabilities& system = SystemCapabilities::current();
    const auto level = stats::arch::simd::SIMDPolicy::getBestLevel();
    for (const DistributionMeta& meta : kDistributionMeta) {
        for (const auto op : {OperationType::PDF, OperationType::LOG_PDF, OperationType::CDF}) {
            const CostKey key{meta.type};
            const double cost = getPathCostNs(level, key, op);
            ASSERT_GT(cost, 0.0) << meta.enum_name;
            const auto turn = static_cast<std::size_t>(std::ceil(kParallelWorkNs(level) / cost));
            EXPECT_EQ(dispatcher.selectByWork(turn + 1, key, op, system), Strategy::PARALLEL)
                << meta.enum_name;
            ASSERT_GE(turn, 2u) << meta.enum_name;
            EXPECT_EQ(dispatcher.selectByWork(turn - 1, key, op, system), Strategy::VECTORIZED)
                << meta.enum_name;
        }
    }
}

// Dearer elements go parallel at a smaller count.
TEST_F(PerformanceDispatcherTest, DearerRowsGoParallelEarlier) {
    const PerformanceDispatcher dispatcher;
    const SystemCapabilities& system = SystemCapabilities::current();
    constexpr std::size_t kCount = 5000;
    EXPECT_EQ(
        dispatcher.selectByWork(kCount, {DistributionType::UNIFORM}, OperationType::PDF, system),
        Strategy::VECTORIZED);
    EXPECT_EQ(
        dispatcher.selectByWork(kCount, {DistributionType::GAMMA}, OperationType::CDF, system),
        Strategy::PARALLEL);
}

TEST_F(PerformanceDispatcherTest, EdgeCases) {
    const PerformanceDispatcher dispatcher;
    const SystemCapabilities& system = SystemCapabilities::current();
    for (const std::size_t count : {std::size_t{0}, std::size_t{1}, std::size_t{3}})
        EXPECT_EQ(dispatcher.selectByWork(count, {DistributionType::GAUSSIAN}, OperationType::PDF,
                                          system),
                  Strategy::VECTORIZED)
            << count;
    EXPECT_EQ(dispatcher.selectByWork(SIZE_MAX / 2, {DistributionType::UNIFORM}, OperationType::PDF,
                                      system),
              Strategy::PARALLEL);
}

TEST_F(PerformanceDispatcherTest, ThreadSafety) {
    // Test that multiple threads can safely use the dispatcher
    constexpr std::size_t num_threads = 4;
    constexpr std::size_t selections_per_thread = 1000;

    std::vector<std::thread> threads;
    std::vector<std::vector<Strategy>> results(static_cast<std::size_t>(num_threads));

    for (std::size_t t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            PerformanceDispatcher dispatcher;
            const SystemCapabilities& system = SystemCapabilities::current();
            results[t].reserve(static_cast<std::size_t>(selections_per_thread));

            for (std::size_t i = 0; i < selections_per_thread; ++i) {
                size_t batch_size = 100 + static_cast<std::size_t>(i % 10000);
                DistributionType dist_type = static_cast<DistributionType>(i % 6);
                OperationType op_type = static_cast<OperationType>(i % 3);

                auto strategy = dispatcher.selectByWork(batch_size, {dist_type}, op_type, system);
                results[t].push_back(strategy);
            }
        });
    }

    // Wait for all threads
    for (auto& thread : threads) {
        thread.join();
    }

    // Verify results
    for (std::size_t t = 0; t < num_threads; ++t) {
        EXPECT_EQ(results[t].size(), selections_per_thread);
        for (auto strategy : results[t]) {
            EXPECT_TRUE(strategy == Strategy::VECTORIZED || strategy == Strategy::PARALLEL);
        }
    }
}

#ifdef _MSC_VER
    #pragma warning(pop)
#endif
