/**
 * @file test_pool_slow_worker_guard.cpp
 * @brief Guard: a slow worker does not set a PARALLEL batch's time (v3.0.0, the pool design's step
 * 5)
 *
 * Until v3.0.0 ParallelUtils::parallelForSlices dealt the elements out evenly, one range per pool
 * thread (#323). A thread that ran slowly (a busy sibling, an efficiency core, a late wake) still
 * owned its whole share, and the call lasted as long as that thread took: the stranded range of
 * the 2026-12-01 E1 runs. Since v3.0.0 the caller and its helpers claim pieces from one job, each
 * claim at most remaining / (2 x runners), so a slow thread holds one piece while the others take
 * the rest.
 *
 * The kernel here does a little work per call on every thread, and the first helper thread to
 * enter it becomes the slow one: it then spends 10 ms per 1,024 elements. Two checks, so the guard
 * cannot pass on either side of the defect:
 *   1. Exact. In every trial the slow thread ran at most 3/4 of an even share. Under the job its
 *      first claim is at most half a share, and the batch is over before a second of any size;
 *      under the even split it runs exactly one share.
 *   2. Measured. The fastest of the trials took under 3/4 of the time the slow thread needs for
 *      an even share. Under the even split no trial can be faster than that time.
 *
 * Shown on Windows (Zen 4, clang-cl and cl.exe, 2026-12-07): built against the even split's
 * thread_pool.h (3e42948) it fails both checks; on the job it passes.
 *
 * Not in the "timing" label: CI's correctness run excludes that label, and a guard that never
 * runs guards nothing. Check 1 does not depend on the machine's load; check 2 takes the fastest
 * trial, which load can only lengthen on the side that passes. Serial under ctest.
 */

#include "libstats/libstats.h"
#include "libstats/platform/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <gtest/gtest.h>
#include <iostream>
#include <mutex>
#include <thread>

namespace {

using clk = std::chrono::steady_clock;

/// Serial work on the calling thread. Not a sleep: on Windows a sleep lasts to a timer tick.
void busyFor(std::chrono::microseconds duration) {
    const auto t0 = clk::now();
    while (clk::now() - t0 < duration) {
    }
}

}  // namespace

TEST(PoolSlowWorkerGuard, ASlowWorkerHoldsOnePieceNotAShare) {
    const std::size_t threads = stats::ThreadPool::getOptimalThreadCount();
    if (threads < 2)
        GTEST_SKIP() << "one pool thread: there is no helper to be slow";

    constexpr std::size_t kSlice = 1024;      // the kernels' kBatchSlice
    constexpr std::size_t kShareSlices = 16;  // an even share, in slices
    constexpr int kTrials = 5;
    constexpr std::chrono::microseconds kCallWork{20};         // every thread, per call
    constexpr std::chrono::microseconds kSlowPerSlice{10000};  // the slow thread, per 1,024

    const std::size_t share = kShareSlices * kSlice;
    const std::size_t count = threads * share;
    ASSERT_GE(count, stats::arch::get_min_elements_for_parallel());
    const double shareMs =
        std::chrono::duration<double, std::milli>(kSlowPerSlice).count() * kShareSlices;

    stats::ParallelUtils::getGlobalThreadPool();  // started before the first timed call
    const std::thread::id caller = std::this_thread::get_id();

    double fastestMs = 1e300;
    std::size_t mostSlowElements = 0;
    int trialsWithASlowHelper = 0;
    for (int trial = 0; trial < kTrials; ++trial) {
        std::mutex m;
        std::thread::id slow;  // the first helper thread to enter the kernel
        bool haveSlow = false;
        std::atomic<std::size_t> slowElements{0};
        std::atomic<std::size_t> elements{0};

        const auto t0 = clk::now();
        stats::ParallelUtils::parallelForSlices(count, kSlice, [&](std::size_t, std::size_t len) {
            const std::thread::id self = std::this_thread::get_id();
            bool isSlow = false;
            {
                std::lock_guard<std::mutex> lock(m);
                if (!haveSlow && self != caller) {
                    slow = self;
                    haveSlow = true;
                }
                isSlow = haveSlow && self == slow;
            }
            busyFor(kCallWork);
            if (isSlow) {
                busyFor(kSlowPerSlice * static_cast<long long>(len) /
                        static_cast<long long>(kSlice));
                slowElements.fetch_add(len);
            }
            elements.fetch_add(len);
        });
        const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();

        ASSERT_EQ(elements.load(), count) << "trial " << trial;
        fastestMs = std::min(fastestMs, ms);
        mostSlowElements = std::max(mostSlowElements, slowElements.load());
        trialsWithASlowHelper += haveSlow ? 1 : 0;
        std::cout << "  trial " << trial << ": " << ms << " ms, slow thread ran "
                  << slowElements.load() << " of " << count << " elements\n";
    }

    std::cout << "  even share " << share << " elements, " << shareMs << " ms on the slow thread; "
              << threads << " threads\n";
    EXPECT_GT(trialsWithASlowHelper, 0) << "no helper entered the kernel in any trial";
    EXPECT_LE(mostSlowElements, share * 3 / 4)
        << "the slow thread ran " << mostSlowElements << " elements in one call; an even share is "
        << share << ": it holds a fixed share of the batch, not one claimed piece";
    EXPECT_LT(fastestMs, 0.75 * shareMs)
        << "the fastest call took " << fastestMs << " ms; the slow thread needs " << shareMs
        << " ms for an even share: a slow worker sets the call's time";
}
