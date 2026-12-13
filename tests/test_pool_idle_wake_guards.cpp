/**
 * @file test_pool_idle_wake_guards.cpp
 * @brief Guards for the global thread pool's idle cost and wake-up on submit (#333)
 *
 * #333 was found in the work-stealing pool (removed in v3.0.0): submit() woke no worker and idle
 * workers polled, ten yields then a 100 us sleep. Two defects followed, one per guard, and both
 * guard the pool every PARALLEL batch now uses (ParallelUtils::getGlobalThreadPool()):
 *
 *   IdleProcessBurnsNoCpu     the polling ran for as long as the pool lived: over two cores on
 *                             the Ivy Bridge machine under Linux, most of a core on the M1.
 *   SubmitWakesAWorker        on Windows a 100 us sleep lasts to the next timer tick (15.6 ms),
 *                             so a task submitted to the idle pool started 13-15 ms late.
 *
 * Both failed against the unfixed work-stealing pool (b30929c) on Windows (Zen 4, clang-cl).
 *
 * Neither is in the "timing" label: CI's correctness run excludes that label, and a guard that
 * never runs guards nothing. The bounds are far from the fixed behaviour (see each test), and
 * the binary runs serially under ctest.
 */

#include "libstats/libstats.h"
#include "libstats/platform/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <future>
#include <gtest/gtest.h>
#include <iostream>
#include <thread>
#include <vector>

#ifdef _WIN32
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
#else
    #include <time.h>
#endif

namespace {

using clk = std::chrono::steady_clock;

/// CPU time this process has used, all threads, user and kernel, in seconds.
double processCpuSeconds() {
#ifdef _WIN32
    FILETIME creation, exit, kernel, user;
    if (!GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user))
        return -1.0;
    const auto ticks = [](const FILETIME& t) {
        return (static_cast<unsigned long long>(t.dwHighDateTime) << 32) | t.dwLowDateTime;
    };
    return static_cast<double>(ticks(kernel) + ticks(user)) * 1e-7;  // 100 ns units
#else
    timespec ts{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0)
        return -1.0;
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
#endif
}

/// Serial work on the calling thread. Not a sleep: on Windows a short sleep in the caller raises
/// the process's timer resolution, which hides the tick the latency guard is there to catch.
void busyFor(std::chrono::microseconds duration) {
    const auto t0 = clk::now();
    while (clk::now() - t0 < duration) {
    }
}

/// The global pool started and every worker through one task, then time to go idle.
stats::ThreadPool& startedPool() {
    stats::initialize_performance_systems();
    stats::ThreadPool& pool = stats::ParallelUtils::getGlobalThreadPool();
    std::atomic<int> ran{0};
    std::vector<std::future<void>> done;
    for (std::size_t i = 0; i < 4 * pool.getNumThreads(); ++i)
        done.push_back(pool.submit([&ran] { ran.fetch_add(1); }));
    for (auto& f : done)
        f.get();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    return pool;
}

}  // namespace

// An initialised process with the pool started and nothing to do uses no CPU: the process's CPU
// time over a 2 s idle window stays under 10 ms. The polling pool used over two cores on the Ivy
// Bridge machine, 0.6 of one on the M1, and about 20 ms per second on Zen 4 under Windows (its
// sleeps lasted a timer tick there, and CPU time there is counted in ticks). Sleeping threads use
// none, whatever the machine's load, so the bound needs no allowance.
TEST(PoolIdleWakeGuards, IdleProcessBurnsNoCpu) {
    stats::ThreadPool& pool = startedPool();

    const std::size_t tasksBefore = pool.getSubmittedTaskCount();
    const double cpuBefore = processCpuSeconds();
    ASSERT_GE(cpuBefore, 0.0) << "no process CPU clock on this platform";
    std::this_thread::sleep_for(std::chrono::seconds(2));
    const double cpuUsed = processCpuSeconds() - cpuBefore;

    std::cout << "  idle 2 s: " << cpuUsed * 1e3 << " ms of CPU\n";
    EXPECT_EQ(pool.getSubmittedTaskCount(), tasksBefore);
    EXPECT_LT(cpuUsed, 0.010) << "an idle initialised process used " << cpuUsed * 1e3
                              << " ms of CPU in 2 s (#333)";
}

// A task submitted to the idle pool starts promptly: the median delay from submit() to the
// task's first instruction, over 25 trials 2 ms of serial work apart, is under 1 ms.
//
// Fixed, a worker is notified and starts within microseconds; the bound is far above that, and
// a median ignores the trials a loaded machine delays. Unfixed on Windows the delay was what is
// left of a 15.6 ms timer tick (13-15 ms in #333's quiet run).
TEST(PoolIdleWakeGuards, SubmitWakesAWorker) {
    stats::ThreadPool& pool = startedPool();

    constexpr int kTrials = 25;
    std::vector<double> delayMs;
    delayMs.reserve(kTrials);
    for (int trial = 0; trial < kTrials; ++trial) {
        busyFor(std::chrono::microseconds(2000));  // the workers go idle
        clk::time_point entry;
        const auto submitted = clk::now();
        pool.submit([&entry] { entry = clk::now(); }).get();
        delayMs.push_back(std::chrono::duration<double, std::milli>(entry - submitted).count());
    }

    std::sort(delayMs.begin(), delayMs.end());
    const double median = delayMs[delayMs.size() / 2];
    std::cout << "  submit -> task entry over " << kTrials << " trials: median " << median
              << " ms, min " << delayMs.front() << " ms, max " << delayMs.back() << " ms\n";
    EXPECT_LT(median, 1.0) << "a task submitted to the idle pool waited " << median
                           << " ms (median) for a worker: submit() woke none (#333)";
}
