/**
 * @file test_pool_nested_concurrent.cpp
 * @brief Nested and concurrent PARALLEL batches on the global pool (v3.0.0, the pool design's E4)
 *
 * Since v3.0.0 a PARALLEL batch is one job on the global pool (ParallelUtils::parallelForSlices):
 * the caller and the helpers it wakes claim pieces, the caller waits only for pieces that were
 * claimed, and a helper that wakes late finds nothing to claim. These tests replace what the
 * work-stealing cross-waiting tests (C7, #180) covered, one per item of step 0 of dev's E4
 * runbook:
 *
 *   (i)   ConcurrentBatchesAreBitIdentical       several user threads, own objects and a shared
 *                                                one, every output bit-identical to VECTORIZED.
 *   (ii)  ACallerWaitsOnlyOnItsOwnPieces          while one thread's job holds every helper on a
 *                                                slow kernel, another thread's batch returns.
 *   (iii) NestedFromEveryWorkerOfASaturatedPool   every pool worker at once runs a batch.
 *   (iv)  APoolThreadNeverWaits                   a batch called on the one worker not held on a
 *                                                latch runs every element on that worker.
 *   (v)   NestedFromAUsersParallelLoop            batches from ParallelUtils::parallelFor's body
 *                                                and from a loop of std::threads.
 *   (vi)  TheExceptionReachesOnlyItsOwnCaller     a throwing job among concurrent batches.
 *
 * Shown to fail unfixed on Windows (Zen 4, clang-cl, 2026-12-09): built against 3e42948 (the even
 * split, where the caller waits on one future per range), (iii), (iv) and (v) deadlock and the
 * watchdog ends the process; (ii) fails (B's batches took 2.9 s of A's 3 s job, 7 ms alone). (i)
 * and (vi) pass on both sides: they pin behaviour the job must keep, not a defect. Only APIs that
 * 3e42948 also has are used here, so the file builds on both sides.
 *
 * A deadlock cannot be joined, so every test runs its body under a watchdog that exits the process
 * with a message after kWatchdogSeconds, and ctest's TIMEOUT backs it. Assertions are made on the
 * main thread from counters the other threads fill. Serial under ctest: (ii) holds every core for
 * about three seconds, and its bound reads that the slow job is still running.
 */

#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"
#include "libstats/platform/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <gtest/gtest.h>
#include <iostream>
#include <latch>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace stats;

namespace {

using clk = std::chrono::steady_clock;
using Strategy = detail::PerformanceHint::PreferredStrategy;

const detail::PerformanceHint kParallel{Strategy::FORCE_PARALLEL, std::nullopt};
const detail::PerformanceHint kVectorized{Strategy::FORCE_VECTORIZED, std::nullopt};

/// Elements per batch: above every machine's floor for a helper on these rows, so the job path,
/// not the caller alone, runs.
constexpr std::size_t kCount = 200000;
/// The kernels' kBatchSlice.
constexpr std::size_t kSlice = 1024;
constexpr int kWatchdogSeconds = 60;

/// Serial work on the calling thread. Not a sleep: on Windows a sleep lasts to a timer tick.
void busyFor(std::chrono::nanoseconds duration) {
    const auto t0 = clk::now();
    while (clk::now() - t0 < duration) {
    }
}

/// Runs body on its own thread; a body still running after kWatchdogSeconds is reported and the
/// process exits, since a deadlocked thread can be neither joined nor detached safely.
template <typename Body>
void runWithWatchdog(const char* what, Body body) {
    std::atomic<bool> done{false};
    std::thread t([&] {
        body();
        done.store(true);
    });
    const auto deadline = clk::now() + std::chrono::seconds(kWatchdogSeconds);
    while (!done.load() && clk::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (!done.load()) {
        std::fprintf(stderr, "[  FAILED  ] %s: no progress in %d s (deadlock)\n", what,
                     kWatchdogSeconds);
        std::fflush(stderr);
        std::_Exit(1);
    }
    t.join();
}

/// Elements of `a` whose bits differ from `b`'s.
std::size_t bitMismatches(std::span<const double> a, std::span<const double> b) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        bad += std::memcmp(&a[i], &b[i], sizeof(double)) != 0;
    return bad;
}

/// The three rows E4 measures, one object each.
struct Rows {
    PoissonDistribution poisson = PoissonDistribution::create(7.0).unwrap();
    LogNormalDistribution lognormal = LogNormalDistribution::create(0.5, 0.75).unwrap();
    GammaDistribution gamma = GammaDistribution::create(2.5, 1.5).unwrap();
};

/// Inputs and the FORCE_VECTORIZED outputs every PARALLEL call must reproduce bit for bit.
struct Reference {
    std::vector<double> xPoisson, xLogNormal, xGamma;
    std::vector<double> pmfPoisson, pdfLogNormal, cdfGamma;

    Reference()
        : xPoisson(kCount),
          xLogNormal(kCount),
          xGamma(kCount),
          pmfPoisson(kCount),
          pdfLogNormal(kCount),
          cdfGamma(kCount) {
        for (std::size_t i = 0; i < kCount; ++i) {
            const double u = static_cast<double>(i) / static_cast<double>(kCount);
            xPoisson[i] = static_cast<double>(i % 40);
            xLogNormal[i] = 1e-3 + 12.0 * u;
            xGamma[i] = 1e-3 + 20.0 * u;
        }
        const Rows rows;
        rows.poisson.getProbability(xPoisson, pmfPoisson, kVectorized);
        rows.lognormal.getProbability(xLogNormal, pdfLogNormal, kVectorized);
        rows.gamma.getCumulativeProbability(xGamma, cdfGamma, kVectorized);
    }
};

const Reference& reference() {
    static const Reference ref;
    return ref;
}

/// The three FORCE_PARALLEL batches on `rows`; elements that differ from the reference.
std::size_t parallelMismatches(const Rows& rows) {
    const Reference& ref = reference();
    std::vector<double> out(kCount);
    std::size_t bad = 0;
    rows.poisson.getProbability(ref.xPoisson, out, kParallel);
    bad += bitMismatches(out, ref.pmfPoisson);
    rows.lognormal.getProbability(ref.xLogNormal, out, kParallel);
    bad += bitMismatches(out, ref.pdfLogNormal);
    rows.gamma.getCumulativeProbability(ref.xGamma, out, kParallel);
    bad += bitMismatches(out, ref.cdfGamma);
    return bad;
}

/// One direct job with every helper woken (no floor); elements not run exactly once.
std::size_t sliceJobMismatches() {
    std::vector<int> hits(kCount, 0);
    ParallelUtils::parallelForSlices(kCount, kSlice, [&](std::size_t start, std::size_t len) {
        for (std::size_t i = start; i < start + len; ++i)
            ++hits[i];
    });
    return static_cast<std::size_t>(
        std::count_if(hits.begin(), hits.end(), [](int h) { return h != 1; }));
}

/// The outcome of work run off the main thread: mismatches and anything thrown.
struct Tally {
    std::atomic<std::size_t> mismatches{0};
    std::atomic<std::size_t> exceptions{0};
    std::atomic<std::size_t> runs{0};

    template <typename F>
    void run(F&& f) {
        try {
            mismatches.fetch_add(f());
        } catch (...) {
            exceptions.fetch_add(1);
        }
        runs.fetch_add(1);
    }
};

}  // namespace

// (i) Concurrent batches: several user threads on the shared pool, each on its own objects and on
// one shared object. Every output must be the VECTORIZED one.
TEST(PoolNestedConcurrent, ConcurrentBatchesAreBitIdentical) {
    (void)reference();
    constexpr int kUsers = 4;
    constexpr int kRounds = 10;
    const Rows shared;
    Tally tally;
    runWithWatchdog("ConcurrentBatchesAreBitIdentical", [&] {
        std::latch start(kUsers);
        std::vector<std::thread> users;
        for (int u = 0; u < kUsers; ++u) {
            users.emplace_back([&] {
                const Rows own;
                start.arrive_and_wait();
                for (int r = 0; r < kRounds; ++r) {
                    tally.run([&] { return parallelMismatches(own); });
                    tally.run([&] { return parallelMismatches(shared); });
                }
            });
        }
        for (auto& t : users)
            t.join();
    });
    EXPECT_EQ(tally.runs.load(), std::size_t{kUsers * kRounds * 2});
    EXPECT_EQ(tally.exceptions.load(), 0u);
    EXPECT_EQ(tally.mismatches.load(), 0u) << "elements differing from FORCE_VECTORIZED";
}

// (ii) A caller waits only on its own pieces. Thread A's job runs a slow kernel on every helper for
// at least three seconds; thread B's batch, started once A's job runs, must return while A's job
// is still running, within half of it. Under the even split B's ranges queued behind A's, so B
// returned after A.
TEST(PoolNestedConcurrent, ACallerWaitsOnlyOnItsOwnPieces) {
    const std::size_t threads = ThreadPool::getOptimalThreadCount();
    if (threads < 2)
        GTEST_SKIP() << "one pool thread: no helper for the slow job to hold";
    (void)reference();
    const Rows rows;

    // B's batches alone first, so A's job can be made to outlast them by a wide margin on any
    // machine and under ThreadSanitizer: max(3 s, 20 x B alone) of wall time, whatever T.
    const auto b0 = clk::now();
    EXPECT_EQ(parallelMismatches(rows), 0u);
    const auto bAlone = clk::now() - b0;
    const auto aTarget = std::max<clk::duration>(std::chrono::seconds(3), 20 * bAlone);
    constexpr std::size_t kSlowCount = std::size_t{1} << 20;
    const auto perElement = std::chrono::duration_cast<std::chrono::nanoseconds>(aTarget) *
                            static_cast<long long>(threads) / static_cast<long long>(kSlowCount);

    std::atomic<bool> aStarted{false};
    std::atomic<bool> aDone{false};
    bool aDoneWhenBReturned = true;
    clk::duration bTime{};
    Tally tally;
    runWithWatchdog("ACallerWaitsOnlyOnItsOwnPieces", [&] {
        std::thread a([&] {
            ParallelUtils::parallelForSlices(kSlowCount, kSlice, [&](std::size_t, std::size_t len) {
                aStarted.store(true);
                busyFor(perElement * static_cast<long long>(len));
            });
            aDone.store(true);
        });
        while (!aStarted.load())
            std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));  // A's helpers enter

        const auto t0 = clk::now();
        tally.run([&] { return parallelMismatches(rows); });
        bTime = clk::now() - t0;
        aDoneWhenBReturned = aDone.load();
        a.join();
    });
    const auto ms = [](clk::duration d) {
        return std::chrono::duration<double, std::milli>(d).count();
    };
    std::cout << "  B's three batches took " << ms(bTime) << " ms while A's job ran (" << ms(bAlone)
              << " ms alone; A's job sized for " << ms(aTarget) << " ms)\n";
    EXPECT_FALSE(aDoneWhenBReturned) << "B's batch waited for A's job";
    EXPECT_LT(bTime, aTarget / 2) << "B's batch took half of A's job or more";
    EXPECT_EQ(tally.exceptions.load(), 0u);
    EXPECT_EQ(tally.mismatches.load(), 0u);
}

// (iii) Nested from a pool worker, the pool saturated: every worker of the global pool at once runs
// a task that calls FORCE_PARALLEL batches and a direct job. All must return, bit-identical. Under
// the even split each worker waited on futures that only a worker could run: a deadlock.
TEST(PoolNestedConcurrent, NestedFromEveryWorkerOfASaturatedPool) {
    (void)reference();
    const Rows shared;
    ThreadPool& pool = ParallelUtils::getGlobalThreadPool();
    const std::size_t workers = pool.getNumThreads();
    Tally tally;
    runWithWatchdog("NestedFromEveryWorkerOfASaturatedPool", [&] {
        std::latch allIn(static_cast<std::ptrdiff_t>(workers));
        std::vector<std::future<void>> tasks;
        for (std::size_t w = 0; w < workers; ++w) {
            tasks.push_back(pool.submit([&] {
                allIn.arrive_and_wait();  // every worker is in a task: the pool is saturated
                tally.run([&] { return parallelMismatches(shared); });
                tally.run([&] { return sliceJobMismatches(); });
            }));
        }
        for (auto& f : tasks)
            f.wait();
    });
    EXPECT_EQ(tally.runs.load(), 2 * workers);
    EXPECT_EQ(tally.exceptions.load(), 0u);
    EXPECT_EQ(tally.mismatches.load(), 0u);
}

// (iv) A pool thread never waits: every worker but one is held on a latch, and the free one calls
// parallelForSlices. It must finish with that worker having run every element, since no helper can
// come. Under the even split it waited on futures that the held workers would run: a deadlock.
TEST(PoolNestedConcurrent, APoolThreadNeverWaits) {
    ThreadPool& pool = ParallelUtils::getGlobalThreadPool();
    const std::size_t workers = pool.getNumThreads();
    std::size_t onCaller = 0;
    std::size_t elsewhere = 0;
    runWithWatchdog("APoolThreadNeverWaits", [&] {
        std::latch held(static_cast<std::ptrdiff_t>(workers - 1));
        std::latch release(1);
        std::vector<std::future<void>> holders;
        for (std::size_t w = 0; w + 1 < workers; ++w) {
            holders.push_back(pool.submit([&] {
                held.count_down();
                release.wait();
            }));
        }
        held.wait();

        auto caller = pool.submit([&] {
            const auto me = std::this_thread::get_id();
            std::atomic<std::size_t> mine{0};
            std::atomic<std::size_t> others{0};
            ParallelUtils::parallelForSlices(kCount, kSlice, [&](std::size_t, std::size_t len) {
                (std::this_thread::get_id() == me ? mine : others).fetch_add(len);
            });
            onCaller = mine.load();
            elsewhere = others.load();
        });
        caller.wait();
        release.count_down();
        for (auto& f : holders)
            f.wait();
    });
    EXPECT_EQ(onCaller, kCount);
    EXPECT_EQ(elsewhere, 0u);
}

// (v) Nested from a user's own parallel loop: batches called from the body of
// ParallelUtils::parallelFor, whose chunks run on pool workers, and from a loop of std::threads.
TEST(PoolNestedConcurrent, NestedFromAUsersParallelLoop) {
    (void)reference();
    const Rows shared;
    const std::size_t threads = ThreadPool::getOptimalThreadCount();
    Tally fromParallelFor;
    Tally fromThreads;
    runWithWatchdog("NestedFromAUsersParallelLoop", [&] {
        // Above parallelFor's gate, so its chunks are pool tasks; about 2T of its indices call.
        const std::size_t range = std::max<std::size_t>(arch::get_min_elements_for_parallel(), 64);
        const std::size_t stride = std::max<std::size_t>(1, range / (2 * threads));
        ParallelUtils::parallelFor(std::size_t{0}, range, [&](std::size_t i) {
            if (i % stride == 0)
                fromParallelFor.run([&] { return parallelMismatches(shared); });
        });

        const std::size_t users = std::min<std::size_t>(2 * threads, 16);
        std::vector<std::thread> loop;
        for (std::size_t u = 0; u < users; ++u)
            loop.emplace_back([&] { fromThreads.run([&] { return parallelMismatches(shared); }); });
        for (auto& t : loop)
            t.join();
    });
    EXPECT_GT(fromParallelFor.runs.load(), 0u);
    EXPECT_EQ(fromParallelFor.exceptions.load(), 0u);
    EXPECT_EQ(fromParallelFor.mismatches.load(), 0u);
    EXPECT_EQ(fromThreads.runs.load(), std::min<std::size_t>(2 * threads, 16));
    EXPECT_EQ(fromThreads.exceptions.load(), 0u);
    EXPECT_EQ(fromThreads.mismatches.load(), 0u);
}

// (vi) The exception contract under concurrency: a job that throws at three elements, among
// concurrent batches on other user threads. Its caller gets the exception of the lowest element
// (whose piece throws last: it waits 2 ms first), the others get none and their outputs are intact.
TEST(PoolNestedConcurrent, TheExceptionReachesOnlyItsOwnCaller) {
    (void)reference();
    const Rows shared;
    constexpr int kRounds = 10;
    constexpr int kOthers = 3;
    const std::size_t markers[] = {kCount / 8 + 100, kCount / 2 + 7, kCount * 7 / 8 + 3};
    const std::string expected = "marker " + std::to_string(markers[0]);

    int lowestCaught = 0;
    int otherCaught = 0;
    int noneCaught = 0;
    Tally others;
    runWithWatchdog("TheExceptionReachesOnlyItsOwnCaller", [&] {
        std::atomic<bool> stop{false};
        std::vector<std::thread> loop;
        for (int u = 0; u < kOthers; ++u) {
            loop.emplace_back([&] {
                do {
                    others.run([&] { return parallelMismatches(shared); });
                } while (!stop.load());
            });
        }
        for (int r = 0; r < kRounds; ++r) {
            try {
                ParallelUtils::parallelForSlices(
                    kCount, kSlice, [&](std::size_t start, std::size_t len) {
                        for (const std::size_t m : markers) {
                            if (m >= start && m < start + len) {
                                if (m == markers[0])
                                    busyFor(std::chrono::milliseconds(2));
                                throw std::runtime_error("marker " + std::to_string(m));
                            }
                        }
                    });
                ++noneCaught;
            } catch (const std::runtime_error& e) {
                (e.what() == expected ? lowestCaught : otherCaught) += 1;
            }
        }
        stop.store(true);
        for (auto& t : loop)
            t.join();
    });
    EXPECT_EQ(lowestCaught, kRounds) << "expected \"" << expected << "\" every round";
    EXPECT_EQ(otherCaught, 0);
    EXPECT_EQ(noneCaught, 0);
    EXPECT_GE(others.runs.load(), std::size_t{kOthers});
    EXPECT_EQ(others.exceptions.load(), 0u) << "another caller received the throwing job's error";
    EXPECT_EQ(others.mismatches.load(), 0u);
}
