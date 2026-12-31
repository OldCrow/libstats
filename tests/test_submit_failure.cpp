// A task submission that fails part way (std::bad_alloc) must not leave queued tasks that use the
// caller's variables after the call has returned, and must not do their work a second time
// (docs/SIMD_THREADING_AUDIT.md S10, S15; #181).
//
// The failure is injected by replacing the global operator new in this executable: when armed on a
// thread, its k-th allocation on that thread throws. Under a sanitizer, which supplies its own
// operator new, the replacement is left out and those tests skip.

#define LIBSTATS_FULL_INTERFACE
#include "batch_scratch.h"
#include "libstats/core/parallel_batch_fit.h"
#include "libstats/libstats.h"
#include "libstats/platform/thread_pool.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <gtest/gtest.h>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    #define SUBMIT_FAILURE_SANITIZED 1
#elif defined(__has_feature)
    #if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) ||                     \
        __has_feature(memory_sanitizer)
        #define SUBMIT_FAILURE_SANITIZED 1
    #endif
#endif
#ifndef SUBMIT_FAILURE_SANITIZED
    #define SUBMIT_FAILURE_SANITIZED 0
#endif

namespace {
// 0: off. Otherwise the allocation on this thread that brings t_seen to t_failAt throws.
thread_local int t_failAt = 0;
thread_local int t_seen = 0;

void arm(int k) {
    t_seen = 0;
    t_failAt = k;
}
void disarm() {
    t_failAt = 0;
}
}  // namespace

#if !SUBMIT_FAILURE_SANITIZED
namespace {
void* allocate(std::size_t n) {
    if (t_failAt > 0 && ++t_seen == t_failAt) {
        t_failAt = 0;
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(n == 0 ? 1 : n))
        return p;
    throw std::bad_alloc();
}
}  // namespace

void* operator new(std::size_t n) {
    return allocate(n);
}
void* operator new[](std::size_t n) {
    return allocate(n);
}
void operator delete(void* p) noexcept {
    std::free(p);
}
void operator delete[](void* p) noexcept {
    std::free(p);
}
void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}
void operator delete[](void* p, std::size_t) noexcept {
    std::free(p);
}
#endif

namespace {

using namespace std::chrono_literals;

// Fits like a Gaussian, slowly, and counts the calls.
struct CountingFit : stats::GaussianDistribution {
    int fits = 0;
    void fit(const std::vector<double>& data) override {
        std::this_thread::sleep_for(2ms);
        ++fits;
        stats::GaussianDistribution::fit(data);
    }
};

// Unfixed: the caller fitted every dataset again while the queued tasks were still at work.
TEST(SubmitFailure, BatchFitFitsEachDatasetOnce) {
    if (SUBMIT_FAILURE_SANITIZED)
        GTEST_SKIP() << "the allocation failure needs the replaced operator new";
    constexpr std::size_t kDatasets = 32;
    std::vector<std::vector<double>> data;
    for (std::size_t i = 0; i < kDatasets; ++i)
        data.push_back({static_cast<double>(i), static_cast<double>(i) + 2.0});
    (void)stats::ParallelUtils::getGlobalThreadPool();

    int failed = 0;
    for (int k = 1; k <= 24; ++k) {
        std::vector<CountingFit> results(kDatasets);
        arm(k);
        EXPECT_NO_THROW(stats::detail::batchFitParallel(data, results)) << "allocation " << k;
        failed += t_failAt == 0;
        disarm();
        for (std::size_t i = 0; i < kDatasets; ++i) {
            EXPECT_EQ(results[i].fits, 1) << "allocation " << k << ", dataset " << i;
            EXPECT_EQ(results[i].getMean(), static_cast<double>(i) + 1.0)
                << "allocation " << k << ", dataset " << i;
        }
    }
    EXPECT_GE(failed, 8) << "the injection reached too few submissions to test anything";
}

// Unfixed: the exception left while earlier chunks were running or still queued.
TEST(SubmitFailure, ParallelForWaitsForItsQueuedChunks) {
    if (SUBMIT_FAILURE_SANITIZED)
        GTEST_SKIP() << "the allocation failure needs the replaced operator new";
    const std::size_t n = 8 * stats::arch::get_min_elements_for_parallel();
    (void)stats::ParallelUtils::getGlobalThreadPool();

    int failedAfterAChunk = 0;
    for (int k = 1; k <= 24; ++k) {
        // Never destroyed: unfixed, late chunks would write to them.
        auto& calls = *new std::atomic<std::size_t>(0);
        const auto body = [&calls, n](std::size_t i) {
            if (i % (n / 64) == 0)
                std::this_thread::sleep_for(1ms);
            calls.fetch_add(1, std::memory_order_relaxed);
        };
        bool threw = false;
        arm(k);
        try {
            stats::ParallelUtils::parallelFor(0, n, body, n / 16);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        disarm();
        const std::size_t atReturn = calls.load();
        std::this_thread::sleep_for(20ms);
        EXPECT_EQ(calls.load(), atReturn) << "a chunk ran after the call left, allocation " << k;
        if (threw)
            failedAfterAChunk += atReturn > 0;
        else
            EXPECT_EQ(atReturn, n) << "allocation " << k;
    }
    EXPECT_GE(failedAfterAChunk, 4) << "no submission failed after an earlier one succeeded";
}

// S15. Unfixed: the thread kept the largest buffer it had ever used.
TEST(ThreadScratch, ALargeBufferIsNotKept) {
    using stats::detail::batch_scratch::ThreadScratch;
    std::thread([] {
        {
            ThreadScratch modest(1000);
        }
        const std::size_t kept = ThreadScratch::kept();
        EXPECT_GE(kept, 1000u);
        {
            ThreadScratch again(500);
        }
        EXPECT_EQ(ThreadScratch::kept(), kept) << "a small buffer is reused";
        {
            ThreadScratch large(ThreadScratch::kKept + 1);
            large.data()[ThreadScratch::kKept] = 1.0;
            ThreadScratch nested(ThreadScratch::kKept + 1);
            EXPECT_NE(nested.data(), large.data());
        }
        EXPECT_LE(ThreadScratch::kept(), ThreadScratch::kKept);
        {
            ThreadScratch atLimit(ThreadScratch::kKept);
        }
        EXPECT_GE(ThreadScratch::kept(), ThreadScratch::kKept) << "the limit itself is kept";
    }).join();
}

}  // namespace
