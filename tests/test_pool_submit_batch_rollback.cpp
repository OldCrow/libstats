/**
 * @file test_pool_submit_batch_rollback.cpp
 * @brief A batch that fails to queue runs nothing (v3.0.0, the pool design's E4; dev's PLAN.md,
 *        "Best-practice review of the pool", gap 2)
 *
 * ThreadPool::submitBatch queues n copies of one task under one lock. If a push throws
 * (std::bad_alloc), the copies already queued are taken back before the exception leaves, so none
 * runs. Without that a ParallelUtils batch whose caller unwound on the exception left helpers that
 * called its kernel through the caller's context after the call had thrown.
 *
 *   ASubmitBatchThatFailsToQueueRunsNothing      a local pool; the k-th allocation on the calling
 *                                                thread fails, for k = 1..8: no copy runs and
 *                                                none is left queued.
 *
 * ParallelUtils::runSliceJob is safe through this alone: its helpers are queued only by
 * submitBatch. A test through parallelForSlices does not reach the failing push: the global pool's
 * queue keeps the blocks it has used, so a push on a warm pool allocates nothing.
 *
 * Shown to fail unfixed on Windows (Zen 4, clang-cl, 2026-12-10), built with the rollback taken
 * out of submitBatch: from k = 3 the copies already queued run (here, on workers still starting,
 * which find the queue without a wake) or stay queued with no wake, the exception having skipped
 * it, until a later submission runs them; on a pool reused across k the test hung in waitForAll
 * before it had the bounded checks.
 *
 * The failure is injected by replacing the global operator new in this executable: when armed on
 * a thread, its k-th allocation on that thread throws std::bad_alloc. Under a sanitizer, which
 * supplies its own operator new, the replacement is left out and the tests skip.
 */

#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"
#include "libstats/platform/thread_pool.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <gtest/gtest.h>
#include <new>
#include <thread>

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    #define POOL_ROLLBACK_SANITIZED 1
#elif defined(__has_feature)
    #if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) ||                     \
        __has_feature(memory_sanitizer)
        #define POOL_ROLLBACK_SANITIZED 1
    #endif
#endif
#ifndef POOL_ROLLBACK_SANITIZED
    #define POOL_ROLLBACK_SANITIZED 0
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

#if !POOL_ROLLBACK_SANITIZED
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
using stats::ThreadPool;

TEST(PoolSubmitBatchRollback, ASubmitBatchThatFailsToQueueRunsNothing) {
    if (POOL_ROLLBACK_SANITIZED)
        GTEST_SKIP() << "the allocation failure needs the replaced operator new";
    std::atomic<int> ran{0};
    const ThreadPool::Task task = [&ran] { ran.fetch_add(1, std::memory_order_relaxed); };
    int failedAfterAPush = 0;
    for (int k = 1; k <= 8; ++k) {
        // A fresh pool, so its queue holds no block kept from an earlier k.
        ThreadPool pool(4);
        ran.store(0);
        const std::size_t pendingBefore = pool.getPendingTasks();
        bool threw = false;
        arm(k);
        try {
            pool.submitBatch(200, task);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        disarm();
        if (threw) {
            // A copy left queued would wake within microseconds, or, its wake skipped by the
            // exception, stay queued: both are failures.
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            EXPECT_EQ(ran.load(), 0) << "k=" << k << ": copies of a batch that threw ran";
            const std::size_t pendingAfter = pool.getPendingTasks();
            EXPECT_EQ(pendingAfter, pendingBefore)
                << "k=" << k << ": copies of a batch that threw were left queued";
            if (pendingAfter != pendingBefore)
                pool.submitVoid([] {});  // wake the stranded copies so waitForAll returns
            if (k >= 2)
                ++failedAfterAPush;
        }
        pool.waitForAll();
        if (!threw) {  // braced: EXPECT_EQ is an if/else (GCC -Wdangling-else)
            EXPECT_EQ(ran.load(), 200) << "k=" << k;
        }
    }
    // 200 copies cross at least two of the queue's blocks on every standard library here, so some
    // k from 2 fails part-way through the pushes; otherwise the test checked nothing.
    EXPECT_GT(failedAfterAPush, 0) << "no allocation failed after a push";
}
}  // namespace
