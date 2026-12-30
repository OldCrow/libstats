// Guards for #179: parallel_execution.h must select the same backend in every translation unit
// of a program, and the backend it selects must run in parallel.
//
// Before the fix the header tested __cpp_lib_execution without including <version>, so the
// answer depended on what the translation unit had included first. On libstdc++ the three probe
// translation units of this test disagreed (std::execution after <version>, pthreads otherwise),
// and a build without TBB that did reach std::execution ran its policies serially.

#include "include/parallel_backend_probe.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <gtest/gtest.h>
#include <thread>
#include <vector>
#include <version>

namespace {

using namespace libstats_test;

// The backend this build should select, decided here from the standard library and the
// configure-time fact alone, without reading any macro parallel_execution.h defines. Returns
// kBackendNone where this test has no independent expectation.
int expectedBackend() noexcept {
#if defined(__GLIBCXX__)
    // libstdc++: its policies are parallel only on TBB, which the build must link and this
    // translation unit must see.
    #if defined(LIBSTATS_HAS_TBB) && __has_include(<tbb/tbb.h>)
    return kBackendStdExecution;
    #elif defined(__APPLE__)
    return kBackendGcd;
    #else
    return kBackendPthreads;
    #endif
#elif defined(_MSVC_STL_VERSION)
    return kBackendStdExecution;
#elif defined(__APPLE__)
    return kBackendGcd;
#else
    return kBackendNone;
#endif
}

TEST(ParallelBackendSelection, Issue179_SameBackendWhateverWasIncludedFirst) {
    const int here = LIBSTATS_TEST_SELECTED_BACKEND;
    EXPECT_EQ(backendWithNothingBefore(), here);
    EXPECT_EQ(backendAfterVersion(), here);
    EXPECT_EQ(backendAfterString(), here);
}

// A consumer's own compiler flags must not change the backend either. One probe is compiled
// with -fopenmp where the compiler takes it; before the fix that file selected the OpenMP
// backend on a build without TBB, while every other file selected pthreads.
TEST(ParallelBackendSelection, Issue179_OpenMpFlagDoesNotChangeTheBackend) {
    const int with_flag = backendWithOpenMpFlag();
    if (with_flag == kBackendNotProbed)
        GTEST_SKIP() << "this compiler was not given an OpenMP flag";
    EXPECT_EQ(with_flag, LIBSTATS_TEST_SELECTED_BACKEND);
}

TEST(ParallelBackendSelection, Issue179_BackendMatchesTheBuild) {
    const int expected = expectedBackend();
    if (expected == kBackendNone)
        GTEST_SKIP() << "no independent expectation for this standard library";
    EXPECT_EQ(LIBSTATS_TEST_SELECTED_BACKEND, expected);
    EXPECT_EQ(backendWithNothingBefore(), expected);
}

// A selected backend must use more than one thread on a machine that has more than one. The
// unfixed header could select std::execution on a libstdc++ without TBB, whose policies run
// every element on the calling thread.
//
// The first thread waits for a second one, so the result does not depend on how fast the elements
// run or how busy the machine is. Only a backend that stays on one thread reaches the limit.
TEST(ParallelBackendSelection, Issue179_SafeForEachUsesMoreThanOneThread) {
    if (std::thread::hardware_concurrency() < 2)
        GTEST_SKIP() << "one hardware thread";
    if (LIBSTATS_TEST_SELECTED_BACKEND == kBackendNone)
        GTEST_SKIP() << "no parallel backend on this platform";

    const std::size_t n = 400000;
    ASSERT_TRUE(stats::arch::should_use_parallel(n));
    const std::vector<char> items(n);

    constexpr auto kLimit = std::chrono::seconds(10);
    const auto deadline = std::chrono::steady_clock::now() + kLimit;
    std::atomic<std::thread::id> first_thread{std::thread::id{}};
    std::atomic<bool> second_seen{false};
    std::atomic<bool> gave_up{false};
    stats::arch::safe_for_each(items.begin(), items.end(), [&](char) {
        if (second_seen.load() || gave_up.load())
            return;
        std::thread::id first{};
        const auto self = std::this_thread::get_id();
        if (!first_thread.compare_exchange_strong(first, self) && first != self) {
            second_seen.store(true);
            return;
        }
        while (!second_seen.load() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        gave_up.store(true);
    });
    EXPECT_TRUE(second_seen.load())
        << "safe_for_each ran " << n << " elements on one thread for " << kLimit.count() << " s";
}

}  // namespace
