// Regression guards for docs/SIMD_THREADING_AUDIT.md S1, S2, S3 and S7, and for the build's
// FP-contraction setting. Each case failed before its fix. They test the contract at the edges the
// earlier tests left out: IEEE special values, negative bases, sizes on both sides of the SIMD
// minimum and of the vector width, in-place calls, and parallel calls made from a pool worker.

#include "libstats/core/log_space_ops.h"
#include "libstats/platform/simd.h"
#include "libstats/platform/thread_pool.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace {

using stats::simd::ops::VectorOps;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Sizes below and above every tier's SIMD minimum (4 or 8) and its width, plus a long odd one.
const std::vector<std::size_t> kSizes = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 1027};

bool sameValue(double a, double b) {
    return (std::isnan(a) && std::isnan(b)) || std::memcmp(&a, &b, sizeof a) == 0;
}

// S1: vector_pow computed exp(y*log x) on AVX, AVX2, AVX-512 and NEON: NaN for a negative base,
// no special cases, and an answer that changed with the size (n < 8 took std::pow).
TEST(AuditRegressions, VectorPowMatchesStdPowAtEverySize) {
    const std::vector<double> bases = {-2.0, -0.5,  -0.0, 0.0,   0.5,  1.0, 2.0,
                                       3.0,  1e200, kInf, -kInf, kNaN, 1.7};
    const std::vector<double> exponents = {2.0, 0.0, -2.0, 0.5, 2.5, -1.0, 3.0, kInf, kNaN};
    for (const double y : exponents) {
        for (const std::size_t n : kSizes) {
            std::vector<double> x(n), r(n);
            for (std::size_t i = 0; i < n; ++i)
                x[i] = bases[i % bases.size()];
            VectorOps::vector_pow(x.data(), y, r.data(), n);
            for (std::size_t i = 0; i < n; ++i)
                EXPECT_TRUE(sameValue(r[i], std::pow(x[i], y)))
                    << "pow(" << x[i] << ", " << y << ") n=" << n << " i=" << i << ": " << r[i];
        }
    }
}

// S1 and S7: the elementwise form, including in place, where the old AVX fixup re-read the
// overwritten base (pow(1e200, -2) returned inf).
TEST(AuditRegressions, VectorPowElementwiseInPlace) {
    for (const std::size_t n : kSizes) {
        std::vector<double> b(n), e(n), expected(n);
        for (std::size_t i = 0; i < n; ++i) {
            b[i] = (i % 3 == 0) ? 1e200 : (i % 3 == 1 ? -2.0 : 0.0);
            e[i] = (i % 2 == 0) ? -2.0 : 3.0;
            expected[i] = std::pow(b[i], e[i]);
        }
        VectorOps::vector_pow_elementwise(b.data(), e.data(), b.data(), n);
        for (std::size_t i = 0; i < n; ++i)
            EXPECT_TRUE(sameValue(b[i], expected[i])) << "n=" << n << " i=" << i << ": " << b[i];
    }
}

// S2: NaN propagates (docs/PARALLEL_BATCH_PROCESSING_GUIDE.md). Before, n >= the SIMD minimum
// returned about -4606 and smaller n skipped the NaN.
TEST(AuditRegressions, LogSumExpArrayPropagatesNaNAtEverySize) {
    for (const std::size_t n : kSizes) {
        for (const std::size_t at : {std::size_t{0}, n / 2, n - 1}) {
            std::vector<double> v(n, -1.0);
            v[at] = kNaN;
            EXPECT_TRUE(std::isnan(stats::LogSpaceOps::logSumExpArray(v.data(), n)))
                << "n=" << n << " NaN at " << at;
        }
    }
}

// Ends the process if a nested parallel call deadlocks, so the suite fails instead of hanging.
class Watchdog {
   public:
    explicit Watchdog(int seconds) {
        thread_ = std::thread([this, seconds] {
            std::unique_lock<std::mutex> lk(m_);
            if (!cv_.wait_for(lk, std::chrono::seconds(seconds), [this] { return done_; })) {
                std::fprintf(stderr, "nested parallel call made no progress in %d s: deadlock\n",
                             seconds);
                std::fflush(stderr);
                std::_Exit(1);
            }
        });
    }
    ~Watchdog() {
        {
            std::lock_guard<std::mutex> lk(m_);
            done_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    Watchdog(const Watchdog&) = delete;
    Watchdog& operator=(const Watchdog&) = delete;

   private:
    std::mutex m_;
    std::condition_variable cv_;
    bool done_ = false;
    std::thread thread_;
};

// S3: a parallelFor whose body calls parallelFor blocked every worker on futures only other
// workers could run (Z: 617 tasks pending, no progress). Enough outer chunks to occupy every
// worker, each starting an inner call.
TEST(AuditRegressions, NestedParallelForCompletes) {
    Watchdog guard(120);
    const std::size_t workers = stats::ThreadPool::getOptimalThreadCount();
    const std::size_t outer = 64 * workers * 4096;
    std::atomic<std::size_t> inner_done{0};
    stats::ParallelUtils::parallelFor(
        0, outer,
        [&](std::size_t i) {
            if (i % 4096 == 0) {
                stats::ParallelUtils::parallelFor(
                    0, std::size_t{1} << 16, [](std::size_t) {}, 4096);
                inner_done.fetch_add(1, std::memory_order_relaxed);
            }
        },
        4096);
    EXPECT_EQ(inner_done.load(), outer / 4096);
}

// S3: a reduction run from a worker runs its chunks on that worker, in order, so it returns the
// same bits as the same call from outside the pool.
TEST(AuditRegressions, NestedParallelReduceHasTheSameBits) {
    Watchdog guard(120);
    const auto term = [](std::size_t j) { return 1.0 / static_cast<double>(j + 1); };
    const auto add = [](double a, double b) { return a + b; };
    const std::size_t n = std::size_t{1} << 18;
    const double outside =
        stats::ParallelUtils::parallelReduce(std::size_t{0}, n, 0.0, term, add, 256);

    const std::size_t workers = stats::ThreadPool::getOptimalThreadCount();
    std::vector<double> inside(4 * workers, 0.0);
    stats::ParallelUtils::parallelFor(
        0, inside.size() * 4096,
        [&](std::size_t i) {
            if (i % 4096 == 0)
                inside[i / 4096] =
                    stats::ParallelUtils::parallelReduce(std::size_t{0}, n, 0.0, term, add, 256);
        },
        4096);
    for (std::size_t k = 0; k < inside.size(); ++k)
        EXPECT_TRUE(sameValue(inside[k], outside)) << "k=" << k;
}

// The build turns FP contraction off (CMakeLists.txt), so an unspelled a*b + c rounds twice: with
// p = fl(x*x), x*x - p is exactly 0, and 2^-60 where the compiler fused it. Checked in this file
// and inside the library, whose dot_product tail is a plain sum += a*b. It can fail only where the
// target has FMA: AArch64, clang-cl with /arch:AVX2 or above, CI's fma-contraction leg.
TEST(AuditRegressions, UnspelledMultiplyAddIsNotFused) {
    volatile double input = 1.0 + 0x1p-30;
    volatile double stored = input * input;
    const double p = stored;
    // Read again: GCC does not fuse a product that it also uses elsewhere.
    const double x = input;
    const double y = input;
    EXPECT_EQ(x * y - p, 0.0) << "tests compile with FP contraction on";

    const double a[2] = {-p, x};
    const double b[2] = {1.0, x};
    EXPECT_EQ(VectorOps::dot_product(a, b, 2), 0.0) << "libstats compiled with FP contraction on";
}

}  // namespace
