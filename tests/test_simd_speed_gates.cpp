// The dispatched vector kernels run at a SIMD tier's speed.
//
// The speedup gates of the test_*_enhanced programs time a batch against a loop of public scalar
// calls, each of which takes the distribution's lock. All of them pass with every kernel replaced
// by its scalar fallback (docs/TEST_TIMING_AUDIT.md). Here the baseline is a bare loop of the
// standard library's function, so a dispatch table stuck on the fallback reads about 1.
//
// exp and cos, because they gain most on every tier: on record exp at least 2.1x and cos at least
// 3.0x (docs/VALIDATION_HISTORY.md), against 1.3x for log. Labelled timing.

#include "include/validators.h"
#include "libstats/platform/simd.h"

#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <iostream>
#include <vector>

namespace {

using stats::simd::ops::VectorOps;

constexpr std::size_t kN = 4096;
constexpr int kRounds = 200;
constexpr double kMinSpeedup = 1.5;

template <class Scalar, class Kernel>
void expectFaster(const char* what, Scalar scalar, Kernel kernel) {
    if (!VectorOps::is_simd_available())
        GTEST_SKIP() << "no SIMD tier on this CPU or in this build";
    std::vector<double> x(kN), a(kN), b(kN);
    for (std::size_t i = 0; i < kN; ++i)  // scattered, so that no branch is predictable
        x[i] = -5.0 + 10.0 * static_cast<double>(i * 1597 % kN) / static_cast<double>(kN);
    const auto [loop, batch] = stats::tests::validators::interleavedMinElapsedMicros(
        kRounds,
        [&] {
            for (std::size_t i = 0; i < kN; ++i)
                a[i] = scalar(x[i]);
        },
        [&] { kernel(x.data(), b.data(), kN); });
    std::cout << "  " << what << " on " << VectorOps::get_active_simd_level() << ": "
              << loop / batch << "x (" << loop << " / " << batch << " us)\n";
    for (std::size_t i = 0; i < kN; ++i)
        ASSERT_NEAR(a[i], b[i], 1e-14 * std::fmax(1.0, std::fabs(a[i]))) << what << " " << x[i];
    EXPECT_GT(loop / batch, kMinSpeedup) << what;
}

}  // namespace

TEST(SimdSpeedGates, Exp) {
    expectFaster(
        "exp", [](double v) { return std::exp(v); },
        [](const double* x, double* y, std::size_t n) { VectorOps::vector_exp(x, y, n); });
}

TEST(SimdSpeedGates, Cos) {
    expectFaster(
        "cos", [](double v) { return std::cos(v); },
        [](const double* x, double* y, std::size_t n) { VectorOps::vector_cos(x, y, n); });
}
