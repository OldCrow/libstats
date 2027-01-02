// tests/test_batch_kernels.cpp
//
// The batch kernels (src/batch_kernels.inc) are one source compiled per tier. Every tier must give
// the bits of the scalar table, for every count (so every split between vectors and tail), with the
// support's edges, infinities and NaN at every position, in place as well as out of place. A
// wrapper with a wrong operation or a select with swapped arguments fails here.

#include "batch_kernels.h"
#include "libstats/platform/simd.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace stats::detail {
extern const BatchKernels kBatchKernelsFallback;
}

using stats::detail::batchKernels;
using stats::detail::BatchKernels;
using stats::detail::kAnywhere;
using stats::detail::kBatchKernelsFallback;
using stats::detail::SupportRange;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kDenorm = std::numeric_limits<double>::denorm_min();
constexpr std::size_t kMaxCount = 41;  // five AVX-512 vectors and a tail

[[nodiscard]] bool sameBits(double a, double b) {
    return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b) ||
           (std::isnan(a) && std::isnan(b));
}

// Ordinary values from [lo, hi) with an edge at each third place, so that edges meet every lane.
[[nodiscard]] std::vector<double> inputs(std::uint64_t seed, double lo, double hi,
                                         const std::vector<double>& edges) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> value(lo, hi);
    std::vector<double> x(8 * kMaxCount);
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = (i % 3 == 0 && !edges.empty()) ? edges[(i / 3) % edges.size()] : value(rng);
    return x;
}

const std::vector<double> kEdges = {0.0,  -0.0,  1.0,  2.0,     5.0,      -1.0,
                                    kInf, -kInf, kNaN, kDenorm, -kDenorm, 1e300};

// call(table, y, x, r, n) runs one kernel of a table; y is a second input.
template <class Call>
void expectScalarBits(const std::string& name, const std::vector<double>& x,
                      const std::vector<double>& y, const Call& call) {
    for (std::size_t n = 0; n <= kMaxCount; ++n) {
        for (std::size_t start = 0; start + n <= x.size(); start += 37) {
            std::array<double, kMaxCount + 1> want{};
            std::array<double, kMaxCount + 1> got{};
            want.fill(-7.0);
            got.fill(-7.0);
            call(kBatchKernelsFallback, y.data() + start, x.data() + start, want.data(), n);
            call(batchKernels(), y.data() + start, x.data() + start, got.data(), n);
            for (std::size_t i = 0; i <= n; ++i)  // one past the end: nothing is written there
                ASSERT_TRUE(sameBits(want[i], got[i]))
                    << name << " n=" << n << " i=" << i << " x=" << x[start + i] << " want "
                    << want[i] << " got " << got[i];
            // y may be the output array.
            std::copy_n(y.data() + start, n, got.data());
            call(batchKernels(), got.data(), x.data() + start, got.data(), n);
            for (std::size_t i = 0; i < n; ++i)
                ASSERT_TRUE(sameBits(want[i], got[i])) << name << " in place, n=" << n;
        }
    }
}

// affine and square_affine have a loop of their own for y == x. It must agree with the general one,
// which a copy of x selects.
TEST(BatchKernels, OneArrayTwice) {
    const auto x = inputs(7, -3.0, 6.0, kEdges);
    const auto copy = x;
    const SupportRange closed{0.0, 5.0, -kInf};
    const SupportRange positive{kDenorm, kInf, 0.0};
    for (const BatchKernels* k : {&kBatchKernelsFallback, &batchKernels()}) {
        for (const SupportRange& s : {closed, positive, kAnywhere}) {
            for (std::size_t n = 0; n <= kMaxCount; ++n) {
                for (const auto kernel : {k->affine, k->square_affine}) {
                    std::array<double, kMaxCount + 1> want{};
                    std::array<double, kMaxCount + 1> got{};
                    kernel(copy.data(), x.data(), want.data(), n, -1.7, 0.3, s);
                    kernel(x.data(), x.data(), got.data(), n, -1.7, 0.3, s);
                    for (std::size_t i = 0; i <= n; ++i)
                        ASSERT_TRUE(sameBits(want[i], got[i]))
                            << (kernel == k->affine ? "affine" : "square_affine") << " n=" << n
                            << " i=" << i << " x=" << x[i] << " want " << want[i] << " got "
                            << got[i];
                }
            }
        }
    }
}

TEST(BatchKernels, SupportEdges) {
    const auto x = inputs(1, -3.0, 6.0, kEdges);
    const auto y = inputs(2, -50.0, 50.0, {});
    const SupportRange closed{0.0, 5.0, -kInf};
    const SupportRange positive{kDenorm, kInf, 0.0};
    for (const SupportRange& s : {closed, positive, kAnywhere}) {
        // The kernels that read only x get it in both places, so the in-place run holds for them.
        expectScalarBits("constant", x, x,
                         [&](const BatchKernels& k, const double* a, const double*, double* r,
                             std::size_t n) { k.constant(a, r, n, 0.2, s); });
        expectScalarBits("settle", x, y,
                         [&](const BatchKernels& k, const double* a, const double* b, double* r,
                             std::size_t n) { k.settle(a, b, r, n, s); });
        expectScalarBits("settle_ends", x, y,
                         [&](const BatchKernels& k, const double* a, const double* b, double* r,
                             std::size_t n) { k.settle_ends(a, b, r, n, 3.0, kInf, s); });
        expectScalarBits("affine", x, y,
                         [&](const BatchKernels& k, const double* a, const double* b, double* r,
                             std::size_t n) { k.affine(a, b, r, n, -1.7, 0.3, s); });
        expectScalarBits("affine_checked", x, y,
                         [&](const BatchKernels& k, const double* a, const double* b, double* r,
                             std::size_t n) { k.affine_checked(a, b, r, n, -1.7, 0.3); });
        expectScalarBits("shift_scale", x, y,
                         [&](const BatchKernels& k, const double* a, const double* b, double* r,
                             std::size_t n) { k.shift_scale(a, b, r, n, 0.7, 1.3, s); });
        expectScalarBits("shift_divide", x, x,
                         [&](const BatchKernels& k, const double* a, const double*, double* r,
                             std::size_t n) { k.shift_divide(a, r, n, -0.7, 1.3, s); });
        expectScalarBits("square_affine", x, y,
                         [&](const BatchKernels& k, const double* a, const double* b, double* r,
                             std::size_t n) { k.square_affine(a, b, r, n, -0.5, 0.1, s); });
        expectScalarBits("scale_square", x, x,
                         [&](const BatchKernels& k, const double* a, const double*, double* r,
                             std::size_t n) { k.scale_square(a, r, n, -0.7, s); });
        expectScalarBits(
            "standard_square", x, x,
            [&](const BatchKernels& k, const double* a, const double*, double* r, std::size_t n) {
                k.standard_square(a, r, n, 0.4, 1.9, -0.5, -0.9, s);
            });
        expectScalarBits("log_plus_square", x, y,
                         [&](const BatchKernels& k, const double* a, const double* b, double* r,
                             std::size_t n) { k.log_plus_square(a, b, r, n, -0.5, 0.2, s); });
        expectScalarBits(
            "lognormal_log_density", x, y,
            [&](const BatchKernels& k, const double* a, const double* b, double* r, std::size_t n) {
                k.lognormal_log_density(a, b, r, n, -0.3, -0.5, -0.9, s);
            });
        expectScalarBits("gumbel_log_density", x, y,
                         [&](const BatchKernels& k, const double* a, const double* b, double* r,
                             std::size_t n) { k.gumbel_log_density(a, b, r, n, -0.6, s); });
        // Two arrays beside x: e is y shifted by one place, so the in-place run covers e only.
        const std::vector<double> lx = inputs(3, -5.0, 5.0, {});
        expectScalarBits(
            "weibull_log_density", x, y,
            [&](const BatchKernels& k, const double* a, const double* b, double* r, std::size_t n) {
                k.weibull_log_density(a, lx.data(), b, r, n, 0.4, 0.8, 9.0, s);
            });
    }
    expectScalarBits("linear_cdf", x, x,
                     [](const BatchKernels& k, const double* a, const double*, double* r,
                        std::size_t n) { k.linear_cdf(a, r, n, 0.0, 5.0, 0.0, 5.0, 1.0); });
    expectScalarBits("discrete_cdf", x, x,
                     [](const BatchKernels& k, const double* a, const double*, double* r,
                        std::size_t n) { k.discrete_cdf(a, r, n, -1.0, 5.0, 1.0 / 7.0, 1.0); });
    expectScalarBits("abs_affine", x, x,
                     [](const BatchKernels& k, const double* a, const double*, double* r,
                        std::size_t n) { k.abs_affine(a, r, n, -0.4, -1.1, -0.7); });
    expectScalarBits("shift_square_affine", x, x,
                     [](const BatchKernels& k, const double* a, const double*, double* r,
                        std::size_t n) { k.shift_square_affine(a, r, n, -0.4, -0.3, -0.9); });
    expectScalarBits("weighted_sum", x, y,
                     [](const BatchKernels& k, const double* a, const double* b, double* r,
                        std::size_t n) { k.weighted_sum(a, b, r, n, 1.5, -2.0, 0.3); });
    expectScalarBits("logistic_cdf", x, y,
                     [](const BatchKernels& k, const double* a, const double* b, double* r,
                        std::size_t n) { k.logistic_cdf(a, b, r, n); });
    expectScalarBits("log_linear", x, y,
                     [](const BatchKernels& k, const double* a, const double* b, double* r,
                        std::size_t n) { k.log_linear(a, b, r, n, 1.5, -0.2, -0.8); });
}

// The kernels that report elements they cannot serve must report the same batches as the scalar
// table, from any lane and from the tail.
TEST(BatchKernels, ReportsElementsOutOfRange) {
    const auto inside = inputs(4, 80.0, 120.0, {});
    const auto unit = inputs(5, 0.4, 0.6, {});
    const std::vector<double> culprits = {1e200, -1e200, kNaN, kInf, 0.001};
    for (std::size_t n = 1; n <= kMaxCount; ++n) {
        for (std::size_t bad = 0; bad <= n; ++bad) {  // bad == n: none
            for (const double culprit : culprits) {
                std::array<double, kMaxCount> x{};
                std::array<double, kMaxCount> u{};
                std::copy_n(inside.data(), n, x.data());
                std::copy_n(unit.data(), n, u.data());
                if (bad < n)
                    x[bad] = u[bad] = culprit;
                std::array<double, kMaxCount> want{};
                std::array<double, kMaxCount> got{};
                const auto expectSame = [&](const char* name, bool a, bool b, bool expected) {
                    ASSERT_EQ(a, expected) << name << " n=" << n << " bad=" << bad;
                    ASSERT_EQ(b, expected) << name << " n=" << n << " bad=" << bad;
                    for (std::size_t i = 0; i < n; ++i)
                        ASSERT_TRUE(sameBits(want[i], got[i])) << name << " n=" << n << " i=" << i;
                };
                const bool clean = bad == n;
                const bool a1 =
                    kBatchKernelsFallback.gamma_series(x.data(), want.data(), n, 100.0, 1.1);
                const bool b1 = batchKernels().gamma_series(x.data(), got.data(), n, 100.0, 1.1);
                expectSame("gamma_series", a1, b1, clean);
                const bool a2 = kBatchKernelsFallback.beta_series(u.data(), want.data(), n, 50.0,
                                                                  50.0, 0.5, 0.5);
                const bool b2 =
                    batchKernels().beta_series(u.data(), got.data(), n, 50.0, 50.0, 0.5, 0.5);
                expectSame("beta_series", a2, b2, clean);
                kBatchKernelsFallback.beta_far(u.data(), x.data(), u.data(), want.data(), n, 3.0,
                                               7.0, 0.3, 0.7);
                batchKernels().beta_far(u.data(), x.data(), u.data(), got.data(), n, 3.0, 7.0, 0.3,
                                        0.7);
                expectSame("beta_far", true, true, true);
                const bool a3 =
                    kBatchKernelsFallback.cauchy_density(x.data(), want.data(), n, 100.0, 0.3, 0.1);
                const bool b3 =
                    batchKernels().cauchy_density(x.data(), got.data(), n, 100.0, 0.3, 0.1);
                expectSame("cauchy_density", a3, b3, clean || culprit == 0.001);
                const bool a4 = kBatchKernelsFallback.affine_checked(u.data(), x.data(),
                                                                     want.data(), n, -1.7, 0.3);
                const bool b4 =
                    batchKernels().affine_checked(u.data(), x.data(), got.data(), n, -1.7, 0.3);
                expectSame("affine_checked", a4, b4, clean || culprit == 0.001);
            }
        }
    }
}

// log1p_finish and expm1_finish refuse a batch that holds 0, an infinity or NaN, from any lane.
TEST(BatchKernels, Log1pAndExpm1Finish) {
    const auto base = inputs(9, -0.9, 3.0, {});
    const std::vector<double> culprits = {0.0, -0.0, kInf, -kInf, kNaN, -1.0, -2.0, 0.5, -0.5};
    for (std::size_t n = 1; n <= kMaxCount; ++n) {
        for (std::size_t bad = 0; bad <= n; ++bad) {  // bad == n: none
            for (const double culprit : culprits) {
                std::array<double, kMaxCount> x{}, u{}, lu{}, e{}, want{}, got{};
                std::copy_n(base.data(), n, x.data());
                if (bad < n)
                    x[bad] = culprit;
                for (std::size_t i = 0; i < n; ++i) {
                    u[i] = 1.0 + x[i];
                    lu[i] = std::log(u[i]);
                    e[i] = std::exp(x[i]);
                }
                const bool finite = bad == n || (std::isfinite(culprit) && culprit != 0.0);
                const auto expectSame = [&](const char* name, bool a, bool b, bool expected) {
                    ASSERT_EQ(a, expected) << name << " n=" << n << " bad=" << bad;
                    ASSERT_EQ(b, expected) << name << " n=" << n << " bad=" << bad;
                    for (std::size_t i = 0; i < n; ++i)
                        ASSERT_TRUE(sameBits(want[i], got[i])) << name << " n=" << n << " i=" << i;
                };
                const bool a1 = kBatchKernelsFallback.log1p_finish(lu.data(), u.data(), x.data(),
                                                                   want.data(), n);
                const bool b1 =
                    batchKernels().log1p_finish(lu.data(), u.data(), x.data(), got.data(), n);
                expectSame("log1p_finish", a1, b1, finite && (bad == n || culprit > -1.0));
                const bool a2 =
                    kBatchKernelsFallback.expm1_finish(e.data(), x.data(), want.data(), n, 1.0);
                const bool b2 = batchKernels().expm1_finish(e.data(), x.data(), got.data(), n, 1.0);
                expectSame("expm1_finish", a2, b2, finite);
            }
        }
    }
}

// The reference is reciprocalArgumentCorrection (src/inverse_gamma.cpp), in both of its forms.
TEST(BatchKernels, AddReciprocalCorrection) {
    const auto add = batchKernels().add_reciprocal_correction;
    if (add == nullptr)
        GTEST_SKIP() << "this tier has no fused multiply-add";
    const auto x = inputs(10, 0.05, 40.0, {1e-300, 1e300, 1e308, 3e-308, 7.0});
    const auto y = inputs(11, -50.0, 5.0, {});
    std::vector<double> inv(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
        inv[i] = 1.0 / x[i];
    for (const double alpha : {2.5, 150.0}) {
        for (const double beta : {1.3, 1e10, 1e-10}) {
            for (std::size_t n = 0; n <= kMaxCount; ++n) {
                std::array<double, kMaxCount> got{};
                std::copy_n(y.data(), n, got.data());
                add(got.data(), inv.data(), x.data(), got.data(), n, alpha, beta);
                for (std::size_t i = 0; i < n; ++i) {
                    const double t = beta * inv[i];
                    double c = 0.0;
                    if (t >= std::numeric_limits<double>::min() && std::isfinite(t)) {
                        const double e = std::fma(-inv[i], x[i], 1.0);
                        c = alpha < 20.0
                                ? (alpha - 1.0) * e - std::fma(-t, x[i], beta) / x[i]
                                : e * (((alpha - t) - 1.0) + e * (0.5 * (alpha - 1.0) - t) -
                                       std::fma(beta, inv[i], -t));
                    }
                    ASSERT_TRUE(sameBits(y[i] + c, got[i]))
                        << "alpha=" << alpha << " beta=" << beta << " n=" << n << " x=" << x[i];
                }
            }
        }
    }
}

// The tests above pass with the scalar fallback in place of the tier's kernels: the bits are the
// same and only the speed is lost.
TEST(BatchKernels, TheActiveTierIsNotTheFallback) {
    if (!stats::simd::ops::VectorOps::is_simd_available())
        GTEST_SKIP() << "no SIMD tier on this CPU or in this build";
    EXPECT_NE(&batchKernels(), &kBatchKernelsFallback);
}

TEST(BatchKernels, StirlingFinish) {
    const auto x = inputs(6, 80.0, 120.0, {0.0, -1.0, kInf, kNaN, kDenorm, 1e308, 64.0});
    const auto series = inputs(7, -0.1, 0.0, {});
    std::vector<double> lx(x.size());  // the kernels' contract: log(x), so NaN where x is
    for (std::size_t i = 0; i < x.size(); ++i)
        lx[i] = std::log(x[i]);
    expectScalarBits("beta_finish", x, series,
                     [&](const BatchKernels& k, const double* s, const double* l, double* r,
                         std::size_t n) { k.beta_finish(s, l, lx.data(), r, n, 2.5); });

    const auto finish = batchKernels().gamma_finish;
    if (finish == nullptr)
        GTEST_SKIP() << "this tier has no fused multiply-add";
    const double alpha = 100.0, beta = 1.1, constant = 1.7;
    for (std::size_t n = 0; n <= kMaxCount; ++n) {
        std::array<double, kMaxCount> got{};
        finish(series.data(), lx.data(), x.data(), got.data(), n, alpha, beta, constant);
        for (std::size_t i = 0; i < n; ++i) {
            const double y = beta * x[i];
            double want = alpha * series[i] + constant - lx[i];
            if (y >= std::numeric_limits<double>::min() && std::isfinite(y)) {
                const double e = std::fma(beta, x[i], -y);
                if (e != 0.0) {
                    const double rel = e / y;
                    want = std::fma(rel, alpha - y, want - 0.5 * alpha * rel * rel);
                }
            }
            ASSERT_TRUE(sameBits(want, got[i])) << "gamma_finish n=" << n << " x=" << x[i];
        }
    }
}

}  // namespace
