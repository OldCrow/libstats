#define LIBSTATS_ENABLE_GTEST_INTEGRATION
#ifdef _MSC_VER
    #pragma warning(push)
    #pragma warning(disable : 4996)
#endif

#include "include/enhanced_test_suite.h"
#include "include/tests.h"
#include "libstats/distributions/pareto.h"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <span>
#include <vector>

using namespace std;
using namespace stats;

namespace stats {

class ParetoEnhancedTest : public ::testing::Test {
   protected:
    void SetUp() override {
        auto r = stats::ParetoDistribution::create(1.0, 2.0);
        ASSERT_TRUE(r.isOk());
        p12_ = std::move(r).unwrap();
    }
    ParetoDistribution p12_;  // Pareto(scale=1, alpha=2)
};

// PDF(2; 1, 2) = 2*1^2/2^3 = 2/8 = 0.25
TEST_F(ParetoEnhancedTest, KnownPDFValue) {
    EXPECT_NEAR(p12_.getProbability(2.0), 0.25, 1e-12);
}

// CDF(2; 1, 2) = 1 - (1/2)^2 = 0.75
TEST_F(ParetoEnhancedTest, KnownCDFValue) {
    EXPECT_NEAR(p12_.getCumulativeProbability(2.0), 0.75, 1e-12);
}

// CDF(scale) must equal 0 for any Pareto
TEST_F(ParetoEnhancedTest, CDFAtScale) {
    for (double sc : {0.5, 1.0, 2.0, 5.0}) {
        for (double al : {1.0, 2.0, 3.5}) {
            auto d = ParetoDistribution::create(sc, al).unwrap();
            EXPECT_EQ(d.getCumulativeProbability(sc), 0.0)
                << "CDF(scale) != 0 for scale=" << sc << " alpha=" << al;
        }
    }
}

// Mean formula: α·x_m/(α−1) for α > 1
TEST_F(ParetoEnhancedTest, MeanFormula) {
    // α=3, x_m=2: mean = 3*2/(3-1) = 3
    auto d = ParetoDistribution::create(2.0, 3.0).unwrap();
    EXPECT_NEAR(d.getMean(), 3.0, 1e-12);
    EXPECT_TRUE(d.hasFiniteMean());

    // α ≤ 1: infinite mean
    auto d2 = ParetoDistribution::create(1.0, 0.5).unwrap();
    EXPECT_TRUE(std::isinf(d2.getMean()));
    EXPECT_FALSE(d2.hasFiniteMean());
}

// Variance formula: x_m²·α/((α−1)²·(α−2)) for α > 2
TEST_F(ParetoEnhancedTest, VarianceFormula) {
    // α=3, x_m=1: variance = 1*3/(4*1) = 0.75
    auto d = ParetoDistribution::create(1.0, 3.0).unwrap();
    EXPECT_NEAR(d.getVariance(), 0.75, 1e-12);
    EXPECT_TRUE(d.hasFiniteVariance());

    // α ≤ 2: infinite variance
    EXPECT_TRUE(std::isinf(p12_.getVariance()));
    EXPECT_FALSE(p12_.hasFiniteVariance());
}

// log(PDF(x)) == LogPDF(x) for in-support values
TEST_F(ParetoEnhancedTest, LogPDFConsistency) {
    for (double x : {1.0, 1.5, 2.0, 5.0, 10.0, 100.0}) {
        const double pdf = p12_.getProbability(x);
        const double lpdf = p12_.getLogProbability(x);
        EXPECT_NEAR(std::log(pdf), lpdf, 1e-10) << "at x=" << x;
    }
}

// Out-of-support: PDF=0, CDF=0, LogPDF=-inf for x < scale
TEST_F(ParetoEnhancedTest, OutOfSupport) {
    EXPECT_EQ(p12_.getProbability(0.0), 0.0);
    EXPECT_EQ(p12_.getProbability(0.9), 0.0);
    EXPECT_EQ(p12_.getCumulativeProbability(0.0), 0.0);
    EXPECT_EQ(p12_.getCumulativeProbability(0.5), 0.0);
    EXPECT_EQ(p12_.getLogProbability(0.5), -std::numeric_limits<double>::infinity());
}

// Quantile round-trip: CDF(quantile(p)) = p
TEST_F(ParetoEnhancedTest, QuantileRoundTrip) {
    for (double p : {0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99}) {
        const double q = p12_.getQuantile(p);
        EXPECT_GE(q, 1.0) << "quantile below scale at p=" << p;
        EXPECT_NEAR(p12_.getCumulativeProbability(q), p, 1e-10) << "at p=" << p;
    }
}

// Median formula: x_m * 2^(1/α)
TEST_F(ParetoEnhancedTest, MedianFormula) {
    // Pareto(1, 2): median = 1*2^0.5 ≈ 1.4142
    EXPECT_NEAR(p12_.getMedian(), std::sqrt(2.0), 1e-12);
    // Pareto(2, 4): median = 2*2^(1/4) ≈ 2.3784
    auto d = ParetoDistribution::create(2.0, 4.0).unwrap();
    EXPECT_NEAR(d.getMedian(), 2.0 * std::pow(2.0, 0.25), 1e-12);
}

// Mode always equals scale
TEST_F(ParetoEnhancedTest, ModeEqualsScale) {
    for (double sc : {0.5, 1.0, 2.0, 5.0}) {
        auto d = ParetoDistribution::create(sc, 2.0).unwrap();
        EXPECT_DOUBLE_EQ(d.getMode(), sc);
    }
}

// Batch path matches scalar
TEST_F(ParetoEnhancedTest, BatchMatchesScalar) {
    const size_t N = 200;
    vector<double> xs(N), pdf_b(N), lpdf_b(N), cdf_b(N);
    for (size_t i = 0; i < N; ++i) {
        xs[i] = 1.0 + 0.1 * static_cast<double>(i + 1);
    }
    p12_.getProbability(span<const double>(xs), span<double>(pdf_b));
    p12_.getLogProbability(span<const double>(xs), span<double>(lpdf_b));
    p12_.getCumulativeProbability(span<const double>(xs), span<double>(cdf_b));

    for (size_t i = 0; i < N; ++i) {
        EXPECT_NEAR(pdf_b[i], p12_.getProbability(xs[i]), 1e-12) << "PDF i=" << i;
        EXPECT_NEAR(lpdf_b[i], p12_.getLogProbability(xs[i]), 1e-12) << "LogPDF i=" << i;
        EXPECT_NEAR(cdf_b[i], p12_.getCumulativeProbability(xs[i]), 1e-12) << "CDF i=" << i;
    }
}

// VECTORIZED matches SCALAR for the LogPDF and the CDF
TEST_F(ParetoEnhancedTest, VectorizedMatchesScalar) {
    const size_t N = 1024;
    vector<double> xs(N), out_vec(N), out_scl(N);
    for (size_t i = 0; i < N; ++i)
        xs[i] = 1.0 + 0.05 * static_cast<double>(i + 1);

    detail::PerformanceHint hint_vec, hint_scl;
    hint_vec.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
    hint_scl.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_SCALAR;
    p12_.getLogProbability(span<const double>(xs), span<double>(out_vec), hint_vec);
    p12_.getLogProbability(span<const double>(xs), span<double>(out_scl), hint_scl);
    for (size_t i = 0; i < N; ++i) {
        EXPECT_NEAR(out_vec[i], out_scl[i], 1e-12) << "LogPDF SIMD mismatch at i=" << i;
    }
    p12_.getCumulativeProbability(span<const double>(xs), span<double>(out_vec), hint_vec);
    p12_.getCumulativeProbability(span<const double>(xs), span<double>(out_scl), hint_scl);
    for (size_t i = 0; i < N; ++i) {
        EXPECT_NEAR(out_vec[i], out_scl[i], 1e-14) << "CDF SIMD mismatch at i=" << i;
    }
}

// MLE fit from Pareto(x_m, α) samples
TEST_F(ParetoEnhancedTest, MLEFit) {
    mt19937 rng(42);
    auto source = ParetoDistribution::create(2.0, 3.0).unwrap();
    const auto data = source.sample(rng, 500);

    auto fitted = ParetoDistribution::create(1.0, 1.0).unwrap();
    fitted.fit(data);

    // scale_hat = min(data) ≈ 2.0 (exact for large n)
    EXPECT_NEAR(fitted.getScale(), 2.0, 0.1) << "Fitted scale should be near 2";
    EXPECT_NEAR(fitted.getAlpha(), 3.0, 1.0) << "Fitted alpha should be near 3";
}

// Setter propagates to cache (hasFiniteMean/Variance update correctly)
TEST_F(ParetoEnhancedTest, SetterPropagates) {
    auto d = ParetoDistribution::create(1.0, 2.0).unwrap();
    EXPECT_FALSE(d.hasFiniteVariance());
    d.setAlpha(3.0);
    EXPECT_TRUE(d.hasFiniteVariance());
    EXPECT_NEAR(d.getMean(), 1.5, 1e-12);
    d.setParameters(1.0, 2.0);
    EXPECT_FALSE(d.hasFiniteVariance());
}

// Invalid parameters rejected
TEST_F(ParetoEnhancedTest, InvalidParameters) {
    EXPECT_TRUE(ParetoDistribution::create(-1.0, 1.0).isError());
    EXPECT_TRUE(ParetoDistribution::create(0.0, 1.0).isError());
    EXPECT_TRUE(ParetoDistribution::create(1.0, -1.0).isError());
    EXPECT_TRUE(ParetoDistribution::create(1.0, 0.0).isError());
    EXPECT_TRUE(
        ParetoDistribution::create(std::numeric_limits<double>::quiet_NaN(), 1.0).isError());

    auto d = ParetoDistribution::create(1.0, 2.0).unwrap();
    EXPECT_TRUE(d.trySetAlpha(-1.0).isError());
    EXPECT_TRUE(d.trySetScale(0.0).isError());
    EXPECT_DOUBLE_EQ(d.getScale(), 1.0);
    EXPECT_DOUBLE_EQ(d.getAlpha(), 2.0);
}

// Speedup: VECTORIZED LogPDF must be measurably faster on a large batch
// (labelled timing — only run with ctest -j1)
// ─── Large-batch VECTORIZED vs SCALAR (correctness; runs in CI) ──────────────
// Same inputs and tolerance as the VectorizedSpeedup timing case, which is excluded from
// the correctness run.

TEST_F(ParetoEnhancedTest, VectorizedMatchesScalarLarge) {
    const size_t N = 50000;
    vector<double> xs(N), out_vec(N), out_scl(N);
    for (size_t i = 0; i < N; ++i)
        xs[i] = 1.0 + 0.001 * static_cast<double>(i + 1);

    detail::PerformanceHint hint_vec, hint_scl;
    hint_vec.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
    hint_scl.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_SCALAR;

    p12_.getLogProbability(span<const double>(xs), span<double>(out_vec), hint_vec);
    p12_.getLogProbability(span<const double>(xs), span<double>(out_scl), hint_scl);
    for (size_t i = 0; i < N; ++i)
        ASSERT_NEAR(out_vec[i], out_scl[i], 1e-10) << "mismatch at i=" << i;
}

TEST_F(ParetoEnhancedTest, VectorizedSpeedup) {
    const size_t N = 50000;
    vector<double> xs(N);
    for (size_t i = 0; i < N; ++i)
        xs[i] = 1.0 + 0.001 * static_cast<double>(i + 1);
    vector<double> out(N), scl(N);
    detail::PerformanceHint vec_hint, scl_hint;
    vec_hint.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
    scl_hint.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_SCALAR;

    // Minimum over interleaved rounds: steady-state costs, same machine state (#129).
    constexpr int kTimingRepetitions = 15;
    using stats::tests::validators::interleavedMinElapsedMicros;
    const auto run_vectorized = [&] {
        p12_.getLogProbability(span<const double>(xs), span<double>(out), vec_hint);
    };
    const auto run_scalar = [&] {
        p12_.getLogProbability(span<const double>(xs), span<double>(scl), scl_hint);
    };
    const auto [vec_us, scl_us] =
        interleavedMinElapsedMicros(kTimingRepetitions, run_vectorized, run_scalar);
    const double speedup = scl_us / vec_us;

    std::cout << "Pareto LogPDF VECTORIZED speedup: " << speedup << "x "
              << "(VECTORIZED " << vec_us << "μs, SCALAR " << scl_us << "μs)\n";

    for (size_t i = 0; i < N; ++i) {
        ASSERT_NEAR(out[i], scl[i], 1e-10) << "mismatch at i=" << i;
    }
    EXPECT_GT(speedup, 1.5) << "VECTORIZED should be at least 1.5x faster than SCALAR";
}

// The density subtracted (α + 1)·log x from α·log s: 6e-11 relative error at α = s = 1e5.
// References: mpmath at 50 digits.
TEST_F(ParetoEnhancedTest, LargeShapeDensityKeepsItsDigitsAtAnyScale) {
    struct Case {
        double scale, alpha, x, log_pdf;
    };
    const Case cases[] = {
        {100000.0, 100000.0, 100000.4, -0.400003199988312547},
        {100000.0, 100000.0, 100003.0, -2.99998500044998875},
        {97.0, 1000.0, 97.0388, 1.93272435913054516},
        {97.0, 1000.0, 97.29099999999998, -0.665460188299344098},
        {1e-09, 3.0, 1.1333333333333333e-09, 21.3212255537984969},
        {1e-09, 3.0, 2e-09, 19.0492894033747395},
    };
    for (const Case& c : cases) {
        const auto d = ParetoDistribution::create(c.scale, c.alpha).unwrap();
        const std::vector<double> x(33, c.x);
        std::vector<double> log_pdf(x.size()), pdf(x.size());
        d.getLogProbability(span<const double>(x), span<double>(log_pdf));
        d.getProbability(span<const double>(x), span<double>(pdf));
        const double tol = 5e-15 * (1.0 + std::abs(c.log_pdf));
        const double want = std::exp(c.log_pdf);
        EXPECT_NEAR(d.getLogProbability(c.x), c.log_pdf, tol) << c.alpha << " at " << c.x;
        EXPECT_NEAR(log_pdf.front(), c.log_pdf, tol) << c.alpha << " at " << c.x;
        EXPECT_NEAR(log_pdf.back(), c.log_pdf, tol) << c.alpha << " at " << c.x;
        EXPECT_NEAR(d.getProbability(c.x), want, 1e-13 * want);
        EXPECT_NEAR(pdf.front(), want, 1e-13 * want);
        EXPECT_NEAR(pdf.back(), want, 1e-13 * want);
    }
}

// Both were +∞: α·s, s² and (α − 1)²·(α − 2) left double's range before the result did.
TEST_F(ParetoEnhancedTest, MomentsStayFiniteWhereTheyAre) {
    EXPECT_NEAR(ParetoDistribution::create(1e300, 1e12).unwrap().getMean() / 1e300, 1.0, 1e-11);
    EXPECT_NEAR(ParetoDistribution::create(1e160, 1e160).unwrap().getMean() / 1e160, 1.0, 1e-14);
    EXPECT_NEAR(ParetoDistribution::create(1e160, 1e12).unwrap().getVariance() / 1e296, 1.0, 1e-11);
    EXPECT_NEAR(ParetoDistribution::create(1e160, 1e100).unwrap().getVariance() / 1e120, 1.0,
                1e-13);
    EXPECT_NEAR(ParetoDistribution::create(2.0, 5.0).unwrap().getMean(), 2.5, 1e-15);
    EXPECT_NEAR(ParetoDistribution::create(2.0, 5.0).unwrap().getVariance(), 5.0 / 12.0, 1e-15);
}

}  // namespace stats

//==============================================================================
// DistTraits specialization for stats::ParetoDistribution
//==============================================================================
template <>
struct stats::tests::DistTraits<stats::ParetoDistribution> : stats::tests::DistTraitsDefaults {
    static stats::ParetoDistribution make() {
        return stats::ParetoDistribution::create(1.0, 2.0).unwrap();
    }
    static std::vector<double> domain() { return {1.0, 1.5, 2.0, 3.0, 5.0}; }
    static double batch_lo() { return 1.0; }
    static double batch_hi() { return 21.0; }
    static std::vector<std::function<bool()>> invalid_creators() {
        return {
            [] { return stats::ParetoDistribution::create(-1.0, 1.0).isError(); },
            [] { return stats::ParetoDistribution::create(1.0, 0.0).isError(); },
        };
    }
};

INSTANTIATE_TYPED_TEST_SUITE_P(Pareto, DistributionEnhancedTest,
                               ::testing::Types<stats::ParetoDistribution>);
