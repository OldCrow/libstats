#define LIBSTATS_ENABLE_GTEST_INTEGRATION
#ifdef _MSC_VER
    #pragma warning(push)
    #pragma warning(disable : 4996)
#endif

#include "include/enhanced_test_suite.h"
#include "include/tests.h"
#include "libstats/distributions/weibull.h"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <span>
#include <vector>

using namespace std;
using namespace stats;

namespace stats {

class WeibullEnhancedTest : public ::testing::Test {
   protected:
    void SetUp() override {
        auto r = stats::WeibullDistribution::create(2.0, 1.0);
        ASSERT_TRUE(r.isOk());
        w21_ = std::move(r).unwrap();  // Weibull(k=2, λ=1)
    }
    WeibullDistribution w21_;
};

// Weibull(1,1) = Exponential(rate=1): PDF(1) = exp(-1)
TEST_F(WeibullEnhancedTest, ExponentialSpecialCase) {
    auto w11 = WeibullDistribution::create(1.0, 1.0).unwrap();
    EXPECT_TRUE(w11.isExponential());
    EXPECT_NEAR(w11.getProbability(1.0), std::exp(-1.0), 1e-12);
    EXPECT_NEAR(w11.getCumulativeProbability(1.0), 1.0 - std::exp(-1.0), 1e-12);
    EXPECT_NEAR(w11.getMean(), 1.0, 1e-12);
    EXPECT_NEAR(w11.getVariance(), 1.0, 1e-12);
}

// Weibull(2,1): PDF(1) = 2*exp(-1), CDF(1) = 1-exp(-1)
TEST_F(WeibullEnhancedTest, KnownValues) {
    EXPECT_NEAR(w21_.getProbability(1.0), 2.0 * std::exp(-1.0), 1e-12);
    EXPECT_NEAR(w21_.getCumulativeProbability(1.0), 1.0 - std::exp(-1.0), 1e-12);
    EXPECT_FALSE(w21_.isExponential());
}

// CDF(λ) = 1 - 1/e for any (k, λ)
TEST_F(WeibullEnhancedTest, CDFAtScale) {
    for (double k : {0.5, 1.0, 2.0, 3.0, 5.0}) {
        for (double lam : {0.5, 1.0, 2.0}) {
            auto d = WeibullDistribution::create(k, lam).unwrap();
            EXPECT_NEAR(d.getCumulativeProbability(lam), 1.0 - std::exp(-1.0), 1e-12)
                << "CDF(λ) != 1-1/e for k=" << k << " λ=" << lam;
        }
    }
}

// Mean = λ·Γ(1+1/k); Variance = λ²·(Γ(1+2/k) - Γ(1+1/k)²)
TEST_F(WeibullEnhancedTest, MomentFormulas) {
    const double g1 = std::exp(std::lgamma(1.5));  // Γ(1+1/2) = Γ(1.5) = √π/2
    const double g2 = std::exp(std::lgamma(2.0));  // Γ(1+2/2) = Γ(2) = 1
    EXPECT_NEAR(w21_.getMean(), g1, 1e-12);
    EXPECT_NEAR(w21_.getVariance(), g2 - g1 * g1, 1e-12);
}

// log(PDF) == LogPDF
TEST_F(WeibullEnhancedTest, LogPDFConsistency) {
    for (double x : {0.1, 0.5, 1.0, 2.0, 5.0}) {
        const double pdf = w21_.getProbability(x);
        const double lpdf = w21_.getLogProbability(x);
        EXPECT_NEAR(std::log(pdf), lpdf, 1e-10) << "at x=" << x;
    }
}

// Out-of-support
TEST_F(WeibullEnhancedTest, OutOfSupport) {
    EXPECT_EQ(w21_.getProbability(-1.0), 0.0);
    EXPECT_EQ(w21_.getCumulativeProbability(-1.0), 0.0);
    EXPECT_EQ(w21_.getCumulativeProbability(0.0), 0.0);
    EXPECT_EQ(w21_.getLogProbability(-1.0), -std::numeric_limits<double>::infinity());
}

// Quantile round-trip
TEST_F(WeibullEnhancedTest, QuantileRoundTrip) {
    for (double p : {0.0, 0.1, 0.25, 0.5, 0.75, 0.9}) {
        const double q = w21_.getQuantile(p);
        EXPECT_GE(q, 0.0);
        EXPECT_NEAR(w21_.getCumulativeProbability(q), p, 1e-10) << "at p=" << p;
    }
}

// Batch matches scalar
TEST_F(WeibullEnhancedTest, BatchMatchesScalar) {
    const size_t N = 200;
    vector<double> xs(N), pdf_b(N), lpdf_b(N), cdf_b(N);
    for (size_t i = 0; i < N; ++i)
        xs[i] = 0.05 + 0.05 * static_cast<double>(i + 1);
    w21_.getProbability(span<const double>(xs), span<double>(pdf_b));
    w21_.getLogProbability(span<const double>(xs), span<double>(lpdf_b));
    w21_.getCumulativeProbability(span<const double>(xs), span<double>(cdf_b));
    for (size_t i = 0; i < N; ++i) {
        EXPECT_NEAR(pdf_b[i], w21_.getProbability(xs[i]), 1e-12) << "PDF i=" << i;
        EXPECT_NEAR(lpdf_b[i], w21_.getLogProbability(xs[i]), 1e-12) << "LogPDF i=" << i;
        EXPECT_NEAR(cdf_b[i], w21_.getCumulativeProbability(xs[i]), 1e-12) << "CDF i=" << i;
    }
}

// VECTORIZED matches SCALAR
TEST_F(WeibullEnhancedTest, VectorizedMatchesScalar) {
    const size_t N = 1024;
    vector<double> xs(N), out_vec(N), out_scl(N);
    for (size_t i = 0; i < N; ++i)
        xs[i] = 0.01 + 0.01 * static_cast<double>(i + 1);

    detail::PerformanceHint hint_vec, hint_scl;
    hint_vec.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
    hint_scl.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_SCALAR;
    w21_.getLogProbability(span<const double>(xs), span<double>(out_vec), hint_vec);
    w21_.getLogProbability(span<const double>(xs), span<double>(out_scl), hint_scl);

    for (size_t i = 0; i < N; ++i)
        EXPECT_NEAR(out_vec[i], out_scl[i], 1e-10) << "LogPDF SIMD mismatch at i=" << i;

    w21_.getCumulativeProbability(span<const double>(xs), span<double>(out_vec), hint_vec);
    w21_.getCumulativeProbability(span<const double>(xs), span<double>(out_scl), hint_scl);
    for (size_t i = 0; i < N; ++i)
        EXPECT_NEAR(out_vec[i], out_scl[i], 1e-10) << "CDF SIMD mismatch at i=" << i;
}

// MLE from samples
TEST_F(WeibullEnhancedTest, MLEFit) {
    mt19937 rng(42);
    auto source = WeibullDistribution::create(2.5, 3.0).unwrap();
    const auto data = source.sample(rng, 500);
    auto fitted = WeibullDistribution::create(1.0, 1.0).unwrap();
    fitted.fit(data);
    EXPECT_NEAR(fitted.getShape(), 2.5, 0.5) << "Fitted shape should be near 2.5";
    EXPECT_NEAR(fitted.getScale(), 3.0, 1.0) << "Fitted scale should be near 3.0";
}

// Setter propagates
TEST_F(WeibullEnhancedTest, SetterPropagates) {
    auto d = WeibullDistribution::create(1.0, 1.0).unwrap();
    EXPECT_TRUE(d.isExponential());
    d.setShape(2.0);
    EXPECT_FALSE(d.isExponential());
    d.setParameters(1.0, 1.0);
    EXPECT_TRUE(d.isExponential());
}

// Invalid parameters rejected
TEST_F(WeibullEnhancedTest, InvalidParameters) {
    EXPECT_TRUE(WeibullDistribution::create(0.0, 1.0).isError());
    EXPECT_TRUE(WeibullDistribution::create(-1.0, 1.0).isError());
    EXPECT_TRUE(WeibullDistribution::create(1.0, 0.0).isError());
    EXPECT_TRUE(
        WeibullDistribution::create(std::numeric_limits<double>::quiet_NaN(), 1.0).isError());

    auto d = WeibullDistribution::create(2.0, 1.0).unwrap();
    EXPECT_TRUE(d.trySetShape(-1.0).isError());
    EXPECT_TRUE(d.trySetScale(0.0).isError());
    EXPECT_DOUBLE_EQ(d.getShape(), 2.0);
    EXPECT_DOUBLE_EQ(d.getScale(), 1.0);
}

// Speedup: VECTORIZED LogPDF must be measurably faster (labelled timing)
// ─── Large-batch VECTORIZED vs SCALAR (correctness; runs in CI) ──────────────
// Same inputs and tolerance as the VectorizedSpeedup timing case, which is excluded from
// the correctness run.

TEST_F(WeibullEnhancedTest, VectorizedMatchesScalarLarge) {
    const size_t N = 50000;
    vector<double> xs(N), out_vec(N), out_scl(N);
    for (size_t i = 0; i < N; ++i)
        xs[i] = 0.01 + 0.001 * static_cast<double>(i + 1);

    detail::PerformanceHint hint_vec, hint_scl;
    hint_vec.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
    hint_scl.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_SCALAR;

    w21_.getLogProbability(span<const double>(xs), span<double>(out_vec), hint_vec);
    w21_.getLogProbability(span<const double>(xs), span<double>(out_scl), hint_scl);
    for (size_t i = 0; i < N; ++i)
        ASSERT_NEAR(out_vec[i], out_scl[i], 1e-10) << "mismatch at i=" << i;
}

TEST_F(WeibullEnhancedTest, VectorizedSpeedup) {
    const size_t N = 50000;
    vector<double> xs(N);
    for (size_t i = 0; i < N; ++i)
        xs[i] = 0.01 + 0.001 * static_cast<double>(i + 1);
    vector<double> out(N), scl(N);
    detail::PerformanceHint vec_hint, scl_hint;
    vec_hint.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
    scl_hint.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_SCALAR;

    // Minimum over interleaved rounds: steady-state costs, same machine state (#129).
    constexpr int kTimingRepetitions = 15;
    using stats::tests::validators::interleavedMinElapsedMicros;
    const auto run_vectorized = [&] {
        w21_.getLogProbability(span<const double>(xs), span<double>(out), vec_hint);
    };
    const auto run_scalar = [&] {
        w21_.getLogProbability(span<const double>(xs), span<double>(scl), scl_hint);
    };
    const auto [vec_us, scl_us] =
        interleavedMinElapsedMicros(kTimingRepetitions, run_vectorized, run_scalar);
    const double speedup = scl_us / vec_us;
    std::cout << "Weibull LogPDF VECTORIZED speedup: " << speedup << "x "
              << "(VECTORIZED " << vec_us << "μs, SCALAR " << scl_us << "μs)\n";

    for (size_t i = 0; i < N; ++i)
        ASSERT_NEAR(out[i], scl[i], 1e-10) << "mismatch at i=" << i;
    EXPECT_GT(speedup, 1.5) << "VECTORIZED should be at least 1.5x faster";
}

// log(x/λ) was log x − log λ, whose rounding the shape multiplies: 2.5e-10 relative error in the
// CDF at k = λ = 1e5. References: mpmath at 50 digits.
TEST_F(WeibullEnhancedTest, LargeShapeKeepsItsDigitsAtAnyScale) {
    struct Case {
        double k, lambda, x, cdf, log_pdf;
    };
    const Case cases[] = {
        {1000.0, 97.0, 96.8545, 0.199788354032042743, 0.610540271494475108},
        {1000.0, 97.0, 97.0388, 0.775011364794818988, 1.24085901353171405},
        {100000.0, 100000.0, 99998.5, 0.199987278786006699, -1.72312389992314606},
        {100000.0, 100000.0, 100000.4, 0.775037937965943478, -1.09182830417217599},
        {100000.0, 1e-09, 9.99985e-10, 0.199987278785555438, 30.5130674019915295},
        {3.0, 1e-09, 5e-10, 0.117503097415404597, 20.3105837644946302},
        {3.0, 1e-09, 1.1333333333333333e-09, 0.766763823023122862, 20.6165007078188292},
        {20.0, 2.5, 2.55, 0.773712145112645673, 0.96974406432889688},
        {20.0, 2.5, 1.0, 1.09951162173137092e-8, -15.3300823749242266},  // x < λ/2
    };
    for (const Case& c : cases) {
        const auto d = WeibullDistribution::create(c.k, c.lambda).unwrap();
        const std::vector<double> x(33, c.x);  // the batch path, and its last partial vector
        std::vector<double> cdf(x.size()), log_pdf(x.size()), pdf(x.size());
        d.getCumulativeProbability(span<const double>(x), span<double>(cdf));
        d.getLogProbability(span<const double>(x), span<double>(log_pdf));
        d.getProbability(span<const double>(x), span<double>(pdf));
        const auto check = [&](double f, double lf, double p, const char* path) {
            EXPECT_NEAR(f, c.cdf, 5e-15 * c.cdf) << path << " k " << c.k << " x " << c.x;
            EXPECT_NEAR(lf, c.log_pdf, 5e-15 * (1.0 + std::abs(c.log_pdf))) << path << " k " << c.k;
            EXPECT_NEAR(p, std::exp(c.log_pdf), 1e-13 * std::exp(c.log_pdf)) << path;
        };
        check(d.getCumulativeProbability(c.x), d.getLogProbability(c.x), d.getProbability(c.x),
              "scalar");
        check(cdf.front(), log_pdf.front(), pdf.front(), "batch");
        check(cdf.back(), log_pdf.back(), pdf.back(), "batch tail");
        EXPECT_NEAR(d.getSurvival(c.x), 1.0 - c.cdf, 5e-15);
    }
}

// x/λ outside double's range, in the scalar and batch forms.
TEST_F(WeibullEnhancedTest, RatioToTheScaleOutsideTheDoubleRange) {
    for (const auto& [lambda, x] : {std::pair{1e-200, 1e200}, std::pair{1e200, 1e-200}}) {
        const auto d = WeibullDistribution::create(0.001, lambda).unwrap();
        const double power = std::exp(0.001 * (std::log(x) - std::log(lambda)));
        const double want = -std::expm1(-power);
        EXPECT_NEAR(d.getCumulativeProbability(x), want, 1e-14 * want);
        const std::vector<double> xs(33, x);
        std::vector<double> out(xs.size());
        d.getCumulativeProbability(span<const double>(xs), span<double>(out));
        EXPECT_NEAR(out.front(), want, 1e-14 * want);
        EXPECT_NEAR(out.back(), want, 1e-14 * want);
    }
}

}  // namespace stats

//==============================================================================
// DistTraits specialization for stats::WeibullDistribution
//==============================================================================
template <>
struct stats::tests::DistTraits<stats::WeibullDistribution> : stats::tests::DistTraitsDefaults {
    static stats::WeibullDistribution make() {
        return stats::WeibullDistribution::create(2.0, 1.0).unwrap();
    }
    static std::vector<double> domain() { return {0.5, 1.0, 1.5, 2.0, 3.0}; }
    static double batch_lo() { return 0.1; }
    static double batch_hi() { return 5.0; }
    static std::vector<std::function<bool()>> invalid_creators() {
        return {
            [] { return stats::WeibullDistribution::create(-1.0, 1.0).isError(); },
            [] { return stats::WeibullDistribution::create(1.0, 0.0).isError(); },
        };
    }
};

INSTANTIATE_TYPED_TEST_SUITE_P(Weibull, DistributionEnhancedTest,
                               ::testing::Types<stats::WeibullDistribution>);
