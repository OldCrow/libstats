#define LIBSTATS_ENABLE_GTEST_INTEGRATION
#ifdef _MSC_VER
    #pragma warning(push)
    #pragma warning(disable : 4996)
#endif

#include "include/enhanced_test_suite.h"
#include "include/tests.h"
#include "libstats/distributions/chi_squared.h"
#include "libstats/distributions/gamma.h"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <span>
#include <vector>

using namespace std;
using namespace stats;

namespace stats {

//==============================================================================
// TEST FIXTURE
//==============================================================================

class ChiSquaredEnhancedTest : public ::testing::Test {
   protected:
    void SetUp() override {
        // ChiSquared(k=4): mean=4, variance=8, mode=2
        auto result = stats::ChiSquaredDistribution::create(4.0);
        ASSERT_TRUE(result.isOk());
        dist4_ = std::move(result).unwrap();
    }

    ChiSquaredDistribution dist4_;
};

//==============================================================================
// NUMERIC ACCURACY: chi-squared must match corresponding Gamma exactly
//==============================================================================

TEST_F(ChiSquaredEnhancedTest, DelegationMatchesGamma) {
    // ChiSquared(k) == Gamma(k/2, 0.5) by construction
    const double k = 4.0;
    auto gamma = GammaDistribution::create(k / 2.0, 0.5).unwrap();

    const std::vector<double> xs = {0.01, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 50.0};
    for (double x : xs) {
        EXPECT_NEAR(dist4_.getProbability(x), gamma.getProbability(x), 1e-14)
            << "PDF mismatch at x=" << x;
        EXPECT_NEAR(dist4_.getLogProbability(x), gamma.getLogProbability(x), 1e-12)
            << "LogPDF mismatch at x=" << x;
        EXPECT_NEAR(dist4_.getCumulativeProbability(x), gamma.getCumulativeProbability(x), 1e-12)
            << "CDF mismatch at x=" << x;
    }
}

//==============================================================================
// KNOWN REFERENCE VALUES (k=2: analytically tractable)
//==============================================================================

TEST_F(ChiSquaredEnhancedTest, KnownValuesK2) {
    // ChiSquared(k=2) is Exp(1/2): PDF(x) = 0.5*exp(-x/2) for x > 0
    // CDF(x) = 1 - exp(-x/2)
    auto chi2 = ChiSquaredDistribution::create(2.0).unwrap();

    EXPECT_NEAR(chi2.getMean(), 2.0, 1e-14);
    EXPECT_NEAR(chi2.getVariance(), 4.0, 1e-14);
    EXPECT_NEAR(chi2.getMode(), 0.0, 1e-14);  // max(k-2,0) = 0 for k=2

    const double x = 1.0;
    const double expected_pdf = 0.5 * std::exp(-0.5);
    EXPECT_NEAR(chi2.getProbability(x), expected_pdf, 1e-12);

    const double x2 = 2.0;
    const double expected_cdf = 1.0 - std::exp(-1.0);
    EXPECT_NEAR(chi2.getCumulativeProbability(x2), expected_cdf, 1e-10);

    // Quantile: CDF(q) = 1 - exp(-q/2) = p  =>  q = -2*ln(1-p)
    const double p = 0.95;
    const double expected_q = -2.0 * std::log(1.0 - p);
    EXPECT_NEAR(chi2.getQuantile(p), expected_q, 1e-6);
}

//==============================================================================
// MOMENT PROPERTIES
//==============================================================================

TEST_F(ChiSquaredEnhancedTest, MomentProperties) {
    const double k = 4.0;
    EXPECT_DOUBLE_EQ(dist4_.getMean(), k);
    EXPECT_DOUBLE_EQ(dist4_.getVariance(), 2.0 * k);
    EXPECT_NEAR(dist4_.getSkewness(), std::sqrt(8.0 / k), 1e-12);
    EXPECT_NEAR(dist4_.getKurtosis(), 12.0 / k, 1e-12);
    EXPECT_DOUBLE_EQ(dist4_.getMode(), std::max(k - 2.0, 0.0));
    EXPECT_EQ(dist4_.getNumParameters(), 1);
}

//==============================================================================
// SETTER INVALIDATES DELEGATION
//==============================================================================

TEST_F(ChiSquaredEnhancedTest, SetterPropagates) {
    // After setK, the internal gamma_ must reflect the new value immediately
    auto chi2 = ChiSquaredDistribution::create(2.0).unwrap();
    EXPECT_NEAR(chi2.getMean(), 2.0, 1e-14);

    chi2.setK(6.0);
    EXPECT_NEAR(chi2.getMean(), 6.0, 1e-14);
    EXPECT_NEAR(chi2.getVariance(), 12.0, 1e-14);

    // PDF should correspond to Gamma(3, 0.5) now
    auto gamma6 = GammaDistribution::create(3.0, 0.5).unwrap();
    EXPECT_NEAR(chi2.getProbability(2.0), gamma6.getProbability(2.0), 1e-12);
}

//==============================================================================
// BATCH OPERATION: scalar matches batch element-by-element
//==============================================================================

TEST_F(ChiSquaredEnhancedTest, BatchMatchesScalar) {
    const size_t N = 200;
    std::vector<double> xs(N);
    std::vector<double> pdf_batch(N), logpdf_batch(N), cdf_batch(N);
    for (size_t i = 0; i < N; ++i) {
        xs[i] = 0.1 + static_cast<double>(i) * 0.1;
    }

    dist4_.getProbability(span<const double>(xs), span<double>(pdf_batch));
    dist4_.getLogProbability(span<const double>(xs), span<double>(logpdf_batch));
    dist4_.getCumulativeProbability(span<const double>(xs), span<double>(cdf_batch));

    for (size_t i = 0; i < N; ++i) {
        EXPECT_NEAR(pdf_batch[i], dist4_.getProbability(xs[i]), 1e-12)
            << "PDF batch mismatch at i=" << i << ", x=" << xs[i];
        EXPECT_NEAR(logpdf_batch[i], dist4_.getLogProbability(xs[i]), 1e-10)
            << "LogPDF batch mismatch at i=" << i;
        EXPECT_NEAR(cdf_batch[i], dist4_.getCumulativeProbability(xs[i]), 1e-10)
            << "CDF batch mismatch at i=" << i;
    }
}

//==============================================================================
// FIT: maximum likelihood
//==============================================================================

TEST_F(ChiSquaredEnhancedTest, MLEFit) {
    std::mt19937 rng(42);

    // Generate data from ChiSquared(5) and fit
    auto source = ChiSquaredDistribution::create(5.0).unwrap();
    const auto data = source.sample(rng, 500);

    auto fitted = ChiSquaredDistribution::create(1.0).unwrap();
    fitted.fit(data);

    EXPECT_NEAR(fitted.getK(), 5.0, 1.0) << "Fitted k should be close to true k=5";
    EXPECT_GT(fitted.getK(), 0.0);
}

// The fit returned the sample mean, a moment estimate, as the MLE.
TEST_F(ChiSquaredEnhancedTest, FitMaximizesTheLikelihood) {
    ChiSquaredDistribution d(5.0);
    // ψ(k/2) = log(x/2) for one value x: ψ(1) = −γ, and ψ is 0 at 1.4616321449683623.
    d.fit({2.0 * std::exp(-0.57721566490153286)});
    EXPECT_NEAR(d.getK(), 2.0, 1e-14);
    d.fit({2.0});
    EXPECT_NEAR(d.getK(), 2.9232642899367246, 1e-14);

    std::mt19937 rng(77);
    for (const double k : {0.01, 0.3, 3.0, 80.0, 1e6}) {
        const auto x = ChiSquaredDistribution(k).sample(rng, 300);
        if (std::find(x.begin(), x.end(), 0.0) != x.end())
            continue;  // below double's range, which fit refuses
        d.fit(x);
        const auto log_likelihood = [&](double at) {
            const ChiSquaredDistribution c(at);
            double sum = 0.0;
            for (double v : x)
                sum += c.getLogProbability(v);
            return sum;
        };
        const double best = log_likelihood(d.getK());
        // A step of half a standard error, √(2/(n·ψ'(k/2))) or so
        const double h = 0.03 * std::min(1.0, std::sqrt(2.0 / k));
        EXPECT_GT(best, log_likelihood(d.getK() * (1.0 + h))) << k;
        EXPECT_GT(best, log_likelihood(d.getK() * (1.0 - h))) << k;
    }
}

//==============================================================================
// ERROR HANDLING
//==============================================================================

TEST_F(ChiSquaredEnhancedTest, InvalidParameters) {
    // Throwing constructor not tested directly: known ABI exception-unwinding
    // limitation with Homebrew LLVM libc++ on macOS Catalina; use create() instead.

    auto r0 = ChiSquaredDistribution::create(0.0);
    EXPECT_TRUE(r0.isError());

    auto r1 = ChiSquaredDistribution::create(-1.0);
    EXPECT_TRUE(r1.isError());

    auto r2 = ChiSquaredDistribution::create(-5.0);
    EXPECT_TRUE(r2.isError());

    auto r3 = ChiSquaredDistribution::create(std::numeric_limits<double>::quiet_NaN());
    EXPECT_TRUE(r3.isError());

    auto chi2 = ChiSquaredDistribution::create(3.0).unwrap();
    auto vr = chi2.trySetK(-1.0);
    EXPECT_TRUE(vr.isError());
    EXPECT_DOUBLE_EQ(chi2.getK(), 3.0);  // unchanged
}

//==============================================================================
// SUPPORT BOUNDARIES
//==============================================================================

TEST_F(ChiSquaredEnhancedTest, SupportBoundaries) {
    EXPECT_EQ(dist4_.getProbability(-1.0), 0.0);
    EXPECT_EQ(dist4_.getLogProbability(-0.001),
              dist4_.getLogProbability(-1.0));  // both out-of-support
    EXPECT_EQ(dist4_.getCumulativeProbability(0.0), 0.0);
    EXPECT_NEAR(dist4_.getCumulativeProbability(1e6), 1.0, 1e-10);
}

TEST_F(ChiSquaredEnhancedTest, InfinityAndNaNInputGates) {
    // #103 contract gates through the Gamma delegation: pdf(±inf) = 0,
    // logpdf(±inf) = -inf, NaN in → NaN out, scalar and batch. Fail-first
    // record: ChiSquared(k) delegates to Gamma(k/2, 0.5), whose unguarded
    // log-space formula returned NaN at x = +inf for every alpha = k/2 ≥ 1,
    // i.e. every k ≥ 2 (k = 2 is the 0·log(inf) case, k > 2 the inf − inf case).
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    for (double k : {2.0, 4.0}) {
        auto d = ChiSquaredDistribution::create(k).unwrap();

        EXPECT_EQ(d.getProbability(inf), 0.0) << "scalar pdf(+inf), k=" << k;
        EXPECT_EQ(d.getProbability(-inf), 0.0) << "scalar pdf(-inf), k=" << k;
        EXPECT_TRUE(std::isnan(d.getProbability(nan))) << "scalar pdf(NaN), k=" << k;
        double lp_pos = d.getLogProbability(inf);
        double lp_neg = d.getLogProbability(-inf);
        EXPECT_TRUE(std::isinf(lp_pos) && lp_pos < 0) << "scalar logpdf(+inf), k=" << k;
        EXPECT_TRUE(std::isinf(lp_neg) && lp_neg < 0) << "scalar logpdf(-inf), k=" << k;
        EXPECT_TRUE(std::isnan(d.getLogProbability(nan))) << "scalar logpdf(NaN), k=" << k;

        // Batch through the delegated span overloads; specials first, padded
        // past the SIMD threshold, strategy pinned to the SIMD kernel path.
        std::vector<double> values = {inf, -inf, nan, 1.0, 2.0, 4.0, 8.0, 16.0};
        values.resize(64, 3.0);
        std::vector<double> pdf(values.size()), logpdf(values.size());
        detail::PerformanceHint hint;
        hint.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
        d.getProbability(std::span<const double>(values), std::span<double>(pdf), hint);
        d.getLogProbability(std::span<const double>(values), std::span<double>(logpdf), hint);

        EXPECT_EQ(pdf[0], 0.0) << "batch pdf(+inf), k=" << k;
        EXPECT_EQ(pdf[1], 0.0) << "batch pdf(-inf), k=" << k;
        EXPECT_TRUE(std::isnan(pdf[2])) << "batch pdf(NaN), k=" << k;
        EXPECT_TRUE(std::isinf(logpdf[0]) && logpdf[0] < 0) << "batch logpdf(+inf), k=" << k;
        EXPECT_TRUE(std::isinf(logpdf[1]) && logpdf[1] < 0) << "batch logpdf(-inf), k=" << k;
        EXPECT_TRUE(std::isnan(logpdf[2])) << "batch logpdf(NaN), k=" << k;
    }
}

}  // namespace stats

//==============================================================================
// DistTraits specialization for stats::ChiSquaredDistribution
//==============================================================================
template <>
struct stats::tests::DistTraits<stats::ChiSquaredDistribution> : stats::tests::DistTraitsDefaults {
    static stats::ChiSquaredDistribution make() {
        return stats::ChiSquaredDistribution::create(3.0).unwrap();
    }
    static std::vector<double> domain() { return {0.5, 1.0, 2.0, 4.0, 8.0}; }
    static double batch_lo() { return 0.1; }
    static double batch_hi() { return 10.0; }
    static double pdf_tolerance() { return 1e-12; }
    static std::vector<std::function<bool()>> invalid_creators() {
        return {
            [] { return stats::ChiSquaredDistribution::create(0.0).isError(); },
            [] { return stats::ChiSquaredDistribution::create(-1.0).isError(); },
            [] {
                return stats::ChiSquaredDistribution::create(
                           std::numeric_limits<double>::quiet_NaN())
                    .isError();
            },
        };
    }
};

INSTANTIATE_TYPED_TEST_SUITE_P(ChiSquared, DistributionEnhancedTest,
                               ::testing::Types<stats::ChiSquaredDistribution>);
