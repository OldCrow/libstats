#define LIBSTATS_ENABLE_GTEST_INTEGRATION
#ifdef _MSC_VER
    #pragma warning(push)
    #pragma warning(disable : 4996)
#endif

#include "include/enhanced_test_suite.h"
#include "include/tests.h"
#include "libstats/distributions/beta.h"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <span>
#include <vector>

using namespace std;
using namespace stats;

namespace stats {

class BetaEnhancedTest : public ::testing::Test {
   protected:
    void SetUp() override {
        auto r = stats::BetaDistribution::create(2.0, 3.0);
        ASSERT_TRUE(r.isOk());
        dist23_ = std::move(r).unwrap();  // mean=0.4, mode=0.25
    }
    BetaDistribution dist23_;
};

// Beta(1,1)=Uniform: PDF=1 everywhere in (0,1)
TEST_F(BetaEnhancedTest, UniformCase) {
    auto b11 = BetaDistribution::create(1.0, 1.0).unwrap();
    EXPECT_TRUE(b11.isUniform());
    EXPECT_NEAR(b11.getProbability(0.1), 1.0, 1e-10);
    EXPECT_NEAR(b11.getProbability(0.5), 1.0, 1e-10);
    EXPECT_NEAR(b11.getProbability(0.9), 1.0, 1e-10);
    EXPECT_NEAR(b11.getMean(), 0.5, 1e-14);
    EXPECT_NEAR(b11.getVariance(), 1.0 / 12.0, 1e-12);
}

// Analytical PDF values for Beta(2,2): f(x)=6x(1-x)
TEST_F(BetaEnhancedTest, KnownValuesBeta22) {
    auto b22 = BetaDistribution::create(2.0, 2.0).unwrap();
    EXPECT_TRUE(b22.isSymmetric());
    EXPECT_NEAR(b22.getProbability(0.5), 1.5, 1e-10);  // 6*0.5*0.5
    EXPECT_NEAR(b22.getProbability(0.25), 6.0 * 0.25 * 0.75, 1e-10);
    EXPECT_NEAR(b22.getCumulativeProbability(0.5), 0.5, 1e-8);  // symmetry
    EXPECT_NEAR(b22.getMean(), 0.5, 1e-14);
    EXPECT_NEAR(b22.getMode(), 0.5, 1e-14);  // (2-1)/(2+2-2)=0.5
}

// CDF symmetry: Beta(a,b) CDF(0.5) = 0.5 when a=b; CDF(-x) complement
TEST_F(BetaEnhancedTest, CDFSymmetry) {
    for (double a : {0.5, 1.0, 2.0, 3.0, 5.0}) {
        auto bd = BetaDistribution::create(a, a).unwrap();
        EXPECT_NEAR(bd.getCumulativeProbability(0.5), 0.5, 1e-8) << "CDF(0.5) != 0.5 for a=b=" << a;
    }
    // CDF(x, a, b) + CDF(1-x, b, a) = 1
    auto b23 = BetaDistribution::create(2.0, 3.0).unwrap();
    auto b32 = BetaDistribution::create(3.0, 2.0).unwrap();
    for (double x : {0.1, 0.3, 0.5, 0.7, 0.9}) {
        EXPECT_NEAR(b23.getCumulativeProbability(x) + b32.getCumulativeProbability(1.0 - x), 1.0,
                    1e-8)
            << "CDF reflection failed at x=" << x;
    }
}

// Moments: mean = a/(a+b), variance = ab/((a+b)^2(a+b+1))
TEST_F(BetaEnhancedTest, MomentProperties) {
    const double a = 2.0, b = 3.0;
    const double ab = a + b;
    EXPECT_NEAR(dist23_.getMean(), a / ab, 1e-14);
    EXPECT_NEAR(dist23_.getVariance(), a * b / (ab * ab * (ab + 1.0)), 1e-14);
    EXPECT_NEAR(dist23_.getMode(), (a - 1.0) / (ab - 2.0), 1e-14);  // (2-1)/(5-2) = 1/3
    EXPECT_EQ(dist23_.getNumParameters(), 2);
    EXPECT_NEAR(dist23_.getSupportLowerBound(), 0.0, 1e-14);
    EXPECT_NEAR(dist23_.getSupportUpperBound(), 1.0, 1e-14);
}

// log(PDF) == LogPDF for interior values
TEST_F(BetaEnhancedTest, LogPDFConsistency) {
    const vector<double> xs = {0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99};
    for (double x : xs) {
        const double pdf = dist23_.getProbability(x);
        EXPECT_NEAR(std::log(pdf), dist23_.getLogProbability(x), 1e-10) << "at x=" << x;
    }
}

// Batch path must match scalar for interior values
TEST_F(BetaEnhancedTest, BatchMatchesScalar) {
    const size_t N = 200;
    vector<double> xs(N), pdf_b(N), logpdf_b(N), cdf_b(N);
    for (size_t i = 0; i < N; ++i) {
        xs[i] = 0.005 + static_cast<double>(i) * 0.99 / static_cast<double>(N - 1);
    }
    dist23_.getProbability(span<const double>(xs), span<double>(pdf_b));
    dist23_.getLogProbability(span<const double>(xs), span<double>(logpdf_b));
    dist23_.getCumulativeProbability(span<const double>(xs), span<double>(cdf_b));

    for (size_t i = 0; i < N; ++i) {
        EXPECT_NEAR(pdf_b[i], dist23_.getProbability(xs[i]), 1e-10) << "PDF i=" << i;
        EXPECT_NEAR(logpdf_b[i], dist23_.getLogProbability(xs[i]), 1e-10) << "LogPDF i=" << i;
        EXPECT_NEAR(cdf_b[i], dist23_.getCumulativeProbability(xs[i]), 1e-8) << "CDF i=" << i;
    }
}

// Quantile round-trip: beta_i(inverse_beta_i(p)) = p
TEST_F(BetaEnhancedTest, QuantileRoundTrip) {
    for (double p : {0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95}) {
        const double q = dist23_.getQuantile(p);
        EXPECT_GT(q, 0.0);
        EXPECT_LT(q, 1.0);
        EXPECT_NEAR(dist23_.getCumulativeProbability(q), p, 1e-6) << "at p=" << p;
    }
}

// Setter propagates to cache
TEST_F(BetaEnhancedTest, SetterPropagates) {
    auto b = BetaDistribution::create(2.0, 2.0).unwrap();
    EXPECT_TRUE(b.isSymmetric());
    EXPECT_NEAR(b.getMean(), 0.5, 1e-14);
    b.setAlpha(3.0);
    EXPECT_NEAR(b.getMean(), 3.0 / 5.0, 1e-14);
    EXPECT_FALSE(b.isSymmetric());
    b.setParameters(1.0, 1.0);
    EXPECT_TRUE(b.isUniform());
}

// MLE fit from Beta(3,5) samples
TEST_F(BetaEnhancedTest, MLEFit) {
    mt19937 rng(42);
    auto source = BetaDistribution::create(3.0, 5.0).unwrap();
    const auto data = source.sample(rng, 500);

    auto fitted = BetaDistribution::create(1.0, 1.0).unwrap();
    fitted.fit(data);

    EXPECT_NEAR(fitted.getAlpha(), 3.0, 1.5) << "Fitted alpha should be near 3";
    EXPECT_NEAR(fitted.getBeta(), 5.0, 2.5) << "Fitted beta should be near 5";
}

// Invalid parameters rejected
TEST_F(BetaEnhancedTest, InvalidParameters) {
    EXPECT_TRUE(BetaDistribution::create(0.0, 1.0).isError());
    EXPECT_TRUE(BetaDistribution::create(-1.0, 1.0).isError());
    EXPECT_TRUE(BetaDistribution::create(1.0, 0.0).isError());
    EXPECT_TRUE(BetaDistribution::create(1.0, -1.0).isError());
    EXPECT_TRUE(BetaDistribution::create(std::numeric_limits<double>::quiet_NaN(), 1.0).isError());

    auto b = BetaDistribution::create(2.0, 3.0).unwrap();
    EXPECT_TRUE(b.trySetAlpha(-1.0).isError());
    EXPECT_TRUE(b.trySetBeta(-1.0).isError());
    EXPECT_DOUBLE_EQ(b.getAlpha(), 2.0);
    EXPECT_DOUBLE_EQ(b.getBeta(), 3.0);
}

// Out-of-support: PDF=0 outside [0,1]
TEST_F(BetaEnhancedTest, OutOfSupport) {
    EXPECT_EQ(dist23_.getProbability(-0.1), 0.0);
    EXPECT_EQ(dist23_.getProbability(1.1), 0.0);
    EXPECT_EQ(dist23_.getCumulativeProbability(0.0), 0.0);
    EXPECT_NEAR(dist23_.getCumulativeProbability(1.0), 1.0, 1e-14);
}

// #228: at small shapes both gamma variates of X/(X+Y) underflowed to 0 and the 0/0 fallback
// returned ½, where a U-shaped Beta has almost no mass (Beta(1e-4, 1e-4): 8623 of 10,000 draws
// were exactly ½). Two-sided: the number of draws in (0.01, 0.99) must match n·(I_0.99 − I_0.01)
// within five binomial sigmas (plus three draws of slack for expectations near 0 or n) on either
// side, from shapes 1e-300 to 10, symmetric and asymmetric, fixed seed. Correctness-labelled.
TEST_F(BetaEnhancedTest, SmallShapeSamplesFollowTheCDF) {
    struct Case {
        double a, b;
    };
    const Case cases[] = {{1e-300, 1e-300}, {1e-10, 1e-10}, {1e-4, 1e-4}, {1e-2, 1e-2}, {0.5, 0.5},
                          {1e-4, 2.0},      {2.0, 1e-6},    {0.3, 5.0},   {0.5, 1.0},   {1.0, 1.0},
                          {1e-300, 1.0},    {10.0, 10.0},   {10.0, 0.1},  {1.0, 1e-3}};
    constexpr size_t n = 10000;
    for (const auto& c : cases) {
        auto r = BetaDistribution::create(c.a, c.b);
        ASSERT_TRUE(r.isOk());
        const auto d = std::move(r).unwrap();
        std::mt19937 rng(1);
        const auto draws = d.sample(rng, n);
        ASSERT_EQ(draws.size(), n);
        size_t middle = 0;
        for (double x : draws) {
            ASSERT_TRUE(x >= 0.0 && x <= 1.0) << "Beta(" << c.a << ", " << c.b << ") drew " << x;
            middle += (x > 0.01 && x < 0.99);
        }
        const double pm = d.getCumulativeProbability(0.99) - d.getCumulativeProbability(0.01);
        const double expected = static_cast<double>(n) * pm;
        const double tol = 5.0 * std::sqrt(static_cast<double>(n) * pm * (1.0 - pm)) + 3.0;
        EXPECT_NEAR(static_cast<double>(middle), expected, tol)
            << "Beta(" << c.a << ", " << c.b << "): draws in (0.01, 0.99)";
        // The scalar overload shares the construction: its first draw is the batch's first.
        std::mt19937 rng1(1);
        EXPECT_EQ(d.sample(rng1), draws[0]) << "Beta(" << c.a << ", " << c.b << ")";
    }
}

// Products of the shapes overflow from about 1e103 and underflow below 1e-162, long before the
// moments do (#369). Reference values: the closed forms in mpmath, 700 digits.
TEST_F(BetaEnhancedTest, MomentsAtExtremeShapes) {
    struct Row {
        double alpha, beta, mean, variance, skewness, kurtosis, entropy;
    };
    const Row rows[] = {
        {1e103, 1e103, 0.5, 1.25e-104, 0.0, -3e-103, -118.20391452682859795},
        {1e200, 1e200, 0.5, 1.25e-201, 0.0, -3e-200, -229.87929153703981361},
        {1e308, 1e308, 0.5, 1.25e-309, 0.0, -3e-308, -354.21888655871828057},
        {1e308, 1.5e308, 0.4, 9.6e-310, 5.1639777949432224852e-155, -2e-308,
         -354.35086933163551301},
        {1.7e308, 3.0, 1.0, 0.0, -1.154700538379251529, 2.0, -707.87925838286523001},
        {1e200, 1e190, 0.9999999999, 9.999999997e-211, -1.9999999997e-95, 5.9999999976e-190,
         -240.35249623132012401},
        {1e-200, 1e-200, 0.5, 0.25, 0.0, -2.0, -1e200},
        {3e-200, 1e-200, 0.75, 0.1875, -1.154700538379251529, -0.66666666666666666667,
         -8.3333333333333334825e199},
        {1e-300, 1e100, 0.0, 0.0, 2e150, 6e300, -1e300},
    };
    const auto close = [](double got, double want) {
        // 1e-13 relative, or the spacing of the subnormal numbers.
        return std::abs(got - want) <=
               std::max(1e-13 * std::abs(want), 2.0 * std::numeric_limits<double>::denorm_min());
    };
    for (const Row& r : rows) {
        SCOPED_TRACE(::testing::Message() << "Beta(" << r.alpha << ", " << r.beta << ")");
        const auto d = BetaDistribution::create(r.alpha, r.beta).unwrap();
        EXPECT_PRED2(close, d.getMean(), r.mean);
        EXPECT_PRED2(close, d.getVariance(), r.variance);
        EXPECT_PRED2(close, d.getSkewness(), r.skewness);
        EXPECT_PRED2(close, d.getKurtosis(), r.kurtosis);
        EXPECT_PRED2(close, d.getEntropy(), r.entropy);
        if (r.beta > 1e10) {
            EXPECT_PRED2(close, d.getMode(), r.mean);
        }
    }
    // (alpha - 1) / (alpha + beta - 2), whose sum rounds to a multiple of 4.4e-16.
    const double a = 1.0 + 0x1p-40;
    const double b = 1.0 + 0x1p-52;
    EXPECT_PRED2(close, BetaDistribution::create(a, b).unwrap().getMode(), 4096.0 / 4097.0);
}

}  // namespace stats

//==============================================================================
// DistTraits specialization for stats::BetaDistribution
//==============================================================================
template <>
struct stats::tests::DistTraits<stats::BetaDistribution> : stats::tests::DistTraitsDefaults {
    static stats::BetaDistribution make() {
        return stats::BetaDistribution::create(2.0, 3.0).unwrap();
    }
    static std::vector<double> domain() { return {0.1, 0.3, 0.5, 0.7, 0.9}; }
    static double batch_lo() { return 0.01; }
    static double batch_hi() { return 0.99; }
    static std::vector<std::function<bool()>> invalid_creators() {
        return {
            [] { return stats::BetaDistribution::create(0.0, 1.0).isError(); },
            [] { return stats::BetaDistribution::create(-1.0, 2.0).isError(); },
            [] { return stats::BetaDistribution::create(2.0, 0.0).isError(); },
        };
    }
};

INSTANTIATE_TYPED_TEST_SUITE_P(Beta, DistributionEnhancedTest,
                               ::testing::Types<stats::BetaDistribution>);
