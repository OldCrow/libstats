#define LIBSTATS_ENABLE_GTEST_INTEGRATION
#ifdef _MSC_VER
    #pragma warning(push)
    #pragma warning(disable : 4996)
#endif

#include "include/enhanced_test_suite.h"
#include "include/tests.h"
#include "libstats/distributions/negative_binomial.h"

#include <chrono>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <span>
#include <vector>

using namespace std;
using namespace stats;

namespace stats {

class NegativeBinomialEnhancedTest : public ::testing::Test {
   protected:
    void SetUp() override {
        auto r = stats::NegativeBinomialDistribution::create(2.0, 0.5);
        ASSERT_TRUE(r.isOk());
        nb2_05_ = std::move(r).unwrap();
    }
    NegativeBinomialDistribution nb2_05_;  // NB(r=2, p=0.5)
};

// PMF known values for NB(2, 0.5)
// PMF(k) = C(k+1, k) * (0.5)^2 * (0.5)^k = (k+1) * (0.5)^(k+2)
TEST_F(NegativeBinomialEnhancedTest, KnownPMFValues) {
    // PMF(k) = (k+1) * 0.5^(k+2)
    for (int k = 0; k <= 10; ++k) {
        const double expected = static_cast<double>(k + 1) * std::pow(0.5, k + 2);
        EXPECT_NEAR(nb2_05_.getProbability(static_cast<double>(k)), expected, 1e-10)
            << "PMF mismatch at k=" << k;
    }
    // Check PMF sums close to 1 over first 50 values
    double total = 0.0;
    for (int k = 0; k <= 50; ++k)
        total += nb2_05_.getProbability(static_cast<double>(k));
    EXPECT_NEAR(total, 1.0, 5e-4) << "PMF partial sum should be near 1";
}

// LogPMF == log(PMF) for all k in {0..10}
TEST_F(NegativeBinomialEnhancedTest, LogPMFConsistency) {
    for (int k = 0; k <= 10; ++k) {
        const double pmf = nb2_05_.getProbability(static_cast<double>(k));
        const double lpdf = nb2_05_.getLogProbability(static_cast<double>(k));
        EXPECT_NEAR(std::log(pmf), lpdf, 1e-12) << "at k=" << k;
    }
}

// CDF is non-decreasing and starts at PMF(0)
TEST_F(NegativeBinomialEnhancedTest, CDFMonotoneAndBoundary) {
    double prev_cdf = -1.0;
    for (int k = 0; k <= 20; ++k) {
        const double cdf = nb2_05_.getCumulativeProbability(static_cast<double>(k));
        EXPECT_GT(cdf, prev_cdf) << "CDF not strictly increasing at k=" << k;
        EXPECT_GE(cdf, 0.0);
        EXPECT_LE(cdf, 1.0);
        prev_cdf = cdf;
    }
    // CDF(-1) = 0
    EXPECT_DOUBLE_EQ(nb2_05_.getCumulativeProbability(-1.0), 0.0);
    // CDF(0) = PMF(0) = 0.25
    EXPECT_NEAR(nb2_05_.getCumulativeProbability(0.0), 0.25, 1e-8);
    // CDF(1) = 0.5
    EXPECT_NEAR(nb2_05_.getCumulativeProbability(1.0), 0.5, 1e-8);
}

// Moments for NB(2, 0.5) and NB(3, 0.6)
TEST_F(NegativeBinomialEnhancedTest, Moments) {
    EXPECT_NEAR(nb2_05_.getMean(), 2.0, 1e-12);
    EXPECT_NEAR(nb2_05_.getVariance(), 4.0, 1e-12);
    // Skewness = (2-p)/sqrt(r(1-p)) = 1.5/sqrt(1) = 1.5
    EXPECT_NEAR(nb2_05_.getSkewness(), 1.5, 1e-12);

    auto nb3_06 = NegativeBinomialDistribution::create(3.0, 0.6).unwrap();
    // mean = 3*0.4/0.6 = 2.0; var = 3*0.4/0.36 = 10/3 ≈ 3.333
    EXPECT_NEAR(nb3_06.getMean(), 2.0, 1e-12);
    EXPECT_NEAR(nb3_06.getVariance(), 10.0 / 3.0, 1e-10);
}

// PMF out of range returns 0; non-finite x returns 0
TEST_F(NegativeBinomialEnhancedTest, BoundaryPMF) {
    EXPECT_DOUBLE_EQ(nb2_05_.getProbability(-1.0), 0.0);
    EXPECT_DOUBLE_EQ(nb2_05_.getProbability(-0.5), 0.0);
    EXPECT_TRUE(std::isnan(
        nb2_05_.getProbability(std::numeric_limits<double>::quiet_NaN())));  // NaN propagates
    EXPECT_DOUBLE_EQ(nb2_05_.getProbability(std::numeric_limits<double>::infinity()), 0.0);
    EXPECT_DOUBLE_EQ(nb2_05_.getLogProbability(-1.0), -std::numeric_limits<double>::infinity());
}

// Quantile round-trip: quantile(CDF(k)) == k for F(k) <= 1/2; above, the survival-side rule
TEST_F(NegativeBinomialEnhancedTest, QuantileRoundTrip) {
    for (int k = 0; k <= 10; ++k) {
        const double cdf = nb2_05_.getCumulativeProbability(static_cast<double>(k));
        const double q = nb2_05_.getQuantile(cdf);
        // With p = ½ the tail 1 − F(k) is dyadic, an exact tie above ½. v2.5.0's survival
        // rounded up there and Q(F(k)) could read k + 1 (#262); it is exact now.
        EXPECT_EQ(q, static_cast<double>(k)) << "at k=" << k;
    }
    EXPECT_DOUBLE_EQ(nb2_05_.getQuantile(0.0), 0.0);
}

// Batch matches scalar (PDF, LogPDF, CDF)
TEST_F(NegativeBinomialEnhancedTest, BatchMatchesScalar) {
    const size_t N = 100;
    vector<double> xs(N), pdf_b(N), lpdf_b(N), cdf_b(N);
    for (size_t i = 0; i < N; ++i)
        xs[i] = static_cast<double>(i % 20);

    nb2_05_.getProbability(span<const double>(xs), span<double>(pdf_b));
    nb2_05_.getLogProbability(span<const double>(xs), span<double>(lpdf_b));
    nb2_05_.getCumulativeProbability(span<const double>(xs), span<double>(cdf_b));

    for (size_t i = 0; i < N; ++i) {
        EXPECT_NEAR(pdf_b[i], nb2_05_.getProbability(xs[i]), 1e-12) << "i=" << i;
        EXPECT_NEAR(lpdf_b[i], nb2_05_.getLogProbability(xs[i]), 1e-12) << "i=" << i;
        EXPECT_NEAR(cdf_b[i], nb2_05_.getCumulativeProbability(xs[i]), 1e-9) << "i=" << i;
    }
}

// VECTORIZED == SCALAR
// Note: VECTORIZED = cached scalar loop (no vector_lgamma); results are bit-exact.
TEST_F(NegativeBinomialEnhancedTest, VectorizedEqualsScalar) {
    const size_t N = 300;
    vector<double> xs(N), out_vec(N), out_scl(N);
    for (size_t i = 0; i < N; ++i)
        xs[i] = static_cast<double>(i % 20);

    detail::PerformanceHint hint_vec, hint_scl;
    hint_vec.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
    hint_scl.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_SCALAR;
    nb2_05_.getLogProbability(span<const double>(xs), span<double>(out_vec), hint_vec);
    nb2_05_.getLogProbability(span<const double>(xs), span<double>(out_scl), hint_scl);

    for (size_t i = 0; i < N; ++i)
        EXPECT_DOUBLE_EQ(out_vec[i], out_scl[i]) << "i=" << i;
}

// MLE fit recovers true parameters from NB(3, 0.6)
TEST_F(NegativeBinomialEnhancedTest, MLEFit) {
    mt19937 rng(42);
    auto source = NegativeBinomialDistribution::create(3.0, 0.6).unwrap();
    const auto data = source.sample(rng, 1000);
    auto fitted = NegativeBinomialDistribution::create(1.0, 0.5).unwrap();
    fitted.fit(data);
    EXPECT_NEAR(fitted.getR(), 3.0, 1.0) << "Fitted r should be near 3.0";
    EXPECT_NEAR(fitted.getP(), 0.6, 0.1) << "Fitted p should be near 0.6";
}

// MLE with real-valued r
TEST_F(NegativeBinomialEnhancedTest, MLERealR) {
    mt19937 rng(99);
    auto source = NegativeBinomialDistribution::create(1.5, 0.7).unwrap();
    const auto data = source.sample(rng, 800);
    auto fitted = NegativeBinomialDistribution::create(1.0, 0.5).unwrap();
    fitted.fit(data);
    // The fit maximises the profile likelihood: r, with p = r / (r + mean).
    double mean = 0.0;
    for (const double k : data)
        mean += k / static_cast<double>(data.size());
    const auto profile = [&](double r) {
        const auto d = NegativeBinomialDistribution::create(r, r / (r + mean)).unwrap();
        double total = 0.0;
        for (const double k : data)
            total += d.getLogProbability(k);
        return total;
    };
    const double r = fitted.getR();
    EXPECT_NEAR(fitted.getP(), r / (r + mean), 1e-9);
    EXPECT_GT(profile(r), profile(0.99 * r)) << "r = " << r;
    EXPECT_GT(profile(r), profile(1.01 * r)) << "r = " << r;
}

// Invalid parameters rejected
TEST_F(NegativeBinomialEnhancedTest, InvalidParameters) {
    EXPECT_TRUE(NegativeBinomialDistribution::create(0.0, 0.5).isError());
    EXPECT_TRUE(NegativeBinomialDistribution::create(-1.0, 0.5).isError());
    EXPECT_TRUE(NegativeBinomialDistribution::create(2.0, 0.0).isError());
    EXPECT_TRUE(NegativeBinomialDistribution::create(2.0, 1.1).isError());
    EXPECT_TRUE(NegativeBinomialDistribution::create(std::numeric_limits<double>::infinity(), 0.5)
                    .isError());

    auto d = NegativeBinomialDistribution::create(2.0, 0.5).unwrap();
    EXPECT_TRUE(d.trySetR(-1.0).isError());
    EXPECT_TRUE(d.trySetP(0.0).isError());
    EXPECT_DOUBLE_EQ(d.getR(), 2.0);
    EXPECT_DOUBLE_EQ(d.getP(), 0.5);
}

// Setter propagates: setR and setP change moments
TEST_F(NegativeBinomialEnhancedTest, SetterPropagates) {
    auto d = NegativeBinomialDistribution::create(2.0, 0.5).unwrap();
    EXPECT_NEAR(d.getMean(), 2.0, 1e-12);
    d.setP(0.4);
    // mean = 2 * 0.6 / 0.4 = 3.0
    EXPECT_NEAR(d.getMean(), 3.0, 1e-12);
    d.setR(4.0);
    // mean = 4 * 0.6 / 0.4 = 6.0
    EXPECT_NEAR(d.getMean(), 6.0, 1e-12);
}

// p=1 edge case: all mass at k=0 (geometric series sum = p^r / (1 - (1-p)) = p^r when p=1)
// NB(r, p=1): PMF(0) = 1, PMF(k>0) = 0
TEST_F(NegativeBinomialEnhancedTest, PEqualsOneEdgeCase) {
    auto nb_p1 = NegativeBinomialDistribution::create(2.0, 1.0).unwrap();
    EXPECT_NEAR(nb_p1.getProbability(0.0), 1.0, 1e-12);
    EXPECT_DOUBLE_EQ(nb_p1.getProbability(1.0), 0.0);
    EXPECT_NEAR(nb_p1.getCumulativeProbability(0.0), 1.0, 1e-10);
}

// Parallel batch LogPDF == scalar (timing test)
TEST_F(NegativeBinomialEnhancedTest, ParallelBatchCorrectness) {
    const size_t N = 5000;
    vector<double> xs(N), out_par(N), out_scl(N);
    for (size_t i = 0; i < N; ++i)
        xs[i] = static_cast<double>(i % 20);

    detail::PerformanceHint hint_par, hint_scl;
    hint_par.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_PARALLEL;
    hint_scl.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_SCALAR;

    const auto t0 = chrono::high_resolution_clock::now();
    nb2_05_.getLogProbability(span<const double>(xs), span<double>(out_par), hint_par);
    const auto t1 = chrono::high_resolution_clock::now();
    nb2_05_.getLogProbability(span<const double>(xs), span<double>(out_scl), hint_scl);
    const auto t2 = chrono::high_resolution_clock::now();

    const double par_us =
        static_cast<double>(chrono::duration_cast<chrono::microseconds>(t1 - t0).count());
    const double scl_us =
        static_cast<double>(chrono::duration_cast<chrono::microseconds>(t2 - t1).count());

    cout << "NegBinom LogPDF PARALLEL vs SCALAR: " << par_us << "μs vs " << scl_us << "μs (n=" << N
         << ")\n";
    cout << "Note: VECTORIZED = cached scalar loop (no vector_lgamma);\n"
         << "      PARALLEL provides true multi-core throughput.\n";

    for (size_t i = 0; i < N; ++i)
        ASSERT_NEAR(out_par[i], out_scl[i], 1e-12) << "parallel mismatch at i=" << i;
}

}  // namespace stats

//==============================================================================
// DistTraits specialization for stats::NegativeBinomialDistribution
//==============================================================================
template <>
struct stats::tests::DistTraits<stats::NegativeBinomialDistribution>
    : stats::tests::DistTraitsDefaults {
    static stats::NegativeBinomialDistribution make() {
        return stats::NegativeBinomialDistribution::create(5.0, 0.4).unwrap();
    }
    static std::vector<double> domain() { return {0.0, 1.0, 2.0, 5.0, 10.0}; }
    static double batch_lo() { return 0.0; }
    static double batch_hi() { return 19.0; }
    static constexpr bool is_discrete = true;
    static std::vector<std::function<bool()>> invalid_creators() {
        return {
            [] { return stats::NegativeBinomialDistribution::create(0.0, 0.5).isError(); },
            [] { return stats::NegativeBinomialDistribution::create(-1.0, 0.5).isError(); },
            [] { return stats::NegativeBinomialDistribution::create(1.0, 0.0).isError(); },
            [] { return stats::NegativeBinomialDistribution::create(1.0, 1.1).isError(); },
        };
    }
};

INSTANTIATE_TYPED_TEST_SUITE_P(NegativeBinomial, DistributionEnhancedTest,
                               ::testing::Types<stats::NegativeBinomialDistribution>);
