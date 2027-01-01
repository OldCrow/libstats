/**
 * @file test_analysis_reference.cpp
 * @brief stats::analysis, logSumExpArray, the sample moments and erf against reference values.
 *
 * The other analysis tests check ranges and decisions, so a statistic that is off by 5 % passes
 * them (docs/TEST_CORRECTNESS_AUDIT.md). The values here come from
 * scripts/gen_analysis_reference_values.py (mpmath, checked against SciPy). Where the library
 * documents an approximate p-value, the test applies the documented formula to the reference
 * statistic.
 *
 * Results that depend on a random shuffle or resample differ between standard libraries, so those
 * cases use data whose answer does not depend on the draw: one fold per element, and a resample of
 * two values, whose mean is binomial.
 */

#define LIBSTATS_FULL_INTERFACE
#include "libstats/core/log_space_ops.h"
#include "libstats/core/math_utils.h"
#include "libstats/libstats.h"
#include "libstats/platform/simd.h"
#include "libstats/stats/analysis/analysis.h"
#include "libstats/stats/analysis/binomial_analysis.h"
#include "libstats/stats/analysis/discrete_analysis.h"
#include "libstats/stats/analysis/exponential_analysis.h"
#include "libstats/stats/analysis/gamma_analysis.h"
#include "libstats/stats/analysis/gaussian_analysis.h"
#include "libstats/stats/analysis/poisson_analysis.h"
#include "libstats/stats/analysis/statistical_utilities.h"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace stats;
namespace an = stats::analysis;

namespace {

#include "analysis_reference_values.inc"

constexpr double kTol =
    1e-12;  // relative; the sums here lose a few ulps, the special functions fewer

void expectRel(const std::string& what, double got, double want, double tol = kTol) {
    EXPECT_TRUE(std::fabs(got - want) <= tol * std::fabs(want))
        << what << ": got " << got << ", want " << want << ", relative error "
        << std::fabs(got - want) / std::fabs(want);
}

void expectPair(const std::string& what, std::pair<double, double> got, double lo, double hi,
                double tol = kTol) {
    expectRel(what + " first", got.first, lo, tol);
    expectRel(what + " second", got.second, hi, tol);
}

// Statistic, p-value and the decision on both sides of the p-value.
template <typename Test>
void expectTest(const std::string& what, Test test, double stat, double p, double tol = kTol) {
    const auto [s, pv, reject] = test(0.05);
    expectRel(what + " statistic", s, stat, tol);
    expectRel(what + " p-value", pv, p, tol);
    EXPECT_EQ(reject, p < 0.05) << what;
    if (p < 0.99) {
        EXPECT_TRUE(std::get<2>(test(p * 1.01))) << what << " at alpha just above p";
        EXPECT_FALSE(std::get<2>(test(p * 0.99))) << what << " at alpha just below p";
    }
}

GaussianDistribution gauss(double mean, double sd) {
    return GaussianDistribution::create(mean, sd).unwrap();
}

}  // namespace

// -------------------------------------------------------------------------------------------------
// Moments
// -------------------------------------------------------------------------------------------------

TEST(AnalysisReference, SampleMoments) {
    const auto m = an::sample_moments(std::span<const double>(kA));
    expectRel("mean", m[0], kMean);
    expectRel("variance", m[1], kVariance);
    expectRel("skewness", m[2], kSkewness);
    expectRel("excess kurtosis", m[3], kExcessKurtosis);
}

TEST(AnalysisReference, HigherMomentsAndEstimators) {
    const auto central = an::gaussian::calculateHigherMoments(kA, true);
    const auto raw = an::gaussian::calculateHigherMoments(kA, false);
    ASSERT_EQ(central.size(), 6u);
    ASSERT_EQ(raw.size(), 6u);
    EXPECT_NEAR(central[0], 0.0, 1e-14);
    for (std::size_t k = 0; k < 6; ++k) {
        if (k > 0)
            expectRel("central moment " + std::to_string(k + 1), central[k], kCentralMoments[k]);
        expectRel("raw moment " + std::to_string(k + 1), raw[k], kRawMoments[k]);
    }
    expectPair("method of moments", an::gaussian::methodOfMomentsEstimation(kA), kMean,
               kPopulationSd);
    expectPair("L-moments", an::gaussian::lMomentsEstimation(kA), kMean, kLMomentSigma);
}

// -------------------------------------------------------------------------------------------------
// Gaussian analysis
// -------------------------------------------------------------------------------------------------

TEST(AnalysisReference, Normality) {
    const auto shapiro = [](const std::vector<double>& x) {
        return [&x](double alpha) { return an::gaussian::shapiroWilkTest(x, alpha); };
    };
    const auto jb = [](const std::vector<double>& x) {
        return [&x](double alpha) { return an::gaussian::jarqueBeraTest(x, alpha); };
    };
    const std::vector<double> three(kA.begin(), kA.begin() + 3),
        five(kPositive.begin(), kPositive.begin() + 5);
    expectTest("Shapiro-Wilk, n = 3", shapiro(three), kShapiroW3, kShapiroP3);
    expectTest("Shapiro-Wilk, n = 5", shapiro(five), kShapiroW5, kShapiroP5);
    expectTest("Shapiro-Wilk, n = 9", shapiro(kB), kShapiroW9, kShapiroP9);
    expectTest("Shapiro-Wilk, n = 12", shapiro(kA), kShapiroW12, kShapiroP12);
    expectTest("Shapiro-Wilk, n = 15", shapiro(kPositive), kShapiroW15, kShapiroP15);
    expectTest("Shapiro-Wilk, n = 40", shapiro(kLong), kShapiroW40, kShapiroP40);
    expectTest("Jarque-Bera, n = 12", jb(kA), kJarqueBera12, kJarqueBeraP12);
    expectTest("Jarque-Bera, n = 40", jb(kLong), kJarqueBera40, kJarqueBeraP40);
}

TEST(AnalysisReference, GaussianIntervals) {
    expectPair("mean, t", an::gaussian::confidenceIntervalMean(kA, 0.95, false), kMeanCiTLo,
               kMeanCiTHi);
    expectPair("mean, n >= 30", an::gaussian::confidenceIntervalMean(kLong, 0.95, false),
               kMeanCiZLo, kMeanCiZHi);
    expectPair("mean, variance known", an::gaussian::confidenceIntervalMean(kA, 0.95, true),
               kMeanCiKnownLo, kMeanCiKnownHi);
    expectPair("variance", an::gaussian::confidenceIntervalVariance(kA, 0.95), kVarCiLo, kVarCiHi);
}

TEST(AnalysisReference, TTests) {
    expectTest(
        "one sample", [](double a) { return an::gaussian::oneSampleTTest(kA, 4.5, a); }, kT1, kT1P);
    expectTest(
        "two samples, pooled",
        [](double a) { return an::gaussian::twoSampleTTest(kA, kB, true, a); }, kT2, kT2P);
    expectTest(
        "Welch", [](double a) { return an::gaussian::twoSampleTTest(kA, kB, false, a); }, kWelch,
        kWelchP);
    expectTest(
        "paired", [](double a) { return an::gaussian::pairedTTest(kA, kPaired, a); }, kTPaired,
        kTPairedP);
}

TEST(AnalysisReference, BayesianEstimation) {
    const auto [mean, precision, shape, rate] =
        an::gaussian::bayesianEstimation(kA, 5.0, 2.0, 3.0, 4.0);
    expectRel("posterior mean", mean, kPosteriorMean);
    EXPECT_EQ(precision, 14.0);
    EXPECT_EQ(shape, 9.0);
    expectRel("posterior rate", rate, kPosteriorRate);
    expectPair("credible interval",
               an::gaussian::bayesianCredibleInterval(kA, 0.90, 5.0, 2.0, 3.0, 4.0), kCredibleLo,
               kCredibleHi);
}

TEST(AnalysisReference, RobustEstimation) {
    expectPair("Huber", an::gaussian::robustEstimation(kOutliers, "huber", 1.345), kHuberLoc,
               kHuberScale, 1e-11);
    expectPair("Tukey", an::gaussian::robustEstimation(kOutliers, "tukey", 4.685), kTukeyLoc,
               kTukeyScale, 1e-11);
    expectPair("Hampel", an::gaussian::robustEstimation(kOutliers, "hampel", 1.7), kHampelLoc,
               kHampelScale, 1e-11);
    // One residual between 2c and 3c, where the weight falls from 1/2 to 0.
    expectPair("Hampel, far outlier", an::gaussian::robustEstimation(kFarOutlier, "hampel", 1.7),
               kHampelFarLoc, kHampelFarScale, 1e-11);
}

// -------------------------------------------------------------------------------------------------
// Goodness of fit, likelihood
// -------------------------------------------------------------------------------------------------

TEST(AnalysisReference, KolmogorovSmirnovAndAndersonDarling) {
    const auto check = [](const std::string& name, const std::vector<double>& x, const auto& dist,
                          double ks, double ad, double ad_p) {
        // The body of the KS p-value is Stephens' approximation; KolmogorovSmirnovPValue has its
        // distance to the exact law.
        const double root = std::sqrt(static_cast<double>(x.size()));
        const double arg = (root + 0.12 + 0.11 / root) * ks;
        double p = 0.0;
        for (int j = 20; j > 0; --j)
            p += (j % 2 == 1 ? 2.0 : -2.0) * std::exp(-2.0 * j * j * arg * arg);
        expectTest(
            name + " KS", [&](double a) { return an::kolmogorovSmirnovTest(x, dist, a); }, ks, p);
        expectTest(
            name + " AD", [&](double a) { return an::andersonDarlingTest(x, dist, a); }, ad, ad_p);
    };
    check("Gaussian(5.5, 1.5)", kA, gauss(5.5, 1.5), kKsGauss, kAdGauss, kAdGaussP);
    check("Exponential(0.5)", kPositive, ExponentialDistribution::create(0.5).unwrap(), kKsExp,
          kAdExp, kAdExpP);
}

TEST(AnalysisReference, KolmogorovSmirnovPValue) {
    for (std::size_t i = 0; i < kKsN.size(); ++i)
        expectRel("n = " + std::to_string(kKsN[i]) + ", D = " + std::to_string(kKsD[i]),
                  detail::kolmogorovPValue(kKsD[i], kKsN[i]), kKsTail[i], 1e-11);
    for (std::size_t i = 0; i < kKsBodyN.size(); ++i)
        EXPECT_NEAR(detail::kolmogorovPValue(kKsBodyD[i], kKsBodyN[i]), kKsBodyP[i], 0.02)
            << kKsBodyN[i];
    EXPECT_EQ(detail::kolmogorovPValue(0.0, 10.0), 1.0);
    EXPECT_EQ(detail::kolmogorovPValue(1.0, 10.0), 0.0);
}

TEST(AnalysisReference, AndersonDarlingPValue) {
    for (std::size_t i = 0; i < kAdA.size(); ++i)
        expectRel("A = " + std::to_string(kAdA[i]), detail::andersonDarlingPValue(kAdA[i]), kAdP[i],
                  1e-11);
    EXPECT_EQ(detail::andersonDarlingPValue(0.0), 1.0);
    EXPECT_EQ(detail::andersonDarlingPValue(std::numeric_limits<double>::infinity()), 0.0);
}

TEST(AnalysisReference, LikelihoodRatio) {
    expectTest(
        "mean 5 against 5.5",
        [](double a) {
            return an::likelihoodRatioTest(kA, gauss(5.0, 1.5), gauss(5.5, 1.5), 1, a);
        },
        kLr, kLrP);
    const auto [stat, p, reject] = an::likelihoodRatioTest(kA, gauss(0.0, 1.5), gauss(5.5, 1.5), 1);
    expectRel("mean 0 against 5.5", stat, kLrFar);
    expectRel("mean 0 against 5.5, p-value", p, kLrFarP);  // 2.5e-36: 1 - F gave 0
    EXPECT_TRUE(reject);
}

TEST(AnalysisReference, InformationCriteria) {
    const auto [aic, bic, aicc, ll] = an::informationCriteria(kA, gauss(5.5, 1.5));
    expectRel("log likelihood", ll, kLogLik);
    expectRel("AIC", aic, kAic);
    expectRel("BIC", bic, kBic);
    expectRel("AICc", aicc, kAicc);
}

TEST(AnalysisReference, ChiSquared) {
    expectTest(
        "dice", [](double a) { return an::discrete::frequencyTest(kDice, 0, 5, a); }, kDiceChi2,
        kDiceP);
    std::vector<double> loaded(150, 5.0);
    for (int face = 0; face < 5; ++face)
        loaded.insert(loaded.end(), 10, face);
    expectTest(
        "loaded die", [&](double a) { return an::discrete::frequencyTest(loaded, 0, 5, a); },
        kLoadedChi2, kLoadedP);
    std::vector<double> faces;  // 30 rolls, never a 0 or a 5
    for (int face = 1; face < 5; ++face)
        faces.insert(faces.end(), face % 2 == 1 ? 7 : 8, face);
    expectTest(
        "two faces missing", [&](double a) { return an::discrete::frequencyTest(faces, 0, 5, a); },
        kTwoFacesMissingChi2, kTwoFacesMissingP);
    const auto poisson = PoissonDistribution::create(2.0).unwrap();
    expectTest(
        "Poisson", [&](double a) { return an::chiSquaredGoodnessOfFit(kCounts, poisson, a); },
        kPoissonChi2, kPoissonChi2GivenP);
    expectTest(
        "Poisson, given rate",
        [&](double a) { return an::poisson::chiSquareGoodnessOfFit(kCounts, poisson, a, 0); },
        kPoissonChi2, kPoissonChi2GivenP);
    expectTest(
        "Poisson, fitted rate",
        [&](double a) { return an::poisson::chiSquareGoodnessOfFit(kCounts, poisson, a); },
        kPoissonChi2, kPoissonChi2FittedP);
}

// -------------------------------------------------------------------------------------------------
// Poisson, exponential, gamma, binomial, runs
// -------------------------------------------------------------------------------------------------

TEST(AnalysisReference, PoissonAnalysis) {
    expectPair("rate", an::poisson::confidenceIntervalRate(kCounts, 0.95), kPoissonCiLo,
               kPoissonCiHi);
    expectTest(
        "dispersion", [](double a) { return an::poisson::overdispersionTest(kCounts, a); },
        kDispersion, kDispersionP);
    expectTest(
        "zeros", [](double a) { return an::poisson::excessZerosTest(kCounts, a); }, kZeros,
        kZerosP);
    const auto [t, p, stable] = an::poisson::rateStabilityTest(kCounts, 0.05);
    expectRel("trend t", t, kTrend);
    expectRel("trend p-value", p, kTrendP);
    EXPECT_TRUE(stable);  // the flag means "stable", not "rejected"
}

TEST(AnalysisReference, ExponentialAndGammaAnalysis) {
    expectPair("exponential rate", an::exponential::confidenceIntervalRate(kPositive, 0.95),
               kExpCiLo, kExpCiHi);
    expectTest(
        "coefficient of variation",
        [](double a) { return an::exponential::coefficientOfVariationTest(kPositive, a); }, kCv,
        kCvP);
    const auto [lo, hi, valid] = an::gamma::normalApproximationTest(kLarge, 0.05);
    expectPair("gamma, normal approximation", {lo, hi}, kGammaCiLo, kGammaCiHi, 1e-10);
    EXPECT_TRUE(valid);
}

TEST(AnalysisReference, BinomialAndRuns) {
    expectPair("Clopper-Pearson", an::binomial::clopperPearsonCI(7, 20, 0.95), kCpLo, kCpHi);
    expectTest(
        "one proportion", [](double a) { return an::binomial::proportionZTest(7, 20, 0.5, a); },
        kPropZ, kPropP);
    expectTest(
        "two proportions",
        [](double a) { return an::binomial::twoProportionZTest(7, 20, 19, 30, a); }, kProp2Z,
        kProp2P);
    expectTest("runs", [](double a) { return an::discrete::runsTest(kLong, a); }, kRunsZ, kRunsP);
}

// -------------------------------------------------------------------------------------------------
// Cross-validation and bootstrap: answers that do not depend on the random draw
// -------------------------------------------------------------------------------------------------

TEST(AnalysisReference, CrossValidation) {
    expectRel("leave one out", an::leaveOneOutCrossValidation<ExponentialDistribution>(kPositive),
              kLoo);
    // One element per fold: the folds are the leave-one-out terms, in shuffled order.
    auto folds = an::kFoldCrossValidation<ExponentialDistribution>(
        kPositive, static_cast<int>(kPositive.size()), 7);
    std::sort(folds.begin(), folds.end());
    ASSERT_EQ(folds.size(), kLooSorted.size());
    for (std::size_t i = 0; i < folds.size(); ++i)
        expectRel("fold " + std::to_string(i), folds[i], kLooSorted[i]);
}

TEST(AnalysisReference, Bootstrap) {
    // A resample of eight 1s and eight 3s has mean 1 + K / 8, K ~ Binomial(16, 1/2). P(K <= 3) =
    // 0.0106 and P(K <= 4) = 0.0384, so the 2.5 % point is K = 4, with 9 and 4 standard errors to
    // spare at 4,000 resamples; by symmetry the 97.5 % point is K = 12.
    std::vector<double> x(8, 1.0);
    x.resize(16, 3.0);
    expectPair("mean", an::bootstrapMeanCI<ExponentialDistribution>(x, 0.95, 4000, 1), 1.5, 2.5);
    const auto [mean, variance] =
        an::bootstrapMeanVarianceCI<ExponentialDistribution>(x, 0.95, 4000, 1);
    expectPair("mean, with variance", mean, 1.5, 2.5);
    expectPair("variance", variance, 2.25, 6.25);  // the exponential law's mean squared
}

// -------------------------------------------------------------------------------------------------
// logSumExp and erf
// -------------------------------------------------------------------------------------------------

TEST(AnalysisReference, LogSumExpArray) {
    // Every length from 1, so the scalar path, each vector width and each tail run.
    for (std::size_t n = 1; n <= kLogs.size(); ++n) {
        const double got = LogSpaceOps::logSumExpArray(kLogs.data(), n);
        EXPECT_NEAR(got, kLogSumExp[n - 1], 1e-14 * (1.0 + std::fabs(kLogSumExp[n - 1])))
            << "n=" << n;
    }
    // Equal terms, more than one scratch buffer, at an offset where exp overflows or underflows.
    for (const double x : {-5000.0, 0.0, 5000.0}) {
        const std::vector<double> v(10007, x);
        EXPECT_NEAR(LogSpaceOps::logSumExpArray(v.data(), v.size()), x + std::log(10007.0), 2e-12)
            << "x=" << x;
    }
}

TEST(AnalysisReference, Erf) {
    constexpr double kUlps = 4.0 * std::numeric_limits<double>::epsilon();
    const std::size_t n = kErfX.size();
    for (std::size_t i = 0; i < kErfcX.size(); ++i)
        expectRel("erfc(" + std::to_string(kErfcX[i]) + ")", detail::erfc(kErfcX[i]), kErfc[i],
                  kUlps);

    std::vector<double> x(2 * n), got(2 * n);  // both signs: erf is odd
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = kErfX[i];
        x[n + i] = -kErfX[i];
    }
    arch::simd::VectorOps::vector_erf(x.data(), got.data(), x.size());
    for (std::size_t i = 0; i < n; ++i) {
        const std::string at = "(" + std::to_string(kErfX[i]) + "), row " + std::to_string(i);
        // One subnormal unit for erf(5e-324), where a relative budget means nothing.
        const double tol = kUlps * kErf[i] + std::numeric_limits<double>::denorm_min();
        EXPECT_NEAR(detail::erf(x[i]), kErf[i], tol) << "erf" << at;
        EXPECT_NEAR(detail::erf(-x[i]), -kErf[i], tol) << "erf, negative" << at;
        EXPECT_NEAR(got[i], kErf[i], tol) << "vector_erf" << at;
        EXPECT_NEAR(got[n + i], -kErf[i], tol) << "vector_erf, negative" << at;
    }
}
