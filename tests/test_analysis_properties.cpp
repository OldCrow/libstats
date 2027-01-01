/**
 * @file test_analysis_properties.cpp
 * @brief stats::analysis where no reference value is needed: rejection rates, units, NaN.
 *
 * A test at level 0.05 must reject true hypotheses about 5 % of the time; one that never rejects
 * still passes a check of ranges and of one clear-cut sample. A change of units must not change a
 * result. Data with a NaN, or without spread, must not give a normal-looking answer.
 */

#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"
#include "libstats/stats/analysis/analysis.h"
#include "libstats/stats/analysis/binomial_analysis.h"
#include "libstats/stats/analysis/discrete_analysis.h"
#include "libstats/stats/analysis/gamma_analysis.h"
#include "libstats/stats/analysis/gaussian_analysis.h"
#include "libstats/stats/analysis/poisson_analysis.h"
#include "libstats/stats/analysis/statistical_utilities.h"

#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace stats;
namespace an = stats::analysis;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

const std::vector<double> kSample = {4.9, 5.6, 3.1, 7.2,  6.05, 5.3,  4.4, 8.8,
                                     5.0, 6.7, 2.5, 5.85, 5.25, 4.75, 6.5, 12.5};

std::vector<double> mapped(const std::vector<double>& x, double scale, double shift) {
    std::vector<double> y(x);
    for (double& v : y)
        v = v * scale + shift;
    return y;
}

// The percentage of samples that `test` rejects at level 0.05. The quantile function of `dist`
// turns a fixed stream into samples, so the rate is the same on every platform.
template <typename D, typename Test>
double rejectionRate(const D& dist, std::size_t n, Test test) {
    constexpr int kSamples = 4000;
    std::mt19937_64 rng(20270101);
    std::vector<double> x(n);
    int rejected = 0;
    for (int i = 0; i < kSamples; ++i) {
        for (double& v : x)
            v = dist.getQuantile((static_cast<double>(rng() >> 11) + 0.5) * 0x1p-53);
        rejected += std::get<2>(test(x)) ? 1 : 0;
    }
    return 100.0 * rejected / kSamples;
}

// The standard deviation of a rate of 5 % over 4000 samples is 0.34 %.
void expectLevel(const std::string& what, double rate, double low = 3.5, double high = 6.5) {
    EXPECT_GE(rate, low) << what;
    EXPECT_LE(rate, high) << what;
}

void expectSame(const std::string& what, std::pair<double, double> got, double first, double second,
                double tol) {
    EXPECT_NEAR(got.first, first, tol * std::fabs(first)) << what;
    EXPECT_NEAR(got.second, second, tol * std::fabs(second)) << what;
}

template <typename T>
std::pair<double, double> firstTwo(const T& t) {
    return {std::get<0>(t), std::get<1>(t)};
}

}  // namespace

// -------------------------------------------------------------------------------------------------
// Rejection rates
// -------------------------------------------------------------------------------------------------

TEST(AnalysisRejectionRate, Normality) {
    const auto shapiro = [](const auto& x) { return an::gaussian::shapiroWilkTest(x); };
    const auto normal = GaussianDistribution::create(0.0, 1.0).unwrap();
    for (std::size_t n : {std::size_t{3}, std::size_t{10}, std::size_t{20}, std::size_t{100}})
        expectLevel("Shapiro-Wilk, n = " + std::to_string(n), rejectionRate(normal, n, shapiro));
    // Exponential data, n = 20: 84 %.
    EXPECT_GT(rejectionRate(ExponentialDistribution::create(1.0).unwrap(), 20, shapiro), 75.0);
}

TEST(AnalysisRejectionRate, ContinuousGoodnessOfFit) {
    const auto normal = GaussianDistribution::create(0.0, 1.0).unwrap();
    for (std::size_t n : {std::size_t{1}, std::size_t{5}, std::size_t{50}}) {
        expectLevel("KS, n = " + std::to_string(n), rejectionRate(normal, n, [&](const auto& x) {
                        return an::kolmogorovSmirnovTest(x, normal);
                    }));
        expectLevel(
            "AD, n = " + std::to_string(n),
            rejectionRate(normal, n,
                          [&](const auto& x) { return an::andersonDarlingTest(x, normal); }),
            3.5, 7.0);  // the limiting law: 6 % at n = 1
    }
}

TEST(AnalysisRejectionRate, ChiSquared) {
    // Small samples, where a last cell with a small expected count rejected up to 12 %.
    for (const auto& [rate, n] :
         {std::pair{1.0, std::size_t{20}}, std::pair{4.0, std::size_t{50}}}) {
        const auto poisson = PoissonDistribution::create(rate).unwrap();
        const std::string what = "Poisson(" + std::to_string(rate) + ")";
        expectLevel(what, rejectionRate(poisson, n, [&](const auto& x) {
                        return an::chiSquaredGoodnessOfFit(x, poisson);
                    }));
        expectLevel(what + ", given rate", rejectionRate(poisson, n, [&](const auto& x) {
                        return an::poisson::chiSquareGoodnessOfFit(x, poisson, 0.05, 0);
                    }));
    }
    expectLevel("Poisson(4), fitted rate",
                rejectionRate(PoissonDistribution::create(4.0).unwrap(), 50, [](const auto& x) {
                    PoissonDistribution fitted;
                    fitted.fit(x);
                    return an::poisson::chiSquareGoodnessOfFit(x, fitted);
                }));
    expectLevel("die",
                rejectionRate(DiscreteDistribution::create(1, 6).unwrap(), 30,
                              [](const auto& x) { return an::discrete::frequencyTest(x, 1, 6); }));
}

TEST(AnalysisRejectionRate, ExcessZeros) {
    const auto zeros = [](const auto& x) { return an::poisson::excessZerosTest(x); };
    for (double rate : {0.5, 1.0, 2.0})
        expectLevel("Poisson(" + std::to_string(rate) + ")",
                    rejectionRate(PoissonDistribution::create(rate).unwrap(), 100, zeros));
    // Too few zeros are no excess: counts of 1 and 2 only.
    std::vector<double> none(60, 1.0);
    none.insert(none.end(), 40, 2.0);
    const auto [z, p, excess] = zeros(none);
    EXPECT_LT(z, -3.0);
    EXPECT_GT(p, 0.99);
    EXPECT_FALSE(excess);
}

// -------------------------------------------------------------------------------------------------
// Chi-squared cells
// -------------------------------------------------------------------------------------------------

TEST(AnalysisChiSquaredCells, CoverTheSupport) {
    // 40 draws, all 4, 5 or 6: every cell of Poisson(5) counts, not the three that occurred.
    std::vector<double> narrow(13, 4.0);
    narrow.insert(narrow.end(), 14, 5.0);
    narrow.insert(narrow.end(), 13, 6.0);
    const auto five = PoissonDistribution::create(5.0).unwrap();
    EXPECT_LT(std::get<1>(an::chiSquaredGoodnessOfFit(narrow, five)), 1e-4);

    // The cells come from the distribution, so data far from it is a clear rejection, not an error.
    const std::vector<double> low(20, 0.0);
    EXPECT_LT(std::get<1>(an::chiSquaredGoodnessOfFit(low, five)), 1e-10);
}

TEST(AnalysisChiSquaredCells, WideSupport) {
    // 2^31 - 1 values for 1000 draws: 200 cells of equal probability.
    const int top = std::numeric_limits<int>::max() - 1;
    const auto wide = DiscreteDistribution::create(0, top).unwrap();
    std::vector<double> even(1000);
    for (std::size_t i = 0; i < even.size(); ++i)
        even[i] = std::floor((static_cast<double>(i) + 0.5) * static_cast<double>(top) / 1000.0);
    const auto cells = detail::chiSquaredCells(even, wide);
    EXPECT_NEAR(cells.cells, 200, 1);
    EXPECT_LT(cells.statistic, 20.0);
    const auto large = PoissonDistribution::create(1e6).unwrap();
    const auto [stat, p, reject] =
        an::chiSquaredGoodnessOfFit(std::vector<double>(100, 1e6), large);
    EXPECT_LT(p, 1e-10) << stat;
    EXPECT_TRUE(reject);
}

TEST(AnalysisChiSquaredCells, ImpossibleAndNaN) {
    const auto coin = BinomialDistribution::create(2, 0.5).unwrap();
    std::vector<double> x(10, 0.0);
    x.insert(x.end(), 20, 1.0);
    x.insert(x.end(), 10, 2.0);
    EXPECT_NEAR(std::get<1>(an::chiSquaredGoodnessOfFit(x, coin)), 1.0, 1e-12);
    for (double impossible : {3.0, -1.0, 1e300, kInf}) {
        x.back() = impossible;
        const auto [stat, p, reject] = an::chiSquaredGoodnessOfFit(x, coin);
        EXPECT_EQ(stat, kInf) << impossible;
        EXPECT_EQ(p, 0.0) << impossible;
        EXPECT_TRUE(reject) << impossible;
    }
    x.back() = kNaN;
    const auto [stat, p, reject] = an::chiSquaredGoodnessOfFit(x, coin);
    EXPECT_TRUE(std::isnan(stat));
    EXPECT_TRUE(std::isnan(p));
    EXPECT_FALSE(reject);
    const auto die = an::discrete::frequencyTest(x, 0, 2);
    EXPECT_TRUE(std::isnan(std::get<0>(die)));
    EXPECT_FALSE(std::get<2>(die));
}

// -------------------------------------------------------------------------------------------------
// Units
// -------------------------------------------------------------------------------------------------

TEST(AnalysisUnits, Scale) {
    // Powers of two scale exactly. The fourth power of 2^-300 is 0, and 2^200's is infinite.
    const auto shapiro = firstTwo(an::gaussian::shapiroWilkTest(kSample));
    const auto jb = firstTwo(an::gaussian::jarqueBeraTest(kSample));
    const std::vector<double> other = mapped(kSample, 0.5, 4.0);
    const auto welch = firstTwo(an::gaussian::twoSampleTTest(kSample, other));
    const auto moments = an::sample_moments(kSample);
    for (double scale : {0x1p-500, 0x1p-300, 0x1p-60, 0x1p-20, 0x1p60, 0x1p300, 0x1p500}) {
        const std::string what = "scale " + std::to_string(std::log2(scale));
        const std::vector<double> x = mapped(kSample, scale, 0.0);
        expectSame(what + " Shapiro-Wilk", firstTwo(an::gaussian::shapiroWilkTest(x)),
                   shapiro.first, shapiro.second, 1e-14);
        expectSame(what + " Jarque-Bera", firstTwo(an::gaussian::jarqueBeraTest(x)), jb.first,
                   jb.second, 1e-14);
        expectSame(what + " Welch",
                   firstTwo(an::gaussian::twoSampleTTest(x, mapped(other, scale, 0.0))),
                   welch.first, welch.second, 1e-14);
        const auto m = an::sample_moments(x);
        expectSame(what + " moments", {m[2], m[3]}, moments[2], moments[3], 1e-14);
        for (const char* kind : {"huber", "tukey", "hampel"}) {
            const double c = kind[0] == 't' ? 4.685 : 1.7;
            const auto one = an::gaussian::robustEstimation(kSample, kind, c);
            expectSame(what + " " + kind, an::gaussian::robustEstimation(x, kind, c),
                       one.first * scale, one.second * scale, 1e-11);
        }
    }
}

TEST(AnalysisUnits, Shift) {
    // 2^30 is exact here too, and squares near 2^60 hide the spread from a mean-of-squares formula.
    const double shift = 0x1p30;
    std::vector<double> base = mapped(kSample, 1.0, 0.0);
    for (double& v : base)
        v = std::round(v * 1024.0) / 1024.0;
    const std::vector<double> x = mapped(base, 1.0, shift);
    const auto width = [](std::pair<double, double> ci) { return ci.second - ci.first; };
    const auto known = [&](const auto& d) {
        return width(an::gaussian::confidenceIntervalMean(d, 0.95, true));
    };
    EXPECT_NEAR(known(x), known(base), 1e-6);
    const auto credible = [&](const auto& d, double prior) {
        return width(an::gaussian::bayesianCredibleInterval(d, 0.95, prior));
    };
    EXPECT_NEAR(credible(x, shift), credible(base, 0.0), 1e-6);
    const auto gamma = [&](const auto& d) {
        return width(firstTwo(an::gamma::normalApproximationTest(d)));
    };
    EXPECT_NEAR(gamma(x), gamma(base), 1e-6);
    for (const char* kind : {"huber", "tukey", "hampel"}) {
        const auto one = an::gaussian::robustEstimation(base, kind, 2.5);
        const auto two = an::gaussian::robustEstimation(x, kind, 2.5);
        EXPECT_NEAR(two.first - shift, one.first, 1e-6) << kind;
        EXPECT_NEAR(two.second, one.second, 1e-11) << kind;
    }
}

TEST(AnalysisUnits, LargeCounts) {
    // k1 + k2 and n1 + n2 exceed int.
    const auto [z, p, reject] =
        an::binomial::twoProportionZTest(1500000000, 2000000000, 1500050000, 2000000000);
    EXPECT_NEAR(z, -1.825772288903037, 1e-12);
    EXPECT_NEAR(p, 0.06788456907673918, 1e-12);
    EXPECT_FALSE(reject);
}

// -------------------------------------------------------------------------------------------------
// NaN and constant data
// -------------------------------------------------------------------------------------------------

TEST(AnalysisDegenerate, NaN) {
    for (double bad : {kNaN, kInf}) {
        std::vector<double> x = kSample;
        x[3] = bad;
        const auto [w, p, reject] = an::gaussian::shapiroWilkTest(x);
        EXPECT_TRUE(std::isnan(w));
        EXPECT_TRUE(std::isnan(p));
        EXPECT_FALSE(reject);
        const auto [loc, scale] = an::gaussian::robustEstimation(x);
        EXPECT_TRUE(std::isnan(loc));
        EXPECT_TRUE(std::isnan(scale));
    }
    std::vector<double> x = kSample;
    x[3] = kNaN;
    const auto [z, p, reject] = an::discrete::runsTest(x);
    EXPECT_TRUE(std::isnan(z));
    EXPECT_TRUE(std::isnan(p));
    EXPECT_FALSE(reject);
}

TEST(AnalysisDegenerate, ConstantData) {
    const std::vector<double> same(12, 0.1);
    const auto [w, p, reject] = an::gaussian::shapiroWilkTest(same);
    EXPECT_TRUE(std::isnan(w));
    EXPECT_TRUE(std::isnan(p));
    EXPECT_FALSE(reject);
    EXPECT_EQ(an::gaussian::robustEstimation(same), (std::pair{0.1, 0.0}));
    const auto moments = an::sample_moments(same);
    EXPECT_EQ(moments[1], 0.0);
    EXPECT_TRUE(std::isnan(moments[2]));
    EXPECT_TRUE(std::isnan(moments[3]));
    // The same count every time is as stable as a rate can look.
    EXPECT_EQ(an::poisson::rateStabilityTest(std::vector<double>(12, 3.0)),
              (std::tuple{0.0, 1.0, true}));
    const auto [lo, hi, valid] = an::gamma::normalApproximationTest(same);
    EXPECT_NEAR(lo, 0.1, 1e-16);
    EXPECT_NEAR(hi, 0.1, 1e-16);
    EXPECT_FALSE(valid);
}

TEST(AnalysisDegenerate, RobustWithHalfTheSampleEqual) {
    // The median absolute deviation is 0. The estimate must still solve its own equations.
    const std::vector<double> x = {5.0, 5.0, 5.0, 5.0, 5.0, 6.0, 7.5};
    const double c = 1.345;
    const auto [loc, scale] = an::gaussian::robustEstimation(x, "huber", c);
    ASSERT_GT(scale, 0.0);
    double w = 0.0, wr = 0.0, wrr = 0.0;
    for (double v : x) {
        const double r = (v - loc) / scale;
        const double weight = std::fabs(r) <= c ? 1.0 : c / std::fabs(r);
        w += weight;
        wr += weight * r;
        wrr += weight * r * r;
    }
    EXPECT_NEAR(wr / w, 0.0, 1e-11);
    EXPECT_NEAR(wrr / w, 1.0, 1e-11);
}
