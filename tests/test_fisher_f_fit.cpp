// FDistribution::fit is the maximum-likelihood fit (#220). Until v3.0.0 it matched the sample's
// mean and variance, which needs d2 > 4, and returned the end of a range where that had no
// solution.

#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using stats::FDistribution;
using Data = std::vector<double>;

constexpr double kLimit = 1.0e6;

FDistribution fitted(const Data& data) {
    FDistribution f(1.0, 1.0);
    f.fit(data);
    return f;
}

double meanLogLikelihood(double d1, double d2, const Data& data) {
    const FDistribution f(d1, d2);
    double sum = 0.0;
    for (const double x : data)
        sum += f.getLogProbability(x);
    return sum / static_cast<double>(data.size());
}

// Roots of the score equations at 40 digits (mpmath).
TEST(FisherFFit, MatchesReferenceEstimates) {
    struct Case {
        Data data;
        double d1, d2;
    };
    const std::vector<Case> cases{
        {{0.2, 0.5, 0.7, 0.9, 1.1, 1.6, 2.4, 5.0}, 5.7963225894947728, 5.3210617870337617},
        {{0.25, 0.5, 1.0, 2.0, 4.0}, 4.877548685329281, 4.877548685329281},
        {{0.01, 0.3, 1.5, 20.0, 700.0}, 0.89668405572212658, 0.60523642049506702},
        {{1e-150, 1e-3, 2.0, 1e90, 1e200}, 0.011946671867985257, 0.0086544696213228944}};
    for (const Case& c : cases) {
        const FDistribution f = fitted(c.data);
        EXPECT_NEAR(f.getD1(), c.d1, 1e-9 * c.d1);
        EXPECT_NEAR(f.getD2(), c.d2, 1e-9 * c.d2);
    }
}

// The old fit gave d1 = 0.001 for F(2, 2), which has no mean.
TEST(FisherFFit, RecoversTheParameters) {
    std::mt19937 rng(20);
    for (const auto& [d1, d2] : {std::pair{2.0, 2.0}, {5.0, 3.0}, {5.0, 10.0}, {0.5, 0.7}}) {
        const FDistribution f = fitted(FDistribution(d1, d2).sample(rng, 20000));
        EXPECT_NEAR(f.getD1(), d1, 0.08 * d1);
        EXPECT_NEAR(f.getD2(), d2, 0.08 * d2);
    }
}

// Whatever the sample, no nearby pair of parameters may fit better, and 1/X ~ F(d2, d1).
TEST(FisherFFit, IsAMaximumForSmallSamples) {
    std::mt19937 rng(21);
    int atLimit = 0;
    for (const auto& [d1, d2] :
         {std::pair{5.0, 10.0}, {5.0, 3.0}, {2.0, 2.0}, {0.3, 8.0}, {2.0, 60.0}, {30.0, 30.0}}) {
        for (const std::size_t n : {std::size_t{3}, std::size_t{20}, std::size_t{100}}) {
            for (int rep = 0; rep < 20; ++rep) {
                const Data data = FDistribution(d1, d2).sample(rng, n);
                const FDistribution f = fitted(data);
                const double a = f.getD1(), b = f.getD2();
                atLimit += a == kLimit || b == kLimit;
                const double best = meanLogLikelihood(a, b, data);
                const auto noBetter = [&](double p, double q) {
                    if (p > kLimit || q > kLimit)
                        return;
                    EXPECT_LE(meanLogLikelihood(p, q, data), best + 1e-9)
                        << f.toString() << " against " << p << ", " << q;
                };
                for (const double s : {0.5, 0.9, 1.1, 2.0}) {
                    noBetter(a * s, b);
                    noBetter(a, b * s);
                    noBetter(a * s, b * s);
                    noBetter(a * s, b / s);
                }

                Data inverse = data;
                for (double& x : inverse)
                    x = 1.0 / x;
                const FDistribution g = fitted(inverse);
                EXPECT_NEAR(g.getD1(), b, 1e-6 * b);
                EXPECT_NEAR(g.getD2(), a, 1e-6 * a);
            }
        }
    }
    EXPECT_GT(atLimit, 0) << "no sample exercised the limit";
}

// One parameter without a finite estimate stops at the limit, whatever the sample size.
TEST(FisherFFit, StopsAtTheLimit) {
    for (const int times : {1, 7, 1000}) {
        const FDistribution low = fitted(Data(static_cast<std::size_t>(times), 0.4));
        EXPECT_EQ(low.getD2(), kLimit) << times;
        EXPECT_LT(low.getD1(), 10.0) << times;
        const FDistribution high = fitted(Data(static_cast<std::size_t>(times), 3.0));
        EXPECT_EQ(high.getD1(), kLimit) << times;
        EXPECT_LT(high.getD2(), 10.0) << times;
    }
}

// F narrows to the point 1 as both grow, so values all at 1 have no estimate.
TEST(FisherFFit, RejectsValuesAllAtOne) {
    for (const std::size_t n : {std::size_t{1}, std::size_t{50}}) {
        FDistribution f(3.0, 9.0);
        EXPECT_THROW(f.fit(Data(n, 1.0)), std::invalid_argument);
        EXPECT_EQ(f.getD1(), 3.0);
        EXPECT_EQ(f.getD2(), 9.0);
    }
}

}  // namespace
