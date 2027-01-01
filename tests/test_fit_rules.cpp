// fit() accepts any data for which its estimate is defined, and throws std::invalid_argument for
// the rest (#220). It must not return a parameter the data did not give.

#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Data = std::vector<double>;

template <class D>
void expectRejected(D dist, const Data& data, const char* what) {
    const std::string before = dist.toString();
    EXPECT_THROW(dist.fit(data), std::invalid_argument) << what;
    EXPECT_EQ(dist.toString(), before) << what << ": a rejected fit changed the object";
}

// A scale or a shape has no estimate where the data has no spread. Unfixed: LogNormal gave
// sigma = 1e-6, Pareto alpha = 1, Cauchy gamma = 1e-12 or 1, Von Mises kappa = 1e6 or 1e15 and
// Erlang k = 1.
TEST(FitRules, DataWithoutSpreadIsRejected) {
    for (const double x : {0.1, 1.0 / 3.0, 2.0, 98765.4321012345}) {
        for (const std::size_t n :
             {std::size_t{1}, std::size_t{2}, std::size_t{7}, std::size_t{1000}}) {
            const Data data(n, x);
            expectRejected(stats::GaussianDistribution(), data, "Gaussian");
            expectRejected(stats::LogNormalDistribution(), data, "LogNormal");
            expectRejected(stats::ParetoDistribution(), data, "Pareto");
            expectRejected(stats::CauchyDistribution(), data, "Cauchy");
            expectRejected(stats::VonMisesDistribution(), data, "VonMises");
            expectRejected(stats::ErlangDistribution(), data, "Erlang");
            if (x < 1.0)
                expectRejected(stats::BetaDistribution(), data, "Beta");
            expectRejected(stats::GammaDistribution(), data, "Gamma");
            expectRejected(stats::WeibullDistribution(), data, "Weibull");
            expectRejected(stats::GumbelDistribution(), data, "Gumbel");
            expectRejected(stats::LaplaceDistribution(), data, "Laplace");
            expectRejected(stats::LogisticDistribution(), data, "Logistic");
            expectRejected(stats::UniformDistribution(), data, "Uniform");
            expectRejected(stats::InverseGammaDistribution(), data, "InverseGamma");
        }
    }
}

// Unfixed: Exponential and Rayleigh rejected 0, Poisson rejected fewer than five values.
TEST(FitRules, DefinedEstimatesAreAccepted) {
    stats::ExponentialDistribution e;
    e.fit({0.0, 1.0, 3.0});
    EXPECT_EQ(e.getLambda(), 0.75);
    e.fit({4.0});
    EXPECT_EQ(e.getLambda(), 0.25);

    stats::RayleighDistribution r;
    r.fit({0.0, 4.0});
    EXPECT_EQ(r.getSigma(), 2.0);

    stats::PoissonDistribution p;
    p.fit({3.0});
    EXPECT_EQ(p.getLambda(), 3.0);
    p.fit({0.0, 5.0});
    EXPECT_EQ(p.getLambda(), 2.5);

    const Data zeros(6, 0.0);
    expectRejected(stats::ExponentialDistribution(), zeros, "Exponential zeros");
    expectRejected(stats::RayleighDistribution(), zeros, "Rayleigh zeros");
    expectRejected(stats::PoissonDistribution(), zeros, "Poisson zeros");

    for (const double bad : {-1.0, std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()}) {
        expectRejected(stats::ExponentialDistribution(), {1.0, bad, 2.0}, "Exponential");
        expectRejected(stats::RayleighDistribution(), {1.0, bad, 2.0}, "Rayleigh");
        expectRejected(stats::PoissonDistribution(), {1.0, bad, 2.0}, "Poisson");
    }
}

// Unfixed: Gaussian rejected a standard deviation of 1e-12 or less.
TEST(FitRules, SmallSpreadIsStillSpread) {
    for (const double scale : {1.0, 1e-13, 1e-100}) {
        stats::GaussianDistribution g;
        g.fit({-scale, 0.0, scale});
        EXPECT_NEAR(g.getStandardDeviation(), scale, 1e-15 * scale) << scale;
    }
}

// Cauchy's likelihood has no maximum where one value is half the sample or more. Unfixed:
// gamma = 1e-12, whatever the data's scale.
TEST(FitRules, CauchyNeedsNoValueToBeHalfTheSample) {
    expectRejected(stats::CauchyDistribution(), {1.0, 2.0}, "two values");
    expectRejected(stats::CauchyDistribution(), {0.0, 1.0, 1.0, 5.0}, "half");
    expectRejected(stats::CauchyDistribution(), {1.0, 1.0, 1.0, 2.0, 7.0}, "more than half");
    stats::CauchyDistribution c;
    EXPECT_NO_THROW(c.fit({0.0, 1.0, 1.0, 2.0, 7.0}));
    // {-1, 0, 1}: x0 = 0 by symmetry, and the scale equation has the root 1/sqrt(3).
    c.fit({-1.0, 0.0, 1.0});
    EXPECT_NEAR(c.getX0(), 0.0, 1e-9);
    EXPECT_NEAR(c.getGamma(), 1.0 / std::sqrt(3.0), 1e-9);
}

// Scaling and shifting the data scales and shifts the fit. Unfixed: gamma stopped at 1e-12.
TEST(FitRules, CauchyFitFollowsTheScale) {
    std::mt19937 rng(7);
    const Data data = stats::CauchyDistribution(0.25, 1.5).sample(rng, 501);
    stats::CauchyDistribution base;
    base.fit(data);
    EXPECT_NEAR(base.getGamma(), 1.5, 0.3);
    for (const double s : {0x1p-400, 0x1p-50, 0x1p60, 0x1p400}) {
        Data scaled = data;
        for (double& x : scaled)
            x *= s;
        stats::CauchyDistribution c;
        c.fit(scaled);
        EXPECT_EQ(c.getX0(), base.getX0() * s) << s;
        EXPECT_EQ(c.getGamma(), base.getGamma() * s) << s;
    }
}

// Counts with no more variance than their mean have no finite r: the limit is Poisson. The fit
// returns r = 1e6 * max(1, mean). Unfixed: r where the search stopped, 605,069 for twenty 5s and
// 3,062,068 for two thousand.
// Multiplying the data by a power of two multiplies the scale estimates by it and leaves the
// shapes. Unfixed, squares of the data over- or underflowed: at 2^-900 Logistic returned a scale
// 1e184 times too large and Erlang k = 2^31 − 1, at 2^900 k = 1, and Gumbel threw.
TEST(FitRules, FitsFollowTheUnitsOfTheData) {
    std::mt19937 rng(3);
    const Data logistic = stats::LogisticDistribution(0.7, 1.3).sample(rng, 500);
    const Data erlang = stats::ErlangDistribution(3, 1.3).sample(rng, 500);
    const Data gumbel = stats::GumbelDistribution(0.7, 1.3).sample(rng, 500);
    const auto times = [](Data x, double unit) {
        for (double& v : x)
            v *= unit;
        return x;
    };
    stats::LogisticDistribution l1, l;
    stats::ErlangDistribution e1, e;
    stats::GumbelDistribution g1, g;
    l1.fit(logistic);
    e1.fit(erlang);
    g1.fit(gumbel);
    EXPECT_EQ(e1.getK(), 3);
    for (const int power : {-900, -600, -60, 60, 600, 900}) {
        const double unit = std::ldexp(1.0, power);
        l.fit(times(logistic, unit));
        EXPECT_NEAR(l.getMu() / unit, l1.getMu(), 1e-13) << power;
        EXPECT_NEAR(l.getS() / unit, l1.getS(), 1e-12) << power;
        e.fit(times(erlang, unit));
        EXPECT_EQ(e.getK(), e1.getK()) << power;
        EXPECT_NEAR(e.getLambda() * unit, e1.getLambda(), 1e-13) << power;
        g.fit(times(gumbel, unit));
        EXPECT_NEAR(g.getMu() / unit, g1.getMu(), 1e-13) << power;
        EXPECT_NEAR(g.getBeta() / unit, g1.getBeta(), 1e-13) << power;
    }
    // Scales the class accepts, which the fit refused below 1e-30.
    stats::RayleighDistribution r1, r;
    r1.fit(erlang);
    r.fit(times(erlang, 0x1p-400));
    EXPECT_EQ(r.getSigma() / 0x1p-400, r1.getSigma());
}

// Erlang's variance was E[x²] − E[x]², which keeps few digits at a small relative spread: k was
// 32 off here.
TEST(FitRules, ErlangShapeComesFromTheDeviations) {
    stats::ErlangDistribution e;
    const double d = (0x1p26 + 1.0) * 0x1p-41;  // mean 1, variance d²
    e.fit({1.0 - d, 1.0 + d});
    EXPECT_EQ(e.getK(), static_cast<int>(std::round(1.0 / (d * d))));
}

TEST(FitRules, NegativeBinomialStopsAtThePoissonLimit) {
    const auto repeat = [](const Data& pattern, int times) {
        Data data;
        for (int i = 0; i < times; ++i)
            data.insert(data.end(), pattern.begin(), pattern.end());
        return data;
    };
    for (const Data& pattern : {Data{5.0}, Data{4.0, 5.0, 6.0}, Data{0.0, 1.0}, Data{1.0, 3.0},
                                Data{100.0}, Data{99990.0, 100010.0}}) {
        double mean = 0.0;
        for (const double x : pattern)
            mean += x / static_cast<double>(pattern.size());
        for (const int times : {1, 20, 2000}) {
            stats::NegativeBinomialDistribution nb;
            nb.fit(repeat(pattern, times));
            EXPECT_EQ(nb.getR(), 1e6 * std::max(1.0, mean)) << mean << " x" << times;
            EXPECT_NEAR(nb.getMean(), mean, 1e-9 * mean);
            EXPECT_NEAR(nb.getVariance(), mean, 2e-6 * mean);
            const double k = std::round(mean);
            const double poisson = stats::PoissonDistribution(mean).getProbability(k);
            EXPECT_NEAR(nb.getProbability(k), poisson, 1e-5 * poisson);
        }
    }

    // More variance than the mean, and r well inside the limit: the score equation's root.
    stats::NegativeBinomialDistribution nb;
    nb.fit(repeat({0.0, 1.0, 2.0, 9.0, 3.0, 14.0}, 5));
    EXPECT_NEAR(nb.getR(), 0.9166555721313292, 1e-9);
}

// A batch fits every dataset it can and names the first it cannot. Unfixed: the rest of the failing
// chunk kept its old values, and the message named only the chunk.
TEST(FitRules, BatchFitTriesEveryDatasetAndNamesTheFirstFailure) {
    for (const std::size_t n : {std::size_t{4}, std::size_t{64}}) {  // serial and pooled
        std::vector<Data> datasets;
        for (std::size_t i = 0; i < n; ++i)
            datasets.push_back({static_cast<double>(i) - 1.0, static_cast<double>(i) + 1.0});
        const std::size_t first = n / 4, second = n - 2;
        datasets[first] = Data(5, 2.0);
        datasets[second] = {};

        std::vector<stats::GaussianDistribution> results(n, stats::GaussianDistribution(-7.0, 3.0));
        std::string message;
        try {
            stats::GaussianDistribution::parallelBatchFit(datasets, results);
        } catch (const std::runtime_error& e) {
            message = e.what();
        }
        EXPECT_NE(message.find("2 of " + std::to_string(n) + " datasets failed"), std::string::npos)
            << message;
        EXPECT_NE(message.find("dataset " + std::to_string(first) + ": "), std::string::npos)
            << message;
        for (std::size_t i = 0; i < n; ++i) {
            const bool failed = i == first || i == second;
            EXPECT_EQ(results[i].getMean(), failed ? -7.0 : static_cast<double>(i))
                << "dataset " << i << " of " << n;
        }

        datasets[first] = datasets[second] = {0.0, 2.0};
        EXPECT_NO_THROW(stats::GaussianDistribution::parallelBatchFit(datasets, results));
    }
}

}  // namespace
