/**
 * @file test_distribution_api.cpp
 * @brief The interface all 27 distributions share, each held to the same checks.
 *
 * - Name, parameter count, discrete or continuous.
 * - == and != see every parameter, to the last bit.
 * - isApproximatelyEqual sees every parameter, at any scale.
 * - Every setter, in its throwing and its trySet form, leaves what a new object with those
 *   parameters is, whatever the cache held; a refused value changes nothing.
 * - Mode, median, entropy and the first four moments against mpmath (30 digits or more; entropy and
 *   moments by quadrature or summation).
 * - sample(), one value at a time and a vector, follows the CDF.
 *
 * Copies, moves and reset() are in test_copy_move_cache.cpp, the text format in
 * test_text_format.cpp, and each distribution's values in its own test_<name>_enhanced.cpp.
 */
#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stats;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
const double kNaN = std::numeric_limits<double>::quiet_NaN();

template <typename D>
struct Change {
    std::string what;
    void (*set)(D&);
    bool (*trySet)(D&);  // true when accepted
    D after;
};

template <typename D>
struct Refusal {
    std::string what;
    void (*set)(D&);
    bool (*trySet)(D&);
};

template <typename D>
struct Api {
    std::string name;
    int parameters;
    bool discrete;
    D start;
    double mode, median, entropy;
    std::vector<double> probes;  // in the support
    std::vector<Change<D>> changes;
    std::vector<Refusal<D>> refusals;
};

#define SETTERS(D, NAME, ARGS)                                                                     \
    #NAME #ARGS, [](D& d) { d.set##NAME ARGS; }, [](D& d) { return d.trySet##NAME ARGS.isOk(); }
#define CHANGE(D, NAME, ARGS, ...)                                                                 \
    Change<D> {                                                                                    \
        SETTERS(D, NAME, ARGS), D(__VA_ARGS__)                                                     \
    }
#define REFUSE(D, NAME, ARGS)                                                                      \
    Refusal<D> {                                                                                   \
        SETTERS(D, NAME, ARGS)                                                                     \
    }

bool same(double a, double b) {
    return a == b || (std::isnan(a) && std::isnan(b));
}

template <typename D>
void expectIs(const D& got, const D& want, const std::vector<double>& probes,
              const std::string& what) {
    EXPECT_EQ(got.toString(), want.toString()) << what;
    EXPECT_TRUE(got == want) << what;
    EXPECT_FALSE(got != want) << what;
    for (double x : probes) {
        EXPECT_TRUE(same(got.getProbability(x), want.getProbability(x))) << what << " pdf " << x;
        EXPECT_TRUE(same(got.getLogProbability(x), want.getLogProbability(x)))
            << what << " logpdf " << x;
        EXPECT_TRUE(same(got.getCumulativeProbability(x), want.getCumulativeProbability(x)))
            << what << " cdf " << x;
    }
    // The batch kernels read cached values that the scalar functions of some classes do not.
    std::vector<double> xs(21);  // vector body and scalar tail on every tier
    for (std::size_t i = 0; i < xs.size(); ++i)
        xs[i] = probes[i % probes.size()];
    detail::PerformanceHint simd;
    simd.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
    std::vector<double> a(xs.size()), b(xs.size());
    const auto compare = [&](const char* op, auto&& batch) {
        batch(got, std::span<double>(a));
        batch(want, std::span<double>(b));
        EXPECT_TRUE(std::equal(a.begin(), a.end(), b.begin(), same)) << what << " batch " << op;
    };
    const std::span<const double> in(xs);
    compare("pdf", [&](const D& d, std::span<double> out) { d.getProbability(in, out, simd); });
    compare("logpdf",
            [&](const D& d, std::span<double> out) { d.getLogProbability(in, out, simd); });
    compare("cdf",
            [&](const D& d, std::span<double> out) { d.getCumulativeProbability(in, out, simd); });
    EXPECT_TRUE(same(got.getQuantile(0.3), want.getQuantile(0.3))) << what << " quantile";
    EXPECT_TRUE(same(got.getMean(), want.getMean())) << what << " mean";
    EXPECT_TRUE(same(got.getVariance(), want.getVariance())) << what << " variance";
    EXPECT_TRUE(same(got.getSkewness(), want.getSkewness())) << what << " skewness";
    EXPECT_TRUE(same(got.getKurtosis(), want.getKurtosis())) << what << " kurtosis";
    EXPECT_TRUE(same(got.getMode(), want.getMode())) << what << " mode";
    EXPECT_TRUE(same(got.getMedian(), want.getMedian())) << what << " median";
    EXPECT_TRUE(same(got.getEntropy(), want.getEntropy())) << what << " entropy";
}

void expectClose(double got, double want, const std::string& what) {
    EXPECT_NEAR(got, want, 2e-15 + 1e-13 * std::abs(want)) << what;
}

// The largest distance between the sample's distribution function and the CDF, or infinity when a
// value has no density. Values are ordered by their CDF, because the von Mises CDF starts at
// mu - pi and its sampler returns angles in (-pi, pi].
template <typename D>
double distanceFromCdf(const D& d, const std::vector<double>& sample) {
    std::vector<double> cdf;
    cdf.reserve(sample.size());
    for (double x : sample) {
        const double f = d.getCumulativeProbability(x);
        if (!(d.getProbability(x) > 0.0) || std::isnan(f))
            return kInf;
        cdf.push_back(f);
    }
    std::sort(cdf.begin(), cdf.end());
    const double n = static_cast<double>(cdf.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < cdf.size(); ++i) {
        if (i + 1 == cdf.size() || cdf[i + 1] != cdf[i])
            worst = std::max(worst, std::abs(static_cast<double>(i + 1) / n - cdf[i]));
    }
    return worst;
}

template <typename D>
void check(const Api<D>& api) {
    const D& start = api.start;
    EXPECT_EQ(start.getDistributionName(), api.name);
    EXPECT_EQ(start.getNumParameters(), api.parameters);
    EXPECT_EQ(start.isDiscrete(), api.discrete);

    EXPECT_TRUE(start == start);
    EXPECT_TRUE(start == D(start));
    EXPECT_TRUE(start.isApproximatelyEqual(D(start)));
    for (const auto& c : api.changes) {
        EXPECT_FALSE(start == c.after) << c.what;
        EXPECT_TRUE(start != c.after) << c.what;
        EXPECT_FALSE(c.after == start) << c.what;
        EXPECT_FALSE(start.isApproximatelyEqual(c.after)) << c.what;
        EXPECT_FALSE(c.after.isApproximatelyEqual(start)) << c.what;
    }

    for (const auto& c : api.changes) {
        D a = start;
        (void)a.getProbability(api.probes[0]);  // fill the cache
        c.set(a);
        expectIs(a, c.after, api.probes, "set" + c.what);
        D b = start;
        (void)b.getProbability(api.probes[0]);
        EXPECT_TRUE(c.trySet(b)) << c.what;
        expectIs(b, c.after, api.probes, "trySet" + c.what);
    }
    for (const auto& r : api.refusals) {
        D a = start;
        EXPECT_THROW(r.set(a), std::invalid_argument) << r.what;
        expectIs(a, start, api.probes, "refused set" + r.what);
        D b = start;
        EXPECT_FALSE(r.trySet(b)) << r.what;
        expectIs(b, start, api.probes, "refused trySet" + r.what);
    }

    expectClose(start.getMode(), api.mode, "mode");
    expectClose(start.getMedian(), api.median, "median");
    expectClose(start.getEntropy(), api.entropy, "entropy");

    // 3 / sqrt(n): a right sampler exceeds it once in 3e7 (Kolmogorov).
    constexpr std::size_t n = 20000;
    const double limit = 3.0 / std::sqrt(static_cast<double>(n));
    std::mt19937 rng(42);
    const std::vector<double> together = start.sample(rng, n);
    ASSERT_EQ(together.size(), n);
    EXPECT_LE(distanceFromCdf(start, together), limit) << "sample(rng, n)";
    std::vector<double> single(n);
    for (double& x : single)
        x = start.sample(rng);
    EXPECT_LE(distanceFromCdf(start, single), limit) << "sample(rng)";
}

}  // namespace

TEST(DistributionApi, Gaussian) {
    using D = GaussianDistribution;
    check<D>({"Gaussian",
              2,
              false,
              D(5.0, 2.0),
              5.0,
              5.0,
              2.1120857137646180512,
              {-1.0, 4.0, 7.0},
              {CHANGE(D, Mean, (1.0), 1.0, 2.0), CHANGE(D, StandardDeviation, (3.0), 5.0, 3.0),
               CHANGE(D, Parameters, (-1.0, 0.5), -1.0, 0.5)},
              {REFUSE(D, Mean, (kNaN)), REFUSE(D, Mean, (kInf)),
               REFUSE(D, StandardDeviation, (0.0)), REFUSE(D, StandardDeviation, (-1.0)),
               REFUSE(D, StandardDeviation, (kNaN)), REFUSE(D, StandardDeviation, (kInf)),
               REFUSE(D, Parameters, (1.0, -1.0)), REFUSE(D, Parameters, (kNaN, 1.0))}});
}

TEST(DistributionApi, Exponential) {
    using D = ExponentialDistribution;
    check<D>({"Exponential",
              1,
              false,
              D(2.5),
              0.0,
              0.27725887222397812377,
              0.083709268125844934816,
              {0.1, 1.0, 3.0},
              {CHANGE(D, Lambda, (0.4), 0.4), CHANGE(D, Parameters, (4.0), 4.0)},
              {REFUSE(D, Lambda, (0.0)), REFUSE(D, Lambda, (-1.0)), REFUSE(D, Lambda, (kNaN)),
               REFUSE(D, Lambda, (kInf)), REFUSE(D, Parameters, (-1.0))}});
}

TEST(DistributionApi, Uniform) {
    using D = UniformDistribution;
    check<D>({"Uniform",
              2,
              false,
              D(-2.0, 3.0),
              0.5,
              0.5,
              1.6094379124341003746,
              {0.1, 0.5, 0.9},
              {CHANGE(D, LowerBound, (-1.0), -1.0, 3.0), CHANGE(D, UpperBound, (1.0), -2.0, 1.0),
               CHANGE(D, Parameters, (0.0, 1.0), 0.0, 1.0)},
              {REFUSE(D, LowerBound, (3.0)), REFUSE(D, LowerBound, (kNaN)),
               REFUSE(D, UpperBound, (-2.0)), REFUSE(D, UpperBound, (kInf)),
               REFUSE(D, Parameters, (2.0, 1.0)), REFUSE(D, Parameters, (0.0, kNaN))}});
    D d(-2.0, 3.0);
    d.setBounds(0.0, 1.0);
    expectIs(d, D(0.0, 1.0), {0.1, 0.5, 0.9}, "setBounds");
    EXPECT_THROW(d.setBounds(2.0, 1.0), std::invalid_argument);
    expectIs(d, D(0.0, 1.0), {0.1, 0.5, 0.9}, "refused setBounds");
}

TEST(DistributionApi, Poisson) {
    using D = PoissonDistribution;
    check<D>({"Poisson",
              1,
              true,
              D(7.5),
              7.0,
              7.0,
              2.4143359803719209568,
              {0.0, 2.0, 7.0, 12.0},
              {CHANGE(D, Lambda, (1.0), 1.0), CHANGE(D, Parameters, (30.0), 30.0)},
              {REFUSE(D, Lambda, (0.0)), REFUSE(D, Lambda, (-1.0)), REFUSE(D, Lambda, (kNaN)),
               REFUSE(D, Lambda, (kInf)), REFUSE(D, Parameters, (-1.0))}});
}

TEST(DistributionApi, Discrete) {
    using D = DiscreteDistribution;
    check<D>({"Discrete",
              2,
              true,
              D(2, 20),
              11.0,
              11.0,
              2.94443897916644046,
              {2.0, 3.0, 5.0},
              {CHANGE(D, LowerBound, (4), 4, 20), CHANGE(D, UpperBound, (9), 2, 9),
               CHANGE(D, Bounds, (0, 5), 0, 5), CHANGE(D, Parameters, (1, 6), 1, 6)},
              {REFUSE(D, LowerBound, (21)), REFUSE(D, UpperBound, (1)), REFUSE(D, Bounds, (5, 4)),
               REFUSE(D, Parameters, (5, 4))}});
}

TEST(DistributionApi, Gamma) {
    using D = GammaDistribution;
    check<D>({"Gamma",
              2,
              false,
              D(2.0, 1.0),
              1.0,
              1.6783469900166606534,
              1.5772156649015328606,
              {0.2, 1.0, 2.5, 6.0},
              {CHANGE(D, Alpha, (0.5), 0.5, 1.0), CHANGE(D, Beta, (3.0), 2.0, 3.0),
               CHANGE(D, Parameters, (4.0, 0.5), 4.0, 0.5)},
              {REFUSE(D, Alpha, (0.0)), REFUSE(D, Alpha, (-3.0)), REFUSE(D, Alpha, (kNaN)),
               REFUSE(D, Alpha, (kInf)), REFUSE(D, Beta, (0.0)), REFUSE(D, Beta, (kNaN)),
               REFUSE(D, Beta, (kInf)), REFUSE(D, Parameters, (2.0, -1.0))}});
}

TEST(DistributionApi, ChiSquared) {
    using D = ChiSquaredDistribution;
    check<D>(
        {"ChiSquared",
         1,
         false,
         D(5.0),
         3.0,
         4.3514601910955273172,
         2.4230950900649996882,
         {0.2, 1.0, 4.0, 9.0},
         {CHANGE(D, K, (1.0), 1.0), CHANGE(D, DegreesOfFreedom, (3.0), 3.0),
          CHANGE(D, Parameters, (8.0), 8.0)},
         {REFUSE(D, K, (0.0)), REFUSE(D, K, (-5.0)), REFUSE(D, K, (kNaN)), REFUSE(D, K, (kInf)),
          REFUSE(D, DegreesOfFreedom, (-1.0)), REFUSE(D, Parameters, (-1.0))}});
}

TEST(DistributionApi, StudentT) {
    using D = StudentTDistribution;
    check<D>(
        {"StudentT",
         1,
         false,
         D(4.0),
         0.0,
         0.0,
         1.6817600168786663564,
         {-3.0, -0.5, 0.0, 2.0},
         {CHANGE(D, Nu, (30.0), 30.0), CHANGE(D, DegreesOfFreedom, (3.0), 3.0),
          CHANGE(D, Parameters, (8.0), 8.0)},
         {REFUSE(D, Nu, (0.0)), REFUSE(D, Nu, (-1.0)), REFUSE(D, Nu, (kNaN)), REFUSE(D, Nu, (kInf)),
          REFUSE(D, DegreesOfFreedom, (-1.0)), REFUSE(D, Parameters, (-1.0))}});
}

TEST(DistributionApi, Beta) {
    using D = BetaDistribution;
    check<D>({"Beta",
              2,
              false,
              D(2.0, 5.0),
              0.2,
              0.26444998329565996232,
              -0.48453071499548870875,
              {0.05, 0.3, 0.6, 0.9},
              {CHANGE(D, Alpha, (0.5), 0.5, 5.0), CHANGE(D, Beta, (1.5), 2.0, 1.5),
               CHANGE(D, Parameters, (3.0, 4.0), 3.0, 4.0)},
              {REFUSE(D, Alpha, (0.0)), REFUSE(D, Alpha, (kNaN)), REFUSE(D, Alpha, (kInf)),
               REFUSE(D, Beta, (-1.0)), REFUSE(D, Beta, (kNaN)), REFUSE(D, Beta, (kInf)),
               REFUSE(D, Parameters, (2.0, 0.0))}});
}

TEST(DistributionApi, LogNormal) {
    using D = LogNormalDistribution;
    check<D>(
        {"LogNormal",
         2,
         false,
         D(1.0, 0.5),
         2.1170000166126746685,
         2.7182818284590452354,
         1.7257913526447274324,
         {0.5, 1.5, 3.0, 8.0},
         {CHANGE(D, Mu, (0.0), 0.0, 0.5), CHANGE(D, Sigma, (1.0), 1.0, 1.0),
          CHANGE(D, Parameters, (-1.0, 2.0), -1.0, 2.0)},
         {REFUSE(D, Mu, (kNaN)), REFUSE(D, Mu, (kInf)), REFUSE(D, Sigma, (0.0)),
          REFUSE(D, Sigma, (kNaN)), REFUSE(D, Sigma, (kInf)), REFUSE(D, Parameters, (0.0, -1.0))}});
}

TEST(DistributionApi, Pareto) {
    using D = ParetoDistribution;
    check<D>({"Pareto",
              2,
              false,
              D(3.0, 1.5),
              3.0,
              4.7622031559045984243,
              2.3598138472266119761,
              {3.5, 4.0, 10.0},
              {CHANGE(D, Scale, (1.0), 1.0, 1.5), CHANGE(D, Alpha, (2.5), 3.0, 2.5),
               CHANGE(D, Parameters, (2.0, 5.0), 2.0, 5.0)},
              {REFUSE(D, Scale, (0.0)), REFUSE(D, Scale, (kNaN)), REFUSE(D, Scale, (kInf)),
               REFUSE(D, Alpha, (-1.0)), REFUSE(D, Alpha, (kNaN)), REFUSE(D, Alpha, (kInf)),
               REFUSE(D, Parameters, (1.0, 0.0))}});
}

TEST(DistributionApi, Weibull) {
    using D = WeibullDistribution;
    check<D>({"Weibull",
              2,
              false,
              D(1.5, 2.0),
              0.96149971353827225488,
              1.5664395375493026787,
              1.4800872940856252143,
              {0.2, 1.0, 2.0, 4.0},
              {CHANGE(D, Shape, (0.7), 0.7, 2.0), CHANGE(D, Scale, (0.5), 1.5, 0.5),
               CHANGE(D, Parameters, (3.0, 1.0), 3.0, 1.0)},
              {REFUSE(D, Shape, (-1.0)), REFUSE(D, Shape, (kNaN)), REFUSE(D, Shape, (kInf)),
               REFUSE(D, Scale, (0.0)), REFUSE(D, Scale, (kNaN)), REFUSE(D, Scale, (kInf)),
               REFUSE(D, Parameters, (1.0, -1.0))}});
}

TEST(DistributionApi, Rayleigh) {
    using D = RayleighDistribution;
    check<D>({"Rayleigh",
              1,
              false,
              D(2.0),
              2.0,
              2.354820045030949382,
              1.635181422730739085,
              {0.2, 1.0, 2.0, 5.0},
              {CHANGE(D, Sigma, (0.5), 0.5), CHANGE(D, Parameters, (3.0), 3.0)},
              {REFUSE(D, Sigma, (0.0)), REFUSE(D, Sigma, (-1.0)), REFUSE(D, Sigma, (kNaN)),
               REFUSE(D, Sigma, (kInf)), REFUSE(D, Parameters, (-1.0))}});
}

TEST(DistributionApi, VonMises) {
    using D = VonMisesDistribution;
    check<D>(
        {"VonMises",
         2,
         false,
         D(0.5, 3.0),
         0.5,
         0.5,
         0.99322880635325281787,
         {-2.0, 0.0, 0.5, 2.5},
         {CHANGE(D, Mu, (-1.0), -1.0, 3.0), CHANGE(D, Kappa, (0.5), 0.5, 0.5),
          CHANGE(D, Parameters, (1.0, 8.0), 1.0, 8.0)},
         {REFUSE(D, Mu, (kNaN)), REFUSE(D, Mu, (kInf)), REFUSE(D, Kappa, (-1.0)),
          REFUSE(D, Kappa, (kNaN)), REFUSE(D, Kappa, (kInf)), REFUSE(D, Parameters, (0.0, -1.0))}});
}

TEST(DistributionApi, Binomial) {
    using D = BinomialDistribution;
    check<D>({"Binomial",
              2,
              true,
              D(20, 0.3),
              6.0,
              6.0,
              2.1325386416614885996,
              {0.0, 2.0, 4.0, 5.0},
              {CHANGE(D, N, (8), 8, 0.3), CHANGE(D, P, (0.8), 20, 0.8),
               CHANGE(D, Parameters, (5, 0.6), 5, 0.6)},
              {REFUSE(D, N, (-1)), REFUSE(D, P, (-0.1)), REFUSE(D, P, (1.5)), REFUSE(D, P, (kNaN)),
               REFUSE(D, Parameters, (5, 2.0))}});
}

TEST(DistributionApi, NegativeBinomial) {
    using D = NegativeBinomialDistribution;
    check<D>({"NegativeBinomial",
              2,
              true,
              D(5.0, 0.3),
              9.0,
              11.0,
              3.1753593643406167054,
              {0.0, 2.0, 6.0, 15.0},
              {CHANGE(D, R, (2.5), 2.5, 0.3), CHANGE(D, P, (0.8), 5.0, 0.8),
               CHANGE(D, Parameters, (1.0, 0.5), 1.0, 0.5)},
              {REFUSE(D, R, (0.0)), REFUSE(D, R, (kNaN)), REFUSE(D, R, (kInf)), REFUSE(D, P, (0.0)),
               REFUSE(D, P, (1.5)), REFUSE(D, P, (kNaN)), REFUSE(D, Parameters, (1.0, -0.5))}});
}

TEST(DistributionApi, Geometric) {
    using D = GeometricDistribution;
    check<D>({"Geometric",
              1,
              true,
              D(0.2),
              0.0,
              3.0,
              2.5020121176909400623,
              {0.0, 1.0, 3.0, 8.0},
              {CHANGE(D, P, (0.9), 0.9), CHANGE(D, Parameters, (0.5), 0.5)},
              {REFUSE(D, P, (0.0)), REFUSE(D, P, (1.5)), REFUSE(D, P, (kNaN)), REFUSE(D, P, (kInf)),
               REFUSE(D, Parameters, (-0.5))}});
}

TEST(DistributionApi, Bernoulli) {
    using D = BernoulliDistribution;
    check<D>({"Bernoulli",
              1,
              true,
              D(0.2),
              0.0,
              0.0,
              0.5004024235381878518,
              {0.0, 1.0},
              {CHANGE(D, P, (0.9), 0.9), CHANGE(D, Parameters, (0.6), 0.6)},
              {REFUSE(D, P, (-0.1)), REFUSE(D, P, (1.5)), REFUSE(D, P, (kNaN)),
               REFUSE(D, P, (kInf)), REFUSE(D, Parameters, (-0.5))}});
}

TEST(DistributionApi, Laplace) {
    using D = LaplaceDistribution;
    check<D>({"Laplace",
              2,
              false,
              D(1.0, 2.0),
              1.0,
              1.0,
              2.3862943611198906188,
              {-3.0, 0.0, 1.0, 4.0},
              {CHANGE(D, Mu, (-2.0), -2.0, 2.0), CHANGE(D, B, (0.5), 1.0, 0.5),
               CHANGE(D, Parameters, (3.0, 1.0), 3.0, 1.0)},
              {REFUSE(D, Mu, (kNaN)), REFUSE(D, Mu, (kInf)), REFUSE(D, B, (0.0)),
               REFUSE(D, B, (kNaN)), REFUSE(D, B, (kInf)), REFUSE(D, Parameters, (0.0, -1.0))}});
}

TEST(DistributionApi, Cauchy) {
    using D = CauchyDistribution;
    check<D>(
        {"Cauchy",
         2,
         false,
         D(1.0, 2.0),
         1.0,
         1.0,
         3.2241714275292361024,
         {-3.0, 0.0, 1.0, 5.0},
         {CHANGE(D, X0, (-3.0), -3.0, 2.0), CHANGE(D, Gamma, (0.5), 1.0, 0.5),
          CHANGE(D, Parameters, (4.0, 1.0), 4.0, 1.0)},
         {REFUSE(D, X0, (kNaN)), REFUSE(D, X0, (kInf)), REFUSE(D, Gamma, (0.0)),
          REFUSE(D, Gamma, (kNaN)), REFUSE(D, Gamma, (kInf)), REFUSE(D, Parameters, (0.0, -1.0))}});
}

TEST(DistributionApi, Logistic) {
    using D = LogisticDistribution;
    check<D>({"Logistic",
              2,
              false,
              D(1.0, 2.0),
              1.0,
              1.0,
              2.6931471805599453094,
              {-3.0, 0.0, 1.0, 4.0},
              {CHANGE(D, Mu, (-2.0), -2.0, 2.0), CHANGE(D, S, (0.5), 1.0, 0.5),
               CHANGE(D, Parameters, (3.0, 1.0), 3.0, 1.0)},
              {REFUSE(D, Mu, (kNaN)), REFUSE(D, Mu, (kInf)), REFUSE(D, S, (0.0)),
               REFUSE(D, S, (kNaN)), REFUSE(D, S, (kInf)), REFUSE(D, Parameters, (0.0, -1.0))}});
}

TEST(DistributionApi, Gumbel) {
    using D = GumbelDistribution;
    check<D>({"Gumbel",
              2,
              false,
              D(1.0, 2.0),
              1.0,
              1.733025841163328654,
              2.27036284546147817,
              {-2.0, 0.0, 1.0, 4.0},
              {CHANGE(D, Mu, (-2.0), -2.0, 2.0), CHANGE(D, Beta, (0.5), 1.0, 0.5),
               CHANGE(D, Parameters, (3.0, 1.0), 3.0, 1.0)},
              {REFUSE(D, Mu, (kNaN)), REFUSE(D, Mu, (kInf)), REFUSE(D, Beta, (0.0)),
               REFUSE(D, Beta, (-3.0)), REFUSE(D, Beta, (kNaN)), REFUSE(D, Beta, (kInf)),
               REFUSE(D, Parameters, (0.0, -1.0))}});
}

TEST(DistributionApi, HalfNormal) {
    using D = HalfNormalDistribution;
    check<D>({"HalfNormal",
              1,
              false,
              D(2.0),
              0.0,
              1.3489795003921634864,
              1.4189385332046727418,
              {0.1, 0.5, 1.5, 4.0},
              {CHANGE(D, Sigma, (0.5), 0.5), CHANGE(D, Parameters, (3.0), 3.0)},
              {REFUSE(D, Sigma, (0.0)), REFUSE(D, Sigma, (-1.0)), REFUSE(D, Sigma, (kNaN)),
               REFUSE(D, Sigma, (kInf)), REFUSE(D, Parameters, (-1.0))}});
}

TEST(DistributionApi, TruncatedNormal) {
    using D = TruncatedNormalDistribution;
    check<D>(
        {"TruncatedNormal",
         4,
         false,
         D(1.0, 2.0, -1.0, 4.0),
         1.0,
         1.2307397712562412217,
         1.5749787701262734659,
         {-0.4, 0.5, 1.5, 2.9},
         {CHANGE(D, Mu, (0.0), 0.0, 2.0, -1.0, 4.0), CHANGE(D, Sigma, (1.0), 1.0, 1.0, -1.0, 4.0),
          CHANGE(D, LowerBound, (-0.5), 1.0, 2.0, -0.5, 4.0),
          CHANGE(D, UpperBound, (3.0), 1.0, 2.0, -1.0, 3.0),
          CHANGE(D, Parameters, (0.0, 1.0, -0.5, 3.0), 0.0, 1.0, -0.5, 3.0)},
         {REFUSE(D, Mu, (kNaN)), REFUSE(D, Mu, (kInf)), REFUSE(D, Sigma, (0.0)),
          REFUSE(D, Sigma, (kNaN)), REFUSE(D, Sigma, (kInf)), REFUSE(D, LowerBound, (4.0)),
          REFUSE(D, LowerBound, (kNaN)), REFUSE(D, UpperBound, (-1.0)),
          REFUSE(D, UpperBound, (kNaN)), REFUSE(D, Parameters, (0.0, 1.0, 2.0, 1.0))}});
}

TEST(DistributionApi, Erlang) {
    using D = ErlangDistribution;
    check<D>(
        {"Erlang",
         2,
         false,
         D(3, 2.0),
         1.0,
         1.337030156861780159,
         1.1544313298030657212,
         {0.2, 1.0, 2.5, 6.0},
         {CHANGE(D, K, (1), 1, 2.0), CHANGE(D, Lambda, (0.5), 3, 0.5),
          CHANGE(D, Parameters, (5, 1.0), 5, 1.0)},
         {REFUSE(D, K, (0)), REFUSE(D, K, (-5)), REFUSE(D, Lambda, (0.0)),
          REFUSE(D, Lambda, (kNaN)), REFUSE(D, Lambda, (kInf)), REFUSE(D, Parameters, (2, -1.0))}});
}

TEST(DistributionApi, FisherF) {
    using D = FDistribution;
    check<D>(
        {"FisherF",
         2,
         false,
         D(5.0, 10.0),
         0.5,
         0.9319331608510479452,
         1.1307598049090604269,
         {0.2, 1.0, 2.5, 5.0},
         {CHANGE(D, D1, (3.0), 3.0, 10.0), CHANGE(D, D2, (20.0), 5.0, 20.0),
          CHANGE(D, Parameters, (1.0, 1.0), 1.0, 1.0)},
         {REFUSE(D, D1, (0.0)), REFUSE(D, D1, (kNaN)), REFUSE(D, D1, (kInf)), REFUSE(D, D2, (-3.0)),
          REFUSE(D, D2, (kNaN)), REFUSE(D, D2, (kInf)), REFUSE(D, Parameters, (1.0, 0.0))}});
}

TEST(DistributionApi, InverseGamma) {
    using D = InverseGammaDistribution;
    check<D>({"InverseGamma",
              2,
              false,
              D(3.0, 2.0),
              0.5,
              0.74792628638022429618,
              0.69515702072602206126,
              {0.2, 0.7, 1.5, 4.0},
              {CHANGE(D, Alpha, (1.0), 1.0, 2.0), CHANGE(D, Beta, (1.0), 3.0, 1.0),
               CHANGE(D, Parameters, (5.0, 0.5), 5.0, 0.5)},
              {REFUSE(D, Alpha, (0.0)), REFUSE(D, Alpha, (kNaN)), REFUSE(D, Alpha, (kInf)),
               REFUSE(D, Beta, (-3.0)), REFUSE(D, Beta, (kNaN)), REFUSE(D, Beta, (kInf)),
               REFUSE(D, Parameters, (1.0, 0.0))}});
}

namespace {

template <typename D>
void checkMoments(const D& d, double mean, double variance, double skewness, double kurtosis) {
    SCOPED_TRACE(d.toString());
    const auto close = [](double got, double want, const char* what) {
        if (std::isnan(want))
            EXPECT_TRUE(std::isnan(got)) << what << " " << got;
        else
            expectClose(got, want, what);
    };
    close(d.getMean(), mean, "mean");
    close(d.getVariance(), variance, "variance");
    close(d.getSkewness(), skewness, "skewness");
    close(d.getKurtosis(), kurtosis, "excess kurtosis");
}

// Every way to give a distribution its parameters refuses these.
template <typename D, typename... Args>
void refuseAll(const D& start, Args... args) {
    EXPECT_TRUE(D::create(args...).isError());
    EXPECT_THROW(D(args...), std::invalid_argument);
    D d = start;
    EXPECT_THROW(d.setParameters(args...), std::invalid_argument);
    EXPECT_TRUE(d.trySetParameters(args...).isError());
    EXPECT_TRUE(d == start);
}

template <typename D>
void refuseNonFinite(double a) {
    for (double bad : {kNaN, kInf, -kInf}) {
        SCOPED_TRACE(bad);
        refuseAll(D(a), bad);
    }
}

template <typename D>
void refuseNonFinite(double a, double b) {
    for (double bad : {kNaN, kInf, -kInf}) {
        SCOPED_TRACE(bad);
        refuseAll(D(a, b), bad, b);
        refuseAll(D(a, b), a, bad);
    }
}

// Distributions are equal when their parameters are: the next double up makes them differ.
template <typename D, std::size_t N, typename Make>
void differInLastBit(const std::string& name, const std::array<double, N>& parameters, Make make) {
    const D d = make(parameters);
    EXPECT_TRUE(d == make(parameters)) << name;
    for (std::size_t i = 0; i < N; ++i) {
        if (std::isinf(parameters[i]))
            continue;
        std::array<double, N> next = parameters;
        next[i] = std::nextafter(next[i], kInf);
        const D other = make(next);
        EXPECT_FALSE(d == other) << name << ", parameter " << i;
        EXPECT_TRUE(d != other) << name << ", parameter " << i;
        EXPECT_FALSE(other == d) << name << ", parameter " << i;
        EXPECT_TRUE(d.isApproximatelyEqual(other)) << name << ", parameter " << i;
    }
}

template <typename D>
void differInLastBit(const std::string& name, double a) {
    differInLastBit<D>(name, std::array{a}, [](const auto& p) { return D(p[0]); });
}

template <typename D>
void differInLastBit(const std::string& name, double a, double b) {
    differInLastBit<D>(name, std::array{a, b}, [](const auto& p) { return D(p[0], p[1]); });
}

}  // namespace

TEST(DistributionApi, NonFiniteParametersAreRefused) {
    refuseNonFinite<BernoulliDistribution>(0.2);
    refuseNonFinite<BetaDistribution>(2.0, 5.0);
    refuseNonFinite<CauchyDistribution>(1.0, 2.0);
    refuseNonFinite<ChiSquaredDistribution>(5.0);
    refuseNonFinite<ExponentialDistribution>(2.5);
    refuseNonFinite<FDistribution>(5.0, 10.0);
    refuseNonFinite<GammaDistribution>(2.0, 1.0);
    refuseNonFinite<GaussianDistribution>(5.0, 2.0);
    refuseNonFinite<GeometricDistribution>(0.2);
    refuseNonFinite<GumbelDistribution>(1.0, 2.0);
    refuseNonFinite<HalfNormalDistribution>(2.0);
    refuseNonFinite<InverseGammaDistribution>(3.0, 2.0);
    refuseNonFinite<LaplaceDistribution>(1.0, 2.0);
    refuseNonFinite<LogisticDistribution>(1.0, 2.0);
    refuseNonFinite<LogNormalDistribution>(1.0, 0.5);
    refuseNonFinite<NegativeBinomialDistribution>(5.0, 0.3);
    refuseNonFinite<ParetoDistribution>(3.0, 1.5);
    refuseNonFinite<PoissonDistribution>(7.5);
    refuseNonFinite<RayleighDistribution>(2.0);
    refuseNonFinite<StudentTDistribution>(4.0);
    refuseNonFinite<UniformDistribution>(-2.0, 3.0);
    refuseNonFinite<VonMisesDistribution>(0.5, 3.0);
    refuseNonFinite<WeibullDistribution>(1.5, 2.0);

    // A first parameter that is an integer, and the normal whose bounds may be infinite.
    for (double bad : {kNaN, kInf, -kInf}) {
        SCOPED_TRACE(bad);
        refuseAll(BinomialDistribution(20, 0.3), 20, bad);
        refuseAll(ErlangDistribution(3, 2.0), 3, bad);
        refuseAll(TruncatedNormalDistribution(1.0, 2.0, -1.0, 4.0), bad, 2.0, -1.0, 4.0);
        refuseAll(TruncatedNormalDistribution(1.0, 2.0, -1.0, 4.0), 1.0, bad, -1.0, 4.0);
    }
    refuseAll(TruncatedNormalDistribution(1.0, 2.0, -1.0, 4.0), 1.0, 2.0, kNaN, 4.0);
    refuseAll(TruncatedNormalDistribution(1.0, 2.0, -1.0, 4.0), 1.0, 2.0, -1.0, kNaN);
}

// Quadrature of the density, or a sum over the counts, in mpmath at 40 digits; log-normal over
// log x, Pareto from its raw moments. Parameters give finite moments, except the Cauchy's, which
// do not exist. The von Mises variance and kurtosis are the circular ones its header defines.
TEST(DistributionApi, Moments) {
    checkMoments(GaussianDistribution(5.0, 2.0), 5.0, 4.0, 0.0, 0.0);
    checkMoments(ExponentialDistribution(2.5), 0.4, 0.16, 2.0, 6.0);
    checkMoments(UniformDistribution(-2.0, 3.0), 0.5, 2.0833333333333333333, 0.0, -1.2);
    checkMoments(PoissonDistribution(7.5), 7.5, 7.5, 0.3651483716701107423, 0.13333333333333333333);
    checkMoments(DiscreteDistribution(2, 20), 11.0, 30.0, 0.0, -1.2066666666666666667);
    checkMoments(GammaDistribution(2.0, 1.0), 2.0, 2.0, 1.4142135623730950488, 3.0);
    checkMoments(ChiSquaredDistribution(6.0), 6.0, 12.0, 1.154700538379251529, 2.0);
    checkMoments(StudentTDistribution(10.0), 0.0, 1.25, 0.0, 1.0);
    checkMoments(BetaDistribution(2.0, 5.0), 0.28571428571428571429, 0.025510204081632653061,
                 0.59628479399994391904, -0.12);
    checkMoments(LogNormalDistribution(1.0, 0.5), 3.080216848918031245, 2.6947581243449477175,
                 1.7501896550697181827, 5.898445673784779013);
    checkMoments(ParetoDistribution(3.0, 5.5), 3.6666666666666666667, 0.6984126984126984127,
                 4.1481649831308213376, 47.018181818181818182);
    checkMoments(WeibullDistribution(1.5, 2.0), 1.8054905859018672226, 1.5027611392557280087,
                 1.0719865728909562844, 1.3904035615957883165);
    checkMoments(RayleighDistribution(2.0), 2.5066282746310005024, 1.7168146928204135231,
                 0.63111065781893713819, 0.24508930068763806285);
    checkMoments(BinomialDistribution(20, 0.3), 6.0, 4.2, 0.19518001458970663587,
                 -0.061904761904761904762);
    checkMoments(NegativeBinomialDistribution(5.0, 0.3), 11.666666666666666667,
                 38.888888888888888889, 0.90868822250224290793, 1.2257142857142857143);
    checkMoments(GeometricDistribution(0.2), 4.0, 20.0, 2.0124611797498107268, 6.05);
    checkMoments(BernoulliDistribution(0.2), 0.2, 0.16, 1.5, 0.25);
    checkMoments(LaplaceDistribution(1.0, 2.0), 1.0, 8.0, 0.0, 3.0);
    checkMoments(CauchyDistribution(1.0, 2.0), kNaN, kNaN, kNaN, kNaN);
    checkMoments(LogisticDistribution(1.0, 2.0), 1.0, 13.159472534785811492, 0.0, 1.2);
    checkMoments(GumbelDistribution(1.0, 2.0), 2.1544313298030657212, 6.5797362673929057459,
                 1.1395470994046486575, 2.4);
    checkMoments(HalfNormalDistribution(2.0), 1.5957691216057307118, 1.4535209105296746277,
                 0.99527174643115604244, 0.86917730360597411666);
    checkMoments(TruncatedNormalDistribution(1.0, 2.0, -1.0, 4.0), 1.2903748943050523463,
                 1.6627400246295574792, 0.15828328411341411076, -0.94051446901191503865);
    checkMoments(ErlangDistribution(3, 2.0), 1.5, 0.75, 1.154700538379251529, 2.0);
    checkMoments(FDistribution(5.0, 12.0), 1.2, 1.08, 3.0792014356780040774, 24.333333333333333333);
    checkMoments(InverseGammaDistribution(6.0, 2.0), 0.4, 0.04, 2.6666666666666666667, 19.0);
    checkMoments(VonMisesDistribution(0.5, 3.0), 0.5, 0.19001470604349547294, 0.0,
                 0.81909355237380473811);
}

// The first two used the normal approximation where a sum is long, the negative binomial
// everywhere: up to 0.94 off, and negative where the variance is small. The rows lie on both sides
// of every change of method in src/count_entropy.h. mpmath, 34 digits: sums, with Euler-Maclaurin
// tails where p is tiny, and the gamma limit for p = 1e-100.
// Skewness and kurtosis were 0 wherever the variance was below 1e-30, and the F skewness where
// d1² overflowed.
TEST(DistributionApi, ShapeMomentsOfRareCounts) {
    const auto expectRatio = [](double got, double want) { EXPECT_NEAR(got / want, 1.0, 1e-14); };
    expectRatio(BinomialDistribution(4, 1e-40).getSkewness(), 5e19);
    expectRatio(BinomialDistribution(4, 1e-40).getKurtosis(), 2.5e39);
    expectRatio(BernoulliDistribution(1e-40).getSkewness(), 1e20);
    expectRatio(BernoulliDistribution(1e-40).getKurtosis(), 1e40);
    expectRatio(NegativeBinomialDistribution(1e-40, 0.5).getSkewness(), 1.5 / std::sqrt(5e-41));
    expectRatio(NegativeBinomialDistribution(1e-40, 0.5).getKurtosis(), 6.5e40);
    EXPECT_EQ(BinomialDistribution(4, 0.0).getSkewness(), 0.0);
    EXPECT_EQ(BinomialDistribution(4, 1.0).getKurtosis(), 0.0);
    // d1 → ∞: 2·√(8(d2 − 4))/(d2 − 6)
    expectRatio(FDistribution(1e300, 30.0).getSkewness(), std::sqrt(208.0) / 12.0);
}

// std::gamma_distribution spreads too widely at a large shape: Beta(1e17, 1e17) samples had 2.6
// times the right variance with Microsoft's library. Each sample here is close to normal.
TEST(DistributionApi, SamplesAtLargeShapesHaveTheRightSpread) {
    const auto check = [](const auto& d, double mean, double sd, const char* name) {
        std::mt19937 rng(1);
        constexpr int n = 20000;
        const std::vector<double> many = d.sample(rng, n);
        for (const bool batch : {true, false}) {
            double sum = 0.0, squares = 0.0;
            for (int i = 0; i < n; ++i) {
                const double x = batch ? many[static_cast<std::size_t>(i)] : d.sample(rng);
                const double z = (x - mean) / sd;
                sum += z;
                squares += z * z;
            }
            EXPECT_NEAR(sum / n, 0.0, 0.035) << name << " batch " << batch;
            EXPECT_NEAR(squares / n, 1.0, 0.05) << name << " batch " << batch;
        }
    };
    for (const double a : {2e9, 1e12, 1e17, 1e20}) {
        check(BetaDistribution(a, a), 0.5, std::sqrt(0.125 / a), "Beta");
        check(FDistribution(a, a), 1.0, std::sqrt(4.0 / a), "F");
        check(GammaDistribution(a, 1.0), a, std::sqrt(a), "Gamma");
        check(NegativeBinomialDistribution(a, 0.01), a * 0.99 / 0.01, std::sqrt(a * 0.99) / 0.01,
              "NegativeBinomial");
    }
}

TEST(DistributionApi, EntropyOfCountsAtEveryScale) {
    struct Binomial {
        int n;
        double p, entropy;
    };
    for (const Binomial& r : std::vector<Binomial>{
             {1, 0.3, 0.61086430205489345362},
             {20, 0.3, 2.1325386416614898403},
             {1000, 1e-05, 0.056086276803545621084},
             {1000, 0.5, 4.1796689086352685778},
             {1001, 1e-05, 0.056132392678374038672},
             {2000, 0.0001, 0.53537158184666909411},
             {3999, 0.5, 4.87269115185458996},
             {4001, 0.5, 4.8729411518650105378},
             {10000, 0.97, 4.2553466938469339093},
             {100000, 1e-05, 1.3048398717276951457},
             {1000000, 0.01, 6.0190754666825026731},
             {2147483647, 1e-09, 1.7452935599762690583},
             {2147483647, 0.5, 11.469572651091049085},
         }) {
        const BinomialDistribution d(r.n, r.p);
        EXPECT_NEAR(d.getEntropy(), r.entropy, 1e-12 * r.entropy) << d.toString();
        const BinomialDistribution mirrored(r.n, 1.0 - r.p);
        if (1.0 - (1.0 - r.p) == r.p) {
            EXPECT_NEAR(mirrored.getEntropy(), r.entropy, 1e-12 * r.entropy) << mirrored.toString();
        }
    }
    struct NegativeBinomial {
        double r, p, entropy;
    };
    for (const NegativeBinomial& r : std::vector<NegativeBinomial>{
             {0.5, 0.05, 3.1894970897792794017},        {1.0, 0.5, 1.3862943611198906188},
             {5.0, 0.3, 3.1753593643406167507},         {5.0, 0.99, 0.20232384111580256919},
             {100.0, 0.3, 4.7437078774691499497},       {0.001, 0.5, 0.0063455001741846097865},
             {0.5, 0.0001, 9.3065741848221974602},      {0.5, 1e-09, 20.813893708268386821},
             {0.05, 1e-06, 5.6539011640555660083},      {1.0, 1e-12, 28.631021115928048228},
             {3.0, 0.001, 8.7548334557314127497},       {40.0, 1e-05, 14.767913138229586087},
             {900.0, 0.01, 9.4199104502882931472},      {999.0, 0.5, 5.2185139597387380742},
             {1001.0, 0.5, 5.2195147107826940049},      {1001.0, 0.9, 3.8263723570340038593},
             {1000000.0, 0.999, 4.8737331312264681003}, {1000000.0, 0.01, 12.926838496906316228},
             {2.5, 1e-100, 231.98845720890962276},
         }) {
        const NegativeBinomialDistribution d(r.r, r.p);
        EXPECT_NEAR(d.getEntropy(), r.entropy, 1e-12 * r.entropy) << d.toString();
    }
    // 1 - log p for the smallest p: geometric, and its own entropy lost the 1 below p = 1e-16.
    EXPECT_NEAR(GeometricDistribution(1e-17).getEntropy(), 40.143946580898776, 1e-12);
    for (double p : {1e-300, 1e-17, 1e-9, 0.01, 0.3, 0.9, 1.0}) {
        const double want = GeometricDistribution(p).getEntropy();
        EXPECT_NEAR(NegativeBinomialDistribution(1.0, p).getEntropy(), want, 1e-12 * want) << p;
    }
    // The Poisson kept one correction term from lambda = 20: 1e-4 off there.
    struct Poisson {
        double lambda, entropy;
    };
    for (const Poisson& r : std::vector<Poisson>{{1e-300, 6.9177552789821372249e-298},
                                                 {1e-09, 2.1723265837292986037e-8},
                                                 {0.1, 0.33367699650123263254},
                                                 {1, 1.3048422422562514843},
                                                 {7.5, 2.4143359803719209568},
                                                 {20, 2.9125264001823180585},
                                                 {20.5, 2.924979905693865572},
                                                 {50, 3.3732662611702073252},
                                                 {200, 4.0676795014767309802},
                                                 {999, 4.8722324639756911924},
                                                 {1001, 4.8732326311428426304},
                                                 {100000.0, 7.175400432352286899},
                                                 {1e6, 8.3266937288534347938}}) {
        const PoissonDistribution d(r.lambda);
        EXPECT_NEAR(d.getEntropy(), r.entropy, 1e-12 * r.entropy) << d.toString();
    }
    EXPECT_EQ(BinomialDistribution(5000, 0.0).getEntropy(), 0.0);
    EXPECT_EQ(BinomialDistribution(5000, 1.0).getEntropy(), 0.0);
}

TEST(DistributionApi, EqualityIsExact) {
    differInLastBit<GaussianDistribution>("Gaussian", 0.5, 2.0);
    differInLastBit<ExponentialDistribution>("Exponential", 0.75);
    differInLastBit<UniformDistribution>("Uniform", 0.25, 0.75);
    differInLastBit<PoissonDistribution>("Poisson", 0.75);
    differInLastBit<GammaDistribution>("Gamma", 0.5, 0.75);
    differInLastBit<ChiSquaredDistribution>("ChiSquared", 0.75);
    differInLastBit<StudentTDistribution>("StudentT", 0.75);
    differInLastBit<BetaDistribution>("Beta", 0.5, 0.75);
    differInLastBit<LogNormalDistribution>("LogNormal", 0.5, 0.75);
    differInLastBit<ParetoDistribution>("Pareto", 0.5, 0.75);
    differInLastBit<WeibullDistribution>("Weibull", 0.5, 0.75);
    differInLastBit<RayleighDistribution>("Rayleigh", 0.75);
    differInLastBit<VonMisesDistribution>("VonMises", 0.5, 0.75);
    differInLastBit<NegativeBinomialDistribution>("NegativeBinomial", 0.75, 0.5);
    differInLastBit<GeometricDistribution>("Geometric", 0.5);
    differInLastBit<BernoulliDistribution>("Bernoulli", 0.5);
    differInLastBit<LaplaceDistribution>("Laplace", 0.5, 0.75);
    differInLastBit<CauchyDistribution>("Cauchy", 0.5, 0.75);
    differInLastBit<LogisticDistribution>("Logistic", 0.5, 0.75);
    differInLastBit<GumbelDistribution>("Gumbel", 0.5, 0.75);
    differInLastBit<HalfNormalDistribution>("HalfNormal", 0.75);
    differInLastBit<InverseGammaDistribution>("InverseGamma", 0.5, 0.75);
    differInLastBit<FDistribution>("F", 0.5, 0.75);
    // The first parameter is an integer; the cases above change it.
    differInLastBit<BinomialDistribution>(
        "Binomial", std::array{0.5}, [](const auto& p) { return BinomialDistribution(7, p[0]); });
    differInLastBit<ErlangDistribution>("Erlang", std::array{0.75},
                                        [](const auto& p) { return ErlangDistribution(3, p[0]); });
    const auto truncated = [](const auto& p) {
        return TruncatedNormalDistribution(p[0], p[1], p[2], p[3]);
    };
    differInLastBit<TruncatedNormalDistribution>("TruncatedNormal",
                                                 std::array{0.5, 0.75, 0.25, 0.875}, truncated);
    differInLastBit<TruncatedNormalDistribution>("TruncatedNormal, half-line",
                                                 std::array{0.5, 0.75, 0.25, kInf}, truncated);

    // An absolute tolerance of 1e-8 called these equal.
    EXPECT_FALSE(ExponentialDistribution(1e-9) == ExponentialDistribution(5e-9));
}

TEST(DistributionApi, ApproximateEquality) {
    const auto expect = [](bool equal, const auto& a, const auto& b, double tolerance = 1e-10) {
        EXPECT_EQ(a.isApproximatelyEqual(b, tolerance), equal) << a << ' ' << b;
        EXPECT_EQ(b.isApproximatelyEqual(a, tolerance), equal) << b << ' ' << a;
    };
    // Mean, variance and support within a fixed tolerance do not identify a distribution.
    expect(true, CauchyDistribution(0.0, 1.0), CauchyDistribution(0.0, 1.0));
    expect(false, StudentTDistribution(1.2), StudentTDistribution(1.9));

    // The tolerance is relative, so the units do not matter.
    for (double unit : {1e-200, 1e-9, 1.0, 1e9, 1e200}) {
        SCOPED_TRACE(unit);
        expect(true, WeibullDistribution(2.0, unit), WeibullDistribution(2.0, unit * (1 + 1e-12)));
        expect(false, WeibullDistribution(2.0, unit), WeibullDistribution(2.0, unit * (1 + 1e-8)));
        expect(true, WeibullDistribution(2.0, unit), WeibullDistribution(2.0, unit * 1.01), 0.02);
        // A location near 0 is measured by the scale.
        expect(true, LaplaceDistribution(0.0, unit), LaplaceDistribution(1e-12 * unit, unit));
        expect(false, LaplaceDistribution(0.0, unit), LaplaceDistribution(1e-8 * unit, unit));
        expect(true, UniformDistribution(0.0, unit), UniformDistribution(1e-12 * unit, unit));
        expect(false, UniformDistribution(0.0, unit), UniformDistribution(1e-8 * unit, unit));
    }
    expect(true, GaussianDistribution(0.0, 1.0), GaussianDistribution(1e-12, 1.0));
    expect(false, GaussianDistribution(0.0, 1.0), GaussianDistribution(1e-8, 1.0));
    expect(true, CauchyDistribution(0.0, 1.0), CauchyDistribution(1e-12, 1.0));
    expect(false, CauchyDistribution(0.0, 1.0), CauchyDistribution(1e-8, 1.0));
    expect(true, GumbelDistribution(0.0, 1.0), GumbelDistribution(1e-12, 1.0));
    expect(false, GumbelDistribution(0.0, 1.0), GumbelDistribution(1e-8, 1.0));
    expect(true, LogisticDistribution(0.0, 1.0), LogisticDistribution(1e-12, 1.0));
    expect(false, LogisticDistribution(0.0, 1.0), LogisticDistribution(1e-8, 1.0));
    expect(true, LogNormalDistribution(0.0, 1.0), LogNormalDistribution(1e-12, 1.0));
    expect(false, LogNormalDistribution(0.0, 1.0), LogNormalDistribution(1e-8, 1.0));
    expect(true, TruncatedNormalDistribution(0.0, 1.0, 0.0, kInf),
           TruncatedNormalDistribution(1e-12, 1.0, -1e-12, kInf));
    expect(false, TruncatedNormalDistribution(0.0, 1.0, 0.0, kInf),
           TruncatedNormalDistribution(0.0, 1.0, 0.0, 1e300));
    // A narrow window is measured by its width, not by sigma.
    expect(false, TruncatedNormalDistribution(0.0, 1.0, 0.0, 1e-9),
           TruncatedNormalDistribution(0.0, 1.0, 1e-11, 1e-9));
    expect(false, UniformDistribution(-1.7e308, 1.7e308), UniformDistribution(-1.0, 1.7e308));

    // The mean direction is an angle: just below pi and just above -pi are neighbours.
    expect(true, VonMisesDistribution(3.141592653589793, 2.0),
           VonMisesDistribution(-3.141592653589, 2.0));
    expect(false, VonMisesDistribution(3.0, 2.0), VonMisesDistribution(-3.0, 2.0));

    // Integers, and other classes with the same numbers.
    expect(false, DiscreteDistribution(0, 2000000000), DiscreteDistribution(0, 2000000001));
    expect(false, ExponentialDistribution(1.0), PoissonDistribution(1.0));
    expect(false, GammaDistribution(2.0, 1.0), InverseGammaDistribution(2.0, 1.0));
    // No tolerance: only the same numbers.
    expect(true, GammaDistribution(0.1, 0.3), GammaDistribution(0.1, 0.3), 0.0);
    expect(false, GammaDistribution(0.1, 0.3), GammaDistribution(0.1, std::nextafter(0.3, 1.0)),
           0.0);
}
