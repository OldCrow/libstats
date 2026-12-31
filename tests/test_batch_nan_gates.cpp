// tests/test_batch_nan_gates.cpp
//
// Batch-path NaN propagation gate across all 27 distributions (issue #102), under
// every forced strategy. Scalar paths propagate NaN correctly everywhere; the
// batch (span/SIMD) paths of uniform, gamma, chi-squared, laplace, pareto,
// weibull, beta, and von Mises (plus, via the #105 vector_log laundering,
// lognormal/student_t/cauchy on non-AVX-512 tiers) instead returned finite,
// plausible values -- e.g. uniform batch pdf(NaN) = the full in-support
// density because the NaN range comparison silently took the in-range branch;
// pareto batch cdf(NaN) = 0.9992.
//
// The non-victim distributions are asserted too: they are the regression
// guard that keeps a future kernel change from introducing the same class
// of bug where it does not exist today.
//
// NaN leads each input array (the sweep bug that hid #105 was
// specials-last: everything appended after the finite grid fell into the
// scalar libm tail and the SIMD body went untested) and closes it, so the
// special is evaluated by the vector body AND by the scalar tail on every
// tier width (69 = 8*8+5: tail length 1 mod 2, 1 mod 4, 5 mod 8). A benign
// lane is asserted non-NaN so a fix cannot pass by laundering everything.

#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

using namespace stats;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr std::size_t kN = 69;  // 8*8+5; >= every SIMD threshold, non-multiple of 2/4/8

using Strategy = detail::PerformanceHint::PreferredStrategy;

template <typename Dist>
void checkBatchNaNWith(const std::string& name, Dist& dist, double benign, Strategy strategy,
                       std::size_t n) {
    std::vector<double> xs(n, benign);
    const std::size_t nans[] = {0, n / 2, n - 1};
    for (const std::size_t i : nans)
        xs[i] = kNaN;
    std::vector<double> out(n);
    const detail::PerformanceHint forced{strategy, std::nullopt};

    const auto check = [&](const char* op) {
        std::size_t benignNaNs = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (std::isnan(xs[i]))
                EXPECT_TRUE(std::isnan(out[i])) << name << " batch " << op << "(NaN) at " << i
                                                << " of " << n << " = " << out[i];
            else if (std::isnan(out[i]))
                ++benignNaNs;
        }
        EXPECT_EQ(benignNaNs, 0u) << name << " batch " << op << "(" << benign << ") went NaN";
        std::fill(out.begin(), out.end(), 0.0);
    };

    dist.getProbability(std::span<const double>(xs), std::span<double>(out), forced);
    check("pdf");
    dist.getLogProbability(std::span<const double>(xs), std::span<double>(out), forced);
    check("logpdf");
    dist.getCumulativeProbability(std::span<const double>(xs), std::span<double>(out), forced);
    check("cdf");
}

// Every forced strategy, not only FORCE_VECTORIZED: the parallel span lambdas carry their own
// per-element support checks, and Poisson's and Discrete's sent NaN to the out-of-support branch
// (0 / −∞) while their scalar and SIMD paths propagated it (found by the v2.5.0 boundary gate).
// PARALLEL also runs a batch long enough that its lambda runs and the batch is split: with
// dispatch by work off, a shorter one goes to the batch kernel, which VECTORIZED already covers.
template <typename Dist>
void checkBatchNaN(const char* name, Dist& dist, double benign) {
    const std::size_t split =
        4 * std::max<std::size_t>(arch::get_min_elements_for_parallel(), 1024);
    checkBatchNaNWith(std::string(name) + " [FORCE_SCALAR]", dist, benign, Strategy::FORCE_SCALAR,
                      kN);
    checkBatchNaNWith(std::string(name) + " [FORCE_VECTORIZED]", dist, benign,
                      Strategy::FORCE_VECTORIZED, kN);
    checkBatchNaNWith(std::string(name) + " [FORCE_PARALLEL]", dist, benign,
                      Strategy::FORCE_PARALLEL, kN);
    checkBatchNaNWith(std::string(name) + " [FORCE_PARALLEL, split]", dist, benign,
                      Strategy::FORCE_PARALLEL, split + 5);
}

}  // namespace

// Benign fill values sit strictly inside each distribution's support so the
// in-support branch (the one the NaN comparisons silently fell into) is the
// live alternative on every lane.

TEST(BatchNaNGates, Gaussian) {
    auto d = GaussianDistribution::create(0.0, 1.0).unwrap();
    checkBatchNaN("Gaussian", d, 0.5);
}

TEST(BatchNaNGates, Exponential) {
    auto d = ExponentialDistribution::create(1.0).unwrap();
    checkBatchNaN("Exponential", d, 0.5);
}

TEST(BatchNaNGates, Uniform) {
    auto d = UniformDistribution::create(0.0, 1.0).unwrap();
    checkBatchNaN("Uniform", d, 0.5);
}

TEST(BatchNaNGates, Poisson) {
    auto d = PoissonDistribution::create(3.0).unwrap();
    checkBatchNaN("Poisson", d, 3.0);
}

TEST(BatchNaNGates, Discrete) {
    auto d = DiscreteDistribution::create(0, 9).unwrap();
    checkBatchNaN("Discrete", d, 3.0);
}

TEST(BatchNaNGates, Gamma) {
    auto d = GammaDistribution::create(2.0, 1.0).unwrap();
    checkBatchNaN("Gamma", d, 1.5);
}

TEST(BatchNaNGates, ChiSquared) {
    auto d = ChiSquaredDistribution::create(3.0).unwrap();
    checkBatchNaN("ChiSquared", d, 1.5);
}

TEST(BatchNaNGates, StudentT) {
    auto d = StudentTDistribution::create(5.0).unwrap();
    checkBatchNaN("StudentT", d, 0.5);
}

TEST(BatchNaNGates, Beta) {
    auto d = BetaDistribution::create(2.0, 3.0).unwrap();
    checkBatchNaN("Beta", d, 0.5);
}

TEST(BatchNaNGates, LogNormal) {
    auto d = LogNormalDistribution::create(0.0, 1.0).unwrap();
    checkBatchNaN("LogNormal", d, 1.5);
}

TEST(BatchNaNGates, Pareto) {
    auto d = ParetoDistribution::create(1.0, 2.0).unwrap();
    checkBatchNaN("Pareto", d, 1.5);
}

TEST(BatchNaNGates, Weibull) {
    auto d = WeibullDistribution::create(2.0, 1.0).unwrap();
    checkBatchNaN("Weibull", d, 1.5);
}

TEST(BatchNaNGates, Rayleigh) {
    auto d = RayleighDistribution::create(1.0).unwrap();
    checkBatchNaN("Rayleigh", d, 1.5);
}

TEST(BatchNaNGates, VonMises) {
    auto d = VonMisesDistribution::create(0.0, 2.0).unwrap();
    checkBatchNaN("VonMises", d, 0.5);
}

TEST(BatchNaNGates, Binomial) {
    auto d = BinomialDistribution::create(10, 0.5).unwrap();
    checkBatchNaN("Binomial", d, 3.0);
}

TEST(BatchNaNGates, NegativeBinomial) {
    auto d = NegativeBinomialDistribution::create(3.0, 0.5).unwrap();
    checkBatchNaN("NegativeBinomial", d, 3.0);
}

TEST(BatchNaNGates, Geometric) {
    auto d = GeometricDistribution::create(0.5).unwrap();
    checkBatchNaN("Geometric", d, 3.0);
}

TEST(BatchNaNGates, Laplace) {
    auto d = LaplaceDistribution::create(0.0, 1.0).unwrap();
    checkBatchNaN("Laplace", d, 0.5);
}

TEST(BatchNaNGates, Cauchy) {
    auto d = CauchyDistribution::create(0.0, 1.0).unwrap();
    checkBatchNaN("Cauchy", d, 0.5);
}

TEST(BatchNaNGates, Bernoulli) {
    auto d = BernoulliDistribution::create(0.3).unwrap();
    checkBatchNaN("Bernoulli", d, 1.0);
}

TEST(BatchNaNGates, Erlang) {
    auto d = ErlangDistribution::create(3, 1.0).unwrap();
    checkBatchNaN("Erlang", d, 1.5);
}

TEST(BatchNaNGates, FisherF) {
    auto d = FDistribution::create(5.0, 7.0).unwrap();
    checkBatchNaN("FisherF", d, 1.5);
}

TEST(BatchNaNGates, Gumbel) {
    auto d = GumbelDistribution::create(0.0, 1.0).unwrap();
    checkBatchNaN("Gumbel", d, 0.5);
}

TEST(BatchNaNGates, HalfNormal) {
    auto d = HalfNormalDistribution::create(1.0).unwrap();
    checkBatchNaN("HalfNormal", d, 0.5);
}

TEST(BatchNaNGates, InverseGamma) {
    auto d = InverseGammaDistribution::create(3.0, 2.0).unwrap();
    checkBatchNaN("InverseGamma", d, 1.5);
}

TEST(BatchNaNGates, Logistic) {
    auto d = LogisticDistribution::create(0.0, 1.0).unwrap();
    checkBatchNaN("Logistic", d, 0.5);
}

TEST(BatchNaNGates, TruncatedNormal) {
    auto d = TruncatedNormalDistribution::create(0.0, 1.0, -2.0, 2.0).unwrap();
    checkBatchNaN("TruncatedNormal", d, 0.5);
}
