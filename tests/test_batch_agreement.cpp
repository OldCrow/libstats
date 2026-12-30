// tests/test_batch_agreement.cpp
//
// An element of a batch gets the same bits whatever the batch's length, its position in it and the
// strategy (AUTO, VECTORIZED or PARALLEL). Every distribution and operation: batches of 1 to 33
// elements at many offsets, one long PARALLEL batch, and long batches whose output starts at each
// place in a vector (the AVX tier begins those with a short head), against one long VECTORIZED
// batch. FORCE_SCALAR and MINIMIZE_LATENCY call the scalar method and may differ in the last bits.
//
// A failure means that an element's path depends on its neighbours: a tail that calls libm where
// the vectors do not, a minimum size, or a test over a block that sends all of it down another
// path.

#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace stats;
using Hint = detail::PerformanceHint;
using Strategy = Hint::PreferredStrategy;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kDenorm = std::numeric_limits<double>::denorm_min();
constexpr std::size_t kLong = 6000;  // several blocks of 256 and 512, and a tail
constexpr std::size_t kMaxShort = 33;

[[nodiscard]] bool sameBits(double a, double b) {
    return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b) ||
           (std::isnan(a) && std::isnan(b));
}

struct Random {
    std::uint64_t s = 88172645463325252ULL;
    std::uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    double unit() { return static_cast<double>(next() >> 11) * 0x1p-53; }
};

template <class D>
void call(const D& d, int op, Strategy strategy, std::span<const double> in,
          std::span<double> out) {
    Hint hint;
    hint.strategy = strategy;
    if (op == 0)
        d.getProbability(in, out, hint);
    else if (op == 1)
        d.getLogProbability(in, out, hint);
    else
        d.getCumulativeProbability(in, out, hint);
}

// The first difference and how many there are; one failure per row and strategy, not per element.
struct Tally {
    std::size_t differ = 0;
    std::string first;
    void check(double want, double got, double x, std::size_t n, std::size_t i) {
        if (sameBits(want, got))
            return;
        if (differ++ == 0) {
            char text[160];
            std::snprintf(text, sizeof text,
                          "x=%.17g length %zu index %zu: %.17g, long batch %.17g", x, n, i, got,
                          want);
            first = text;
        }
    }
};

template <class D>
void compare(const std::string& name, const D& d, const std::vector<double>& x) {
    static const char* const kOps[] = {"PDF", "LogPDF", "CDF"};
    std::vector<double> want(x.size()), got(x.size());
    for (int op = 0; op < 3; ++op) {
        call(d, op, Strategy::FORCE_VECTORIZED, x, want);
        Tally parallel;
        call(d, op, Strategy::FORCE_PARALLEL, x, got);
        for (std::size_t i = 0; i < x.size(); ++i)
            parallel.check(want[i], got[i], x[i], x.size(), i);
        EXPECT_EQ(parallel.differ, 0U)
            << name << ' ' << kOps[op] << " PARALLEL, " << parallel.first;

        std::vector<double> shifted(x.size() + 4);
        Tally moved;
        for (std::size_t shift = 0; shift < 4; ++shift) {
            const auto out = std::span<double>(shifted).subspan(shift, x.size());
            call(d, op, Strategy::FORCE_VECTORIZED, x, out);
            for (std::size_t i = 0; i < x.size(); ++i)
                moved.check(want[i], out[i], x[i], x.size(), i);
        }
        EXPECT_EQ(moved.differ, 0U)
            << name << ' ' << kOps[op] << " with the output moved, " << moved.first;

        for (const auto& [strategy, label] : {std::pair{Strategy::AUTO, "AUTO"},
                                              std::pair{Strategy::FORCE_VECTORIZED, "VECTORIZED"},
                                              std::pair{Strategy::FORCE_PARALLEL, "PARALLEL"}}) {
            Tally tally;
            std::size_t checked = 0;
            for (std::size_t n = 1; n <= kMaxShort; ++n) {
                for (std::size_t start = n % 7; start + n <= x.size(); start += 151 + n) {
                    call(d, op, strategy, std::span<const double>(x).subspan(start, n),
                         std::span<double>(got).first(n));
                    for (std::size_t i = 0; i < n; ++i)
                        tally.check(want[start + i], got[i], x[start + i], n, i);
                    checked += n;
                }
            }
            EXPECT_EQ(tally.differ, 0U) << name << ' ' << kOps[op] << ' ' << label << ": of "
                                        << checked << ", first " << tally.first;
        }
    }
}

// Ordinary points from [lo, hi), then the same with an edge or a far point at a fifth of the
// places, so that ordinary elements meet neighbours that take the rare paths.
template <class D>
void agree(const std::string& name, const D& d, double lo, double hi, bool integer = false) {
    Random random;
    std::vector<double> x(kLong);
    for (double& v : x) {
        v = lo + (hi - lo) * random.unit();
        if (integer)
            v = std::floor(v);
    }
    compare(name, d, x);

    const double width = hi - lo;
    const double edges[] = {0.0,
                            -0.0,
                            1.0,
                            lo,
                            hi,
                            lo - 0.5 * width,
                            hi + 3.0 * width,
                            kDenorm,
                            1e-300,
                            1e300,
                            -1e300,
                            kInf,
                            -kInf,
                            kNaN,
                            0.5 * lo,
                            2.0 * hi,
                            1.0 - 0x1p-53,
                            40.0 * hi};
    for (double& v : x)
        if (random.unit() < 0.2)
            v = edges[random.next() % std::size(edges)];
    compare(name + " with edges", d, x);
}

TEST(BatchAgreement, Location) {
    agree("Gaussian(0,1)", GaussianDistribution(0.0, 1.0), -6, 6);
    agree("Gaussian", GaussianDistribution(0.7, 1.9), -9, 10);
    agree("Laplace", LaplaceDistribution(0.4, 1.7), -9, 9);
    agree("Logistic", LogisticDistribution(0.4, 1.7), -30, 30);
    agree("Gumbel", GumbelDistribution(0.4, 1.7), -5, 12);
    agree("Cauchy", CauchyDistribution(0.4, 1.7), -20, 20);
    agree("Uniform", UniformDistribution(-1.3, 2.7), -2, 3);
    agree("TruncatedNormal", TruncatedNormalDistribution(0.4, 1.7, -2, 5), -3, 6);
    agree("TruncatedNormal, upper tail", TruncatedNormalDistribution(0, 1, 5, 8), 4.5, 8.5);
    agree("TruncatedNormal, one side", TruncatedNormalDistribution(0, 1, 0.5, kInf), 0, 6);
}

TEST(BatchAgreement, Positive) {
    agree("LogNormal", LogNormalDistribution(0.3, 0.8), 0.01, 10);
    agree("LogNormal, narrow", LogNormalDistribution(0.3, 0.01), 1.2, 1.5);
    agree("Exponential", ExponentialDistribution(1.7), 0, 6);
    agree("Exponential(1)", ExponentialDistribution(1.0), 0, 6);
    agree("Rayleigh", RayleighDistribution(1.7), 0, 7);
    agree("HalfNormal", HalfNormalDistribution(1.7), 0, 7);
    agree("Weibull", WeibullDistribution(1.7, 2.3), 0, 7);
    agree("Weibull(1)", WeibullDistribution(1.0, 2.3), 0, 7);
    agree("Weibull(0.5)", WeibullDistribution(0.5, 2.3), 0, 7);
    agree("Weibull(60)", WeibullDistribution(60.0, 2.3), 2, 2.5);
    agree("Pareto", ParetoDistribution(1.3, 2.7), 1, 20);
    agree("Pareto(1.3,200)", ParetoDistribution(1.3, 200), 1.29, 1.4);
}

TEST(BatchAgreement, GammaFamily) {
    agree("Gamma(0.5)", GammaDistribution(0.5, 1.3), 0, 6);
    agree("Gamma(1)", GammaDistribution(1.0, 1.3), 0, 6);
    agree("Gamma(2.5)", GammaDistribution(2.5, 1.3), 0, 8);
    agree("Gamma(12)", GammaDistribution(12.0, 1.3), 2, 20);
    agree("Gamma(150)", GammaDistribution(150.5, 1.3), 60, 190);
    agree("Gamma(1e6)", GammaDistribution(1e6, 1.3), 7.6e5, 7.8e5);
    agree("ChiSquared", ChiSquaredDistribution(4.5), 0, 15);
    agree("ChiSquared(300)", ChiSquaredDistribution(300), 150, 480);
    agree("Erlang", ErlangDistribution(4, 1.3), 0, 10);
    agree("Erlang(40)", ErlangDistribution(40, 1.3), 10, 50);
    agree("InverseGamma", InverseGammaDistribution(2.5, 1.3), 0.05, 4);
    agree("InverseGamma(60)", InverseGammaDistribution(60, 1.3), 0.012, 0.04);
}

TEST(BatchAgreement, BetaFamily) {
    agree("Beta(0.5,0.5)", BetaDistribution(0.5, 0.5), 0, 1);
    agree("Beta(2.3,3.7)", BetaDistribution(2.3, 3.7), 0, 1);
    agree("Beta(2.3,40)", BetaDistribution(2.3, 40), 0, 0.3);
    agree("Beta(120,80)", BetaDistribution(120.5, 80.5), 0.2, 0.95);
    agree("StudentT", StudentTDistribution(5.5), -6, 6);
    agree("StudentT(300)", StudentTDistribution(300), -6, 6);
    agree("FisherF", FDistribution(5.5, 8.5), 0, 6);
    agree("FisherF(80,120)", FDistribution(80, 120), 0.4, 2.2);
}

TEST(BatchAgreement, Circular) {
    agree("VonMises(0)", VonMisesDistribution(0.4, 0.0), -3.1, 3.1);
    agree("VonMises", VonMisesDistribution(0.4, 3.7), -3.1, 3.1);
    agree("VonMises(500)", VonMisesDistribution(0.4, 500), -3.1, 3.1);
}

TEST(BatchAgreement, Discrete) {
    agree("Discrete", DiscreteDistribution(-3, 9), -5, 12, true);
    agree("Bernoulli", BernoulliDistribution(0.37), -1, 2.9, true);
    agree("Geometric", GeometricDistribution(0.37), 0, 30, true);
    agree("Binomial", BinomialDistribution(40, 0.37), 0, 41, true);
    agree("Binomial(1000)", BinomialDistribution(1000, 0.37), 300, 440, true);
    agree("NegativeBinomial", NegativeBinomialDistribution(5.5, 0.37), 0, 30, true);
    agree("NegativeBinomial(60)", NegativeBinomialDistribution(60, 0.37), 50, 160, true);
    agree("Poisson", PoissonDistribution(7.3), 0, 20, true);
    agree("Poisson(400)", PoissonDistribution(400.3), 300, 500, true);
}

}  // namespace
