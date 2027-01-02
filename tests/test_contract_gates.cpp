// Contract gates from the v2.5.0 architecture review (AR) and defect hunt (DH), 2026-10-07.
//
// Each gate was run against the unfixed code first and seen to fail there; the comment above
// each TEST names the defect and the failure it caught. Correctness only: no timing assertion,
// so this binary carries no "timing" label and runs in CI's -LE "timing|benchmark" pass.
#define LIBSTATS_FULL_INTERFACE
#include "libstats/core/bessel.h"
#include "libstats/libstats.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <math.h>  // signgam (POSIX)
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace stats;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kPi = std::numbers::pi;

double relErr(double got, double want) {
    return std::fabs(got - want) / std::fabs(want);
}
// Distance in ulps between two finite doubles of the same sign.
double ulpsApart(double a, double b) {
    if (a == b)
        return 0.0;
    const double hi = std::max(std::fabs(a), std::fabs(b));
    return std::fabs(a - b) / (std::nextafter(hi, std::numeric_limits<double>::infinity()) - hi);
}

std::uint64_t bitsOf(double v) {
    std::uint64_t u;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

// One-sample Kolmogorov-Smirnov on u = F(x), with Stephens' finite-n correction on the
// asymptotic Kolmogorov survival. Returns the p-value.
double ksPValue(std::vector<double> u) {
    std::sort(u.begin(), u.end());
    const double n = static_cast<double>(u.size());
    double D = 0.0;
    for (std::size_t i = 0; i < u.size(); ++i) {
        const double i0 = static_cast<double>(i);
        D = std::max(D, std::max(u[i] - i0 / n, (i0 + 1.0) / n - u[i]));
    }
    const double lam = D * (std::sqrt(n) + 0.12 + 0.11 / std::sqrt(n));
    if (lam < 1e-3)
        return 1.0;
    double s = 0.0;
    for (int k = 1; k < 200; ++k) {
        const double t = 2.0 * ((k % 2) ? 1.0 : -1.0) * std::exp(-2.0 * k * k * lam * lam);
        s += t;
        if (std::fabs(t) < 1e-18)
            break;
    }
    return std::min(1.0, std::max(0.0, s));
}

// Runs fn on a worker thread; if it has not returned within `seconds`, the defect under
// test is a hang (DH2 S1), which no assertion can report, so the process exits non-zero.
// The worker is left running: _Exit skips the destructors it would otherwise race.
template <typename Fn>
void runOrHang(Fn&& fn, int seconds, const char* what) {
    std::atomic<bool> done{false};
    std::thread worker([&] {
        fn();
        done.store(true, std::memory_order_release);
    });
    for (int i = 0; i < seconds * 100 && !done.load(std::memory_order_acquire); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (!done.load(std::memory_order_acquire)) {
        std::fprintf(stderr, "HANG: %s did not return within %d s\n", what, seconds);
        std::fflush(stderr);
        std::_Exit(3);
    }
    worker.join();
}

}  // namespace

//==============================================================================
// F1 (AR D1/D8): copy- and move-assignment must not leave values cached for the
// old parameters. The first version of this gate read the lock-free parameter
// copies, which v3.0.0 removed (#220); this one reads the cached values.
//==============================================================================

namespace {
template <class D>
void expectSameState(const D& got, const D& want, const char* what) {
    for (const double x : {-1.0, 0.0, 0.5, 1.0, 2.0, 5.0, 6.0, 8.0}) {
        EXPECT_EQ(got.getProbability(x), want.getProbability(x)) << what << " x=" << x;
        EXPECT_EQ(got.getLogProbability(x), want.getLogProbability(x)) << what << " x=" << x;
        EXPECT_EQ(got.getCumulativeProbability(x), want.getCumulativeProbability(x))
            << what << " x=" << x;
    }
    EXPECT_EQ(got.getMean(), want.getMean()) << what;
    EXPECT_EQ(got.getVariance(), want.getVariance()) << what;
}

template <class D>
void checkAssignRefreshesCache(const D& a, const D& b) {
    const D expected = b;
    const auto warm = [](const D& d) {
        (void)d.getProbability(0.5);
        (void)d.getVariance();
    };
    D c = a;
    warm(c);
    c = b;
    expectSameState(c, expected, "copy-assign");

    D m = a;
    D src = b;
    warm(m);
    warm(src);
    m = std::move(src);
    expectSameState(m, expected, "move-assign");
    // The moved-from source was reset to the default parameters.
    expectSameState(src, D(), "moved-from source");
    D source = b;
    const D constructed(std::move(source));
    expectSameState(constructed, expected, "move-construct");
    expectSameState(source, D(), "moved-from source of a construction");
}
}  // namespace

TEST(ContractGates, F1_AssignmentRefreshesCachedValues) {
    checkAssignRefreshesCache(ExponentialDistribution(2.0), ExponentialDistribution(5.0));
    checkAssignRefreshesCache(GaussianDistribution(1.0, 2.0), GaussianDistribution(7.0, 3.0));
    checkAssignRefreshesCache(PoissonDistribution(2.0), PoissonDistribution(9.0));
    checkAssignRefreshesCache(UniformDistribution(0.0, 1.0), UniformDistribution(3.0, 9.0));
    checkAssignRefreshesCache(DiscreteDistribution(0, 3), DiscreteDistribution(5, 9));
    // These compute through a delegate, which the move left with its own default (#269): a
    // moved-from Bernoulli had p = 0.5 and mean 5.
    checkAssignRefreshesCache(BernoulliDistribution(0.2), BernoulliDistribution(0.9));
    checkAssignRefreshesCache(GeometricDistribution(0.2), GeometricDistribution(0.9));
    checkAssignRefreshesCache(ChiSquaredDistribution(3.0), ChiSquaredDistribution(7.0));
    checkAssignRefreshesCache(ErlangDistribution(2, 1.5), ErlangDistribution(7, 3.0));
}

//==============================================================================
// F2 (AR D2): TruncatedNormal operator>> found "a=" inside "sigma=".
// Unfixed: "(mu=0, sigma=1, a=-1, b=2)" read back with a = 1, no failbit.
//==============================================================================

TEST(ContractGates, F2_TruncatedNormalStreamRoundTripAndFailbit) {
    for (const double a : {-1.0, 0.0, -2.5, 10.0, -std::numeric_limits<double>::infinity()}) {
        TruncatedNormalDistribution d(0.25, 1.5, a, 12.0);
        std::ostringstream os;
        os << d;
        TruncatedNormalDistribution e;
        std::istringstream is(os.str());
        is >> e;
        ASSERT_FALSE(is.fail()) << os.str();
        EXPECT_EQ(e.getMu(), d.getMu()) << os.str();
        EXPECT_EQ(e.getSigma(), d.getSigma()) << os.str();
        EXPECT_EQ(e.getLowerBound(), d.getLowerBound()) << os.str();
        EXPECT_EQ(e.getUpperBound(), d.getUpperBound()) << os.str();
    }
    // Malformed: each must set failbit and leave the object unchanged.
    for (const char* bad : {
             "TruncatedNormalDistribution(mu=0, sigma=1, b=2)",        // no a=; sigma= holds one
             "TruncatedNormalDistribution(mu=0, sigma=1, a=1x, b=2)",  // trailing garbage
             "TruncatedNormalDistribution(mu=0, sigma=1, a=-1, b=2",   // unterminated
             "TruncatedNormalDistribution(mu=0, sigma=1, a=-1, a=0, b=2)",  // duplicate key
             "TruncatedNormalDistribution(mu=0, sigma=1, c=-1, b=2)",       // unknown key
             "TruncatedNormalDistribution(mu=0, sigma=1, a=3, b=2)",        // invalid window
         }) {
        TruncatedNormalDistribution e(0.0, 1.0, -2.0, 2.0);
        std::istringstream is(bad);
        is >> e;
        EXPECT_TRUE(is.fail()) << bad;
        EXPECT_EQ(e.getLowerBound(), -2.0) << bad;
        EXPECT_EQ(e.getUpperBound(), 2.0) << bad;
    }
}

//==============================================================================
// F3 (AR D3): getQuantile(NaN) is NaN in all 27, and never throws. Unfixed: 7
// returned a finite value (Beta 1, Bernoulli 1, Binomial n, Discrete b, Poisson
// INT_MAX, Geometric/NegBin 2^53) and 4 threw. Two-sided: Q(0.5) stays a number.
//==============================================================================

namespace {
template <class D>
void checkNaNQuantile(const char* name, const D& d) {
    double q = 0.0;
    EXPECT_NO_THROW(q = d.getQuantile(kNaN)) << name;
    EXPECT_TRUE(std::isnan(q)) << name << " getQuantile(NaN) = " << q;
    EXPECT_FALSE(std::isnan(d.getQuantile(0.5))) << name;
    EXPECT_THROW((void)d.getQuantile(1.5), std::invalid_argument) << name;
}
}  // namespace

TEST(ContractGates, F3_QuantileOfNaNIsNaN_All27) {
    checkNaNQuantile("Bernoulli", BernoulliDistribution(0.3));
    checkNaNQuantile("Beta", BetaDistribution(2.0, 3.0));
    checkNaNQuantile("Binomial", BinomialDistribution(10, 0.3));
    checkNaNQuantile("Cauchy", CauchyDistribution(0.5, 2.0));
    checkNaNQuantile("ChiSquared", ChiSquaredDistribution(3.0));
    checkNaNQuantile("Discrete", DiscreteDistribution(0, 6));
    checkNaNQuantile("Erlang", ErlangDistribution(3, 2.0));
    checkNaNQuantile("Exponential", ExponentialDistribution(2.0));
    checkNaNQuantile("FisherF", FDistribution(3.0, 7.0));
    checkNaNQuantile("Gamma", GammaDistribution(2.0, 3.0));
    checkNaNQuantile("Gaussian", GaussianDistribution(1.0, 2.0));
    checkNaNQuantile("Geometric", GeometricDistribution(0.3));
    checkNaNQuantile("Gumbel", GumbelDistribution(0.5, 2.0));
    checkNaNQuantile("HalfNormal", HalfNormalDistribution(2.0));
    checkNaNQuantile("InverseGamma", InverseGammaDistribution(2.0, 3.0));
    checkNaNQuantile("Laplace", LaplaceDistribution(0.5, 2.0));
    checkNaNQuantile("Logistic", LogisticDistribution(0.5, 2.0));
    checkNaNQuantile("LogNormal", LogNormalDistribution(0.5, 1.5));
    checkNaNQuantile("NegBinomial", NegativeBinomialDistribution(3.0, 0.4));
    checkNaNQuantile("Pareto", ParetoDistribution(3.0, 1.5));
    checkNaNQuantile("Poisson", PoissonDistribution(3.5));
    checkNaNQuantile("Rayleigh", RayleighDistribution(2.0));
    checkNaNQuantile("StudentT", StudentTDistribution(5.0));
    checkNaNQuantile("TruncNormal", TruncatedNormalDistribution(0.0, 1.0, -1.0, 2.0));
    checkNaNQuantile("Uniform", UniformDistribution(-1.0, 3.0));
    checkNaNQuantile("VonMises", VonMisesDistribution(0.5, 2.0));
    checkNaNQuantile("Weibull", WeibullDistribution(2.0, 3.0));
}

//==============================================================================
// F4 (AR D4): Binomial fit throws on non-finite, negative or out-of-range data,
// as the other 26 do. Unfixed: {1, 2, NaN, 3} silently fit n = 3, p = 2/3.
//==============================================================================

TEST(ContractGates, F4_BinomialFitRejectsInvalidData) {
    const double inf = std::numeric_limits<double>::infinity();
    for (const auto& data :
         {std::vector<double>{1.0, 2.0, kNaN, 3.0}, std::vector<double>{1.0, 2.0, inf},
          std::vector<double>{1.0, -1.0, 3.0}, std::vector<double>{1.0, 3e9, 2.0}}) {
        BinomialDistribution d(10, 0.3);
        EXPECT_THROW(d.fit(data), std::invalid_argument);
        EXPECT_EQ(d.getN(), 10);  // unchanged
    }
    BinomialDistribution ok(10, 0.3);
    EXPECT_NO_THROW(ok.fit(std::vector<double>{1.0, 2.0, 3.0, 2.0, 4.0}));
}

//==============================================================================
// F5 (AR D5): Cauchy batch pdf/logpdf check sizes before the empty-input return.
// Unfixed: empty values with a non-empty results span returned silently.
//==============================================================================

TEST(ContractGates, F5_CauchyBatchSizeCheckPrecedesEmptyReturn) {
    CauchyDistribution c(0.5, 2.0);
    std::vector<double> in, out(3);
    EXPECT_THROW(c.getProbability(std::span<const double>(in), std::span<double>(out)),
                 std::invalid_argument);
    EXPECT_THROW(c.getLogProbability(std::span<const double>(in), std::span<double>(out)),
                 std::invalid_argument);
    std::vector<double> none;
    EXPECT_NO_THROW(c.getProbability(std::span<const double>(in), std::span<double>(none)));
}

//==============================================================================
// F6 (AR A11): getSurvival is virtual, with an accurate complement where the
// family has one, so the hazard stays finite inside the support. Unfixed:
// Exponential(1) S(40) = 0 and hazard +inf (true 1); Gaussian S(9) = 0.
//==============================================================================

TEST(ContractGates, F6_SurvivalAndHazardInUpperTail) {
    const ExponentialDistribution e(1.0);
    const DistributionBase& eb = e;
    EXPECT_LT(relErr(eb.getSurvival(40.0), 4.248354255291589e-18), 1e-14);
    EXPECT_LT(relErr(eb.getHazard(40.0), 1.0), 1e-14);

    const GaussianDistribution g(0.0, 1.0);
    const DistributionBase& gb = g;
    EXPECT_LT(relErr(gb.getSurvival(9.0), 1.1285884059538406e-19), 1e-12);
    EXPECT_TRUE(std::isfinite(gb.getHazard(9.0)));
    EXPECT_GT(gb.getHazard(9.0), 9.0);  // Mills ratio: h(x) > x

    const WeibullDistribution w(2.0, 1.0);  // S = exp(-x^2), h = 2x
    const DistributionBase& wb = w;
    EXPECT_LT(relErr(wb.getSurvival(6.0), 2.3195228302435696e-16), 1e-13);
    EXPECT_LT(relErr(wb.getHazard(6.0), 12.0), 1e-13);

    const RayleighDistribution r(1.0);  // S = exp(-x^2/2), h = x
    const DistributionBase& rb = r;
    EXPECT_LT(relErr(rb.getSurvival(9.0), 2.576757109154981e-18), 1e-13);
    EXPECT_LT(relErr(rb.getHazard(9.0), 9.0), 1e-13);

    const ParetoDistribution p(1.0, 2.0);  // S = x^-2, h = 2/x
    const DistributionBase& pb = p;
    EXPECT_LT(relErr(pb.getSurvival(1e9), 1e-18), 1e-14);
    EXPECT_LT(relErr(pb.getHazard(1e9), 2e-9), 1e-14);

    // The families that already computed the complement now expose it.
    const InverseGammaDistribution ig(3.0, 2.0);
    EXPECT_EQ(static_cast<const DistributionBase&>(ig).getSurvival(1e4),
              ig.getSurvivalProbability(1e4));
    EXPECT_GT(ig.getSurvivalProbability(1e4), 0.0);
    const FDistribution f(5.0, 7.0);
    EXPECT_EQ(static_cast<const DistributionBase&>(f).getSurvival(1e6),
              f.getSurvivalProbability(1e6));
    EXPECT_GT(f.getSurvivalProbability(1e6), 0.0);

    // Edges: S(-inf) = 1, S(+inf) = 0, S(NaN) = NaN, below the support S = 1.
    for (const DistributionBase* d : {&eb, &gb, &wb, &rb, &pb}) {
        EXPECT_EQ(d->getSurvival(-std::numeric_limits<double>::infinity()), 1.0);
        EXPECT_EQ(d->getSurvival(std::numeric_limits<double>::infinity()), 0.0);
        EXPECT_TRUE(std::isnan(d->getSurvival(kNaN)));
    }
    EXPECT_EQ(eb.getSurvival(-1.0), 1.0);
    EXPECT_EQ(wb.getSurvival(-1.0), 1.0);
    EXPECT_EQ(rb.getSurvival(-1.0), 1.0);
    EXPECT_EQ(pb.getSurvival(0.5), 1.0);
}

//==============================================================================
// F8 (AR D6): von Mises takes the uniform shortcut at kappa == 0 only. Unfixed:
// kappa < 1e-10 was treated as uniform, so F(pi/2) = 0.75 exactly at kappa = 1e-11
// (true 0.75 + kappa/(2 pi)) and the circular variance was 1 (true 1 - kappa/2).
// The kappa -> 0 paths must stay accurate down to the smallest kappa.
//==============================================================================

TEST(ContractGates, F8_VonMisesTinyKappaIsNotUniform) {
    for (const double kappa : {1e-9, 1e-11, 1e-13, 1e-20, 1e-300}) {
        const VonMisesDistribution v(0.0, kappa);
        const double shift = kappa / (2.0 * kPi);  // first Fourier term; O(kappa^2) beyond
        EXPECT_NEAR(v.getCumulativeProbability(kPi / 2), 0.75 + shift, 2.3e-16) << kappa;
        EXPECT_NEAR(v.getCumulativeProbability(-kPi / 2), 0.25 - shift, 1.2e-16) << kappa;
        EXPECT_NEAR(v.getCumulativeProbability(0.0), 0.5, 1.2e-16) << kappa;
        EXPECT_NEAR(v.getProbability(0.0), (1.0 + kappa) / (2.0 * kPi), 1e-16) << kappa;
        EXPECT_NEAR(v.getCircularVariance(), 1.0 - kappa / 2.0, 2.3e-16) << kappa;
        EXPECT_NEAR(v.getQuantile(0.75 + shift), kPi / 2, 1e-12) << kappa;
    }
    // Two-sided at kappa = 1e-11: the shift is ~7000 ulps of 0.75 and must be there.
    const VonMisesDistribution v(0.0, 1e-11);
    EXPECT_NE(v.getCumulativeProbability(kPi / 2), 0.75);
    EXPECT_NE(v.getCircularVariance(), 1.0);
    // kappa == 0 exactly is still uniform.
    const VonMisesDistribution u(0.0, 0.0);
    EXPECT_EQ(u.getCumulativeProbability(kPi / 2), 0.75);
    EXPECT_EQ(u.getCircularVariance(), 1.0);
}

//==============================================================================
// F13 (DH D4): Geometric CDF by the closed form -expm1((k+1) log1p(-p)). Unfixed:
// rel 2.1e-7 at p = 1e-12 (incomplete beta), non-monotone, Q(F(k)) = k + 111033.
// References: 1 - (1 - p)^(k+1) in 50-digit decimal, p the double 1e-12.
//==============================================================================

TEST(ContractGates, F13_GeometricCdfClosedForm) {
    const GeometricDistribution g(1e-12);
    EXPECT_LT(relErr(g.getCumulativeProbability(6700641196083.0), 0.9987698771002426), 4e-16);
    EXPECT_LT(relErr(g.getCumulativeProbability(1.3e12), 0.7274682069664371), 4e-16);
    EXPECT_LT(relErr(g.getCumulativeProbability(1e11), 0.0951625819649905), 4e-16);
    const double k = 6700641196083.0;
    EXPECT_LE(g.getCumulativeProbability(k), g.getCumulativeProbability(k + 111032.0));
    // The double F(k) = 0.99876987710024256462 lies above the exact F(k) = 0.99876987710024256243
    // (mpmath), and below F(k + 1), so its exact quantile is k + 1; the survival-side search
    // (p > ½) returns it, where the CDF-side search returned k on F's rounding.
    EXPECT_EQ(g.getQuantile(g.getCumulativeProbability(k)), k + 1.0);
    // NegativeBinomial(1, p) is the same distribution and takes the same path.
    const NegativeBinomialDistribution nb(1.0, 1e-12);
    EXPECT_EQ(nb.getCumulativeProbability(k), g.getCumulativeProbability(k));
    // Batch agrees with scalar bit for bit.
    std::vector<double> xs{0.0, 1.0, 1e11, 1.3e12, k}, out(xs.size());
    g.getCumulativeProbability(std::span<const double>(xs), std::span<double>(out));
    for (std::size_t i = 0; i < xs.size(); ++i)
        EXPECT_EQ(bitsOf(out[i]), bitsOf(g.getCumulativeProbability(xs[i]))) << xs[i];
    // Small k, ordinary p: exact against the direct product.
    const GeometricDistribution h(0.3);
    EXPECT_LT(relErr(h.getCumulativeProbability(2.0), 1.0 - 0.7 * 0.7 * 0.7), 4e-16);
}

//==============================================================================
// F14 (DH D6): Rayleigh and HalfNormal reject sigma outside the range where
// sigma^2 is finite and normal, as Gaussian rejects sigma > MAX_STANDARD_DEVIATION.
// Unfixed: Rayleigh(1e-155) gave cdf(sigma) = 1 scalar, NaN batch.
//==============================================================================

TEST(ContractGates, F14_ScaleRangeRayleighHalfNormal) {
    for (const double s : {1e-155, 1e-200, 1e-300, 1e155, 1e300}) {
        EXPECT_THROW(RayleighDistribution{s}, std::invalid_argument) << s;
        EXPECT_THROW(HalfNormalDistribution{s}, std::invalid_argument) << s;
        EXPECT_FALSE(RayleighDistribution::create(s).isOk()) << s;
        EXPECT_FALSE(HalfNormalDistribution::create(s).isOk()) << s;
    }
    // The bound is Gaussian's: MAX_STANDARD_DEVIATION accepted, just above it rejected.
    const double hi = detail::MAX_STANDARD_DEVIATION;
    EXPECT_NO_THROW(RayleighDistribution{hi});
    EXPECT_NO_THROW(HalfNormalDistribution{hi});
    EXPECT_THROW(RayleighDistribution{std::nextafter(hi, 2 * hi)}, std::invalid_argument);
    EXPECT_THROW(HalfNormalDistribution{std::nextafter(hi, 2 * hi)}, std::invalid_argument);
    RayleighDistribution setr(1.0);
    EXPECT_THROW(setr.setSigma(1e-160), std::invalid_argument);
    EXPECT_EQ(setr.getSigma(), 1.0);
    // Inside the range, at both ends, scalar and batch are accurate and agree.
    for (const double s : {2e-154, 1e-100, 1.0, 1e5, hi}) {
        const RayleighDistribution r(s);
        const HalfNormalDistribution h(s);
        std::vector<double> xs(16, s), rc(16), rp(16), hp(16), hc(16);
        r.getCumulativeProbability(std::span<const double>(xs), std::span<double>(rc));
        r.getProbability(std::span<const double>(xs), std::span<double>(rp));
        h.getProbability(std::span<const double>(xs), std::span<double>(hp));
        h.getCumulativeProbability(std::span<const double>(xs), std::span<double>(hc));
        EXPECT_LT(relErr(r.getCumulativeProbability(s), -std::expm1(-0.5)), 1e-14) << s;
        EXPECT_LT(relErr(rc[0], -std::expm1(-0.5)), 1e-13) << s;
        EXPECT_LT(relErr(r.getProbability(s) * s, std::exp(-0.5)), 1e-13) << s;  // log-space pdf
        EXPECT_LT(relErr(rp[0] * s, std::exp(-0.5)), 1e-13) << s;
        const double hpdf = std::sqrt(2.0 / kPi) * std::exp(-0.5);  // times sigma
        EXPECT_LT(relErr(h.getProbability(s) * s, hpdf), 1e-13) << s;
        EXPECT_LT(relErr(hp[0] * s, hpdf), 1e-13) << s;
        EXPECT_LT(relErr(hc[0], std::erf(1.0 / std::sqrt(2.0))), 1e-13) << s;
    }
}

//==============================================================================
// F15 (DH D7): Discrete quantile is min{k : F(k) >= p} exactly, ties included.
// Unfixed: Discrete(0, 9).getQuantile(F(0)) = 1, Discrete(-5, 5) Q(F(-5)) = -4.
//==============================================================================

TEST(ContractGates, F15_DiscreteQuantileTies) {
    for (const auto& [a, b] : std::vector<std::pair<int, int>>{
             {0, 9}, {-5, 5}, {0, 6}, {1, 100}, {-1000, 2000}, {0, 1}, {3, 3}}) {
        const DiscreteDistribution d(a, b);
        for (int k = a; k <= b; ++k) {
            const double f = d.getCumulativeProbability(static_cast<double>(k));
            EXPECT_EQ(d.getQuantile(f), static_cast<double>(k)) << a << ".." << b << " k=" << k;
            if (k < b) {
                EXPECT_EQ(d.getQuantile(std::nextafter(f, 2.0)), static_cast<double>(k + 1))
                    << a << ".." << b << " k=" << k;
            }
            if (k > a) {
                const double below = std::nextafter(f, -1.0);
                const double qb = d.getQuantile(below);
                EXPECT_GE(d.getCumulativeProbability(qb), below);
                EXPECT_LT(d.getCumulativeProbability(qb - 1.0), below);
            }
        }
        EXPECT_EQ(d.getQuantile(0.0), static_cast<double>(a));
        EXPECT_EQ(d.getQuantile(1.0), static_cast<double>(b));
    }
}

//==============================================================================
// F16 (DH D9): TruncatedNormal never has a subnormal normaliser Z, so the CDF is
// never NaN where the pdf is finite. Unfixed: TN(0, 1, -40, -38).cdf(-39) = NaN.
//==============================================================================

TEST(ContractGates, F16_TruncatedNormalNoSubnormalZ) {
    int accepted = 0;
    for (double lower = 35.0; lower <= 40.0; lower += 0.01) {
        try {
            const TruncatedNormalDistribution t(0.0, 1.0, -lower - 2.0, -lower);
            ++accepted;
            EXPECT_GE(t.getNormalizationConstant(), std::numeric_limits<double>::min()) << lower;
            for (const double x : {-lower - 1.5, -lower - 1.0, -lower - 0.01}) {
                const double c = t.getCumulativeProbability(x);
                EXPECT_TRUE(std::isfinite(c) && c >= 0.0 && c <= 1.0) << lower << " x=" << x;
                EXPECT_TRUE(std::isfinite(t.getProbability(x))) << lower << " x=" << x;
            }
        } catch (const std::invalid_argument&) {
        }
    }
    EXPECT_GT(accepted, 100);  // windows nearer than ~37.5 sd still construct
    EXPECT_THROW(TruncatedNormalDistribution(0.0, 1.0, -40.0, -38.0), std::invalid_argument);
}

//==============================================================================
// F17 (DH D10): NegativeBinomial/Geometric cdf(x) = 1 for huge finite x, scalar
// and batch. Unfixed: cdf(1e300) and cdf(DBL_MAX) were NaN.
//==============================================================================

TEST(ContractGates, F17_NegBinCdfAtHugeCount) {
    const double big[] = {1e17, 1e300, std::numeric_limits<double>::max()};
    for (const auto& nb :
         {NegativeBinomialDistribution(5.0, 0.5), NegativeBinomialDistribution(0.3, 1e-6),
          NegativeBinomialDistribution(1e5, 0.9), NegativeBinomialDistribution(1.0, 0.25)}) {
        for (const double x : big)
            EXPECT_EQ(nb.getCumulativeProbability(x), 1.0) << nb.toString() << " x=" << x;
        std::vector<double> xs(64, 1e300), out(64);
        xs[7] = std::numeric_limits<double>::max();
        nb.getCumulativeProbability(std::span<const double>(xs), std::span<double>(out));
        for (const double v : out)
            EXPECT_EQ(v, 1.0) << nb.toString();
    }
    const GeometricDistribution g(0.3);
    for (const double x : big)
        EXPECT_EQ(g.getCumulativeProbability(x), 1.0) << x;
}

//==============================================================================
// F18 (DH D13): Gamma fit throws on one point or zero-variance data, as the
// majority does for insufficient data. Unfixed: alpha = beta = NaN, no throw.
//==============================================================================

TEST(ContractGates, F18_GammaFitDegenerateData) {
    for (const auto& data :
         {std::vector<double>{2.5}, std::vector<double>{1.5, 1.5}, std::vector<double>(30, 1.0)}) {
        GammaDistribution d(2.0, 1.0);
        EXPECT_THROW(d.fit(data), std::invalid_argument) << data.size();
        EXPECT_EQ(d.getAlpha(), 2.0);
        EXPECT_EQ(d.getBeta(), 1.0);
    }
    GammaDistribution ok(2.0, 1.0);
    EXPECT_NO_THROW(ok.fit(std::vector<double>{1.0, 2.0}));
    EXPECT_TRUE(std::isfinite(ok.getAlpha()) && ok.getAlpha() > 0.0);
}

//==============================================================================
// F19 (DH D14, AR D11): operator<< writes max_digits10 so operator>> restores
// every parameter bit for bit, all 27. Unfixed: 6 fixed decimals or 6
// significant digits, so 1/3 and pi*1e-7 did not round-trip (8 printed 0.000000).
//==============================================================================

namespace {
template <class D, class... Getters>
void checkStreamRoundTrip(const char* name, const D& d, Getters... getters) {
    std::ostringstream os;
    os << d;
    D e;
    std::istringstream is(os.str());
    is >> e;
    ASSERT_FALSE(is.fail()) << name << ": " << os.str();
    int i = 0;
    (
        [&] {
            EXPECT_EQ(bitsOf(static_cast<double>(getters(e))),
                      bitsOf(static_cast<double>(getters(d))))
                << name << " parameter " << i << ": " << os.str();
            ++i;
        }(),
        ...);
}
}  // namespace

TEST(ContractGates, F19_StreamRoundTripIsExact_All27) {
    const double t = 1.0 / 3.0, s = 2.0 / 7.0, tiny = kPi * 1e-7;
    checkStreamRoundTrip("Bernoulli", BernoulliDistribution(t),
                         [](const BernoulliDistribution& d) { return d.getP(); });
    checkStreamRoundTrip(
        "Beta", BetaDistribution(10 * t, 10 * s),
        [](const BetaDistribution& d) { return d.getAlpha(); },
        [](const BetaDistribution& d) { return d.getBeta(); });
    checkStreamRoundTrip(
        "Binomial", BinomialDistribution(10, t),
        [](const BinomialDistribution& d) { return d.getN(); },
        [](const BinomialDistribution& d) { return d.getP(); });
    checkStreamRoundTrip(
        "Cauchy", CauchyDistribution(t, tiny),
        [](const CauchyDistribution& d) { return d.getX0(); },
        [](const CauchyDistribution& d) { return d.getGamma(); });
    checkStreamRoundTrip("ChiSquared", ChiSquaredDistribution(10 * t),
                         [](const ChiSquaredDistribution& d) { return d.getK(); });
    checkStreamRoundTrip(
        "Discrete", DiscreteDistribution(-5, 9),
        [](const DiscreteDistribution& d) { return d.getLowerBound(); },
        [](const DiscreteDistribution& d) { return d.getUpperBound(); });
    checkStreamRoundTrip(
        "Erlang", ErlangDistribution(3, t), [](const ErlangDistribution& d) { return d.getK(); },
        [](const ErlangDistribution& d) { return d.getLambda(); });
    checkStreamRoundTrip("Exponential", ExponentialDistribution(t),
                         [](const ExponentialDistribution& d) { return d.getLambda(); });
    checkStreamRoundTrip(
        "FisherF", FDistribution(10 * t, 10 * s), [](const FDistribution& d) { return d.getD1(); },
        [](const FDistribution& d) { return d.getD2(); });
    checkStreamRoundTrip(
        "Gamma", GammaDistribution(10 * t, s),
        [](const GammaDistribution& d) { return d.getAlpha(); },
        [](const GammaDistribution& d) { return d.getBeta(); });
    checkStreamRoundTrip(
        "Gaussian", GaussianDistribution(t, tiny),
        [](const GaussianDistribution& d) { return d.getMean(); },
        [](const GaussianDistribution& d) { return d.getStandardDeviation(); });
    checkStreamRoundTrip("Geometric", GeometricDistribution(t),
                         [](const GeometricDistribution& d) { return d.getP(); });
    checkStreamRoundTrip(
        "Gumbel", GumbelDistribution(t, tiny),
        [](const GumbelDistribution& d) { return d.getMu(); },
        [](const GumbelDistribution& d) { return d.getBeta(); });
    checkStreamRoundTrip("HalfNormal", HalfNormalDistribution(tiny),
                         [](const HalfNormalDistribution& d) { return d.getSigma(); });
    checkStreamRoundTrip(
        "InverseGamma", InverseGammaDistribution(10 * t, s),
        [](const InverseGammaDistribution& d) { return d.getAlpha(); },
        [](const InverseGammaDistribution& d) { return d.getBeta(); });
    checkStreamRoundTrip(
        "Laplace", LaplaceDistribution(t, tiny),
        [](const LaplaceDistribution& d) { return d.getMu(); },
        [](const LaplaceDistribution& d) { return d.getB(); });
    checkStreamRoundTrip(
        "Logistic", LogisticDistribution(t, tiny),
        [](const LogisticDistribution& d) { return d.getMu(); },
        [](const LogisticDistribution& d) { return d.getS(); });
    checkStreamRoundTrip(
        "LogNormal", LogNormalDistribution(t, s),
        [](const LogNormalDistribution& d) { return d.getMu(); },
        [](const LogNormalDistribution& d) { return d.getSigma(); });
    checkStreamRoundTrip(
        "NegBinomial", NegativeBinomialDistribution(10 * t, tiny),
        [](const NegativeBinomialDistribution& d) { return d.getR(); },
        [](const NegativeBinomialDistribution& d) { return d.getP(); });
    checkStreamRoundTrip(
        "Pareto", ParetoDistribution(tiny, 10 * t),
        [](const ParetoDistribution& d) { return d.getScale(); },
        [](const ParetoDistribution& d) { return d.getAlpha(); });
    checkStreamRoundTrip("Poisson", PoissonDistribution(10 * t),
                         [](const PoissonDistribution& d) { return d.getLambda(); });
    checkStreamRoundTrip("Rayleigh", RayleighDistribution(tiny),
                         [](const RayleighDistribution& d) { return d.getSigma(); });
    checkStreamRoundTrip("StudentT", StudentTDistribution(10 * t),
                         [](const StudentTDistribution& d) { return d.getNu(); });
    checkStreamRoundTrip(
        "TruncNormal", TruncatedNormalDistribution(t, s, -s, 5 * t),
        [](const TruncatedNormalDistribution& d) { return d.getMu(); },
        [](const TruncatedNormalDistribution& d) { return d.getSigma(); },
        [](const TruncatedNormalDistribution& d) { return d.getLowerBound(); },
        [](const TruncatedNormalDistribution& d) { return d.getUpperBound(); });
    checkStreamRoundTrip(
        "Uniform", UniformDistribution(t, 10 * s),
        [](const UniformDistribution& d) { return d.getLowerBound(); },
        [](const UniformDistribution& d) { return d.getUpperBound(); });
    checkStreamRoundTrip(
        "VonMises", VonMisesDistribution(t, 10 * s),
        [](const VonMisesDistribution& d) { return d.getMu(); },
        [](const VonMisesDistribution& d) { return d.getKappa(); });
    checkStreamRoundTrip(
        "Weibull", WeibullDistribution(10 * t, tiny),
        [](const WeibullDistribution& d) { return d.getShape(); },
        [](const WeibullDistribution& d) { return d.getScale(); });
}

//==============================================================================
// #173 (AR C1): no lgamma call writes the global signgam (POSIX: MT-unsafe).
// Unfixed: detail::lgamma was std::lgamma, and 33 call sites called it directly;
// each wrote signgam. MSVC has no signgam (and its lgamma writes none).
//==============================================================================

#if !defined(_WIN32)
TEST(ContractGates, Issue173_LgammaLeavesSigngamAlone) {
    constexpr int kSentinel = 12345;
    signgam = kSentinel;
    volatile double sink = 0.0;
    sink = sink + detail::lgamma(-0.5);  // Gamma(-0.5) < 0: libm would write -1
    sink = sink + detail::lgamma(7.25);
    EXPECT_EQ(signgam, kSentinel) << "detail::lgamma wrote signgam";

    signgam = kSentinel;
    const auto exercise = [&](const DistributionBase& d, double x) {
        sink = sink + d.getProbability(x) + d.getLogProbability(x) + d.getCumulativeProbability(x) +
               d.getQuantile(0.3) + d.getMean() + d.getVariance() + d.getSkewness() +
               d.getKurtosis() + d.getEntropy();
    };
    exercise(BinomialDistribution(10, 0.3), 3.0);
    exercise(BinomialDistribution(100000, 0.3), 30000.0);
    exercise(PoissonDistribution(3.5), 2.0);
    exercise(PoissonDistribution(1e5), 1e5 + 7.0);
    exercise(NegativeBinomialDistribution(3.5, 0.4), 4.0);
    exercise(GammaDistribution(2.5, 1.5), 1.2);
    exercise(GammaDistribution(50.0, 1.0), 49.0);
    exercise(BetaDistribution(2.5, 3.5), 0.4);
    exercise(BetaDistribution(30.0, 40.0), 0.4);
    exercise(WeibullDistribution(1.7, 2.0), 1.1);
    exercise(StudentTDistribution(4.5), 0.7);
    exercise(ChiSquaredDistribution(3.5), 2.0);
    exercise(FDistribution(4.0, 9.0), 1.3);
    exercise(InverseGammaDistribution(3.0, 2.0), 0.8);
    exercise(ErlangDistribution(4, 2.0), 1.5);
    exercise(GeometricDistribution(0.3), 2.0);
    {
        WeibullDistribution w(1.7, 2.0);
        std::vector<double> data{0.5, 1.0, 1.5, 2.0, 3.0, 4.5};
        w.fit(data);
        GammaDistribution g(2.0, 1.0);
        g.fit(data);
        BetaDistribution b(2.0, 2.0);
        b.fit(std::vector<double>{0.1, 0.4, 0.5, 0.7, 0.9});
        sink = sink + w.getMean() + g.getMean() + b.getMean();
    }
    EXPECT_EQ(signgam, kSentinel) << "a distribution path called a signgam-writing lgamma";
    (void)sink;
}
#endif

//==============================================================================
// F20 (DH mutation addendum): accuracy gates on the large-count log-pmfs that
// fail when either accuracy fix is reverted. Mutant A (log1pmx below 1/2 by the
// direct log1p(t) - t, pre-b5a47df) and mutant D (#172 two_prod without the fma
// residual) both passed the whole suite; here A errs 3.5e-13..7e-13 and D
// 2e-13..5e-13 at these points, against <= 9.3e-15 on head. References: log-gamma
// by Stirling's series in 40-digit decimal, p the double 0.3.
//==============================================================================

TEST(ContractGates, F20_LargeCountPmfAccuracy) {
    constexpr double kTol = 2.5e-14;
    const BinomialDistribution b(1000000, 0.3);
    const struct {
        double k, pmf;
    } binom[] = {
        {302750.0, 1.3563110862792082e-11}, {297250.0, 1.2803418342626395e-11},
        {298625.0, 9.631376597314238e-06},  {290835.0, 3.7315880094871274e-91},
        {293126.0, 7.347284302178108e-53},  {306874.0, 1.936477835512476e-52},
        {296334.0, 1.0274527495709011e-17},
    };
    for (const auto& r : binom)
        EXPECT_LT(relErr(b.getProbability(r.k), r.pmf), kTol) << "Binomial(1e6, 0.3) k=" << r.k;
    const PoissonDistribution p(100000.0);
    EXPECT_LT(relErr(p.getProbability(96838.0), 1.4603428444776278e-25), kTol);
}

//==============================================================================
// F5, second half (AR D5): Cauchy and InverseGamma assert no overlap on the
// caller's spans; their delegates see a scratch buffer, so the dispatcher's own
// assert could not. Debug builds only: the assert compiles away under NDEBUG.
//==============================================================================

#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST
TEST(ContractGatesDeathTest, F5_OverlapAssertOnCallerSpans) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    std::vector<double> buf(64, 1.5);
    const std::span<const double> in(buf.data(), 32);
    const std::span<double> out(buf.data() + 16, 32);
    const CauchyDistribution c(0.5, 2.0);
    EXPECT_DEATH(c.getProbability(in, out), "overlap");
    EXPECT_DEATH(c.getLogProbability(in, out), "overlap");
    const InverseGammaDistribution ig(3.0, 2.0);
    EXPECT_DEATH(ig.getLogProbability(in, out), "overlap");
    EXPECT_DEATH(ig.getProbability(in, out), "overlap");
}
#endif

//==============================================================================
// F21 (#227): an owner that delegates (ChiSquared, Erlang, InverseGamma -> Gamma;
// FisherF -> Beta; Bernoulli -> Binomial; Geometric -> NegativeBinomial) must
// reject every value its delegate rejects, and after every accepted set must
// behave bit for bit like a freshly constructed owner with the same parameters.
// Unfixed: ChiSquared k = 4.94e-324 (k/2 rounds to 0) and FisherF d1 or d2 =
// 4.94e-324 were accepted, the delegate kept its old parameters, and a fresh
// owner with the new parameters could not be constructed at all.
//==============================================================================

namespace {
constexpr double kDenormMin = std::numeric_limits<double>::denorm_min();

const std::vector<double>& delegateProbes() {
    static const std::vector<double> probes{-1.0,
                                            -0.0,
                                            0.0,
                                            kDenormMin,
                                            2.0 * kDenormMin,
                                            3.0 * kDenormMin,
                                            std::numeric_limits<double>::min(),
                                            1e-300,
                                            0.25,
                                            0.5,
                                            std::nextafter(1.0, 0.0),
                                            1.0,
                                            std::nextafter(1.0, 2.0),
                                            2.0,
                                            7.5,
                                            1e300,
                                            std::numeric_limits<double>::max(),
                                            std::numeric_limits<double>::infinity(),
                                            kNaN};
    return probes;
}

// One settable parameter of one delegating class.
template <class D>
struct DelegateParam {
    const char* name;
    std::function<VoidResult(D&, double)> trySet;
    std::function<void(D&, double)> set;
    // Would the delegate accept the parameters `d` would have after setting v?
    std::function<bool(const D&, double)> delegateAccepts;
};

template <class D>
void checkDelegateAgreement(const char* cls, const D& base,
                            const std::vector<DelegateParam<D>>& params,
                            const std::function<std::vector<double>(const D&)>& getParams,
                            const std::function<D(const std::vector<double>&)>& fresh,
                            const std::function<double(const D&)>& probe) {
    for (const auto& p : params) {
        for (double v : delegateProbes()) {
            SCOPED_TRACE(std::string(cls) + "::" + p.name + "(" + std::to_string(v) + ")");
            const bool delegateOk = p.delegateAccepts(base, v);
            D d = base;
            const auto before = getParams(d);
            const auto r = p.trySet(d, v);
            if (r.isError()) {
                EXPECT_EQ(getParams(d), before) << "a rejected set changed the parameters";
            } else {
                EXPECT_TRUE(delegateOk) << "owner accepted a value its delegate rejects";
                try {
                    const D f = fresh(getParams(d));
                    EXPECT_EQ(bitsOf(probe(d)), bitsOf(probe(f)))
                        << "owner and delegate disagree after an accepted set";
                } catch (const std::exception& e) {
                    ADD_FAILURE() << "a fresh owner rejects parameters the setter accepted: "
                                  << e.what();
                }
            }
            D e = base;
            bool threw = false;
            try {
                p.set(e, v);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            EXPECT_EQ(threw, r.isError()) << "throwing setter and trySet disagree";
            EXPECT_EQ(getParams(e), getParams(d));
        }
    }
}
}  // namespace

TEST(ContractGates, F21_DelegateAgreement_ChiSquared) {
    {
        using D = ChiSquaredDistribution;
        checkDelegateAgreement<D>(
            "ChiSquared", D(3.0),
            {{"k", [](D& d, double v) { return d.trySetK(v); }, [](D& d, double v) { d.setK(v); },
              [](const D&, double v) { return validateGammaParameters(v / 2.0, 0.5).isOk(); }}},
            [](const D& d) { return std::vector<double>{d.getK()}; },
            [](const std::vector<double>& p) { return D(p[0]); },
            [](const D& d) { return d.getMean(); });
        // The issue's own quantity: the delegate's mean is k.
        D d(3.0);
        EXPECT_TRUE(d.trySetK(2.0 * kDenormMin).isOk());
        EXPECT_EQ(d.getMean(), 2.0 * kDenormMin);
        D s(3.0);
        std::istringstream in("ChiSquaredDistribution(k=4.9406564584124654e-324)");
        in >> s;
        EXPECT_TRUE(in.fail()) << "operator>> accepted a k the delegate rejects";
        EXPECT_EQ(s.getK(), 3.0);
        EXPECT_EQ(s.getMean(), 3.0);
        // The sample mean, which fit once returned, is a k the delegate rejects; the MLE is not.
        D fitted(3.0);
        fitted.fit(std::vector<double>{kDenormMin, kDenormMin});
        EXPECT_NEAR(fitted.getK(), 0.0026861566653488264, 1e-17);
        EXPECT_EQ(fitted.getMean(), fitted.getK());
        // Last: unfixed, create() reached Gamma's throwing constructor from a noexcept path and
        // called std::terminate.
        EXPECT_THROW(D{kDenormMin}, std::invalid_argument);
        EXPECT_TRUE(D::create(kDenormMin).isError());
    }
}

TEST(ContractGates, F21_DelegateAgreement_FisherF) {
    {
        using D = FDistribution;
        const auto betaOk = [](double d1, double d2) {
            return validateBetaParameters(d1 * 0.5, d2 * 0.5).isOk();
        };
        checkDelegateAgreement<D>(
            "FisherF", D(5.0, 7.0),
            {{"d1", [](D& d, double v) { return d.trySetD1(v); },
              [](D& d, double v) { d.setD1(v); },
              [&](const D& d, double v) { return betaOk(v, d.getD2()); }},
             {"d2", [](D& d, double v) { return d.trySetD2(v); },
              [](D& d, double v) { d.setD2(v); },
              [&](const D& d, double v) { return betaOk(d.getD1(), v); }},
             {"params", [](D& d, double v) { return d.trySetParameters(v, v); },
              [](D& d, double v) { d.setParameters(v, v); },
              [&](const D&, double v) { return betaOk(v, v); }}},
            [](const D& d) { return std::vector<double>{d.getD1(), d.getD2()}; },
            [](const std::vector<double>& p) { return D(p[0], p[1]); },
            [](const D& d) {
                // beta_ is observable only through sample(); the Beta sampler does not return
                // for extreme shapes, so sample where it terminates. Outside that range the
                // rejection side above still applies.
                const auto ok = [](double v) { return v >= 1e-2 && v <= 1e8; };
                if (!ok(d.getD1()) || !ok(d.getD2()))
                    return 0.0;
                std::mt19937 rng(42);
                return d.sample(rng);
            });
        D s(5.0, 7.0);
        std::istringstream in("FDistribution(d1=4.9406564584124654e-324,d2=7)");
        in >> s;
        EXPECT_TRUE(in.fail()) << "operator>> accepted a d1 the delegate rejects";
        EXPECT_EQ(s.getD1(), 5.0);
        EXPECT_THROW((D{kDenormMin, 1.0}), std::invalid_argument);
        EXPECT_TRUE(D::create(kDenormMin, 1.0).isError());
        EXPECT_TRUE(D::create(1.0, kDenormMin).isError());
    }
}

TEST(ContractGates, F21_DelegateAgreement_Erlang) {
    {
        using D = ErlangDistribution;
        const auto gammaOk = [](double k, double l) {
            return validateGammaParameters(k, l).isOk();
        };
        // k is an int: the probes map through a saturating cast (negative, 0, 1, 2, 7, INT_MAX).
        const auto toK = [](double v) {
            if (!(v > 0.0))
                return std::isnan(v) ? 0 : -1;
            return v >= 2147483647.0 ? 2147483647 : static_cast<int>(v);
        };
        checkDelegateAgreement<D>(
            "Erlang", D(3, 2.0),
            {{"k", [&](D& d, double v) { return d.trySetK(toK(v)); },
              [&](D& d, double v) { d.setK(toK(v)); },
              [&](const D& d, double v) { return toK(v) >= 1 && gammaOk(toK(v), d.getLambda()); }},
             {"lambda", [](D& d, double v) { return d.trySetLambda(v); },
              [](D& d, double v) { d.setLambda(v); },
              [&](const D& d, double v) { return gammaOk(d.getK(), v); }}},
            [](const D& d) {
                return std::vector<double>{static_cast<double>(d.getK()), d.getLambda()};
            },
            [](const std::vector<double>& p) { return D(static_cast<int>(p[0]), p[1]); },
            [](const D& d) { return d.getLogProbability(0.75); });
    }
}

TEST(ContractGates, F21_DelegateAgreement_InverseGamma) {
    {
        using D = InverseGammaDistribution;
        checkDelegateAgreement<D>(
            "InverseGamma", D(3.0, 2.0),
            {{"alpha", [](D& d, double v) { return d.trySetAlpha(v); },
              [](D& d, double v) { d.setAlpha(v); },
              [](const D& d, double v) { return validateGammaParameters(v, d.getBeta()).isOk(); }},
             {"beta", [](D& d, double v) { return d.trySetBeta(v); },
              [](D& d, double v) { d.setBeta(v); },
              [](const D& d, double v) {
                  return validateGammaParameters(d.getAlpha(), v).isOk();
              }}},
            [](const D& d) { return std::vector<double>{d.getAlpha(), d.getBeta()}; },
            [](const std::vector<double>& p) { return D(p[0], p[1]); },
            [](const D& d) { return d.getLogProbability(0.75); });
    }
}

TEST(ContractGates, F21_DelegateAgreement_Bernoulli) {
    {
        using D = BernoulliDistribution;
        checkDelegateAgreement<D>(
            "Bernoulli", D(0.3),
            {{"p", [](D& d, double v) { return d.trySetP(v); }, [](D& d, double v) { d.setP(v); },
              [](const D&, double v) { return validateBinomialParameters(1, v).isOk(); }}},
            [](const D& d) { return std::vector<double>{d.getP()}; },
            [](const std::vector<double>& p) { return D(p[0]); },
            [](const D& d) { return d.getProbability(1.0); });
    }
}

TEST(ContractGates, F21_DelegateAgreement_Geometric) {
    {
        using D = GeometricDistribution;
        checkDelegateAgreement<D>(
            "Geometric", D(0.3),
            {{"p", [](D& d, double v) { return d.trySetP(v); }, [](D& d, double v) { d.setP(v); },
              [](const D&, double v) {
                  return validateNegativeBinomialParameters(1.0, v).isOk();
              }}},
            [](const D& d) { return std::vector<double>{d.getP()}; },
            [](const std::vector<double>& p) { return D(p[0]); },
            [](const D& d) { return d.getLogProbability(2.0); });
    }
}

//==============================================================================
// F22 (#224): the Gamma and Erlang CDFs are 1 where x·rate overflows to +inf,
// scalar and under every batch strategy, and detail::gamma_p / gamma_q take
// x = +inf as 1 and 0. Unfixed: gamma_p(a, inf) was NaN (the continued
// fraction's prefactor is -inf + ...), so Gamma(100, 100).cdf(DBL_MAX) and
// Erlang(1, 1e300).cdf(1e18) were NaN while cdf(+inf) itself was guarded.
//==============================================================================

TEST(ContractGates, F22_GammaCdfOneWhereRateTimesXOverflows) {
    constexpr double kMax = std::numeric_limits<double>::max();
    EXPECT_EQ(detail::gamma_p(2.5, std::numeric_limits<double>::infinity()), 1.0);
    EXPECT_EQ(detail::gamma_q(2.5, std::numeric_limits<double>::infinity()), 0.0);

    const GammaDistribution g(100.0, 100.0);
    EXPECT_EQ(g.getCumulativeProbability(kMax), 1.0);
    EXPECT_EQ(g.getCumulativeProbability(1e307), 1.0);
    const ErlangDistribution e(1, 1e300);
    EXPECT_EQ(e.getCumulativeProbability(1e18), 1.0);
    EXPECT_EQ(e.getCumulativeProbability(kMax), 1.0);

    // Batch, every strategy: the overflow elements among ordinary ones.
    std::vector<double> xs(69, 1.0);  // 8*8+5: SIMD body and scalar tail on every tier width
    xs[0] = kMax;
    xs[1] = 1e307;
    xs[68] = kMax;
    using PS = detail::PerformanceHint::PreferredStrategy;
    for (PS s : {PS::FORCE_SCALAR, PS::FORCE_VECTORIZED, PS::FORCE_PARALLEL}) {
        std::vector<double> out(xs.size(), -1.0);
        g.getCumulativeProbability(std::span<const double>(xs), std::span<double>(out),
                                   detail::PerformanceHint{s});
        EXPECT_EQ(out[0], 1.0) << static_cast<int>(s);
        EXPECT_EQ(out[1], 1.0) << static_cast<int>(s);
        EXPECT_EQ(out[68], 1.0) << static_cast<int>(s);
        EXPECT_EQ(out[2], g.getCumulativeProbability(1.0)) << static_cast<int>(s);
        std::vector<double> eout(xs.size(), -1.0);
        e.getCumulativeProbability(std::span<const double>(xs), std::span<double>(eout),
                                   detail::PerformanceHint{s});
        EXPECT_EQ(eout[0], 1.0) << static_cast<int>(s);
        EXPECT_EQ(eout[2], 1.0) << static_cast<int>(s);  // 1e300 * 1 = 1e300: Q(1, 1e300) = 0
    }
}

//==============================================================================
// DH2 S1: von Mises sample() never returned for kappa in [1e-9, ~1.5e-8). The Best-Fisher
// constants were formed as rho = (tau - sqrt(2 tau)) / (2 kappa) with tau = 1 + sqrt(1 + 4
// kappa^2), which is 2 - 2 = 0 exactly once 4 kappa^2 < epsilon: r = +inf, the acceptance test
// compared NaN, and the rejection loop never accepted. Just above, rho carried only a few bits and
// the draws were biased. Both overloads. Now rho = 2 kappa / (tau + sqrt(2 tau)) (no cancellation),
// so every kappa terminates and the draws follow the library CDF.
//
// Fixed seed. KS of u = F(x) at 6 kappa x 2 overloads = 12 tests, rejected at p < 1e-4: a
// false alarm once in ~800 runs of the suite if the sampler is right.
//==============================================================================

TEST(ContractGates, DH2_S1_VonMisesSamplerTerminatesAndFollowsCdf) {
    for (const double kappa : {1e-12, 1e-9, 1e-8, 1e-6, 1e-3, 1.0}) {
        const VonMisesDistribution v(0.3, kappa);
        std::vector<double> xs, xv;
        runOrHang(
            [&] {
                std::mt19937 rng(20261009);
                xs.reserve(4000);
                for (int i = 0; i < 4000; ++i)
                    xs.push_back(v.sample(rng));
                xv = v.sample(rng, 4000);
            },
            20, "VonMises sample at tiny kappa");
        for (const auto* draws : {&xs, &xv}) {
            ASSERT_EQ(draws->size(), 4000u);
            std::vector<double> u;
            u.reserve(draws->size());
            for (const double x : *draws) {
                ASSERT_TRUE(std::isfinite(x)) << kappa;
                ASSERT_GT(x, -kPi) << kappa;
                ASSERT_LE(x, kPi) << kappa;
                u.push_back(v.getCumulativeProbability(x));
            }
            EXPECT_GT(ksPValue(u), 1e-4)
                << "kappa " << kappa << (draws == &xs ? " scalar" : " vector");
        }
    }
}

//==============================================================================
// DH3: von Mises sample() at large kappa. The Best-Fisher sampler returned acos(f) and accepted on
// c = kappa (r - f), with f within 1/kappa of 1 near the mean, where doubles are 1.1e-16 apart. The
// draws sat on a lattice of relative spacing ~1.1e-16 kappa near theta = 1/sqrt(kappa): 59
// repeated values in 20000 draws at kappa = 1e9, 9062 at 1e12, KS sqrt(n) D = 6.97 at 1e14 and
// 21 at 1e15. From kappa ~ 6.5e15, r = (1 + rho^2)/(2 rho) rounded to 1, c = 0, every draw was
// rejected and sample() never returned. Now: Best-Fisher in half-angle form from kappa = 1e4,
// a normal draw with sigma = 1/sqrt(kappa) from 1e15 (where the von Mises law and the normal
// differ by < 4.4e-17 in CDF), the textbook form (unchanged streams) below 1e4. Both overloads.
//==============================================================================

TEST(ContractGates, DH3_VonMisesSamplerTerminatesAtHugeKappa) {
    for (const double kappa : {6.5e15, 1e16, 1e300, std::numeric_limits<double>::max()}) {
        const VonMisesDistribution v(0.3, kappa);
        std::vector<double> xs, xv;
        runOrHang(
            [&] {
                std::mt19937 rng(20261010);
                for (int i = 0; i < 1000; ++i)
                    xs.push_back(v.sample(rng));
                xv = v.sample(rng, 1000);
            },
            20, "VonMises sample at huge kappa");
        ASSERT_EQ(xs.size(), 1000u);
        ASSERT_EQ(xv.size(), 1000u);
        // In range, and within 10 standard deviations of the mean (the normal draw is at most
        // ~9.4 sigma: Box-Muller's u1 is at least 2^-64).
        for (const auto* draws : {&xs, &xv}) {
            for (const double x : *draws) {
                ASSERT_TRUE(std::isfinite(x)) << kappa;
                ASSERT_GT(x, -kPi) << kappa;
                ASSERT_LE(x, kPi) << kappa;
                ASSERT_LE(std::fabs(x - 0.3), 10.0 / std::sqrt(kappa) + 1e-16) << kappa;
            }
        }
    }
}

// KS of u = F(x) against the library CDF at the defect's kappa and on both sides of the two new
// switches (1e4, 1e15): 8 kappa x 2 overloads = 16 tests at n = 20000, rejected at p < 1e-4, a
// false alarm once in ~600 runs of the suite if the seed were varied (it is fixed). Above kappa =
// 1000 the CDF is the wrapped normal, 0.0435/kappa absolute off (4e-6 at 1e4), far below the KS
// resolution 1/sqrt(n) = 7e-3. At mu = 0
// the draws are theta itself, at full relative precision, so a correct sampler repeats a value in
// 20000 draws with probability ~1e-7; the lattice repeated 59 times at kappa = 1e9.
TEST(ContractGates, DH3_VonMisesSamplerFollowsCdfAtLargeKappa) {
    for (const double kappa : {9999.0, 1e4, 1e9, 1e12, 1e14, 9.99e14, 1e15, 1e16}) {
        for (const double mu : {0.3, 0.0}) {
            const VonMisesDistribution v(mu, kappa);
            std::vector<double> xs, xv;
            runOrHang(
                [&] {
                    std::mt19937 rng(20261010);
                    xs.reserve(20000);
                    for (int i = 0; i < 20000; ++i)
                        xs.push_back(v.sample(rng));
                    xv = v.sample(rng, 20000);
                },
                20, "VonMises sample at large kappa");
            for (const auto* draws : {&xs, &xv}) {
                const char* which = (draws == &xs ? " scalar" : " vector");
                ASSERT_EQ(draws->size(), 20000u);
                if (mu == 0.0) {
                    std::vector<double> sorted = *draws;
                    std::sort(sorted.begin(), sorted.end());
                    const auto last = std::unique(sorted.begin(), sorted.end());
                    const auto repeats = static_cast<std::size_t>(sorted.end() - last);
                    EXPECT_EQ(repeats, 0u) << "kappa " << kappa << which;
                    continue;
                }
                std::vector<double> u;
                u.reserve(draws->size());
                for (const double x : *draws) {
                    ASSERT_TRUE(std::isfinite(x)) << kappa;
                    ASSERT_GT(x, -kPi) << kappa;
                    ASSERT_LE(x, kPi) << kappa;
                    u.push_back(v.getCumulativeProbability(x));
                }
                EXPECT_GT(ksPValue(u), 1e-4) << "kappa " << kappa << which;
            }
        }
    }
}

//==============================================================================
// DH2 M1: von Mises getEntropy() had both signs wrong, in the code and in the header formula:
// log(2 pi) - log I0(kappa) + kappa I1/I0. The entropy is log(2 pi I0(kappa)) - kappa I1/I0.
// kappa = 1 returned 2.0484 (true 1.6274), kappa = 100 returned 4.557 (true -0.881); only
// kappa -> 0 agreed. References: mpmath, dps 50.
//==============================================================================

TEST(ContractGates, DH2_M1_VonMisesEntropy) {
    struct Row {
        double kappa, h, tol;
    };
    // Tolerance: below the asymptotic cut (kappa < 50) these stood at 1e-6 and 5e-6 for the
    // Tier 2 (A&S 9.8) Bessel polynomials, which the corvus adoption retired (#47, #252); I0
    // and I1 are corvus's on every platform now and the entropy reads within 1e-15 here.
    for (const Row& r :
         {Row{0.01, 1.8378520668780868, 1e-13}, Row{0.5, 1.7781769793044258, 1e-13},
          Row{1.0, 1.6274014590199896, 1e-13}, Row{10.0, 0.29485088997958145, 1e-13},
          Row{100.0, -0.88112754416494736, 1e-9}, Row{700.0, -1.8562441080454707, 1e-9},
          Row{1e4, -3.1862066509081582, 1e-9}, Row{1e6, -5.4888164957772768, 1e-9},
          Row{1e8, -7.7914018362715100, 1e-9}}) {
        const VonMisesDistribution v(0.0, r.kappa);
        EXPECT_NEAR(v.getEntropy(), r.h, r.tol) << r.kappa;
    }
    EXPECT_EQ(VonMisesDistribution(0.0, 0.0).getEntropy(), detail::LN_2PI);
}

//==============================================================================
// DH2 M2: Gamma getEntropy() formed alpha - log beta + lgamma(alpha) + (1 - alpha) psi(alpha)
// directly, which cancels at alpha ln alpha: 7.5e-7 relative at 1e10, 15.238 for 15.2344 at
// 1e12, -64 for 19.84 at 1e16, 0 at 1e20; ChiSquared(1e17) gave 0 for 21.34. Alpha >= 100
// now takes the Stirling form 1/2 log(2 pi e alpha) - 1/(3 alpha) - ... - log beta.
// ChiSquared and Erlang delegate. References: mpmath, dps 50.
// From the switch on the tolerance is a few ulps of h (2026-10-11): the former flat 2e-12 is
// ~550 ulps at h = 3.7, and a sign flip of the alpha^-5 coefficient -- 9.5e-13 at alpha = 100 --
// passed it.
//==============================================================================

TEST(ContractGates, DH2_M2_GammaEntropyLargeShape) {
    struct Row {
        double alpha, h;
    };
    // 4 ulps of the expected value: the reference is rounded once (1/2 ulp), the - log beta
    // shift adds a rounding, and the Stirling form a few more.
    const auto fewUlps = [](double h) {
        return 4.0 * std::numeric_limits<double>::epsilon() * std::fabs(h);
    };
    for (const Row& r :
         {Row{20.0, 2.8999283345986621}, Row{50.0, 3.3682499483781684},
          Row{100.0, 3.7181819485047462}, Row{1e3, 4.8724827560179718},
          Row{1e4, 6.0240753850260863}, Row{1e6, 8.3266934788533931}, Row{1e8, 10.629278901847522},
          Row{1e10, 12.931863998141568}, Row{1e12, 15.234449091168614},
          Row{1e16, 19.839619277157038}, Row{1e20, 24.44478946314513}}) {
        // Below the switch the direct form is unchanged and carries ~alpha log alpha eps.
        const double hb = r.h - std::log(4.0);
        const double tol = r.alpha < 100.0 ? 1e-11 : fewUlps(r.h);
        const double tolb = r.alpha < 100.0 ? 1e-11 : fewUlps(hb);
        EXPECT_NEAR(GammaDistribution(r.alpha, 1.0).getEntropy(), r.h, tol) << r.alpha;
        // - log beta is additive: beta = 4 shifts by -log 4.
        EXPECT_NEAR(GammaDistribution(r.alpha, 4.0).getEntropy(), hb, tolb) << r.alpha;
    }
    EXPECT_NEAR(ChiSquaredDistribution(1e17).getEntropy(), 21.337485413934034,
                fewUlps(21.337485413934034));
    EXPECT_NEAR(ErlangDistribution(1000000, 2.0).getEntropy(), 8.3266934788533931 - std::log(2.0),
                fewUlps(8.3266934788533931 - std::log(2.0)));
    // The series' own tail: 1e300 is 1/2 log(2 pi e alpha) to double.
    EXPECT_NEAR(GammaDistribution(1e300, 1.0).getEntropy(),
                0.5 * std::log(2.0 * kPi * std::exp(1.0)) + 0.5 * std::log(1e300), 1e-12);
}

//==============================================================================
// DH2 F2: Weibull fit was not scale-invariant. The method-of-moments seed used sum(x^2), the
// Newton iterate exp(k log x) underflowed or overflowed with the scale, and lambda was
// bounded by MAX_DISTRIBUTION_PARAMETER: Weibull(3, 1e-50) data fitted (1, 1) silently (the
// reset defaults, the #207 class), Weibull(3, 1e30) data threw. Now the seed comes from the
// variance of log x and the sums are formed on x / max(x), so the fit is invariant to the
// data scale across the finite range; constant data throws.
//==============================================================================

TEST(ContractGates, DH2_F2_WeibullFitScaleInvariant) {
    std::mt19937 rng(42);
    const WeibullDistribution truth(3.0, 1.0);
    const std::vector<double> base = truth.sample(rng, 2000);
    WeibullDistribution ref(1.0, 1.0);
    ref.fit(base);
    EXPECT_NEAR(ref.getShape(), 3.0, 0.15);
    EXPECT_NEAR(ref.getScale(), 1.0, 0.03);
    for (const double s : {1e-300, 1e-100, 1e-30, 1e-7, 1e7, 1e30, 1e100, 1e300}) {
        std::vector<double> scaled(base.size());
        for (std::size_t i = 0; i < base.size(); ++i)
            scaled[i] = base[i] * s;
        WeibullDistribution f(1.0, 1.0);
        ASSERT_NO_THROW(f.fit(scaled)) << s;
        EXPECT_LT(relErr(f.getShape(), ref.getShape()), 1e-9) << s;
        EXPECT_LT(relErr(f.getScale(), ref.getScale() * s), 1e-9) << s;
    }
    // Constant data: the shape is undefined. An exception, never a silent default.
    WeibullDistribution c(2.0, 5.0);
    EXPECT_THROW(c.fit(std::vector<double>(50, 2.5)), std::invalid_argument);
    EXPECT_EQ(c.getShape(), 2.0);
    EXPECT_EQ(c.getScale(), 5.0);
}

//==============================================================================
// DH2 S2: Uniform(-1e308, 1e308) is a valid instance whose width b - a overflows. sample()
// returned +inf (a + U (b - a)), getEntropy() +inf, the quantile +inf, the CDF 0 everywhere
// (1 / inf = 0 as the cached 1/width) and the log-density -inf. Everything width-dependent is
// now formed from the half-width b/2 - a/2, which cannot overflow; at ordinary widths the
// results are bit-identical (halving and doubling are exact).
//==============================================================================

TEST(ContractGates, DH2_S2_UniformWidthOverflow) {
    const UniformDistribution u(-1e308, 1e308);
    std::mt19937 rng(7);
    for (int i = 0; i < 1000; ++i) {
        const double x = u.sample(rng);
        ASSERT_TRUE(std::isfinite(x)) << i;
        ASSERT_GE(x, -1e308);
        ASSERT_LE(x, 1e308);
    }
    const auto xs = u.sample(rng, 1000);
    for (const double x : xs) {
        ASSERT_TRUE(std::isfinite(x));
        ASSERT_GE(x, -1e308);
        ASSERT_LE(x, 1e308);
    }
    EXPECT_NEAR(u.getEntropy(), 709.88935582272602, 1e-12);  // log(2e308), mpmath
    EXPECT_EQ(u.getCumulativeProbability(0.0), 0.5);
    EXPECT_EQ(u.getCumulativeProbability(5e307), 0.75);
    EXPECT_EQ(u.getQuantile(0.75), 5e307);
    EXPECT_EQ(u.getQuantile(0.5), 0.0);
    EXPECT_LT(relErr(u.getProbability(0.0), 5e-309), 1e-10);  // subnormal, representable
    EXPECT_NEAR(u.getLogProbability(0.0), -709.88935582272602, 1e-12);
    EXPECT_EQ(u.getMean(), 0.0);
    EXPECT_EQ(u.getMedian(), 0.0);
    // Batch CDF under every strategy: the linear form must not overflow at x - a.
    std::vector<double> in(69, 5e307), out(69, -1.0);
    in[1] = -1e308;
    in[2] = 1e308;
    using PS = detail::PerformanceHint::PreferredStrategy;
    for (PS s : {PS::FORCE_SCALAR, PS::FORCE_VECTORIZED, PS::FORCE_PARALLEL}) {
        u.getCumulativeProbability(std::span<const double>(in), std::span<double>(out),
                                   detail::PerformanceHint{s});
        EXPECT_EQ(out[0], 0.75) << static_cast<int>(s);
        EXPECT_EQ(out[1], 0.0) << static_cast<int>(s);
        EXPECT_EQ(out[2], 1.0) << static_cast<int>(s);
        EXPECT_EQ(out[68], 0.75) << static_cast<int>(s);
        u.getLogProbability(std::span<const double>(in), std::span<double>(out),
                            detail::PerformanceHint{s});
        EXPECT_NEAR(out[0], -709.88935582272602, 1e-12) << static_cast<int>(s);
    }
    // Ordinary widths: the half-width form reproduces the direct one exactly.
    const UniformDistribution o(-3.0, 7.5);
    EXPECT_EQ(o.getCumulativeProbability(1.2), (1.2 - (-3.0)) / 10.5);  // DH3 U1: a quotient
    // lo + p·w, as before the fix; the compiler may contract it to an FMA (AArch64 does).
    const double q = o.getQuantile(0.3);
    EXPECT_TRUE(q == -3.0 + 0.3 * 10.5 || q == std::fma(0.3, 10.5, -3.0)) << q;
    EXPECT_EQ(o.getEntropy(), std::log(10.5));
}

//==============================================================================
// #216 class (DH2): a CDF argument formed as x * rate, rate / x or x / x_m before the special
// function under- or overflowed where the mass is not small. Gamma(0.005, 0.5).cdf(5e-324)
// returned 0 (mass 0.0242; ChiSquared(0.01) is the same instance), Gamma(0.01, 0.01) 0 for
// 5.6e-4, InverseGamma(0.01, 1e-20).cdf(1e308) 1 for 0.99947 (beta / x underflowed to 0),
// Pareto(1e-6, 0.01).cdf(1e303) 1 for 0.99919 ((x - x_m) / x_m overflowed to +inf). The
// arguments are now taken in log space where they leave the normal range. References:
// mpmath, dps 50. Weibull, LogNormal, Exponential, Erlang, Rayleigh were checked and do not
// carry the pattern (log-space already, or the true mass is itself below DBL_MIN).
//==============================================================================

TEST(ContractGates, DH2_Issue216_CdfArgumentUnderOverflow) {
    constexpr double kDenormMin = std::numeric_limits<double>::denorm_min();
    constexpr double kMax = std::numeric_limits<double>::max();
    using PS = detail::PerformanceHint::PreferredStrategy;
    const auto batchAll = [](const auto& d, double x, double want, double tol, const char* who) {
        std::vector<double> xs(69, x), out(69, -1.0);
        xs[3] = 1.0;  // an ordinary element among the extreme ones
        for (PS s : {PS::FORCE_SCALAR, PS::FORCE_VECTORIZED, PS::FORCE_PARALLEL}) {
            d.getCumulativeProbability(std::span<const double>(xs), std::span<double>(out),
                                       detail::PerformanceHint{s});
            EXPECT_LT(relErr(out[0], want), tol) << who << " strategy " << static_cast<int>(s);
            EXPECT_LT(relErr(out[68], want), tol) << who << " strategy " << static_cast<int>(s);
            // The ordinary element agrees with the scalar path to the vector kernels' ulp.
            EXPECT_LT(relErr(out[3], d.getCumulativeProbability(1.0)), 1e-14) << who;
        }
    };

    const GammaDistribution g1(0.005, 0.5);
    EXPECT_LT(relErr(g1.getCumulativeProbability(kDenormMin), 0.0241661948617129), 1e-13);
    batchAll(g1, kDenormMin, 0.0241661948617129, 1e-13, "Gamma(0.005,0.5)");
    const GammaDistribution g2(0.01, 0.01);
    EXPECT_LT(relErr(g2.getCumulativeProbability(kDenormMin), 5.6157674581888378e-4), 1e-13);
    const GammaDistribution g3(0.5, 0.5);
    EXPECT_LT(relErr(g3.getCumulativeProbability(kDenormMin), 1.7735048886036273e-162), 1e-13);
    EXPECT_LT(relErr(g3.getCumulativeProbability(1e-300), 7.9788456080286536e-151), 1e-13);
    const GammaDistribution g4(1e-3, 1e-3);
    EXPECT_LT(relErr(g4.getCumulativeProbability(1e-310), 0.48668764850593823), 1e-13);
    EXPECT_LT(relErr(ChiSquaredDistribution(0.01).getCumulativeProbability(kDenormMin),
                     0.0241661948617129),
              1e-13);
    // Unchanged where the argument is normal: rate 1 at the same x was already right.
    EXPECT_LT(relErr(GammaDistribution(0.005, 1.0).getCumulativeProbability(kDenormMin),
                     0.024250093812704406),
              1e-12);

    const InverseGammaDistribution ig(0.01, 1e-20);
    EXPECT_LT(relErr(ig.getCumulativeProbability(1e308), 0.9994721977110211), 1e-13);
    EXPECT_LT(relErr(ig.getSurvivalProbability(1e308), 5.2780228897890254e-4), 1e-13);
    batchAll(ig, 1e308, 0.9994721977110211, 1e-13, "InverseGamma(0.01,1e-20)");

    const ParetoDistribution pa(1e-6, 0.01);
    EXPECT_LT(relErr(pa.getCumulativeProbability(1e303), 0.9991871694838359), 1e-13);
    EXPECT_LT(relErr(pa.getCumulativeProbability(kMax), 0.99927980045211548), 1e-13);
    EXPECT_LT(relErr(pa.getSurvival(kMax), 7.2019954788452102e-4), 1e-13);
    batchAll(pa, 1e303, 0.9991871694838359, 1e-13, "Pareto(1e-6,0.01)");
    batchAll(pa, kMax, 0.99927980045211548, 1e-13, "Pareto(1e-6,0.01)");
}

//==============================================================================
// #251: below DBL_MIN of the argument the #216 path formed exp(a * log x - lgamma(a + 1)), and
// |a * log x| reaches 745 there, so one rounding in the exponent is hundreds of eps in the
// result: up to 570 eps in the Gamma CDF and 1067 in InverseGamma's survival (Ivy Bridge, AVX
// tier, before the fix). With corvus exact on the other side of DBL_MIN the CDF also stepped
// DOWN there, by 42 ulps at shape 0.5 and 67 at 0.25 (436 at 0.75 on v2.5.0). The argument now
// goes in as a mantissa and a binary exponent. References: mpmath, dps 60.
//==============================================================================

TEST(ContractGates, Issue251_GammaCdfBelowDblMinOfTheArgument) {
    const auto errEps = [](double value, double ref) {
        return std::fabs(value - ref) / (std::numeric_limits<double>::epsilon() * ref);
    };
    struct Row {
        double shape, second, x, ref;
    };
    // Gamma(shape, rate).cdf(x) with rate * x below DBL_MIN.
    for (const Row& r : {Row{0.5, 1.0, 1e-310, 1.1283791670955108e-155},
                         Row{0.75, 1.0, 1e-310, 3.4407644396193834e-233},
                         Row{0.25, 0.5, 3e-308, 1.2209608288974107e-77},
                         Row{0.75, 1e-10, 1e-300, 3.4407644396193915e-233}}) {
        const GammaDistribution g(r.shape, r.second);
        EXPECT_LE(errEps(g.getCumulativeProbability(r.x), r.ref), 8.0)
            << "Gamma(" << r.shape << ", " << r.second << ").cdf(" << r.x << ")";
    }
    // InverseGamma(shape, scale).survival(x) with scale / x below DBL_MIN: the mirror.
    for (const Row& r : {Row{0.5, 1e-20, 1e300, 1.1283791670955126e-160},
                         Row{0.75, 1.0, 1.7e308, 7.308331697200609e-232},
                         Row{0.25, 3e-160, 1e150, 4.59154906968893e-78}}) {
        const InverseGammaDistribution ig(r.shape, r.second);
        EXPECT_LE(errEps(ig.getSurvival(r.x), r.ref), 8.0)
            << "InverseGamma(" << r.shape << ", " << r.second << ").survival(" << r.x << ")";
    }
}

TEST(ContractGates, Issue251_GammaCdfDoesNotStepDownAtDblMin) {
    constexpr double kMin = std::numeric_limits<double>::min();
    for (double shape : {0.25, 0.5, 0.75}) {
        const GammaDistribution g(shape, 1.0);
        double x = kMin;
        for (int i = 0; i < 20; ++i)
            x = std::nextafter(x, 0.0);
        double previous = g.getCumulativeProbability(x);
        for (int i = 0; i < 40; ++i) {
            x = std::nextafter(x, 1.0);
            const double here = g.getCumulativeProbability(x);
            EXPECT_GE(here, previous)
                << "shape " << shape << ", " << (i - 19) << " doubles from DBL_MIN";
            previous = here;
        }
    }
}

//==============================================================================
// #110: the tail-branched normal CDF lived in three shapes with two argument conventions. The
// LogNormal scalar method formed (log x - mu) / sigma and scaled by 1/sqrt(2) inside
// normal_cdf, on corvus's erfc; its batch path formed (log x - mu) * 1/(sigma sqrt 2) and
// called the C library's. So a batch too short for SIMD, which ran the batch's scalar loop,
// disagreed with the scalar method in 10% of values, and with a longer batch. Since v3.0.0 a
// batch of any length runs the same vector code: three elements must give the long batch's bits,
// and the scalar method, on the C library, stays within a few ulp (times |ln F| in the tail).
//==============================================================================

TEST(ContractGates, Issue110_NormalCdfShortBatchGivesLongBatchBits) {
    const auto check = [](const auto& d, double lo, double hi, const char* who) {
        std::mt19937_64 gen(110);
        std::uniform_real_distribution<double> draw(lo, hi);
        std::vector<double> x(15000), whole(x.size()), parts(x.size());
        for (double& v : x)
            v = draw(gen);
        const detail::PerformanceHint hint{
            detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED};
        d.getCumulativeProbability(std::span<const double>(x), std::span<double>(whole), hint);
        int differ = 0;
        double worst = 0.0;
        for (std::size_t i = 0; i < x.size(); i += 3) {
            d.getCumulativeProbability(std::span<const double>(x).subspan(i, 3),
                                       std::span<double>(parts).subspan(i, 3), hint);
        }
        for (std::size_t i = 0; i < x.size(); ++i) {
            differ += std::memcmp(&parts[i], &whole[i], sizeof(double)) == 0 ? 0 : 1;
            const double scalar = d.getCumulativeProbability(x[i]);
            worst = std::max(worst, relErr(parts[i], scalar) / std::max(1.0, -std::log(scalar)));
        }
        EXPECT_EQ(differ, 0) << who << ", of " << x.size();
        EXPECT_LT(worst, 4.0 * std::numeric_limits<double>::epsilon()) << who;
    };
    check(LogNormalDistribution(0.3, 1.2), 1e-6, 30.0, "LogNormal");
    check(GaussianDistribution(1.5, 2.5), -12.0, 15.0, "Gaussian");
    check(GaussianDistribution(0.0, 1.0), -12.0, 15.0, "standard Gaussian");
}

//==============================================================================
// DH3 contract round, 2026-10-10. References: mpmath, dps 50-120 (the truncated-normal moments
// by tn_moments in the hunt oracle). Each gate failed on the unfixed code, as noted per block.
//==============================================================================

namespace {

// Every batch strategy's result for one repeated input, beside the scalar call. 69 elements:
// past the SIMD threshold, with a scalar tail.
template <typename D, typename Op>
void expectAllStrategies(const D& d, double x, double want, double tol, Op op, const char* who) {
    using PS = detail::PerformanceHint::PreferredStrategy;
    std::vector<double> in(69, x), out(69, -1.0);
    for (PS s :
         {PS::FORCE_SCALAR, PS::FORCE_VECTORIZED, PS::FORCE_PARALLEL, PS::MAXIMIZE_THROUGHPUT}) {
        op(d, std::span<const double>(in), std::span<double>(out), detail::PerformanceHint{s});
        for (std::size_t i : {std::size_t{0}, std::size_t{68}}) {
            if (tol == 0.0 || std::isinf(want)) {
                EXPECT_EQ(out[i], want) << who << " strategy " << static_cast<int>(s);
            } else {
                EXPECT_LT(relErr(out[i], want), tol) << who << " strategy " << static_cast<int>(s);
            }
        }
    }
}

const auto kCdfBatch = [](const auto& d, std::span<const double> in, std::span<double> out,
                          const detail::PerformanceHint& h) {
    d.getCumulativeProbability(in, out, h);
};
const auto kPdfBatch = [](const auto& d, std::span<const double> in, std::span<double> out,
                          const detail::PerformanceHint& h) { d.getProbability(in, out, h); };
const auto kLogPdfBatch = [](const auto& d, std::span<const double> in, std::span<double> out,
                             const detail::PerformanceHint& h) { d.getLogProbability(in, out, h); };

}  // namespace

// DH3 U1: Uniform at extreme and near-unit bounds. Unfixed: U(-DBL_MAX, -1e308).getMean() =
// -inf (a + b overflowed with a finite width); U(0, 3e154).getVariance() = inf for 7.5e307
// ((b - a)^2 overflowed); F(b) < 1 wherever w * fl(1/w) != 1: 0.99999999999999989 for
// U(-DBL_MAX, 0) (1/w subnormal) and for U(0, 49); U(0, 1e-320).cdf(5e-321) = +inf and the
// survival -inf (1/w = inf); and the unit-interval fast path took U(0, 1 + 1e-9) and
// U(1e-9, 1) for [0, 1] at tolerance 1e-8: F(b) = 1.000000001, F(a) = 1e-9, density 1, while
// the batch kernels used the true bounds.
TEST(ContractGates, DH3_U1_UniformExtremeBounds) {
    constexpr double kMax = std::numeric_limits<double>::max();
    const UniformDistribution m(-kMax, -1e308);
    EXPECT_EQ(m.getMean(), -1.398846567431158e308);  // (a + b)/2, as getMedian forms it
    EXPECT_EQ(m.getMean(), m.getMedian());
    EXPECT_EQ(m.getMidpoint(), m.getMedian());
    EXPECT_EQ(m.getVariance(), std::numeric_limits<double>::infinity());  // 5.3e614
    EXPECT_LT(relErr(UniformDistribution(0.0, 3e154).getVariance(), 7.5e307), 1e-15);
    EXPECT_EQ(UniformDistribution(-1e300, -9e299).getVariance(), (1e299 * 1e299) / 12.0);

    struct Row {
        double a, b, x, f;
    };
    for (const Row& r : {Row{-kMax, 0.0, 0.0, 1.0}, Row{-kMax, 0.0, -kMax, 0.0},
                         Row{-8e307, 8e307, 8e307, 1.0}, Row{-8e307, 8e307, 4e307, 0.75},
                         Row{0.0, 1e-320, 5e-321, 0.5}, Row{0.0, 1e-320, 1e-320, 1.0},
                         Row{0.0, 49.0, 49.0, 1.0}, Row{0.0, 1.0 + 1e-9, 1.0 + 1e-9, 1.0},
                         Row{1e-9, 1.0, 1e-9, 0.0}, Row{-3.0, 7.5, 1.2, 4.2 / 10.5}}) {
        const UniformDistribution u(r.a, r.b);
        EXPECT_EQ(u.getCumulativeProbability(r.x), r.f) << r.a << " " << r.b << " " << r.x;
        EXPECT_EQ(u.getSurvival(r.x), 1.0 - r.f) << r.a << " " << r.b << " " << r.x;
        expectAllStrategies(u, r.x, r.f, 0.0, kCdfBatch, "Uniform cdf");
    }
    const UniformDistribution nu(1e-9, 1.0);
    const double dens = 1.0 / (1.0 - 1e-9);
    EXPECT_EQ(nu.getProbability(0.5), dens);
    EXPECT_EQ(nu.getLogProbability(0.5), -std::log(1.0 - 1e-9));
    expectAllStrategies(nu, 0.5, dens, 0.0, kPdfBatch, "Uniform(1e-9, 1) pdf");
}

// DH3 T1: TruncatedNormal pdf/logpdf where sigma^2 over- or underflows (both sigma accepted).
// Unfixed: -(x - mu)^2 / (2 sigma^2) gave -0 * inf or 0 * (-inf), NaN under every strategy
// (TN(1e300, 1e299, 1.1e300, 1.5e300).pdf(1.2e300), TN(0, 1e-170, -1e-170, 1e-170).pdf(0)); the
// variance sigma^2 * c2 was +inf for a finite 7e306 at sigma = 1e160.
TEST(ContractGates, DH3_T1_TruncatedNormalSigmaSquaredRange) {
    struct Row {
        double mu, sigma, a, b, x, logpdf;
    };
    for (const Row& r : {Row{1e300, 1e299, 1.1e300, 1.5e300, 1.2e300, -689.5508578866559},
                         Row{0.0, 1e-170, -1e-170, 1e-170, 0.0, 390.90224242208524},
                         Row{0.0, 1e-170, -1e-170, 1e-170, 5e-171, 390.77724242208524}}) {
        const TruncatedNormalDistribution t(r.mu, r.sigma, r.a, r.b);
        EXPECT_LT(std::fabs(t.getLogProbability(r.x) - r.logpdf), 1e-12 * std::fabs(r.logpdf))
            << r.sigma;
        EXPECT_LT(relErr(t.getProbability(r.x), std::exp(r.logpdf)), 1e-12) << r.sigma;
        expectAllStrategies(t, r.x, r.logpdf, 1e-14, kLogPdfBatch, "TN logpdf");
        expectAllStrategies(t, r.x, std::exp(r.logpdf), 1e-12, kPdfBatch, "TN pdf");
    }
    // sigma^2 = 1e320 overflows; c2 = 8.3e-14 for the window (0, 1e-6 sigma).
    const TruncatedNormalDistribution w(0.0, 1e160, 0.0, 1e154);
    EXPECT_LT(relErr(w.getVariance(), 8.333333333333055e306), 1e-12);
}

// DH3 G1: Gamma density where the rate-scaled argument beta * x overflows at shapes >= 20.
// Unfixed: Gamma(100, 1e300).pdf(1e300) formed (inf - alpha)/alpha and log(inf) - inf: NaN
// under every strategy (shape 5 was already 0). Gamma(1.5e308, 2) at 1e308 has a finite
// log-density, -6.85e306, also NaN.
TEST(ContractGates, DH3_G1_GammaDensityRateOverflow) {
    const GammaDistribution g(100.0, 1e300);
    EXPECT_EQ(g.getProbability(1e300), 0.0);
    EXPECT_EQ(g.getLogProbability(1e300), -std::numeric_limits<double>::infinity());
    expectAllStrategies(g, 1e300, 0.0, 0.0, kPdfBatch, "Gamma(100, 1e300) pdf");
    expectAllStrategies(g, 1e300, -std::numeric_limits<double>::infinity(), 0.0, kLogPdfBatch,
                        "Gamma(100, 1e300) logpdf");
    const GammaDistribution h(1.5e308, 2.0);
    EXPECT_LT(relErr(h.getLogProbability(1e308), -6.847689132232862e306), 1e-13);
    expectAllStrategies(h, 1e308, -6.847689132232862e306, 1e-13, kLogPdfBatch,
                        "Gamma(1.5e308, 2) logpdf");
}

// DH3 W1: Weibull moments where Gamma(1 + n/k) overflows or the scale's powers do. Unfixed:
// the variance inf - inf = NaN from k = 0.0117 down (Weibull(0.01, 1e-100) is 7.9e174), the
// skewness and kurtosis NaN at (0.02, 1), (0.01, 1e-100) and (2, 1e200) (Gamma(1 + n/k),
// lambda^n or the variance overflowed), the kurtosis -3 at (0.05, 1e-100) and NaN at
// (0.5, 1e-100) (lambda^4 = 0). Where the true value overflows (+inf rows) +inf is right.
TEST(ContractGates, DH3_W1_WeibullMomentOverflow) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const WeibullDistribution a(0.01, 1e-100);
    EXPECT_LT(relErr(a.getVariance(), 7.886578673647731e174), 1e-12);
    EXPECT_LT(relErr(a.getMean(), 9.332621544394325e57), 1e-12);
    EXPECT_LT(relErr(a.getSkewness(), 1.3818792121546423e52), 1e-12);
    EXPECT_LT(relErr(a.getKurtosis(), 1.0295250013541385e119), 1e-12);
    EXPECT_EQ(WeibullDistribution(0.01, 1.0).getVariance(), kInf);  // 7.9e374
    const WeibullDistribution b(0.003, 1e-100);
    EXPECT_EQ(b.getMean(), kInf);  // 7.2e597
    EXPECT_EQ(b.getVariance(), kInf);
    EXPECT_LT(relErr(b.getSkewness(), 1.8781803558133598e175), 1e-12);
    EXPECT_EQ(b.getKurtosis(), kInf);  // 5.2e399
    const WeibullDistribution c(0.02, 1.0);
    EXPECT_LT(relErr(c.getSkewness(), 6.337061601553519e25), 1e-12);
    EXPECT_LT(relErr(c.getKurtosis(), 9.054851465610302e58), 1e-12);
    EXPECT_LT(relErr(WeibullDistribution(0.05, 1e-100).getKurtosis(), 1.0750720873489566e23),
              1e-12);
    const WeibullDistribution d(2.0, 1e200);
    EXPECT_EQ(d.getVariance(), kInf);  // 2.1e399
    EXPECT_LT(relErr(d.getSkewness(), 0.6311106578189372), 1e-13);
    EXPECT_LT(relErr(d.getKurtosis(), 0.24508930068763807), 1e-13);
    EXPECT_LT(relErr(WeibullDistribution(0.5, 1e-100).getKurtosis(), 84.72), 1e-13);
}

// DH3 G2: Gamma entropy below the Stirling switch took psi from detail::digamma, whose
// asymptotic series stops at 1/(252 x^6) after lifting x past 6: 1.2e-8 absolute at alpha = 6,
// 6.3e-10 at 0.5 (relative 6.9e-9).
TEST(ContractGates, DH3_G2_GammaEntropySmallShape) {
    struct Row {
        double alpha, h;
    };
    for (const Row& r : {Row{0.5, 0.09060992991398835}, Row{3.0, 1.8475785103630111},
                         Row{5.6, 2.218086627766992}, Row{6.0, 2.2569034006230435},
                         Row{20.0, 2.899928334598662}, Row{50.0, 3.3682499483781685}}) {
        // From alpha = 20 the direct form's own alpha log alpha eps cancellation dominates.
        const double tol = r.alpha < 10.0 ? 2e-14 : 6e-14;
        EXPECT_NEAR(GammaDistribution(r.alpha, 1.0).getEntropy(), r.h, tol) << r.alpha;
        EXPECT_NEAR(GammaDistribution(r.alpha, 4.0).getEntropy(), r.h - std::log(4.0), tol)
            << r.alpha;
    }
}

// DH3 T2/T3: TruncatedNormal on narrow windows and just past the closed-form switch. Unfixed:
// log Z from the erfc difference Q(alpha) - Q(beta) lost 1/(alpha * width) of its arguments'
// rounding, so the entropy was off by 7.4e-10 at (20, 20 + 1.41e-6) and 1.3e-9 at
// (37, 37 + 1e-6), and the log-density by as much; the kurtosis took the closed forms from
// c2 = 0.05 max(1, m^2), 8e-13 absolute at (-1.5, -0.5513).
TEST(ContractGates, DH3_T2_TruncatedNormalNarrowWindowsAndKurtosis) {
    struct Row {
        double a, b, h, kurt, logpdf_mid;
    };
    for (const Row& r :
         {Row{20.0, 20.0 + 1.41e-6, -13.471920854015579, -1.1999999998681492, 13.471920853949428},
          Row{37.0, 37.000001, -13.815510560546073, -1.1999999997731028, 13.815510560432031},
          Row{-3.0, -2.999999, -13.81551055782487, -1.1999999999984743, 13.815510557824163},
          Row{0.0, 1e-6, -13.815510557964274, -1.1999999999999658, 13.815510557964316},
          Row{-1.5, -0.5513167019494862, -0.08954339525050585, -1.0235359908519184,
              0.05162480839418757},
          Row{1.182179, 2.924669, 0.20611090042918168, 0.4103303796461589, -0.8802914185414576},
          Row{-3.0, -1.23396, 0.19623333155808514, 0.5233648939064417, -0.927231948877003}}) {
        const TruncatedNormalDistribution t(0.0, 1.0, r.a, r.b);
        EXPECT_NEAR(t.getEntropy(), r.h, 1e-14) << r.a << " " << r.b;
        EXPECT_NEAR(t.getKurtosis(), r.kurt, 3e-14) << r.a << " " << r.b;
        EXPECT_NEAR(t.getLogProbability(0.5 * (r.a + r.b)), r.logpdf_mid, 1e-13)
            << r.a << " " << r.b;
        // sigma = 4 (exact scaling of the bounds) shifts the entropy by log 4.
        const TruncatedNormalDistribution s(0.0, 4.0, 4.0 * r.a, 4.0 * r.b);
        EXPECT_NEAR(s.getEntropy(), r.h + std::log(4.0), 1e-14) << r.a << " " << r.b;
    }
}

// DH3: detail::digamma lifted x past 6 and stopped its series at 1/(252x⁶) (truncation
// 1/(240x⁸) = 2.5e-9 at 6; ψ(1) was −0.57721566727); detail::trigamma stopped at 1/(30x⁹)
// (2.1e-10 at 6). Their consumers (Gamma, InverseGamma, Beta, Fisher-F, Student-t entropies;
// the Gamma, Beta, Student-t and NegativeBinomial fits) carried those errors. Both now lift
// past 10 and run through B₁₄ (first omitted term < 1e-16). References: mpmath, dps 40, at
// the doubles shown; rows straddle the old (6) and new (10) shift points.
TEST(ContractGates, DH3_D1_DigammaTrigammaSeries) {
    struct Row {
        double x, psi, psi1;
    };
    const Row rows[] = {
        {0.001, -1000.5755719318102797, 1000001.6425331958273},
        {0.5, -1.9635100260214234794, 4.9348022005446793094},
        {1.0, -0.57721566490153286061, 1.6449340668482264365},
        {2.5, 0.70315664064524318723, 0.49035775610023486497},
        {5.5, 1.6110931485817511237, 0.19934238698962765913},
        {5.999999999999999, 1.7061176684318003117, 0.18132295573711535448},
        {6.0, 1.7061176684318004727, 0.18132295573711532536},
        {9.5, 2.1977378764029495332, 0.11099728846909903237},
        {9.999999999999998, 2.2517525890667209208, 0.10516633568168576575},
        {10.0, 2.2517525890667211076, 0.10516633568168574612},
        {37.25, 3.6041690730056271675, 0.0272092058039555752},
        {1000.0, 6.9072551956488120521, 0.0010005001666666333334},
    };
    constexpr double kEps = std::numeric_limits<double>::epsilon();
    for (const auto& r : rows) {
        // 16ε of max(1, |ψ|): the recurrence sums up to ~10 terms of size 1/x.
        EXPECT_NEAR(detail::digamma(r.x), r.psi, 16.0 * kEps * std::max(1.0, std::abs(r.psi)))
            << "digamma(" << r.x << ")";
        EXPECT_NEAR(detail::trigamma(r.x), r.psi1, 16.0 * kEps * r.psi1)
            << "trigamma(" << r.x << ")";
    }
}

//==============================================================================
// Hunt-3 continuation, 2026-10-11. References: mpmath, dps 60 (von Mises by log-concave tail
// quadrature of e^{−2κ sin²(s/2)}; the truncated normal and Cauchy in closed form). Each gate
// failed on the unfixed code as noted.
//==============================================================================

// von Mises above κ = 1000 took a wrapped normal in t, 0.5·(1 + erf(z/√2)): 0 for every
// F ≲ 1e-20 (κ = 1e8 at F = 1e-20 read 0, at μ = 0, 2.5, −3, scalar and batch) and ~0.04/κ
// absolute centrally (κ = 1000 + ulp: 2e-5), while the quantile solved the exact law, so
// cdf(quantile(p)) missed p by 7e-2 at p = 1e-10 and returned 0 at 1e-20. The exact masses now
// run to κ = 1e20 and the normal limit in w = 2√κ·sin(t/2) beyond; both sides agree. At
// κ ≥ 9e307 the quantile overflowed 2κ and returned −π for every p ≤ 0.1.
TEST(ContractGates, H3_VonMisesCdfAboveKappa1000) {
    struct Row {
        double mu, kappa, x, want;
    };
    const double k1 = std::nextafter(1000.0, 2000.0);
    const Row rows[] = {
        {0.0, 1e8, -0.0009262340432470076, 9.9999999999999305692e-21},
        {2.5, 1e8, 2.499073765956753, 9.9999999998109139939e-21},
        {-3.0, 1e8, -3.000926234043247, 9.9999999998109139939e-21},
        {0.0, k1, -0.03162277660168379, 0.15869560139334777757},
        {0.0, k1, -0.09486832980505137, 0.0013565622038255720177},
        {0.0, k1, -0.5, 1.7917438606926490745e-55},
    };
    for (const auto& r : rows) {
        const VonMisesDistribution d(r.mu, r.kappa);
        EXPECT_LT(relErr(d.getCumulativeProbability(r.x), r.want), 1e-13)
            << "mu " << r.mu << " kappa " << r.kappa << " x " << r.x;
        expectAllStrategies(d, r.x, r.want, 1e-13, kCdfBatch, "von Mises CDF");
    }
    // Round trips, with the condition number w² ≤ 1400 of the deepest p: 1e-12.
    for (double kappa : {k1, 1e4, 1e8, 1e16, 1e19, 1e21, 1e100, 1.7e308}) {
        const VonMisesDistribution d(0.0, kappa);
        for (double p : {1e-300, 1e-20, 1e-10, 0.1, 0.3}) {
            const double q = d.getQuantile(p);
            EXPECT_LT(q, 0.0) << kappa << " " << p;
            EXPECT_LT(relErr(d.getCumulativeProbability(q), p), 1e-12) << kappa << " " << p;
            if (p >= 0.1) {  // 1 - p exact enough to mirror
                const double qu = d.getQuantile(1.0 - p);
                EXPECT_NEAR(qu, -q, 1e-14 * std::fabs(q)) << kappa << " " << p;
            }
        }
    }
}

// TruncatedNormal on a left-half-infinite window formed F = Φ(ξ)/Φ(β) from ½·erfc(−ξ/√2),
// subnormal from ξ = −37.5: TN(2, 1, −∞, −28).cdf(−37.296) = 0 for 1e-140, at −36.107 off by
// 4.5e-8. And the erfc argument u·INV_SQRT_2 (one ulp below 1/√2, then rounded) put a constant
// 1.18e-13 relative error into Z = Q(α) at α = 30 and 9.8e-14 at α = 37, read straight through
// near the bound: TN(0, 0.5, 15, ∞) and TN(0, 1e-3, 0.037, ∞) there; 1.7e-13 at (2, 1, −∞, −28)
// in the bulk. The arguments are now carried to two doubles and the deep left tail is a ratio
// of scaled tails.
TEST(ContractGates, H3_TruncatedNormalHalfInfiniteWindows) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    struct Row {
        double mean, sd, a, b, x, want, tol;
    };
    const Row rows[] = {
        {2.0, 1.0, -kInf, -28.0, -37.296118031184605, 1.0000000000002739413e-140, 1e-12},
        {2.0, 1.0, -kInf, -28.0, -36.10699230682169, 1.0000000000000115448e-120, 1e-12},
        {2.0, 1.0, -kInf, -28.0, -28.01, 0.74053488116785746286, 2e-15},
        {0.0, 0.5, 15.0, kInf, 15.0000000000005, 2.998257985503900142e-11, 2e-14},
        {0.0, 1e-3, 0.037, kInf, 0.037000000000001, 3.6997392834801391916e-11, 2e-14},
    };
    for (const auto& r : rows) {
        const TruncatedNormalDistribution d(r.mean, r.sd, r.a, r.b);
        EXPECT_LT(relErr(d.getCumulativeProbability(r.x), r.want), r.tol)
            << r.mean << " " << r.sd << " " << r.a << " " << r.b << " x " << r.x;
        expectAllStrategies(d, r.x, r.want, r.tol, kCdfBatch, "truncated normal CDF");
    }
}

// TruncatedNormal inherited S = 1 − F, so the upper tail was capped by F's ulp: 0 for S below
// ~1e-17 (TN(0, 1, 30, ∞).S(38) = 5.9e-119, TN(0, 1, 30, 40).S(39.9) = 4e-151, TN(0, 1, −2, 2)
// one ulp below b = 1.3e-17), a few bits above it (TN(0, 1, −∞, 1) one ulp below b: 1.1e-16
// for 3.2e-17; TN(0, 1, −2, 2).S(1.9999999999) 1.3e-6 off). S is now the CDF kernel on the
// reflected window (TN(0, 1, 37, 37 + 1e-6) one ulp below b: 5.6e-5 off). Two CDF defects
// the reflection exposed are fixed with it: a same-tail window inside the near-bound band took
// Z from an erfc difference good to Q(α)/Z of its terms (F 6e-11 off mid-window at (0, 1e-6)),
// and the band scale φ(α)/Z underflowed past |α| = 38.5 though Z did not
// (TN(0, 1, −40, −30).F(−39.999) = 0 for 3e-154; S(39.999) on (30, 40) likewise). Expected
// values: mpmath, dps 80, regime-split erfc pieces.
TEST(ContractGates, A11_TruncatedNormalSurvivalUpperTail) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    constexpr double kEps = std::numeric_limits<double>::epsilon();
    struct Row {
        double mean, sd, a, b, x, want;
    };
    const Row rows[] = {
        // Right-half-infinite, deep in the tail.
        {0.0, 1.0, 30.0, kInf, 38.0, 5.88057181019683653519e-119},
        {0.0, 0.5, 15.0, kInf, 19.0, 5.88057181019683653519e-119},
        // Right-side window: bulk, past erfc underflow, and the band at b where φ(β) underflows.
        {0.0, 1.0, 30.0, 40.0, 35.0, 2.29259484692683400263e-71},
        {0.0, 1.0, 30.0, 40.0, 39.9, 3.98333273030939322093e-151},
        {0.0, 1.0, 30.0, 40.0, 39.999, 3.04262601322290708215e-154},
        {0.0, 1.0, 37.0, 38.0, 37.999, 1.95322809323307731838e-18},
        // Narrow windows.
        {0.0, 1.0, 0.0, 1e-6, 9.999999999999997e-07, 2.11758236813504508271e-16},
        {0.0, 1.0, 37.0, 37.000001, 37.00000099999999, 7.105295925943542207e-9},
        {0.0, 1.0, 37.0, 37.000001, 37.0000005, 4.99995374999949309008e-1},
        // Central window, one ulp and 1e-10 below b.
        {0.0, 1.0, -2.0, 2.0, 1.9999999999999998, 1.25598807160274718619e-17},
        {0.0, 1.0, -2.0, 2.0, 1.9999999999, 5.65646787983577780651e-12},
        // Left-half-infinite, one ulp below b.
        {0.0, 1.0, -kInf, 1.0, 0.9999999999999999, 3.19300109618201740862e-17},
        // S near 1 (1 − F was already right here; the complement must stay so).
        {0.0, 1.0, -3.0, 3.0, -2.9999999999, 9.99999999999555615374e-1},
        {0.0, 1.0, 30.0, kInf, 30.0000000001, 9.99999996996727139051e-1},
        {0.0, 1.0, -kInf, -30.0, -30.1, 9.50625464334053235438e-1},
    };
    for (const auto& r : rows) {
        const TruncatedNormalDistribution d(r.mean, r.sd, r.a, r.b);
        const DistributionBase& db = d;
        const double s = db.getSurvival(r.x);
        // |ln S|·ε-class: four times the law.
        const double tol = 4.0 * kEps * (1.0 + std::fabs(std::log(r.want)));
        EXPECT_LT(relErr(s, r.want), tol)
            << r.mean << " " << r.sd << " " << r.a << " " << r.b << " x " << r.x << " S " << s;
        EXPECT_LE(std::fabs((s + d.getCumulativeProbability(r.x)) - 1.0), 4.0 * kEps) << r.x;
    }

    // The lower band of a left-tail window, where φ(α) underflows: the CDF, every strategy.
    const TruncatedNormalDistribution left(0.0, 1.0, -40.0, -30.0);
    EXPECT_LT(relErr(left.getCumulativeProbability(-39.999), 3.04262601322290708215e-154), 1e-13);
    expectAllStrategies(left, -39.999, 3.04262601322290708215e-154, 1e-13, kCdfBatch,
                        "truncated normal CDF");

    // A finite hazard deep in the tail: h(x) > ξ (Mills ratio) at TN(0, 1, 30, ∞), x = 38.
    const TruncatedNormalDistribution rh(0.0, 1.0, 30.0, kInf);
    const DistributionBase& rhb = rh;
    EXPECT_TRUE(std::isfinite(rhb.getHazard(38.0)));
    EXPECT_GT(rhb.getHazard(38.0), 38.0);

    // Edges: 1 at and below a, 0 at and above b, ±∞, NaN.
    const TruncatedNormalDistribution c(0.0, 1.0, -2.0, 2.0);
    const DistributionBase& cb = c;
    EXPECT_EQ(cb.getSurvival(-2.0), 1.0);
    EXPECT_EQ(cb.getSurvival(-3.0), 1.0);
    EXPECT_EQ(cb.getSurvival(2.0), 0.0);
    EXPECT_EQ(cb.getSurvival(3.0), 0.0);
    EXPECT_EQ(cb.getSurvival(-kInf), 1.0);
    EXPECT_EQ(cb.getSurvival(kInf), 0.0);
    EXPECT_TRUE(std::isnan(cb.getSurvival(kNaN)));
    EXPECT_EQ(rhb.getSurvival(kInf), 0.0);
    EXPECT_EQ(rhb.getSurvival(30.0), 1.0);

    // Monotone, bit-stepped across the switches of the deep-tail windows: the band edge at b
    // (and its sliver), the scaled-ratio switch where Q(ξ) leaves the normal range
    // (ξ = 37.629), and x = μ + σ·37.629 on the half-infinite window.
    struct Mono {
        double mean, sd, a, b, x;
    };
    const Mono mono[] = {
        {0.0, 1.0, 30.0, 40.0, 39.99375},
        {0.0, 1.0, 30.0, 40.0, 37.629223185902724},
        {0.0, 1.0, 37.0, 38.0, 37.99342105263158},
        {0.0, 1.0, 37.0, 38.0, 37.629223185902724},
        {0.0, 1.0, 30.0, kInf, 37.629223185902724},
        {0.0, 0.5, 15.0, kInf, 18.814611592951362},
        {0.0, 1.0, 0.0, 1e-6, 1e-6},
    };
    for (const auto& m : mono) {
        const TruncatedNormalDistribution d(m.mean, m.sd, m.a, m.b);
        double x = m.x;
        for (int i = 0; i < 2000; ++i)
            x = std::nextafter(x, -kInf);
        double prev = d.getSurvival(x);
        for (int i = 0; i < 4000; ++i) {
            x = std::nextafter(x, kInf);
            const double s = d.getSurvival(x);
            ASSERT_LE(s, prev) << m.a << " " << m.b << " x " << x;
            prev = s;
        }
    }
}

// Cauchy's density was Student-t(1)'s exp(ln c − log1p(z²)) times 1/γ: below DBL_MIN·γ the
// product went through a subnormal and kept its few bits (Cauchy(0, 1e-6) at ∓3.18e153:
// 3.141763e-314 for 3.141593e-314, 5.4e-5), and the exponential carried |ln f|·ε elsewhere
// (3.7e-14 at x = 1e94). It is now c/(1 + z²), c = 1/(πγ), rounded once.
TEST(ContractGates, H3_CauchyDensityIntoSubnormals) {
    const CauchyDistribution d(0.0, 1e-6);
    for (double sgn : {-1.0, 1.0}) {
        const double x = sgn * 3.1830988618379068e+153;
        // Half an ulp of 3.1e-314 is 7.9e-11 of it.
        EXPECT_LT(relErr(d.getProbability(x), 3.1415926535897930054e-314), 1e-10) << x;
        expectAllStrategies(d, x, 3.1415926535897930054e-314, 1e-10, kPdfBatch, "Cauchy PDF");
        EXPECT_LT(relErr(d.getProbability(sgn * 1e94), 3.1830988618379064426e-195), 1e-15);
        expectAllStrategies(d, sgn * 1e94, 3.1830988618379064426e-195, 1e-15, kPdfBatch,
                            "Cauchy PDF");
    }
}

// DH3: six derived constants were 1 ulp off because `1.0 / X` and `PI / k` round twice
// (INV_SQRT_2 low by 1 ulp put ~z²·ulp into every erfc(z·INV_SQRT_2): 1.4e-13 at z = 30).
// Every derived constant must equal the correctly rounded value (mpmath, dps 50).
TEST(ContractGates, DH3_C1_DerivedConstantsCorrectlyRounded) {
    struct Row {
        const char* name;
        double value, expected;
    };
    const Row rows[] = {
        {"ONE_THIRD", detail::ONE_THIRD, 0x1.5555555555555p-2},
        {"ONE_SIXTH", detail::ONE_SIXTH, 0x1.5555555555555p-3},
        {"ONE_TWELFTH", detail::ONE_TWELFTH, 0x1.5555555555555p-4},
        {"E_INV", detail::E_INV, 0x1.78b56362cef38p-2},
        {"PHI_INV", detail::PHI_INV, 0x1.3c6ef372fe950p-1},
        {"PI_INV", detail::PI_INV, 0x1.45f306dc9c883p-2},
        {"INV_LN2", detail::INV_LN2, 0x1.71547652b82fep+0},
        {"INV_SQRT_2PI", detail::INV_SQRT_2PI, 0x1.9884533d43651p-2},
        {"INV_SQRT_2", detail::INV_SQRT_2, 0x1.6a09e667f3bcdp-1},
        {"INV_SQRT_3", detail::INV_SQRT_3, 0x1.279a74590331cp-1},
        {"TWO_PI", detail::TWO_PI, 0x1.921fb54442d18p+2},
        {"PI_OVER_2", detail::PI_OVER_2, 0x1.921fb54442d18p+0},
        {"PI_OVER_3", detail::PI_OVER_3, 0x1.0c152382d7366p+0},
        {"PI_OVER_4", detail::PI_OVER_4, 0x1.921fb54442d18p-1},
        {"PI_OVER_6", detail::PI_OVER_6, 0x1.0c152382d7366p-1},
        {"THREE_PI_OVER_2", detail::THREE_PI_OVER_2, 0x1.2d97c7f3321d2p+2},
        {"FOUR_PI", detail::FOUR_PI, 0x1.921fb54442d18p+3},
        {"NEG_HALF_LN_2PI", detail::NEG_HALF_LN_2PI, -0x1.d67f1c864beb5p-1},
    };
    for (const auto& r : rows)
        EXPECT_EQ(r.value, r.expected) << r.name;
}

// DH3: Poisson's CDF and survival rounded x to the nearest count, so Poisson(3).cdf(2.6)
// returned F(3) = 0.647 where a right-continuous step function gives F(2) = 0.423, as
// Binomial, NegativeBinomial and Geometric do. They floor now; the PMF's documented rounding
// is unchanged.
TEST(ContractGates, DH3_P1_PoissonCdfFloorsNonIntegerX) {
    const auto d = PoissonDistribution::create(3.0).unwrap();
    for (double x : {2.0, 2.4, 2.5, 2.6, 2.999999999999999}) {
        EXPECT_EQ(d.getCumulativeProbability(x), d.getCumulativeProbability(2.0)) << x;
        EXPECT_EQ(d.getSurvival(x), d.getSurvival(2.0)) << x;
    }
    EXPECT_NE(d.getCumulativeProbability(3.0), d.getCumulativeProbability(2.0));
    EXPECT_EQ(d.getCumulativeProbability(0.7), d.getCumulativeProbability(0.0));

    const std::vector<double> in = {2.0, 2.5, 2.6, 2.999999999999999, 3.0, 0.7};
    std::vector<double> out(in.size());
    using PS = detail::PerformanceHint::PreferredStrategy;
    for (PS s : {PS::FORCE_SCALAR, PS::FORCE_VECTORIZED, PS::FORCE_PARALLEL}) {
        d.getCumulativeProbability(std::span<const double>(in), std::span<double>(out),
                                   detail::PerformanceHint{s});
        for (size_t i = 0; i < in.size(); ++i)
            EXPECT_EQ(out[i], d.getCumulativeProbability(in[i]))
                << "x = " << in[i] << ", strategy " << static_cast<int>(s);
    }
}

// InverseGamma at a huge shape took β/x rounded, and the shape amplifies that rounding:
// d log f / d log(β/x) = α − β/x, ~3e9 at α = 1e16 thirty standard deviations out. Half an ulp of
// β/x moved the density 1.6e-7, the CDF 7.4e-8 and the survival function 1.5e-7 relative, though
// x is exact (Gamma(1e16, 1) at the mirrored points is clean: there βx is x). The roundings are
// now carried to first order. β = 3 also takes the delegate's β·(1/x) rounding, so it guards the
// log-density correction's coupling to that product (the last row). References: mpmath at 50
// digits (the last row 60); the 1e-12 leaves room for the incomplete gamma's own error at this
// shape (1.5e-13 at an exact argument).
TEST(ContractGates, H4_InverseGammaReciprocalRoundingAtHugeShape) {
    enum class Op { Pdf, LogPdf, Cdf, Sf };
    struct Row {
        double beta, x;
        Op op;
        double want, tol;
    };
    const Row rows[] = {
        {1.0, 9.999996688805569e-17, Op::Pdf, 3.3142420801521426481e-215, 1e-12},
        {1.0, 9.999999073766057e-17, Op::LogPdf, 11.447632596656798001, 1e-14},
        {1.0, 1.0000003e-16, Op::LogPdf, -395.65671674644297681, 1e-14},
        {1.0, 9.999999073766057e-17, Op::Cdf, 1.0000007525316864383e-20, 1e-12},
        {1.0, 1.0000003e-16, Op::Sf, 4.9075979729434451753e-198, 1e-12},
        {3.0, 2.9999997221298169e-16, Op::LogPdf, 10.3490202699329653, 1e-14},
        {3.0, 2.9999997221298169e-16, Op::Cdf, 1.0000007140421337226e-20, 1e-12},
        // The delegate's product β·fl(1/x) rounds here (by 1e-16 relative; at the β = 3 row
        // above it is exact), so this row fails if the correction and Gamma's own product
        // correction (H5) both carry that rounding, or neither does.
        {3.0, 3.000000900000288e-16, Op::LogPdf, -396.75561709247441498, 1e-14},
    };
    for (const auto& r : rows) {
        const InverseGammaDistribution d(1e16, r.beta);
        switch (r.op) {
            case Op::Pdf:
                EXPECT_LT(relErr(d.getProbability(r.x), r.want), r.tol) << r.beta << " " << r.x;
                expectAllStrategies(d, r.x, r.want, r.tol, kPdfBatch, "inverse gamma pdf");
                break;
            case Op::LogPdf:
                EXPECT_LT(relErr(d.getLogProbability(r.x), r.want), r.tol) << r.beta << " " << r.x;
                expectAllStrategies(d, r.x, r.want, r.tol, kLogPdfBatch, "inverse gamma logpdf");
                break;
            case Op::Cdf:
                EXPECT_LT(relErr(d.getCumulativeProbability(r.x), r.want), r.tol)
                    << r.beta << " " << r.x;
                expectAllStrategies(d, r.x, r.want, r.tol, kCdfBatch, "inverse gamma cdf");
                break;
            case Op::Sf:
                EXPECT_LT(relErr(d.getSurvivalProbability(r.x), r.want), r.tol)
                    << r.beta << " " << r.x;
                break;
        }
    }
}

// Gamma at a huge shape took βx rounded, and the shape amplifies that rounding: d log f / d log(βx)
// = α − βx, ~3e9 at α = 1e16 thirty standard deviations out, so at a non-dyadic rate half an ulp
// of βx moved the log density 1.5e-7 absolute and the CDF 1.5e-7 relative, though x is exact.
// The product's rounding is now carried to first order (fma residual). Erlang delegates to Gamma;
// at k = 2e9 the amplification is ~1e6. Each batch strategy must agree with the scalar path to
// 2 ulp, not bit for bit: the batch takes log x from the vector log (M1 2026-10-12).
// 2 ulp is these rows' tripwire, not a general bound (Fix7C, Kaby Lake, 1.5e6 random points,
// α 20 to 1e22, rates 1e-3 to 1e3): the log density R = α·log1pmx + C − log x differs between
// the paths through log x. |batch − scalar| ≤ 2·max(ulp(R), ulp(log x)), so ≤ 2 ulp of R where
// |R| ≥ |log x| (asserted for these rows). With FP contraction, which the build turns off, it was
// up to 24·max(...). Near a zero of R the ulp distance is unbounded (65536 ulp at R = 4.4e-5,
// Gamma(15795, 512) at 31.08). These rows are 0 ulp in both x86 builds, at most 1 and 3 ulp
// within 1e-12 relative of x; M1 put them at 1-2 (d93e0f8).
// References: mpmath at 60 digits, the CDF by quadrature.
TEST(ContractGates, H5_GammaRateProductRoundingAtHugeShape) {
    using PS = detail::PerformanceHint::PreferredStrategy;
    enum class Op { Pdf, LogPdf, Cdf };
    struct Row {
        double alpha, beta, x;
        Op op;
        double want, tol;
    };
    const Row rows[] = {
        {1e16, 3.0, 3333334333333333.5, Op::LogPdf, -468.24091743850908859, 1e-14},
        {1e16, 3.0, 3333334333333333.5, Op::Pdf, 4.4213343173073725796e-204, 1e-11},
        {1e16, 3.0, 3333332333333333.5, Op::Cdf, 4.9062730810522310327e-198, 1e-12},
        {2e9, 3.0, 667113880.2621666, Op::LogPdf, -460.3280584265334858, 1e-14},
        {2e9, 3.0, 666219453.0711666, Op::Cdf, 4.0118712405962559055e-198, 1e-12},
    };
    for (const auto& r : rows) {
        const GammaDistribution g(r.alpha, r.beta);
        // Erlang's k is an int: from the rows below INT_MAX only, Gamma(1e16, 3) otherwise.
        const ErlangDistribution e(r.alpha < 2147483647.0 ? static_cast<int>(r.alpha) : 1, r.beta);
        std::vector<double> in(69, r.x), out(69, -1.0);
        switch (r.op) {
            case Op::Pdf:
                EXPECT_LT(relErr(g.getProbability(r.x), r.want), r.tol) << r.alpha << " " << r.x;
                expectAllStrategies(g, r.x, r.want, r.tol, kPdfBatch, "gamma pdf");
                break;
            case Op::LogPdf:
                EXPECT_LT(relErr(g.getLogProbability(r.x), r.want), r.tol) << r.alpha << " " << r.x;
                // The 2-ulp batch bound below holds only here (see above).
                ASSERT_GE(std::fabs(r.want), std::fabs(std::log(r.x))) << r.x;
                if (r.alpha < 2147483647.0) {
                    EXPECT_LT(relErr(e.getLogProbability(r.x), r.want), r.tol) << r.x;
                }
                for (PS s : {PS::FORCE_SCALAR, PS::FORCE_VECTORIZED, PS::FORCE_PARALLEL,
                             PS::MAXIMIZE_THROUGHPUT}) {
                    g.getLogProbability(std::span<const double>(in), std::span<double>(out),
                                        detail::PerformanceHint{s});
                    EXPECT_LE(ulpsApart(out[0], g.getLogProbability(r.x)), 2.0)
                        << static_cast<int>(s);
                    EXPECT_LE(ulpsApart(out[68], g.getLogProbability(r.x)), 2.0)
                        << static_cast<int>(s);
                }
                break;
            case Op::Cdf:
                EXPECT_LT(relErr(g.getCumulativeProbability(r.x), r.want), r.tol)
                    << r.alpha << " " << r.x;
                if (r.alpha < 2147483647.0) {
                    EXPECT_LT(relErr(e.getCumulativeProbability(r.x), r.want), r.tol) << r.x;
                }
                for (PS s : {PS::FORCE_SCALAR, PS::FORCE_VECTORIZED, PS::FORCE_PARALLEL,
                             PS::MAXIMIZE_THROUGHPUT}) {
                    g.getCumulativeProbability(std::span<const double>(in), std::span<double>(out),
                                               detail::PerformanceHint{s});
                    EXPECT_LE(ulpsApart(out[0], g.getCumulativeProbability(r.x)), 2.0)
                        << static_cast<int>(s);
                    EXPECT_LE(ulpsApart(out[68], g.getCumulativeProbability(r.x)), 2.0)
                        << static_cast<int>(s);
                }
                break;
        }
    }
}

// Gamma, ChiSquared and Erlang inherited S = 1 − F, which keeps S only to the ulp of F near 1:
// below ~1e-16 it is 0 (Gamma(2, 1).getSurvival(45) for 1.3e-18, a hazard of +inf for 45/46),
// and at a huge shape the upper tail loses relative accuracy (Gamma(1e4, 1) at 10500: 4.3e-7 to
// ~1e-10 relative). S = Q(α, βx) is now formed directly, with βx's rounding carried as the CDF
// carries it, mirrored (a non-dyadic rate at α = 1e16 amplifies half an ulp of βx to 1.5e-7
// relative; the last 1e16 row, S = 1.3e-3, passed as 1 − F and fails without the carry).
// ChiSquared and Erlang delegate, so they are called through DistributionBase&. References:
// mpmath at 60 digits, above shape 2e4 by quadrature (tools/accuracy_vs_mpmath.py).
TEST(ContractGates, A11_GammaFamilySurvivalUpperTail) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    constexpr double kEps = std::numeric_limits<double>::epsilon();
    enum class Cls { Gamma, ChiSquared, Erlang };
    struct Row {
        Cls cls;
        double alpha, beta, x, want, tol;  // tol 0: the |ln S|·ε law, four times
    };
    const Row rows[] = {
        {Cls::Gamma, 2.0, 1.0, 45.0, 1.3167585470527210765e-18, 0.0},
        {Cls::Gamma, 0.001, 1.0, 40.0, 1.0412296580236109492e-22, 0.0},
        {Cls::Gamma, 5.5, 0.7, 90.0, 1.1201010674905907736e-21, 0.0},
        {Cls::Gamma, 25.0, 3.0, 40.0, 1.22494070437302878e-26, 0.0},
        {Cls::Gamma, 40.0, 3.0, 30.0, 1.1480803801482780499e-9, 0.0},
        {Cls::Gamma, 1e4, 1.0, 10500.0, 4.2758724550596472692e-7, 1e-13},
        {Cls::Gamma, 1e5, 1.0, 102500.0, 2.2204960520410972022e-15, 1e-13},
        {Cls::Gamma, 1e5, 1.0, 105000.0, 7.2049596948349205796e-55, 1e-12},
        {Cls::Gamma, 1e16, 1.0, 1.00000009e16, 1.1285911472299371638e-19, 1e-12},
        {Cls::Gamma, 1e16, 3.0, 3333334333333333.5, 4.9071548126574352892e-198, 1e-12},
        {Cls::Gamma, 1e16, 3.0, 3333333433333333.5, 0.0013498981276534780595, 1e-12},
        // S near 1, where 1 − F was already right; the complement must stay so (the second in
        // the #216 range, βx below DBL_MIN).
        {Cls::Gamma, 3.0, 0.7, 0.01, 0.9999999431326196149, 0.0},
        {Cls::Gamma, 0.005, 0.5, 5e-324, 0.9758338051382870999, 0.0},
        {Cls::Gamma, 25.0, 3.0, 8.0, 0.55400122307499568648, 0.0},
        // χ²(k) = Gamma(k/2, ½); Erlang(k, λ) = Gamma(k, λ).
        {Cls::ChiSquared, 5.0, 0.5, 150.0, 3.7274850550625096223e-27, 0.0},
        {Cls::ChiSquared, 1.5, 0.5, 100.0, 1.5541594313896049214e-21, 0.0},
        {Cls::Erlang, 3.0, 0.7, 100.0, 1.0022108784225741856e-27, 0.0},
        {Cls::Erlang, 40.0, 3.0, 30.0, 1.1480803801482780499e-9, 0.0},
    };
    for (const auto& r : rows) {
        const GammaDistribution g(r.alpha, r.beta);
        const ChiSquaredDistribution c(r.cls == Cls::ChiSquared ? 2.0 * r.alpha : 1.0);
        const ErlangDistribution e(r.cls == Cls::Erlang ? static_cast<int>(r.alpha) : 1,
                                   r.cls == Cls::Erlang ? r.beta : 1.0);
        const DistributionBase* pick = &g;
        if (r.cls == Cls::ChiSquared)
            pick = &c;
        else if (r.cls == Cls::Erlang)
            pick = &e;
        const DistributionBase& d = *pick;
        const double s = d.getSurvival(r.x);
        const double tol = r.tol > 0.0 ? r.tol : 4.0 * kEps * (1.0 + std::fabs(std::log(r.want)));
        EXPECT_LT(relErr(s, r.want), tol) << static_cast<int>(r.cls) << " " << r.alpha << " "
                                          << r.beta << " x " << r.x << " S " << s;
        EXPECT_LE(std::fabs((s + d.getCumulativeProbability(r.x)) - 1.0), 4.0 * kEps) << r.x;
    }

    // A finite hazard where S was 0: h = f/S = 45/46 at Gamma(2, 1), x = 45.
    const GammaDistribution g21(2.0, 1.0);
    const DistributionBase& g21b = g21;
    EXPECT_LT(relErr(g21b.getHazard(45.0), 45.0 / 46.0), 1e-14);

    // Edges: 1 at and below 0, 0 at +∞, NaN; 0 where βx overflows (Gamma(2, 1e300) at 1e300).
    const GammaDistribution g(5.5, 0.7);
    const DistributionBase& gb = g;
    EXPECT_EQ(gb.getSurvival(0.0), 1.0);
    EXPECT_EQ(gb.getSurvival(-0.0), 1.0);
    EXPECT_EQ(gb.getSurvival(-3.0), 1.0);
    EXPECT_EQ(gb.getSurvival(-kInf), 1.0);
    EXPECT_EQ(gb.getSurvival(kInf), 0.0);
    EXPECT_TRUE(std::isnan(gb.getSurvival(kNaN)));
    const GammaDistribution wide(2.0, 1e300);
    EXPECT_EQ(static_cast<const DistributionBase&>(wide).getSurvival(1e300), 0.0);

    // Monotone across the switches, S down and F up, in steps of 1e-13 relative in x: the
    // series / continued fraction switch at βx = α + 1 (at shapes below and above
    // STIRLING_PREFACTOR_SHAPE, under kSmallShapeQ, at a non-dyadic rate), Q = DBL_MIN and
    // P = DBL_MIN where the rate carry stops (α = 25, β = 3), the Temme zone's lower edge
    // (α = 1e4, η = −0.6), the carry at α = 1e16, and βx = DBL_MIN. Not bit-stepped: one ulp of x
    // moves ln S by (βx·f/S)·ε, and the incomplete gamma's own rounding is |ln S|·ε-class, the
    // same order in the tails (~100 ulp of S at Q = DBL_MIN) and larger in the bulk below α = 20
    // (tens of ulp), so a bit-stepped S, like F, zig-zags at rounding level everywhere; a step of
    // 1e-13 moves S by ~10x that rounding.
    struct Mono {
        double alpha, beta, x;
    };
    const Mono mono[] = {
        {0.3, 1.0, 1.3},
        {5.5, 0.7, 6.5 / 0.7},
        {19.5, 1.0, 20.5},
        {25.0, 3.0, 26.0 / 3.0},
        {1e3, 1.0, 1001.0},
        {25.0, 3.0, 271.5011491074834},       // Q = DBL_MIN
        {25.0, 3.0, 1.6764798954741084e-12},  // P = DBL_MIN
        {1e4, 1.0, 5135.05541020432},
        {1e16, 3.0, 3333334333333333.5},
        {0.005, 0.5, 2.0 * std::numeric_limits<double>::min()},
    };
    // The step scales with log y's own rounding: near βx = DBL_MIN, log x ≈ −708 carries ~1e-13,
    // and a step moves F by α·h·F while either path's noise is ~α·|ln βx|·ε·F, so a fixed 1e-13
    // equalled the noise at α = 0.005 there and MSVC's libm stepped F down 4 ulp across the
    // log-space seam (CI on 47bea80). h = max(1e-13, 1000·|ln βx|·ε) keeps the step ~1000x the
    // noise on every row (1.6e-10 at the DBL_MIN row; 1e-13 in the bulk).
    for (const auto& m : mono) {
        const GammaDistribution d(m.alpha, m.beta);
        const double h = std::max(1e-13, 1000.0 * std::numeric_limits<double>::epsilon() *
                                             std::abs(std::log(m.beta * m.x)));
        double prev = d.getSurvival(m.x * (1.0 - 200.0 * h));
        double prev_f = d.getCumulativeProbability(m.x * (1.0 - 200.0 * h));
        for (int k = -199; k <= 200; ++k) {
            const double x = m.x * (1.0 + k * h);
            const double s = d.getSurvival(x);
            const double f = d.getCumulativeProbability(x);
            ASSERT_LE(s, prev) << m.alpha << " " << m.beta << " x " << x;
            ASSERT_GE(f, prev_f) << m.alpha << " " << m.beta << " x " << x;
            prev = s;
            prev_f = f;
        }
    }
}

// M1 2026-10-12 seam probe: a discrete quantile decided its count on the CDF side for p <= 1/2
// and on the survival side above (08d48aa). Where F(k) + S(k) misses 1 by more than an ulp of
// 1/2, the two rules disagree at the seam: Q(1/2) = k + 1 but Q(1/2 + ulp) = k. Random parameters
// almost never put F(k) within that gap of 1/2, so each case here bisects a parameter until F(k)
// sits on 1/2 to the last bit, then checks Q(p) non-decreasing through 1/2 at 41 neighbouring
// parameter values. Before the fix: Binomial 27 and NegativeBinomial 1,620 steps down.
namespace {

template <typename Make>
int seamStepsDown(int k, double lo, double hi, bool cdfFallsWithParam, Make make) {
    for (int it = 0; it < 200; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi)
            break;
        auto r = make(mid);
        if (r.isError())
            return 0;
        const bool above = r.unwrap().getCumulativeProbability(static_cast<double>(k)) >= 0.5;
        if (above == cdfFallsWithParam)
            lo = mid;
        else
            hi = mid;
    }
    int down = 0;
    double x = lo;
    for (int i = 0; i < 20; ++i)
        x = std::nextafter(x, -1.0);
    for (int i = 0; i < 41; ++i, x = std::nextafter(x, 2.0)) {
        auto r = make(x);
        if (r.isError())
            continue;
        const auto d = r.unwrap();
        double p = std::nextafter(0.5, 0.0);
        double prev = d.getQuantile(p);
        for (int s = 0; s < 3; ++s) {
            p = std::nextafter(p, 1.0);
            const double q = d.getQuantile(p);
            down += q < prev;
            prev = q;
        }
        const double q = d.getQuantile(0.5 + 1e-12);
        down += q < prev;
    }
    return down;
}

}  // namespace

TEST(ContractGates, M1_DiscreteQuantileMonotoneAcrossHalf) {
    int binom = 0, negbin = 0, poisson = 0, geom = 0;
    for (int n : {10, 31, 100, 1001})
        for (int k = 0; k < n; k += (n > 100 ? n / 37 : 1))
            binom += seamStepsDown(k, 1e-12, 1 - 1e-12, true,
                                   [n](double q) { return BinomialDistribution::create(n, q); });
    for (double r : {0.5, 2.5, 10.0, 100.0})
        for (int k = 0; k <= 120; ++k)
            negbin += seamStepsDown(k, 1e-9, 1 - 1e-9, false, [r](double q) {
                return NegativeBinomialDistribution::create(r, q);
            });
    for (int k = 0; k <= 400; ++k)
        poisson += seamStepsDown(k, 1e-6, 1000.0, true,
                                 [](double l) { return PoissonDistribution::create(l); });
    for (int k = 0; k <= 400; ++k)
        geom += seamStepsDown(k, 1e-9, 1 - 1e-9, false,
                              [](double q) { return GeometricDistribution::create(q); });
    EXPECT_EQ(binom, 0) << "Binomial quantile steps down across p = 1/2";
    EXPECT_EQ(negbin, 0) << "NegativeBinomial quantile steps down across p = 1/2";
    EXPECT_EQ(poisson, 0) << "Poisson quantile steps down across p = 1/2";
    EXPECT_EQ(geom, 0) << "Geometric quantile steps down across p = 1/2";
}

// M1 2026-10-12 seam hunt, finding 1: the von Mises density formed exp(kappa*cos(x - mu) -
// logNormaliser_), with logNormaliser_ = log(2 pi I0(kappa)) close to kappa, so the subtraction
// cancelled: relative error 4e-7 at kappa = 1e10, 1e-3 at 1e13, 78% at 1e16, and from 1e20 the
// density read exactly 1 (log density 0). The reference at the mode is the Hankel series
// sqrt(kappa / (2 pi)) / (1 + 1/(8k) + 9/(128k^2) + 225/(3072k^3)), exact to double here; a point
// off the mode multiplies it by exp(-2 kappa sin^2(t / 2)). Scalar and batch, pdf and logpdf.
TEST(ContractGates, M1_VonMisesDensityAtLargeKappa) {
    for (double k : {1e6, 1e8, 1e10, 1e13, 1e16, 1e20, 1e100, 1e300}) {
        const auto d = VonMisesDistribution::create(0.5, k).unwrap();
        const double mode =
            std::sqrt(k / (2.0 * kPi)) /
            (1.0 + 1.0 / (8.0 * k) + 9.0 / (128.0 * k * k) + 225.0 / (3072.0 * k * k * k));
        for (double z : {0.0, 0.5, 2.0}) {  // standard deviations from the mode
            const double t = z / std::sqrt(k);
            const double x = 0.5 + t;
            const double s = std::sin((x - 0.5) / 2.0);
            const double logWant = std::log(mode) - 2.0 * k * s * s;
            const double want = std::exp(logWant);
            const char* where = z == 0.0 ? "mode" : "off mode";
            EXPECT_LT(relErr(d.getProbability(x), want), 1e-13)
                << "pdf kappa " << k << " " << where;
            EXPECT_LT(std::fabs(d.getLogProbability(x) - logWant),
                      1e-13 * std::fabs(logWant) + 1e-15)
                << "logpdf kappa " << k << " " << where;
            std::vector<double> xs(64, x), r(64);
            d.getProbability(std::span<const double>(xs), std::span<double>(r),
                             {detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED});
            EXPECT_LT(relErr(r[0], want), 1e-13) << "batch pdf kappa " << k << " " << where;
            d.getLogProbability(std::span<const double>(xs), std::span<double>(r),
                                {detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED});
            EXPECT_LT(std::fabs(r[0] - logWant), 1e-13 * std::fabs(logWant) + 1e-15)
                << "batch logpdf kappa " << k << " " << where;
        }
    }
}

// M1 2026-10-12 seam hunt, finding 3: beyond |t| = sqrt(nu) the Student-t tails formed
// log x = log nu - 2 log|t| + log y, a cancellation whose rounding a = nu/2 then multiplied: 2-7x
// the |ln F| eps conditioning law (315 ulp at nu = 100, 1759 at nu = 1000) and non-monotone by
// 113 ulp across neighbouring t near -10 at nu = 100. References: mpmath at 50 digits.
TEST(ContractGates, M1_StudentTTailBeyondSqrtNu) {
    struct Ref {
        double nu, t, F;
    };
    const Ref refs[] = {{100, -10.0, 4.9508444922970695877e-17},
                        {100, -10.000000000000004, 4.9508444922969807965e-17},
                        {100, -12.5, 1.8679624980065483927e-22},
                        {100, -20.0, 4.9971339306684779667e-37},
                        {100, -40.0, 1.2310538010700354086e-63},
                        {1000, -31.625, 5.2553720797866332845e-153},
                        {1000, -40.0, 5.2394260775866804698e-210},
                        {30, -6.0, 6.971384383602371351e-7},
                        {30, -10.0, 2.2876257041148065963e-11}};
    const double eps = std::numeric_limits<double>::epsilon();
    for (const auto& r : refs) {
        const auto d = StudentTDistribution::create(r.nu).unwrap();
        const double bound = 1.5 * std::fabs(std::log(r.F)) * eps + 4.0 * eps;
        EXPECT_LT(relErr(d.getCumulativeProbability(r.t), r.F), bound)
            << "nu " << r.nu << " t " << r.t;
    }
    // Monotone to within the conditioning law's noise: F moves 70-300 ulp per step in t here, so
    // a step down is evaluation noise of that size. Before the fix the worst step down was 117 ulp
    // (nu = 100 from t = -10.001), 86 (nu = 100 from -20) and 556 (nu = 1000 from -31.6); after,
    // 5, 3 and 0. Those figures assume a log that is monotone at the ulp level, as glibc's and
    // Apple's are. The UCRT's (MSVC and clang-cl) jitters by one ulp, which a = nu/2 carries into
    // F as up to nu * ulp(log x) / eps of F's ulps: 277 at nu = 1000 on the first Windows run,
    // against a floor of 500. There the bound is that floor, and the check cannot tell the fix
    // from the cancellation it removed; the conditioning-law check above still holds.
    for (const auto& [nu, t0] : {std::pair{100.0, -10.001}, {100.0, -20.0}, {1000.0, -31.6259}}) {
#if defined(_WIN32)
        const double log_x = std::fabs(std::log(nu / (nu + t0 * t0)));
        const double tolerance = 8.0 + nu * (std::nextafter(log_x, 1.0e300) - log_x) / eps;
#else
        const double tolerance = 8.0;
#endif
        const auto d = StudentTDistribution::create(nu).unwrap();
        double t = t0, prev = d.getCumulativeProbability(t), worst = 0.0;
        for (int i = 0; i < 2000; ++i) {
            t = std::nextafter(t, 0.0);
            const double f = d.getCumulativeProbability(t);
            if (f < prev)
                worst = std::max(worst, (prev - f) / (std::nextafter(prev, 1.0) - prev));
            prev = f;
        }
        EXPECT_LE(worst, tolerance) << "Student-t(" << nu << ") CDF steps down by " << worst
                                    << " ulp across 2000 doubles above t = " << t0;
    }
}

// M1 2026-10-12 seam hunt, finding 4: the Fisher-F log density formed -log B(a, b) + a log y +
// b log(1 - y) - log x, whose terms of size (a + b) log 2 cancel: absolute error about
// 5 (d1 + d2) eps, 1.25e-5 at d1 = d2 = 1e10 and 1.8e-12 at 1e4. Beta's Stirling form has no large
// terms. References: mpmath at 60 digits.
TEST(ContractGates, M1_FisherFLogDensityAtLargeDf) {
    struct Ref {
        double d1, d2, x, logf, tol;
    };
    const Ref refs[] = {{1e10, 1e10, 1.0, 9.900839751180610368892, 0},
                        {1e8, 1e8, 1.0, 7.598254655711564684874, 0},
                        {1e6, 1e6, 1.0, 5.295669315217519000898, 0},
                        {1e4, 1e4, 1.0, 2.993059472223514983505, 0},
                        {1e6, 1e4, 0.9, -25.00758834198081014309, 0},
                        {40.0, 60.0, 1.3, -0.3632757989532677294201, 0},
                        {5e7, 2e3, 2.0, -191.3004921004792252638, 0},
                        {100.0, 1e12, 0.5, -7.928805521799903239464, 0},
                        // steep: d log f / dx ~ 5e5 here, so x's own rounding costs ~1e-10
                        {1e10, 1e10, 1.0001, -2.598010353182595795506, 1e-9}};
    for (const auto& r : refs) {
        const auto d = FDistribution::create(r.d1, r.d2).unwrap();
        const double tol = r.tol > 0 ? r.tol : 1e-12 + 1e-14 * std::fabs(r.logf);
        EXPECT_LT(std::fabs(d.getLogProbability(r.x) - r.logf), tol)
            << "F(" << r.d1 << ", " << r.d2 << ").logpdf(" << r.x << ")";
        std::vector<double> xs(16, r.x), out(16);
        d.getLogProbability(std::span<const double>(xs), std::span<double>(out),
                            {detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED});
        EXPECT_LT(std::fabs(out[0] - r.logf), tol)
            << "batch F(" << r.d1 << ", " << r.d2 << ").logpdf(" << r.x << ")";
    }
}

// M1 2026-10-12 survival sweep: the rate-product correction (H5) was skipped whenever P or Q was
// below DBL_MIN, so at a subnormal result Gamma(1e16, 3) returned P or Q at fl(3x), the rate-1
// value, 1.9e-7 relative off (3.4e7 subnormal ulps): getSurvival(3333334586838174.5) read
// 8.8577831194515863e-310 for 8.8577847861190941e-310. A subnormal P or Q still carries ~47 bits,
// ample for a 1.9e-7 correction. Reference: mpmath at 60 digits.
TEST(ContractGates, M1_GammaRateCorrectionAtSubnormalResult) {
    const GammaDistribution g(1e16, 3.0);
    const double x = 3333334586838174.5;
    const double want = 8.8577847861190941e-310;
    EXPECT_LT(relErr(g.getSurvival(x), want), 2e-12) << g.getSurvival(x);
    // The uncorrected value is the rate-1 one at the rounded product: the two must differ here.
    const GammaDistribution g1(1e16, 1.0);
    EXPECT_NE(g.getSurvival(x), g1.getSurvival(3.0 * x));
    // InverseGamma's CDF is Q(alpha, beta/x) with the same guard in its correction
    // (correctedIncompleteGamma): the mirror case, x = fl(1/3333334586838174.5).
    const InverseGammaDistribution ig(1e16, 3.0);
    EXPECT_LT(relErr(ig.getCumulativeProbability(2.999998871846067e-16), 8.8577847157225207e-310),
              2e-12)
        << ig.getCumulativeProbability(2.999998871846067e-16);
}

// Fix7 (discrete contracts, 2026-10-12). References: mpmath at 80 digits; a quantile past 2^53 is
// the exact integer quantile rounded up to the next double.
namespace {
const stats::detail::PerformanceHint kFix7Vectorized{
    stats::detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED};
const stats::detail::PerformanceHint kFix7Parallel{
    stats::detail::PerformanceHint::PreferredStrategy::FORCE_PARALLEL};

// The documented rule, checked on the distribution's own F and S at the returned count and at
// the representable count just below it.
void expectQuantileRule(const NegativeBinomialDistribution& d, double prob, double k) {
    ASSERT_TRUE(std::isfinite(k)) << prob;
    const double below = std::nextafter(k, 0.0);
    if (prob <= 0.5) {
        EXPECT_GE(d.getCumulativeProbability(k), prob) << k;
        EXPECT_LT(d.getCumulativeProbability(below), prob) << below;
    } else {
        EXPECT_LE(d.getSurvival(k), 1.0 - prob) << k;
        EXPECT_GT(d.getSurvival(below), 1.0 - prob) << below;
    }
}
}  // namespace

// Geometric and NegativeBinomial quantiles stopped at 2^53 = 9007199254740992 on both sides of ½
// (a search cap): Geometric(1e-20).Q(½) returned 2^53 for 6.93e19, Geometric(1e-300).Q(0.3) 2^53
// for 3.6e299. The search now runs on past 2^53 over representable counts, ending at +∞.
TEST(ContractGates, Fix7_NegBinomQuantilePast2to53) {
    struct Case {
        double r, p, prob, want;
    };
    const Case cases[] = {
        {1.0, 1e-20, 0.5, 6.931471805599454e+19},
        {1.0, 1e-300, 0.3, 3.566749439387324e+299},
        {1.0, 1e-16, 0.9, 2.302585092994046e+16},
        {1.0, 1e-300, 0.9999, 9.210340371976293e+300},
        {1.0, 1e-300, 1.0 - 0x1p-53, 3.6736800569677104e+301},
        {3.0, 1e-20, 0.5, 2.6740603137235606e+20},
        {3.0, 1e-20, 0.1, 1.1020653282493212e+20},
        {0.5, 1e-20, 0.9, 1.3527717270477077e+20},
        {20.0, 1e-18, 0.5, 1.9667672423305667e+19},
    };
    for (const Case& c : cases) {
        const NegativeBinomialDistribution d(c.r, c.p);
        const double k = d.getQuantile(c.prob);
        // The search is exact on the library's F and S (expectQuantileRule); its distance from the
        // true quantile is their error there. At r = 1 that is a few ulp; I_p(r, k+1) at
        // b = k + 1 ~ 1e20 is off ~7e-15 absolute in F, which moves the count ~6e-15 relative.
        if (c.r == 1.0)
            EXPECT_LE(ulpsApart(k, c.want), 4.0)
                << "Geometric(" << c.p << ").Q(" << c.prob << ") = " << k;
        else
            EXPECT_LT(relErr(k, c.want), 1e-13)
                << "NB(" << c.r << ", " << c.p << ").Q(" << c.prob << ") = " << k;
        expectQuantileRule(d, c.prob, k);
        if (c.r == 1.0) {
            const GeometricDistribution g(c.p);
            EXPECT_EQ(g.getQuantile(c.prob), k);
        }
    }
    // Past DBL_MAX no finite count qualifies: 1.4e323 at p = denorm_min.
    EXPECT_EQ(GeometricDistribution(5e-324).getQuantile(0.5),
              std::numeric_limits<double>::infinity());
}

// Q(1) was special-cased against the rule (the smallest k with S(k) ≤ 0): Geometric(1).Q(1) and
// NegativeBinomial(2, 1).Q(1) returned +∞, Bernoulli(0).Q(1) 1 and Binomial(10, 0).Q(1) 10, though
// each puts all its mass at 0. Q(1) is now the support's upper end in every discrete.
TEST(ContractGates, Fix7_QuantileAtOneIsSupportUpperEnd) {
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_EQ(GeometricDistribution(1.0).getQuantile(1.0), 0.0);
    EXPECT_EQ(NegativeBinomialDistribution(2.0, 1.0).getQuantile(1.0), 0.0);
    EXPECT_EQ(BernoulliDistribution(0.0).getQuantile(1.0), 0.0);
    EXPECT_EQ(BinomialDistribution(10, 0.0).getQuantile(1.0), 0.0);
    EXPECT_EQ(BernoulliDistribution(1.0).getQuantile(1.0), 1.0);
    EXPECT_EQ(BernoulliDistribution(0.3).getQuantile(1.0), 1.0);
    EXPECT_EQ(BinomialDistribution(10, 1.0).getQuantile(1.0), 10.0);
    EXPECT_EQ(BinomialDistribution(10, 0.3).getQuantile(1.0), 10.0);
    EXPECT_EQ(DiscreteDistribution(-2, 3).getQuantile(1.0), 3.0);
    EXPECT_EQ(GeometricDistribution(0.5).getQuantile(1.0), inf);
    EXPECT_EQ(NegativeBinomialDistribution(2.0, 0.5).getQuantile(1.0), inf);
    EXPECT_EQ(PoissonDistribution(1.0).getQuantile(1.0), inf);
    // The degenerate ones agree with their own quantiles just below 1, and S is 0 there.
    EXPECT_EQ(GeometricDistribution(1.0).getQuantile(1.0 - 0x1p-53), 0.0);
    EXPECT_EQ(NegativeBinomialDistribution(2.0, 1.0).getQuantile(0.7), 0.0);
    EXPECT_EQ(BinomialDistribution(10, 0.0).getQuantile(0.7), 0.0);
    EXPECT_EQ(NegativeBinomialDistribution(2.0, 1.0).getSurvival(0.0), 0.0);
    EXPECT_EQ(BinomialDistribution(10, 0.0).getSurvival(0.0), 0.0);
}

// NegativeBinomial(1e-300, ½).getProbability(1e300) was NaN: log1p(k/r) overflowed to +∞ and
// binomial_log_pmf's deviance logged the underflowed quotient r/(n·p) = 0, another +∞.
TEST(ContractGates, Fix7_NegBinomPmfAtExtremeCounts) {
    struct Case {
        double r, k, logpmf;
    };
    const Case cases[] = {
        {1e-300, 1e300, -6.931471805599454e+299}, {1e-300, 1.0, -691.4686750787737},
        {1e-300, 10.0, -700.0095847968072},       {1e-300, 1e10, -6931472519.400832},
        {5e-324, 1.0, -745.1332191019412},        {5e-324, 25.0, -764.9876272602481},
        {5e-324, 1e300, -6.931471805599454e+299},
    };
    for (const Case& c : cases) {
        const NegativeBinomialDistribution d(c.r, 0.5);
        const double lp = d.getLogProbability(c.k);
        EXPECT_LT(relErr(lp, c.logpmf), 1e-13)
            << "NB(" << c.r << ", ½).logpmf(" << c.k << ") = " << lp;
        const double pmf = d.getProbability(c.k);
        const double want = std::exp(c.logpmf);
        if (want < std::numeric_limits<double>::min())  // subnormal or 0: within one step
            EXPECT_LE(std::fabs(pmf - want), std::numeric_limits<double>::denorm_min())
                << "pmf(" << c.k << ") = " << pmf;
        else
            EXPECT_LT(relErr(pmf, want), 1e-10) << "pmf(" << c.k << ") = " << pmf;
        std::vector<double> xs(16, c.k), out(16);
        d.getLogProbability(std::span<const double>(xs), std::span<double>(out), kFix7Vectorized);
        EXPECT_EQ(out[0], lp) << "batch logpmf(" << c.k << ")";
        d.getProbability(std::span<const double>(xs), std::span<double>(out), kFix7Vectorized);
        EXPECT_EQ(out[0], d.getProbability(c.k)) << "batch pmf(" << c.k << ")";
    }
    const NegativeBinomialDistribution d(1e-300, 0.5);
    EXPECT_EQ(d.getCumulativeProbability(1e300), 1.0);
    EXPECT_EQ(d.getSurvival(1e300), 0.0);
    EXPECT_EQ(d.getCumulativeProbability(0.0), 1.0);  // p^r = 1 − 6.9e-301
    EXPECT_LT(relErr(d.getSurvival(0.0), 6.931471805599453e-301), 1e-13) << d.getSurvival(0.0);
}

// The pmf rounds x to the nearest integer and the CDF floors it, in every discrete: x in (−½, 0)
// is the count 0 for the pmf and below the support for the CDF. Poisson.pmf(−1e-300) returned 0
// where Binomial, NegativeBinomial, Geometric and Bernoulli returned pmf(0), and Discrete returned
// 0 at every non-integer, against its header's rounding.
namespace {
template <class D>
void checkPmfRoundsCdfFloors(const D& d, const char* name) {
    const double pmf0 = d.getProbability(0.0);
    const double lpmf0 = d.getLogProbability(0.0);
    ASSERT_GT(pmf0, 0.0) << name;
    for (double x : {-1e-300, -0.4, -0.0, 0.4}) {
        EXPECT_EQ(d.getProbability(x), pmf0) << name << ".pmf(" << x << ")";
        EXPECT_EQ(d.getLogProbability(x), lpmf0) << name << ".logpmf(" << x << ")";
        if (x < 0.0) {
            EXPECT_EQ(d.getCumulativeProbability(x), 0.0) << name << ".cdf(" << x << ")";
            EXPECT_EQ(d.getSurvival(x), 1.0) << name << ".sf(" << x << ")";
        }
    }
    EXPECT_EQ(d.getProbability(-0.5), 0.0) << name;  // rounds to −1
    EXPECT_EQ(d.getLogProbability(-0.5), -std::numeric_limits<double>::infinity()) << name;
    const std::vector<double> xs = {-1e-300, -0.4, -0.5, 0.0, 0.4, -1e-300, -0.4, -0.5,
                                    -1e-300, -0.4, -0.5, 0.0, 0.4, -1e-300, -0.4, -0.5};
    std::vector<double> out(xs.size());
    for (const auto& hint : {kFix7Vectorized, kFix7Parallel}) {
        d.getProbability(std::span<const double>(xs), std::span<double>(out), hint);
        for (std::size_t j = 0; j < xs.size(); ++j)
            EXPECT_EQ(out[j], d.getProbability(xs[j])) << name << " batch pmf " << xs[j];
        d.getLogProbability(std::span<const double>(xs), std::span<double>(out), hint);
        for (std::size_t j = 0; j < xs.size(); ++j)
            EXPECT_EQ(out[j], d.getLogProbability(xs[j])) << name << " batch logpmf " << xs[j];
    }
}
}  // namespace

TEST(ContractGates, Fix7_DiscretePmfRoundsCdfFloors) {
    checkPmfRoundsCdfFloors(PoissonDistribution(2.0), "Poisson");
    checkPmfRoundsCdfFloors(BinomialDistribution(5, 0.3), "Binomial");
    checkPmfRoundsCdfFloors(NegativeBinomialDistribution(2.0, 0.3), "NegativeBinomial");
    checkPmfRoundsCdfFloors(GeometricDistribution(0.3), "Geometric");
    checkPmfRoundsCdfFloors(BernoulliDistribution(0.3), "Bernoulli");
    const DiscreteDistribution discrete(0, 3);
    checkPmfRoundsCdfFloors(discrete, "Discrete");
    // Discrete rounds at every non-integer, not only beside 0.
    EXPECT_EQ(discrete.getProbability(2.4), discrete.getProbability(2.0));
    EXPECT_EQ(discrete.getProbability(3.4), discrete.getProbability(3.0));
    EXPECT_EQ(discrete.getProbability(3.5), 0.0);
}

// getHazard on a discrete distribution mixed two counts: the pmf rounds x to nearest while S
// floors it, so Geometric(0.3).getHazard(0.5) read pmf(1)/S(0) = 0.3 and
// getHazard(0.49999999999999994) read pmf(0)/S(0) = 0.4286. Decision (b): both are evaluated at
// floor(x), so h is a step function constant on [k, k+1). Two-sided: the expected value is
// pmf(k)/S(k) from the integer k, where the two roundings agree, and each non-integer x must give
// that value bit for bit.
TEST(ContractGates, DiscreteHazardFloorsBothFactors) {
    const auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
    const auto atK = [](const DistributionBase& d, double k) {
        const double s = d.getSurvival(k);
        return s <= 0.0 ? std::numeric_limits<double>::infinity() : d.getProbability(k) / s;
    };
    const auto check = [&](const DistributionBase& d, const char* name, double lo, double hi) {
        ASSERT_TRUE(d.isDiscrete()) << name;
        for (double k = lo; k <= hi; k += 1.0) {
            const double want = atK(d, k);
            EXPECT_EQ(bits(d.getHazard(k)), bits(want)) << name << " h(" << k << ")";
            for (double x : {k + 0.25, k + 0.5, k + 0.75, std::nextafter(k + 1.0, k)}) {
                if (std::floor(x) != k)
                    continue;
                EXPECT_EQ(bits(d.getHazard(x)), bits(want))
                    << name << " h(" << x << ") = " << d.getHazard(x) << ", h(" << k
                    << ") = " << want;
            }
        }
        // Edges: -0 is 0, a negative non-integer floors below the support, NaN propagates.
        EXPECT_EQ(bits(d.getHazard(-0.0)), bits(d.getHazard(0.0))) << name;
        EXPECT_EQ(bits(d.getHazard(-0.5)), bits(atK(d, -1.0))) << name << " h(-0.5)";
        EXPECT_TRUE(std::isnan(d.getHazard(std::numeric_limits<double>::quiet_NaN()))) << name;
        EXPECT_EQ(bits(d.getHazard(std::numeric_limits<double>::infinity())),
                  bits(atK(d, std::numeric_limits<double>::infinity())))
            << name << " h(+inf)";
        EXPECT_EQ(bits(d.getHazard(-std::numeric_limits<double>::infinity())),
                  bits(atK(d, -std::numeric_limits<double>::infinity())))
            << name << " h(-inf)";
    };

    const GeometricDistribution geo(0.3);
    EXPECT_EQ(bits(geo.getHazard(0.5)), bits(geo.getHazard(0.49999999999999994)));
    EXPECT_LT(relErr(geo.getHazard(0.5), 0.3 / 0.7), 1e-15);
    check(geo, "Geometric(0.3)", 0.0, 12.0);
    check(PoissonDistribution(3.5), "Poisson(3.5)", 0.0, 15.0);
    check(BinomialDistribution(10, 0.4), "Binomial(10, 0.4)", 0.0, 10.0);
    check(NegativeBinomialDistribution(4.0, 0.35), "NegativeBinomial(4, 0.35)", 0.0, 20.0);
    check(BernoulliDistribution(0.3), "Bernoulli(0.3)", 0.0, 1.0);
    check(DiscreteDistribution(-3, 5), "Discrete(-3, 5)", -3.0, 5.0);

    // A continuous distribution is not floored: Exponential's hazard is the rate everywhere.
    const ExponentialDistribution e(2.0);
    EXPECT_LT(relErr(e.getHazard(0.5), 2.0), 1e-15);
    EXPECT_FALSE(e.isDiscrete());
}

//==============================================================================
// Fix7C contract round, 2026-10-12. References: mpmath at 50-100 digits, the incomplete gamma
// by quadrature (tools/accuracy_vs_mpmath.py's _gamma_pq_quad). Each gate failed on the unfixed
// code, as noted per block.
//==============================================================================

// The rate-product correction (H5) and InverseGamma's reciprocal one (H4) carried the rounding
// of βx (β/x, 1/x) to first order. The second-order term, ~α·ε²/8, is 6e-17 at α = 1e16 but
// 6e-13 at 1e20, and in the CDF the dropped e²·(log P)''/2 grows as fast. Unfixed, every row
// erred 400 to 1.7e5 ulp (Gamma(1e20, 3).getSurvival(3.3333333333333336e19) read
// 0.49999967317329264); fixed, at most 11 ulp, the incomplete gamma's own error. 1e-14 is
// ~45 ulp: below every unfixed error, above every fixed one.
TEST(ContractGates, Fix7C_GammaRateProductSecondOrderAtShape1e20) {
    enum class Op { LogPdf, Cdf, Sf };
    struct Row {
        double alpha, beta, x;
        Op op;
        double want;
    };
    const Row gamma_rows[] = {
        {1e20, 3.0, 3.3333333333333336e19, Op::Sf, 0.49999967317318581917},
        {1e20, 1.1, 9.090909091363635e19, Op::Cdf, 0.69146229490901825994},
        {1e21, 3.0, 3.333333333544152e20, Op::Sf, 0.022750082210499277675},
        {1e22, 0.7, 1.4285714285285717e22, Op::Cdf, 0.0013499393868224739604},
        {1e21, 3.0, 3.333333333333333e20, Op::LogPdf, -23.997469720976190151},
        {1e22, 0.7, 1.4285714285285717e22, Op::LogPdf, -31.104021506400150461},
    };
    for (const auto& r : gamma_rows) {
        const GammaDistribution g(r.alpha, r.beta);
        switch (r.op) {
            case Op::LogPdf:
                EXPECT_LT(relErr(g.getLogProbability(r.x), r.want), 1e-14) << r.alpha;
                expectAllStrategies(g, r.x, r.want, 1e-14, kLogPdfBatch, "gamma logpdf");
                break;
            case Op::Cdf:
                EXPECT_LT(relErr(g.getCumulativeProbability(r.x), r.want), 1e-14) << r.alpha;
                expectAllStrategies(g, r.x, r.want, 1e-14, kCdfBatch, "gamma cdf");
                break;
            case Op::Sf:
                EXPECT_LT(relErr(g.getSurvival(r.x), r.want), 1e-14) << r.alpha;
                break;
        }
    }
    const Row inverse_rows[] = {
        {1e20, 3.0, 2.9999999994e-20, Op::Cdf, 0.022750183213910206584},
        {1e20, 0.7, 7.0000000007e-21, Op::Sf, 0.15865528440297507974},
        {1e22, 1.1, 1.1000000000330002e-22, Op::Sf, 0.0013498721513122873492},
        {1e21, 3.0, 2.9999999998102635e-21, Op::LogPdf, 68.51388216192416757},
    };
    for (const auto& r : inverse_rows) {
        const InverseGammaDistribution d(r.alpha, r.beta);
        switch (r.op) {
            case Op::LogPdf:
                EXPECT_LT(relErr(d.getLogProbability(r.x), r.want), 1e-14) << r.alpha;
                expectAllStrategies(d, r.x, r.want, 1e-14, kLogPdfBatch, "inverse gamma logpdf");
                break;
            case Op::Cdf:
                EXPECT_LT(relErr(d.getCumulativeProbability(r.x), r.want), 1e-14) << r.alpha;
                expectAllStrategies(d, r.x, r.want, 1e-14, kCdfBatch, "inverse gamma cdf");
                break;
            case Op::Sf:
                EXPECT_LT(relErr(d.getSurvivalProbability(r.x), r.want), 1e-14) << r.alpha;
                break;
        }
    }
}

// InverseGamma's density where 1/x overflows (x < 5.6e-309) was taken as its x → 0 limit, 0,
// which it is not for a small β: InverseGamma(1e10, 1e-300) at 1.0003e-310 is 1.35e119 (unfixed
// pdf 0, logpdf −inf, every strategy). It is now taken from β/x. Where β/x overflows as well the
// density is 0, before and after.
TEST(ContractGates, Fix7C_InverseGammaDensityPastReciprocalOverflow) {
    const InverseGammaDistribution big(1e10, 1e-300);
    const double x = 1.00030009002705e-310;
    EXPECT_LT(relErr(big.getLogProbability(x), 274.30504534320583559), 1e-15);
    EXPECT_LT(relErr(big.getProbability(x), 1.3463796870432781828e119), 1e-13);
    expectAllStrategies(big, x, 274.30504534320583559, 1e-15, kLogPdfBatch, "IG logpdf");
    expectAllStrategies(big, x, 1.3463796870432781828e119, 1e-13, kPdfBatch, "IG pdf");
    // Below STIRLING_PREFACTOR_SHAPE, the direct form.
    const InverseGammaDistribution low(3.0, 1e-300);
    EXPECT_LT(relErr(low.getLogProbability(3e-310), -3333332555.5420083177), 1e-15);
    expectAllStrategies(low, 3e-310, -3333332555.5420083177, 1e-15, kLogPdfBatch, "IG logpdf");
    // β/x overflows: the density is 0.
    const InverseGammaDistribution unit(2.0, 1.0);
    EXPECT_EQ(unit.getLogProbability(1e-310), -std::numeric_limits<double>::infinity());
    EXPECT_EQ(unit.getProbability(1e-310), 0.0);
}

// Gamma's and InverseGamma's Stirling log density (α ≥ 20) took log(βx/α) from the product or
// the ratio, subnormal or 0 where βx/α < DBL_MIN (#264): Gamma(1e16, 1).logpdf(DBL_MIN) = −inf
// for −7.44e18, Gamma(1e16, 3).logpdf(2.97e-308) 1.4e-4 relative off, Gamma(1e14, 1) at DBL_MIN
// 1.1e-6, InverseGamma(1e16, 1) at 4.494e307 −inf, InverseGamma(1e16, 3) at 1e308 6.7e-4 off,
// every strategy. log(βx) is now log β + log x there, the CDF's #216 form.
TEST(ContractGates, Fix7C_GammaLogDensityAtSubnormalRateProduct) {
    const double dbl_min = std::numeric_limits<double>::min();
    struct Row {
        double alpha, beta, x, want;
    };
    const Row gamma_rows[] = {
        {1e16, 3.0, 2.9667651446762683e-308, -7428514856590488740.4},
        {1e16, 1.0, dbl_min, -7442377800201687645.8},
        {1e14, 1.0, dbl_min, -73963260983417350.984},
        {1e18, 0.5, 1e-310, -7.5494105768260693199e20},
        {1e20, 3.0, 1e-300, -7.3472861746942650916e22},
        {25.0, 3.0, 5e-324, -17893.881148294559872},
    };
    for (const auto& r : gamma_rows) {
        const GammaDistribution g(r.alpha, r.beta);
        EXPECT_LT(relErr(g.getLogProbability(r.x), r.want), 1e-14) << r.alpha << " " << r.x;
        expectAllStrategies(g, r.x, r.want, 1e-14, kLogPdfBatch, "gamma logpdf");
    }
    const Row inverse_rows[] = {
        {1e16, 1.0, 4.494e307, -7442377282108399624.9},
        {1e16, 3.0, 1e308, -7439389578414027611.1},
        {1e14, 1.0, std::numeric_limits<double>::max(), -74101890419530758.214},
        {1e20, 1.0, 4.494e307, -7.5344806858281607615e22},
    };
    for (const auto& r : inverse_rows) {
        const InverseGammaDistribution d(r.alpha, r.beta);
        EXPECT_LT(relErr(d.getLogProbability(r.x), r.want), 1e-14) << r.alpha << " " << r.x;
        expectAllStrategies(d, r.x, r.want, 1e-14, kLogPdfBatch, "inverse gamma logpdf");
    }
}

// Cauchy accepted a subnormal γ, whose cached 1/γ is inf below 5.6e-309: Cauchy(0, 5e-324).pdf(0)
// was NaN. γ < DBL_MIN is now rejected, as HalfNormal and Rayleigh reject a σ whose square is
// not normal. Past z's overflow, |x − x₀| > DBL_MAX·γ, the density read 0 and the log density
// −inf (Cauchy(0, 1e-300) at 1e10: 3.18e-321 and −737.97); where x − x₀ overflowed, z did too
// though it is 2 at Cauchy(−1e308, 1e308) at 1e308 (density 0 for 6.4e-310, CDF 1 for 0.85).
TEST(ContractGates, Fix7C_CauchySubnormalScaleAndOverflowedZ) {
    const double dbl_min = std::numeric_limits<double>::min();
    for (double g : {5e-324, 1e-310, dbl_min / 2.0}) {
        EXPECT_THROW(CauchyDistribution(0.0, g), std::invalid_argument) << g;
        CauchyDistribution c;
        EXPECT_TRUE(c.trySetGamma(g).isError()) << g;
        EXPECT_THROW(c.setGamma(g), std::invalid_argument) << g;
    }
    const CauchyDistribution edge(0.0, dbl_min);
    EXPECT_LT(relErr(edge.getProbability(1.0), 7.0826300665195522111e-309), 1e-13);

    const CauchyDistribution narrow(0.0, 1e-300);
    // 644.27 subnormal ulps: the nearest is 644.
    EXPECT_EQ(narrow.getProbability(1e10), 644 * std::numeric_limits<double>::denorm_min());
    expectAllStrategies(narrow, 1e10, 644 * std::numeric_limits<double>::denorm_min(), 0.0,
                        kPdfBatch, "cauchy pdf");
    EXPECT_LT(relErr(narrow.getLogProbability(1e10), -737.97195964394401903), 1e-15);
    expectAllStrategies(narrow, 1e10, -737.97195964394401903, 1e-15, kLogPdfBatch, "cauchy logpdf");
    const CauchyDistribution shifted(5.0, 1e-300);
    EXPECT_LT(relErr(shifted.getLogProbability(-1e300), -2073.4713135804905159), 1e-15);
    expectAllStrategies(shifted, -1e300, -2073.4713135804905159, 1e-15, kLogPdfBatch,
                        "cauchy logpdf");

    const CauchyDistribution wide(-1e308, 1e308);
    EXPECT_LT(relErr(wide.getProbability(1e308), 6.3661977236758133609e-310), 1e-13);
    expectAllStrategies(wide, 1e308, 6.3661977236758133609e-310, 1e-13, kPdfBatch, "cauchy pdf");
    EXPECT_LT(relErr(wide.getLogProbability(1e308), -711.95037644044957124), 1e-15);
    expectAllStrategies(wide, 1e308, -711.95037644044957124, 1e-15, kLogPdfBatch, "cauchy logpdf");
    EXPECT_LT(relErr(wide.getCumulativeProbability(1e308), 0.85241638234956672582), 1e-15);
    expectAllStrategies(wide, 1e308, 0.85241638234956672582, 1e-15, kCdfBatch, "cauchy cdf");
    EXPECT_LT(relErr(wide.getSurvival(1e308), 0.14758361765043327418), 1e-15);
}

// Where z = (x - x0) / gamma overflows for a finite x the small tail is gamma / (pi |x - x0|), a
// subnormal down to gamma = DBL_MIN; the CDF and the survival function read 0. The large side is
// 1, and the infinities stay exact. Values: mpmath.
TEST(ContractGates, CauchyTailPastOverflowedZ) {
    struct Row {
        double x0, gamma, x, f;
    };
    const Row rows[] = {
        {0.0, 1e-6, -3.1830988618379162e303, 9.9999999999999698576e-311},
        {0.0, 1e-300, -1e10, 3.1830988618379067951e-311},
        {5.0, 1e-9, -1e300, 3.1830988618379067465e-310},
        {1e308, 0.25, -1e308, 3.9788735772973833505e-310},  // x - x0 overflows as well
        {0.0, std::numeric_limits<double>::min(), -1.7e308, 0.0},
    };
    const double inf = std::numeric_limits<double>::infinity();
    for (const Row& r : rows) {
        const CauchyDistribution left(r.x0, r.gamma);
        const CauchyDistribution right(-r.x0, r.gamma);
        const double f = left.getCumulativeProbability(r.x);
        const double s = right.getSurvival(-r.x);
        if (r.f == 0.0) {
            EXPECT_EQ(f, 0.0);
            EXPECT_EQ(s, 0.0);
        } else {
            EXPECT_LT(relErr(f, r.f), 1e-12) << r.x;
            EXPECT_LT(relErr(s, r.f), 1e-12) << r.x;
            expectAllStrategies(left, r.x, r.f, 1e-12, kCdfBatch, "cauchy cdf");
        }
        EXPECT_EQ(left.getSurvival(r.x), 1.0);
        EXPECT_EQ(right.getCumulativeProbability(-r.x), 1.0);
        expectAllStrategies(right, -r.x, 1.0, 0.0, kCdfBatch, "cauchy cdf");
        EXPECT_EQ(left.getCumulativeProbability(-inf), 0.0);
        EXPECT_EQ(left.getCumulativeProbability(inf), 1.0);
        EXPECT_EQ(left.getSurvival(inf), 0.0);
        EXPECT_EQ(left.getSurvival(-inf), 1.0);
    }
}

// Gaussian and LogNormal accepted σ below √DBL_MIN, where their cached −1/(2σ²) is −inf: the
// density at the mean was 0·inf = NaN, and elsewhere the batch NaN where the scalar path read 0
// (Gaussian(0, 1e-160)). They now reject it, as HalfNormal and Rayleigh do (MIN_SQUARABLE_SCALE),
// through every constructor and setter; at the bound the density is finite on every path.
TEST(ContractGates, Fix7C_GaussianLogNormalSigmaLowerBound) {
    const double tiny = 1e-160;
    EXPECT_THROW(GaussianDistribution(0.0, tiny), std::invalid_argument);
    EXPECT_TRUE(GaussianDistribution::create(0.0, tiny).isError());
    EXPECT_THROW(LogNormalDistribution(0.0, tiny), std::invalid_argument);
    EXPECT_TRUE(LogNormalDistribution::create(0.0, tiny).isError());
    GaussianDistribution n;
    EXPECT_TRUE(n.trySetStandardDeviation(tiny).isError());
    EXPECT_TRUE(n.trySetParameters(0.0, tiny).isError());
    EXPECT_THROW(n.setStandardDeviation(tiny), std::invalid_argument);
    EXPECT_THROW(n.setParameters(0.0, tiny), std::invalid_argument);
    LogNormalDistribution ln;
    EXPECT_TRUE(ln.trySetSigma(tiny).isError());
    EXPECT_TRUE(ln.trySetParameters(0.0, tiny).isError());
    EXPECT_THROW(ln.setSigma(tiny), std::invalid_argument);
    EXPECT_THROW(ln.setParameters(0.0, tiny), std::invalid_argument);

    const double s = detail::MIN_SQUARABLE_SCALE;
    const GaussianDistribution at_bound(0.0, s);
    // log φ(0)/σ = −½·log(2π) − log σ.
    const double want_log = -0.5 * std::log(2.0 * kPi) - std::log(s);
    EXPECT_LT(relErr(at_bound.getLogProbability(0.0), want_log), 1e-15);
    expectAllStrategies(at_bound, 0.0, want_log, 1e-15, kLogPdfBatch, "gaussian logpdf");
    expectAllStrategies(at_bound, 0.0, std::exp(want_log), 1e-13, kPdfBatch, "gaussian pdf");
    const LogNormalDistribution ln_bound(0.0, s);
    EXPECT_LT(relErr(ln_bound.getLogProbability(1.0), want_log), 1e-15);
    expectAllStrategies(ln_bound, 1.0, want_log, 1e-15, kLogPdfBatch, "lognormal logpdf");
}

namespace {
// Every entry point of a two-parameter (location, scale) class rejects `scale` alike: the
// constructor, create(), the single and joint setters and their trySet forms.
template <typename D, typename SetS, typename TrySetS>
void expectScaleRejected(double loc, double scale, SetS setScale, TrySetS trySetScale,
                         const char* who) {
    EXPECT_THROW(D(loc, scale), std::invalid_argument) << who << " " << scale;
    EXPECT_TRUE(D::create(loc, scale).isError()) << who << " " << scale;
    D d;
    EXPECT_TRUE(trySetScale(d, scale).isError()) << who << " " << scale;
    EXPECT_TRUE(d.trySetParameters(loc, scale).isError()) << who << " " << scale;
    EXPECT_THROW(setScale(d, scale), std::invalid_argument) << who << " " << scale;
    EXPECT_THROW(d.setParameters(loc, scale), std::invalid_argument) << who << " " << scale;
}

template <typename D, typename SetS, typename TrySetS>
void expectScaleAccepted(double loc, double scale, SetS setScale, TrySetS trySetScale,
                         const char* who) {
    EXPECT_NO_THROW(D(loc, scale)) << who << " " << scale;
    EXPECT_TRUE(D::create(loc, scale).isOk()) << who << " " << scale;
    D d;
    EXPECT_TRUE(trySetScale(d, scale).isOk()) << who << " " << scale;
    EXPECT_TRUE(d.trySetParameters(loc, scale).isOk()) << who << " " << scale;
    EXPECT_NO_THROW(setScale(d, scale)) << who << " " << scale;
    EXPECT_NO_THROW(d.setParameters(loc, scale)) << who << " " << scale;
}
}  // namespace

// Laplace, Logistic and Gumbel cache 1/b (1/s, 1/β), which is inf below 1/DBL_MAX = 5.6e-309,
// and accepted a subnormal scale: Laplace(0, 5e-324).pdf(0), Logistic and Gumbel likewise, were
// NaN (−inf·0). A scale below DBL_MIN is now rejected at every entry point, as Cauchy's γ is
// (Fix7C); at DBL_MIN the density at the centre is finite on every path. Laplace also cached
// −log(2b), −inf for b > DBL_MAX/2: Laplace(0, 1e308).pdf(0) read 0 for 5e-309 and the log density
// −inf.
TEST(ContractGates, Fix8_ReciprocalScaleBelowDblMin) {
    const double dbl_min = std::numeric_limits<double>::min();
    for (double s : {5e-324, 1e-310, dbl_min / 2.0}) {
        expectScaleRejected<LaplaceDistribution>(
            0.0, s, [](auto& d, double v) { d.setB(v); },
            [](auto& d, double v) { return d.trySetB(v); }, "Laplace");
        expectScaleRejected<LogisticDistribution>(
            0.0, s, [](auto& d, double v) { d.setS(v); },
            [](auto& d, double v) { return d.trySetS(v); }, "Logistic");
        expectScaleRejected<GumbelDistribution>(
            0.0, s, [](auto& d, double v) { d.setBeta(v); },
            [](auto& d, double v) { return d.trySetBeta(v); }, "Gumbel");
    }

    // At DBL_MIN: the density at the centre, 1/(2b), 1/(4s) and 1/(e·β), and the log densities.
    // Each density is exp of a log near 708, so it carries ~708·ε relative: 2e-13, not 1e-15.
    expectScaleAccepted<LaplaceDistribution>(
        0.0, dbl_min, [](auto& d, double v) { d.setB(v); },
        [](auto& d, double v) { return d.trySetB(v); }, "Laplace");
    const LaplaceDistribution lap(0.0, dbl_min);
    EXPECT_LT(relErr(lap.getProbability(0.0), 0.5 / dbl_min), 2e-13);
    expectAllStrategies(lap, 0.0, 0.5 / dbl_min, 2e-13, kPdfBatch, "laplace pdf");
    expectAllStrategies(lap, 0.0, -std::log(2.0 * dbl_min), 1e-15, kLogPdfBatch, "laplace logpdf");
    const LogisticDistribution logi(0.0, dbl_min);
    EXPECT_LT(relErr(logi.getProbability(0.0), 0.25 / dbl_min), 2e-13);
    expectAllStrategies(logi, 0.0, 0.25 / dbl_min, 2e-13, kPdfBatch, "logistic pdf");
    expectAllStrategies(logi, 0.0, -std::log(4.0 * dbl_min), 1e-15, kLogPdfBatch,
                        "logistic logpdf");
    const GumbelDistribution gum(0.0, dbl_min);
    const double gum_log = -1.0 - std::log(dbl_min);
    EXPECT_LT(relErr(gum.getLogProbability(0.0), gum_log), 1e-15);
    expectAllStrategies(gum, 0.0, gum_log, 1e-15, kLogPdfBatch, "gumbel logpdf");
    expectAllStrategies(gum, 0.0, std::exp(gum_log), 2e-13, kPdfBatch, "gumbel pdf");

    // Laplace past 2b's overflow: f(0) = 1/(2b), log f(0) = −log 2 − log b.
    const LaplaceDistribution wide(0.0, 1e308);
    EXPECT_LT(relErr(wide.getProbability(0.0), 5e-309), 1e-13);  // subnormal: ~1e-14 relative
    expectAllStrategies(wide, 0.0, 5e-309, 1e-13, kPdfBatch, "laplace pdf");
    const double wide_log = -std::log(2.0) - std::log(1e308);
    EXPECT_LT(relErr(wide.getLogProbability(0.0), wide_log), 1e-15);
    expectAllStrategies(wide, 0.0, wide_log, 1e-15, kLogPdfBatch, "laplace logpdf");
}

// Gumbel's scalar log density at an overflowed z = (x − μ)/β = −inf formed −z − e^(−z) =
// inf − inf = NaN (Gumbel(0, 1e-10) at −1e300; Gumbel(1e300, 1e-10) at 0); the batch kernels
// already pinned it to −inf. Scalar and batch now agree: density 0, log density −inf.
TEST(ContractGates, Fix8_GumbelOverflowedStandardizedValue) {
    const double ninf = -std::numeric_limits<double>::infinity();
    for (const auto& [mu, beta, x] : {std::tuple{0.0, 1e-10, -1e300}, std::tuple{1e300, 1e-10, 0.0},
                                      std::tuple{-1.0, 1e-300, -1e300}}) {
        const GumbelDistribution g(mu, beta);
        EXPECT_EQ(g.getLogProbability(x), ninf) << mu << " " << beta << " " << x;
        EXPECT_EQ(g.getProbability(x), 0.0) << mu << " " << beta << " " << x;
        expectAllStrategies(g, x, ninf, 0.0, kLogPdfBatch, "gumbel logpdf");
        expectAllStrategies(g, x, 0.0, 0.0, kPdfBatch, "gumbel pdf");
    }
}

// validateGaussianParameters, behind create() and every trySet*, lacked the σ ≤ 1e10
// (MAX_STANDARD_DEVIATION) bound that the throwing validator enforced: trySetParameters(0, 2e10)
// succeeded where the constructor threw. One validator now serves every entry point. LogNormal
// had no upper bound at all: above ~1.5e154 its cached −1/(2σ²) is subnormal or 0, so the
// quadratic term vanished (LogNormal(1e300, 1e300).logpdf(1) lost its −½) and pdf(+inf) was
// 0·inf = NaN. It now takes Gaussian's bound, as HalfNormal and Rayleigh do.
TEST(ContractGates, Fix8_GaussianLogNormalSigmaUpperBound) {
    const double cap = detail::MAX_STANDARD_DEVIATION;
    for (double s :
         {std::nextafter(cap, 2.0 * cap), 2e10, 1e154, 1e300, std::numeric_limits<double>::max()}) {
        expectScaleRejected<GaussianDistribution>(
            0.0, s, [](auto& d, double v) { d.setStandardDeviation(v); },
            [](auto& d, double v) { return d.trySetStandardDeviation(v); }, "Gaussian");
        expectScaleRejected<LogNormalDistribution>(
            0.0, s, [](auto& d, double v) { d.setSigma(v); },
            [](auto& d, double v) { return d.trySetSigma(v); }, "LogNormal");
    }
    expectScaleAccepted<GaussianDistribution>(
        0.0, cap, [](auto& d, double v) { d.setStandardDeviation(v); },
        [](auto& d, double v) { return d.trySetStandardDeviation(v); }, "Gaussian");
    expectScaleAccepted<LogNormalDistribution>(
        0.0, cap, [](auto& d, double v) { d.setSigma(v); },
        [](auto& d, double v) { return d.trySetSigma(v); }, "LogNormal");
    const LogNormalDistribution ln(0.0, cap);
    EXPECT_EQ(ln.getProbability(std::numeric_limits<double>::infinity()), 0.0);
    EXPECT_EQ(ln.getLogProbability(std::numeric_limits<double>::infinity()),
              -std::numeric_limits<double>::infinity());
}

// Von Mises at κ past DBL_MAX/2: the density −2κ·sin²(t/2) formed −2κ = −inf, so at the mode it
// was −inf·0 = NaN on the scalar and batch paths (VonMises(0, 1e308).pdf(0)); and past
// DBL_MAX/(2π) the cached log normaliser formed log(2πκ) = +inf. The log density at the mode is
// −log(2π·I₀(κ)·e^(−κ)) = ½·log(κ/(2π)) + O(1/κ), finite on every path; 1 radian away the
// density is 0 and the log density −2κ·sin²(½), finite.
TEST(ContractGates, Fix8_VonMisesDensityAtHugeKappa) {
    for (double k : {5e307, 1e308, std::numeric_limits<double>::max()}) {
        const VonMisesDistribution vm(0.0, k);
        const double want = 0.5 * (std::log(k) - std::log(2.0 * kPi));
        EXPECT_LT(relErr(vm.getLogProbability(0.0), want), 1e-15) << k;
        expectAllStrategies(vm, 0.0, want, 1e-15, kLogPdfBatch, "von mises logpdf");
        expectAllStrategies(vm, 0.0, std::exp(want), 1e-12, kPdfBatch, "von mises pdf");
        EXPECT_EQ(vm.getProbability(1.0), 0.0) << k;
        expectAllStrategies(vm, 1.0, 0.0, 0.0, kPdfBatch, "von mises pdf");
        const double off_mode = -2.0 * (k * (std::sin(0.5) * std::sin(0.5)));  // normaliser lost
        EXPECT_LT(relErr(vm.getLogProbability(1.0), off_mode), 1e-14) << k;
        expectAllStrategies(vm, 1.0, off_mode, 1e-14, kLogPdfBatch, "von mises logpdf");
    }
}

// Student-t below ν = 1/DBL_MAX: 1/ν is inf, so the density at the centre was NaN
// (StudentT(4.9e-324).pdf(0)) and the log-density at t ≠ 0 −inf where the truth is ~−714.
// A subnormal ν is rejected at every entry point [user, 2026-10-12, as for the subnormal
// scales]; at ν = DBL_MIN, the smallest accepted, log f(0) = ½·log ν − log 2 + O(ν).
TEST(ContractGates, Fix8_StudentTDensityAtSubnormalNu) {
    for (double nu : {std::numeric_limits<double>::denorm_min(), 1e-310,
                      std::numeric_limits<double>::min() / 2.0}) {
        EXPECT_THROW(StudentTDistribution{nu}, std::invalid_argument) << nu;
        EXPECT_FALSE(StudentTDistribution::create(nu).isOk()) << nu;
        StudentTDistribution st(5.0);
        EXPECT_THROW(st.setNu(nu), std::invalid_argument) << nu;
        EXPECT_FALSE(st.trySetNu(nu).isOk()) << nu;
        EXPECT_EQ(st.getNu(), 5.0) << nu;
    }
    const double nu = std::numeric_limits<double>::min();
    const StudentTDistribution st(nu);
    const double want = 0.5 * std::log(nu) - std::log(2.0);
    EXPECT_LT(relErr(st.getLogProbability(0.0), want), 1e-15);
    expectAllStrategies(st, 0.0, want, 1e-15, kLogPdfBatch, "student t logpdf");
    // exp of a log near −355 carries ~355·ε relative.
    expectAllStrategies(st, 0.0, std::exp(want), 2e-13, kPdfBatch, "student t pdf");
    EXPECT_TRUE(std::isfinite(st.getLogProbability(1.0)));
    EXPECT_TRUE(std::isfinite(st.getLogProbability(-1e300)));
}

//==============================================================================
// Fix-9 round, 2026-10-13. References: mpmath, dps 60 (the exact asymptotic series past 1e4).
//==============================================================================

// GCC 14 and 16 take an overflowed c·x, c a compile-time constant, to mean x = ±inf (or 1/x
// to mean x = 0), and fold the overflow branch's later use of x: InverseGamma's density past
// the reciprocal range read +inf under GCC only (Fix7C's gate, red on the gcc-14 leg), as did
// von Mises at huge κ (Fix8's). The guards now test the operand. Here, the Tier 1 and Tier 2
// log I₀ helpers past DBL_MAX/(2π), where log(2πx) overflowed on every compiler: −inf for
// log_bessel_i0, +inf for log_bessel_i0_scaled (unfixed).
TEST(ContractGates, Fix9_LogBesselI0PastTwoPiOverflow) {
    const double x = 1e308;  // log I₀(x) = x − ½log(2πx) + log1p(1/(8x) + …)
    const double half_log = 0.5 * (std::log(2.0 * std::numbers::pi) + std::log(x));
    EXPECT_LT(relErr(detail::log_bessel_i0_scaled(x), -half_log), 1e-15);
    EXPECT_EQ(detail::log_bessel_i0(x), x);  // the log term is below half an ulp of x
    // libstdc++'s std::cyl_bessel_i(0, 5e-324) is NaN; I₀ rounds to 1 below 1e-8 on both tiers.
    EXPECT_EQ(detail::bessel_i0(5e-324), 1.0);
    EXPECT_EQ(detail::log_bessel_i0(5e-324), 0.0);
    EXPECT_LT(
        relErr(VonMisesDistribution(0.0, 5e-324).getEntropy(), std::log(2.0 * std::numbers::pi)),
        1e-15);
}

// von Mises kurtosis is the standardized circular kurtosis (ρ₂ − ρ₁⁴)/(1 − ρ₁)², consistent
// with getVariance's circular variance; it returned 0. Each side of the series cut (50) and
// the double-double range's worst region (κ ≈ 18) are covered; 1.4 ulp is the measured worst.
TEST(ContractGates, Fix9_VonMisesCircularKurtosis) {
    struct Row {
        double kappa, want;
    };
    for (const Row& r :
         {Row{1e-3, 1.2512501038019629525e-7}, Row{0.5, 0.046258418387635030437},
          Row{2.0, 0.71342096079031405217}, Row{5.0, 0.49526672052046029474},
          Row{18.2323, 0.1132247502605098954}, Row{49.999999, 0.040422344617487899711},
          Row{50.0, 0.040422343800118340096}, Row{1000.0, 0.0020010026328395984142},
          Row{1e300, 2e-300}}) {
        EXPECT_LT(relErr(VonMisesDistribution(0.0, r.kappa).getKurtosis(), r.want), 1e-15)
            << r.kappa;
    }
    EXPECT_EQ(VonMisesDistribution(0.0, 0.0).getKurtosis(), 0.0);
    EXPECT_EQ(VonMisesDistribution(0.0, 1e-30).getKurtosis(), 0.125 * 1e-30 * 1e-30);
}

// #268: ExponentialDistribution::setParameters(double) was declared in the header and defined
// nowhere, so any caller failed to link. The gate is that this test links; it then checks the
// setter does what setLambda does and rejects what setLambda rejects.
TEST(ContractGates, Issue268_ExponentialSetParametersIsDefined) {
    auto d = stats::ExponentialDistribution::create(1.0).unwrap();
    d.setParameters(2.5);
    EXPECT_EQ(d.getLambda(), 2.5);
    EXPECT_EQ(d.getMean(), 1.0 / 2.5);
    EXPECT_THROW(d.setParameters(0.0), std::invalid_argument);
    EXPECT_THROW(d.setParameters(-1.0), std::invalid_argument);
    EXPECT_THROW(d.setParameters(std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
    EXPECT_EQ(d.getLambda(), 2.5);
}

// #316: the Cauchy quantile formed 1 / tan(pi·q) before applying the scale. That reciprocal
// overflows once pi·q is below about 5.6e-309 although scale / (pi·q) is finite for a scale
// under 1, and for a subnormal q the product pi·q is itself rounded to a few bits (4.7% off at
// denorm_min). The quantile contract (#104) is a finite result wherever a finite double exists.
// References: x0 - gamma / (pi·p) in exact rational arithmetic with pi to 80 digits.
TEST(ContractGates, Issue316_CauchyQuantileFiniteAtSubnormalP) {
    const auto rel = [](double got, double want) { return std::abs(got / want - 1.0); };
    const double inf = std::numeric_limits<double>::infinity();

    // The issue's reproducer: -inf before the fix.
    const double x0 = std::bit_cast<double>(std::uint64_t{0xc0544bd455d6da08});     // -81.18...
    const double gamma = std::bit_cast<double>(std::uint64_t{0x3f7bf0e480b962e4});  // 0.006821527
    const double p = std::bit_cast<double>(std::uint64_t{0x000012688b70e62b});      // about 1e-310
    const auto d = stats::CauchyDistribution::create(x0, gamma).unwrap();
    EXPECT_LT(rel(d.getQuantile(p), -0x1.eebd3af411805p+1020), 5e-16) << d.getQuantile(p);

    // The smallest p of all, with a scale small enough that the answer is still a double.
    const auto narrow = stats::CauchyDistribution::create(0.0, 1e-20).unwrap();
    const double q_tiny = narrow.getQuantile(std::numeric_limits<double>::denorm_min());
    EXPECT_LT(rel(q_tiny, -0x1.e1042c3d96d7fp+1005), 5e-16) << q_tiny;

    // A scale just above DBL_MIN, whose multiple by 1/pi would be subnormal.
    const auto near_min = stats::CauchyDistribution::create(0.0, 3e-308).unwrap();
    EXPECT_LT(rel(near_min.getQuantile(1e-310), -0x1.7df8cc0a8770ep+6), 5e-16);

    // Where the true value is beyond DBL_MAX the answer is still -inf, and p = 0 stays -inf.
    const auto unit = stats::CauchyDistribution::create(0.0, 1.0).unwrap();
    EXPECT_EQ(unit.getQuantile(p), -inf);
    EXPECT_EQ(d.getQuantile(0.0), -inf);

    // The ordinary tail on both sides of the small-q branch, and the upper tail's mirror.
    EXPECT_LT(rel(unit.getQuantile(1e-300), -0x1.e6b6f220dd8bdp+994), 5e-16);
    EXPECT_LT(rel(unit.getQuantile(2e-10), -0x1.7b7477dbad022p+30), 5e-16);
    EXPECT_LT(rel(unit.getQuantile(1e-9), -0x1.2f905fe2f0ce7p+28), 5e-16);
    EXPECT_GT(unit.getQuantile(1.0 - 0x1p-53), 1e15);
}

// #317: Fisher-F log densities where d1*x/d2 is subnormal or 0. Unfixed: -inf for the first row,
// 427.855 for 427.793 in the second (6% in the pdf). References: mpmath, 400 digits.
TEST(ContractGates, Issue317_FisherFDensityAtSubnormalX) {
    struct Row {
        double d1, d2, x, logpdf;
    };
    for (const Row& r :
         {Row{46.88016945207626, 735048.2662425734, 5e-324, -16681.202756758187524},
          Row{0.8443500319947927, 0.06989846634632846, 5e-324, 427.79297027258715144},
          Row{0.8443500319947927, 0.06989846634632846, 1.83e-322, 425.70649168747878757},
          Row{21490.01837883249, 9667.288517217046, 5e-324, -7980036.1242343301692},
          Row{50.0, 60.0, 1.7e308, -21957.78395308834198}}) {
        const FDistribution f(r.d1, r.d2);
        EXPECT_LT(relErr(f.getLogProbability(r.x), r.logpdf), 1e-15) << r.d1 << " " << r.x;
        expectAllStrategies(f, r.x, r.logpdf, 1e-15, kLogPdfBatch, "F logpdf");
    }
    expectAllStrategies(FDistribution(0.8443500319947927, 0.06989846634632846), 5e-324,
                        6.1394064535826018775e185, 1e-13, kPdfBatch, "F pdf");
}

// #315: densities at parameters whose product or sum overflows. Unfixed: NaN, and for Gumbel -inf.
// References: mpmath, 400 digits, Stirling's series for lgamma beyond 1e100.
TEST(ContractGates, Issue315_DensityParameterOverflow) {
    constexpr double kMax = std::numeric_limits<double>::max();
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const auto check = [](const auto& d, double x, double logpdf, const char* who) {
        const auto agrees = [](double got, double want) {
            return got == want || relErr(got, want) < 1e-14;
        };
        EXPECT_PRED2(agrees, d.getLogProbability(x), logpdf) << who << " " << x;
        expectAllStrategies(d, x, logpdf, 1e-14, kLogPdfBatch, who);
        // exp magnifies the log density's rounding by its size.
        if (logpdf < -1000.0) {
            EXPECT_EQ(d.getProbability(x), 0.0) << who << " " << x;
            expectAllStrategies(d, x, 0.0, 0.0, kPdfBatch, who);
        } else {
            EXPECT_LT(relErr(d.getProbability(x), std::exp(logpdf)), 1e-12) << who << " " << x;
            expectAllStrategies(d, x, std::exp(logpdf), 1e-12, kPdfBatch, who);
        }
    };
    const ParetoDistribution pareto(3.0, kMax);
    check(pareto, 3.0, 708.68410060471588704, "Pareto");
    check(pareto, 3.0000000000000004, -2.6611204127129592565e292, "Pareto");
    check(pareto, 2.9999999999999996, -kInf, "Pareto");
    check(pareto, kInf, -kInf, "Pareto");
    EXPECT_TRUE(std::isnan(pareto.getLogProbability(std::nan(""))));

    const WeibullDistribution weibull(kMax, 1.0);
    check(weibull, 1e300, -kInf, "Weibull");
    check(weibull, 1.0, 708.78271289338399673, "Weibull");
    check(weibull, 0.5, -1.24606592794178366e308, "Weibull");
    check(weibull, 0.0, -kInf, "Weibull");
    check(weibull, kInf, -kInf, "Weibull");

    check(BetaDistribution(1e300, kMax), 0.5, -1.2460657348014054861e308, "Beta");
    check(BetaDistribution(kMax, kMax), 0.5, 355.01213868432724359, "Beta");
    check(BetaDistribution(kMax, kMax), 0.50000000000000011, -8.8633114604817801577e276, "Beta");

    const NegativeBinomialDistribution tiny_p(1e10, 5e-324);
    check(tiny_p, 1.0, -7444400719190.7867722, "NegativeBinomial");
    check(tiny_p, 1e10, -7430537775615.3921545, "NegativeBinomial");
    check(tiny_p, 1e20, -7204142209949.3657697, "NegativeBinomial");
    const NegativeBinomialDistribution huge_r(kMax, 0.5);
    check(huge_r, 1.0, -1.24606592794178366e308, "NegativeBinomial");
    check(huge_r, kMax, -356.15686857017664376, "NegativeBinomial");
    check(NegativeBinomialDistribution(9e307, 0.5), 9e307, -355.81093618673876761,
          "NegativeBinomial");
    check(NegativeBinomialDistribution(9e307, 0.3), kMax, -7.1152140101851928794e305,
          "NegativeBinomial");

    check(GumbelDistribution(1e300, kMax), -kMax, -711.50099473140130195, "Gumbel");
    check(GumbelDistribution(-kMax, kMax), kMax, -711.91804817662060942, "Gumbel");
    // The same z feeds the CDF, exp(-exp(-z)) with z = -1 - 5.6e-9 (0 unfixed).
    expectAllStrategies(GumbelDistribution(1e300, kMax), -kMax, 0.065988034847511132, 1e-14,
                        kCdfBatch, "Gumbel cdf");
}

// #314: densities near the mode at shapes where the direct form cancelled. Unfixed: 53 ulp for
// Gamma just below shape 20, 280 for Beta(19, 1e15), 122 for Beta(5, 1e10). (a, b, x, pdf); the
// references are mpmath at 60 digits.
TEST(ContractGates, Issue314_DensitiesBelowShape20) {
    struct Row {
        double a, b, x, pdf;
    };
    // The pdf is the exp of the log density, whose own rounding exp magnifies by its size.
    const auto tol = [](double pdf) {
        return (10.0 + std::fabs(std::log(pdf))) * std::numeric_limits<double>::epsilon();
    };
    for (const Row& r : {Row{8.0, 1.0, 3.2, 0.027789259206343495648},
                         Row{8.0, 1.0, 5.6, 0.12671748767904207543},
                         Row{8.0, 1.0, 8.0, 0.13958653195059692615},
                         Row{8.0, 1.0, 10.4, 0.079458475221851312458},
                         Row{8.0, 1.0, 13.6, 0.021180532195222583978},
                         Row{8.5, 1.0, 3.4000000000000004, 0.023030139217102732523},
                         Row{8.5, 1.0, 5.949999999999999, 0.11957241467251859296},
                         Row{8.5, 1.0, 8.5, 0.13550170833832165525},
                         Row{8.5, 1.0, 11.05, 0.075695312117281914116},
                         Row{8.5, 1.0, 14.45, 0.018891198596360092922},
                         Row{12.25, 1.0, 4.9, 0.0058766203768810736144},
                         Row{12.25, 1.0, 8.575, 0.080774348422667528917},
                         Row{12.25, 1.0, 12.25, 0.11321091285293069214},
                         Row{12.25, 1.0, 15.925, 0.054918514916086260179},
                         Row{12.25, 1.0, 20.825, 0.0083630265481101014876},
                         Row{19.0, 1.0, 7.6000000000000005, 0.00055932673482369033638},
                         Row{19.0, 1.0, 13.299999999999999, 0.044347782391005644858},
                         Row{19.0, 1.0, 19.0, 0.091123132468412291392},
                         Row{19.0, 1.0, 24.7, 0.034287074840932003437},
                         Row{19.0, 1.0, 32.3, 0.0021458166768867404069},
                         Row{19.9, 1.0, 7.96, 0.00041122070850039842476},
                         Row{19.9, 1.0, 13.929999999999998, 0.041186609319506269115},
                         Row{19.9, 1.0, 19.9, 0.089056377785961485524},
                         Row{19.9, 1.0, 25.869999999999997, 0.032393384695508166588},
                         Row{19.9, 1.0, 33.83, 0.0018006425483820750573},
                         Row{20.5, 1.0, 8.200000000000001, 0.00033516588611734018071},
                         Row{20.5, 1.0, 14.35, 0.039227505727609255065},
                         Row{20.5, 1.0, 20.5, 0.087754187698439653571},
                         Row{20.5, 1.0, 26.650000000000002, 0.03120700976022163589},
                         Row{20.5, 1.0, 34.85, 0.0016028615169632695414}}) {
        const GammaDistribution g(r.a, r.b);
        EXPECT_LT(relErr(g.getProbability(r.x), r.pdf), tol(r.pdf))
            << "Gamma " << r.a << " " << r.x;
        expectAllStrategies(g, r.x, r.pdf, tol(r.pdf), kPdfBatch, "Gamma pdf");
        const ChiSquaredDistribution c(2.0 * r.a);
        EXPECT_LT(relErr(c.getProbability(2.0 * r.x), 0.5 * r.pdf), tol(r.pdf))
            << "ChiSquared " << r.a;
    }
    for (const Row& r :
         {Row{8.0, 8.0, 0.3, 0.92720038090679986275},
          Row{8.0, 8.0, 0.5, 3.14208984375},
          Row{8.0, 8.0, 0.7, 0.92720038090680054901},
          Row{5.0, 40.0, 0.06666666666666667, 7.2756580746675424585},
          Row{5.0, 40.0, 0.1111111111111111, 8.3730679488399782337},
          Row{5.0, 40.0, 0.15555555555555553, 4.3512833465784353176},
          Row{40.0, 5.0, 0.9333333333333333, 7.2756580746675406194},
          Row{40.0, 5.0, 0.8888888888888888, 8.3730679488399745735},
          Row{40.0, 5.0, 0.8444444444444444, 4.3512833465784328454},
          Row{12.0, 15.0, 0.26666666666666666, 0.73102289203464302288},
          Row{12.0, 15.0, 0.4444444444444444, 4.1326838783026034494},
          Row{12.0, 15.0, 0.6222222222222221, 0.75642409856441444519},
          Row{19.0, 19.0, 0.3, 0.21183715631934189358},
          Row{19.0, 19.0, 0.5, 4.8862421841477043927},
          Row{19.0, 19.0, 0.7, 0.21183715631934229675},
          Row{2.0, 1000000.0, 1.1999976000048e-06, 361433.73378845611555},
          Row{2.0, 1000000.0, 1.999996000008e-06, 270671.37848528569179},
          Row{2.0, 1000000.0, 2.7999944000111998e-06, 170268.76788437779577},
          Row{1000000.0, 2.0, 0.9999988000024, 361433.73379149381253},
          Row{1000000.0, 2.0, 0.999998000004, 270671.37848163489223},
          Row{1000000.0, 2.0, 0.9999972000056, 170268.76788510486764},
          Row{5.0, 10000000000.0, 2.9999999985e-10, 1680313558.0035177994},
          Row{5.0, 10000000000.0, 4.9999999975e-10, 1754673698.9945123519},
          Row{5.0, 10000000000.0, 6.9999999965e-10, 912261917.05769372819},
          Row{19.0, 1000000.0, 1.1399783404115322e-05, 18492.07918169443966},
          Row{19.0, 1000000.0, 1.899963900685887e-05, 91125.729489879115877},
          Row{19.0, 1000000.0, 2.6599494609602418e-05, 19466.969834542769535},
          Row{19.0, 1000000000000000.0, 1.1399999999999783e-14, 18492226750871.016334},
          Row{19.0, 1000000000000000.0, 1.8999999999999638e-14, 91123132468414.89221},
          Row{19.0, 1000000000000000.0, 2.659999999999949e-14, 19466829291115.823219},
          Row{0.5, 1e+20, 3e-21, 76309057876818596045.0},
          Row{0.5, 1e+20, 5e-21, 48394144903828672614.0},
          Row{0.5, 1e+20, 6.999999999999999e-21, 33486511469016704969.0}}) {
        const BetaDistribution b(r.a, r.b);
        EXPECT_LT(relErr(b.getProbability(r.x), r.pdf), tol(r.pdf))
            << "Beta " << r.a << " " << r.b << " " << r.x;
        expectAllStrategies(b, r.x, r.pdf, tol(r.pdf), kPdfBatch, "Beta pdf");
    }
    for (const Row& r : {Row{20.0, 30.0, 0.6, 0.76169666862830385621},
                         Row{20.0, 30.0, 1.0, 0.96694763216918277626},
                         Row{20.0, 30.0, 1.5, 0.38966655731201171875},
                         Row{38.0, 2000000.0, 0.6, 0.35135911743003839839},
                         Row{38.0, 2000000.0, 1.0, 1.7313230694060581547},
                         Row{38.0, 2000000.0, 1.5, 0.19153264134894788363},
                         Row{6.0, 1000000.0, 0.6, 0.80335134352917392363},
                         Row{6.0, 1000000.0, 1.0, 0.6721234065982958602},
                         Row{6.0, 1000000.0, 1.5, 0.33743551676900326045}}) {
        const FDistribution f(r.a, r.b);
        EXPECT_LT(relErr(f.getProbability(r.x), r.pdf), tol(r.pdf))
            << "F " << r.a << " " << r.b << " " << r.x;
        expectAllStrategies(f, r.x, r.pdf, tol(r.pdf), kPdfBatch, "F pdf");
    }
}

// #314: Student-t tails between the quartile and |t| = 1.73 were ½ − ½·P(|T| < |t|), up to 66 ulp
// off. (nu, t, F(t)); the references are mpmath at 50 digits.
TEST(ContractGates, Issue314_StudentTTailNearTheBody) {
    struct Row {
        double nu, t, cdf;
    };
    constexpr double kTol = 8.0 * std::numeric_limits<double>::epsilon();
    for (const Row& r : {Row{16.0, -0.7, 0.24699024429710892768},
                         Row{16.0, -1.05, 0.1546599269208981182},
                         Row{16.0, -1.3, 0.10600891072551836052},
                         Row{16.0, -1.5, 0.076543825892440355432},
                         Row{16.0, -1.62, 0.062385710322631180787},
                         Row{16.0, -1.71, 0.053291883903919983401},
                         Row{17.39, -0.7, 0.24659315992074953176},
                         Row{17.39, -1.05, 0.15404592852418561309},
                         Row{17.39, -1.3, 0.105284384697992957},
                         Row{17.39, -1.5, 0.075775444101536504942},
                         Row{17.39, -1.62, 0.061611781034600673968},
                         Row{17.39, -1.71, 0.052523597773041808403},
                         Row{28.28, -0.7, 0.2448230834434971917},
                         Row{28.28, -1.05, 0.15130432386544435225},
                         Row{28.28, -1.3, 0.10204868724616817602},
                         Row{28.28, -1.5, 0.072348416942723031221},
                         Row{28.28, -1.62, 0.058165797875657185705},
                         Row{28.28, -1.71, 0.049108831733414155768},
                         Row{38.0, -0.7, 0.244095458848581338},
                         Row{38.0, -1.05, 0.15017511427945553058},
                         Row{38.0, -1.3, 0.1007157134455687394},
                         Row{38.0, -1.5, 0.070938894992173435317},
                         Row{38.0, -1.62, 0.056751389309276643954},
                         Row{38.0, -1.71, 0.047710309734618542001},
                         Row{60.0, -0.7, 0.2433163324927562514},
                         Row{60.0, -1.05, 0.14896451286911600849},
                         Row{60.0, -1.3, 0.099286503741662473885},
                         Row{60.0, -1.5, 0.069429177159089888002},
                         Row{60.0, -1.62, 0.055238450186064271737},
                         Row{60.0, -1.71, 0.046216498521299793873},
                         Row{113.0, -0.7, 0.24268297103489205057},
                         Row{113.0, -1.05, 0.14797926677908144416},
                         Row{113.0, -1.3, 0.098123229166994077458},
                         Row{113.0, -1.5, 0.068201621670636979852},
                         Row{113.0, -1.62, 0.054009881101930766625},
                         Row{113.0, -1.71, 0.045005169841100313881},
                         Row{252.4, -0.7, 0.24228599353652861351},
                         Row{252.4, -1.05, 0.1473612109425360498},
                         Row{252.4, -1.3, 0.097393443913997577974},
                         Row{252.4, -1.5, 0.067432101126200528311},
                         Row{252.4, -1.62, 0.05324048857784103366},
                         Row{252.4, -1.71, 0.044247388235595038854},
                         Row{2000.0, -0.7, 0.24200435847065617443},
                         Row{2000.0, -1.05, 0.14692248489839174477},
                         Row{2000.0, -1.3, 0.096875384239857914848},
                         Row{2000.0, -1.5, 0.066886118200377288107},
                         Row{2000.0, -1.62, 0.052694963589241489295},
                         Row{2000.0, -1.71, 0.04371048803421483816},
                         Row{955800.0, -0.7, 0.24196373740846430273},
                         Row{955800.0, -1.05, 0.14685918911638139988},
                         Row{955800.0, -1.3, 0.096800641332785900517},
                         Row{955800.0, -1.5, 0.066807366417986405185},
                         Row{955800.0, -1.62, 0.052616303404477177634},
                         Row{955800.0, -1.71, 0.043633098801777504118},
                         Row{10000000000.0, -0.7, 0.24196365223121504993},
                         Row{10000000000.0, -1.05, 0.14685905638858327427},
                         Row{10000000000.0, -1.3, 0.096800484600592224701},
                         Row{10000000000.0, -1.5, 0.066807201284643022976},
                         Row{10000000000.0, -1.62, 0.052616138470017988982},
                         Row{10000000000.0, -1.71, 0.043632936539542414461}}) {
        const StudentTDistribution d(r.nu);
        EXPECT_LT(relErr(d.getCumulativeProbability(r.t), r.cdf), kTol) << r.nu << " " << r.t;
        EXPECT_LT(relErr(d.getSurvival(-r.t), r.cdf), kTol) << r.nu << " " << -r.t;
        expectAllStrategies(d, r.t, r.cdf, kTol, kCdfBatch, "Student-t cdf");
    }
}

//==============================================================================
// #220: a moment that diverges is +inf; NaN means it has no value, as skewness and kurtosis have
// none where the variance is infinite. Unfixed, InverseGamma and F returned NaN for all four,
// Student-t for the kurtosis up to 4, and Pareto +inf for all four.
//==============================================================================

namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();

void expectMoments(const DistributionInterface& d, double mean, double variance, double skewness,
                   double kurtosis) {
    const auto same = [](double got, double want) {
        return std::isnan(want)   ? std::isnan(got)
               : std::isinf(want) ? got == want
                                  : std::abs(got - want) <= 1e-14 * std::abs(want);
    };
    EXPECT_PRED2(same, d.getMean(), mean) << d.toString();
    EXPECT_PRED2(same, d.getVariance(), variance) << d.toString();
    EXPECT_PRED2(same, d.getSkewness(), skewness) << d.toString();
    EXPECT_PRED2(same, d.getKurtosis(), kurtosis) << d.toString();
}
}  // namespace

TEST(ContractGates, Issue220_InfiniteMomentsAreInfinite) {
    // On and either side of every order at which a moment starts to exist.
    expectMoments(InverseGammaDistribution(0.5, 1.0), kInf, kInf, kNaN, kNaN);
    expectMoments(InverseGammaDistribution(1.0, 1.0), kInf, kInf, kNaN, kNaN);
    expectMoments(InverseGammaDistribution(2.0, 3.0), 3.0, kInf, kNaN, kNaN);
    expectMoments(InverseGammaDistribution(3.0, 2.0), 1.0, 1.0, kInf, kInf);
    expectMoments(InverseGammaDistribution(4.0, 3.0), 1.0, 0.5, 4.0 * std::sqrt(2.0), kInf);
    expectMoments(InverseGammaDistribution(6.0, 5.0), 1.0, 0.25, 8.0 / 3.0, 19.0);

    expectMoments(FDistribution(5.0, 1.0), kInf, kInf, kNaN, kNaN);
    expectMoments(FDistribution(5.0, 2.0), kInf, kInf, kNaN, kNaN);
    expectMoments(FDistribution(5.0, 4.0), 2.0, kInf, kNaN, kNaN);
    expectMoments(FDistribution(5.0, 6.0), 1.5, 4.05, kInf, kInf);
    expectMoments(FDistribution(5.0, 8.0), 4.0 / 3.0, 88.0 / 45.0, 8.0 * std::sqrt(32.0 / 55.0),
                  kInf);
    expectMoments(FDistribution(5.0, 10.0), 1.25, 65.0 / 48.0, 4.5 * std::sqrt(48.0 / 65.0),
                  12.0 * (28.0 / 8.0 + 384.0 / 520.0));

    expectMoments(ParetoDistribution(1.0, 1.0), kInf, kInf, kNaN, kNaN);
    expectMoments(ParetoDistribution(1.0, 2.0), 2.0, kInf, kNaN, kNaN);
    expectMoments(ParetoDistribution(1.0, 3.0), 1.5, 0.75, kInf, kInf);
    expectMoments(ParetoDistribution(1.0, 4.0), 4.0 / 3.0, 2.0 / 9.0, 10.0 * std::sqrt(0.5), kInf);
    expectMoments(ParetoDistribution(1.0, 5.0), 1.25, 5.0 / 48.0, 6.0 * std::sqrt(0.6), 70.8);

    // Student-t: the mean and the third moment diverge in both tails, so they have no value.
    expectMoments(StudentTDistribution(1.0), kNaN, kNaN, kNaN, kNaN);
    expectMoments(StudentTDistribution(1.5), 0.0, kInf, kNaN, kNaN);
    expectMoments(StudentTDistribution(2.0), 0.0, kInf, kNaN, kNaN);
    expectMoments(StudentTDistribution(3.0), 0.0, 3.0, kNaN, kInf);
    expectMoments(StudentTDistribution(4.0), 0.0, 2.0, 0.0, kInf);
    expectMoments(StudentTDistribution(5.0), 0.0, 5.0 / 3.0, 0.0, 6.0);

    StudentTDistribution t(5.0);
    t.setNu(4.0);
    EXPECT_EQ(t.getKurtosis(), kInf);
}

// A finite moment must not read as infinite or NaN because a product in its formula overflows.
// Unfixed: +inf for InverseGamma's variance, NaN for F's and for Pareto's kurtosis.
TEST(ContractGates, Issue220_FiniteMomentsDoNotOverflow) {
    expectMoments(InverseGammaDistribution(1e10, 1e160), 1.0000000001e150,
                  1.0000000004000000001e290, 4.0000000008000000002e-5, 3.0000000014400000006e-9);
    EXPECT_GT(InverseGammaDistribution(1e200, 1.0).getKurtosis(), 0.0);
    expectMoments(FDistribution(5.0, 1e160), 1.0, 0.4, std::sqrt(1.6), 2.4);
    expectMoments(FDistribution(1e160, 1e160), 1.0, 4e-160, 3.0 * std::sqrt(4e-160), 6.6e-159);
    EXPECT_DOUBLE_EQ(ParetoDistribution(1.0, 1e150).getKurtosis(), 6.0);
}

// #220: Binomial and NegativeBinomial inherited the interface's NaN median.
TEST(ContractGates, Issue220_CountMediansAreTheQuantileAtHalf) {
    EXPECT_EQ(BinomialDistribution(10, 0.3).getMedian(), 3.0);
    EXPECT_EQ(BinomialDistribution(1, 0.75).getMedian(), 1.0);
    EXPECT_EQ(BinomialDistribution(100, 0.5).getMedian(), 50.0);
    EXPECT_EQ(NegativeBinomialDistribution(1.0, 0.5).getMedian(), 0.0);
    EXPECT_EQ(NegativeBinomialDistribution(3.0, 0.4).getMedian(), 4.0);
    for (const int n : {1, 7, 40}) {
        for (const double p : {0.1, 0.5, 0.93}) {
            const BinomialDistribution b(n, p);
            EXPECT_EQ(b.getMedian(), b.getQuantile(0.5)) << n << " " << p;
            const NegativeBinomialDistribution nb(n, p);
            EXPECT_EQ(nb.getMedian(), nb.getQuantile(0.5)) << n << " " << p;
        }
    }
}
