#include "libstats/distributions/fisher_f.h"

#include "gamma_variate.h"
#include "libstats/common/distribution_impl_common.h"  // SIMD + parallel
#include "libstats/core/dispatch_utils.h"
#include "libstats/core/math_utils.h"
#include "libstats/core/parallel_batch_fit.h"
#include "power_law_quantile.h"
#include "text_format.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace stats {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

/// Widest log-x bracket the quantile solver can return: e^-745 is the smallest
/// positive (subnormal) double, e^709 the largest finite one.
constexpr double kLogXLo = -745.0;
constexpr double kLogXHi = 709.0;

/// Halvings of [kLogXLo, kLogXHi]. 1454 / 2^80 is far below one ulp of any
/// representable log-x, so the bracket collapses onto adjacent doubles.
constexpr int kBisectIterations = 80;

}  // namespace

//==============================================================================
// 1. CONSTRUCTORS AND DESTRUCTOR
//==============================================================================

// Validate-and-return helper so a bad parameter throws before any member is
// constructed (mirrors ErlangDistribution::requireValidLambda).
static double requireValidDF(double v, const char* which) {
    if (std::isnan(v) || std::isinf(v) || v <= 0.0) {
        std::string msg =
            std::string(which) + " degrees of freedom must be a positive finite number";
        throw std::invalid_argument(msg);
    }
    if (v * detail::HALF <= 0.0) {  // the Beta delegate's d/2 must not underflow (#227)
        throw std::invalid_argument(std::string(which) +
                                    " degrees of freedom is too small: d/2 underflows to zero");
    }
    return v;
}

FDistribution::FDistribution(double d1, double d2)
    : DistributionBase(),
      d1_(requireValidDF(d1, "Numerator")),
      d2_(requireValidDF(d2, "Denominator")),
      beta_(d1_ * detail::HALF, d2_ * detail::HALF) {}

FDistribution::FDistribution(const FDistribution& other) : DistributionBase(other) {
    std::shared_lock<std::shared_mutex> lock(other.cache_mutex_);
    d1_ = other.d1_;
    d2_ = other.d2_;
    beta_ = other.beta_;
}

FDistribution& FDistribution::operator=(const FDistribution& other) {
    if (this != &other) {
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        d1_ = other.d1_;
        d2_ = other.d2_;
        beta_ = other.beta_;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
    }
    return *this;
}

FDistribution::FDistribution(FDistribution&& other) noexcept : DistributionBase(std::move(other)) {
    d1_ = other.d1_;
    d2_ = other.d2_;
    beta_ = std::move(other.beta_);
    other.d1_ = detail::ONE;
    other.d2_ = detail::ONE;
    other.cache_valid_ = false;
    other.cacheValidAtomic_.store(false, std::memory_order_release);
}

FDistribution& FDistribution::operator=(FDistribution&& other) noexcept {
    if (this != &other) {
        // Both locks, as copy-assignment takes, in std::lock order; the source is written, so
        // exclusively (#184).
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::unique_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        d1_ = other.d1_;
        d2_ = other.d2_;
        beta_ = std::move(other.beta_);
        other.d1_ = detail::ONE;
        other.d2_ = detail::ONE;

        cache_valid_ = false;
        other.cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        other.cacheValidAtomic_.store(false, std::memory_order_release);
    }
    return *this;
}

//==============================================================================
// 2. PRIVATE FACTORY METHODS
//==============================================================================

FDistribution FDistribution::createUnchecked(double d1, double d2) noexcept {
    return FDistribution(d1, d2, true);
}

FDistribution::FDistribution(double d1, double d2, bool /*bypassValidation*/) noexcept
    : DistributionBase(), d1_(d1), d2_(d2), beta_(d1 * detail::HALF, d2 * detail::HALF) {
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
}

//==============================================================================
// 3. PARAMETER SETTERS
//==============================================================================

void FDistribution::setD1(double d1) {
    {
        std::unique_lock<std::shared_mutex> lock(cache_mutex_);
        validateParameters(d1, d2_);
        d1_ = d1;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
    }
}

void FDistribution::setD2(double d2) {
    {
        std::unique_lock<std::shared_mutex> lock(cache_mutex_);
        validateParameters(d1_, d2);
        d2_ = d2;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
    }
}

void FDistribution::setParameters(double d1, double d2) {
    validateParameters(d1, d2);
    {
        std::unique_lock<std::shared_mutex> lock(cache_mutex_);
        d1_ = d1;
        d2_ = d2;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
    }
}

// The trySet* validate and assign under one lock rather than calling the throwing setters,
// which would end in std::terminate from these noexcept functions (and read the other degree of
// freedom unlocked).
VoidResult FDistribution::trySetD1(double d1) noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateFisherFParameters(d1, d2_);
    if (v.isError())
        return v;
    d1_ = d1;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    return VoidResult::ok({});
}

VoidResult FDistribution::trySetD2(double d2) noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateFisherFParameters(d1_, d2);
    if (v.isError())
        return v;
    d2_ = d2;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    return VoidResult::ok({});
}

VoidResult FDistribution::trySetParameters(double d1, double d2) noexcept {
    auto v = validateFisherFParameters(d1, d2);
    if (v.isError())
        return v;
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    d1_ = d1;
    d2_ = d2;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    return VoidResult::ok({});
}

VoidResult FDistribution::validateCurrentParameters() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return validateFisherFParameters(d1_, d2_);
}

//==============================================================================
// 4. MOMENTS
//==============================================================================

double FDistribution::getMean() const {
    double d2;
    withCacheSnapshot([&] { d2 = d2_; });
    if (d2 <= detail::TWO)
        return kInf;
    return d2 / (d2 - detail::TWO);
}

double FDistribution::getVariance() const {
    double d1, d2;
    withCacheSnapshot([&] {
        d1 = d1_;
        d2 = d2_;
    });
    if (d2 <= 4.0)
        return kInf;
    // Ratios, not products, here and below: the products overflow from degrees of freedom near
    // 1e77, where every moment is finite.
    const double mean = d2 / (d2 - detail::TWO);
    return detail::TWO * mean * mean * ((d1 + d2 - detail::TWO) / (d2 - 4.0)) / d1;
}

double FDistribution::getSkewness() const {
    double d1, d2;
    withCacheSnapshot([&] {
        d1 = d1_;
        d2 = d2_;
    });
    if (d2 <= 4.0)
        return kNaN;  // the variance is infinite
    if (d2 <= 6.0)
        return kInf;
    return (detail::TWO * d1 + d2 - detail::TWO) / (d2 - 6.0) *
           (std::sqrt(8.0 * ((d2 - 4.0) / (d1 + d2 - detail::TWO))) / std::sqrt(d1));
}

double FDistribution::getKurtosis() const {
    double d1, d2;
    withCacheSnapshot([&] {
        d1 = d1_;
        d2 = d2_;
    });
    if (d2 <= 4.0)
        return kNaN;  // the variance is infinite
    if (d2 <= 8.0)
        return kInf;
    const double tail = (5.0 * d2 - 22.0) / (d2 - 6.0) / (d2 - 8.0);
    const double body = (d2 - 4.0) / (d2 - 6.0) * ((d2 - detail::TWO) / (d2 - 8.0)) *
                        ((d2 - detail::TWO) / (d1 + d2 - detail::TWO)) / d1;
    return 12.0 * (tail + body);
}

double FDistribution::getMode() const {
    double d1, d2;
    withCacheSnapshot([&] {
        d1 = d1_;
        d2 = d2_;
    });
    if (d1 <= detail::TWO)
        return detail::ZERO_DOUBLE;  // density is unbounded (d1<2) or maximal (d1=2) at 0
    return ((d1 - detail::TWO) / d1) * (d2 / (d2 + detail::TWO));
}

double FDistribution::getEntropy() const {
    double d1, d2, a, b;
    withCacheSnapshot([&] {
        d1 = d1_;
        d2 = d2_;
        a = a_;
        b = b_;
    });
    // log B(a, b) + log(d2/d1) − (a − 1)ψ(a) − (b + 1)ψ(b) + (a + b)ψ(a + b), in the form of the
    // Beta entropy.
    return detail::unit_gamma_entropy(a) + detail::unit_gamma_entropy(b) -
           detail::unit_gamma_entropy(a + b) + std::log(d2 / d1) - detail::digamma(b) +
           detail::digamma_step(b, a);
}

//==============================================================================
// 5. CORE PROBABILITY METHODS
//==============================================================================

// The log-PDF in closed form:
//
//   log f(x) = a ln(d1) + b ln(d2) - ln B(a,b)      <- logPdfConst
//              + (a-1) ln x - (a+b) ln(d1 x + d2)
//
// No subtraction of near-equal quantities occurs anywhere in it, so it is
// accurate across the whole support without any tail steering (unlike the CDF).
double FDistribution::logPdfImpl(double x, double a, double b, double d1, double d2,
                                 double log_pdf_const) noexcept {
    // #103 contract: non-finite input handled first, before any arithmetic.
    if (std::isnan(x))
        return kNaN;
    if (x < detail::ZERO_DOUBLE || x == kInf)
        return detail::NEGATIVE_INFINITY;

    if (x == detail::ZERO_DOUBLE) {
        // Limit at the support edge. (a-1)*ln(0) would be 0*(-inf) = NaN for
        // a == 1 exactly (d1 == 2), so branch on a instead of evaluating it.
        if (a > detail::ONE)
            return detail::NEGATIVE_INFINITY;  // density vanishes at 0
        if (a < detail::ONE)
            return kInf;  // density is unbounded at 0
        // a == 1: finite limit, (d1/d2)/B(1, b)
        return log_pdf_const + std::log(d1 / d2);
    }

    // log f = −log B(a, b) + a·log y + b·log ȳ − log x, with r = d1·x/d2, y = r/(1 + r) and
    // ȳ = 1/(1 + r) taken by log1p on whichever side of r = 1 keeps the argument small. The form
    // a·log d1 + b·log d2 − (a + b)·log(d1·x + d2) cancelled terms of size (a + b)·log d2, 1e-9 at
    // d2 = 1e6, and returned −inf once d1·x + d2 overflowed.
    // Below DBL_MIN r keeps only a few bits, or none (#317), so its log comes from the three logs.
    const double r = d1 * x / d2;
    const double log_r = (r >= std::numeric_limits<double>::min() && std::isfinite(r))
                             ? std::log(r)
                             : std::log(d1) + std::log(x) - std::log(d2);
    double y, ybar, log_y, log_ybar;
    if (r <= detail::ONE) {
        ybar = detail::ONE / (detail::ONE + r);
        y = r * ybar;
        log_ybar = -std::log1p(r);
        log_y = log_r + log_ybar;
    } else {
        const double inv_r = detail::ONE / r;
        y = detail::ONE / (detail::ONE + inv_r);
        ybar = inv_r * y;
        log_y = -std::log1p(inv_r);
        log_ybar = log_y - log_r;
    }
    // At large shapes (beta_density_uses_stirling), Beta's Stirling form of log[y^a ȳ^b / B(a, b)]:
    // the direct sum held terms of size (a + b) log 2 against each other, 5 (d1 + d2) eps
    // absolute, 1.25e-5 at d1 = d2 = 1e10 (M1 seam hunt). log_pdf_const is
    // beta_prefactor_constant(a, b), which is -log B(a, b) at small ones, where this is the direct
    // sum.
    return detail::log_beta_prefactor_logs(y, ybar, a, b, log_y, log_ybar, log_pdf_const) -
           std::log(x);
}

// CDF = I_y(a,b) with y = d1 x/(d1 x + d2), evaluated on the small side.
//
// The complement ybar = d2/(d1 x + d2) is formed by division, never as 1 - y:
// as x grows y -> 1 and `1 - y` in double loses every significant bit of the
// complement (the #49 cancellation class). The orientation is chosen at
// cdfImpl below.
//
// The log-beta prefix lgamma(a+b)-lgamma(a)-lgamma(b) is symmetric in (a,b),
// so one cached value serves both branches.
// Forms y = d1·x/(d1·x + d2) and ybar = d2/(d1·x + d2), both by division
// (#49). For x below ~DBL_TRUE_MIN/d1 the product d1·x is subnormal and
// loses relative precision bit by bit — collapsing to y = 0 at the bottom —
// even though y itself is representable (F(0.01,0.01)'s own quantile(1e-300)
// output lands there, so quantile→cdf did not close). That band switches to
// the algebraically identical
//   y = x/(x + d2/d1),  ybar = (d2/d1)/(x + d2/d1)
// where x enters exactly. The same form serves when d1·x overflows, where
// the old code returned "y is 1 to every bit available" although ybar is
// still representable: F(5, 0.001)'s survival at DBL_MAX is 0.30, not 0.
// If d2/d1 itself is out of range, the ratio r = d2/(d1·x) is formed as
// (d2/x)/d1 instead, y = 1/(1 + r), ybar = r/(1 + r). Where the smaller of
// y and ybar leaves the normal range (subnormal, too few bits for z^s, or 0),
// `extreme` is set and log_r = log d2 − log d1 − log x carries the argument
// instead (see f_extreme_tails).
struct FBetaArgs {
    double y, ybar;  // when !extreme
    double log_r;    // log(d2/(d1·x)), when extreme
    bool extreme;
};

static inline FBetaArgs f_beta_args(double x, double d1, double d2) noexcept {
    FBetaArgs r{};
    const double dx = d1 * x;
    const double denom = dx + d2;
    if (dx >= std::numeric_limits<double>::min() && std::isfinite(denom)) {
        r.y = dx / denom;
        r.ybar = d2 / denom;
    } else if (const double c = d2 / d1; c >= std::numeric_limits<double>::min() &&
                                         std::isfinite(c) && std::isfinite(x + c)) {
        r.y = x / (x + c);
        r.ybar = c / (x + c);
    } else {
        const double ratio = (d2 / x) / d1;
        r.y = detail::ONE / (detail::ONE + ratio);
        r.ybar = ratio / (detail::ONE + ratio);
    }
    if (std::min(r.y, r.ybar) >= std::numeric_limits<double>::min())
        return r;
    r.extreme = true;
    r.log_r = std::log(d2) - std::log(d1) - std::log(x);
    return r;
}

// CDF and survival where the beta argument z = min(y, ybar) is below DBL_MIN. The small side is
// the CDF for log_r > 0 (z = y, shape s = a) and the survival for log_r < 0 (z = ybar, s = b),
// with log z = −|log_r| to a relative 1/r < DBL_MIN; t is the other shape.
//
// While (a + b)·z ≤ 2^-60 it is the leading term of I_z(s, t), z^s/(s·B(a, b)), whose relative
// error is of order t·z. Past that — t ≳ 1e289, so d₂ or d₁ near the top of the range — the
// leading term exceeded 1 (F(2, 1.6e308).cdf(1.5) = 1.4999999999998, for 0.777) and lbeta of two
// huge shapes is ∞ − ∞ (F(DBL_MAX, DBL_MAX) was NaN at every x). There I_z(s, t) is its gamma
// limit P(s, λ), λ = t·z, to a relative O(s/t + s·z): t·z ≤ t·DBL_MIN ≤ 4 there, so P(s, λ) is
// nonzero only for s up to a few hundred, against t ≥ 1e289. λ = t·z is a·x·ybar on the CDF side
// and a·ybar = b·y/x on the survival side, and the factor next to 1 is 1 to within z, so
// λ = a·x or b/x, each one rounding.
struct FTails {
    double cdf, sf;
};

static inline FTails f_extreme_tails(double log_r, double x, double a, double b) noexcept {
    const bool lower = log_r > detail::ZERO_DOUBLE;
    const double s = lower ? a : b;
    const double abs_log_r = std::fabs(log_r);
    constexpr double kLeadingTermLimit = -41.58883083359672;  // log 2^-60
    if (std::log(a + b) - abs_log_r <= kLeadingTermLimit) {
        const double t = lower ? b : a;
        if (s <= detail::HALF && t >= detail::ONE) {
            // A small s puts the leading term near 1, I = exp(L) with L = s·log z − log(s·B(s, t))
            // of order s, and its complement 1 − exp(L) lost the digits of L (F(1e-47, 2).sf at
            // x = 3.4e-275 was 0 for 3.7e-45). Here log(s·B(s, t)) is formed without the
            // cancellation of log s against lbeta, and the complement is −expm1(L).
            const double l = -s * abs_log_r - detail::log_small_shape_beta(s, t);
            const double leading = std::exp(l);
            const double other = -std::expm1(l);
            return lower ? FTails{leading, other} : FTails{other, leading};
        }
        const double lb = detail::lbeta(a, b);
        if (std::isfinite(lb)) {
            const double small_side = std::exp(-s * abs_log_r - std::log(s) - lb);
            return lower ? FTails{small_side, detail::ONE - small_side}
                         : FTails{detail::ONE - small_side, small_side};
        }
        // Both shapes beyond ~2.5e305: the small side is below e^(−700·s), and P(s, λ ≤ 4)
        // below returns that 0.
    }
    // Each side from the small one: gamma_p(5e-301, 0.5) is 1 − 3.5e-14, where gamma_q is right.
    const double lambda = lower ? a * x : b / x;
    double p = detail::gamma_p(s, lambda);
    double q = detail::gamma_q(s, lambda);
    if (p <= q)
        q = detail::ONE - p;
    else
        p = detail::ONE - q;
    return lower ? FTails{p, q} : FTails{q, p};
}

// y below the branch point (a + 1)/(a + b + 2), decided on ybar where that is the smaller: next to
// 1, y and the branch point both round to 1. F(9e220, 2).cdf(0.06) = y^a = 6.3e-8 was taken as
// 1 − (1 − 6.3e-8), 3e6·ε off, and F(7.8e138, 2).cdf(0.015) was 0 for 3.3e-29.
static inline bool f_y_below_switch(const FBetaArgs& args, double a, double b) noexcept {
    if (args.y <= args.ybar)
        return args.y < (a + detail::ONE) / (a + b + detail::TWO);
    return args.ybar > (b + detail::ONE) / (a + b + detail::TWO);
}

// The beta arguments y and ybar are each formed to relative ε, so both go to beta_i_pair, which
// takes the log of the smaller and log1p(−smaller) for the other: 1 − y re-formed from y next to
// 0 lost the large shape's product with its rounding, and 1 at y < ε (F(1, 1e18).cdf(2) was
// 2.29, F(2, 1e300).cdf(2) 0 for 0.865).
//
// The orientation is chosen as before, by the branch point (a + 1)/(a + b + 2) (f_y_below_switch):
// I_y(a, b) below it and 1 − I_ybar(b, a) above, except where the side wanted can be small on the
// far side of that point. beta_i_pair forms I_y(a, b) itself there when b < 1 (its tail-integral
// side, kTailIntegralShape in math_utils.cpp), so the CDF is handed to it directly for b < 1 and
// the survival I_ybar(b, a) for a < 1. The complement lost them: F(2, 3.2e-15).cdf(4.62e-11) was
// 1.6320e-14 for 1.6433e-14, F(2, 6.2e-262).cdf(2.13e-260) was 0 for 1.3e-261 and
// F(4.03e-152, 2).sf(2.63e124) 0 for 1.27e-150. Where that direct value is the large side, it is
// the complement of the other side instead, so CDF + survival = 1 to an ulp (F(0.001, 1e300) at
// x = 1: the direct CDF carried the prefactor's log(1e300)-sized cancellation, 9.5e-15).
double FDistribution::cdfImpl(double x, double a, double b, double d1, double d2,
                              double log_beta_prefix) noexcept {
    if (std::isnan(x))
        return kNaN;
    if (x <= detail::ZERO_DOUBLE)
        return detail::ZERO_DOUBLE;  // includes -inf
    if (x == kInf)
        return detail::ONE;

    const FBetaArgs args = f_beta_args(x, d1, d2);
    if (args.extreme)
        return f_extreme_tails(args.log_r, x, a, b).cdf;

    if (f_y_below_switch(args, a, b) || b < detail::ONE) {
        const double i = detail::beta_i_pair(args.y, args.ybar, a, b, log_beta_prefix);
        if (a < detail::ONE && i > detail::HALF)  // the survival is the small side
            return detail::ONE - detail::beta_i_pair(args.ybar, args.y, b, a, log_beta_prefix);
        return i;
    }
    return detail::ONE - detail::beta_i_pair(args.ybar, args.y, b, a, log_beta_prefix);
}

// Survival function, complement-native: I_ybar(b,a) is computed, never
// 1 - CDF(x). This retains full relative precision far below 1e-16, which is
// what the quantile solver's upper-tail branch needs.
double FDistribution::sfImpl(double x, double a, double b, double d1, double d2,
                             double log_beta_prefix) noexcept {
    if (std::isnan(x))
        return kNaN;
    if (x <= detail::ZERO_DOUBLE)
        return detail::ONE;
    if (x == kInf)
        return detail::ZERO_DOUBLE;

    const FBetaArgs args = f_beta_args(x, d1, d2);
    if (args.extreme)
        return f_extreme_tails(args.log_r, x, a, b).sf;

    // Mirror of cdfImpl.
    if (!f_y_below_switch(args, a, b) || a < detail::ONE) {
        const double i = detail::beta_i_pair(args.ybar, args.y, b, a, log_beta_prefix);
        if (b < detail::ONE && i > detail::HALF)  // the CDF is the small side
            return detail::ONE - detail::beta_i_pair(args.y, args.ybar, a, b, log_beta_prefix);
        return i;
    }
    return detail::ONE - detail::beta_i_pair(args.y, args.ybar, a, b, log_beta_prefix);
}

double FDistribution::getProbability(double x) const {
    double a, b, d1, d2, c;
    withCacheSnapshot([&] {
        a = a_;
        b = b_;
        d1 = d1_;
        d2 = d2_;
        c = logPdfConst_;
    });
    const double lp = logPdfImpl(x, a, b, d1, d2, c);
    if (std::isnan(lp))
        return kNaN;
    return std::exp(lp);  // exp(-inf) == 0, exp(+inf) == +inf: both correct here
}

double FDistribution::getLogProbability(double x) const {
    double a, b, d1, d2, c;
    withCacheSnapshot([&] {
        a = a_;
        b = b_;
        d1 = d1_;
        d2 = d2_;
        c = logPdfConst_;
    });
    return logPdfImpl(x, a, b, d1, d2, c);
}

double FDistribution::getCumulativeProbability(double x) const {
    double a, b, d1, d2, pfx;
    withCacheSnapshot([&] {
        a = a_;
        b = b_;
        d1 = d1_;
        d2 = d2_;
        pfx = logBetaPrefix_;
    });
    return cdfImpl(x, a, b, d1, d2, pfx);
}

double FDistribution::getSurvivalProbability(double x) const {
    double a, b, d1, d2, pfx;
    withCacheSnapshot([&] {
        a = a_;
        b = b_;
        d1 = d1_;
        d2 = d2_;
        pfx = logBetaPrefix_;
    });
    return sfImpl(x, a, b, d1, d2, pfx);
}

double FDistribution::getQuantile(double p) const {
    if (std::isnan(p))
        return std::numeric_limits<double>::quiet_NaN();  // NaN in, NaN out (AR D3)
    if (p < detail::ZERO_DOUBLE || p > detail::ONE)
        throw std::invalid_argument("Probability p must be in [0, 1]");
    if (p == detail::ZERO_DOUBLE)
        return detail::ZERO_DOUBLE;
    if (p == detail::ONE)
        return kInf;

    double a, b, d1, d2, pfx;
    withCacheSnapshot([&] {
        a = a_;
        b = b_;
        d1 = d1_;
        d2 = d2_;
        pfx = logBetaPrefix_;
    });

    // Safeguarded bisection on t = ln(x) against the *steered* CDF/survival.
    // For p > 1/2 the residual is taken on the survival function, so the
    // quantity being compared is always the small one -- the same reason
    // cdfImpl picks its branch. See the header note on why
    // detail::inverse_beta_i is not used.
    const bool upper = (p > detail::HALF);
    const double target = upper ? (detail::ONE - p) : p;

    // Far in either tail the small side is I_z(s, t) = z^s/(s·B(s, t)) to within (s + t)·z, with
    // z = r = d1·x/d2 and s = a below, z = 1/r and s = b above, so x has a closed form. The
    // bisection's exp(t) left x up to 400 ε off there (#334).
    const double s = upper ? b : a;
    const double other = upper ? a : b;
    const double scale = d2 / d1;
    if (s < 40.0 && scale >= std::numeric_limits<double>::min() && std::isfinite(scale)) {
        const double lead = target * detail::beta_tail_constant(s, other);
        if (lead >= std::numeric_limits<double>::min() && std::isfinite(lead) &&
            (detail::ONE + s + other) * std::pow(lead, detail::ONE / s) < 0x1p-54)
            return std::max(detail::scaled_root(scale, lead, s, upper ? -detail::ONE : detail::ONE),
                            std::numeric_limits<double>::denorm_min());
    }

    // f(t) is increasing in t for both branches once signed this way.
    auto residual = [&](double t) {
        const double x = std::exp(t);
        return upper ? (target - sfImpl(x, a, b, d1, d2, pfx))
                     : (cdfImpl(x, a, b, d1, d2, pfx) - target);
    };

    double lo = kLogXLo;
    double hi = kLogXHi;
    if (residual(lo) >= detail::ZERO_DOUBLE)
        return std::exp(lo);  // quantile is below the smallest positive double
    if (residual(hi) <= detail::ZERO_DOUBLE)
        return kInf;  // true overflow: the quantile exceeds the double range

    for (int i = 0; i < kBisectIterations; ++i) {
        const double mid = detail::HALF * (lo + hi);
        if (residual(mid) < detail::ZERO_DOUBLE)
            lo = mid;
        else
            hi = mid;
    }
    return std::exp(detail::HALF * (lo + hi));
}

namespace {
// X = (d2/d1)·G₁/G₂ with G₁ ~ Gamma(d1/2, 1), G₂ ~ Gamma(d2/2, 1), the variates held as logs
// (Marsaglia–Tsang on s or s + 1, the s < 1 boost added as log U / s, as BetaDistribution's
// sampler does, #228) so that the ratio is exp(log G₁ − log G₂ + log d2 − log d1): +inf only
// where the draw itself exceeds DBL_MAX. The Beta-delegate transform (d2/d1)·Y/(1 − Y) this
// replaced rounded Y to 1 — and the draw to +inf — for 98% of the draws at F(5, 0.001), where
// 30% exceed DBL_MAX, and could never return a draw above (d2/d1)·2^53 at any d2. Two shapes
// both ≥ 1 draw gamma_variate.h's variates directly: no underflow is possible there, and the
// stream consumes the RNG exactly as the Beta delegate did.
struct LogGammaRatioSampler {
    std::normal_distribution<double> normal{detail::ZERO_DOUBLE, detail::ONE};
    std::uniform_real_distribution<double> uniform{detail::ZERO_DOUBLE, detail::ONE};
    // The boost uniform is drawn on [DBL_MIN, 1) so its log is finite.
    std::uniform_real_distribution<double> boost{std::numeric_limits<double>::min(), detail::ONE};

    // log of a Gamma(shape, 1) variate.
    double logGamma(std::mt19937& rng, double shape) {
        const bool boosted = shape < detail::ONE;
        const double d = (boosted ? shape + detail::ONE : shape) - detail::ONE / detail::THREE;
        const double c = detail::ONE / std::sqrt(detail::NINE * d);
        double v;
        while (true) {
            double x;
            do {
                x = normal(rng);
                v = detail::ONE + c * x;
            } while (v <= detail::ZERO_DOUBLE);
            v = v * v * v;
            const double u = uniform(rng);
            const double x2 = x * x;
            if (u < detail::ONE - 0.0331 * x2 * x2)
                break;
            if (std::log(u) < detail::HALF * x2 + d * (detail::ONE - v + std::log(v)))
                break;
        }
        double log_g = std::log(d * v);
        if (boosted)
            log_g += std::log(boost(rng)) / shape;
        return log_g;
    }

    // One F(d1, d2) draw from the log variates; log_scale = log d2 − log d1.
    double draw(std::mt19937& rng, double a, double b, double log_scale) {
        const double dl = logGamma(rng, a) - logGamma(rng, b);
        if (std::isnan(dl)) {
            // Both −∞: shapes below ~1e-308, where even log U / shape overflows. The limit of
            // the Beta(a, b) ratio is the two-point law P(Y = 1) = a/(a + b): X = +inf there.
            return uniform(rng) * (a + b) < a ? kInf : detail::ZERO_DOUBLE;
        }
        return std::exp(dl + log_scale);
    }
};
}  // namespace

// One draw. gamma_a/gamma_b are the direct gamma variates when both shapes are
// ≥ 1, null otherwise.
static double f_sample_one(std::mt19937& rng, double d1, double d2, double a, double b,
                           detail::GammaVariate* gamma_a, detail::GammaVariate* gamma_b,
                           LogGammaRatioSampler& g) {
    const double log_scale = std::log(d2) - std::log(d1);
    if (gamma_a) {
        const double x = (*gamma_a)(rng);
        const double y = (*gamma_b)(rng);
        if (x > detail::ZERO_DOUBLE && y > detail::ZERO_DOUBLE) {
            const double v = (x / y) * (d2 / d1);
            if (std::isfinite(v) && v > detail::ZERO_DOUBLE)
                return v;
            return std::exp(std::log(x) - std::log(y) + log_scale);  // d2/d1 or x/y out of range
        }
        // A shape of exactly 1 can draw 0: fall through to the log construction.
    }
    return g.draw(rng, a, b, log_scale);
}

double FDistribution::sample(std::mt19937& rng) const {
    double d1, d2, a, b;
    withCacheSnapshot([&] {
        d1 = d1_;
        d2 = d2_;
        a = a_;
        b = b_;
    });
    LogGammaRatioSampler g;
    if (a >= detail::ONE && b >= detail::ONE) {
        detail::GammaVariate gamma_a(a, detail::ONE);
        detail::GammaVariate gamma_b(b, detail::ONE);
        return f_sample_one(rng, d1, d2, a, b, &gamma_a, &gamma_b, g);
    }
    return f_sample_one(rng, d1, d2, a, b, nullptr, nullptr, g);
}

std::vector<double> FDistribution::sample(std::mt19937& rng, size_t n) const {
    // One state per call: snapshot the parameters under this object's lock and draw all n from
    // them. Looping the scalar sample mixed states under a setter (#186).
    double d1, d2, a, b;
    withCacheSnapshot([&] {
        d1 = d1_;
        d2 = d2_;
        a = a_;
        b = b_;
    });
    std::vector<double> out;
    out.reserve(n);
    LogGammaRatioSampler g;
    if (a >= detail::ONE && b >= detail::ONE) {
        detail::GammaVariate gamma_a(a, detail::ONE);
        detail::GammaVariate gamma_b(b, detail::ONE);
        for (size_t i = 0; i < n; ++i)
            out.push_back(f_sample_one(rng, d1, d2, a, b, &gamma_a, &gamma_b, g));
        return out;
    }
    for (size_t i = 0; i < n; ++i)
        out.push_back(f_sample_one(rng, d1, d2, a, b, nullptr, nullptr, g));
    return out;
}

//==============================================================================
// 6. DISTRIBUTION MANAGEMENT
//==============================================================================

// Maximum likelihood in p = log a and q = log b, a = d1/2 and b = d2/2, by Newton steps damped
// until the likelihood rises. With t = d1·x/(d1·x + d2), the derivatives of the mean log density
// need three averages over the data: log(1 + (a/b)x), t and t(1 − t).
//
// Moments cannot serve: they need d2 > 4, and rejected or clamped 43% of samples of 20 from
// F(5, 10) and 85% from F(5, 3) (#220).
namespace {

// The largest degrees of freedom the fit returns. Data often has no finite estimate of one of
// them; the limit as it grows is a scaled chi-squared or its reciprocal, which F at 1e6 is within
// about 1e-6 of.
constexpr double kFitMaxDF = 1.0e6;

struct FFitPoint {
    double logLik;  // mean log density, without the terms in x alone
    double gp, gq;  // gradient in p, q
    double hpp, hpq, hqq;
};

// With t_i = 1/(1 + e^{-v_i}), v_i = log(a·x_i/b), u_i = 1 − t_i, s = a + b and q(z) = ψ'(z) − 1/z,
// the gradient in log a and log b is written without the terms that cancel when one shape is large;
// the direct score, b·(ψ(s) − ψ(b) − mean log(1 + e^v)) − (a − s·t̄), left the estimate 1e-6 off
// there.
//   g_b = b·[log1p(a/b) − a/b] − b·mean(log(1 + e^{v_i}) − t_i) + a·t̄ + b·(ψ(s) − log s − ψ(b) +
//   log b)
// and g_a is the same with a and b, v and −v exchanged. The Hessian uses M = s·mean((t_i − a/s)²):
//   h_aa = g_a + M + a²(q(s) − q(a)),  h_bb = g_b + M + b²(q(s) − q(b)),  h_ab = −M + ab·q(s).
FFitPoint evalFFit(const std::vector<double>& logX, double meanLogX, double a, double b) {
    const double shift = std::log(a / b);
    const double s = a + b;
    const double centreT = a / s, centreU = b / s;
    double sumSoft = 0.0, sumT = 0.0, sumU = 0.0, sumExcessT = 0.0, sumExcessU = 0.0, sumSq = 0.0;
    for (const double lx : logX) {
        // t and u, each formed from the small exponential.
        const double v = shift + lx;
        const double e = std::exp(-std::abs(v));
        const double large = detail::ONE / (detail::ONE + e);
        const double small = e / (detail::ONE + e);
        const double soft = std::log1p(e);
        // log(1 + e^{−|v|}) − small = −[log1p(−small) + small], ~small²/2
        const double excessSmall =
            small < 0.1 ? -detail::log_ratio_deficit(large, detail::ONE) : soft - small;
        const double excessLarge = std::abs(v) + soft - large;
        const bool up = v > 0.0;
        const double t = up ? large : small;
        const double u = up ? small : large;
        sumSoft += std::max(v, 0.0) + soft;
        sumT += t;
        sumU += u;
        sumExcessT += up ? excessLarge : excessSmall;
        sumExcessU += up ? excessSmall : excessLarge;
        const double d = t < u ? t - centreT : centreU - u;
        sumSq += d * d;
    }
    const double n = static_cast<double>(logX.size());
    const double m = s * sumSq / n;
    const double dS = detail::log_minus_digamma(s);
    const double qS = detail::trigamma_minus_inverse(s);
    const auto score = [&](double x, double y, double excess, double mean) {
        return x * (detail::log_ratio_deficit(s, x) - excess + detail::log_minus_digamma(x) - dS) +
               y * mean;
    };

    FFitPoint r;
    r.logLik = a * (shift + meanLogX) - s * sumSoft / n - detail::lbeta(a, b);
    r.gp = score(a, b, sumExcessU / n, sumU / n);
    r.gq = score(b, a, sumExcessT / n, sumT / n);
    r.hpp = r.gp + m + a * a * (qS - detail::trigamma_minus_inverse(a));
    r.hqq = r.gq + m + b * b * (qS - detail::trigamma_minus_inverse(b));
    r.hpq = a * b * qS - m;
    return r;
}

}  // namespace

void FDistribution::fit(const std::vector<double>& values) {
    if (values.empty())
        throw std::invalid_argument("Data vector cannot be empty");

    std::vector<double> logX;
    logX.reserve(values.size());
    double sum = detail::ZERO_DOUBLE;
    for (double v : values) {
        if (!std::isfinite(v) || v <= detail::ZERO_DOUBLE)
            throw std::invalid_argument("All values must be positive and finite for F fitting");
        logX.push_back(std::log(v));
        sum += logX.back();
    }
    const double n = static_cast<double>(logX.size());
    const double meanLogX = sum / n;
    double var = detail::ZERO_DOUBLE;
    for (const double lx : logX)
        var += (lx - meanLogX) * (lx - meanLogX) / n;

    // Var(log X) = ψ'(a) + ψ'(b). The seed takes a = b and ψ'(a) ≈ 1/a + 1/(2a²).
    const double hi = std::log(kFitMaxDF / detail::TWO);
    double p = hi;
    if (var > detail::ZERO_DOUBLE)
        p = std::min(hi, std::log((detail::ONE + std::sqrt(detail::ONE + var)) / var));
    double q = p;

    constexpr int kMaxIterations = 200;
    constexpr double kStepTol = 1e-10;
    constexpr double kNoiseStep = 1e-6;  // larger steps are progress along a flat ridge
    constexpr double kMaxStep = 2.0;
    FFitPoint at = evalFFit(logX, meanLogX, std::exp(p), std::exp(q));
    bool converged = false;
    double lastPolish = std::numeric_limits<double>::infinity();
    for (int iter = 0; iter < kMaxIterations && !converged; ++iter) {
        // A parameter at the limit stays there while the likelihood still rises towards it.
        const bool holdP = p >= hi && at.gp >= 0.0;
        const bool holdQ = q >= hi && at.gq >= 0.0;
        if (holdP && holdQ) {
            converged = true;
            break;
        }

        double damping = 0.0;
        for (int attempt = 0;; ++attempt) {
            const double A = damping - at.hpp, B = -at.hpq, C = damping - at.hqq;
            double dp = 0.0, dq = 0.0;
            bool ascent = true;
            if (holdP) {
                ascent = C > 0.0;
                dq = at.gq / C;
            } else if (holdQ) {
                ascent = A > 0.0;
                dp = at.gp / A;
            } else {
                const double det = A * C - B * B;
                ascent = A > 0.0 && det > 0.0;
                dp = (C * at.gp - B * at.gq) / det;
                dq = (A * at.gq - B * at.gp) / det;
            }
            if (ascent) {
                const double longest = std::max(std::abs(dp), std::abs(dq));
                if (longest > kMaxStep) {
                    dp *= kMaxStep / longest;
                    dq *= kMaxStep / longest;
                }
                // Once a step can gain less than the likelihood's rounding error, the gradient
                // alone decides, until its steps stop shrinking: that is the gradient's rounding
                // error. A fixed count of three left 1e-6 where the likelihood is nearly flat.
                const double gain = at.gp * dp + at.gq * dq;
                // The likelihood's terms grow as the shapes do, and its rounding error with them.
                const bool polish = gain < 1e-11 * (detail::ONE + std::abs(at.logLik)) +
                                               1e-14 * (std::exp(p) + std::exp(q));
                const double pNew = std::min(hi, p + dp), qNew = std::min(hi, q + dq);
                const FFitPoint next = evalFFit(logX, meanLogX, std::exp(pNew), std::exp(qNew));
                if (polish || next.logLik > at.logLik) {
                    const double step = std::max(std::abs(pNew - p), std::abs(qNew - q));
                    converged = polish && (step < kStepTol ||
                                           (step < kNoiseStep && step > detail::HALF * lastPolish));
                    lastPolish = polish ? step : std::numeric_limits<double>::infinity();
                    p = pNew;
                    q = qNew;
                    at = next;
                    break;
                }
            }
            if (attempt == 60) {  // no step raises the likelihood: this is the maximum
                converged = true;
                break;
            }
            damping = damping > 0.0 ? 4.0 * damping
                                    : 1e-3 * (std::abs(at.hpp) + std::abs(at.hqq)) + 1e-12;
        }
    }
    if (!converged)
        throw std::runtime_error("FDistribution::fit: the likelihood search did not converge");
    if (p >= hi && q >= hi)
        throw std::invalid_argument(
            "Cannot fit F: the values are too close to 1 to estimate the degrees of freedom");

    setParameters(p >= hi ? kFitMaxDF : detail::TWO * std::exp(p),
                  q >= hi ? kFitMaxDF : detail::TWO * std::exp(q));
}

void FDistribution::parallelBatchFit(const std::vector<std::vector<double>>& datasets,
                                     std::vector<FDistribution>& results) {
    detail::batchFitParallel(datasets, results);
}

void FDistribution::reset() noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    d1_ = detail::ONE;
    d2_ = detail::ONE;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
}

std::string FDistribution::toString() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return detail::writeText("FDistribution", {{"d1", d1_}, {"d2", d2_}});
}

//==============================================================================
// 13. SMART AUTO-DISPATCH BATCH OPERATIONS
//==============================================================================

void FDistribution::pdfKernel(const double* values, double* results, std::size_t count, double a,
                              double b, double d1, double d2, double log_pdf_const) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        const double lp = logPdfImpl(values[i], a, b, d1, d2, log_pdf_const);
        results[i] = std::isnan(lp) ? kNaN : std::exp(lp);
    }
}

void FDistribution::logPdfKernel(const double* values, double* results, std::size_t count, double a,
                                 double b, double d1, double d2, double log_pdf_const) noexcept {
    for (std::size_t i = 0; i < count; ++i)
        results[i] = logPdfImpl(values[i], a, b, d1, d2, log_pdf_const);
}

namespace {

// A block of deferred detail::beta_i_pair(x, y, A, B) evaluations with one (A, B): the guards are
// applied per element, exactly beta_i_pair's and in its order, and the two corvus forms it chooses
// between -- beta_p(A, B, x) for x <= y, beta_q(B, A, y) otherwise -- are queued and evaluated as
// two spans. So the bits are those of the scalar call, at a span's cost per element.
struct BetaPairBlock {
    static constexpr std::size_t kBlock = 256;
    std::array<double, kBlock> px, qx, pout, qout;
    std::array<std::size_t, kBlock> pidx, qidx;
    std::size_t np = 0, nq = 0;

    // Writes value[slot] now when a guard decides it; queues the kernel call otherwise.
    void add(double x, double y, double shape_a, double shape_b, std::size_t slot,
             double* value) noexcept {
        if (std::isnan(x) || std::isnan(y) || std::isnan(shape_a) || std::isnan(shape_b)) {
            value[slot] = std::numeric_limits<double>::quiet_NaN();
        } else if (shape_a <= detail::ZERO_DOUBLE || shape_b <= detail::ZERO_DOUBLE ||
                   x <= detail::ZERO_DOUBLE) {
            value[slot] = detail::ZERO_DOUBLE;
        } else if (y <= detail::ZERO_DOUBLE) {
            value[slot] = detail::ONE;
        } else if (shape_a == shape_b && (x == y || x == detail::HALF)) {
            value[slot] = detail::HALF;
        } else if (x <= y) {
            px[np] = x;
            pidx[np++] = slot;
        } else {
            qx[nq] = y;
            qidx[nq++] = slot;
        }
    }

    void run(double shape_a, double shape_b, double* value) noexcept {
        if (np != 0) {
            detail::vector_beta_i(std::span<const double>{px.data(), np}, shape_a, shape_b,
                                  std::span<double>{pout.data(), np});
            for (std::size_t j = 0; j < np; ++j)
                value[pidx[j]] = pout[j];
        }
        if (nq != 0) {
            detail::vector_beta_q_x(std::span<const double>{qx.data(), nq}, shape_b, shape_a,
                                    std::span<double>{qout.data(), nq});
            for (std::size_t j = 0; j < nq; ++j)
                value[qidx[j]] = qout[j];
        }
        np = nq = 0;
    }
};

}  // namespace

void FDistribution::cdfKernel(const double* values, double* results, std::size_t count, double a,
                              double b, double d1, double d2, double /*log_beta_prefix*/) noexcept {
    // cdfImpl's branches, a block at a time, with the incomplete-beta calls handed to corvus as
    // spans. Two rounds: the forms each element needs first, then the survival-side form for the
    // elements cdfImpl would re-evaluate (a < 1 and the first value above 1/2).
    constexpr std::size_t kBlock = BetaPairBlock::kBlock;
    enum : unsigned char { kDone, kDirect, kComplement };
    std::array<FBetaArgs, kBlock> args;
    std::array<unsigned char, kBlock> form;
    std::array<double, kBlock> value;
    BetaPairBlock direct;      // beta_i_pair(y, ybar, a, b)
    BetaPairBlock complement;  // beta_i_pair(ybar, y, b, a)
    for (std::size_t start = 0; start < count; start += kBlock) {
        const std::size_t len = std::min(kBlock, count - start);
        for (std::size_t j = 0; j < len; ++j) {
            const double x = values[start + j];
            form[j] = kDone;
            if (std::isnan(x)) {
                value[j] = kNaN;
            } else if (x <= detail::ZERO_DOUBLE) {
                value[j] = detail::ZERO_DOUBLE;  // includes -inf
            } else if (x == kInf) {
                value[j] = detail::ONE;
            } else {
                args[j] = f_beta_args(x, d1, d2);
                if (args[j].extreme) {
                    value[j] = f_extreme_tails(args[j].log_r, x, a, b).cdf;
                } else if (f_y_below_switch(args[j], a, b) || b < detail::ONE) {
                    form[j] = kDirect;
                    direct.add(args[j].y, args[j].ybar, a, b, j, value.data());
                } else {
                    form[j] = kComplement;
                    complement.add(args[j].ybar, args[j].y, b, a, j, value.data());
                }
            }
        }
        direct.run(a, b, value.data());
        // The survival is the small side: cdfImpl's second call for those elements.
        if (a < detail::ONE) {
            for (std::size_t j = 0; j < len; ++j) {
                if (form[j] == kDirect && value[j] > detail::HALF) {
                    form[j] = kComplement;
                    complement.add(args[j].ybar, args[j].y, b, a, j, value.data());
                }
            }
        }
        complement.run(b, a, value.data());
        for (std::size_t j = 0; j < len; ++j)
            results[start + j] = form[j] == kComplement ? detail::ONE - value[j] : value[j];
    }
}

/// Which cost a batch pays at these parameters (dispatch_thresholds.h).
detail::CostKey FDistribution::costKey(detail::OperationType op) const noexcept {
    // The CDF kernels still change at shape 20, the densities at the Stirling switch.
    const double a = detail::HALF * getD1();
    const double b = detail::HALF * getD2();
    return {kDistributionType, op == detail::OperationType::CDF
                                   ? std::min(a, b) >= detail::STIRLING_PREFACTOR_SHAPE
                                   : detail::beta_density_uses_stirling(a, b)};
}

void FDistribution::getProbability(std::span<const double> values, std::span<double> results,
                                   const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::PDF,
        [](const FDistribution& dist, double value) { return dist.getProbability(value); },
        [](const FDistribution& dist, const double* vals, double* res, std::size_t count) {
            double a, b, d1, d2, c;
            dist.withCacheSnapshot([&] {
                a = dist.a_;
                b = dist.b_;
                d1 = dist.d1_;
                d2 = dist.d2_;
                c = dist.logPdfConst_;
            });
            pdfKernel(vals, res, count, a, b, d1, d2, c);
        },
        [](const FDistribution& dist, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double a, b, d1, d2, c;
            dist.withCacheSnapshot([&] {
                a = dist.a_;
                b = dist.b_;
                d1 = dist.d1_;
                d2 = dist.d2_;
                c = dist.logPdfConst_;
            });
            constexpr std::size_t CHUNK = 1024;
            ParallelUtils::parallelForSlices(
                count, CHUNK, detail::elementsPerHelperOf(dist, detail::OperationType::PDF),
                [&](std::size_t start, std::size_t len) {
                    pdfKernel(vals.data() + start, res.data() + start, len, a, b, d1, d2, c);
                });
        });
}

void FDistribution::getLogProbability(std::span<const double> values, std::span<double> results,
                                      const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::LOG_PDF,
        [](const FDistribution& dist, double value) { return dist.getLogProbability(value); },
        [](const FDistribution& dist, const double* vals, double* res, std::size_t count) {
            double a, b, d1, d2, c;
            dist.withCacheSnapshot([&] {
                a = dist.a_;
                b = dist.b_;
                d1 = dist.d1_;
                d2 = dist.d2_;
                c = dist.logPdfConst_;
            });
            logPdfKernel(vals, res, count, a, b, d1, d2, c);
        },
        [](const FDistribution& dist, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double a, b, d1, d2, c;
            dist.withCacheSnapshot([&] {
                a = dist.a_;
                b = dist.b_;
                d1 = dist.d1_;
                d2 = dist.d2_;
                c = dist.logPdfConst_;
            });
            constexpr std::size_t CHUNK = 1024;
            ParallelUtils::parallelForSlices(
                count, CHUNK, detail::elementsPerHelperOf(dist, detail::OperationType::LOG_PDF),
                [&](std::size_t start, std::size_t len) {
                    logPdfKernel(vals.data() + start, res.data() + start, len, a, b, d1, d2, c);
                });
        });
}

void FDistribution::getCumulativeProbability(std::span<const double> values,
                                             std::span<double> results,
                                             const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::CDF,
        [](const FDistribution& dist, double value) {
            return dist.getCumulativeProbability(value);
        },
        [](const FDistribution& dist, const double* vals, double* res, std::size_t count) {
            double a, b, d1, d2, pfx;
            dist.withCacheSnapshot([&] {
                a = dist.a_;
                b = dist.b_;
                d1 = dist.d1_;
                d2 = dist.d2_;
                pfx = dist.logBetaPrefix_;
            });
            cdfKernel(vals, res, count, a, b, d1, d2, pfx);
        },
        [](const FDistribution& dist, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double a, b, d1, d2, pfx;
            dist.withCacheSnapshot([&] {
                a = dist.a_;
                b = dist.b_;
                d1 = dist.d1_;
                d2 = dist.d2_;
                pfx = dist.logBetaPrefix_;
            });
            constexpr std::size_t CHUNK = 1024;
            ParallelUtils::parallelForSlices(
                count, CHUNK, detail::elementsPerHelperOf(dist, detail::OperationType::CDF),
                [&](std::size_t start, std::size_t len) {
                    cdfKernel(vals.data() + start, res.data() + start, len, a, b, d1, d2, pfx);
                });
        });
}

//==============================================================================
// 15. COMPARISON OPERATORS
//==============================================================================

bool FDistribution::operator==(const FDistribution& other) const {
    if (this == &other)
        return true;
    std::shared_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
    std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
    std::lock(lock1, lock2);
    return d1_ == other.d1_ && d2_ == other.d2_;
}

bool FDistribution::operator!=(const FDistribution& other) const {
    return !(*this == other);
}

//==============================================================================
// 16. STREAM OPERATORS
//==============================================================================

std::ostream& operator<<(std::ostream& os, const FDistribution& dist) {
    return os << dist.toString();
}

std::istream& operator>>(std::istream& is, FDistribution& dist) {
    const auto v = detail::readText<2>(is, "FDistribution", {"d1", "d2"});
    if (!v || dist.trySetParameters((*v)[0], (*v)[1]).isError())
        is.setstate(std::ios::failbit);
    return is;
}

//==============================================================================
// 20. PRIVATE CACHE MANAGEMENT
//==============================================================================

void FDistribution::updateCacheUnsafe() const noexcept {
    a_ = d1_ * detail::HALF;
    b_ = d2_ * detail::HALF;

    // The incomplete beta's hoisted prefactor constant; symmetric in (a, b), so both
    // incomplete-beta branches in cdfImpl/sfImpl reuse this one value.
    // logPdfImpl's shape constant: −log B(a, b) below shape 20, the Stirling form's above (M1 seam
    // hunt). d1 and d2 enter through r. The same call with the same arguments, so it is made once.
    logPdfConst_ = detail::beta_prefactor_constant(a_, b_);
    logBetaPrefix_ = logPdfConst_;

    // Keep the Beta delegate in sync (used by sample()). beta_ owns its own
    // mutex, independent of ours; it is private so no external thread can be
    // holding it.
    (void)beta_.trySetParameters(a_, b_);

    cache_valid_ = true;
    cacheValidAtomic_.store(true, std::memory_order_release);
}

}  // namespace stats
