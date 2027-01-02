#include "libstats/distributions/weibull.h"

#include "batch_kernels.h"
#include "batch_scratch.h"
#include "libstats/common/cpu_detection_fwd.h"
#include "libstats/common/distribution_impl_common.h"  // SIMD + parallel (AQ-7)
#include "libstats/core/dispatch_thresholds.h"
#include "libstats/core/dispatch_utils.h"
#include "libstats/core/math_utils.h"
#include "libstats/core/parallel_batch_fit.h"
#include "power_law_quantile.h"
#include "text_format.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace stats {

namespace {

// Central moments over powers of the mean, as series in e = 1/k: variance/mean² = e²·P2(e), third
// e³·P3(e), fourth e⁴·P4(e). Formed from Γ(1 + n/k), all near 1, they cancel to those orders: the
// kurtosis was 20% off at k = 1e4 and the variance negative at k = 1e13. Thirty terms reach 1e-17
// relative from k = 16. Coefficients: scripts/gen_weibull_moment_series.py.
constexpr double kMomentSeriesShape = 16.0;
constexpr std::array<double, 30> kMoment2 = {
    1.6449340668482264, -2.4041138063191885, 5.141035360127907, -10.176175231454812,
    20.375465474724987, -40.743987816707964, 81.48792393561038, -162.9749962158658,
    325.94955505023,    -651.8988001260199,  1303.797396075081, -2607.5946557735665,
    5215.189220671365,  -10430.378380759998, 20860.75672113352, -41721.51341534338,
    83443.02681273794,  -166886.0536135101,  333772.107219043,  -667544.214432768,
    1335088.4288619906, -2670176.857721618,  5340353.71544166,  -10680707.43088227,
    21361414.86176384,  -42722829.72352721,  85445659.4470541,  -170891318.894108,
    341782637.7882159,  -683565275.5764316,
};
constexpr std::array<double, 30> kMoment3 = {
    -2.4041138063191885, 17.85833335623378,  -66.69931095965242,  232.3896571292965,
    -758.0400849266214,  2397.31434736477,   -7437.301074340566,  22802.36457149247,
    -69387.18212164848,  210120.620475257,   -634278.3146137745,  1910665.3202771668,
    -5747652.916696094,  17274266.96746622,  -51885408.79581522,  155781429.36251712,
    -467594674.82019025, 1403284769.0996883, -4210855753.338122,  12634570087.233753,
    -37907715818.851974, 113731158424.92528, -341209496992.61646, 1023660534085.1833,
    -3071045687977.6978, 9213265234638.607,  -27640052044218.676, 82920668811599.48,
    -248763031790191.97, 746291146077622.9,
};
constexpr std::array<double, 30> kMoment4 = {
    14.611363655100366,      -120.95548885758441,    764.208674359849,
    -3980.853143955183,      18973.252883647772,     -85499.57900926215,
    371795.8864453327,       -1578486.464255545,     6591689.094513316,
    -27207633.310941048,     111368446.13826104,     -453118060.1511877,
    1835466103.85382,        -7410968020.717287,     29851426844.34226,
    -120028859424.4942,      481985869172.21704,     -1933556721488.5476,
    7751070520674.08,        -31054820786848.203,    124370914858858.8,
    -497938585766392.94,     1993119184449373.5,     -7976571386727469.0,
    3.1918569743252016e+16,  -1.277111320611315e+17, 5.1095508850707936e+17,
    -2.0441520368123267e+18, 8.177603199594008e+18,  -3.2713397963395445e+19,
};

[[nodiscard]] double momentSeries(const std::array<double, 30>& c, double e) noexcept {
    double sum = detail::ZERO_DOUBLE;
    for (std::size_t i = c.size(); i-- > 0;)
        sum = sum * e + c[i];
    return sum;
}
// PARALLEL runs the batch kernel over slices of this many elements (#191).
constexpr std::size_t kBatchSlice = 1024;
}  // namespace

namespace {
// logpdf at the support boundary x = 0, the limit by shape (#161): +inf for k < 1, c for k = 1
// (the exponential density; c = log(k/λ) is exactly −log(λ) there), −∞ for k > 1. The
// shape test is exact, as Gamma's is: Weibull(1 + 1e-9) has pdf(0) = 0, not 1/λ. pdf is exp of
// this, so the scalar and every batch path compute the same bits from the cached constants.
inline double logDensityAtZero(double shape_minus1, double log_norm_const) noexcept {
    if (shape_minus1 < 0.0)
        return std::numeric_limits<double>::infinity();
    if (shape_minus1 == 0.0)
        return log_norm_const;
    return -std::numeric_limits<double>::infinity();
}

// Where the log-density formula c + (k−1)·log(x/λ) − (x/λ)^k can be evaluated. x < 0 is outside the
// support; x = 0 is the boundary, where the log is −inf (logDensityAtZero gives its value); at
// x = +inf the sum is inf − inf = NaN, so it takes its limit instead (#164). NaN is not outside and
// propagates through the formula.
constexpr detail::SupportRange densityRange(double out) noexcept {
    return {std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::max(), out};
}

// From k = 2^53, where k − 1 = k, log f = log k − log x + (t − e^t) with t = k·log(x/λ): past
// the overflow of e^t, t itself can overflow, and the density formula is then inf − inf
// (Weibull(DBL_MAX, 1) was NaN at 1e300, #315).
constexpr double kHugeShape = 0x1p53;

// log(x/λ) for x > 0. log x − log λ cancels, and the shape multiplies its error: 2.5e-10 relative
// in a CDF at k = 1e5, λ = 1e5. Near λ, where a large shape puts the data, x − λ is exact and
// log1p((x − λ)/λ) keeps every digit; below kNearRatioShape the rounding of x/λ is harmless. The
// difference of the logs is left for the ratios outside double's range, where it cannot cancel.
constexpr double kNearRatioShape = 16.0;

[[nodiscard]] inline bool nearScale(double x, double scale) noexcept {
    return x >= detail::HALF * scale && detail::HALF * x <= scale;
}

[[nodiscard]] inline double weibullLogRatio(double x, double shape, double scale) noexcept {
    if (shape >= kNearRatioShape && nearScale(x, scale))
        return std::log1p((x - scale) / scale);
    const double r = x / scale;
    if (r >= std::numeric_limits<double>::min() && r <= std::numeric_limits<double>::max())
        return std::log(r);
    return std::log(x) - std::log(scale);
}

// The same for a batch. Outside x > 0 the result is an ordinary number or NaN, for the caller to
// settle.
//
// The elements off the vector path are rare, so each loop that recomputes them runs only if a
// count, which the compiler vectorizes, finds one.
void weibullLogRatioBatch(const double* x, double* r, std::size_t n, double shape,
                          double scale) noexcept {
    constexpr double kMin = std::numeric_limits<double>::min();
    constexpr double kMax = std::numeric_limits<double>::max();
    if (shape >= kNearRatioShape) {
        detail::batchKernels().shift_divide(
            x, r, n, -scale, scale,
            {detail::HALF * scale, std::min(detail::TWO * scale, kMax), detail::ZERO_DOUBLE});
        arch::simd::VectorOps::vector_log1p(r, r, n);
        const double near_low = detail::HALF * scale;
        const double near_high = std::min(detail::TWO * scale, kMax);
        std::int64_t far = 0;
        for (std::size_t i = 0; i < n; ++i)
            far += static_cast<std::int64_t>(x[i] < near_low) | (x[i] > near_high);
        for (std::size_t i = 0; far > 0 && i < n; ++i) {
            if (x[i] > detail::ZERO_DOUBLE && !nearScale(x[i], scale))
                r[i] = weibullLogRatio(x[i], shape, scale);
        }
        return;
    }
    detail::batchKernels().shift_divide(x, r, n, -detail::ZERO_DOUBLE, scale,
                                        {std::numeric_limits<double>::denorm_min(),
                                         std::numeric_limits<double>::infinity(), detail::ONE});
    // Ratios outside the normal range take the scalar form. Few scales can give one.
    const double low = detail::TWO * kMin * scale;
    const double high = detail::HALF * kMax * scale;
    arch::simd::VectorOps::vector_log(r, r, n);
    std::int64_t outside = 0;
    for (std::size_t i = 0; i < n; ++i)
        outside += static_cast<std::int64_t>(x[i] < low) | (x[i] > high);
    for (std::size_t i = 0; outside > 0 && i < n; ++i) {
        if ((x[i] > detail::ZERO_DOUBLE && x[i] < low) || x[i] > high)
            r[i] = weibullLogRatio(x[i], shape, scale);
    }
}

[[nodiscard]] inline double weibullLogDensityHugeShape(double x, double shape,
                                                       double scale) noexcept {
    if (x <= 0.0 || x == std::numeric_limits<double>::infinity())
        return -std::numeric_limits<double>::infinity();
    const double t = shape * weibullLogRatio(x, shape, scale);
    if (t > 1000.0)  // e^t overflows, and t itself may
        return -std::numeric_limits<double>::infinity();
    return (std::log(shape) - std::log(x)) + (t - std::exp(t));
}

// CDF at x > 0: −expm1(−(x/λ)^k). The form 1 − exp(−(x/λ)^k) cancelled in the lower tail, to
// exactly 0 below (x/λ)^k = ε/2 (CDF(4.6e-14) = 0 for k = 1.5, λ = 1, not 1e-20) and 8e-4
// relative at 1e-15.
[[nodiscard]] inline double weibullCdf(double x, double shape, double scale) noexcept {
    return -std::expm1(-std::exp(shape * weibullLogRatio(x, shape, scale)));
}
}  // namespace

//==============================================================================
// 1. CONSTRUCTORS AND DESTRUCTOR
//==============================================================================

WeibullDistribution::WeibullDistribution(double shape, double scale)
    : DistributionBase(), shape_(shape), scale_(scale) {
    validateParameters(shape, scale);
    updateCacheUnsafe();
}

WeibullDistribution::WeibullDistribution(const WeibullDistribution& other)
    : DistributionBase(other) {
    std::shared_lock<std::shared_mutex> lock(other.cache_mutex_);
    shape_ = other.shape_;
    scale_ = other.scale_;
    logShape_ = other.logShape_;
    logScale_ = other.logScale_;
    shapeMinus1_ = other.shapeMinus1_;
    logNormConst_ = other.logNormConst_;
    mean_ = other.mean_;
    variance_ = other.variance_;
    isExponential_ = other.isExponential_;
}

WeibullDistribution& WeibullDistribution::operator=(const WeibullDistribution& other) {
    if (this != &other) {
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        shape_ = other.shape_;
        scale_ = other.scale_;
        logShape_ = other.logShape_;
        logScale_ = other.logScale_;
        shapeMinus1_ = other.shapeMinus1_;
        logNormConst_ = other.logNormConst_;
        mean_ = other.mean_;
        variance_ = other.variance_;
        isExponential_ = other.isExponential_;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
    }
    return *this;
}

WeibullDistribution::WeibullDistribution(WeibullDistribution&& other) noexcept
    : DistributionBase(std::move(other)) {
    shape_ = other.shape_;
    scale_ = other.scale_;
    logShape_ = other.logShape_;
    logScale_ = other.logScale_;
    shapeMinus1_ = other.shapeMinus1_;
    logNormConst_ = other.logNormConst_;
    mean_ = other.mean_;
    variance_ = other.variance_;
    isExponential_ = other.isExponential_;
    other.shape_ = detail::ONE;
    other.scale_ = detail::ONE;
    other.cache_valid_ = false;
    other.cacheValidAtomic_.store(false, std::memory_order_release);
}

WeibullDistribution& WeibullDistribution::operator=(WeibullDistribution&& other) noexcept {
    if (this != &other) {
        // Both locks, as copy-assignment takes, in std::lock order; the source is written, so
        // exclusively (#184).
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::unique_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        shape_ = other.shape_;
        scale_ = other.scale_;
        logShape_ = other.logShape_;
        logScale_ = other.logScale_;
        shapeMinus1_ = other.shapeMinus1_;
        logNormConst_ = other.logNormConst_;
        mean_ = other.mean_;
        variance_ = other.variance_;
        isExponential_ = other.isExponential_;
        other.shape_ = detail::ONE;
        other.scale_ = detail::ONE;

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

WeibullDistribution WeibullDistribution::createUnchecked(double shape, double scale) noexcept {
    return WeibullDistribution(shape, scale, true);
}

WeibullDistribution::WeibullDistribution(double shape, double scale,
                                         bool /*bypassValidation*/) noexcept
    : DistributionBase(), shape_(shape), scale_(scale) {
    updateCacheUnsafe();
}

//==============================================================================
// 3. PARAMETER GETTERS AND SETTERS
//==============================================================================

void WeibullDistribution::setShape(double shape) {
    // Acquire lock first, then validate against scale_ member to eliminate
    // the TOCTOU window where a concurrent setScale() could change scale_
    // between validateParameters() and the unique_lock acquisition.
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(shape, scale_);
    shape_ = shape;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void WeibullDistribution::setScale(double scale) {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(shape_, scale);
    scale_ = scale;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void WeibullDistribution::setParameters(double shape, double scale) {
    validateParameters(shape, scale);
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    shape_ = shape;
    scale_ = scale;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

double WeibullDistribution::getMean() const {
    double m;
    withCacheSnapshot([&] { m = mean_; });
    return m;
}

double WeibullDistribution::getVariance() const {
    double v;
    withCacheSnapshot([&] { v = variance_; });
    return v;
}

// Skewness and kurtosis are scale-free, so they are formed from g_n = Γ(1 + n/k) alone (DH3):
// λ³·num/var^{3/2} and λ⁴·m4/var² overflowed or underflowed in λ^n and var (Weibull(2, 1e200)
// gave NaN, Weibull(0.05, 1e-100) a kurtosis of −3, λ⁴ = 0). Where the largest g_n overflows
// (k below 3/171 for the skewness, 4/171 for the kurtosis: Weibull(0.02, 1) gave NaN for a
// finite 2.4e33), each is formed in log space as the ratio of its leading term,
// e^{L_n − (n/2)·L2} with L_n = lgamma(1 + n/k), times the remaining terms over it, each
// e^{(sum of L) − L_n} ≤ 1 by the log-convexity of Γ.
double WeibullDistribution::getSkewness() const {
    double k;
    withCacheSnapshot([&] { k = shape_; });
    if (k >= kMomentSeriesShape) {
        const double p2 = momentSeries(kMoment2, detail::ONE / k);
        return momentSeries(kMoment3, detail::ONE / k) / (p2 * std::sqrt(p2));
    }
    const double l1 = detail::lgamma(detail::ONE + detail::ONE / k);
    const double l2 = detail::lgamma(detail::ONE + detail::TWO / k);
    const double l3 = detail::lgamma(detail::ONE + detail::THREE / k);
    const double g3 = std::exp(l3);
    if (!std::isfinite(g3)) {
        const double num = detail::ONE - detail::THREE * std::exp(l1 + l2 - l3) +
                           detail::TWO * std::exp(detail::THREE * l1 - l3);
        const double v = -std::expm1(detail::TWO * l1 - l2);
        return std::exp(l3 - 1.5 * l2) * num / (v * std::sqrt(v));
    }
    const double g1 = std::exp(l1);
    const double g2 = std::exp(l2);
    const double var_raw = g2 - g1 * g1;
    if (var_raw <= detail::ZERO)
        return detail::ZERO_DOUBLE;
    const double num = g3 - detail::THREE * g1 * g2 + detail::TWO * g1 * g1 * g1;
    return num / (var_raw * std::sqrt(var_raw));
}

double WeibullDistribution::getKurtosis() const {
    double k;
    withCacheSnapshot([&] { k = shape_; });
    if (k >= kMomentSeriesShape) {
        const double p2 = momentSeries(kMoment2, detail::ONE / k);
        return momentSeries(kMoment4, detail::ONE / k) / (p2 * p2) - detail::THREE;
    }
    const double l1 = detail::lgamma(detail::ONE + detail::ONE / k);
    const double l2 = detail::lgamma(detail::ONE + detail::TWO / k);
    const double l3 = detail::lgamma(detail::ONE + detail::THREE / k);
    const double l4 = detail::lgamma(detail::ONE + detail::FOUR / k);
    const double g4 = std::exp(l4);
    if (!std::isfinite(g4)) {
        const double m4 = detail::ONE - detail::FOUR * std::exp(l3 + l1 - l4) +
                          detail::SIX * std::exp(l2 + detail::TWO * l1 - l4) -
                          detail::THREE * std::exp(detail::FOUR * l1 - l4);
        const double v = -std::expm1(detail::TWO * l1 - l2);
        return std::exp(l4 - detail::TWO * l2) * m4 / (v * v) - detail::THREE;
    }
    const double g1 = std::exp(l1);
    const double g2 = std::exp(l2);
    const double g3 = std::exp(l3);
    const double var_raw = g2 - g1 * g1;
    if (var_raw <= detail::ZERO)
        return detail::ZERO_DOUBLE;
    // Raw fourth central moment (λ-normalised) / normalised-variance² − 3
    const double m4 = (g4 - detail::FOUR * g3 * g1 + detail::SIX * g2 * g1 * g1 -
                       detail::THREE * g1 * g1 * g1 * g1);
    return m4 / (var_raw * var_raw) - detail::THREE;
}

//==============================================================================
// 4. RESULT-BASED SETTERS
//==============================================================================

VoidResult WeibullDistribution::trySetShape(double shape) noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateWeibullParameters(shape, scale_);
    if (v.isError())
        return v;
    shape_ = shape;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult WeibullDistribution::trySetScale(double scale) noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateWeibullParameters(shape_, scale);
    if (v.isError())
        return v;
    scale_ = scale;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult WeibullDistribution::trySetParameters(double shape, double scale) noexcept {
    auto v = validateWeibullParameters(shape, scale);
    if (v.isError())
        return v;
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    shape_ = shape;
    scale_ = scale;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult WeibullDistribution::validateCurrentParameters() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return validateWeibullParameters(shape_, scale_);
}

//==============================================================================
// 5. CORE PROBABILITY METHODS
//==============================================================================

double WeibullDistribution::getProbability(double x) const {
    if (x < detail::ZERO_DOUBLE || x == std::numeric_limits<double>::infinity())
        return detail::ZERO_DOUBLE;

    double k, sc, km1, lnc;
    withCacheSnapshot([&] {
        k = shape_;
        sc = scale_;
        km1 = shapeMinus1_;
        lnc = logNormConst_;
    });
    if (x == detail::ZERO_DOUBLE)
        return std::exp(logDensityAtZero(km1, lnc));
    if (k >= kHugeShape)
        return std::exp(weibullLogDensityHugeShape(x, k, sc));
    const double z = weibullLogRatio(x, k, sc);
    return std::exp(lnc + km1 * z - std::exp(k * z));
}

double WeibullDistribution::getLogProbability(double x) const {
    if (x < detail::ZERO_DOUBLE || x == std::numeric_limits<double>::infinity())
        return detail::NEGATIVE_INFINITY;

    double k, sc, km1, lnc;
    withCacheSnapshot([&] {
        k = shape_;
        sc = scale_;
        km1 = shapeMinus1_;
        lnc = logNormConst_;
    });
    if (x == detail::ZERO_DOUBLE)
        return logDensityAtZero(km1, lnc);
    if (k >= kHugeShape)
        return weibullLogDensityHugeShape(x, k, sc);
    const double z = weibullLogRatio(x, k, sc);
    return lnc + km1 * z - std::exp(k * z);
}

double WeibullDistribution::getCumulativeProbability(double x) const {
    if (x <= detail::ZERO_DOUBLE)
        return detail::ZERO_DOUBLE;

    double k, sc;
    withCacheSnapshot([&] {
        k = shape_;
        sc = scale_;
    });
    return weibullCdf(x, k, sc);
}

double WeibullDistribution::getSurvival(double x) const {
    // S(x) = exp(−(x/λ)^k), the complement weibullCdf forms with expm1 (AR A11).
    if (std::isnan(x))
        return x;
    if (x <= detail::ZERO_DOUBLE)
        return detail::ONE;
    double k, sc;
    withCacheSnapshot([&] {
        k = shape_;
        sc = scale_;
    });
    return std::exp(-std::exp(k * weibullLogRatio(x, k, sc)));
}

double WeibullDistribution::getQuantile(double p) const {
    if (std::isnan(p))
        return std::numeric_limits<double>::quiet_NaN();  // NaN in, NaN out (AR D3)
    if (p < detail::ZERO_DOUBLE || p > detail::ONE) {
        throw std::invalid_argument("Probability must be in [0, 1] for Weibull distribution");
    }
    if (p == detail::ZERO_DOUBLE)
        return detail::ZERO_DOUBLE;
    if (p == detail::ONE)
        return std::numeric_limits<double>::infinity();

    double sc, k;
    withCacheSnapshot([&] {
        sc = scale_;
        k = shape_;
    });
    // Q(p) = λ · (−log(1−p))^(1/k)
    return detail::scaled_root(sc, -std::log1p(-p), k);
}

double WeibullDistribution::sample(std::mt19937& rng) const {
    double k, lam;
    withCacheSnapshot([&] {
        k = shape_;
        lam = scale_;
    });
    std::weibull_distribution<double> dist(k, lam);
    return dist(rng);
}

std::vector<double> WeibullDistribution::sample(std::mt19937& rng, size_t n) const {
    std::vector<double> samples;
    samples.reserve(n);

    double k, lam;
    withCacheSnapshot([&] {
        k = shape_;
        lam = scale_;
    });

    std::weibull_distribution<double> dist(k, lam);
    for (size_t i = 0; i < n; ++i)
        samples.push_back(dist(rng));
    return samples;
}

//==============================================================================
// 6. DISTRIBUTION MANAGEMENT
//==============================================================================

namespace {

/// Seed for Weibull k from the spread of log x: Var[log X] = π²/(6k²), so k ≈ π/(√6·sd(log x)).
/// Scale-free (the method-of-moments seed from Σx and Σx² under- or overflowed with the data
/// scale, DH2 F2). Requires sd_log > 0.
double weibull_log_k_init(double sd_log) noexcept {
    const double k_est = detail::PI / (std::sqrt(detail::SIX) * sd_log);
    return std::max(detail::MIN_DISTRIBUTION_PARAMETER,
                    std::min(k_est, detail::MAX_DISTRIBUTION_PARAMETER));
}

/// Newton–Raphson on the Weibull profile score for k.
///
/// Profile score: g(k) = E_k[log x] − 1/k − s̄ = 0
///   where E_k[log x] = Σ(xᵢ^k · log xᵢ) / Σ(xᵢ^k) and s̄ = mean(log xᵢ).
/// Derivative: g'(k) = Var_k[log x] + 1/k² > 0 always (Newton always converges).
/// After convergence: λ̂ = (Σxᵢ^k / n)^(1/k).
///
/// The score is invariant to a shift of log x (a rescaling of the data), so the caller passes
/// log(xᵢ / max x) ≤ 0: every xᵢ^k is then in (0, 1], the largest exactly 1, and the sums cannot
/// overflow or vanish whatever the data scale (DH2 F2). The λ̂ returned is in the same units,
/// i.e. λ̂ / max x.
///
/// @return {k, lambda} pair
std::pair<double, double> weibull_mle_newton(const std::vector<double>& log_x,
                                             const std::vector<double>& log_x2, double n,
                                             double s_bar, double k_init) noexcept {
    const std::size_t sz = log_x.size();
    double k = k_init;

    for (int iter = 0; iter < 100; ++iter) {
        double s0 = detail::ZERO_DOUBLE;  // Σ xᵢ^k
        double s1 = detail::ZERO_DOUBLE;  // Σ xᵢ^k · log xᵢ
        double s2 = detail::ZERO_DOUBLE;  // Σ xᵢ^k · (log xᵢ)²
        for (std::size_t i = 0; i < sz; ++i) {
            const double xk = std::exp(k * log_x[i]);
            s0 += xk;
            s1 += xk * log_x[i];
            s2 += xk * log_x2[i];
        }
        if (s0 <= detail::ZERO)
            break;

        const double c1 = s1 / s0;             // E_k[log x]
        const double var = s2 / s0 - c1 * c1;  // Var_k[log x] ≥ 0
        const double g = c1 - detail::ONE / k - s_bar;
        const double gp = var + detail::ONE / (k * k);  // always > 0
        if (gp <= detail::ZERO)
            break;

        const double dk = g / gp;
        k -= dk;
        if (k <= detail::ZERO)
            k = detail::MIN_DISTRIBUTION_PARAMETER;
        if (std::fabs(dk) < 1e-11 * k)
            break;
    }

    // λ̂ = (Σxᵢ^k / n)^(1/k); s0f ≥ 1 for the shifted logs, so the quotient is defined.
    double s0f = detail::ZERO_DOUBLE;
    for (std::size_t i = 0; i < sz; ++i)
        s0f += std::exp(k * log_x[i]);
    const double lambda = std::exp(std::log(s0f / n) / k);
    return {k, lambda};
}

}  // anonymous namespace

void WeibullDistribution::fit(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument("Cannot fit distribution to empty data");
    }

    // Everything is formed on log(x / max x) (DH2 F2): the profile score is shift-invariant in
    // log x, so the fit is invariant to the data scale across the finite range, and λ̂ is
    // restored as max x · λ̂'. The seed comes from the spread of log x.
    std::vector<double> log_x;
    log_x.reserve(values.size());
    double x_max = detail::ZERO_DOUBLE;
    for (double v : values) {
        if (v <= detail::ZERO_DOUBLE || !std::isfinite(v)) {
            throw std::invalid_argument(
                "Weibull distribution requires strictly positive finite values");
        }
        log_x.push_back(std::log(v));
        x_max = std::max(x_max, v);
    }
    const double log_max = std::log(x_max);

    const double n = static_cast<double>(log_x.size());
    double sum_log = detail::ZERO_DOUBLE;
    for (double& l : log_x) {
        l -= log_max;
        sum_log += l;
    }
    const double s_bar = sum_log / n;
    std::vector<double> log_x2;
    log_x2.reserve(log_x.size());
    double ss_log = detail::ZERO_DOUBLE;
    for (const double l : log_x) {
        log_x2.push_back(l * l);
        ss_log += (l - s_bar) * (l - s_bar);
    }
    const double sd_log = std::sqrt(ss_log / n);
    if (!(sd_log > detail::ZERO_DOUBLE)) {
        // Every value equal: the shape is unbounded above and the likelihood has no maximum.
        // An exception, not a default (the #207 class).
        throw std::invalid_argument(
            "Weibull fit requires at least two distinct values: the shape is undefined for "
            "constant data");
    }

    const auto [k, lambda_scaled] =
        weibull_mle_newton(log_x, log_x2, n, s_bar, weibull_log_k_init(sd_log));
    const double lambda = lambda_scaled * x_max;  // λ̂' · max x

    // λ̂ is positive and finite wherever the data are: no magnitude bound on it (detail::ZERO,
    // 1e-30, rejected every fit at a scale below it).
    if (std::isfinite(k) && std::isfinite(lambda) && k > detail::ZERO_DOUBLE &&
        lambda > detail::ZERO_DOUBLE && k < detail::MAX_DISTRIBUTION_PARAMETER) {
        setParameters(k, lambda);
    } else {
        throw std::runtime_error("Weibull MLE did not converge to a valid estimate");
    }
}

void WeibullDistribution::parallelBatchFit(const std::vector<std::vector<double>>& datasets,
                                           std::vector<WeibullDistribution>& results) {
    detail::batchFitParallel(datasets, results);
}

void WeibullDistribution::reset() noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    shape_ = detail::ONE;
    scale_ = detail::ONE;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

std::string WeibullDistribution::toString() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return detail::writeText("WeibullDistribution", {{"shape", shape_}, {"scale", scale_}});
}

//==============================================================================
// 12. DISTRIBUTION-SPECIFIC UTILITY METHODS
//==============================================================================

double WeibullDistribution::getMode() const {
    double k, sc;
    withCacheSnapshot([&] {
        k = shape_;
        sc = scale_;
    });
    if (k <= detail::ONE)
        return detail::ZERO_DOUBLE;
    return sc * std::pow((k - detail::ONE) / k, detail::ONE / k);
}

double WeibullDistribution::getMedian() const {
    double sc, k;
    withCacheSnapshot([&] {
        sc = scale_;
        k = shape_;
    });
    // λ·(ln 2)^(1/k)
    return detail::scaled_root(sc, detail::LN2, k);
}

double WeibullDistribution::getEntropy() const {
    double k, ls, lk;
    withCacheSnapshot([&] {
        k = shape_;
        ls = logScale_;
        lk = logShape_;
    });
    // H = γ·(1 − 1/k) + log(λ/k) + 1
    return detail::EULER_MASCHERONI * (detail::ONE - detail::ONE / k) + ls - lk + detail::ONE;
}

//==============================================================================
// 13. SMART AUTO-DISPATCH BATCH OPERATIONS
//==============================================================================

void WeibullDistribution::getProbability(std::span<const double> values, std::span<double> results,
                                         const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::PDF,
        [](const WeibullDistribution& d, double x) { return d.getProbability(x); },
        [](const WeibullDistribution& d, const double* vals, double* res, size_t count) {
            double k, sc, km1, lnc;
            d.withCacheSnapshot([&] {
                k = d.shape_;
                sc = d.scale_;
                km1 = d.shapeMinus1_;
                lnc = d.logNormConst_;
            });
            d.getProbabilityBatchUnsafeImpl(vals, res, count, k, sc, km1, lnc);
        },
        [](const WeibullDistribution& d, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double k, sc, km1, lnc;
            d.withCacheSnapshot([&] {
                k = d.shape_;
                sc = d.scale_;
                km1 = d.shapeMinus1_;
                lnc = d.logNormConst_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::PDF),
                [&](std::size_t start, std::size_t len) {
                    d.getProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len, k,
                                                    sc, km1, lnc);
                });
        });
}

void WeibullDistribution::getLogProbability(std::span<const double> values,
                                            std::span<double> results,
                                            const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::LOG_PDF,
        [](const WeibullDistribution& d, double x) { return d.getLogProbability(x); },
        [](const WeibullDistribution& d, const double* vals, double* res, size_t count) {
            double k, sc, km1, lnc;
            d.withCacheSnapshot([&] {
                k = d.shape_;
                sc = d.scale_;
                km1 = d.shapeMinus1_;
                lnc = d.logNormConst_;
            });
            d.getLogProbabilityBatchUnsafeImpl(vals, res, count, k, sc, km1, lnc);
        },
        [](const WeibullDistribution& d, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double k, sc, km1, lnc;
            d.withCacheSnapshot([&] {
                k = d.shape_;
                sc = d.scale_;
                km1 = d.shapeMinus1_;
                lnc = d.logNormConst_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::LOG_PDF),
                [&](std::size_t start, std::size_t len) {
                    d.getLogProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                       k, sc, km1, lnc);
                });
        });
}

void WeibullDistribution::getCumulativeProbability(std::span<const double> values,
                                                   std::span<double> results,
                                                   const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::CDF,
        [](const WeibullDistribution& d, double x) { return d.getCumulativeProbability(x); },
        [](const WeibullDistribution& d, const double* vals, double* res, size_t count) {
            double sc, k;
            d.withCacheSnapshot([&] {
                sc = d.scale_;
                k = d.shape_;
            });
            d.getCumulativeProbabilityBatchUnsafeImpl(vals, res, count, sc, k);
        },
        [](const WeibullDistribution& d, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double sc, k;
            d.withCacheSnapshot([&] {
                sc = d.scale_;
                k = d.shape_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::CDF),
                [&](std::size_t start, std::size_t len) {
                    d.getCumulativeProbabilityBatchUnsafeImpl(vals.data() + start,
                                                              res.data() + start, len, sc, k);
                });
        });
}

//==============================================================================
// 14. EXPLICIT STRATEGY BATCH OPERATIONS
//==============================================================================

//==============================================================================
// 15. COMPARISON OPERATORS
//==============================================================================

bool WeibullDistribution::operator==(const WeibullDistribution& other) const {
    // d == d would lock the same shared_mutex twice from one thread (undefined).
    if (this == &other)
        return true;
    std::shared_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
    std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
    std::lock(lock1, lock2);
    return shape_ == other.shape_ && scale_ == other.scale_;
}

bool WeibullDistribution::operator!=(const WeibullDistribution& other) const {
    return !(*this == other);
}

//==============================================================================
// 16. STREAM OPERATORS
//==============================================================================

std::ostream& operator<<(std::ostream& os, const WeibullDistribution& d) {
    return os << d.toString();
}

std::istream& operator>>(std::istream& is, WeibullDistribution& d) {
    const auto v = detail::readText<2>(is, "WeibullDistribution", {"shape", "scale"});
    if (!v || d.trySetParameters((*v)[0], (*v)[1]).isError())
        is.setstate(std::ios::failbit);
    return is;
}

//==============================================================================
// 18. PRIVATE BATCH IMPLEMENTATION METHODS
//
// Compute+fixup pattern: SIMD runs over the full array assuming x > 0.
// A scalar fixup pass at the end handles x <= 0.
//
// LogPDF (one temp buffer):
//   temp    = z = log(x/λ)                [weibullLogRatioBatch]
//   results = k·z                         [shift_scale]
//   results = exp(k·z) = (x/λ)^k          [vector_exp]
//   results = (k−1)·z − (x/λ)^k + log(k/λ)   [weibull_log_density]
//
// PDF: append vector_exp.
//
// CDF (no temp buffer):
//   results = log(x/λ)                    [weibullLogRatioBatch]
//   results = k·log(x/λ)                  [shift_scale]
//   results = (x/λ)^k                     [vector_exp]
//   results = −(x/λ)^k                    [scalar_multiply(−1)]
//   results = 1 − exp(−(x/λ)^k)           [vector_expm1, shift_scale(−1)]
//==============================================================================

void WeibullDistribution::getProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double cached_shape,
    double cached_scale, double cached_shape_minus1, double cached_log_norm_const) const noexcept {
    if (cached_shape >= kHugeShape) {
        for (std::size_t i = 0; i < count; ++i)
            results[i] =
                std::exp(weibullLogDensityHugeShape(values[i], cached_shape, cached_scale));
        return;
    }
    // Longer calls run a chunk at a time, so the temporary below fits on the stack and no call
    // allocates (batch_scratch.h); each chunk takes this same path.
    if (count > detail::batch_scratch::kChunkCapacity) {
        detail::batch_scratch::forEachChunk(count, [&](std::size_t off, std::size_t n) {
            getProbabilityBatchUnsafeImpl(values + off, results + off, n, cached_shape,
                                          cached_scale, cached_shape_minus1, cached_log_norm_const);
        });
        return;
    }
    alignas(64) double z[detail::batch_scratch::kChunkCapacity];
    weibullLogRatioBatch(values, z, count, cached_shape, cached_scale);
    detail::batchKernels().shift_scale(z, values, results, count, -detail::ZERO_DOUBLE,
                                       cached_shape, densityRange(detail::ZERO_DOUBLE));
    arch::simd::VectorOps::vector_exp(results, results, count);
    detail::batchKernels().weibull_log_density(
        results, z, values, results, count, cached_shape_minus1, cached_log_norm_const,
        detail::ZERO_DOUBLE, densityRange(detail::ZERO_DOUBLE));
    arch::simd::VectorOps::vector_exp(results, results, count);
    detail::batchKernels().settle(results, values, results, count,
                                  densityRange(detail::ZERO_DOUBLE));
    // The density at 0 is itself 0 for shape > 1; otherwise look for x = 0.
    if (cached_shape_minus1 <= detail::ZERO_DOUBLE) {
        const double at_zero =
            std::exp(logDensityAtZero(cached_shape_minus1, cached_log_norm_const));
        for (std::size_t i = 0; i < count; ++i) {
            if (values[i] == detail::ZERO_DOUBLE)
                results[i] = at_zero;
        }
    }
}

void WeibullDistribution::getLogProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double cached_shape,
    double cached_scale, double cached_shape_minus1, double cached_log_norm_const) const noexcept {
    if (cached_shape >= kHugeShape) {
        for (std::size_t i = 0; i < count; ++i)
            results[i] = weibullLogDensityHugeShape(values[i], cached_shape, cached_scale);
        return;
    }
    // Longer calls run a chunk at a time, so the temporary below fits on the stack and no call
    // allocates (batch_scratch.h); each chunk takes this same path.
    if (count > detail::batch_scratch::kChunkCapacity) {
        detail::batch_scratch::forEachChunk(count, [&](std::size_t off, std::size_t n) {
            getLogProbabilityBatchUnsafeImpl(values + off, results + off, n, cached_shape,
                                             cached_scale, cached_shape_minus1,
                                             cached_log_norm_const);
        });
        return;
    }
    alignas(64) double z[detail::batch_scratch::kChunkCapacity];
    weibullLogRatioBatch(values, z, count, cached_shape, cached_scale);
    detail::batchKernels().shift_scale(z, values, results, count, -detail::ZERO_DOUBLE,
                                       cached_shape, densityRange(detail::ZERO_DOUBLE));
    arch::simd::VectorOps::vector_exp(results, results, count);
    detail::batchKernels().weibull_log_density(
        results, z, values, results, count, cached_shape_minus1, cached_log_norm_const,
        logDensityAtZero(cached_shape_minus1, cached_log_norm_const),
        densityRange(detail::NEGATIVE_INFINITY));
}

void WeibullDistribution::getCumulativeProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double cached_scale,
    double cached_shape) const noexcept {
    // Outside the support exp gets 0, an ordinary argument, and the last step is settled.
    weibullLogRatioBatch(values, results, count, cached_shape, cached_scale);
    detail::batchKernels().shift_scale(
        results, values, results, count, -detail::ZERO_DOUBLE, cached_shape,
        {std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::infinity(),
         detail::ZERO_DOUBLE});
    arch::simd::VectorOps::vector_exp(results, results, count);
    arch::simd::VectorOps::scalar_multiply(results, detail::NEG_ONE, results, count);
    arch::simd::VectorOps::vector_expm1(results, results, count);
    detail::batchKernels().shift_scale(
        results, values, results, count, -detail::ZERO_DOUBLE, detail::NEG_ONE,
        {std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::infinity(),
         detail::ZERO_DOUBLE});
}

//==============================================================================
// 19. PRIVATE COMPUTATIONAL METHODS
//==============================================================================

void WeibullDistribution::updateCacheUnsafe() const noexcept {
    logShape_ = std::log(shape_);
    logScale_ = std::log(scale_);
    shapeMinus1_ = shape_ - detail::ONE;
    logNormConst_ = logShape_ - logScale_;

    // Mean: λ·Γ(1 + 1/k). Γ overflows from 1/k = 171 while λ·Γ need not (DH3: Weibull(0.003,
    // 1e-100) gave +inf), so there the product is taken in log space.
    const double l1 = detail::lgamma(detail::ONE + detail::ONE / shape_);
    const double g1 = std::exp(l1);
    mean_ = std::isfinite(g1) ? scale_ * g1 : std::exp(logScale_ + l1);

    // Variance: λ²·[Γ(1 + 2/k) − Γ(1 + 1/k)²]. Where Γ(1 + 2/k) overflows (k < 0.0117) the
    // difference was inf − inf = NaN (DH3); it is then λ²·Γ(1 + 2/k)·(1 − Γ(1 + 1/k)²/Γ(1 + 2/k)),
    // in log space, the ratio e^{2·L1 − L2} ≤ 1. λ² over- or underflows where the variance need
    // not (λ = 1e-170), so the scale enters as λ·(λ·v) there.
    const double l2 = detail::lgamma(detail::ONE + detail::TWO / shape_);
    const double g2 = std::exp(l2);
    if (std::isfinite(g2)) {
        const double e = detail::ONE / shape_;
        const double v = shape_ >= kMomentSeriesShape
                             ? (g1 * e) * (g1 * e) * momentSeries(kMoment2, e)
                             : g2 - g1 * g1;
        const double scale_sq = scale_ * scale_;
        variance_ = (std::isfinite(scale_sq) && scale_sq >= std::numeric_limits<double>::min())
                        ? scale_sq * v
                        : scale_ * (scale_ * v);
    } else {
        variance_ =
            std::exp(detail::TWO * logScale_ + l2 + std::log(-std::expm1(detail::TWO * l1 - l2)));
    }

    isExponential_ = (std::fabs(shape_ - detail::ONE) <= detail::DEFAULT_TOLERANCE);

    cache_valid_ = true;
    cacheValidAtomic_.store(true, std::memory_order_release);
}

//==============================================================================
// 20–24. PLACEHOLDERS (maintained for template compliance)
//==============================================================================

}  // namespace stats
