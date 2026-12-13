#include "libstats/distributions/weibull.h"

#include "libstats/common/cpu_detection_fwd.h"
#include "libstats/common/distribution_impl_common.h"  // SIMD + parallel (AQ-7)
#include "libstats/core/dispatch_thresholds.h"
#include "libstats/core/dispatch_utils.h"
#include "libstats/core/math_utils.h"
#include "libstats/core/parallel_batch_fit.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace stats {

namespace {
// PARALLEL and WORK_STEALING run the batch kernel over slices of this many elements (#191).
constexpr std::size_t kBatchSlice = 1024;
}  // namespace

namespace {
// Inputs the log-density formula c + (k−1)·log(x) − (x/λ)^k cannot evaluate; edgeLogDensity
// gives their value. x < 0 is outside the support; x = 0 is the boundary, where log(x) = −inf;
// at x = +inf the sum is inf − inf = NaN, so it takes its limit instead (#164). NaN fails both
// tests and propagates through the formula.
constexpr bool outsideDensity(double x) noexcept {
    return x <= 0.0 || x == std::numeric_limits<double>::infinity();
}

// logpdf at the support boundary x = 0, the limit by shape (#161): +inf for k < 1, c for k = 1
// (the exponential density; c = log(k) − k·log(λ) is exactly −log(λ) there), −∞ for k > 1. The
// shape test is exact, as Gamma's is: Weibull(1 + 1e-9) has pdf(0) = 0, not 1/λ. pdf is exp of
// this, so the scalar and every batch path compute the same bits from the cached constants.
inline double logDensityAtZero(double shape_minus1, double log_norm_const) noexcept {
    if (shape_minus1 < 0.0)
        return std::numeric_limits<double>::infinity();
    if (shape_minus1 == 0.0)
        return log_norm_const;
    return -std::numeric_limits<double>::infinity();
}

// logpdf where outsideDensity(x) holds: the x = 0 limit, else −∞.
inline double edgeLogDensity(double x, double shape_minus1, double log_norm_const) noexcept {
    return x == 0.0 ? logDensityAtZero(shape_minus1, log_norm_const)
                    : -std::numeric_limits<double>::infinity();
}

// CDF at x > 0: −expm1(−(x/λ)^k). The form 1 − exp(−(x/λ)^k) cancelled in the lower tail, to
// exactly 0 below (x/λ)^k = ε/2 (CDF(4.6e-14) = 0 for k = 1.5, λ = 1, not 1e-20) and 8e-4
// relative at 1e-15.
[[nodiscard]] inline double weibullCdf(double x, double shape, double log_scale) noexcept {
    return -std::expm1(-std::exp(shape * (std::log(x) - log_scale)));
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
    atomicShape_.store(shape_, std::memory_order_release);
    atomicScale_.store(scale_, std::memory_order_release);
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
        atomicShape_.store(shape_, std::memory_order_release);
        atomicScale_.store(scale_, std::memory_order_release);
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
    atomicShape_.store(shape_, std::memory_order_release);
    atomicScale_.store(scale_, std::memory_order_release);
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
        atomicShape_.store(shape_, std::memory_order_release);
        atomicScale_.store(scale_, std::memory_order_release);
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
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void WeibullDistribution::setScale(double scale) {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(shape_, scale);
    scale_ = scale;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void WeibullDistribution::setParameters(double shape, double scale) {
    validateParameters(shape, scale);
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    shape_ = shape;
    scale_ = scale;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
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
    atomicParamsValid_.store(false, std::memory_order_release);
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
    atomicParamsValid_.store(false, std::memory_order_release);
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
    atomicParamsValid_.store(false, std::memory_order_release);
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

    double k, ls, km1, lnc;
    withCacheSnapshot([&] {
        k = shape_;
        ls = logScale_;
        km1 = shapeMinus1_;
        lnc = logNormConst_;
    });
    if (x == detail::ZERO_DOUBLE)
        return std::exp(logDensityAtZero(km1, lnc));
    const double log_x = std::log(x);
    const double z = log_x - ls;
    return std::exp(lnc + km1 * log_x - std::exp(k * z));
}

double WeibullDistribution::getLogProbability(double x) const {
    if (x < detail::ZERO_DOUBLE || x == std::numeric_limits<double>::infinity())
        return detail::NEGATIVE_INFINITY;

    double k, ls, km1, lnc;
    withCacheSnapshot([&] {
        k = shape_;
        ls = logScale_;
        km1 = shapeMinus1_;
        lnc = logNormConst_;
    });
    if (x == detail::ZERO_DOUBLE)
        return logDensityAtZero(km1, lnc);
    const double log_x = std::log(x);
    const double z = log_x - ls;
    const double power = std::exp(k * z);
    return lnc + km1 * log_x - power;
}

double WeibullDistribution::getCumulativeProbability(double x) const {
    if (x <= detail::ZERO_DOUBLE)
        return detail::ZERO_DOUBLE;

    double k, ls;
    withCacheSnapshot([&] {
        k = shape_;
        ls = logScale_;
    });
    return weibullCdf(x, k, ls);
}

double WeibullDistribution::getSurvival(double x) const {
    // S(x) = exp(−(x/λ)^k), the complement weibullCdf forms with expm1 (AR A11).
    if (std::isnan(x))
        return x;
    if (x <= detail::ZERO_DOUBLE)
        return detail::ONE;
    double k, ls;
    withCacheSnapshot([&] {
        k = shape_;
        ls = logScale_;
    });
    return std::exp(-std::exp(k * (std::log(x) - ls)));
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
    return sc * std::pow(-std::log1p(-p), detail::ONE / k);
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
    atomicParamsValid_.store(false, std::memory_order_release);  // NEW-TS-4
    updateCacheUnsafe();
}

std::string WeibullDistribution::toString() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    std::ostringstream oss;
    oss << std::setprecision(std::numeric_limits<double>::max_digits10);
    oss << "WeibullDistribution(shape=" << shape_ << ",scale=" << scale_ << ")";
    return oss.str();
}

//==============================================================================
// 12. DISTRIBUTION-SPECIFIC UTILITY METHODS
//==============================================================================

double WeibullDistribution::getShapeAtomic() const noexcept {
    if (atomicParamsValid_.load(std::memory_order_acquire)) {
        return atomicShape_.load(std::memory_order_acquire);
    }
    return getShape();
}

double WeibullDistribution::getScaleAtomic() const noexcept {
    if (atomicParamsValid_.load(std::memory_order_acquire)) {
        return atomicScale_.load(std::memory_order_acquire);
    }
    return getScale();
}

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
    return sc * std::pow(detail::LN2, detail::ONE / k);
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
            double k, ls, km1, lnc;
            d.withCacheSnapshot([&] {
                k = d.shape_;
                ls = d.logScale_;
                km1 = d.shapeMinus1_;
                lnc = d.logNormConst_;
            });
            d.getProbabilityBatchUnsafeImpl(vals, res, count, k, ls, km1, lnc);
        },
        [](const WeibullDistribution& d, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double k, ls, km1, lnc;
            d.withCacheSnapshot([&] {
                k = d.shape_;
                ls = d.logScale_;
                km1 = d.shapeMinus1_;
                lnc = d.logNormConst_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::PDF),
                [&](std::size_t start, std::size_t len) {
                    d.getProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len, k,
                                                    ls, km1, lnc);
                });
        },
        [](const WeibullDistribution& d, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double k, ls, km1, lnc;
            d.withCacheSnapshot([&] {
                k = d.shape_;
                ls = d.logScale_;
                km1 = d.shapeMinus1_;
                lnc = d.logNormConst_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len, k, ls,
                                                km1, lnc);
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
            double k, ls, km1, lnc;
            d.withCacheSnapshot([&] {
                k = d.shape_;
                ls = d.logScale_;
                km1 = d.shapeMinus1_;
                lnc = d.logNormConst_;
            });
            d.getLogProbabilityBatchUnsafeImpl(vals, res, count, k, ls, km1, lnc);
        },
        [](const WeibullDistribution& d, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double k, ls, km1, lnc;
            d.withCacheSnapshot([&] {
                k = d.shape_;
                ls = d.logScale_;
                km1 = d.shapeMinus1_;
                lnc = d.logNormConst_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::LOG_PDF),
                [&](std::size_t start, std::size_t len) {
                    d.getLogProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                       k, ls, km1, lnc);
                });
        },
        [](const WeibullDistribution& d, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double k, ls, km1, lnc;
            d.withCacheSnapshot([&] {
                k = d.shape_;
                ls = d.logScale_;
                km1 = d.shapeMinus1_;
                lnc = d.logNormConst_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getLogProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len, k,
                                                   ls, km1, lnc);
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
            double ls, k;
            d.withCacheSnapshot([&] {
                ls = d.logScale_;
                k = d.shape_;
            });
            d.getCumulativeProbabilityBatchUnsafeImpl(vals, res, count, ls, k);
        },
        [](const WeibullDistribution& d, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double ls, k;
            d.withCacheSnapshot([&] {
                ls = d.logScale_;
                k = d.shape_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::CDF),
                [&](std::size_t start, std::size_t len) {
                    d.getCumulativeProbabilityBatchUnsafeImpl(vals.data() + start,
                                                              res.data() + start, len, ls, k);
                });
        },
        [](const WeibullDistribution& d, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double ls, k;
            d.withCacheSnapshot([&] {
                ls = d.logScale_;
                k = d.shape_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getCumulativeProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start,
                                                          len, ls, k);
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
    return std::fabs(shape_ - other.shape_) < detail::ULTRA_HIGH_PRECISION_TOLERANCE &&
           std::fabs(scale_ - other.scale_) < detail::ULTRA_HIGH_PRECISION_TOLERANCE;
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
    std::string token;
    is >> token;
    if (!token.starts_with("WeibullDistribution(")) {
        is.setstate(std::ios::failbit);
        return is;
    }
    const size_t sh_pos = token.find("shape=");
    const size_t comma = token.find(",", sh_pos);
    const size_t sc_pos = token.find("scale=");
    const size_t close = token.find(")", sc_pos);
    if (sh_pos == std::string::npos || comma == std::string::npos || sc_pos == std::string::npos ||
        close == std::string::npos) {
        is.setstate(std::ios::failbit);
        return is;
    }
    try {
        const double sh = detail::parse_double(token.substr(sh_pos + 6, comma - sh_pos - 6));
        const double sc = detail::parse_double(token.substr(sc_pos + 6, close - sc_pos - 6));
        auto result = d.trySetParameters(sh, sc);
        if (result.isError())
            is.setstate(std::ios::failbit);
    } catch (...) {
        is.setstate(std::ios::failbit);
    }
    return is;
}

//==============================================================================
// 18. PRIVATE BATCH IMPLEMENTATION METHODS
//
// Compute+fixup pattern: SIMD runs over the full array assuming x > 0.
// A scalar fixup pass at the end handles x <= 0.
//
// LogPDF (8 steps, one temp buffer):
//   temp    = log(x)                      [vector_log]
//   results = z = temp − log(λ)           [scalar_add(temp, −logScale_, results)]
//   results = k·z                         [scalar_multiply(k_)]
//   results = exp(k·z) = (x/λ)^k         [vector_exp]
//   results = −(x/λ)^k                   [scalar_multiply(−1)]
//   temp    = (k−1)·z                     [scalar_multiply(temp, shapeMinus1_)]
//   results += (k−1)·z                   [vector_add]
//   results += logNormConst_              [scalar_add]
//
// PDF: append vector_exp.
//
// CDF (7 steps, no temp buffer):
//   results = log(x)                      [vector_log]
//   results = log(x/λ)                    [scalar_add(−logScale_)]
//   results = k·log(x/λ)                  [scalar_multiply(k_)]
//   results = (x/λ)^k                     [vector_exp]
//   results = −(x/λ)^k                   [scalar_multiply(−1)]
//   results = expm1(−(x/λ)^k)            [vector_expm1]
//   results = 1 − exp(−(x/λ)^k)          [scalar_multiply(−1)]
//==============================================================================

void WeibullDistribution::getProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double cached_shape,
    double cached_log_scale, double cached_shape_minus1,
    double cached_log_norm_const) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            if (outsideDensity(x)) {
                results[i] =
                    std::exp(edgeLogDensity(x, cached_shape_minus1, cached_log_norm_const));
                continue;
            }
            const double lx = std::log(x);
            const double z = lx - cached_log_scale;
            results[i] = std::exp(cached_log_norm_const + cached_shape_minus1 * lx -
                                  std::exp(cached_shape * z));
        }
        return;
    }

    std::vector<double, arch::simd::aligned_allocator<double>> temp(count);

    // Step 1: temp = log(x)
    arch::simd::VectorOps::vector_log(values, temp.data(), count);
    // Step 2: results = log(x) − log(λ)  (= z)
    arch::simd::VectorOps::scalar_add(temp.data(), -cached_log_scale, results, count);
    // Step 3: results = k·z
    arch::simd::VectorOps::scalar_multiply(results, cached_shape, results, count);
    // Step 4: results = exp(k·z) = (x/λ)^k
    arch::simd::VectorOps::vector_exp(results, results, count);
    // Step 5: results = −(x/λ)^k
    arch::simd::VectorOps::scalar_multiply(results, detail::NEG_ONE, results, count);
    // Step 6: temp = (k−1)·log(x)   [temp still holds log(x) from step 1]
    arch::simd::VectorOps::scalar_multiply(temp.data(), cached_shape_minus1, temp.data(), count);
    // Step 7: results = (k−1)·log(x) − (x/λ)^k
    arch::simd::VectorOps::vector_add(results, temp.data(), results, count);
    // Step 8: results += logNormConst_
    arch::simd::VectorOps::scalar_add(results, cached_log_norm_const, results, count);
    // PDF: exponentiate
    arch::simd::VectorOps::vector_exp(results, results, count);

    // Fixup: x < 0 and +inf → 0; x = 0 → the limit by shape (#161, #164).
    for (std::size_t i = 0; i < count; ++i) {
        if (outsideDensity(values[i]))
            results[i] =
                std::exp(edgeLogDensity(values[i], cached_shape_minus1, cached_log_norm_const));
    }
}

void WeibullDistribution::getLogProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double cached_shape,
    double cached_log_scale, double cached_shape_minus1,
    double cached_log_norm_const) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            if (outsideDensity(x)) {
                results[i] = edgeLogDensity(x, cached_shape_minus1, cached_log_norm_const);
                continue;
            }
            const double lx = std::log(x);
            const double z = lx - cached_log_scale;
            results[i] =
                cached_log_norm_const + cached_shape_minus1 * lx - std::exp(cached_shape * z);
        }
        return;
    }

    std::vector<double, arch::simd::aligned_allocator<double>> temp(count);

    // Step 1: temp = log(x)
    arch::simd::VectorOps::vector_log(values, temp.data(), count);
    // Step 2: results = log(x) − log(λ)  (= z)
    arch::simd::VectorOps::scalar_add(temp.data(), -cached_log_scale, results, count);
    // Step 3: results = k·z
    arch::simd::VectorOps::scalar_multiply(results, cached_shape, results, count);
    // Step 4: results = exp(k·z) = (x/λ)^k
    arch::simd::VectorOps::vector_exp(results, results, count);
    // Step 5: results = −(x/λ)^k
    arch::simd::VectorOps::scalar_multiply(results, detail::NEG_ONE, results, count);
    // Step 6: temp = (k−1)·log(x)
    arch::simd::VectorOps::scalar_multiply(temp.data(), cached_shape_minus1, temp.data(), count);
    // Step 7: results = (k−1)·log(x) − (x/λ)^k
    arch::simd::VectorOps::vector_add(results, temp.data(), results, count);
    // Step 8: results += logNormConst_
    arch::simd::VectorOps::scalar_add(results, cached_log_norm_const, results, count);

    // Fixup: x < 0 and +inf → −∞; x = 0 → the limit by shape (#161, #164).
    for (std::size_t i = 0; i < count; ++i) {
        if (outsideDensity(values[i]))
            results[i] = edgeLogDensity(values[i], cached_shape_minus1, cached_log_norm_const);
    }
}

void WeibullDistribution::getCumulativeProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double cached_log_scale,
    double cached_shape) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            if (x <= detail::ZERO_DOUBLE) {
                results[i] = detail::ZERO_DOUBLE;
                continue;
            }
            results[i] = weibullCdf(x, cached_shape, cached_log_scale);
        }
        return;
    }

    // Step 1: results = log(x)
    arch::simd::VectorOps::vector_log(values, results, count);
    // Step 2: results = log(x/λ) = log(x) − log(λ)
    arch::simd::VectorOps::scalar_add(results, -cached_log_scale, results, count);
    // Step 3: results = k·log(x/λ)
    arch::simd::VectorOps::scalar_multiply(results, cached_shape, results, count);
    // Step 4: results = (x/λ)^k
    arch::simd::VectorOps::vector_exp(results, results, count);
    // Step 5: results = −(x/λ)^k
    arch::simd::VectorOps::scalar_multiply(results, detail::NEG_ONE, results, count);
    // Step 6: results = expm1(−(x/λ)^k), without the cancellation of 1 − exp in the lower tail
    arch::simd::VectorOps::vector_expm1(results, results, count);
    // Step 7: results = −expm1(−(x/λ)^k) = 1 − exp(−(x/λ)^k)
    arch::simd::VectorOps::scalar_multiply(results, detail::NEG_ONE, results, count);

    // Fixup: x <= 0 is outside support; CDF = 0.
    for (std::size_t i = 0; i < count; ++i) {
        if (values[i] <= detail::ZERO_DOUBLE)
            results[i] = detail::ZERO_DOUBLE;
    }
}

//==============================================================================
// 19. PRIVATE COMPUTATIONAL METHODS
//==============================================================================

void WeibullDistribution::updateCacheUnsafe() const noexcept {
    logShape_ = std::log(shape_);
    logScale_ = std::log(scale_);
    shapeMinus1_ = shape_ - detail::ONE;
    // logNormConst = log(k) − k·log(λ) = logShape_ − shape_·logScale_
    logNormConst_ = logShape_ - shape_ * logScale_;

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
        const double v = g2 - g1 * g1;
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
    atomicShape_.store(shape_, std::memory_order_release);
    atomicScale_.store(scale_, std::memory_order_release);
    atomicParamsValid_.store(true, std::memory_order_release);
}

//==============================================================================
// 20–24. PLACEHOLDERS (maintained for template compliance)
//==============================================================================

}  // namespace stats
