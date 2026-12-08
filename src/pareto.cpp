#include "libstats/distributions/pareto.h"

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
// F(x) = 1 − (s/x)^α for x ≥ s, as −expm1(−α·log1p((x − s)/s)). Formed as 1 − pow(s/x, α), the
// rounding of s/x near 1 left 3e-4 relative error in a CDF of 1e-6 just above the scale.
//
// log(x/s): log1p((x − s)/s) up to x = s·kLogRatioDirect, where (x − s)/s could overflow for a
// scale below 1 (Pareto(1e-6, 0.01).cdf(1e303) was 1, true 0.99919, #216); above, log x − log s,
// which no longer cancels there.
constexpr double kLogRatioDirect = 1e300;

[[nodiscard]] inline double paretoLogRatio(double x, double scale) noexcept {
    if (x >= scale * kLogRatioDirect)
        return std::log(x) - std::log(scale);
    return std::log1p((x - scale) / scale);
}

[[nodiscard]] inline double paretoCdf(double x, double scale, double alpha) noexcept {
    return -std::expm1(-alpha * paretoLogRatio(x, scale));
}
}  // namespace
//==============================================================================
// 1. CONSTRUCTORS AND DESTRUCTOR
//==============================================================================

ParetoDistribution::ParetoDistribution(double scale, double alpha)
    : DistributionBase(), scale_(scale), alpha_(alpha) {
    validateParameters(scale, alpha);
    updateCacheUnsafe();
}

ParetoDistribution::ParetoDistribution(const ParetoDistribution& other) : DistributionBase(other) {
    std::shared_lock<std::shared_mutex> lock(other.cache_mutex_);
    scale_ = other.scale_;
    alpha_ = other.alpha_;
    logScale_ = other.logScale_;
    logAlpha_ = other.logAlpha_;
    negAlphaPlusOne_ = other.negAlphaPlusOne_;
    logNormConst_ = other.logNormConst_;
    negAlpha_ = other.negAlpha_;
    invAlpha_ = other.invAlpha_;
    mean_ = other.mean_;
    variance_ = other.variance_;
    atomicScale_.store(scale_, std::memory_order_release);
    atomicAlpha_.store(alpha_, std::memory_order_release);
}

ParetoDistribution& ParetoDistribution::operator=(const ParetoDistribution& other) {
    if (this != &other) {
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        scale_ = other.scale_;
        alpha_ = other.alpha_;
        logScale_ = other.logScale_;
        logAlpha_ = other.logAlpha_;
        negAlphaPlusOne_ = other.negAlphaPlusOne_;
        logNormConst_ = other.logNormConst_;
        negAlpha_ = other.negAlpha_;
        invAlpha_ = other.invAlpha_;
        mean_ = other.mean_;
        variance_ = other.variance_;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        atomicScale_.store(scale_, std::memory_order_release);
        atomicAlpha_.store(alpha_, std::memory_order_release);
    }
    return *this;
}

ParetoDistribution::ParetoDistribution(ParetoDistribution&& other) noexcept
    : DistributionBase(std::move(other)) {
    scale_ = other.scale_;
    alpha_ = other.alpha_;
    logScale_ = other.logScale_;
    logAlpha_ = other.logAlpha_;
    negAlphaPlusOne_ = other.negAlphaPlusOne_;
    logNormConst_ = other.logNormConst_;
    negAlpha_ = other.negAlpha_;
    invAlpha_ = other.invAlpha_;
    mean_ = other.mean_;
    variance_ = other.variance_;
    other.scale_ = detail::ONE;
    other.alpha_ = detail::ONE;
    other.cache_valid_ = false;
    other.cacheValidAtomic_.store(false, std::memory_order_release);
    atomicScale_.store(scale_, std::memory_order_release);
    atomicAlpha_.store(alpha_, std::memory_order_release);
}

ParetoDistribution& ParetoDistribution::operator=(ParetoDistribution&& other) noexcept {
    if (this != &other) {
        // Both locks, as copy-assignment takes, in std::lock order; the source is written, so
        // exclusively (#184).
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::unique_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        scale_ = other.scale_;
        alpha_ = other.alpha_;
        logScale_ = other.logScale_;
        logAlpha_ = other.logAlpha_;
        negAlphaPlusOne_ = other.negAlphaPlusOne_;
        logNormConst_ = other.logNormConst_;
        negAlpha_ = other.negAlpha_;
        invAlpha_ = other.invAlpha_;
        mean_ = other.mean_;
        variance_ = other.variance_;
        other.scale_ = detail::ONE;
        other.alpha_ = detail::ONE;

        cache_valid_ = false;
        other.cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        other.cacheValidAtomic_.store(false, std::memory_order_release);
        atomicScale_.store(scale_, std::memory_order_release);
        atomicAlpha_.store(alpha_, std::memory_order_release);
    }
    return *this;
}

//==============================================================================
// 2. PRIVATE FACTORY METHODS
//==============================================================================

ParetoDistribution ParetoDistribution::createUnchecked(double scale, double alpha) noexcept {
    return ParetoDistribution(scale, alpha, true);
}

ParetoDistribution::ParetoDistribution(double scale, double alpha,
                                       bool /*bypassValidation*/) noexcept
    : DistributionBase(), scale_(scale), alpha_(alpha) {
    updateCacheUnsafe();
}

//==============================================================================
// 3. PARAMETER GETTERS AND SETTERS
//==============================================================================

void ParetoDistribution::setScale(double scale) {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(scale, alpha_);
    scale_ = scale;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void ParetoDistribution::setAlpha(double alpha) {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(scale_, alpha);
    alpha_ = alpha;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void ParetoDistribution::setParameters(double scale, double alpha) {
    validateParameters(scale, alpha);
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    scale_ = scale;
    alpha_ = alpha;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

double ParetoDistribution::getMean() const {
    double m;
    withCacheSnapshot([&] { m = mean_; });
    return m;
}

double ParetoDistribution::getVariance() const {
    double v;
    withCacheSnapshot([&] { v = variance_; });
    return v;
}

double ParetoDistribution::getSkewness() const {
    double alpha;
    withCacheSnapshot([&] { alpha = alpha_; });
    if (alpha <= detail::THREE)
        return std::numeric_limits<double>::infinity();
    return detail::TWO * (detail::ONE + alpha) / (alpha - detail::THREE) *
           std::sqrt((alpha - detail::TWO) / alpha);
}

double ParetoDistribution::getKurtosis() const {
    double alpha;
    withCacheSnapshot([&] { alpha = alpha_; });
    if (alpha <= detail::FOUR)
        return std::numeric_limits<double>::infinity();
    const double a2 = alpha * alpha;
    const double a3 = a2 * alpha;
    return detail::SIX * (a3 + a2 - detail::SIX * alpha - detail::TWO) /
           (alpha * (alpha - detail::THREE) * (alpha - detail::FOUR));
}

//==============================================================================
// 4. RESULT-BASED SETTERS
//==============================================================================

VoidResult ParetoDistribution::trySetScale(double scale) noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateParetoParameters(scale, alpha_);
    if (v.isError())
        return v;
    scale_ = scale;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult ParetoDistribution::trySetAlpha(double alpha) noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateParetoParameters(scale_, alpha);
    if (v.isError())
        return v;
    alpha_ = alpha;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult ParetoDistribution::trySetParameters(double scale, double alpha) noexcept {
    auto v = validateParetoParameters(scale, alpha);
    if (v.isError())
        return v;
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    scale_ = scale;
    alpha_ = alpha;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult ParetoDistribution::validateCurrentParameters() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return validateParetoParameters(scale_, alpha_);
}

//==============================================================================
// 5. CORE PROBABILITY METHODS
//==============================================================================

double ParetoDistribution::getProbability(double x) const {
    double scale, lnc, neg_ap1;
    withCacheSnapshot([&] {
        scale = scale_;
        lnc = logNormConst_;
        neg_ap1 = negAlphaPlusOne_;
    });
    if (x < scale)
        return detail::ZERO_DOUBLE;
    return std::exp(lnc + neg_ap1 * std::log(x));
}

double ParetoDistribution::getLogProbability(double x) const {
    double scale, lnc, neg_ap1;
    withCacheSnapshot([&] {
        scale = scale_;
        lnc = logNormConst_;
        neg_ap1 = negAlphaPlusOne_;
    });
    if (x < scale)
        return detail::NEGATIVE_INFINITY;
    return lnc + neg_ap1 * std::log(x);
}

double ParetoDistribution::getCumulativeProbability(double x) const {
    double scale, alpha;
    withCacheSnapshot([&] {
        scale = scale_;
        alpha = alpha_;
    });
    if (x < scale)
        return detail::ZERO_DOUBLE;
    return paretoCdf(x, scale, alpha);
}

double ParetoDistribution::getSurvival(double x) const {
    // S(x) = (x_m/x)^α, in paretoCdf's log1p form (AR A11).
    if (std::isnan(x))
        return x;
    double scale, alpha;
    withCacheSnapshot([&] {
        scale = scale_;
        alpha = alpha_;
    });
    if (x < scale)
        return detail::ONE;
    return std::exp(-alpha * paretoLogRatio(x, scale));
}

double ParetoDistribution::getQuantile(double p) const {
    if (std::isnan(p))
        return std::numeric_limits<double>::quiet_NaN();  // NaN in, NaN out (AR D3)
    if (p < detail::ZERO_DOUBLE || p > detail::ONE) {
        throw std::invalid_argument("Probability must be in [0, 1] for Pareto distribution");
    }
    if (p == detail::ONE)
        return std::numeric_limits<double>::infinity();

    // Acquire lock before reading any member (including the p==0 edge case).
    double scale, inv_alpha;
    withCacheSnapshot([&] {
        scale = scale_;
        inv_alpha = invAlpha_;
    });
    if (p == detail::ZERO_DOUBLE)
        return scale;
    return scale * std::exp(-inv_alpha * std::log1p(-p));  // (1 - p)^(-1/α), p kept exactly
}

double ParetoDistribution::sample(std::mt19937& rng) const {
    double cached_scale, cached_inv_alpha;
    withCacheSnapshot([&] {
        cached_scale = scale_;
        cached_inv_alpha = invAlpha_;
    });
    std::uniform_real_distribution<double> uniform(std::numeric_limits<double>::min(), detail::ONE);
    return cached_scale * std::pow(uniform(rng), -cached_inv_alpha);
}

std::vector<double> ParetoDistribution::sample(std::mt19937& rng, size_t n) const {
    std::vector<double> samples;
    samples.reserve(n);

    double cached_scale, cached_inv_alpha;
    withCacheSnapshot([&] {
        cached_scale = scale_;
        cached_inv_alpha = invAlpha_;
    });
    std::uniform_real_distribution<double> uniform(std::numeric_limits<double>::min(), detail::ONE);
    for (size_t i = 0; i < n; ++i) {
        samples.push_back(cached_scale * std::pow(uniform(rng), -cached_inv_alpha));
    }
    return samples;
}

//==============================================================================
// 6. DISTRIBUTION MANAGEMENT
//==============================================================================

void ParetoDistribution::fit(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument("Cannot fit distribution to empty data");
    }
    for (double v : values) {
        if (v <= detail::ZERO_DOUBLE || !std::isfinite(v)) {
            throw std::invalid_argument(
                "Pareto distribution requires strictly positive finite values");
        }
    }

    // Closed-form MLE: scale_hat = min(xᵢ), alpha_hat = n / Σ log(xᵢ/scale_hat).
    const double scale_hat = *std::min_element(values.begin(), values.end());
    const double n = static_cast<double>(values.size());

    double sum_log_ratio = detail::ZERO_DOUBLE;
    for (double v : values) {
        sum_log_ratio += std::log(v / scale_hat);
    }

    if (sum_log_ratio <= detail::ZERO_DOUBLE) {
        // All values identical to scale_hat — α is undefined, use α=1 as fallback.
        setParameters(scale_hat, detail::ONE);
    } else {
        setParameters(scale_hat, n / sum_log_ratio);
    }
}

void ParetoDistribution::parallelBatchFit(const std::vector<std::vector<double>>& datasets,
                                          std::vector<ParetoDistribution>& results) {
    detail::batchFitParallel(datasets, results);
}

void ParetoDistribution::reset() noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    scale_ = detail::ONE;
    alpha_ = detail::ONE;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

std::string ParetoDistribution::toString() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    std::ostringstream oss;
    oss << std::setprecision(std::numeric_limits<double>::max_digits10);
    oss << "ParetoDistribution(scale=" << scale_ << ",alpha=" << alpha_ << ")";
    return oss.str();
}

//==============================================================================
// 12. DISTRIBUTION-SPECIFIC UTILITY METHODS
//==============================================================================

double ParetoDistribution::getScaleAtomic() const noexcept {
    if (atomicParamsValid_.load(std::memory_order_acquire)) {
        return atomicScale_.load(std::memory_order_acquire);
    }
    return getScale();
}

double ParetoDistribution::getAlphaAtomic() const noexcept {
    if (atomicParamsValid_.load(std::memory_order_acquire)) {
        return atomicAlpha_.load(std::memory_order_acquire);
    }
    return getAlpha();
}

double ParetoDistribution::getMode() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return scale_;  // Mode is always at the lower boundary x_m.
}

double ParetoDistribution::getMedian() const {
    double scale, inv_alpha;
    withCacheSnapshot([&] {
        scale = scale_;
        inv_alpha = invAlpha_;
    });
    return scale * std::exp(detail::LN2 * inv_alpha);
}

double ParetoDistribution::getEntropy() const {
    double ls, la, ia;
    withCacheSnapshot([&] {
        ls = logScale_;
        la = logAlpha_;
        ia = invAlpha_;
    });
    return ls - la + detail::ONE + ia;
}

//==============================================================================
// 13. SMART AUTO-DISPATCH BATCH OPERATIONS
//==============================================================================

void ParetoDistribution::getProbability(std::span<const double> values, std::span<double> results,
                                        const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::PDF,
        [](const ParetoDistribution& d, double x) { return d.getProbability(x); },
        [](const ParetoDistribution& d, const double* vals, double* res, size_t count) {
            double scale, neg_ap1, lnc;
            d.withCacheSnapshot([&] {
                scale = d.scale_;
                neg_ap1 = d.negAlphaPlusOne_;
                lnc = d.logNormConst_;
            });
            d.getProbabilityBatchUnsafeImpl(vals, res, count, scale, neg_ap1, lnc);
        },
        [](const ParetoDistribution& d, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double scale, neg_ap1, lnc;
            d.withCacheSnapshot([&] {
                scale = d.scale_;
                neg_ap1 = d.negAlphaPlusOne_;
                lnc = d.logNormConst_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::PDF),
                [&](std::size_t start, std::size_t len) {
                    d.getProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                    scale, neg_ap1, lnc);
                });
        },
        [](const ParetoDistribution& d, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double scale, neg_ap1, lnc;
            d.withCacheSnapshot([&] {
                scale = d.scale_;
                neg_ap1 = d.negAlphaPlusOne_;
                lnc = d.logNormConst_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len, scale,
                                                neg_ap1, lnc);
            });
        });
}

void ParetoDistribution::getLogProbability(std::span<const double> values,
                                           std::span<double> results,
                                           const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::LOG_PDF,
        [](const ParetoDistribution& d, double x) { return d.getLogProbability(x); },
        [](const ParetoDistribution& d, const double* vals, double* res, size_t count) {
            double scale, neg_ap1, lnc;
            d.withCacheSnapshot([&] {
                scale = d.scale_;
                neg_ap1 = d.negAlphaPlusOne_;
                lnc = d.logNormConst_;
            });
            d.getLogProbabilityBatchUnsafeImpl(vals, res, count, scale, neg_ap1, lnc);
        },
        [](const ParetoDistribution& d, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double scale, neg_ap1, lnc;
            d.withCacheSnapshot([&] {
                scale = d.scale_;
                neg_ap1 = d.negAlphaPlusOne_;
                lnc = d.logNormConst_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::LOG_PDF),
                [&](std::size_t start, std::size_t len) {
                    d.getLogProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                       scale, neg_ap1, lnc);
                });
        },
        [](const ParetoDistribution& d, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double scale, neg_ap1, lnc;
            d.withCacheSnapshot([&] {
                scale = d.scale_;
                neg_ap1 = d.negAlphaPlusOne_;
                lnc = d.logNormConst_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getLogProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                   scale, neg_ap1, lnc);
            });
        });
}

void ParetoDistribution::getCumulativeProbability(std::span<const double> values,
                                                  std::span<double> results,
                                                  const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::CDF,
        [](const ParetoDistribution& d, double x) { return d.getCumulativeProbability(x); },
        [](const ParetoDistribution& d, const double* vals, double* res, size_t count) {
            double scale, log_scale, neg_alpha;
            d.withCacheSnapshot([&] {
                scale = d.scale_;
                log_scale = d.logScale_;
                neg_alpha = d.negAlpha_;
            });
            d.getCumulativeProbabilityBatchUnsafeImpl(vals, res, count, scale, log_scale,
                                                      neg_alpha);
        },
        [](const ParetoDistribution& d, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double scale, log_scale, neg_alpha;
            d.withCacheSnapshot([&] {
                scale = d.scale_;
                log_scale = d.logScale_;
                neg_alpha = d.negAlpha_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::CDF),
                [&](std::size_t start, std::size_t len) {
                    d.getCumulativeProbabilityBatchUnsafeImpl(
                        vals.data() + start, res.data() + start, len, scale, log_scale, neg_alpha);
                });
        },
        [](const ParetoDistribution& d, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double scale, log_scale, neg_alpha;
            d.withCacheSnapshot([&] {
                scale = d.scale_;
                log_scale = d.logScale_;
                neg_alpha = d.negAlpha_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getCumulativeProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start,
                                                          len, scale, log_scale, neg_alpha);
            });
        });
}

//==============================================================================
// 14. EXPLICIT STRATEGY BATCH OPERATIONS
//==============================================================================

//==============================================================================
// 15. COMPARISON OPERATORS
//==============================================================================

bool ParetoDistribution::operator==(const ParetoDistribution& other) const {
    // d == d would lock the same shared_mutex twice from one thread (undefined).
    if (this == &other)
        return true;
    std::shared_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
    std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
    std::lock(lock1, lock2);
    return std::fabs(scale_ - other.scale_) < detail::ULTRA_HIGH_PRECISION_TOLERANCE &&
           std::fabs(alpha_ - other.alpha_) < detail::ULTRA_HIGH_PRECISION_TOLERANCE;
}

bool ParetoDistribution::operator!=(const ParetoDistribution& other) const {
    return !(*this == other);
}

//==============================================================================
// 16. STREAM OPERATORS
//==============================================================================

std::ostream& operator<<(std::ostream& os, const ParetoDistribution& d) {
    return os << d.toString();
}

std::istream& operator>>(std::istream& is, ParetoDistribution& d) {
    std::string token;
    is >> token;
    if (!token.starts_with("ParetoDistribution(")) {
        is.setstate(std::ios::failbit);
        return is;
    }
    const size_t sc_pos = token.find("scale=");
    const size_t comma = token.find(",", sc_pos);
    const size_t al_pos = token.find("alpha=");
    const size_t close = token.find(")", al_pos);
    if (sc_pos == std::string::npos || comma == std::string::npos || al_pos == std::string::npos ||
        close == std::string::npos) {
        is.setstate(std::ios::failbit);
        return is;
    }
    try {
        const double sc = detail::parse_double(token.substr(sc_pos + 6, comma - sc_pos - 6));
        const double al = detail::parse_double(token.substr(al_pos + 6, close - al_pos - 6));
        auto result = d.trySetParameters(sc, al);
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
// LogPDF pipeline (three steps — the simplest in the library):
//   results = log(x)              [vector_log]
//   results *= −(α+1)             [scalar_multiply]
//   results += log_norm_const     [scalar_add]
//
// PDF: append vector_exp.
//
// CDF pipeline (five steps, no temp buffer), paretoCdf's form:
//   results = (x − x_m)/x_m       [loop, divided as the scalar form divides]
//   results = log1p(...)          [vector_log1p]   → log(x/x_m)
//   results *= -α                 [scalar_multiply(neg_alpha_)]
//   results = expm1(...)          [vector_expm1]   → (x_m/x)^α − 1
//   results *= -1                 [scalar_multiply(-1)]
//==============================================================================

void ParetoDistribution::getProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double cached_scale,
    double cached_neg_alpha_p1, double cached_log_norm_const) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            if (x < cached_scale) {
                results[i] = detail::ZERO_DOUBLE;
            } else {
                results[i] = std::exp(cached_log_norm_const + cached_neg_alpha_p1 * std::log(x));
            }
        }
        return;
    }

    // Step 1: results = log(x)
    arch::simd::VectorOps::vector_log(values, results, count);
    // Step 2: results = −(α+1)·log(x)
    arch::simd::VectorOps::scalar_multiply(results, cached_neg_alpha_p1, results, count);
    // Step 3: results += log_norm_const
    arch::simd::VectorOps::scalar_add(results, cached_log_norm_const, results, count);
    // PDF: exponentiate
    arch::simd::VectorOps::vector_exp(results, results, count);

    // Fixup: x < scale is outside support; PDF = 0.
    for (std::size_t i = 0; i < count; ++i) {
        if (values[i] < cached_scale)
            results[i] = detail::ZERO_DOUBLE;
    }
}

void ParetoDistribution::getLogProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double cached_scale,
    double cached_neg_alpha_p1, double cached_log_norm_const) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            if (x < cached_scale) {
                results[i] = detail::NEGATIVE_INFINITY;
            } else {
                results[i] = cached_log_norm_const + cached_neg_alpha_p1 * std::log(x);
            }
        }
        return;
    }

    // Step 1: results = log(x)
    arch::simd::VectorOps::vector_log(values, results, count);
    // Step 2: results = −(α+1)·log(x)
    arch::simd::VectorOps::scalar_multiply(results, cached_neg_alpha_p1, results, count);
    // Step 3: results += log_norm_const
    arch::simd::VectorOps::scalar_add(results, cached_log_norm_const, results, count);

    // Fixup: x < scale is outside support; LogPDF = −∞.
    for (std::size_t i = 0; i < count; ++i) {
        if (values[i] < cached_scale)
            results[i] = detail::NEGATIVE_INFINITY;
    }
}

void ParetoDistribution::getCumulativeProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double cached_scale,
    [[maybe_unused]] double cached_log_scale, double cached_neg_alpha) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        const double cached_alpha = -cached_neg_alpha;  // alpha is stored as negAlpha_
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            results[i] =
                (x < cached_scale) ? detail::ZERO_DOUBLE : paretoCdf(x, cached_scale, cached_alpha);
        }
        return;
    }

    // paretoCdf's form, −expm1(−α·log1p((x − x_m)/x_m)), on vector_log1p and vector_expm1:
    // 1 − (x_m/x)^α from log(x) − log(x_m) cancelled near the scale (3e-4 relative at a CDF of
    // 1e-6), and no subtraction follows either primitive here.
    // Step 1: results = (x − x_m)/x_m, divided as the scalar form divides
    for (std::size_t i = 0; i < count; ++i)
        results[i] = (values[i] - cached_scale) / cached_scale;
    // Step 2: results = log1p((x − x_m)/x_m) = log(x/x_m)
    arch::simd::VectorOps::vector_log1p(results, results, count);
    // Step 3: results = −α·log(x/x_m)
    arch::simd::VectorOps::scalar_multiply(results, cached_neg_alpha, results, count);
    // Step 4: results = −expm1(−α·log(x/x_m)) = 1 − (x_m/x)^α
    arch::simd::VectorOps::vector_expm1(results, results, count);
    arch::simd::VectorOps::scalar_multiply(results, detail::NEG_ONE, results, count);

    // Fixup: x < scale is outside support; CDF = 0. From x = s·1e300 the step-1 ratio can
    // overflow (#216): those lanes take the scalar form, log x − log s.
    const double direct_above = cached_scale * kLogRatioDirect;
    for (std::size_t i = 0; i < count; ++i) {
        if (values[i] < cached_scale)
            results[i] = detail::ZERO_DOUBLE;
        else if (values[i] >= direct_above)
            results[i] = paretoCdf(values[i], cached_scale, -cached_neg_alpha);
    }
}

//==============================================================================
// 19. PRIVATE COMPUTATIONAL METHODS
//==============================================================================

void ParetoDistribution::updateCacheUnsafe() const noexcept {
    logScale_ = std::log(scale_);
    logAlpha_ = std::log(alpha_);
    negAlphaPlusOne_ = -(alpha_ + detail::ONE);
    logNormConst_ = logAlpha_ + alpha_ * logScale_;
    negAlpha_ = -alpha_;
    invAlpha_ = detail::ONE / alpha_;

    // Mean: α·x_m/(α−1) for α > 1; +∞ otherwise.
    mean_ = (alpha_ > detail::ONE) ? alpha_ * scale_ / (alpha_ - detail::ONE)
                                   : std::numeric_limits<double>::infinity();

    // Variance: x_m²·α/((α−1)²·(α−2)) for α > 2; +∞ otherwise.
    if (alpha_ > detail::TWO) {
        const double am1 = alpha_ - detail::ONE;
        variance_ = scale_ * scale_ * alpha_ / (am1 * am1 * (alpha_ - detail::TWO));
    } else {
        variance_ = std::numeric_limits<double>::infinity();
    }

    cache_valid_ = true;
    cacheValidAtomic_.store(true, std::memory_order_release);
    atomicScale_.store(scale_, std::memory_order_release);
    atomicAlpha_.store(alpha_, std::memory_order_release);
    atomicParamsValid_.store(true, std::memory_order_release);
}

//==============================================================================
// 20–24. PLACEHOLDERS (maintained for template compliance)
//==============================================================================

}  // namespace stats
