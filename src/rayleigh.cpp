#include "libstats/distributions/rayleigh.h"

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
// pdf = 0 and logpdf = −∞: x ≤ 0 is outside the support, and at x = +inf the log density
// log(x) + c − x²/(2σ²) evaluates inf − inf = NaN, so it takes its limit instead (#164).
// NaN fails both tests and propagates through the formula.
constexpr bool outsideDensity(double x) noexcept {
    return x <= 0.0 || x == std::numeric_limits<double>::infinity();
}
}  // namespace

//==============================================================================
// 1. CONSTRUCTORS AND DESTRUCTOR
//==============================================================================

RayleighDistribution::RayleighDistribution(double sigma) : DistributionBase(), sigma_(sigma) {
    validateParameters(sigma);
    updateCacheUnsafe();
}

RayleighDistribution::RayleighDistribution(const RayleighDistribution& other)
    : DistributionBase(other) {
    std::shared_lock<std::shared_mutex> lock(other.cache_mutex_);
    sigma_ = other.sigma_;
    logSigma_ = other.logSigma_;
    negHalfInvSigmaSquared_ = other.negHalfInvSigmaSquared_;
    logNormConst_ = other.logNormConst_;
    mean_ = other.mean_;
    variance_ = other.variance_;
    atomicSigma_.store(sigma_, std::memory_order_release);
}

RayleighDistribution& RayleighDistribution::operator=(const RayleighDistribution& other) {
    if (this != &other) {
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        sigma_ = other.sigma_;
        logSigma_ = other.logSigma_;
        negHalfInvSigmaSquared_ = other.negHalfInvSigmaSquared_;
        logNormConst_ = other.logNormConst_;
        mean_ = other.mean_;
        variance_ = other.variance_;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        atomicSigma_.store(sigma_, std::memory_order_release);
    }
    return *this;
}

RayleighDistribution::RayleighDistribution(RayleighDistribution&& other) noexcept
    : DistributionBase(std::move(other)) {
    sigma_ = other.sigma_;
    logSigma_ = other.logSigma_;
    negHalfInvSigmaSquared_ = other.negHalfInvSigmaSquared_;
    logNormConst_ = other.logNormConst_;
    mean_ = other.mean_;
    variance_ = other.variance_;
    other.sigma_ = detail::ONE;
    other.cache_valid_ = false;
    other.cacheValidAtomic_.store(false, std::memory_order_release);
    atomicSigma_.store(sigma_, std::memory_order_release);
}

RayleighDistribution& RayleighDistribution::operator=(RayleighDistribution&& other) noexcept {
    if (this != &other) {
        // Both locks, as copy-assignment takes, in std::lock order; the source is written, so
        // exclusively (#184).
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::unique_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        sigma_ = other.sigma_;
        logSigma_ = other.logSigma_;
        negHalfInvSigmaSquared_ = other.negHalfInvSigmaSquared_;
        logNormConst_ = other.logNormConst_;
        mean_ = other.mean_;
        variance_ = other.variance_;
        other.sigma_ = detail::ONE;

        cache_valid_ = false;
        other.cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        other.cacheValidAtomic_.store(false, std::memory_order_release);
        atomicSigma_.store(sigma_, std::memory_order_release);
    }
    return *this;
}

//==============================================================================
// 2. PRIVATE FACTORY METHODS
//==============================================================================

RayleighDistribution RayleighDistribution::createUnchecked(double sigma) noexcept {
    return RayleighDistribution(sigma, true);
}

RayleighDistribution::RayleighDistribution(double sigma, bool /*bypassValidation*/) noexcept
    : DistributionBase(), sigma_(sigma) {
    updateCacheUnsafe();
}

//==============================================================================
// 3. PARAMETER GETTERS AND SETTERS
//==============================================================================

void RayleighDistribution::setSigma(double sigma) {
    validateParameters(sigma);
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    sigma_ = sigma;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void RayleighDistribution::setParameters(double sigma) {
    setSigma(sigma);
}

double RayleighDistribution::getMean() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    if (!cache_valid_) {
        lock.unlock();
        std::unique_lock<std::shared_mutex> ulock(cache_mutex_);
        if (!cache_valid_)
            updateCacheUnsafe();
        return mean_;  // snapshot + early return under unique_lock
    }
    return mean_;
}

double RayleighDistribution::getVariance() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    if (!cache_valid_) {
        lock.unlock();
        std::unique_lock<std::shared_mutex> ulock(cache_mutex_);
        if (!cache_valid_)
            updateCacheUnsafe();
        return variance_;  // snapshot + early return under unique_lock
    }
    return variance_;
}

double RayleighDistribution::getSkewness() const {
    // Skewness is a constant for Rayleigh: 2√π(π−3) / (4−π)^(3/2)
    const double four_minus_pi = detail::FOUR - detail::PI;
    return detail::TWO * detail::SQRT_PI * (detail::PI - detail::THREE) /
           (four_minus_pi * std::sqrt(four_minus_pi));
}

double RayleighDistribution::getKurtosis() const {
    // Excess kurtosis: −(6π²−24π+16) / (4−π)²
    const double four_minus_pi = detail::FOUR - detail::PI;
    return -(detail::SIX * detail::PI * detail::PI - 24.0 * detail::PI + 16.0) /
           (four_minus_pi * four_minus_pi);
}

//==============================================================================
// 4. RESULT-BASED SETTERS
//==============================================================================

VoidResult RayleighDistribution::trySetSigma(double sigma) noexcept {
    auto v = validateRayleighParameters(sigma);
    if (v.isError())
        return v;
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    sigma_ = sigma;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult RayleighDistribution::trySetParameters(double sigma) noexcept {
    return trySetSigma(sigma);
}

VoidResult RayleighDistribution::validateCurrentParameters() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return validateRayleighParameters(sigma_);
}

//==============================================================================
// 5. CORE PROBABILITY METHODS
//==============================================================================

double RayleighDistribution::getProbability(double x) const {
    if (outsideDensity(x))
        return detail::ZERO_DOUBLE;

    double lnc, nhis;
    withCacheSnapshot([&] {
        lnc = logNormConst_;
        nhis = negHalfInvSigmaSquared_;
    });
    return std::exp(std::log(x) + lnc + nhis * x * x);
}

double RayleighDistribution::getLogProbability(double x) const {
    if (outsideDensity(x))
        return detail::NEGATIVE_INFINITY;

    double lnc, nhis;
    withCacheSnapshot([&] {
        lnc = logNormConst_;
        nhis = negHalfInvSigmaSquared_;
    });
    return std::log(x) + lnc + nhis * x * x;
}

double RayleighDistribution::getCumulativeProbability(double x) const {
    if (x <= detail::ZERO_DOUBLE)
        return detail::ZERO_DOUBLE;

    double nhis;
    withCacheSnapshot([&] { nhis = negHalfInvSigmaSquared_; });
    return -std::expm1(nhis * x * x);
}

double RayleighDistribution::getSurvival(double x) const {
    // S(x) = exp(−x²/(2σ²)) (AR A11).
    if (std::isnan(x))
        return x;
    if (x <= detail::ZERO_DOUBLE)
        return detail::ONE;
    double nhis;
    withCacheSnapshot([&] { nhis = negHalfInvSigmaSquared_; });
    return std::exp(nhis * x * x);
}

double RayleighDistribution::getQuantile(double p) const {
    if (std::isnan(p))
        return std::numeric_limits<double>::quiet_NaN();  // NaN in, NaN out (AR D3)
    if (p < detail::ZERO_DOUBLE || p > detail::ONE) {
        throw std::invalid_argument("Probability must be in [0, 1] for Rayleigh distribution");
    }
    if (p == detail::ZERO_DOUBLE)
        return detail::ZERO_DOUBLE;
    if (p == detail::ONE)
        return std::numeric_limits<double>::infinity();

    double s;
    withCacheSnapshot([&] { s = sigma_; });
    return s * std::sqrt(-detail::TWO * std::log1p(-p));
}

double RayleighDistribution::sample(std::mt19937& rng) const {
    double s;
    withCacheSnapshot([&] { s = sigma_; });
    std::uniform_real_distribution<double> uniform(std::numeric_limits<double>::min(), detail::ONE);
    return s * std::sqrt(-detail::TWO * std::log(uniform(rng)));
}

std::vector<double> RayleighDistribution::sample(std::mt19937& rng, size_t n) const {
    std::vector<double> samples;
    samples.reserve(n);

    double s;
    withCacheSnapshot([&] { s = sigma_; });
    std::uniform_real_distribution<double> uniform(std::numeric_limits<double>::min(), detail::ONE);
    for (size_t i = 0; i < n; ++i) {
        samples.push_back(s * std::sqrt(-detail::TWO * std::log(uniform(rng))));
    }
    return samples;
}

//==============================================================================
// 6. DISTRIBUTION MANAGEMENT
//==============================================================================

void RayleighDistribution::fit(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument("Cannot fit distribution to empty data");
    }

    double sum_sq = detail::ZERO_DOUBLE;
    for (double v : values) {
        if (v <= detail::ZERO_DOUBLE || !std::isfinite(v)) {
            throw std::invalid_argument(
                "Rayleigh distribution requires strictly positive finite values");
        }
        sum_sq += v * v;
    }

    // σ̂ = √(Σxᵢ²/(2n))
    const double sigma_hat = std::sqrt(sum_sq / (detail::TWO * static_cast<double>(values.size())));
    if (std::isfinite(sigma_hat) && sigma_hat > detail::ZERO) {
        setSigma(sigma_hat);
    } else {
        throw std::runtime_error("Rayleigh MLE did not converge to a valid estimate");
    }
}

void RayleighDistribution::parallelBatchFit(const std::vector<std::vector<double>>& datasets,
                                            std::vector<RayleighDistribution>& results) {
    detail::batchFitParallel(datasets, results);
}

void RayleighDistribution::reset() noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    sigma_ = detail::ONE;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

std::string RayleighDistribution::toString() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    std::ostringstream oss;
    oss << std::setprecision(std::numeric_limits<double>::max_digits10);
    oss << "RayleighDistribution(sigma=" << sigma_ << ")";
    return oss.str();
}

//==============================================================================
// 12. DISTRIBUTION-SPECIFIC UTILITY METHODS
//==============================================================================

double RayleighDistribution::getSigmaAtomic() const noexcept {
    if (atomicParamsValid_.load(std::memory_order_acquire)) {
        return atomicSigma_.load(std::memory_order_acquire);
    }
    return getSigma();
}

double RayleighDistribution::getMode() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return sigma_;  // Mode is always σ.
}

double RayleighDistribution::getMedian() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    // σ·√(2·ln 2)
    return sigma_ * std::sqrt(detail::TWO * detail::LN2);
}

double RayleighDistribution::getEntropy() const {
    double ls;
    withCacheSnapshot([&] { ls = logSigma_; });
    return detail::ONE + ls - detail::HALF * detail::LN2 + detail::HALF * detail::EULER_MASCHERONI;
}

//==============================================================================
// 13. SMART AUTO-DISPATCH BATCH OPERATIONS
//==============================================================================

void RayleighDistribution::getProbability(std::span<const double> values, std::span<double> results,
                                          const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::PDF,
        [](const RayleighDistribution& d, double x) { return d.getProbability(x); },
        [](const RayleighDistribution& d, const double* vals, double* res, size_t count) {
            double nhis, lnc;
            d.withCacheSnapshot([&] {
                nhis = d.negHalfInvSigmaSquared_;
                lnc = d.logNormConst_;
            });
            d.getProbabilityBatchUnsafeImpl(vals, res, count, nhis, lnc);
        },
        [](const RayleighDistribution& d, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double nhis, lnc;
            d.withCacheSnapshot([&] {
                nhis = d.negHalfInvSigmaSquared_;
                lnc = d.logNormConst_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::PDF),
                [&](std::size_t start, std::size_t len) {
                    d.getProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                    nhis, lnc);
                });
        },
        [](const RayleighDistribution& d, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double nhis, lnc;
            d.withCacheSnapshot([&] {
                nhis = d.negHalfInvSigmaSquared_;
                lnc = d.logNormConst_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len, nhis,
                                                lnc);
            });
        });
}

void RayleighDistribution::getLogProbability(std::span<const double> values,
                                             std::span<double> results,
                                             const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::LOG_PDF,
        [](const RayleighDistribution& d, double x) { return d.getLogProbability(x); },
        [](const RayleighDistribution& d, const double* vals, double* res, size_t count) {
            double nhis, lnc;
            d.withCacheSnapshot([&] {
                nhis = d.negHalfInvSigmaSquared_;
                lnc = d.logNormConst_;
            });
            d.getLogProbabilityBatchUnsafeImpl(vals, res, count, nhis, lnc);
        },
        [](const RayleighDistribution& d, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double nhis, lnc;
            d.withCacheSnapshot([&] {
                nhis = d.negHalfInvSigmaSquared_;
                lnc = d.logNormConst_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::LOG_PDF),
                [&](std::size_t start, std::size_t len) {
                    d.getLogProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                       nhis, lnc);
                });
        },
        [](const RayleighDistribution& d, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double nhis, lnc;
            d.withCacheSnapshot([&] {
                nhis = d.negHalfInvSigmaSquared_;
                lnc = d.logNormConst_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getLogProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                   nhis, lnc);
            });
        });
}

void RayleighDistribution::getCumulativeProbability(std::span<const double> values,
                                                    std::span<double> results,
                                                    const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::CDF,
        [](const RayleighDistribution& d, double x) { return d.getCumulativeProbability(x); },
        [](const RayleighDistribution& d, const double* vals, double* res, size_t count) {
            double nhis;
            d.withCacheSnapshot([&] { nhis = d.negHalfInvSigmaSquared_; });
            d.getCumulativeProbabilityBatchUnsafeImpl(vals, res, count, nhis);
        },
        [](const RayleighDistribution& d, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double nhis;
            d.withCacheSnapshot([&] { nhis = d.negHalfInvSigmaSquared_; });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::CDF),
                [&](std::size_t start, std::size_t len) {
                    d.getCumulativeProbabilityBatchUnsafeImpl(vals.data() + start,
                                                              res.data() + start, len, nhis);
                });
        },
        [](const RayleighDistribution& d, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double nhis;
            d.withCacheSnapshot([&] { nhis = d.negHalfInvSigmaSquared_; });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getCumulativeProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start,
                                                          len, nhis);
            });
        });
}

//==============================================================================
// 14. EXPLICIT STRATEGY BATCH OPERATIONS
//==============================================================================

//==============================================================================
// 15. COMPARISON OPERATORS
//==============================================================================

bool RayleighDistribution::operator==(const RayleighDistribution& other) const {
    // d == d would lock the same shared_mutex twice from one thread (undefined).
    if (this == &other)
        return true;
    std::shared_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
    std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
    std::lock(lock1, lock2);
    return std::fabs(sigma_ - other.sigma_) < detail::ULTRA_HIGH_PRECISION_TOLERANCE;
}

bool RayleighDistribution::operator!=(const RayleighDistribution& other) const {
    return !(*this == other);
}

//==============================================================================
// 16. STREAM OPERATORS
//==============================================================================

std::ostream& operator<<(std::ostream& os, const RayleighDistribution& d) {
    return os << d.toString();
}

std::istream& operator>>(std::istream& is, RayleighDistribution& d) {
    std::string token;
    is >> token;
    if (!token.starts_with("RayleighDistribution(")) {
        is.setstate(std::ios::failbit);
        return is;
    }
    const size_t sg_pos = token.find("sigma=");
    const size_t close = token.find(")", sg_pos);
    if (sg_pos == std::string::npos || close == std::string::npos) {
        is.setstate(std::ios::failbit);
        return is;
    }
    try {
        const double sg = detail::parse_double(token.substr(sg_pos + 6, close - sg_pos - 6));
        auto result = d.trySetSigma(sg);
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
// Why standalone rather than delegating to WeibullDistribution(k=2, λ=σ√2):
// Rayleigh's CDF and LogPDF depend only on x², eliminating the log(x/λ) term
// that drives Weibull's 8-step pipeline (two transcendentals, one temp buffer).
// The result is a 5-step LogPDF and a 5-step CDF, both with smaller
// temporary-buffer requirements and fewer dependency chains.
//
// LogPDF (5 steps, one temp buffer):
//   temp    = x²                         [vector_multiply(values, values)]
//   temp    = −x²/(2σ²)                  [scalar_multiply(neg_half_inv_sigma2_)]
//   results = log(x)                     [vector_log]
//   results += temp                      [vector_add(temp, results)]
//   results += log_norm_const_           [scalar_add(−2·log(σ))]
// PDF: append vector_exp.
//
// CDF (5 steps, no temp buffer):
//   results = x²                         [vector_multiply(values, values)]
//   results = −x²/(2σ²)                  [scalar_multiply(neg_half_inv_sigma2_)]
//   results = exp(−x²/(2σ²))             [vector_exp]
//   results = −exp(...)                  [scalar_multiply(−1)]
//   results = 1 − exp(−x²/(2σ²))         [scalar_add(1)]
// Contrast with Weibull CDF which also needs 8 steps even though k=2 is
// a special case, because the generic pipeline works on log(x/λ), not x².
//==============================================================================

void RayleighDistribution::getProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double cached_neg_half_inv_sigma2,
    double cached_log_norm_const) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            if (outsideDensity(x)) {
                results[i] = detail::ZERO_DOUBLE;
                continue;
            }
            results[i] =
                std::exp(std::log(x) + cached_log_norm_const + cached_neg_half_inv_sigma2 * x * x);
        }
        return;
    }

    std::vector<double, arch::simd::aligned_allocator<double>> temp(count);

    // Step 1: temp = x²
    arch::simd::VectorOps::vector_multiply(values, values, temp.data(), count);
    // Step 2: temp = −x²/(2σ²)
    arch::simd::VectorOps::scalar_multiply(temp.data(), cached_neg_half_inv_sigma2, temp.data(),
                                           count);
    // Step 3: results = log(x)
    arch::simd::VectorOps::vector_log(values, results, count);
    // Step 4: results = log(x) + (−x²/(2σ²))
    arch::simd::VectorOps::vector_add(results, temp.data(), results, count);
    // Step 5: results += logNormConst_
    arch::simd::VectorOps::scalar_add(results, cached_log_norm_const, results, count);
    // PDF: exponentiate
    arch::simd::VectorOps::vector_exp(results, results, count);

    // Fixup: x ≤ 0 is outside support; PDF = 0.
    for (std::size_t i = 0; i < count; ++i) {
        if (outsideDensity(values[i]))
            results[i] = detail::ZERO_DOUBLE;
    }
}

void RayleighDistribution::getLogProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double cached_neg_half_inv_sigma2,
    double cached_log_norm_const) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            if (outsideDensity(x)) {
                results[i] = detail::NEGATIVE_INFINITY;
                continue;
            }
            results[i] = std::log(x) + cached_log_norm_const + cached_neg_half_inv_sigma2 * x * x;
        }
        return;
    }

    std::vector<double, arch::simd::aligned_allocator<double>> temp(count);

    // Step 1: temp = x²
    arch::simd::VectorOps::vector_multiply(values, values, temp.data(), count);
    // Step 2: temp = −x²/(2σ²)
    arch::simd::VectorOps::scalar_multiply(temp.data(), cached_neg_half_inv_sigma2, temp.data(),
                                           count);
    // Step 3: results = log(x)
    arch::simd::VectorOps::vector_log(values, results, count);
    // Step 4: results = log(x) + (−x²/(2σ²))
    arch::simd::VectorOps::vector_add(results, temp.data(), results, count);
    // Step 5: results += logNormConst_
    arch::simd::VectorOps::scalar_add(results, cached_log_norm_const, results, count);

    // Fixup: x ≤ 0 is outside support; LogPDF = −∞.
    for (std::size_t i = 0; i < count; ++i) {
        if (outsideDensity(values[i]))
            results[i] = detail::NEGATIVE_INFINITY;
    }
}

void RayleighDistribution::getCumulativeProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count,
    double cached_neg_half_inv_sigma2) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            if (x <= detail::ZERO_DOUBLE) {
                results[i] = detail::ZERO_DOUBLE;
                continue;
            }
            results[i] = -std::expm1(cached_neg_half_inv_sigma2 * x * x);
        }
        return;
    }

    // Step 1: results = x²
    arch::simd::VectorOps::vector_multiply(values, values, results, count);
    // Step 2: results = −x²/(2σ²)
    arch::simd::VectorOps::scalar_multiply(results, cached_neg_half_inv_sigma2, results, count);
    // Step 3: results = exp(−x²/(2σ²))
    arch::simd::VectorOps::vector_exp(results, results, count);
    // Step 4: results = −exp(...)
    arch::simd::VectorOps::scalar_multiply(results, detail::NEG_ONE, results, count);
    // Step 5: results = 1 − exp(−x²/(2σ²))
    arch::simd::VectorOps::scalar_add(results, detail::ONE, results, count);

    // Fixup: x ≤ 0 is outside support; CDF = 0. Lanes below ½, where 1 − exp(−x²/2σ²) cancels
    // (to exactly 0 below x²/2σ² = ε/2), are redone as −expm1 (no vector expm1).
    for (std::size_t i = 0; i < count; ++i) {
        if (values[i] <= detail::ZERO_DOUBLE)
            results[i] = detail::ZERO_DOUBLE;
        else if (results[i] < detail::HALF)
            results[i] = -std::expm1(cached_neg_half_inv_sigma2 * values[i] * values[i]);
    }
}

//==============================================================================
// 19. PRIVATE COMPUTATIONAL METHODS
//==============================================================================

void RayleighDistribution::updateCacheUnsafe() const noexcept {
    logSigma_ = std::log(sigma_);
    const double inv_sigma2 = detail::ONE / (sigma_ * sigma_);
    negHalfInvSigmaSquared_ = -detail::HALF * inv_sigma2;
    logNormConst_ = -detail::TWO * logSigma_;  // = log(1/σ²)

    // Mean: σ·√(π/2) = σ·SQRT_PI·INV_SQRT_2
    mean_ = sigma_ * detail::SQRT_PI * detail::INV_SQRT_2;

    // Variance: σ²·(4−π)/2
    variance_ = sigma_ * sigma_ * (detail::FOUR - detail::PI) * detail::HALF;

    cache_valid_ = true;
    cacheValidAtomic_.store(true, std::memory_order_release);
    atomicSigma_.store(sigma_, std::memory_order_release);
    atomicParamsValid_.store(true, std::memory_order_release);
}

//==============================================================================
// 20–24. PLACEHOLDERS (maintained for template compliance)
//==============================================================================

}  // namespace stats
