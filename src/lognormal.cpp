#include "libstats/distributions/lognormal.h"

#include "libstats/common/cpu_detection_fwd.h"
#include "libstats/common/distribution_impl_common.h"  // SIMD + parallel (AQ-7)
#include "libstats/core/dispatch_thresholds.h"
#include "libstats/core/dispatch_utils.h"
#include "libstats/core/math_utils.h"
#include "libstats/core/parallel_batch_fit.h"
#include "portable_fma.h"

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

// ½erfc(a) where it is subnormal (a ≳ 26.5), for getSurvival. libm's erfc is good there to a
// few units of the subnormal grid, which is all of a value near the smallest subnormal (macOS:
// erfc(27.2053) returns 0 for 7.6e-324), and halving it rounds a second time. Instead the
// asymptotic form ½erfc(a) = e^(−a²)/(2a√π)·Σₖ (−1)ᵏ(2k − 1)!!/(2a²)ᵏ, whose terms fall below
// 1e-17 by k = 8 from a = 26. a² is split exactly (explicit fma) and the exponent reduced by
// m·ln2 (Cody–Waite, m·kLn2Hi exact for |m| < 2¹¹), so ldexp by 2^m is the one rounding into
// the subnormal range.
[[nodiscard]] double half_erfc_subnormal(double a) noexcept {
    constexpr double kLn2Hi = 6.93147180369123816490e-01;  // 0x3FE62E42FEE00000
    constexpr double kLn2Lo = 1.90821492927058770002e-10;
    if (a > 28.0)
        return detail::ZERO_DOUBLE;  // ½erfc(28) = 3.3e-343, below half the smallest subnormal
    const double a2 = a * a;
    const double a2_lo = detail::fma_portable(a, a, -a2);
    const double u = detail::ONE / (detail::TWO * a2);
    double term = detail::ONE;
    double series = detail::ONE;
    for (int k = 1; k <= 8; ++k) {
        term *= -static_cast<double>(2 * k - 1) * u;
        series += term;
    }
    const double c = std::log(series / (detail::TWO * a * detail::SQRT_PI)) - a2_lo;
    const double m = std::nearbyint((c - a2) / detail::LN2);
    const double r = ((-a2 - m * kLn2Hi) - m * kLn2Lo) + c;
    return std::ldexp(std::exp(r), static_cast<int>(m));
}
}  // namespace

//==============================================================================
// 1. CONSTRUCTORS AND DESTRUCTOR
//==============================================================================

LogNormalDistribution::LogNormalDistribution(double mu, double sigma)
    : DistributionBase(), mu_(mu), sigma_(sigma) {
    validateParameters(mu, sigma);
    updateCacheUnsafe();
}

LogNormalDistribution::LogNormalDistribution(const LogNormalDistribution& other)
    : DistributionBase(other) {
    std::shared_lock<std::shared_mutex> lock(other.cache_mutex_);
    mu_ = other.mu_;
    sigma_ = other.sigma_;
    logSigma_ = other.logSigma_;
    negInv2SigmaSquared_ = other.negInv2SigmaSquared_;
    invSigmaSqrt2_ = other.invSigmaSqrt2_;
    logNormConst_ = other.logNormConst_;
    mean_ = other.mean_;
    variance_ = other.variance_;
    isStandard_ = other.isStandard_;
    atomicMu_.store(mu_, std::memory_order_release);
    atomicSigma_.store(sigma_, std::memory_order_release);
}

LogNormalDistribution& LogNormalDistribution::operator=(const LogNormalDistribution& other) {
    if (this != &other) {
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        mu_ = other.mu_;
        sigma_ = other.sigma_;
        logSigma_ = other.logSigma_;
        negInv2SigmaSquared_ = other.negInv2SigmaSquared_;
        invSigmaSqrt2_ = other.invSigmaSqrt2_;
        logNormConst_ = other.logNormConst_;
        mean_ = other.mean_;
        variance_ = other.variance_;
        isStandard_ = other.isStandard_;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        atomicMu_.store(mu_, std::memory_order_release);
        atomicSigma_.store(sigma_, std::memory_order_release);
    }
    return *this;
}

LogNormalDistribution::LogNormalDistribution(LogNormalDistribution&& other) noexcept
    : DistributionBase(std::move(other)) {
    mu_ = other.mu_;
    sigma_ = other.sigma_;
    logSigma_ = other.logSigma_;
    negInv2SigmaSquared_ = other.negInv2SigmaSquared_;
    invSigmaSqrt2_ = other.invSigmaSqrt2_;
    logNormConst_ = other.logNormConst_;
    mean_ = other.mean_;
    variance_ = other.variance_;
    isStandard_ = other.isStandard_;
    other.mu_ = detail::ZERO_DOUBLE;
    other.sigma_ = detail::ONE;
    other.cache_valid_ = false;
    other.cacheValidAtomic_.store(false, std::memory_order_release);
    atomicMu_.store(mu_, std::memory_order_release);
    atomicSigma_.store(sigma_, std::memory_order_release);
}

LogNormalDistribution& LogNormalDistribution::operator=(LogNormalDistribution&& other) noexcept {
    if (this != &other) {
        // Both locks, as copy-assignment takes, in std::lock order; the source is written, so
        // exclusively (#184).
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::unique_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        mu_ = other.mu_;
        sigma_ = other.sigma_;
        logSigma_ = other.logSigma_;
        negInv2SigmaSquared_ = other.negInv2SigmaSquared_;
        invSigmaSqrt2_ = other.invSigmaSqrt2_;
        logNormConst_ = other.logNormConst_;
        mean_ = other.mean_;
        variance_ = other.variance_;
        isStandard_ = other.isStandard_;
        other.mu_ = detail::ZERO_DOUBLE;
        other.sigma_ = detail::ONE;

        cache_valid_ = false;
        other.cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        other.cacheValidAtomic_.store(false, std::memory_order_release);
        atomicMu_.store(mu_, std::memory_order_release);
        atomicSigma_.store(sigma_, std::memory_order_release);
    }
    return *this;
}

//==============================================================================
// 2. PRIVATE FACTORY METHODS
//==============================================================================

LogNormalDistribution LogNormalDistribution::createUnchecked(double mu, double sigma) noexcept {
    return LogNormalDistribution(mu, sigma, true);
}

LogNormalDistribution::LogNormalDistribution(double mu, double sigma,
                                             bool /*bypassValidation*/) noexcept
    : DistributionBase(), mu_(mu), sigma_(sigma) {
    updateCacheUnsafe();
}

//==============================================================================
// 3. PARAMETER GETTERS AND SETTERS
//==============================================================================

void LogNormalDistribution::setMu(double mu) {
    // Acquire unique lock before reading sigma_ for validation (NEW-TS-3).
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(mu, sigma_);
    mu_ = mu;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void LogNormalDistribution::setSigma(double sigma) {
    // Acquire unique lock before reading mu_ for validation (NEW-TS-3).
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(mu_, sigma);
    sigma_ = sigma;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void LogNormalDistribution::setParameters(double mu, double sigma) {
    validateParameters(mu, sigma);
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    mu_ = mu;
    sigma_ = sigma;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

double LogNormalDistribution::getMean() const {
    double m;
    withCacheSnapshot([&] { m = mean_; });
    return m;
}

double LogNormalDistribution::getVariance() const {
    double v;
    withCacheSnapshot([&] { v = variance_; });
    return v;
}

double LogNormalDistribution::getSkewness() const {
    double sigma;
    withCacheSnapshot([&] { sigma = sigma_; });
    const double esigma2 = std::exp(sigma * sigma);
    return (esigma2 + detail::TWO) * std::sqrt(esigma2 - detail::ONE);
}

double LogNormalDistribution::getKurtosis() const {
    double sigma;
    withCacheSnapshot([&] { sigma = sigma_; });
    const double s2 = sigma * sigma;
    return std::exp(detail::FOUR * s2) + detail::TWO * std::exp(detail::THREE * s2) +
           detail::THREE * std::exp(detail::TWO * s2) - detail::SIX;
}

//==============================================================================
// 4. RESULT-BASED SETTERS
//==============================================================================

VoidResult LogNormalDistribution::trySetMu(double mu) noexcept {
    // Acquire unique lock before reading sigma_ for validation (NEW-TS-3).
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateLogNormalParameters(mu, sigma_);
    if (v.isError())
        return v;
    mu_ = mu;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult LogNormalDistribution::trySetSigma(double sigma) noexcept {
    // Acquire unique lock before reading mu_ for validation (NEW-TS-3).
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateLogNormalParameters(mu_, sigma);
    if (v.isError())
        return v;
    sigma_ = sigma;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult LogNormalDistribution::trySetParameters(double mu, double sigma) noexcept {
    auto v = validateLogNormalParameters(mu, sigma);
    if (v.isError())
        return v;
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    mu_ = mu;
    sigma_ = sigma;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult LogNormalDistribution::validateCurrentParameters() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return validateLogNormalParameters(mu_, sigma_);
}

//==============================================================================
// 5. CORE PROBABILITY METHODS
//==============================================================================

double LogNormalDistribution::getProbability(double x) const {
    if (x <= detail::ZERO_DOUBLE)
        return detail::ZERO_DOUBLE;

    double mu, ni2s2, lnc;
    withCacheSnapshot([&] {
        mu = mu_;
        ni2s2 = negInv2SigmaSquared_;
        lnc = logNormConst_;
    });
    const double log_x = std::log(x);
    const double z = log_x - mu;
    return std::exp(ni2s2 * z * z - log_x + lnc);
}

double LogNormalDistribution::getLogProbability(double x) const {
    if (x <= detail::ZERO_DOUBLE)
        return detail::NEGATIVE_INFINITY;

    double mu, ni2s2, lnc;
    withCacheSnapshot([&] {
        mu = mu_;
        ni2s2 = negInv2SigmaSquared_;
        lnc = logNormConst_;
    });
    const double z = std::log(x) - mu;
    return ni2s2 * z * z - std::log(x) + lnc;
}

double LogNormalDistribution::getCumulativeProbability(double x) const {
    if (x <= detail::ZERO_DOUBLE)
        return detail::ZERO_DOUBLE;

    double mu, inv_sigma_sqrt2;
    withCacheSnapshot([&] {
        mu = mu_;
        inv_sigma_sqrt2 = invSigmaSqrt2_;
    });
    // The erf argument as the batch path forms it (#110), so the two agree bit for bit
    // wherever the batch takes its scalar loop.
    return detail::normal_cdf_from_erf_arg((std::log(x) - mu) * inv_sigma_sqrt2);
}

double LogNormalDistribution::getSurvival(double x) const {
    if (x <= detail::ZERO_DOUBLE)
        return detail::ONE;

    double mu, inv_sigma_sqrt2;
    withCacheSnapshot([&] {
        mu = mu_;
        inv_sigma_sqrt2 = invSigmaSqrt2_;
    });
    // Φ(−z) = ½erfc(w), w = z/√2 > 0, through the shared erfc branch; log(+inf) gives 0.
    const double w = (std::log(x) - mu) * inv_sigma_sqrt2;
    const double s = detail::normal_cdf_from_erf_arg(-w);
    if (s < std::numeric_limits<double>::min() && std::isfinite(w))
        return half_erfc_subnormal(w);  // the same erfc argument
    return s;
}

double LogNormalDistribution::getQuantile(double p) const {
    if (std::isnan(p))
        return std::numeric_limits<double>::quiet_NaN();  // NaN in, NaN out (AR D3)
    if (p < detail::ZERO_DOUBLE || p > detail::ONE) {
        throw std::invalid_argument("Probability must be between 0 and 1");
    }
    if (p == detail::ZERO_DOUBLE)
        return detail::ZERO_DOUBLE;
    if (p == detail::ONE)
        return std::numeric_limits<double>::infinity();

    double mu, sigma;
    withCacheSnapshot([&] {
        mu = mu_;
        sigma = sigma_;
    });
    return std::exp(mu + sigma * detail::inverse_normal_cdf(p));
}

double LogNormalDistribution::sample(std::mt19937& rng) const {
    double cached_mu, cached_sigma;
    withCacheSnapshot([&] {
        cached_mu = mu_;
        cached_sigma = sigma_;
    });
    std::normal_distribution<double> norm(cached_mu, cached_sigma);
    return std::exp(norm(rng));
}

std::vector<double> LogNormalDistribution::sample(std::mt19937& rng, size_t n) const {
    std::vector<double> samples;
    samples.reserve(n);

    double cached_mu, cached_sigma;
    withCacheSnapshot([&] {
        cached_mu = mu_;
        cached_sigma = sigma_;
    });
    std::normal_distribution<double> norm(cached_mu, cached_sigma);
    for (size_t i = 0; i < n; ++i) {
        samples.push_back(std::exp(norm(rng)));
    }
    return samples;
}

//==============================================================================
// 6. DISTRIBUTION MANAGEMENT
//==============================================================================

void LogNormalDistribution::fit(const std::vector<double>& values) {
    if (values.empty())
        throw std::invalid_argument("Cannot fit distribution to empty data");
    for (double v : values)
        if (v <= detail::ZERO_DOUBLE || !std::isfinite(v))
            throw std::invalid_argument(
                "Log-normal distribution requires strictly positive finite values");

    // A-11: replicate GaussianDistribution::fit() logic on log-transformed data.
    // Using the same Welford one-pass algorithm as GaussianDistribution::fit()
    // ensures future improvements to that algorithm propagate here when reviewed.
    const std::size_t n = values.size();
    double running_mean = 0.0, running_m2 = 0.0;
    std::size_t count = 0;
    for (double v : values) {
        const double lv = std::log(v);
        ++count;
        const double delta = lv - running_mean;
        running_mean += delta / static_cast<double>(count);
        running_m2 += delta * (lv - running_mean);
    }
    // Sample standard deviation (n-1), matching GaussianDistribution::fit()
    const double sigma_hat =
        (n > 1) ? std::sqrt(running_m2 / static_cast<double>(n - 1)) : detail::MIN_STD_DEV;

    setParameters(running_mean, sigma_hat > detail::ZERO_DOUBLE ? sigma_hat : detail::MIN_STD_DEV);
}

void LogNormalDistribution::parallelBatchFit(const std::vector<std::vector<double>>& datasets,
                                             std::vector<LogNormalDistribution>& results) {
    detail::batchFitParallel(datasets, results);
}

void LogNormalDistribution::reset() noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    mu_ = detail::ZERO_DOUBLE;
    sigma_ = detail::ONE;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);  // NEW-TS-4
    updateCacheUnsafe();
}

std::string LogNormalDistribution::toString() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    std::ostringstream oss;
    oss << std::setprecision(std::numeric_limits<double>::max_digits10);
    oss << "LogNormalDistribution(mu=" << mu_ << ",sigma=" << sigma_ << ")";
    return oss.str();
}

//==============================================================================
// 12. DISTRIBUTION-SPECIFIC UTILITY METHODS
//==============================================================================

double LogNormalDistribution::getMuAtomic() const noexcept {
    if (atomicParamsValid_.load(std::memory_order_acquire)) {
        return atomicMu_.load(std::memory_order_acquire);
    }
    return getMu();
}

double LogNormalDistribution::getSigmaAtomic() const noexcept {
    if (atomicParamsValid_.load(std::memory_order_acquire)) {
        return atomicSigma_.load(std::memory_order_acquire);
    }
    return getSigma();
}

double LogNormalDistribution::getMode() const {
    double mu, sigma;
    withCacheSnapshot([&] {
        mu = mu_;
        sigma = sigma_;
    });
    return std::exp(mu - sigma * sigma);
}

double LogNormalDistribution::getMedian() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return std::exp(mu_);
}

double LogNormalDistribution::getEntropy() const {
    double ls, mu;
    withCacheSnapshot([&] {
        ls = logSigma_;
        mu = mu_;
    });
    return ls + mu + detail::HALF * (detail::ONE + detail::LN_2PI);
}

//==============================================================================
// 13. SMART AUTO-DISPATCH BATCH OPERATIONS
//==============================================================================

void LogNormalDistribution::getProbability(std::span<const double> values,
                                           std::span<double> results,
                                           const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::PDF,
        [](const LogNormalDistribution& d, double x) { return d.getProbability(x); },
        [](const LogNormalDistribution& d, const double* vals, double* res, size_t count) {
            double mu, ni2s2, lnc;
            d.withCacheSnapshot([&] {
                mu = d.mu_;
                ni2s2 = d.negInv2SigmaSquared_;
                lnc = d.logNormConst_;
            });
            d.getProbabilityBatchUnsafeImpl(vals, res, count, mu, ni2s2, lnc);
        },
        [](const LogNormalDistribution& d, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double mu, ni2s2, lnc;
            d.withCacheSnapshot([&] {
                mu = d.mu_;
                ni2s2 = d.negInv2SigmaSquared_;
                lnc = d.logNormConst_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::PDF),
                [&](std::size_t start, std::size_t len) {
                    d.getProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                    mu, ni2s2, lnc);
                });
        },
        [](const LogNormalDistribution& d, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double mu, ni2s2, lnc;
            d.withCacheSnapshot([&] {
                mu = d.mu_;
                ni2s2 = d.negInv2SigmaSquared_;
                lnc = d.logNormConst_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len, mu,
                                                ni2s2, lnc);
            });
        });
}

void LogNormalDistribution::getLogProbability(std::span<const double> values,
                                              std::span<double> results,
                                              const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::LOG_PDF,
        [](const LogNormalDistribution& d, double x) { return d.getLogProbability(x); },
        [](const LogNormalDistribution& d, const double* vals, double* res, size_t count) {
            double mu, ni2s2, lnc;
            d.withCacheSnapshot([&] {
                mu = d.mu_;
                ni2s2 = d.negInv2SigmaSquared_;
                lnc = d.logNormConst_;
            });
            d.getLogProbabilityBatchUnsafeImpl(vals, res, count, mu, ni2s2, lnc);
        },
        [](const LogNormalDistribution& d, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double mu, ni2s2, lnc;
            d.withCacheSnapshot([&] {
                mu = d.mu_;
                ni2s2 = d.negInv2SigmaSquared_;
                lnc = d.logNormConst_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::LOG_PDF),
                [&](std::size_t start, std::size_t len) {
                    d.getLogProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                       mu, ni2s2, lnc);
                });
        },
        [](const LogNormalDistribution& d, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double mu, ni2s2, lnc;
            d.withCacheSnapshot([&] {
                mu = d.mu_;
                ni2s2 = d.negInv2SigmaSquared_;
                lnc = d.logNormConst_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getLogProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len, mu,
                                                   ni2s2, lnc);
            });
        });
}

void LogNormalDistribution::getCumulativeProbability(std::span<const double> values,
                                                     std::span<double> results,
                                                     const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::CDF,
        [](const LogNormalDistribution& d, double x) { return d.getCumulativeProbability(x); },
        [](const LogNormalDistribution& d, const double* vals, double* res, size_t count) {
            double mu, iss2;
            d.withCacheSnapshot([&] {
                mu = d.mu_;
                iss2 = d.invSigmaSqrt2_;
            });
            d.getCumulativeProbabilityBatchUnsafeImpl(vals, res, count, mu, iss2);
        },
        [](const LogNormalDistribution& d, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;

            double mu, iss2;
            d.withCacheSnapshot([&] {
                mu = d.mu_;
                iss2 = d.invSigmaSqrt2_;
            });
            constexpr std::size_t CHUNK = 1024;
            ParallelUtils::parallelForSlices(
                count, CHUNK,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::CDF),
                [&](std::size_t start, std::size_t len) {
                    d.getCumulativeProbabilityBatchUnsafeImpl(vals.data() + start,
                                                              res.data() + start, len, mu, iss2);
                });
        },
        [](const LogNormalDistribution& d, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;

            double mu, iss2;
            d.withCacheSnapshot([&] {
                mu = d.mu_;
                iss2 = d.invSigmaSqrt2_;
            });
            constexpr std::size_t CHUNK = 1024;
            pool.parallelForSlices(count, CHUNK, [&](std::size_t start, std::size_t len) {
                d.getCumulativeProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start,
                                                          len, mu, iss2);
            });
        });
}

//==============================================================================
// 14. EXPLICIT STRATEGY BATCH OPERATIONS
//==============================================================================

//==============================================================================
// 15. COMPARISON OPERATORS
//==============================================================================

bool LogNormalDistribution::operator==(const LogNormalDistribution& other) const {
    // d == d would lock the same shared_mutex twice from one thread (undefined).
    if (this == &other)
        return true;
    std::shared_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
    std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
    std::lock(lock1, lock2);
    return std::fabs(mu_ - other.mu_) < detail::ULTRA_HIGH_PRECISION_TOLERANCE &&
           std::fabs(sigma_ - other.sigma_) < detail::ULTRA_HIGH_PRECISION_TOLERANCE;
}

bool LogNormalDistribution::operator!=(const LogNormalDistribution& other) const {
    return !(*this == other);
}

//==============================================================================
// 16. STREAM OPERATORS
//==============================================================================

std::ostream& operator<<(std::ostream& os, const LogNormalDistribution& d) {
    return os << d.toString();
}

std::istream& operator>>(std::istream& is, LogNormalDistribution& d) {
    std::string token;
    is >> token;
    if (!token.starts_with("LogNormalDistribution(")) {
        is.setstate(std::ios::failbit);
        return is;
    }
    const size_t mu_pos = token.find("mu=");
    const size_t comma = token.find(",", mu_pos);
    const size_t sigma_pos = token.find("sigma=");
    const size_t close = token.find(")", sigma_pos);
    if (mu_pos == std::string::npos || comma == std::string::npos ||
        sigma_pos == std::string::npos || close == std::string::npos) {
        is.setstate(std::ios::failbit);
        return is;
    }
    try {
        const double mu = detail::parse_double(token.substr(mu_pos + 3, comma - mu_pos - 3));
        const double sigma =
            detail::parse_double(token.substr(sigma_pos + 6, close - sigma_pos - 6));
        auto result = d.trySetParameters(mu, sigma);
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
// Compute+fixup pattern: SIMD runs over the full array assuming in-support
// inputs (x > 0), then a scalar fixup zeroes/neginfs any x <= 0 elements.
// Callers passing log-normal data rarely supply x <= 0, so the fixup is
// almost always a no-op.
//
// LogPDF pipeline (six steps):
//   temp    = log(x)                 [vector_log]
//   results = log(x) − μ  (= z)      [scalar_add(temp, −mu)]
//   results = z²                      [vector_multiply(results, results)]
//   results = −z²/(2σ²)              [scalar_multiply(neg_inv_2sigma2)]
//   results −= log(x)                 [vector_subtract(results, temp)]
//   results += log_norm_const         [scalar_add]
//
// PDF: identical then vector_exp.
// CDF: vector_log → scalar_add(−μ) → scalar_multiply(inv_sigma_sqrt2)
//      → vector_erf → scalar_add(1) → scalar_multiply(0.5)
//==============================================================================

void LogNormalDistribution::getProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double cached_mu,
    double cached_neg_inv_2sigma2, double cached_log_norm_const) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            if (x <= detail::ZERO_DOUBLE) {
                results[i] = detail::ZERO_DOUBLE;
            } else {
                const double lx = std::log(x);
                const double z = lx - cached_mu;
                results[i] = std::exp(cached_neg_inv_2sigma2 * z * z - lx + cached_log_norm_const);
            }
        }
        return;
    }

    std::vector<double, arch::simd::aligned_allocator<double>> temp(count);

    // Step 1: temp = log(x)
    arch::simd::VectorOps::vector_log(values, temp.data(), count);
    // Step 2: results = log(x) − μ  (z)
    arch::simd::VectorOps::scalar_add(temp.data(), -cached_mu, results, count);
    // Step 3: results = z²
    arch::simd::VectorOps::vector_multiply(results, results, results, count);
    // Step 4: results = −z²/(2σ²)
    arch::simd::VectorOps::scalar_multiply(results, cached_neg_inv_2sigma2, results, count);
    // Step 5: results = −z²/(2σ²) − log(x)
    arch::simd::VectorOps::vector_subtract(results, temp.data(), results, count);
    // Step 6: results += log_norm_const
    arch::simd::VectorOps::scalar_add(results, cached_log_norm_const, results, count);
    // PDF: exponentiate
    arch::simd::VectorOps::vector_exp(results, results, count);

    // Fixup: x <= 0 is outside support; PDF = 0.
    for (std::size_t i = 0; i < count; ++i) {
        if (values[i] <= detail::ZERO_DOUBLE)
            results[i] = detail::ZERO_DOUBLE;
    }
}

void LogNormalDistribution::getLogProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double cached_mu,
    double cached_neg_inv_2sigma2, double cached_log_norm_const) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            if (x <= detail::ZERO_DOUBLE) {
                results[i] = detail::NEGATIVE_INFINITY;
            } else {
                const double lx = std::log(x);
                const double z = lx - cached_mu;
                results[i] = cached_neg_inv_2sigma2 * z * z - lx + cached_log_norm_const;
            }
        }
        return;
    }

    std::vector<double, arch::simd::aligned_allocator<double>> temp(count);

    // Step 1: temp = log(x)
    arch::simd::VectorOps::vector_log(values, temp.data(), count);
    // Step 2: results = log(x) − μ  (z)
    arch::simd::VectorOps::scalar_add(temp.data(), -cached_mu, results, count);
    // Step 3: results = z²
    arch::simd::VectorOps::vector_multiply(results, results, results, count);
    // Step 4: results = −z²/(2σ²)
    arch::simd::VectorOps::scalar_multiply(results, cached_neg_inv_2sigma2, results, count);
    // Step 5: results = −z²/(2σ²) − log(x)
    arch::simd::VectorOps::vector_subtract(results, temp.data(), results, count);
    // Step 6: results += log_norm_const
    arch::simd::VectorOps::scalar_add(results, cached_log_norm_const, results, count);

    // Fixup: x <= 0 is outside support; LogPDF = −∞.
    for (std::size_t i = 0; i < count; ++i) {
        if (values[i] <= detail::ZERO_DOUBLE)
            results[i] = detail::NEGATIVE_INFINITY;
    }
}

void LogNormalDistribution::getCumulativeProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double cached_mu,
    double cached_inv_sigma_sqrt2) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            if (x <= detail::ZERO_DOUBLE) {
                results[i] = detail::ZERO_DOUBLE;
            } else {
                // erf argument: (log(x) − μ) / (σ√2) = (log(x) − μ) * inv_sigma_sqrt2
                const double z = (std::log(x) - cached_mu) * cached_inv_sigma_sqrt2;
                // z already carries the 1/sqrt(2) factor via cached_inv_sigma_sqrt2.
                results[i] = detail::normal_cdf_from_erf_arg(z);
            }
        }
        return;
    }

    std::vector<double, arch::simd::aligned_allocator<double>> temp(count);

    // Step 1: temp = log(x)
    arch::simd::VectorOps::vector_log(values, temp.data(), count);
    // Step 2: temp = log(x) − μ
    arch::simd::VectorOps::scalar_add(temp.data(), -cached_mu, temp.data(), count);
    // Step 2b: temp = (log(x) − μ) / (σ√2)  — this is the erf argument w,
    // kept around (rather than overwritten in place) so the per-lane
    // tail fixup below can see it.
    arch::simd::VectorOps::scalar_multiply(temp.data(), cached_inv_sigma_sqrt2, temp.data(), count);
    // Step 3: results = erf(w)
    arch::simd::VectorOps::vector_erf(temp.data(), results, count);
    // Step 4: results = 1 + erf(w)
    arch::simd::VectorOps::scalar_add(results, detail::ONE, results, count);
    // Step 5: results = 0.5·(1 + erf(w))
    arch::simd::VectorOps::scalar_multiply(results, detail::HALF, results, count);

    // Per-lane tail fixup (#49): no vectorized erfc exists yet (tracked
    // alongside the corvus adoption discussion, PLAN #47/#52 — a
    // vectorized erfc would let this whole path use the tail-branched
    // form directly, the way detail::normal_cdf now does). The plain
    // erf form's relative error is ~ulp(1)/(2F): below w = -1
    // (F < 0.079) it passes ~1.4e-15 and grows without bound toward the
    // z<0 cancellation floor, crossing the gate's 2e-14 relative floor
    // near w ≈ -1.7. Fixing up from w = -1 bounds the non-fixed lanes at
    // ~1.4e-15 with an order of margin, while the bulk of typical
    // (mode-centred) data stays fully vectorized.
    for (std::size_t i = 0; i < count; ++i) {
        const double w = temp[i];
        if (w < -detail::ONE) {
            results[i] = detail::normal_cdf_left_tail(w);
        }
    }

    // Fixup: x <= 0 is outside support; CDF = 0.
    for (std::size_t i = 0; i < count; ++i) {
        if (values[i] <= detail::ZERO_DOUBLE)
            results[i] = detail::ZERO_DOUBLE;
    }
}

//==============================================================================
// 19. PRIVATE COMPUTATIONAL METHODS
//==============================================================================

void LogNormalDistribution::updateCacheUnsafe() const noexcept {
    // Core derived quantities
    logSigma_ = std::log(sigma_);
    const double s2 = sigma_ * sigma_;
    negInv2SigmaSquared_ = -detail::HALF / s2;
    invSigmaSqrt2_ = detail::INV_SQRT_2 / sigma_;  // 1/(σ√2)

    // LogPDF normalisation constant: −log(σ) − ½ log(2π)
    logNormConst_ = -logSigma_ - detail::HALF_LN_2PI;

    // Moments
    mean_ = std::exp(mu_ + detail::HALF * s2);
    variance_ = std::expm1(s2) * std::exp(detail::TWO * mu_ + s2);

    // Optimization flag
    isStandard_ = (std::fabs(mu_) <= detail::DEFAULT_TOLERANCE &&
                   std::fabs(sigma_ - detail::ONE) <= detail::DEFAULT_TOLERANCE);

    cache_valid_ = true;
    cacheValidAtomic_.store(true, std::memory_order_release);
    atomicMu_.store(mu_, std::memory_order_release);
    atomicSigma_.store(sigma_, std::memory_order_release);
    atomicParamsValid_.store(true, std::memory_order_release);
}

//==============================================================================
// 20–24. PLACEHOLDERS (maintained for template compliance)
//==============================================================================

}  // namespace stats
