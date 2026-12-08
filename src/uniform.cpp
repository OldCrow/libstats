#include "libstats/distributions/uniform.h"

#include "libstats/common/distribution_impl_common.h"  // SIMD + parallel (AQ-7)
#include "libstats/core/math_constants.h"
#include "libstats/core/parallel_batch_fit.h"
#include "libstats/core/statistical_constants.h"

// Core functionality - lightweight headers
#include "libstats/core/dispatch_thresholds.h"
#include "libstats/core/dispatch_utils.h"
#include "libstats/core/log_space_ops.h"
#include "libstats/core/math_utils.h"
#include "libstats/core/statistical_constants.h"

// Platform headers - use forward declarations where available
#include "libstats/common/cpu_detection_fwd.h"  // Lightweight CPU detection
// Note: parallel_execution.h is transitively included via dispatch_utils.h
// Note: thread_pool.h and work_stealing_pool.h are transitively included via dispatch_utils.h

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

namespace stats {

namespace {
// Width-dependent forms that hold when b − a overflows (DH2 S2). Each equals the direct form
// bit for bit whenever the width is finite (halving and doubling are exact), so the direct form
// is kept on that path and these are reached only from an overflowed width.
//   a + t·(b − a)      →  2·(a/2 + t·h),      h = b/2 − a/2
//   (x − a)/(b − a)    →  (x/2 − a/2)/h
[[nodiscard]] inline double uniformAffine(double a, double t, double width,
                                          double half_width) noexcept {
    if (std::isfinite(width))
        return a + t * width;
    return detail::TWO * (detail::HALF * a + t * half_width);
}

// F(x) on [a, b], by division rather than by the cached 1/(b − a). The reciprocal is subnormal
// from width 4.5e307 (U(−DBL_MAX, 0).cdf(0) = 1 − 1.1e-16) and +inf at a subnormal width
// (U(0, 1e-320).cdf(5e-321) = inf), and even at ordinary widths w·fl(1/w) need not be 1
// (49·fl(1/49) = 1 − 1.1e-16). The quotient is correctly rounded, exactly 0 at a and 1 at b
// (fl(b − a)/fl(b − a)), and monotone in x.
[[nodiscard]] inline double uniformCdfInterior(double x, double a, double b) noexcept {
    const double width = b - a;
    if (std::isfinite(width))
        return (x - a) / width;
    return (detail::HALF * x - detail::HALF * a) / (detail::HALF * b - detail::HALF * a);
}

// S(x) on [a, b], the CDF's quotient mirrored: b − x is exact near b (Sterbenz), so the upper end
// keeps full relative precision where 1 − (x − a)/(b − a) carries the quotient's rounding.
[[nodiscard]] inline double uniformSurvivalInterior(double x, double a, double b) noexcept {
    const double width = b - a;
    if (std::isfinite(width))
        return (b - x) / width;
    return (detail::HALF * b - detail::HALF * x) / (detail::HALF * b - detail::HALF * a);
}

// PARALLEL and WORK_STEALING run the batch kernel over slices of this many elements (#191).
constexpr std::size_t kBatchSlice = 1024;
}  // namespace

//==============================================================================
// 1. CONSTRUCTORS AND DESTRUCTORS
//==============================================================================

UniformDistribution::UniformDistribution(double a, double b) : DistributionBase(), a_(a), b_(b) {
    validateParameters(a, b);
    // Cache will be updated on first use
}

UniformDistribution::UniformDistribution(const UniformDistribution& other)
    : DistributionBase(other) {
    std::shared_lock<std::shared_mutex> lock(other.cache_mutex_);
    a_ = other.a_;
    b_ = other.b_;
    // Cache will be updated on first use
}

UniformDistribution& UniformDistribution::operator=(const UniformDistribution& other) {
    if (this != &other) {
        // Both locks at once, in std::lock's deadlock-free order, as the other distributions do;
        // this assignment took none, so it read other's bounds mid-update.
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        a_ = other.a_;
        b_ = other.b_;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        atomicParamsValid_.store(false, std::memory_order_release);
    }
    return *this;
}

UniformDistribution::UniformDistribution(UniformDistribution&& other) noexcept
    : DistributionBase(std::move(other)) {
    a_ = other.a_;
    b_ = other.b_;
    other.a_ = detail::ZERO_DOUBLE;
    other.b_ = detail::ONE;
    other.cache_valid_ = false;
    other.cacheValidAtomic_.store(false, std::memory_order_release);
    other.atomicParamsValid_.store(false, std::memory_order_release);
    // Cache will be updated on first use
}

UniformDistribution& UniformDistribution::operator=(UniformDistribution&& other) noexcept {
    if (this != &other) {
        // Both locks, as copy-assignment takes, in std::lock order; the source is written, so
        // exclusively (#184).
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::unique_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        a_ = other.a_;
        b_ = other.b_;
        other.a_ = detail::ZERO_DOUBLE;
        other.b_ = detail::ONE;

        cache_valid_ = false;
        other.cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        atomicParamsValid_.store(false, std::memory_order_release);
        other.cacheValidAtomic_.store(false, std::memory_order_release);
        other.atomicParamsValid_.store(false, std::memory_order_release);
    }
    return *this;
}

//==========================================================================
// 2. SAFE FACTORY METHODS (Exception-free construction)
//==========================================================================

// Note: All methods in this section currently implemented inline in the header
// This section maintained for template compliance

//==============================================================================
// 3. PARAMETER GETTERS AND SETTERS
//==============================================================================

void UniformDistribution::setLowerBound(double a) {
    // Validate against the upper bound and write under one lock: a copy validated outside
    // it let a concurrent setUpperBound leave a >= b.
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(a, b_);
    a_ = a;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);

    // CRITICAL: Invalidate atomic parameters when parameters change
    atomicParamsValid_.store(false, std::memory_order_release);
}

void UniformDistribution::setUpperBound(double b) {
    // Validate against the lower bound and write under one lock: a copy validated outside
    // it let a concurrent setLowerBound leave a >= b.
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(a_, b);
    b_ = b;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);

    // CRITICAL: Invalidate atomic parameters when parameters change
    atomicParamsValid_.store(false, std::memory_order_release);
}

void UniformDistribution::setBounds(double a, double b) {
    validateParameters(a, b);
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    a_ = a;
    b_ = b;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);

    // CRITICAL: Invalidate atomic parameters when parameters change
    atomicParamsValid_.store(false, std::memory_order_release);
}

void UniformDistribution::setParameters(double a, double b) {
    validateParameters(a, b);
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    a_ = a;
    b_ = b;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);

    // CRITICAL: Invalidate atomic parameters when parameters change
    atomicParamsValid_.store(false, std::memory_order_release);
}

double UniformDistribution::getMean() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    if (!cache_valid_) {
        lock.unlock();
        std::unique_lock<std::shared_mutex> ulock(cache_mutex_);
        if (!cache_valid_)
            updateCacheUnsafe();
        return midpoint_;  // snapshot + early return under unique_lock
    }
    return midpoint_;
}

double UniformDistribution::getVariance() const {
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

double UniformDistribution::getWidth() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    if (!cache_valid_) {
        lock.unlock();
        std::unique_lock<std::shared_mutex> ulock(cache_mutex_);
        if (!cache_valid_)
            updateCacheUnsafe();
        return width_;  // snapshot + early return under unique_lock
    }
    return width_;
}

//==============================================================================
// 4. RESULT-BASED SETTERS
//==============================================================================

VoidResult UniformDistribution::trySetLowerBound(double a) noexcept {
    // One lock for the validation and the write (see setLowerBound).
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto validation = validateUniformParameters(a, b_);
    if (validation.isError()) {
        return validation;
    }
    a_ = a;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);

    return VoidResult::ok({});
}

VoidResult UniformDistribution::trySetUpperBound(double b) noexcept {
    // One lock for the validation and the write (see setUpperBound).
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto validation = validateUniformParameters(a_, b);
    if (validation.isError()) {
        return validation;
    }
    b_ = b;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);

    return VoidResult::ok({});
}

VoidResult UniformDistribution::trySetParameters(double a, double b) noexcept {
    auto validation = validateUniformParameters(a, b);
    if (validation.isError()) {
        return validation;
    }

    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    a_ = a;
    b_ = b;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);

    // Invalidate atomic parameters when parameters change
    atomicParamsValid_.store(false, std::memory_order_release);

    return VoidResult::ok({});
}

//==============================================================================
// 5. CORE PROBABILITY METHODS
//==============================================================================

double UniformDistribution::getProbability(double x) const {
    // Ensure cache is valid once before using - using the same pattern as other methods
    if (std::isnan(x))
        return std::numeric_limits<double>::quiet_NaN();
    double lo, hi, inv_w;
    bool is_unit;
    withCacheSnapshot([&] {
        lo = a_;
        hi = b_;
        is_unit = isUnitInterval_;
        inv_w = invWidth_;
    });
    if (x < lo || x > hi)
        return detail::ZERO_DOUBLE;
    if (is_unit)
        return detail::ONE;
    return inv_w;
}

double UniformDistribution::getLogProbability(double x) const {
    // Ensure cache is valid
    if (std::isnan(x))
        return std::numeric_limits<double>::quiet_NaN();
    double lo, hi, log_inv_w;
    bool is_unit;
    withCacheSnapshot([&] {
        lo = a_;
        hi = b_;
        is_unit = isUnitInterval_;
        log_inv_w = logInvWidth_;
    });
    if (x < lo || x > hi)
        return detail::NEGATIVE_INFINITY;
    if (is_unit)
        return detail::ZERO_DOUBLE;
    return log_inv_w;
}

double UniformDistribution::getCumulativeProbability(double x) const {
    // Ensure cache is valid
    double lo, hi;
    bool is_unit;
    withCacheSnapshot([&] {
        lo = a_;
        hi = b_;
        is_unit = isUnitInterval_;
    });
    if (x < lo)
        return detail::ZERO_DOUBLE;
    if (x > hi)
        return detail::ONE;
    if (is_unit)
        return x;
    return uniformCdfInterior(x, lo, hi);
}

double UniformDistribution::getSurvival(double x) const {
    double lo, hi;
    withCacheSnapshot([&] {
        lo = a_;
        hi = b_;
    });
    if (x < lo)
        return detail::ONE;
    if (x > hi)
        return detail::ZERO_DOUBLE;
    return uniformSurvivalInterior(x, lo, hi);  // NaN falls through to NaN
}

double UniformDistribution::getQuantile(double p) const {
    if (std::isnan(p))
        return std::numeric_limits<double>::quiet_NaN();  // NaN in, NaN out (AR D3)
    if (p < detail::ZERO_DOUBLE || p > detail::ONE) {
        throw std::invalid_argument("Probability must be between 0 and 1");
    }

    double lo, hi, w, hw;
    bool is_unit;
    withCacheSnapshot([&] {
        lo = a_;
        hi = b_;
        is_unit = isUnitInterval_;
        w = width_;
        hw = halfWidth_;
    });
    if (p == detail::ZERO_DOUBLE) {
        return lo;
    }
    if (p == detail::ONE) {
        return hi;
    }
    if (is_unit)
        return p;
    return uniformAffine(lo, p, w, hw);
}

double UniformDistribution::sample(std::mt19937& rng) const {
    bool cached_is_unit_interval;
    double cached_a, cached_width, cached_half_width;
    withCacheSnapshot([&] {
        cached_is_unit_interval = isUnitInterval_;
        cached_a = a_;
        cached_width = width_;
        cached_half_width = halfWidth_;
    });

    // Use high-quality uniform distribution
    std::uniform_real_distribution<double> uniform(detail::ZERO_DOUBLE, detail::ONE);

    double u = uniform(rng);

    // Fast path for unit interval [0,1]
    if (cached_is_unit_interval) {
        return u;
    }

    // General case: linear transformation X = a + (b-a)*U
    return uniformAffine(cached_a, u, cached_width, cached_half_width);
}

std::vector<double> UniformDistribution::sample(std::mt19937& rng, size_t n) const {
    std::vector<double> samples;
    samples.reserve(n);

    std::uniform_real_distribution<double> dist(detail::ZERO_DOUBLE, detail::ONE);

    // Snapshot cached fields; no re-acquire = no TOCTOU gap.
    double cached_a, cached_width, cached_half_width;
    bool cached_is_unit_interval;
    {
        std::shared_lock<std::shared_mutex> lock(cache_mutex_);
        if (!cache_valid_) {
            lock.unlock();
            std::unique_lock<std::shared_mutex> ulock(cache_mutex_);
            if (!cache_valid_)
                updateCacheUnsafe();
            cached_a = a_;
            cached_width = width_;
            cached_half_width = halfWidth_;
            cached_is_unit_interval = isUnitInterval_;
        } else {
            cached_a = a_;
            cached_width = width_;
            cached_half_width = halfWidth_;
            cached_is_unit_interval = isUnitInterval_;
        }
    }

    // Generate batch samples using linear transformation
    for (size_t i = 0; i < n; ++i) {
        double u = dist(rng);
        if (cached_is_unit_interval) {
            samples.push_back(u);
        } else {
            samples.push_back(uniformAffine(cached_a, u, cached_width, cached_half_width));
        }
    }

    return samples;
}

//==============================================================================
// 6. DISTRIBUTION MANAGEMENT
//==============================================================================

void UniformDistribution::fit(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument("Cannot fit distribution to empty data");
    }

    // Reject non-finite values before calling minmax_element (UB with NaN)
    for (double v : values) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument("Uniform fit requires all values to be finite");
        }
    }

    // For uniform distribution, use sample minimum and maximum
    const auto minmax = std::minmax_element(values.begin(), values.end());
    const double sample_min = *minmax.first;
    const double sample_max = *minmax.second;

    // Check for degenerate case
    if (sample_min >= sample_max) {
        throw std::invalid_argument("All values are identical - cannot fit uniform distribution");
    }

    // Add small margin to ensure all sample points are within bounds
    const double margin = (sample_max - sample_min) * detail::DEFAULT_TOLERANCE;
    const double fitted_a = sample_min - margin;
    const double fitted_b = sample_max + margin;

    // Set parameters (this will validate and invalidate cache)
    setBounds(fitted_a, fitted_b);
}

void UniformDistribution::parallelBatchFit(const std::vector<std::vector<double>>& datasets,
                                           std::vector<UniformDistribution>& results) {
    detail::batchFitParallel(datasets, results);
}

void UniformDistribution::reset() noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    a_ = detail::ZERO_DOUBLE;
    b_ = detail::ONE;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
}

std::string UniformDistribution::toString() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    std::ostringstream oss;
    oss << std::setprecision(std::numeric_limits<double>::max_digits10);
    oss << "UniformDistribution(a=" << a_ << ", b=" << b_ << ")";
    return oss.str();
}

//==============================================================================
// 7. ADVANCED STATISTICAL METHODS
//==============================================================================

std::tuple<double, double, bool> UniformDistribution::uniformityTest(
    const std::vector<double>& data, double significance_level) {
    if (data.empty()) {
        throw std::invalid_argument("Data cannot be empty");
    }
    if (significance_level <= detail::ZERO_DOUBLE || significance_level >= detail::ONE) {
        throw std::invalid_argument("Significance level must be between 0 and 1");
    }

    const size_t n = data.size();
    const double sample_min = *std::min_element(data.begin(), data.end());
    const double sample_max = *std::max_element(data.begin(), data.end());
    const double sample_range = sample_max - sample_min;

    if (sample_range == detail::ZERO_DOUBLE) {
        // All data points are identical - not uniform
        return {std::numeric_limits<double>::infinity(), detail::ZERO_DOUBLE, false};
    }

    // Use range/variance ratio test
    // For uniform distribution: Var = Range²/12
    // Test statistic: T = 12 * Var / Range²
    // Should be close to 1 for uniform data

    double sample_variance = detail::ZERO_DOUBLE;
    double sample_mean = detail::ZERO_DOUBLE;
    for (double x : data) {
        sample_mean += x;
    }
    sample_mean /= static_cast<double>(n);

    for (double x : data) {
        sample_variance += (x - sample_mean) * (x - sample_mean);
    }
    sample_variance /= static_cast<double>(n - 1);

    const double expected_variance = sample_range * sample_range / 12.0;
    const double test_statistic = sample_variance / expected_variance;

    // For large n, this approximately follows a known distribution
    // Simplified p-value calculation
    const double p_value =
        detail::TWO * std::min(test_statistic, detail::TWO - test_statistic);  // Symmetric around 1

    const bool uniformity_is_valid = (p_value > significance_level);

    return {test_statistic, p_value, uniformity_is_valid};
}

//==========================================================================
// 8. GOODNESS-OF-FIT TESTS
//==========================================================================

//==========================================================================
// 9. CROSS-VALIDATION METHODS
//==========================================================================

//==========================================================================
// 10. INFORMATION CRITERIA
//==========================================================================

//==========================================================================
// 11. BOOTSTRAP METHODS
//==========================================================================

//==========================================================================
// 12. DISTRIBUTION-SPECIFIC UTILITY METHODS
//==========================================================================

// Utility methods out-of-line to keep the header light
// These retain 'inline' hint to allow compiler optimization while reducing header bloat

double UniformDistribution::getRange() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return b_ - a_;  // Direct subtraction is most efficient
}

bool UniformDistribution::contains(double x) const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return x >= a_ && x <= b_;
}

double UniformDistribution::getEntropy() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    const double w = b_ - a_;
    if (std::isfinite(w))
        return std::log(w);  // ln(range)
    return std::log(detail::HALF * b_ - detail::HALF * a_) +
           detail::LN2;  // range overflowed (DH2 S2)
}

bool UniformDistribution::isUnitInterval() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return (std::abs(a_ - detail::ZERO_DOUBLE) <= detail::DEFAULT_TOLERANCE) &&
           (std::abs(b_ - detail::ONE) <= detail::DEFAULT_TOLERANCE);
}

bool UniformDistribution::isSymmetricAroundZero() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return std::abs(a_ + b_) <= detail::DEFAULT_TOLERANCE;
}

double UniformDistribution::getMedian() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    const double sum = a_ + b_;
    return std::isfinite(sum) ? sum / 2.0 : detail::HALF * a_ + detail::HALF * b_;
}

double UniformDistribution::getMode() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    const double sum = a_ + b_;
    return std::isfinite(sum) ? sum / 2.0 : detail::HALF * a_ + detail::HALF * b_;
}

double UniformDistribution::getMidpoint() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    const double sum = a_ + b_;  // overflows near ±DBL_MAX; the halves do not
    return std::isfinite(sum) ? sum * detail::HALF : detail::HALF * a_ + detail::HALF * b_;
}

//==============================================================================
// 13. SMART AUTO-DISPATCH BATCH OPERATIONS (New Simplified API)
//==============================================================================

void UniformDistribution::getProbability(std::span<const double> values, std::span<double> results,
                                         const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::PDF,
        [](const UniformDistribution& dist, double value) { return dist.getProbability(value); },
        [](const UniformDistribution& dist, const double* vals, double* res, size_t count) {
            // Use the unsafe implementation directly since batch methods were removed
            std::shared_lock<std::shared_mutex> lock(dist.cache_mutex_);
            if (!dist.cache_valid_) {
                lock.unlock();
                std::unique_lock<std::shared_mutex> ulock(dist.cache_mutex_);
                if (!dist.cache_valid_) {
                    dist.updateCacheUnsafe();
                }
                // Snapshot under unique_lock — eliminates TOCTOU gap.
                const double cached_a = dist.a_;
                const double cached_b = dist.b_;
                const double cached_inv_width = dist.invWidth_;
                dist.getProbabilityBatchUnsafeImpl(vals, res, count, cached_a, cached_b,
                                                   cached_inv_width);
                return;
            }
            // Cache hit — snapshot under shared_lock.
            const double cached_a = dist.a_;
            const double cached_b = dist.b_;
            const double cached_inv_width = dist.invWidth_;
            lock.unlock();
            dist.getProbabilityBatchUnsafeImpl(vals, res, count, cached_a, cached_b,
                                               cached_inv_width);
        },
        [](const UniformDistribution& dist, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double cached_a, cached_b, cached_inv_width;
            {
                std::shared_lock<std::shared_mutex> lock(dist.cache_mutex_);
                if (!dist.cache_valid_) {
                    lock.unlock();
                    std::unique_lock<std::shared_mutex> ulock(dist.cache_mutex_);
                    if (!dist.cache_valid_) {
                        dist.updateCacheUnsafe();
                    }
                    cached_a = dist.a_;
                    cached_b = dist.b_;
                    cached_inv_width = dist.invWidth_;
                } else {
                    cached_a = dist.a_;
                    cached_b = dist.b_;
                    cached_inv_width = dist.invWidth_;
                }
            }
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::PDF),
                [&](std::size_t start, std::size_t len) {
                    dist.getProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                       cached_a, cached_b, cached_inv_width);
                });
        },
        [](const UniformDistribution& dist, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double cached_a, cached_b, cached_inv_width;
            {
                std::shared_lock<std::shared_mutex> lock(dist.cache_mutex_);
                if (!dist.cache_valid_) {
                    lock.unlock();
                    std::unique_lock<std::shared_mutex> ulock(dist.cache_mutex_);
                    if (!dist.cache_valid_) {
                        dist.updateCacheUnsafe();
                    }
                    cached_a = dist.a_;
                    cached_b = dist.b_;
                    cached_inv_width = dist.invWidth_;
                } else {
                    cached_a = dist.a_;
                    cached_b = dist.b_;
                    cached_inv_width = dist.invWidth_;
                }
            }
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                dist.getProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                   cached_a, cached_b, cached_inv_width);
            });
        });
}

void UniformDistribution::getLogProbability(std::span<const double> values,
                                            std::span<double> results,
                                            const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::LOG_PDF,
        [](const UniformDistribution& dist, double value) { return dist.getLogProbability(value); },
        [](const UniformDistribution& dist, const double* vals, double* res, size_t count) {
            // Use the unsafe implementation directly since batch methods were removed
            std::shared_lock<std::shared_mutex> lock(dist.cache_mutex_);
            if (!dist.cache_valid_) {
                lock.unlock();
                std::unique_lock<std::shared_mutex> ulock(dist.cache_mutex_);
                if (!dist.cache_valid_) {
                    dist.updateCacheUnsafe();
                }
                // Snapshot under unique_lock — eliminates TOCTOU gap.
                const double cached_a = dist.a_;
                const double cached_b = dist.b_;
                const double cached_log_inv_width = dist.logInvWidth_;
                dist.getLogProbabilityBatchUnsafeImpl(vals, res, count, cached_a, cached_b,
                                                      cached_log_inv_width);
                return;
            }
            // Cache hit — snapshot under shared_lock.
            const double cached_a = dist.a_;
            const double cached_b = dist.b_;
            const double cached_log_inv_width = dist.logInvWidth_;
            lock.unlock();
            dist.getLogProbabilityBatchUnsafeImpl(vals, res, count, cached_a, cached_b,
                                                  cached_log_inv_width);
        },
        [](const UniformDistribution& dist, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double cached_a, cached_b, cached_log_inv_width;
            {
                std::shared_lock<std::shared_mutex> lock(dist.cache_mutex_);
                if (!dist.cache_valid_) {
                    lock.unlock();
                    std::unique_lock<std::shared_mutex> ulock(dist.cache_mutex_);
                    if (!dist.cache_valid_) {
                        dist.updateCacheUnsafe();
                    }
                    cached_a = dist.a_;
                    cached_b = dist.b_;
                    cached_log_inv_width = dist.logInvWidth_;
                } else {
                    cached_a = dist.a_;
                    cached_b = dist.b_;
                    cached_log_inv_width = dist.logInvWidth_;
                }
            }
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::LOG_PDF),
                [&](std::size_t start, std::size_t len) {
                    dist.getLogProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start,
                                                          len, cached_a, cached_b,
                                                          cached_log_inv_width);
                });
        },
        [](const UniformDistribution& dist, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double cached_a, cached_b, cached_log_inv_width;
            {
                std::shared_lock<std::shared_mutex> lock(dist.cache_mutex_);
                if (!dist.cache_valid_) {
                    lock.unlock();
                    std::unique_lock<std::shared_mutex> ulock(dist.cache_mutex_);
                    if (!dist.cache_valid_) {
                        dist.updateCacheUnsafe();
                    }
                    cached_a = dist.a_;
                    cached_b = dist.b_;
                    cached_log_inv_width = dist.logInvWidth_;
                } else {
                    cached_a = dist.a_;
                    cached_b = dist.b_;
                    cached_log_inv_width = dist.logInvWidth_;
                }
            }
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                dist.getLogProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                      cached_a, cached_b, cached_log_inv_width);
            });
        });
}

void UniformDistribution::getCumulativeProbability(std::span<const double> values,
                                                   std::span<double> results,
                                                   const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::CDF,
        [](const UniformDistribution& dist, double value) {
            return dist.getCumulativeProbability(value);
        },
        [](const UniformDistribution& dist, const double* vals, double* res, size_t count) {
            // Use the unsafe implementation directly since batch methods were removed
            std::shared_lock<std::shared_mutex> lock(dist.cache_mutex_);
            if (!dist.cache_valid_) {
                lock.unlock();
                std::unique_lock<std::shared_mutex> ulock(dist.cache_mutex_);
                if (!dist.cache_valid_) {
                    dist.updateCacheUnsafe();
                }
                // Snapshot under unique_lock — eliminates TOCTOU gap.
                const double cached_a = dist.a_;
                const double cached_b = dist.b_;
                dist.getCumulativeProbabilityBatchUnsafeImpl(vals, res, count, cached_a, cached_b);
                return;
            }
            // Cache hit — snapshot under shared_lock.
            const double cached_a = dist.a_;
            const double cached_b = dist.b_;
            lock.unlock();
            dist.getCumulativeProbabilityBatchUnsafeImpl(vals, res, count, cached_a, cached_b);
        },
        [](const UniformDistribution& dist, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double cached_a, cached_b;
            {
                std::shared_lock<std::shared_mutex> lock(dist.cache_mutex_);
                if (!dist.cache_valid_) {
                    lock.unlock();
                    std::unique_lock<std::shared_mutex> ulock(dist.cache_mutex_);
                    if (!dist.cache_valid_) {
                        dist.updateCacheUnsafe();
                    }
                    cached_a = dist.a_;
                    cached_b = dist.b_;
                } else {
                    cached_a = dist.a_;
                    cached_b = dist.b_;
                }
            }
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::CDF),
                [&](std::size_t start, std::size_t len) {
                    dist.getCumulativeProbabilityBatchUnsafeImpl(
                        vals.data() + start, res.data() + start, len, cached_a, cached_b);
                });
        },
        [](const UniformDistribution& dist, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double cached_a, cached_b;
            {
                std::shared_lock<std::shared_mutex> lock(dist.cache_mutex_);
                if (!dist.cache_valid_) {
                    lock.unlock();
                    std::unique_lock<std::shared_mutex> ulock(dist.cache_mutex_);
                    if (!dist.cache_valid_) {
                        dist.updateCacheUnsafe();
                    }
                    cached_a = dist.a_;
                    cached_b = dist.b_;
                } else {
                    cached_a = dist.a_;
                    cached_b = dist.b_;
                }
            }
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                dist.getCumulativeProbabilityBatchUnsafeImpl(
                    vals.data() + start, res.data() + start, len, cached_a, cached_b);
            });
        });
}

//==============================================================================
// 14. EXPLICIT STRATEGY BATCH METHODS (Power User Interface)
//==============================================================================

//==============================================================================
// 15. COMPARISON OPERATORS
//==============================================================================

bool UniformDistribution::operator==(const UniformDistribution& other) const {
    // d == d would lock the same shared_mutex twice from one thread (undefined).
    if (this == &other)
        return true;
    std::shared_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
    std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
    std::lock(lock1, lock2);

    return std::abs(a_ - other.a_) <= detail::DEFAULT_TOLERANCE &&
           std::abs(b_ - other.b_) <= detail::DEFAULT_TOLERANCE;
}

//==============================================================================
// 16. STREAM OPERATORS
//==============================================================================

std::ostream& operator<<(std::ostream& os, const UniformDistribution& distribution) {
    return os << distribution.toString();
}

std::istream& operator>>(std::istream& is, UniformDistribution& distribution) {
    std::string line;
    double a, b;

    // Expected format: "UniformDistribution(a=<value>, b=<value>)"
    // Read the entire line to handle spaces in the format

    // Skip leading whitespace and read the entire formatted string
    if (!std::getline(is, line)) {
        is.setstate(std::ios::failbit);
        return is;
    }

    // Trim leading whitespace
    size_t start = line.find_first_not_of(" \t\n\r");
    if (start == std::string::npos) {
        is.setstate(std::ios::failbit);
        return is;
    }
    line = line.substr(start);

    if (!line.starts_with("UniformDistribution(")) {
        is.setstate(std::ios::failbit);
        return is;
    }

    // Extract 'a' value
    if (line.find("a=") == std::string::npos) {
        is.setstate(std::ios::failbit);
        return is;
    }

    size_t a_pos = line.find("a=") + 2;
    size_t comma_pos = line.find(",", a_pos);
    if (comma_pos == std::string::npos) {
        is.setstate(std::ios::failbit);
        return is;
    }

    try {
        std::string a_str = line.substr(a_pos, comma_pos - a_pos);
        a = detail::parse_double(a_str);
    } catch (...) {
        is.setstate(std::ios::failbit);
        return is;
    }

    // Extract 'b' value
    if (line.find("b=") == std::string::npos) {
        is.setstate(std::ios::failbit);
        return is;
    }

    size_t b_pos = line.find("b=") + 2;
    size_t close_paren = line.find(")", b_pos);
    if (close_paren == std::string::npos) {
        is.setstate(std::ios::failbit);
        return is;
    }

    try {
        std::string b_str = line.substr(b_pos, close_paren - b_pos);
        b = detail::parse_double(b_str);
    } catch (...) {
        is.setstate(std::ios::failbit);
        return is;
    }

    // Validate and set parameters using the safe API
    auto result = distribution.trySetParameters(a, b);
    if (result.isError()) {
        is.setstate(std::ios::failbit);
    }

    return is;
}

//==========================================================================
// 17. PRIVATE FACTORY METHODS
//==========================================================================

// Note: All methods in this section currently implemented inline in the header
// This section maintained for template compliance

//==============================================================================
// 18. PRIVATE BATCH IMPLEMENTATION USING VECTOROPS
//
// PDF and LogPDF batch kernels remain scalar: the computation is a constant
// fill guarded by a bounds check, and there is no arithmetic to vectorize
// without a blend/select primitive in VectorOps.
//
// CDF is partially vectorized. The interior (x - a)/(b - a) is a branch-free
// loop the compiler packs into subtract and divide; a scalar fixup pass then
// clamps values outside [a, b]. The unit-interval special case collapses to
// the same formula (a=0, b=1).
//==============================================================================

void UniformDistribution::getProbabilityBatchUnsafeImpl(const double* values, double* results,
                                                        std::size_t count, double a, double b,
                                                        double inv_width) const noexcept {
    // Check if vectorization is beneficial and CPU supports it (following centralized SIMDPolicy)
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        // Use scalar implementation for small arrays or when SIMD overhead isn't beneficial
        // Note: For uniform distribution, computation is extremely simple (just bounds checking)
        // so SIMD rarely provides benefits, but we use centralized policy for consistency
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            // Use exclusion check (x < a || x > b) for CPU efficiency:
            // - Short-circuits on first true condition (common for out-of-support values)
            // - Matches scalar implementation exactly for consistency
            // NaN fails both comparisons, so classify it explicitly (#102).
            results[i] = std::isnan(x) ? x : (x < a || x > b) ? detail::ZERO_DOUBLE : inv_width;
        }
        return;
    }

    // Runtime CPU detection passed - use vectorized implementation if possible
    // Note: For uniform distribution, vectorization typically doesn't provide significant benefits
    // due to the simple nature of bounds checking, but we implement for consistency
    // In practice, this will mostly fall back to scalar due to the nature of the operation

    // Use scalar implementation even when SIMD is available because uniform distribution
    // operations are not amenable to vectorization (primarily branching logic)
    for (std::size_t i = 0; i < count; ++i) {
        const double x = values[i];
        // Use exclusion check (x < a || x > b) for CPU efficiency:
        // - Short-circuits on first true condition (common for out-of-support values)
        // - Matches scalar implementation exactly for consistency
        // NaN fails both comparisons, so classify it explicitly (#102).
        results[i] = std::isnan(x) ? x : (x < a || x > b) ? detail::ZERO_DOUBLE : inv_width;
    }
}

void UniformDistribution::getLogProbabilityBatchUnsafeImpl(const double* values, double* results,
                                                           std::size_t count, double a, double b,
                                                           double log_inv_width) const noexcept {
    // Check if vectorization is beneficial and CPU supports it (following centralized SIMDPolicy)
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        // Use scalar implementation for small arrays or when SIMD overhead isn't beneficial
        // Note: For uniform distribution, computation is extremely simple (just bounds checking)
        // so SIMD rarely provides benefits, but we use centralized policy for consistency
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            // Use exclusion check (x < a || x > b) for consistency with scalar and PDF SIMD:
            // - Matches boundary conditions exactly
            // - Short-circuits efficiently for out-of-support values
            // NaN fails both comparisons, so classify it explicitly (#102).
            results[i] = std::isnan(x)      ? x
                         : (x < a || x > b) ? detail::NEGATIVE_INFINITY
                                            : log_inv_width;
        }
        return;
    }

    // Runtime CPU detection passed - use vectorized implementation if possible
    // Note: For uniform distribution, vectorization typically doesn't provide significant benefits
    // due to the simple nature of bounds checking, but we implement for consistency
    // In practice, this will mostly fall back to scalar due to the nature of the operation

    // Use scalar implementation even when SIMD is available because uniform distribution
    // operations are not amenable to vectorization (primarily branching logic)
    for (std::size_t i = 0; i < count; ++i) {
        const double x = values[i];
        // Use exclusion check (x < a || x > b) for consistency with scalar and PDF SIMD:
        // - Matches boundary conditions exactly
        // - Short-circuits efficiently for out-of-support values
        // NaN fails both comparisons, so classify it explicitly (#102).
        results[i] = std::isnan(x)      ? x
                     : (x < a || x > b) ? detail::NEGATIVE_INFINITY
                                        : log_inv_width;
    }
}

void UniformDistribution::getCumulativeProbabilityBatchUnsafeImpl(const double* values,
                                                                  double* results,
                                                                  std::size_t count, double a,
                                                                  double b) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        // Scalar path for small arrays.
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            if (x < a) {
                results[i] = detail::ZERO_DOUBLE;
            } else if (x > b) {
                results[i] = detail::ONE;
            } else {
                results[i] = uniformCdfInterior(x, a, b);
            }
        }
        return;
    }

    const double width = b - a;
    if (!std::isfinite(width)) {
        // b − a overflowed (DH2 S2): the linear form below would give inf·0 at x − a = inf.
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            results[i] = (x < a)   ? detail::ZERO_DOUBLE
                         : (x > b) ? detail::ONE
                                   : uniformCdfInterior(x, a, b);
        }
        return;
    }

    // The interior (x − a)/(b − a) across the full batch, then a scalar pass clamps the
    // boundary values. The quotient is uniformCdfInterior's, element for element, so every
    // strategy returns the scalar result bit for bit; the branch-free loop vectorizes to a
    // packed subtract and divide (VectorOps has no divide-by-scalar).
    // The unit-interval case (a = 0, b = 1) is handled by the same formula.
    for (std::size_t i = 0; i < count; ++i)
        results[i] = (values[i] - a) / width;
    // Clamp fixup: boundaries are 0 below a and 1 above b.
    for (std::size_t i = 0; i < count; ++i) {
        if (values[i] < a) {
            results[i] = detail::ZERO_DOUBLE;
        } else if (values[i] > b) {
            results[i] = detail::ONE;
        }
    }
}

//==========================================================================
// 19. PRIVATE COMPUTATIONAL METHODS (if needed)
//==========================================================================

// Note: All methods in this section currently implemented inline in the header
// This section maintained for template compliance

//==========================================================================
// 20. PRIVATE UTILITY METHODS (if needed)
//==========================================================================

// For Uniform distribution, internal helper methods are minimal.
// Additional data processing utilities, validation helpers, or
// formatting utilities would be placed here if needed in future versions.

//==============================================================================
// 21. DISTRIBUTION PARAMETERS
//==============================================================================

// Note: Distribution parameters are declared in the header as private member variables
// This section exists for standardization and documentation purposes

//==============================================================================
// 22. PERFORMANCE CACHE
//==============================================================================

// Note: Performance cache variables are declared in the header as mutable private members
// This section exists for standardization and documentation purposes

//==============================================================================
// 23. OPTIMIZATION FLAGS
//==============================================================================

// Note: Optimization flags are declared in the header as private member variables
// This section exists for standardization and documentation purposes

//==============================================================================
// 24. SPECIALIZED CACHES
//==============================================================================

// Note: Specialized caches are declared in the header as private member variables
// This section exists for standardization and documentation purposes

}  // namespace stats
