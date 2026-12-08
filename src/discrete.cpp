#include "libstats/distributions/discrete.h"

#include "libstats/common/distribution_impl_common.h"  // SIMD + parallel (AQ-7)
#include "libstats/core/parallel_batch_fit.h"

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
#include <map>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>

namespace stats {

namespace {
// PARALLEL and WORK_STEALING run the batch kernel over slices of this many elements (#191).
constexpr std::size_t kBatchSlice = 1024;
}  // namespace

//==============================================================================
// 1. CONSTRUCTORS AND DESTRUCTOR
//==============================================================================

DiscreteDistribution::DiscreteDistribution(int a, int b) : DistributionBase(), a_(a), b_(b) {
    validateParameters(a, b);
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
}

DiscreteDistribution::DiscreteDistribution(const DiscreteDistribution& other)
    : DistributionBase(other) {
    std::shared_lock<std::shared_mutex> lock(other.cache_mutex_);
    a_ = other.a_;
    b_ = other.b_;

    // If the other's cache is valid, copy cached values for efficiency
    if (other.cache_valid_) {
        range_ = other.range_;
        probability_ = other.probability_;
        mean_ = other.mean_;
        variance_ = other.variance_;
        logProbability_ = other.logProbability_;
        isBinary_ = other.isBinary_;
        isStandardDie_ = other.isStandardDie_;
        isSymmetric_ = other.isSymmetric_;
        isSmallRange_ = other.isSmallRange_;
        isLargeRange_ = other.isLargeRange_;
        cache_valid_ = true;
        cacheValidAtomic_.store(true, std::memory_order_release);

        // Update atomic parameters
        atomicA_.store(a_, std::memory_order_release);
        atomicB_.store(b_, std::memory_order_release);
        atomicParamsValid_.store(true, std::memory_order_release);
    } else {
        // Cache will be updated on first use
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        atomicParamsValid_.store(false, std::memory_order_release);
    }
}

DiscreteDistribution& DiscreteDistribution::operator=(const DiscreteDistribution& other) {
    if (this != &other) {
        // Acquire locks in a consistent order to prevent deadlock
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);

        // Copy parameters (don't call base class operator= to avoid deadlock)
        a_ = other.a_;
        b_ = other.b_;

        // If the other's cache is valid, copy cached values for efficiency
        if (other.cache_valid_) {
            range_ = other.range_;
            probability_ = other.probability_;
            mean_ = other.mean_;
            variance_ = other.variance_;
            logProbability_ = other.logProbability_;
            isBinary_ = other.isBinary_;
            isStandardDie_ = other.isStandardDie_;
            isSymmetric_ = other.isSymmetric_;
            isSmallRange_ = other.isSmallRange_;
            isLargeRange_ = other.isLargeRange_;
            cache_valid_ = true;
            cacheValidAtomic_.store(true, std::memory_order_release);

            // Update atomic parameters
            atomicA_.store(a_, std::memory_order_release);
            atomicB_.store(b_, std::memory_order_release);
            atomicParamsValid_.store(true, std::memory_order_release);
        } else {
            // Cache will be updated on first use
            cache_valid_ = false;
            cacheValidAtomic_.store(false, std::memory_order_release);
            atomicParamsValid_.store(false, std::memory_order_release);
        }
    }
    return *this;
}

DiscreteDistribution::DiscreteDistribution(DiscreteDistribution&& other) noexcept
    : DistributionBase(std::move(other)) {
    a_ = other.a_;
    b_ = other.b_;
    other.a_ = detail::ZERO_INT;
    other.b_ = detail::ONE_INT;
    other.cache_valid_ = false;
    other.cacheValidAtomic_.store(false, std::memory_order_release);
    other.atomicParamsValid_.store(false, std::memory_order_release);
    // Cache will be updated on first use
}

DiscreteDistribution& DiscreteDistribution::operator=(DiscreteDistribution&& other) noexcept {
    if (this != &other) {
        // Both locks, as copy-assignment takes, in std::lock order; the source is written, so
        // exclusively (#184).
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::unique_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        a_ = other.a_;
        b_ = other.b_;
        other.a_ = detail::ZERO_INT;
        other.b_ = detail::ONE_INT;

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

double DiscreteDistribution::getMean() const {
    double m;
    withCacheSnapshot([&] { m = mean_; });
    return m;
}

double DiscreteDistribution::getVariance() const {
    double v;
    withCacheSnapshot([&] { v = variance_; });
    return v;
}

void DiscreteDistribution::setLowerBound(int a) {
    // Validate against the other bound and write under one lock: the bound was read with no
    // lock, so a concurrent setUpperBound could leave a > b and range_ <= 0.
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(a, b_);
    a_ = a;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
}

void DiscreteDistribution::setUpperBound(int b) {
    // Validate against the other bound and write under one lock: the bound was read with no
    // lock, so a concurrent setLowerBound could leave a > b and range_ <= 0.
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(a_, b);
    b_ = b;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
}

void DiscreteDistribution::setBounds(int a, int b) {
    validateParameters(a, b);
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    a_ = a;
    b_ = b;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
}

void DiscreteDistribution::setParameters(int a, int b) {
    validateParameters(a, b);
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    a_ = a;
    b_ = b;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);

    // CRITICAL: Invalidate atomic parameters when parameters change
    atomicParamsValid_.store(false, std::memory_order_release);
}

// Implementation moved from header - no longer inline
int DiscreteDistribution::getLowerBound() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return a_;
}

// Implementation moved from header - no longer inline
int DiscreteDistribution::getUpperBound() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return b_;
}

// Simple getters for constant values - no longer inline
double DiscreteDistribution::getSkewness() const {
    return 0.0;  // Discrete uniform distribution is perfectly symmetric
}

double DiscreteDistribution::getKurtosis() const {
    int r;
    withCacheSnapshot([&] { r = range_; });
    const double n = static_cast<double>(r);  // b - a + 1
    // Exact excess kurtosis for discrete uniform: -6(n²+1) / (5(n²-1))
    // Approximates -1.2 for large n; gives exact -2.0 for binary (n=2).
    // Degenerate distribution (n=1): undefined (0/0); return NaN.
    if (n <= 1.0)
        return std::numeric_limits<double>::quiet_NaN();
    return -detail::SIX * (n * n + detail::ONE) / (detail::FIVE * (n * n - detail::ONE));
}

int DiscreteDistribution::getNumParameters() const noexcept {
    return 2;  // Lower bound (a) and upper bound (b)
}

bool DiscreteDistribution::isDiscrete() const noexcept {
    return true;  // Discrete uniform distribution is always discrete
}

double DiscreteDistribution::getSupportLowerBound() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return static_cast<double>(a_);
}

double DiscreteDistribution::getSupportUpperBound() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return static_cast<double>(b_);
}

double DiscreteDistribution::getMode() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return (static_cast<double>(a_) + static_cast<double>(b_)) / 2.0;
}

double DiscreteDistribution::getMedian() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return (static_cast<double>(a_) + static_cast<double>(b_)) / 2.0;
}

double DiscreteDistribution::getEntropy() const {
    // H = log(n) nats, where n = b - a + 1 (number of equally-likely outcomes).
    // a_ and b_ are raw parameters; a shared_lock suffices — no cache required.
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return std::log(static_cast<double>(b_ - a_ + 1));
}

int DiscreteDistribution::getRange() const {
    int r;
    withCacheSnapshot([&] { r = range_; });
    return r;
}

double DiscreteDistribution::getSingleOutcomeProbability() const noexcept {
    double p;
    withCacheSnapshot([&] { p = probability_; });
    return p;
}

//==============================================================================
// 4. RESULT-BASED SETTERS (C++20 Best Practice: Complex implementations in .cpp)
//==============================================================================

VoidResult DiscreteDistribution::trySetLowerBound(int a) noexcept {
    // One lock for the validation and the write (see setLowerBound).
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto validation = validateDiscreteParameters(a, b_);
    if (validation.isError()) {
        return validation;
    }
    a_ = a;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);

    // Invalidate atomic parameters when parameters change
    atomicParamsValid_.store(false, std::memory_order_release);

    return VoidResult::ok({});
}

VoidResult DiscreteDistribution::trySetUpperBound(int b) noexcept {
    // One lock for the validation and the write (see setUpperBound).
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto validation = validateDiscreteParameters(a_, b);
    if (validation.isError()) {
        return validation;
    }
    b_ = b;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);

    // Invalidate atomic parameters when parameters change
    atomicParamsValid_.store(false, std::memory_order_release);

    return VoidResult::ok({});
}

VoidResult DiscreteDistribution::trySetBounds(int a, int b) noexcept {
    auto validation = validateDiscreteParameters(a, b);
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

VoidResult DiscreteDistribution::trySetParameters(int a, int b) noexcept {
    auto validation = validateDiscreteParameters(a, b);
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

double DiscreteDistribution::getProbability(double x) const {
    if (std::isnan(x))
        return std::numeric_limits<double>::quiet_NaN();
    if (!std::isfinite(x))
        return detail::ZERO_DOUBLE;  // ±inf → PMF is 0
    // The pmf rounds x to the nearest integer, as the header states and every sibling does
    // (Discrete(0, 3).pmf(-1e-300) is pmf(0)); it returned 0 at every non-integer.
    x = std::round(x);

    int a, b;
    bool is_binary;
    double prob;
    withCacheSnapshot([&] {
        a = a_;
        b = b_;
        is_binary = isBinary_;
        prob = probability_;
    });
    // #167: compare on the double; casting x (e.g. 1e10, 1e300) to int first is UB.
    if (x < static_cast<double>(a) || x > static_cast<double>(b))
        return detail::ZERO_DOUBLE;
    if (is_binary)
        return detail::HALF;
    return prob;
}

double DiscreteDistribution::getLogProbability(double x) const {
    if (std::isnan(x))
        return std::numeric_limits<double>::quiet_NaN();
    if (!std::isfinite(x))
        return detail::NEGATIVE_INFINITY;  // ±inf → log PMF is -∞
    x = std::round(x);                     // nearest integer, as getProbability

    int a, b;
    bool is_binary;
    double logprob;
    withCacheSnapshot([&] {
        a = a_;
        b = b_;
        is_binary = isBinary_;
        logprob = logProbability_;
    });
    // #167: compare on the double; casting x (e.g. 1e10, 1e300) to int first is UB.
    if (x < static_cast<double>(a) || x > static_cast<double>(b))
        return detail::NEGATIVE_INFINITY;
    if (is_binary)
        return -detail::LN2;
    return logprob;
}

double DiscreteDistribution::getCumulativeProbability(double x) const {
    // NaN and ±inf must be handled before any member reads (R5-D4: static_cast<int>(NaN) is UB)
    if (!std::isfinite(x)) {
        if (std::isnan(x))
            return std::numeric_limits<double>::quiet_NaN();
        return (x > 0 ? detail::ONE : detail::ZERO_DOUBLE);
    }

    int a, b, range;
    withCacheSnapshot([&] {
        a = a_;
        b = b_;
        range = range_;
    });
    if (x < static_cast<double>(a))
        return detail::ZERO_DOUBLE;
    if (x >= static_cast<double>(b))
        return detail::ONE;
    // For discrete uniform: F(k) = (floor(k) - a + 1) / (b - a + 1)
    const int k = static_cast<int>(std::floor(x));
    const int numerator = k - a + detail::ONE_INT;
    return static_cast<double>(numerator) / static_cast<double>(range);
}

double DiscreteDistribution::getSurvival(double x) const {
    // NaN and ±inf before any member reads, as in the CDF (R5-D4).
    if (!std::isfinite(x)) {
        if (std::isnan(x))
            return std::numeric_limits<double>::quiet_NaN();
        return (x > 0 ? detail::ZERO_DOUBLE : detail::ONE);
    }

    int a, b, range;
    withCacheSnapshot([&] {
        a = a_;
        b = b_;
        range = range_;
    });
    if (x < static_cast<double>(a))
        return detail::ONE;
    if (x >= static_cast<double>(b))
        return detail::ZERO_DOUBLE;
    // S(k) = (b − ⌊k⌋)/(b − a + 1): the integer numerator is exact, so one rounding, where
    // 1 − F carries F's rounding into a small difference.
    const int k = static_cast<int>(std::floor(x));
    return static_cast<double>(b - k) / static_cast<double>(range);
}

double DiscreteDistribution::getQuantile(double p) const {
    if (std::isnan(p))
        return std::numeric_limits<double>::quiet_NaN();  // NaN in, NaN out (AR D3)
    if (p < detail::ZERO_DOUBLE || p > detail::ONE) {
        throw std::invalid_argument("Probability must be between 0 and 1");
    }

    int range, a;
    withCacheSnapshot([&] {
        range = range_;
        a = a_;
    });
    // min{k : F(k) >= p} against the CDF as getCumulativeProbability rounds it, F(a + j - 1) =
    // fl(j/n), ties included (DH D7). ceil(p·n) is within one of that j, and fl(j/n) is monotone
    // in j, so one step either way settles it; deciding by the exact product instead (the fma
    // remainder) disagreed with the rounded quotient exactly at the ties.
    const double n = static_cast<double>(range);
    const auto cdf = [n](int j) { return static_cast<double>(j) / n; };
    int j = static_cast<int>(std::min(std::max(std::ceil(p * n), detail::ONE), n));
    while (j > 1 && cdf(j - 1) >= p)
        --j;
    while (j < range && cdf(j) < p)
        ++j;
    return static_cast<double>(a + j - 1);
}

double DiscreteDistribution::sample(std::mt19937& rng) const {
    int a, b;
    bool is_binary;
    withCacheSnapshot([&] {
        is_binary = isBinary_;
        a = a_;
        b = b_;
    });

    // Fast path for binary distribution
    if (is_binary) {
        std::uniform_int_distribution<int> dis(0, 1);
        return static_cast<double>(dis(rng));
    }

    // General case: uniform integer distribution
    std::uniform_int_distribution<int> dis(a, b);
    return static_cast<double>(dis(rng));
}

std::vector<double> DiscreteDistribution::sample(std::mt19937& rng, std::size_t n) const {
    std::vector<double> samples(n);

    int a, b;
    bool is_binary;
    withCacheSnapshot([&] {
        is_binary = isBinary_;
        a = a_;
        b = b_;
    });

    // Fast path for binary distribution
    if (is_binary) {
        std::uniform_int_distribution<int> dis(0, 1);
        for (size_t i = 0; i < n; ++i) {
            samples[i] = static_cast<double>(dis(rng));
        }
        return samples;
    }

    // General case: uniform integer distribution
    std::uniform_int_distribution<int> dis(a, b);
    for (size_t i = 0; i < n; ++i) {
        samples[i] = static_cast<double>(dis(rng));
    }

    return samples;
}

//==============================================================================
// 6. DISTRIBUTION MANAGEMENT
//==============================================================================

void DiscreteDistribution::fit(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument("Cannot fit discrete distribution to empty data");
    }

    // For discrete uniform, we round fractional values to nearest integers
    // then find the min and max of the rounded values
    std::vector<int> rounded_values;
    rounded_values.reserve(values.size());

    for (double val : values) {
        if (!std::isfinite(val)) {
            throw std::invalid_argument("Values must be finite for discrete distribution fit");
        }
        if (!isValidIntegerValue(val)) {
            throw std::invalid_argument("Value outside valid integer range");
        }
        rounded_values.push_back(roundToInt(val));
    }

    int new_a = *std::min_element(rounded_values.begin(), rounded_values.end());
    int new_b = *std::max_element(rounded_values.begin(), rounded_values.end());

    validateParameters(new_a, new_b);

    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    a_ = new_a;
    b_ = new_b;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false,
                             std::memory_order_release);  // R5-D2: prevent stale atomic reads
}

void DiscreteDistribution::parallelBatchFit(const std::vector<std::vector<double>>& datasets,
                                            std::vector<DiscreteDistribution>& results) {
    detail::batchFitParallel(datasets, results);
}

void DiscreteDistribution::reset() noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    a_ = detail::ZERO_INT;
    b_ = detail::ONE_INT;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

std::string DiscreteDistribution::toString() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    std::ostringstream oss;
    oss << std::setprecision(std::numeric_limits<double>::max_digits10);
    oss << "DiscreteUniform(a=" << a_ << ", b=" << b_ << ")";
    return oss.str();
}

//==========================================================================
// 7. ADVANCED STATISTICAL METHODS
//==========================================================================

std::tuple<double, double, bool> DiscreteDistribution::discreteUniformityTest(
    const std::vector<double>& data, double significance_level) {
    if (data.empty()) {
        throw std::invalid_argument("Data vector cannot be empty");
    }

    if (significance_level <= detail::ZERO_DOUBLE || significance_level >= detail::ONE) {
        throw std::invalid_argument("Significance level must be between 0 and 1");
    }

    // Convert to integers and find range
    std::map<int, int> frequency_map;
    int min_val = std::numeric_limits<int>::max();
    int max_val = std::numeric_limits<int>::min();
    int total_count = 0;

    for (double val : data) {
        if (std::floor(val) == val && isValidIntegerValue(val)) {
            int int_val = static_cast<int>(val);
            frequency_map[int_val]++;
            min_val = std::min(min_val, int_val);
            max_val = std::max(max_val, int_val);
            total_count++;
        }
    }

    if (total_count == 0) {
        throw std::invalid_argument("No valid integer values in data");
    }

    const int range = max_val - min_val + detail::ONE_INT;
    const double expected_frequency = static_cast<double>(total_count) / range;

    // Chi-squared test for uniformity
    double chi_squared = detail::ZERO_DOUBLE;
    for (int k = min_val; k <= max_val; ++k) {
        const int observed = frequency_map[k];  // defaults to 0 if not found
        const double diff = observed - expected_frequency;
        chi_squared += (diff * diff) / expected_frequency;
    }

    // Degrees of freedom = number of categories - 1
    const int degrees_of_freedom = range - detail::ONE_INT;
    const double p_value =
        detail::gamma_q(detail::HALF * degrees_of_freedom, detail::HALF * chi_squared);
    const bool reject_uniformity = p_value < significance_level;

    return std::make_tuple(chi_squared, p_value, reject_uniformity);
}

//==========================================================================
// 8. GOODNESS-OF-FIT TESTS
//==========================================================================

std::tuple<double, double, bool> DiscreteDistribution::chiSquaredGoodnessOfFitTest(
    const std::vector<double>& data, const DiscreteDistribution& distribution, double alpha) {
    if (data.empty()) {
        throw std::invalid_argument("Data vector cannot be empty");
    }

    if (alpha <= detail::ZERO_DOUBLE || alpha >= detail::ONE) {
        throw std::invalid_argument("Alpha must be between 0 and 1");
    }

    // Get distribution parameters
    const int a = distribution.getLowerBound();
    const int b = distribution.getUpperBound();
    const int range = b - a + detail::ONE_INT;

    // Count observed frequencies for each possible outcome
    std::map<int, int> observed_counts;
    int total_count = 0;

    for (double value : data) {
        if (std::floor(value) == value && value >= a && value <= b) {
            int k = static_cast<int>(value);
            observed_counts[k]++;
            total_count++;
        }
    }

    // Calculate expected frequency for each outcome
    const double expected_freq = static_cast<double>(total_count) / range;

    // Check minimum expected frequency requirement (typically >= 5)
    if (expected_freq < detail::FIVE) {
        // Chi-squared test may not be reliable with low expected frequencies
        // But we'll proceed with a warning
    }

    // Calculate chi-squared statistic
    double chi_squared = detail::ZERO_DOUBLE;
    for (int k = a; k <= b; ++k) {
        const int observed = observed_counts[k];  // defaults to 0 if not found
        const double diff = observed - expected_freq;
        chi_squared += (diff * diff) / expected_freq;
    }

    // Degrees of freedom = number of categories - 1 - number of estimated parameters
    // For discrete uniform, we estimate 0 parameters (a and b are given)
    const int degrees_of_freedom = range - detail::ONE_INT;

    const double p_value =
        detail::gamma_q(detail::HALF * degrees_of_freedom, detail::HALF * chi_squared);
    const bool reject_null = p_value < alpha;

    return std::make_tuple(chi_squared, p_value, reject_null);
}

//==============================================================================
// 9. CROSS-VALIDATION METHODS
//==============================================================================

//==========================================================================
// 10. INFORMATION CRITERIA
//==========================================================================

//==========================================================================
// 11. BOOTSTRAP METHODS
//==========================================================================

//==========================================================================
// 12. DISTRIBUTION-SPECIFIC UTILITY METHODS
//==========================================================================

std::vector<int> DiscreteDistribution::sampleIntegers(std::mt19937& rng, std::size_t count) const {
    std::vector<int> samples(count);

    int a, b;
    bool is_binary;
    withCacheSnapshot([&] {
        is_binary = isBinary_;
        a = a_;
        b = b_;
    });

    // Fast path for binary distribution
    if (is_binary) {
        std::uniform_int_distribution<int> dis(0, 1);
        for (size_t i = 0; i < count; ++i) {
            samples[i] = dis(rng);
        }
        return samples;
    }

    // General case: uniform integer distribution
    std::uniform_int_distribution<int> dis(a, b);
    for (size_t i = 0; i < count; ++i) {
        samples[i] = dis(rng);
    }

    return samples;
}

bool DiscreteDistribution::isInSupport(double x) const noexcept {
    // Check if x is an integer in the range [a, b]
    if (std::floor(x) != x) {
        return false;  // Not an integer
    }

    if (!isValidIntegerValue(x)) {
        return false;  // Outside integer bounds
    }

    const int k = static_cast<int>(x);

    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return (k >= a_ && k <= b_);
}

std::vector<int> DiscreteDistribution::getAllOutcomes() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);

    // Safety check for reasonable range size
    const int range = b_ - a_ + detail::ONE_INT;

    if (range > 1000000) {  // 1M elements max (4MB memory)
        throw std::runtime_error(
            "Range too large for getAllOutcomes() - maximum 1,000,000 elements");
    }

    if (range > 10000) {  // Warning for large ranges
        // Could log a warning here if logging system exists
        // For now, just proceed but this indicates potentially expensive operation
    }

    std::vector<int> outcomes;
    outcomes.reserve(static_cast<std::size_t>(range));

    for (int k = a_; k <= b_; ++k) {
        outcomes.push_back(k);
    }

    return outcomes;
}

VoidResult DiscreteDistribution::validateCurrentParameters() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return validateDiscreteParameters(a_, b_);
}

int DiscreteDistribution::getLowerBoundAtomic() const noexcept {
    // Fast path: check if atomic parameters are valid
    if (atomicParamsValid_.load(std::memory_order_acquire)) {
        // Lock-free atomic access with proper memory ordering
        return atomicA_.load(std::memory_order_acquire);
    }

    // Fallback: use traditional locked getter if atomic parameters are stale
    return getLowerBound();
}

int DiscreteDistribution::getUpperBoundAtomic() const noexcept {
    // Fast path: check if atomic parameters are valid
    if (atomicParamsValid_.load(std::memory_order_acquire)) {
        // Lock-free atomic access with proper memory ordering
        return atomicB_.load(std::memory_order_acquire);
    }

    // Fallback: use traditional locked getter if atomic parameters are stale
    return getUpperBound();
}

//==============================================================================
// 13. SMART AUTO-DISPATCH BATCH METHODS
//==============================================================================

void DiscreteDistribution::getProbability(std::span<const double> values, std::span<double> results,
                                          const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::PDF,
        [](const DiscreteDistribution& dist, double value) { return dist.getProbability(value); },
        [](const DiscreteDistribution& dist, const double* vals, double* res, size_t count) {
            int cached_a, cached_b;
            double cached_prob;
            dist.withCacheSnapshot([&] {
                cached_a = dist.a_;
                cached_b = dist.b_;
                cached_prob = dist.probability_;
            });
            dist.getProbabilityBatchUnsafeImpl(vals, res, count, cached_a, cached_b, cached_prob);
        },
        [](const DiscreteDistribution& dist, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            int cached_a, cached_b;
            double cached_prob;
            dist.withCacheSnapshot([&] {
                cached_a = dist.a_;
                cached_b = dist.b_;
                cached_prob = dist.probability_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::PDF),
                [&](std::size_t start, std::size_t len) {
                    dist.getProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                       cached_a, cached_b, cached_prob);
                });
        },
        [](const DiscreteDistribution& dist, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            int cached_a, cached_b;
            double cached_prob;
            dist.withCacheSnapshot([&] {
                cached_a = dist.a_;
                cached_b = dist.b_;
                cached_prob = dist.probability_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                dist.getProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                   cached_a, cached_b, cached_prob);
            });
        });
}

void DiscreteDistribution::getLogProbability(std::span<const double> values,
                                             std::span<double> results,
                                             const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::LOG_PDF,
        [](const DiscreteDistribution& dist, double value) {
            return dist.getLogProbability(value);
        },
        [](const DiscreteDistribution& dist, const double* vals, double* res, size_t count) {
            int cached_a, cached_b;
            double cached_log_prob;
            dist.withCacheSnapshot([&] {
                cached_a = dist.a_;
                cached_b = dist.b_;
                cached_log_prob = dist.logProbability_;
            });
            dist.getLogProbabilityBatchUnsafeImpl(vals, res, count, cached_a, cached_b,
                                                  cached_log_prob);
        },
        [](const DiscreteDistribution& dist, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            int cached_a, cached_b;
            double cached_log_prob;
            dist.withCacheSnapshot([&] {
                cached_a = dist.a_;
                cached_b = dist.b_;
                cached_log_prob = dist.logProbability_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::LOG_PDF),
                [&](std::size_t start, std::size_t len) {
                    dist.getLogProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start,
                                                          len, cached_a, cached_b, cached_log_prob);
                });
        },
        [](const DiscreteDistribution& dist, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            int cached_a, cached_b;
            double cached_log_prob;
            dist.withCacheSnapshot([&] {
                cached_a = dist.a_;
                cached_b = dist.b_;
                cached_log_prob = dist.logProbability_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                dist.getLogProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                      cached_a, cached_b, cached_log_prob);
            });
        });
}

void DiscreteDistribution::getCumulativeProbability(std::span<const double> values,
                                                    std::span<double> results,
                                                    const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::CDF,
        [](const DiscreteDistribution& dist, double value) {
            return dist.getCumulativeProbability(value);
        },
        [](const DiscreteDistribution& dist, const double* vals, double* res, size_t count) {
            int cached_a, cached_b, cached_range;
            dist.withCacheSnapshot([&] {
                cached_a = dist.a_;
                cached_b = dist.b_;
                cached_range = dist.range_;
            });
            const double cached_inv_range = detail::ONE / static_cast<double>(cached_range);
            dist.getCumulativeProbabilityBatchUnsafeImpl(vals, res, count, cached_a, cached_b,
                                                         cached_inv_range);
        },
        [](const DiscreteDistribution& dist, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            int cached_a, cached_b, cached_range;
            dist.withCacheSnapshot([&] {
                cached_a = dist.a_;
                cached_b = dist.b_;
                cached_range = dist.range_;
            });
            const double cached_inv_range = detail::ONE / static_cast<double>(cached_range);
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::CDF),
                [&](std::size_t start, std::size_t len) {
                    dist.getCumulativeProbabilityBatchUnsafeImpl(vals.data() + start,
                                                                 res.data() + start, len, cached_a,
                                                                 cached_b, cached_inv_range);
                });
        },
        [](const DiscreteDistribution& dist, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            int cached_a, cached_b, cached_range;
            dist.withCacheSnapshot([&] {
                cached_a = dist.a_;
                cached_b = dist.b_;
                cached_range = dist.range_;
            });
            const double cached_inv_range = detail::ONE / static_cast<double>(cached_range);
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                dist.getCumulativeProbabilityBatchUnsafeImpl(vals.data() + start,
                                                             res.data() + start, len, cached_a,
                                                             cached_b, cached_inv_range);
            });
        });
}

//==============================================================================
// 14. EXPLICIT STRATEGY BATCH METHODS (Power User Interface)
//==============================================================================

//==============================================================================
// 15. COMPARISON OPERATORS
//==============================================================================

bool DiscreteDistribution::operator==(const DiscreteDistribution& other) const {
    // Thread-safe comparison with ordered lock acquisition
    if (this == &other)
        return true;

    std::shared_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
    std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
    std::lock(lock1, lock2);

    return (a_ == other.a_) && (b_ == other.b_);
}

// Implementation moved from header - no longer inline
bool DiscreteDistribution::operator!=(const DiscreteDistribution& other) const {
    return !(*this == other);
}

//==============================================================================
// 16. STREAM OPERATORS
//==============================================================================

std::ostream& operator<<(std::ostream& os, const DiscreteDistribution& distribution) {
    return os << distribution.toString();
}

std::istream& operator>>(std::istream& is, DiscreteDistribution& distribution) {
    std::string line;
    int a, b;

    // Expected format: "DiscreteUniform(a=<value>, b=<value>)"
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

    if (!line.starts_with("DiscreteUniform(")) {
        is.setstate(std::ios::failbit);
        return is;
    }

    // Extract a value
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
        a = std::stoi(a_str);
    } catch (...) {
        is.setstate(std::ios::failbit);
        return is;
    }

    // Extract b value
    size_t b_pos = line.find("b=", comma_pos);
    if (b_pos == std::string::npos) {
        is.setstate(std::ios::failbit);
        return is;
    }
    b_pos += 2;

    size_t close_paren = line.find(")", b_pos);
    if (close_paren == std::string::npos) {
        is.setstate(std::ios::failbit);
        return is;
    }

    try {
        std::string b_str = line.substr(b_pos, close_paren - b_pos);
        b = std::stoi(b_str);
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

// Implementation moved from header - NOT inline (needs external linkage)
DiscreteDistribution DiscreteDistribution::createUnchecked(int a, int b) noexcept {
    DiscreteDistribution dist(a, b, true);  // bypass validation
    return dist;
}

// Implementation moved from header - NOT inline (private constructor)
DiscreteDistribution::DiscreteDistribution(int a, int b, bool /*bypassValidation*/) noexcept
    : DistributionBase(), a_(a), b_(b) {
    // Cache will be updated on first use
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
}

//==============================================================================
// 18. PRIVATE BATCH IMPLEMENTATION METHODS
//==============================================================================

void DiscreteDistribution::getProbabilityBatchUnsafeImpl(const double* values, double* results,
                                                         std::size_t count, int a, int b,
                                                         double probability) const noexcept {
    // SIMD deferred: the rounding and range-test are not amenable to
    // vectorization without vector_floor + vector_blend primitives (deferred).
    for (std::size_t i = 0; i < count; ++i) {
        if (std::isnan(values[i])) {
            results[i] = values[i];
        } else if (const double k = std::round(values[i]); isValidIntegerValue(k)) {
            // Rounded to the nearest integer, as the scalar method.
            results[i] = (k >= a && k <= b) ? probability : detail::ZERO_DOUBLE;
        } else {
            results[i] = detail::ZERO_DOUBLE;
        }
    }
}

void DiscreteDistribution::getLogProbabilityBatchUnsafeImpl(const double* values, double* results,
                                                            std::size_t count, int a, int b,
                                                            double log_probability) const noexcept {
    // SIMD deferred: the rounding and range-test are not amenable to
    // vectorization without vector_floor + vector_blend primitives (deferred).
    for (std::size_t i = 0; i < count; ++i) {
        if (std::isnan(values[i])) {
            results[i] = values[i];
        } else if (const double k = std::round(values[i]); isValidIntegerValue(k)) {
            // Rounded to the nearest integer, as the scalar method.
            results[i] = (k >= a && k <= b) ? log_probability : detail::NEGATIVE_INFINITY;
        } else {
            results[i] = detail::NEGATIVE_INFINITY;
        }
    }
}

void DiscreteDistribution::getCumulativeProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, int a, int b,
    double inv_range) const noexcept {
    // SIMD deferred: branchy floor+compare CDF not amenable to vectorization
    // without vector_floor + vector_blend primitives (deferred;
    // docs/SIMD_OPTIMIZATION_REFERENCE.md, "Deferred work").
    for (std::size_t i = 0; i < count; ++i) {
        if (std::isnan(values[i])) {
            results[i] = values[i];
        } else if (values[i] < static_cast<double>(a)) {
            results[i] = detail::ZERO_DOUBLE;
        } else if (values[i] >= static_cast<double>(b)) {
            results[i] = detail::ONE;
        } else {
            const int k = static_cast<int>(std::floor(values[i]));
            const int numerator = k - a + detail::ONE_INT;
            results[i] = static_cast<double>(numerator) * inv_range;
        }
    }
}

//==========================================================================
// 19. PRIVATE COMPUTATIONAL METHODS
//==========================================================================

// Implementation moved from header - NOT inline due to complexity
void DiscreteDistribution::updateCacheUnsafe() const noexcept {
    // Primary calculations - compute once, reuse multiple times
    range_ = b_ - a_ + 1;
    probability_ = 1.0 / static_cast<double>(range_);
    mean_ = (static_cast<double>(a_) + static_cast<double>(b_)) / 2.0;

    // Variance for discrete uniform: ((b-a)(b-a+2))/12
    const double width = static_cast<double>(b_ - a_);
    variance_ = (width * (width + 2.0)) / 12.0;

    logProbability_ = -std::log(static_cast<double>(range_));

    // Optimization flags
    isBinary_ = (a_ == 0 && b_ == 1);
    isStandardDie_ = (a_ == 1 && b_ == 6);
    isSymmetric_ = (a_ == -b_);
    isSmallRange_ = (range_ <= 10);
    isLargeRange_ = (range_ > 1000);

    cache_valid_ = true;
    cacheValidAtomic_.store(true, std::memory_order_release);

    // Update atomic parameters for lock-free access
    atomicA_.store(a_, std::memory_order_release);
    atomicB_.store(b_, std::memory_order_release);
    atomicParamsValid_.store(true, std::memory_order_release);
}

// Static validation method moved from header for better compile times
void DiscreteDistribution::validateParameters(int a, int b) {
    if (a > b) {
        throw std::invalid_argument("Upper bound (b) must be >= lower bound (a)");
    }
    // Check for integer overflow in range calculation
    if (b > INT_MAX - 1 || a < INT_MIN + 1) {
        throw std::invalid_argument("Parameter range too large - risk of integer overflow");
    }
    // Additional safety check for very large ranges
    const long long range_check = static_cast<long long>(b) - static_cast<long long>(a) + 1;
    if (range_check > INT_MAX) {
        throw std::invalid_argument("Parameter range exceeds maximum supported size");
    }
}

//==========================================================================
// 20. PRIVATE UTILITY METHODS
//==========================================================================

// Static utility methods moved from header for better compile times
int DiscreteDistribution::roundToInt(double x) noexcept {
    return static_cast<int>(std::round(x));
}

bool DiscreteDistribution::isValidIntegerValue(double x) noexcept {
    return (x >= static_cast<double>(INT_MIN) && x <= static_cast<double>(INT_MAX));
}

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
