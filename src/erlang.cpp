#include "libstats/distributions/erlang.h"

#include "libstats/common/distribution_impl_common.h"
#include "libstats/core/dispatch_utils.h"
#include "libstats/core/math_utils.h"
#include "libstats/core/parallel_batch_fit.h"
#include "sample_moments.h"
#include "text_format.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace stats {

//==============================================================================
// 1. CONSTRUCTORS AND DESTRUCTOR
//==============================================================================

// Helpers: validate each parameter and return it, throwing before any member
// is constructed (mirrors ChiSquaredDistribution's requireValidDOF pattern).
static int requireValidK(int k) {
    if (k < 1)
        throw std::invalid_argument("Shape parameter k must be a positive integer (k >= 1)");
    return k;
}

static double requireValidLambda(double lambda) {
    if (std::isnan(lambda) || std::isinf(lambda) || lambda <= 0.0)
        throw std::invalid_argument("Rate parameter lambda must be a positive finite number");
    return lambda;
}

ErlangDistribution::ErlangDistribution(int k, double lambda)
    : DistributionBase(),
      k_(requireValidK(k)),
      lambda_(requireValidLambda(lambda)),
      gamma_(static_cast<double>(k_), lambda_) {}

ErlangDistribution::ErlangDistribution(const ErlangDistribution& other) : DistributionBase(other) {
    std::shared_lock<std::shared_mutex> lock(other.cache_mutex_);
    k_ = other.k_;
    lambda_ = other.lambda_;
    gamma_ = other.gamma_;
}

ErlangDistribution& ErlangDistribution::operator=(const ErlangDistribution& other) {
    if (this != &other) {
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        k_ = other.k_;
        lambda_ = other.lambda_;
        gamma_ = other.gamma_;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
    }
    return *this;
}

ErlangDistribution::ErlangDistribution(ErlangDistribution&& other) noexcept
    : DistributionBase(std::move(other)) {
    k_ = other.k_;
    lambda_ = other.lambda_;
    gamma_ = std::move(other.gamma_);
    other.k_ = 1;
    other.lambda_ = detail::ONE;
    other.gamma_ = GammaDistribution(detail::ONE, detail::ONE);
    other.cache_valid_ = false;
    other.cacheValidAtomic_.store(false, std::memory_order_release);
}

ErlangDistribution& ErlangDistribution::operator=(ErlangDistribution&& other) noexcept {
    if (this != &other) {
        // Both locks, as copy-assignment takes, in std::lock order; the source is written, so
        // exclusively (#184).
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::unique_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        k_ = other.k_;
        lambda_ = other.lambda_;
        gamma_ = std::move(other.gamma_);
        other.k_ = 1;
        other.lambda_ = detail::ONE;
        other.gamma_ = GammaDistribution(detail::ONE, detail::ONE);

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

ErlangDistribution ErlangDistribution::createUnchecked(int k, double lambda) noexcept {
    return ErlangDistribution(k, lambda, true);
}

ErlangDistribution::ErlangDistribution(int k, double lambda, bool /*bypassValidation*/) noexcept
    : DistributionBase(), k_(k), lambda_(lambda), gamma_(static_cast<double>(k), lambda) {
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
}

//==============================================================================
// 3. PARAMETER SETTERS
//==============================================================================

void ErlangDistribution::setK(int k) {
    {
        std::unique_lock<std::shared_mutex> lock(cache_mutex_);
        validateParameters(k, lambda_);
        k_ = k;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        // Under our lock (ours, then the delegate's, the order updateCacheUnsafe already uses),
        // so concurrent setters update the delegate in the order they update us.
        (void)gamma_.trySetAlpha(static_cast<double>(k));
    }
}

void ErlangDistribution::setLambda(double lambda) {
    {
        std::unique_lock<std::shared_mutex> lock(cache_mutex_);
        validateParameters(k_, lambda);
        lambda_ = lambda;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        // Under our lock (ours, then the delegate's, the order updateCacheUnsafe already uses),
        // so concurrent setters update the delegate in the order they update us.
        (void)gamma_.trySetBeta(lambda);
    }
}

void ErlangDistribution::setParameters(int k, double lambda) {
    validateParameters(k, lambda);
    {
        std::unique_lock<std::shared_mutex> lock(cache_mutex_);
        k_ = k;
        lambda_ = lambda;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        // Under our lock (ours, then the delegate's, the order updateCacheUnsafe already uses),
        // so concurrent setters update the delegate in the order they update us.
        (void)gamma_.trySetParameters(static_cast<double>(k), lambda);
    }
}

VoidResult ErlangDistribution::trySetK(int k) noexcept {
    {
        std::unique_lock<std::shared_mutex> lock(cache_mutex_);
        auto v = validateErlangParameters(k, lambda_);
        if (v.isError())
            return v;
        k_ = k;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        // Under our lock (ours, then the delegate's, the order updateCacheUnsafe already uses),
        // so concurrent setters update the delegate in the order they update us.
        (void)gamma_.trySetAlpha(static_cast<double>(k));
    }
    return VoidResult::ok({});
}

VoidResult ErlangDistribution::trySetLambda(double lambda) noexcept {
    {
        std::unique_lock<std::shared_mutex> lock(cache_mutex_);
        auto v = validateErlangParameters(k_, lambda);
        if (v.isError())
            return v;
        lambda_ = lambda;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        // Under our lock (ours, then the delegate's, the order updateCacheUnsafe already uses),
        // so concurrent setters update the delegate in the order they update us.
        (void)gamma_.trySetBeta(lambda);
    }
    return VoidResult::ok({});
}

VoidResult ErlangDistribution::trySetParameters(int k, double lambda) noexcept {
    auto v = validateErlangParameters(k, lambda);
    if (v.isError())
        return v;
    {
        std::unique_lock<std::shared_mutex> lock(cache_mutex_);
        k_ = k;
        lambda_ = lambda;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        // Under our lock (ours, then the delegate's, the order updateCacheUnsafe already uses),
        // so concurrent setters update the delegate in the order they update us.
        (void)gamma_.trySetParameters(static_cast<double>(k), lambda);
    }
    return VoidResult::ok({});
}

VoidResult ErlangDistribution::validateCurrentParameters() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return validateErlangParameters(k_, lambda_);
}

//==============================================================================
// 5. CORE PROBABILITY METHODS
//==============================================================================

double ErlangDistribution::getProbability(double x) const {
    // Pure delegation (ChiSquared pattern): GammaDistribution guards
    // non-finite x itself since #130 (pdf(±inf)=0, NaN propagates).
    return gamma_.getProbability(x);
}

double ErlangDistribution::getLogProbability(double x) const {
    return gamma_.getLogProbability(x);
}

//==============================================================================
// 6. DISTRIBUTION MANAGEMENT
//==============================================================================

void ErlangDistribution::fit(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument("Data vector cannot be empty");
    }
    for (double v : values) {
        if (!std::isfinite(v) || v <= detail::ZERO_DOUBLE) {
            throw std::invalid_argument("All values must be positive and finite for Erlang MLE");
        }
    }
    if (detail::allEqual(values))
        throw std::invalid_argument("Cannot fit Erlang: all values are equal");

    // The variance comes from the deviations: E[x²] − E[x]² kept no digit of it from a shape
    // near 1e16.
    const double unit = detail::powerOfTwoUnit(values);
    std::vector<double> x(values.size());
    std::transform(values.begin(), values.end(), x.begin(), [&](double v) { return v / unit; });
    const detail::SampleMoments m = detail::sampleMoments(x);
    const double var_x = m.sumSquares / static_cast<double>(x.size());

    // Method-of-moments shape estimate: k_hat = round(mean^2 / var), clamped
    // to >= 1. Equal values have no estimate (it diverges) and throw.
    //
    // #125-class guard: the round() result is compared against INT_MAX *as a
    // double*, before any narrowing cast. An unguarded static_cast<int> of a
    // double outside int's range is undefined behaviour, not just wrong;
    // values beyond int range saturate to INT_MAX -- the mathematically
    // nearest representable answer -- instead of invoking UB.
    constexpr double kMaxKAsDouble = 2147483647.0;  // INT_MAX, exactly representable as double
    const double raw = std::round((m.mean * m.mean) / var_x);
    const int k_hat = raw >= kMaxKAsDouble ? std::numeric_limits<int>::max()
                      : raw > 1.0          ? static_cast<int>(raw)
                                           : 1;
    const double lambda_hat = static_cast<double>(k_hat) / (m.mean * unit);
    setParameters(k_hat, lambda_hat);
}

void ErlangDistribution::parallelBatchFit(const std::vector<std::vector<double>>& datasets,
                                          std::vector<ErlangDistribution>& results) {
    detail::batchFitParallel(datasets, results);
}

void ErlangDistribution::reset() noexcept {
    {
        std::unique_lock<std::shared_mutex> lock(cache_mutex_);
        k_ = 1;
        lambda_ = detail::ONE;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        // Under our lock (ours, then the delegate's, the order updateCacheUnsafe already uses),
        // so concurrent setters update the delegate in the order they update us.
        (void)gamma_.trySetParameters(detail::ONE, detail::ONE);  // Gamma(1,1) = Erlang(1,1)
    }
}

std::string ErlangDistribution::toString() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return detail::writeText("ErlangDistribution",
                             {{"k", static_cast<double>(k_)}, {"lambda", lambda_}});
}

//==============================================================================
// 13. SMART AUTO-DISPATCH BATCH OPERATIONS
//==============================================================================

// Pure batch delegation (ChiSquared pattern). The scrub-delegate-fixup
// machinery that lived here at first landing was a workaround for Gamma's
// missing non-finite guards; #130 moved that handling into Gamma's own
// scalar entry points and batch fixup loops (scalar == batch at specials),
// so the wrapper adds nothing. Size checks and the no-overlap debug assert
// happen inside the delegate's DispatchUtils path.

void ErlangDistribution::getProbability(std::span<const double> values, std::span<double> results,
                                        const detail::PerformanceHint& hint) const {
    gamma_.getProbability(values, results, hint);
}

void ErlangDistribution::getLogProbability(std::span<const double> values,
                                           std::span<double> results,
                                           const detail::PerformanceHint& hint) const {
    gamma_.getLogProbability(values, results, hint);
}

//==============================================================================
// 15. COMPARISON OPERATORS
//==============================================================================

bool ErlangDistribution::operator==(const ErlangDistribution& other) const {
    if (this == &other)
        return true;
    std::shared_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
    std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
    std::lock(lock1, lock2);
    return k_ == other.k_ && lambda_ == other.lambda_;
}

bool ErlangDistribution::operator!=(const ErlangDistribution& other) const {
    return !(*this == other);
}

//==============================================================================
// 16. STREAM OPERATORS
//==============================================================================

std::ostream& operator<<(std::ostream& os, const ErlangDistribution& dist) {
    return os << dist.toString();
}

std::istream& operator>>(std::istream& is, ErlangDistribution& dist) {
    const auto v = detail::readText<2>(is, "ErlangDistribution", {"k", "lambda"});
    const auto k = v ? detail::exactInt((*v)[0]) : std::nullopt;
    if (!k || dist.trySetParameters(*k, (*v)[1]).isError())
        is.setstate(std::ios::failbit);
    return is;
}

//==============================================================================
// 20. PRIVATE CACHE MANAGEMENT
//==============================================================================

void ErlangDistribution::updateCacheUnsafe() const noexcept {
    // Sync gamma_ with current k_/lambda_. gamma_'s own mutex is independent
    // of ours, so this nested lock acquisition is safe.
    (void)gamma_.trySetParameters(static_cast<double>(k_), lambda_);
    cache_valid_ = true;
    cacheValidAtomic_.store(true, std::memory_order_release);
}

}  // namespace stats
