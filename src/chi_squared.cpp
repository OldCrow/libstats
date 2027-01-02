#include "libstats/distributions/chi_squared.h"

#include "libstats/common/distribution_impl_common.h"  // SIMD + parallel (AQ-7)
#include "libstats/core/dispatch_utils.h"
#include "libstats/core/math_utils.h"
#include "libstats/core/parallel_batch_fit.h"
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

// Helper: validate k and return it, throwing before any member is constructed.
// Used in the initializer list so that gamma_ is never constructed for invalid k.
static double requireValidDOF(double k) {
    // The same rule as create() and the setters, including the delegate's k/2 > 0 (#227).
    auto v = validateChiSquaredParameters(k);
    if (v.isError()) {
        throw std::invalid_argument(v.message());
    }
    return k;
}

ChiSquaredDistribution::ChiSquaredDistribution(double k)
    : DistributionBase(), k_(requireValidDOF(k)), gamma_(k / detail::TWO, detail::HALF) {
    // requireValidDOF throws before k_ or gamma_ are constructed for invalid k.
    // For valid k, gamma_ is initialized as Gamma(k/2, 0.5).
}

ChiSquaredDistribution::ChiSquaredDistribution(const ChiSquaredDistribution& other)
    : DistributionBase(other) {
    std::shared_lock<std::shared_mutex> lock(other.cache_mutex_);
    k_ = other.k_;
    gamma_ = other.gamma_;
}

ChiSquaredDistribution& ChiSquaredDistribution::operator=(const ChiSquaredDistribution& other) {
    if (this != &other) {
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        k_ = other.k_;
        gamma_ = other.gamma_;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
    }
    return *this;
}

ChiSquaredDistribution::ChiSquaredDistribution(ChiSquaredDistribution&& other) noexcept
    : DistributionBase(std::move(other)) {
    k_ = other.k_;
    gamma_ = std::move(other.gamma_);
    other.k_ = detail::ONE;
    other.gamma_ = GammaDistribution(detail::HALF, detail::HALF);
    other.cache_valid_ = false;
    other.cacheValidAtomic_.store(false, std::memory_order_release);
}

ChiSquaredDistribution& ChiSquaredDistribution::operator=(ChiSquaredDistribution&& other) noexcept {
    if (this != &other) {
        // Both locks, as copy-assignment takes, in std::lock order; the source is written, so
        // exclusively (#184).
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::unique_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        k_ = other.k_;
        gamma_ = std::move(other.gamma_);
        other.k_ = detail::ONE;
        other.gamma_ = GammaDistribution(detail::HALF, detail::HALF);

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

ChiSquaredDistribution ChiSquaredDistribution::createUnchecked(double k) noexcept {
    return ChiSquaredDistribution(k, true);
}

ChiSquaredDistribution::ChiSquaredDistribution(double k, bool /*bypassValidation*/) noexcept
    : DistributionBase(), k_(k), gamma_(k / detail::TWO, detail::HALF) {
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
}

//==============================================================================
// 3. PARAMETER SETTERS
//==============================================================================

void ChiSquaredDistribution::setK(double k) {
    validateParameters(k);
    {
        std::unique_lock<std::shared_mutex> lock(cache_mutex_);
        k_ = k;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        // Under our lock (ours, then the delegate's, the order updateCacheUnsafe already uses),
        // so concurrent setters update the delegate in the order they update us.
        (void)gamma_.trySetAlpha(k / detail::TWO);
    }
}

VoidResult ChiSquaredDistribution::trySetK(double k) noexcept {
    auto validation = validateChiSquaredParameters(k);
    if (validation.isError()) {
        return validation;
    }
    {
        std::unique_lock<std::shared_mutex> lock(cache_mutex_);
        k_ = k;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        // Under our lock (ours, then the delegate's, the order updateCacheUnsafe already uses),
        // so concurrent setters update the delegate in the order they update us.
        (void)gamma_.trySetAlpha(k / detail::TWO);
    }
    return VoidResult::ok({});
}

VoidResult ChiSquaredDistribution::validateCurrentParameters() const noexcept {
    return validateChiSquaredParameters(getK());
}

//==============================================================================
// 6. DISTRIBUTION MANAGEMENT
//==============================================================================

void ChiSquaredDistribution::fit(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument("Data vector cannot be empty");
    }
    for (double v : values) {
        if (v <= detail::ZERO_DOUBLE || !std::isfinite(v)) {
            throw std::invalid_argument(
                "All values must be positive and finite for chi-squared MLE");
        }
    }

    // The likelihood is largest where ψ(k/2) = mean(log(x/2)). The sample mean, which this
    // returned, is a moment estimate: at k = 0.3 its variance is 6.9 times the MLE's.
    double sum_log = detail::ZERO_DOUBLE;
    for (double v : values)
        sum_log += std::log(v);
    const double target = sum_log / static_cast<double>(values.size()) - detail::LN2;

    // Newton for a = k/2 from ψ's limiting forms: −1/a − γ near 0, log(a − ½) above. ψ is
    // increasing and concave, so the iterates rise to the root after at most one step above it.
    double a = target >= -2.22 ? std::exp(target) + detail::HALF
                               : -detail::ONE / (target + detail::EULER_MASCHERONI);
    for (std::size_t i = 0; i < detail::MAX_NEWTON_ITERATIONS; ++i) {
        const double next = a - (detail::digamma(a) - target) / detail::trigamma(a);
        const double step = next > detail::ZERO_DOUBLE ? next - a : -detail::HALF * a;
        a += step;
        if (std::abs(step) <= 1e-14 * a)
            break;
    }
    setK(detail::TWO * a);
}

void ChiSquaredDistribution::parallelBatchFit(const std::vector<std::vector<double>>& datasets,
                                              std::vector<ChiSquaredDistribution>& results) {
    detail::batchFitParallel(datasets, results);
}

void ChiSquaredDistribution::reset() noexcept {
    {
        std::unique_lock<std::shared_mutex> lock(cache_mutex_);
        k_ = detail::ONE;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        // Under our lock (ours, then the delegate's, the order updateCacheUnsafe already uses),
        // so concurrent setters update the delegate in the order they update us.
        (void)gamma_.trySetAlpha(detail::HALF);  // Gamma(0.5, 0.5) = χ²(1)
    }
}

std::string ChiSquaredDistribution::toString() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return detail::writeText("ChiSquaredDistribution", {{"k", k_}});
}

//==============================================================================
// 15. COMPARISON OPERATORS
//==============================================================================

bool ChiSquaredDistribution::operator==(const ChiSquaredDistribution& other) const {
    if (this == &other)
        return true;
    std::shared_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
    std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
    std::lock(lock1, lock2);
    return k_ == other.k_;
}

bool ChiSquaredDistribution::operator!=(const ChiSquaredDistribution& other) const {
    return !(*this == other);
}

//==============================================================================
// 16. STREAM OPERATORS
//==============================================================================

std::ostream& operator<<(std::ostream& os, const ChiSquaredDistribution& dist) {
    return os << dist.toString();
}

std::istream& operator>>(std::istream& is, ChiSquaredDistribution& dist) {
    const auto v = detail::readText<1>(is, "ChiSquaredDistribution", {"k"});
    if (!v || dist.trySetK((*v)[0]).isError())
        is.setstate(std::ios::failbit);
    return is;
}

//==============================================================================
// 20. PRIVATE CACHE MANAGEMENT
//==============================================================================

void ChiSquaredDistribution::updateCacheUnsafe() const noexcept {
    // Sync gamma_ with current k_. gamma_'s own mutex is independent of ours,
    // so this nested lock acquisition is safe.
    (void)gamma_.trySetAlpha(k_ / detail::TWO);
    cache_valid_ = true;
    cacheValidAtomic_.store(true, std::memory_order_release);
}

}  // namespace stats
