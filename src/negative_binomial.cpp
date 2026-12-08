#include "libstats/distributions/negative_binomial.h"

#include "libstats/common/cpu_detection_fwd.h"
#include "libstats/common/distribution_impl_common.h"  // SIMD + parallel (AQ-7)
#include "libstats/core/dispatch_thresholds.h"
#include "libstats/core/dispatch_utils.h"
#include "libstats/core/math_utils.h"
#include "libstats/core/parallel_batch_fit.h"

#include <algorithm>
#include <array>
#include <bit>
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

// The count argument stays in double end-to-end (#125). Every formula below
// takes a real-valued k through lgamma / beta_i, so narrowing it to int bought
// nothing and was UB past INT_MAX: x86 wraps to INT_MIN, AArch64 saturates to
// INT_MAX, and the public CDF disagreed with getQuantile's own search (#116).
// For counts that fit an int these produce the same double the int path did,
// so results below INT_MAX are bit-identical. `+ 0.0` folds round(-0.4) = -0.0
// into +0.0, which the int cast used to do implicitly.
inline double roundedCount(double x) noexcept {
    return std::round(x) + 0.0;
}
inline double flooredCount(double x) noexcept {
    return std::floor(x);
}

// CDF at a count k >= 0, I_p(r, k + 1), shared by getCumulativeProbability and getQuantile's
// search so the two agree everywhere. At r = 1 (Geometric) the closed form
// 1 - (1 - p)^(k+1) = -expm1((k + 1)·log1p(-p)) is exact to a few ulps, where the incomplete
// beta erred 2e-7 relative at p = 1e-12 and was not monotone in k (DH D4).
inline double cdfAtCount(double k, double r, double p) noexcept {
    if (r == detail::ONE)
        return -std::expm1((k + detail::ONE) * std::log1p(-p));
    return detail::beta_i(p, r, k + detail::ONE);
}

// Survival at a count k >= 0, P(X > k) = I_{1-p}(k + 1, r), formed as the complement itself so
// it keeps relative precision in the upper tail where 1 - cdfAtCount cancels; getSurvival and
// getQuantile's upper-half search share it. At r = 1 it is the closed form (1 - p)^(k+1): pow
// on 1 - p where that is exact (every p >= 1/2, and dyadic p), within an ulp, so a dyadic tail
// such as Geometric(1/2)'s 2^-(k+1) is exact and the quantile's tie at p = 1 - 2^-(k+1) resolves
// to k; otherwise exp((k + 1)·log1p(-p)), which keeps the relative precision 1 - p has lost.
inline double sfAtCount(double k, double r, double p) noexcept {
    if (r == detail::ONE) {
        const double q = detail::ONE - p;
        if (detail::ONE - q == p)
            return std::pow(q, k + detail::ONE);
        return std::exp((k + detail::ONE) * std::log1p(-p));
    }
    const double a = k + detail::ONE;
    // The prefix argument is unused since the corvus adoption (beta_i_pair ignores it), and
    // beta_prefactor_constant is an lbeta-class call: computing it here cost more than the CDF.
    return detail::beta_i_pair(detail::ONE - p, p, a, r, detail::ZERO_DOUBLE);
}

// Search indices for the quantile, so it can return counts past 2^53. Every double from 2^53 up is
// an integer, and non-negative doubles are ordered as their bit patterns, so index i is the count
// i up to 2^53 and the (i − 2^53)-th double above 2^53 beyond it, ending at +∞. Consecutive
// indices are consecutive representable counts.
constexpr std::int64_t kExactCounts = std::int64_t{1} << 53;
constexpr double kExactCountsDouble = 9007199254740992.0;  // 2^53
constexpr std::int64_t kExactCountsBits = std::bit_cast<std::int64_t>(kExactCountsDouble);

double countAtIndex(std::int64_t i) noexcept {
    if (i <= kExactCounts)
        return static_cast<double>(i);
    return std::bit_cast<double>(kExactCountsBits + (i - kExactCounts));
}

// The index of a count k ≥ 0 that is an integer or ≥ 2^53 (+∞ included).
std::int64_t indexOfCount(double k) noexcept {
    if (k <= kExactCountsDouble)
        return static_cast<std::int64_t>(k);
    return kExactCounts + (std::bit_cast<std::int64_t>(k) - kExactCountsBits);
}

// X ~ Poisson(lambda) as a count in double, for the gamma-Poisson sampler.
// std::poisson_distribution<int> is UB once the rate nears INT_MAX (#125),
// which Geometric(1e-9) reaches on ~12% of draws. Below 2^30 the int path is
// kept exactly (same param_type reset per draw) so existing seeded streams do
// not move. Above it the Poisson is its own normal limit to ~1/sqrt(lambda)
// < 3.1e-5, so draw round(lambda + sqrt(lambda) Z) directly in double; the
// clamp is unreachable in practice (Z < -32768) and only keeps the result a
// valid count.
inline double poissonCount(double lambda, std::poisson_distribution<int>& poisson_dist,
                           std::mt19937& rng) {
    constexpr double kIntPoissonMaxRate = 1073741824.0;  // 2^30
    if (lambda < kIntPoissonMaxRate) {
        poisson_dist.param(std::poisson_distribution<int>::param_type{lambda});
        return static_cast<double>(poisson_dist(rng));
    }
    std::normal_distribution<double> normal_dist(lambda, std::sqrt(lambda));
    return std::max(detail::ZERO_DOUBLE, std::round(normal_dist(rng)));
}

}  // namespace

namespace {
// log of Γ(k + r)/(Γ(k + 1)·Γ(r))·p^r·(1 − p)^k, written as r/(k + r) times the binomial pmf of
// r successes and k failures, so detail::binomial_log_pmf forms it without the lgamma
// cancellation at large counts (#172). Where k/r overflows (k = 1e300 at r = 1e-300), r/k is
// below 1/DBL_MAX and log1p(k/r) is log k − log r to an ulp or two; log1p(+∞) = +∞ there gave
// NaN against binomial_log_pmf's infinite deviance term.
[[nodiscard]] inline double nbLogPmf(double k, double r, double p) noexcept {
    const double ratio = k / r;
    const double log_ratio = (ratio <= std::numeric_limits<double>::max())
                                 ? std::log1p(ratio)
                                 : std::log(k) - std::log(r);
    return detail::binomial_log_pmf(r, k, p) - log_ratio;
}

// The log-pmf of a whole batch, or the pmf where as_pmf. nbLogPmf asks corvus for
// lgamma(r + 1) and lgamma(k + r + 1) wherever those arguments are below
// STIRLING_PREFACTOR_SHAPE, one length-1 span each per element. Here lgamma(r + 1) is taken once
// for the batch and the lgamma(k + r + 1) of a block of 256 go through one corvus span;
// lgamma(k + 1) is an integer argument, which detail::lgamma reads from its table. Same bits as
// the per-element form: binomial_log_pmf's five-argument overload reads the supplied values
// exactly where the three-argument one calls detail::lgamma.
void nbLogPmfBatch(const double* values, double* results, std::size_t count, double r, double p,
                   bool p_is_one, bool as_pmf) noexcept {
    constexpr double kShape = detail::STIRLING_PREFACTOR_SHAPE;
    const double log_zero = as_pmf ? detail::ZERO_DOUBLE : detail::NEGATIVE_INFINITY;
    const double log_one = as_pmf ? detail::ONE : detail::ZERO_DOUBLE;
    const double lgamma_r1 = r < kShape ? detail::lgamma(r + detail::ONE) : detail::ZERO_DOUBLE;

    constexpr std::size_t kBlock = 256;
    std::array<double, kBlock> counts;     // k of each live element
    std::array<double, kBlock> lgamma_n1;  // lgamma(k + r + 1) where it is read
    std::array<double, kBlock> queued;     // the k + r + 1 that go to the span
    std::array<double, kBlock> queued_out;
    std::array<std::size_t, kBlock> index;        // live element -> position in the batch
    std::array<std::size_t, kBlock> queued_slot;  // queued value -> live element
    for (std::size_t start = 0; start < count; start += kBlock) {
        const std::size_t len = std::min(kBlock, count - start);
        std::size_t live = 0;
        std::size_t n_queued = 0;
        for (std::size_t j = 0; j < len; ++j) {
            const std::size_t i = start + j;
            const double x = values[i];
            if (!std::isfinite(x)) {
                results[i] = std::isnan(x) ? x : log_zero;
                continue;
            }
            const double k = roundedCount(x);
            if (k < 0) {
                results[i] = log_zero;
                continue;
            }
            if (p_is_one) {
                results[i] = (k == detail::ZERO_DOUBLE) ? log_one : log_zero;
                continue;
            }
            // binomial_log_pmf(r, k, p) reads lgamma(n + 1), n = fl(r + k), only for k > 0 and
            // n below the Stirling shape. An integer n + 1 is a table read; the rest are queued.
            lgamma_n1[live] = detail::ZERO_DOUBLE;
            const double n = r + k;
            if (k > detail::ZERO_DOUBLE && n < kShape) {
                const double n1 = n + detail::ONE;
                if (n1 == std::floor(n1)) {
                    lgamma_n1[live] = detail::lgamma(n1);
                } else {
                    queued[n_queued] = n1;
                    queued_slot[n_queued] = live;
                    ++n_queued;
                }
            }
            counts[live] = k;
            index[live] = i;
            ++live;
        }
        if (n_queued > 0) {
            detail::vector_lgamma(std::span<const double>{queued.data(), n_queued},
                                  std::span<double>{queued_out.data(), n_queued});
            for (std::size_t q = 0; q < n_queued; ++q)
                lgamma_n1[queued_slot[q]] = queued_out[q];
        }
        for (std::size_t j = 0; j < live; ++j) {
            const double k = counts[j];
            const double ratio = k / r;
            const double log_ratio = (ratio <= std::numeric_limits<double>::max())
                                         ? std::log1p(ratio)
                                         : std::log(k) - std::log(r);
            const double lp =
                detail::binomial_log_pmf(r, k, p, lgamma_r1, lgamma_n1[j]) - log_ratio;
            results[index[j]] =
                as_pmf ? std::clamp(std::exp(lp), detail::ZERO_DOUBLE, detail::ONE) : lp;
        }
    }
}

// PARALLEL and WORK_STEALING take one snapshot and run the lock-free batch kernels over slices
// of this many elements, as Beta does. Calling the scalar methods per element took
// withCacheSnapshot's shared_lock on every element from every thread (#175).
constexpr std::size_t kBatchSlice = 1024;
}  // namespace

//==============================================================================
// 1. CONSTRUCTORS AND DESTRUCTOR
//==============================================================================

NegativeBinomialDistribution::NegativeBinomialDistribution(double r, double p)
    : DistributionBase(), r_(r), p_(p) {
    validateParameters(r, p);
    updateCacheUnsafe();
}

NegativeBinomialDistribution::NegativeBinomialDistribution(
    const NegativeBinomialDistribution& other)
    : DistributionBase(other) {
    std::shared_lock<std::shared_mutex> lock(other.cache_mutex_);
    r_ = other.r_;
    p_ = other.p_;
    logGammaR_ = other.logGammaR_;
    logP_ = other.logP_;
    log1mP_ = other.log1mP_;
    atomicR_.store(r_, std::memory_order_release);
    atomicP_.store(p_, std::memory_order_release);
}

NegativeBinomialDistribution& NegativeBinomialDistribution::operator=(
    const NegativeBinomialDistribution& other) {
    if (this != &other) {
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        r_ = other.r_;
        p_ = other.p_;
        logGammaR_ = other.logGammaR_;
        logP_ = other.logP_;
        log1mP_ = other.log1mP_;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        atomicR_.store(r_, std::memory_order_release);
        atomicP_.store(p_, std::memory_order_release);
    }
    return *this;
}

NegativeBinomialDistribution::NegativeBinomialDistribution(
    NegativeBinomialDistribution&& other) noexcept
    : DistributionBase(std::move(other)) {
    r_ = other.r_;
    p_ = other.p_;
    logGammaR_ = other.logGammaR_;
    logP_ = other.logP_;
    log1mP_ = other.log1mP_;
    other.r_ = detail::ONE;
    other.p_ = detail::HALF;
    other.cache_valid_ = false;
    other.cacheValidAtomic_.store(false, std::memory_order_release);
    atomicR_.store(r_, std::memory_order_release);
    atomicP_.store(p_, std::memory_order_release);
}

NegativeBinomialDistribution& NegativeBinomialDistribution::operator=(
    NegativeBinomialDistribution&& other) noexcept {
    if (this != &other) {
        // Both locks, as copy-assignment takes, in std::lock order; the source is written, so
        // exclusively (#184).
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::unique_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        r_ = other.r_;
        p_ = other.p_;
        logGammaR_ = other.logGammaR_;
        logP_ = other.logP_;
        log1mP_ = other.log1mP_;
        other.r_ = detail::ONE;
        other.p_ = detail::HALF;

        cache_valid_ = false;
        other.cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        other.cacheValidAtomic_.store(false, std::memory_order_release);
        atomicR_.store(r_, std::memory_order_release);
        atomicP_.store(p_, std::memory_order_release);
    }
    return *this;
}

//==============================================================================
// 2. PRIVATE FACTORY METHODS
//==============================================================================

NegativeBinomialDistribution NegativeBinomialDistribution::createUnchecked(double r,
                                                                           double p) noexcept {
    return NegativeBinomialDistribution(r, p, true);
}

NegativeBinomialDistribution::NegativeBinomialDistribution(double r, double p,
                                                           bool /*bypassValidation*/) noexcept
    : DistributionBase(), r_(r), p_(p) {
    updateCacheUnsafe();
}

//==============================================================================
// 3. PARAMETER GETTERS AND SETTERS
//==============================================================================

void NegativeBinomialDistribution::setR(double r) {
    // Lock before validating: validate against member p_ (not getP()) so that
    // no concurrent setP() can change p_ between the validation and the write.
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateNegativeBinomialParameters(r, p_);
    if (v.isError())
        throw std::invalid_argument(v.message());
    r_ = r;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void NegativeBinomialDistribution::setP(double p) {
    // Lock before validating: validate against member r_ (not getR()) so that
    // no concurrent setR() can change r_ between the validation and the write.
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateNegativeBinomialParameters(r_, p);
    if (v.isError())
        throw std::invalid_argument(v.message());
    p_ = p;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void NegativeBinomialDistribution::setParameters(double r, double p) {
    validateParameters(r, p);
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    r_ = r;
    p_ = p;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

double NegativeBinomialDistribution::getMean() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return r_ * (detail::ONE - p_) / p_;
}

double NegativeBinomialDistribution::getVariance() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return r_ * (detail::ONE - p_) / (p_ * p_);
}

double NegativeBinomialDistribution::getSkewness() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    const double denom = r_ * (detail::ONE - p_);
    if (denom <= detail::ZERO)
        return detail::ZERO_DOUBLE;
    return (detail::TWO - p_) / std::sqrt(denom);
}

double NegativeBinomialDistribution::getKurtosis() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    const double q = detail::ONE - p_;
    const double denom = r_ * q;
    if (denom <= detail::ZERO)
        return detail::ZERO_DOUBLE;
    return detail::SIX / r_ + (p_ * p_) / denom;
}

//==============================================================================
// 4. RESULT-BASED SETTERS
//==============================================================================

VoidResult NegativeBinomialDistribution::trySetR(double r) noexcept {
    // Acquire lock first: validate against member p_ (not getP()) to close the TOCTOU
    // window where a concurrent setP() could change p_ between validate and update,
    // causing setR() to throw inside a noexcept context -> std::terminate.
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateNegativeBinomialParameters(r, p_);
    if (v.isError())
        return v;
    r_ = r;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult NegativeBinomialDistribution::trySetP(double p) noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateNegativeBinomialParameters(r_, p);
    if (v.isError())
        return v;
    p_ = p;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult NegativeBinomialDistribution::trySetParameters(double r, double p) noexcept {
    auto v = validateNegativeBinomialParameters(r, p);
    if (v.isError())
        return v;
    // Assigned here, not through the throwing setParameters, as trySetR and trySetP.
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    r_ = r;
    p_ = p;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult NegativeBinomialDistribution::validateCurrentParameters() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return validateNegativeBinomialParameters(r_, p_);
}

//==============================================================================
// 5. CORE PROBABILITY METHODS
//==============================================================================

double NegativeBinomialDistribution::getProbability(double x) const {
    if (std::isnan(x))
        return std::numeric_limits<double>::quiet_NaN();
    if (!std::isfinite(x))
        return detail::ZERO_DOUBLE;  // ±inf is not a valid count → 0
    const double k = roundedCount(x);
    if (k < 0)
        return detail::ZERO_DOUBLE;

    double sp, sr;
    withCacheSnapshot([&] {
        sp = p_;
        sr = r_;
    });
    if (sp >= detail::ONE)
        return (k == detail::ZERO_DOUBLE) ? detail::ONE : detail::ZERO_DOUBLE;
    const double lp_val = nbLogPmf(k, sr, sp);

    return std::clamp(std::exp(lp_val), detail::ZERO_DOUBLE, detail::ONE);
}

double NegativeBinomialDistribution::getLogProbability(double x) const {
    if (std::isnan(x))
        return std::numeric_limits<double>::quiet_NaN();
    if (!std::isfinite(x))
        return detail::NEGATIVE_INFINITY;  // ±inf → -∞
    const double k = roundedCount(x);
    if (k < 0)
        return detail::NEGATIVE_INFINITY;

    double sp, sr;
    withCacheSnapshot([&] {
        sp = p_;
        sr = r_;
    });
    if (sp >= detail::ONE)
        return (k == detail::ZERO_DOUBLE) ? detail::ZERO_DOUBLE : detail::NEGATIVE_INFINITY;
    return nbLogPmf(k, sr, sp);
}

double NegativeBinomialDistribution::getCumulativeProbability(double x) const {
    double sp, sr;
    withCacheSnapshot([&] {
        sp = p_;
        sr = r_;
    });
    double result;
    getCumulativeProbabilityBatchImpl(&x, &result, 1, sr, sp);
    return result;
}

double NegativeBinomialDistribution::getSurvival(double x) const {
    double sp, sr;
    withCacheSnapshot([&] {
        sp = p_;
        sr = r_;
    });
    if (!std::isfinite(x))
        return std::isnan(x) ? std::numeric_limits<double>::quiet_NaN()
                             : ((x < 0) ? detail::ONE : detail::ZERO_DOUBLE);
    const double k = flooredCount(x);
    return (k < 0) ? detail::ONE : sfAtCount(k, sr, sp);
}

double NegativeBinomialDistribution::getQuantile(double prob) const {
    if (std::isnan(prob))
        return std::numeric_limits<double>::quiet_NaN();  // NaN in, NaN out (AR D3)
    if (prob < detail::ZERO_DOUBLE || prob > detail::ONE)
        throw std::invalid_argument("Probability must be in [0, 1]");
    if (prob == detail::ZERO_DOUBLE)
        return detail::ZERO_DOUBLE;

    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    const double r = r_, p = p_;
    lock.unlock();
    // p = 1 puts all the mass at 0, so S(0) = 0 and every quantile is 0, Q(1) included: the
    // smallest k with S(k) ≤ 1 − prob. Otherwise the support is unbounded and S(k) > 0 for every
    // count, so Q(1) is +∞.
    if (p >= detail::ONE)
        return detail::ZERO_DOUBLE;
    if (prob == detail::ONE)
        return std::numeric_limits<double>::infinity();

    // The search runs over search indices, not counts: index i ≤ 2^53 is the count i, and above
    // that each index is the next double, all of which are integers (countAtIndex). The range
    // ends at +∞, the answer of last resort, so a quantile past 2^53 is the smallest
    // representable count that qualifies instead of 2^53 itself: Geometric(1e-20).Q(½) returned
    // 2^53 for 6.93e19. No moment-based upper bound is used: any is wrong somewhere (#116).
    // Galloping from the guess makes the width of the range cost nothing.
    const std::int64_t hi = indexOfCount(std::numeric_limits<double>::infinity());

    // The same I_p(r, k+1) and survival that getCumulativeProbability and getSurvival compute
    // (both carry the count in double, #125), so the public CDF agrees with this search
    // everywhere. +∞ is only ever the unchecked last resort; it is answered here without a call.
    const auto cdf_at = [&](std::int64_t i) {
        const double k = countAtIndex(i);
        return std::isinf(k) ? detail::ONE : cdfAtCount(k, r, p);
    };
    const auto sf_at = [&](std::int64_t i) {
        const double k = countAtIndex(i);
        return std::isinf(k) ? detail::ZERO_DOUBLE : sfAtCount(k, r, p);
    };

    // The guess: at r = 1 the closed form ⌈log(1 − prob)/log(1 − p)⌉ − 1 with both logs by
    // log1p, usually the answer itself; otherwise the Cornish-Fisher normal approximation. Either
    // is only a start: the search decides on the library's own F and S.
    double guess;
    if (r == detail::ONE) {
        guess = std::ceil(std::log1p(-prob) / std::log1p(-p)) - detail::ONE;
    } else {
        const double mean = r * (detail::ONE - p) / p;
        const double stddev = std::sqrt(r * (detail::ONE - p) / (p * p));
        const double skewness = (detail::TWO - p) / std::sqrt(r * (detail::ONE - p));
        guess = detail::discrete_quantile_guess(prob, mean, stddev, skewness);
    }
    const double guess_index = (guess > detail::ZERO_DOUBLE)
                                   ? static_cast<double>(indexOfCount(std::ceil(guess)))
                                   : detail::ZERO_DOUBLE;

    // Smallest count with CDF(k) >= prob (prob <= 1/2) or S(k) <= 1 - prob (prob > 1/2).
    return countAtIndex(detail::discrete_quantile_search(cdf_at, sf_at, prob, 0, hi, guess_index));
}

double NegativeBinomialDistribution::sample(std::mt19937& rng) const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    const double r = r_;
    const double p = p_;
    lock.unlock();
    // Gamma-Poisson mixture: λ ~ Gamma(r, (1-p)/p), then X ~ Poisson(λ)
    std::gamma_distribution<double> gamma_dist(r, (detail::ONE - p) / p);
    const double lambda = gamma_dist(rng);
    std::poisson_distribution<int> poisson_dist(1.0);
    return poissonCount(lambda, poisson_dist, rng);
}

std::vector<double> NegativeBinomialDistribution::sample(std::mt19937& rng, size_t count) const {
    std::vector<double> samples;
    samples.reserve(count);
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    const double r = r_;
    const double p = p_;
    lock.unlock();
    std::gamma_distribution<double> gamma_dist(r, (detail::ONE - p) / p);
    std::poisson_distribution<int> poisson_dist(1.0);
    for (size_t i = 0; i < count; ++i) {
        const double lambda = gamma_dist(rng);
        samples.push_back(poissonCount(lambda, poisson_dist, rng));
    }
    return samples;
}

//==============================================================================
// 6. DISTRIBUTION MANAGEMENT
//==============================================================================

void NegativeBinomialDistribution::fit(const std::vector<double>& values) {
    if (values.empty())
        throw std::invalid_argument("Cannot fit distribution to empty data");

    // FIT-5: align with the rest of the library by throwing on invalid data.
    // Previous behaviour silently discarded negatives, inconsistent with Poisson etc.
    for (double v : values) {
        if (!std::isfinite(v) || v < detail::ZERO_DOUBLE)
            throw std::invalid_argument(
                "NegativeBinomial fit: all values must be non-negative and finite");
    }

    std::vector<double> obs;
    obs.reserve(values.size());
    for (double v : values)
        obs.push_back(std::round(v));

    if (obs.empty()) {
        reset();
        return;
    }

    const double n = static_cast<double>(obs.size());
    double mean = detail::ZERO_DOUBLE;
    for (double k : obs)
        mean += k;
    mean /= n;

    if (mean <= detail::ZERO_DOUBLE) {
        // All zeros: r=1, p=1
        setParameters(detail::ONE, detail::ONE);
        return;
    }

    double var = detail::ZERO_DOUBLE;
    for (double k : obs) {
        const double d = k - mean;
        var += d * d;
    }
    var /= (n - detail::ONE > detail::ZERO ? n - detail::ONE : detail::ONE);

    // Under-dispersion: use MoM with fallback r̂ = 1
    double r_hat;
    if (var <= mean + detail::ZERO) {
        r_hat = detail::ONE;
    } else {
        r_hat = (mean * mean) / (var - mean);
        if (!std::isfinite(r_hat) || r_hat <= detail::ZERO_DOUBLE)
            r_hat = detail::ONE;
    }

    // Newton-Raphson on the profile score equation:
    //   f(r) = Σᵢ [ψ(kᵢ+r) − ψ(r)] + n·[log(r) − log(r+k̄)] = 0
    //   f'(r) = Σᵢ [ψ'(kᵢ+r) − ψ'(r)] + n·[1/r − 1/(r+k̄)]
    //
    // After convergence: p̂ = r / (r + k̄)
    //
    // Reference: Ported from libhmm's nb_mle_solve.
    constexpr int MAX_ITER = 200;
    constexpr double CONV_TOL = 1e-11;

    double r_curr = r_hat;
    for (int iter = 0; iter < MAX_ITER; ++iter) {
        double score = detail::ZERO_DOUBLE;
        double d_score = detail::ZERO_DOUBLE;
        for (double k : obs) {
            score += detail::digamma(k + r_curr) - detail::digamma(r_curr);
            d_score += detail::trigamma(k + r_curr) - detail::trigamma(r_curr);
        }
        score += n * (std::log(r_curr) - std::log(r_curr + mean));
        d_score += n * (detail::ONE / r_curr - detail::ONE / (r_curr + mean));

        if (std::fabs(d_score) < 1e-15)
            break;
        const double dr = score / d_score;
        r_curr -= dr;
        if (r_curr <= detail::ZERO_DOUBLE) {
            r_curr = detail::HIGH_PRECISION_TOLERANCE;
        }
        if (std::fabs(dr) < CONV_TOL * r_curr)
            break;
    }

    if (!std::isfinite(r_curr) || r_curr <= detail::ZERO_DOUBLE)
        r_curr = r_hat;

    const double p_hat =
        std::clamp(r_curr / (r_curr + mean), detail::HIGH_PRECISION_TOLERANCE, detail::ONE);
    setParameters(r_curr, p_hat);
}

void NegativeBinomialDistribution::parallelBatchFit(
    const std::vector<std::vector<double>>& datasets,
    std::vector<NegativeBinomialDistribution>& results) {
    detail::batchFitParallel(datasets, results);
}

void NegativeBinomialDistribution::reset() noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    r_ = detail::ONE;
    p_ = detail::HALF;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

std::string NegativeBinomialDistribution::toString() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    std::ostringstream oss;
    oss << std::setprecision(std::numeric_limits<double>::max_digits10);
    oss << "NegativeBinomialDistribution(r=" << r_ << ",p=" << p_ << ")";
    return oss.str();
}

//==============================================================================
// 12. DISTRIBUTION-SPECIFIC UTILITY METHODS
//==============================================================================

double NegativeBinomialDistribution::getRAtomic() const noexcept {
    if (atomicParamsValid_.load(std::memory_order_acquire))
        return atomicR_.load(std::memory_order_acquire);
    return getR();
}

double NegativeBinomialDistribution::getPAtomic() const noexcept {
    if (atomicParamsValid_.load(std::memory_order_acquire))
        return atomicP_.load(std::memory_order_acquire);
    return getP();
}

double NegativeBinomialDistribution::getMode() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    if (r_ <= detail::ONE)
        return detail::ZERO_DOUBLE;
    return std::floor((r_ - detail::ONE) * (detail::ONE - p_) / p_);
}

double NegativeBinomialDistribution::getEntropy() const {
    double sr, sp;
    withCacheSnapshot([&] {
        sr = r_;
        sp = p_;
    });
    const double var = sr * (detail::ONE - sp) / (sp * sp);
    if (var <= detail::ZERO)
        return detail::ZERO_DOUBLE;
    return detail::HALF * std::log(detail::TWO * detail::PI * detail::E * var);
}

//==============================================================================
// 13. SMART AUTO-DISPATCH BATCH OPERATIONS
//==============================================================================

void NegativeBinomialDistribution::getProbability(std::span<const double> values,
                                                  std::span<double> results,
                                                  const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::PDF,
        [](const NegativeBinomialDistribution& d, double x) { return d.getProbability(x); },
        [](const NegativeBinomialDistribution& d, const double* vals, double* res, size_t count) {
            double r, sp, lp, l1mp;
            d.withCacheSnapshot([&] {
                r = d.r_;
                sp = d.p_;
                lp = d.logP_;
                l1mp = d.log1mP_;
            });
            d.getProbabilityBatchImpl(vals, res, count, r, sp, lp, l1mp);
        },
        [](const NegativeBinomialDistribution& d, std::span<const double> vals,
           std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double r, sp, lp, l1mp;
            d.withCacheSnapshot([&] {
                r = d.r_;
                sp = d.p_;
                lp = d.logP_;
                l1mp = d.log1mP_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::PDF),
                [&](std::size_t start, std::size_t len) {
                    d.getProbabilityBatchImpl(vals.data() + start, res.data() + start, len, r, sp,
                                              lp, l1mp);
                });
        },
        [](const NegativeBinomialDistribution& d, std::span<const double> vals,
           std::span<double> res, WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double r, sp, lp, l1mp;
            d.withCacheSnapshot([&] {
                r = d.r_;
                sp = d.p_;
                lp = d.logP_;
                l1mp = d.log1mP_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getProbabilityBatchImpl(vals.data() + start, res.data() + start, len, r, sp, lp,
                                          l1mp);
            });
        });
}

void NegativeBinomialDistribution::getLogProbability(std::span<const double> values,
                                                     std::span<double> results,
                                                     const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::LOG_PDF,
        [](const NegativeBinomialDistribution& d, double x) { return d.getLogProbability(x); },
        [](const NegativeBinomialDistribution& d, const double* vals, double* res, size_t count) {
            double r, sp, lp, l1mp;
            d.withCacheSnapshot([&] {
                r = d.r_;
                sp = d.p_;
                lp = d.logP_;
                l1mp = d.log1mP_;
            });
            d.getLogProbabilityBatchImpl(vals, res, count, r, sp, lp, l1mp);
        },
        [](const NegativeBinomialDistribution& d, std::span<const double> vals,
           std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double r, sp, lp, l1mp;
            d.withCacheSnapshot([&] {
                r = d.r_;
                sp = d.p_;
                lp = d.logP_;
                l1mp = d.log1mP_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::LOG_PDF),
                [&](std::size_t start, std::size_t len) {
                    d.getLogProbabilityBatchImpl(vals.data() + start, res.data() + start, len, r,
                                                 sp, lp, l1mp);
                });
        },
        [](const NegativeBinomialDistribution& d, std::span<const double> vals,
           std::span<double> res, WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double r, sp, lp, l1mp;
            d.withCacheSnapshot([&] {
                r = d.r_;
                sp = d.p_;
                lp = d.logP_;
                l1mp = d.log1mP_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getLogProbabilityBatchImpl(vals.data() + start, res.data() + start, len, r, sp,
                                             lp, l1mp);
            });
        });
}

void NegativeBinomialDistribution::getCumulativeProbability(
    std::span<const double> values, std::span<double> results,
    const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::CDF,
        [](const NegativeBinomialDistribution& d, double x) {
            return d.getCumulativeProbability(x);
        },
        [](const NegativeBinomialDistribution& d, const double* vals, double* res, size_t count) {
            double r, sp;
            d.withCacheSnapshot([&] {
                r = d.r_;
                sp = d.p_;
            });
            d.getCumulativeProbabilityBatchImpl(vals, res, count, r, sp);
        },
        [](const NegativeBinomialDistribution& d, std::span<const double> vals,
           std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double r, sp;
            d.withCacheSnapshot([&] {
                r = d.r_;
                sp = d.p_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::CDF),
                [&](std::size_t start, std::size_t len) {
                    d.getCumulativeProbabilityBatchImpl(vals.data() + start, res.data() + start,
                                                        len, r, sp);
                });
        },
        [](const NegativeBinomialDistribution& d, std::span<const double> vals,
           std::span<double> res, WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double r, sp;
            d.withCacheSnapshot([&] {
                r = d.r_;
                sp = d.p_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getCumulativeProbabilityBatchImpl(vals.data() + start, res.data() + start, len, r,
                                                    sp);
            });
        });
}

//==============================================================================
// 14. EXPLICIT STRATEGY BATCH OPERATIONS
//==============================================================================

//==============================================================================
// 15. COMPARISON OPERATORS
//==============================================================================

bool NegativeBinomialDistribution::operator==(const NegativeBinomialDistribution& other) const {
    // d == d would lock the same shared_mutex twice from one thread (undefined).
    if (this == &other)
        return true;
    std::shared_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
    std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
    std::lock(lock1, lock2);
    return (std::fabs(r_ - other.r_) < detail::ULTRA_HIGH_PRECISION_TOLERANCE) &&
           (std::fabs(p_ - other.p_) < detail::ULTRA_HIGH_PRECISION_TOLERANCE);
}

bool NegativeBinomialDistribution::operator!=(const NegativeBinomialDistribution& other) const {
    return !(*this == other);
}

//==============================================================================
// 16. STREAM OPERATORS
//==============================================================================

std::ostream& operator<<(std::ostream& os, const NegativeBinomialDistribution& d) {
    return os << d.toString();
}

std::istream& operator>>(std::istream& is, NegativeBinomialDistribution& d) {
    std::string token;
    is >> token;
    if (!token.starts_with("NegativeBinomialDistribution(")) {
        is.setstate(std::ios::failbit);
        return is;
    }
    const size_t r_pos = token.find("r=");
    const size_t comma = token.find(",", r_pos);
    const size_t p_pos = token.find("p=");
    const size_t close = token.find(")", p_pos);
    if (r_pos == std::string::npos || comma == std::string::npos || p_pos == std::string::npos ||
        close == std::string::npos) {
        is.setstate(std::ios::failbit);
        return is;
    }
    try {
        const double r = detail::parse_double(token.substr(r_pos + 2, comma - r_pos - 2));
        const double p = detail::parse_double(token.substr(p_pos + 2, close - p_pos - 2));
        auto result = d.trySetParameters(r, p);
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
// Scalar loop with cached logGammaR_, logP_, log1mP_ — same pattern as
// Binomial: no SIMD because lgamma(k+r) varies per element.
//==============================================================================

void NegativeBinomialDistribution::getLogProbabilityBatchImpl(const double* values, double* results,
                                                              std::size_t count, double cached_r,
                                                              double cached_p,
                                                              [[maybe_unused]] double cached_logP,
                                                              double cached_log1mP) const noexcept {
    // cached_log1mP == -inf when p = 1, where every count but 0 has probability 0.
    nbLogPmfBatch(values, results, count, cached_r, cached_p, !std::isfinite(cached_log1mP), false);
}

void NegativeBinomialDistribution::getProbabilityBatchImpl(const double* values, double* results,
                                                           std::size_t count, double cached_r,
                                                           double cached_p,
                                                           [[maybe_unused]] double cached_logP,
                                                           double cached_log1mP) const noexcept {
    // cached_log1mP == -inf when p = 1, where every count but 0 has probability 0.
    nbLogPmfBatch(values, results, count, cached_r, cached_p, !std::isfinite(cached_log1mP), true);
}

void NegativeBinomialDistribution::getCumulativeProbabilityBatchImpl(
    const double* values, double* results, std::size_t count, double cached_r,
    double cached_p) const noexcept {
    // The beta form handed to corvus as spans, a block at a time, where it would be corvus::beta_p
    // itself: I_p(r, k + 1) with p strictly inside (0, 1), r > 0 and not the Geometric closed
    // form. Every other case (r = 1, p at an end, NaN parameters) keeps cdfAtCount per element,
    // whose guards (detail::beta_i's) these conditions mirror, so the bits match the scalar path.
    const bool spans = cached_r != detail::ONE && cached_r > detail::ZERO_DOUBLE &&
                       cached_p > detail::ZERO_DOUBLE && cached_p < detail::ONE;
    constexpr std::size_t kBlock = 256;
    std::array<double, kBlock> shape_a;
    std::array<double, kBlock> shape_b;
    std::array<double, kBlock> out;
    std::array<std::size_t, kBlock> index;
    for (std::size_t start = 0; start < count; start += kBlock) {
        const std::size_t len = std::min(kBlock, count - start);
        std::size_t live = 0;
        for (std::size_t j = 0; j < len; ++j) {
            const std::size_t i = start + j;
            const double x = values[i];
            // EDGE-3: CDF(-inf) must be 0, not 1. Three-way branch on non-finite inputs.
            if (!std::isfinite(x)) {
                results[i] = std::isnan(x) ? std::numeric_limits<double>::quiet_NaN()
                                           : ((x < 0) ? detail::ZERO_DOUBLE : detail::ONE);
                continue;
            }
            const double k = flooredCount(x);
            if (k < 0) {
                results[i] = detail::ZERO_DOUBLE;
            } else if (!spans) {
                results[i] = cdfAtCount(k, cached_r, cached_p);
            } else if (cached_r == k + detail::ONE && cached_p == detail::HALF) {
                results[i] = detail::HALF;  // I_1/2(a, a), by symmetry (detail::beta_i)
            } else {
                shape_a[live] = cached_r;
                shape_b[live] = k + detail::ONE;
                index[live] = i;
                ++live;
            }
        }
        if (live == 0)
            continue;
        detail::vector_beta_p_shapes(std::span<const double>{shape_a.data(), live},
                                     std::span<const double>{shape_b.data(), live}, cached_p,
                                     std::span<double>{out.data(), live});
        for (std::size_t j = 0; j < live; ++j)
            results[index[j]] = out[j];
    }
}

//==============================================================================
// 19. PRIVATE COMPUTATIONAL METHODS
//==============================================================================

void NegativeBinomialDistribution::updateCacheUnsafe() const noexcept {
    logGammaR_ = detail::lgamma(r_);
    logP_ = std::log(p_);
    log1mP_ = (p_ < detail::ONE) ? std::log1p(-p_) : detail::NEGATIVE_INFINITY;
    cache_valid_ = true;
    cacheValidAtomic_.store(true, std::memory_order_release);
    atomicR_.store(r_, std::memory_order_release);
    atomicP_.store(p_, std::memory_order_release);
    atomicParamsValid_.store(true, std::memory_order_release);
}

//==============================================================================
// 20–24. PLACEHOLDERS
//==============================================================================

}  // namespace stats
