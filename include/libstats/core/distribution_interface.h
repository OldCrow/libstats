#pragma once

#include "libstats/common/distribution_base_common.h"
#include "libstats/core/distribution_cache.h"  // ThreadSafeCacheManager::readConsistent

#include <string_view>

namespace stats {

/**
 * @brief Pure interface for probability distributions
 *
 * This interface defines the core functionality that all statistical distributions
 * must implement. It focuses purely on the statistical interface without
 * implementation details like caching, memory management, or thread safety.
 *
 * @par Core Statistical Interface:
 * - Probability density/mass functions (PDF/PMF)
 * - Cumulative distribution function (CDF)
 * - Quantile function (inverse CDF)
 * - Statistical moments (mean, variance, skewness, kurtosis)
 * - Random number generation
 * - Parameter estimation and fitting
 * - Distribution metadata
 *
 * @par Batch (span) overloads — aliasing contract (#112)
 * Concrete distributions add three auto-dispatch batch overloads on top of this
 * interface: `getProbability`, `getLogProbability` and
 * `getCumulativeProbability`, each taking a `std::span<const double>` input and
 * a `std::span<double>` output. For all of them the two spans must have the
 * same size (enforced — a mismatch throws `std::invalid_argument`) and **must
 * not overlap** (a debug-mode assert in `detail::DispatchUtils`; nothing checks
 * it under NDEBUG). An in-place call such as
 * `dist.getCumulativeProbability(buf, buf)` is undefined: several kernels
 * re-read the input after writing the output, so it silently returns wrong
 * values. In-place safety at the `VectorOps` kernel layer does not extend here.
 */
class DistributionInterface {
   public:
    /**
     * @brief Virtual destructor for proper polymorphic cleanup
     */
    virtual ~DistributionInterface() = default;

    // =============================================================================
    // CORE PROBABILITY FUNCTIONS - Pure Virtual (Must Override)
    // =============================================================================

    /**
     * @brief Probability density/mass function evaluation
     * @param x Value at which to evaluate the distribution
     * @return Probability density (continuous) or mass (discrete) at x
     */
    virtual double getProbability(double x) const = 0;

    /**
     * @brief Log probability density/mass function evaluation
     * @param x Value at which to evaluate the log distribution
     * @return Log probability density/mass at x
     * @note Override for numerical stability when possible
     */
    virtual double getLogProbability(double x) const = 0;

    /**
     * @brief Cumulative distribution function evaluation
     * @param x Value at which to evaluate the CDF
     * @return P(X <= x)
     */
    virtual double getCumulativeProbability(double x) const = 0;

    /**
     * @brief Quantile function (inverse CDF)
     * @param p Probability value in [0,1]
     * @return x such that P(X <= x) = p; NaN when p is NaN (every distribution)
     * @throws std::invalid_argument if p not in [0,1]
     */
    virtual double getQuantile(double p) const = 0;

    // =============================================================================
    // STATISTICAL MOMENTS - Pure Virtual (Must Override)
    // =============================================================================

    /**
     * @brief Distribution mean (first moment)
     * @return Expected value E[X]
     * @note For every moment here: +∞ where it diverges upwards, NaN where it has no value
     *       (Cauchy; Student-t where both tails diverge). Skewness and kurtosis are NaN where
     *       the variance is infinite: they are ∞/∞ there.
     */
    virtual double getMean() const = 0;

    /**
     * @brief Distribution variance (second central moment)
     * @return Variance Var(X) = E[(X - μ)²]
     * @note Prefer variance over standard deviation as fundamental property
     */
    virtual double getVariance() const = 0;

    /**
     * @brief Distribution skewness (third standardized moment)
     * @return Skewness coefficient
     */
    virtual double getSkewness() const = 0;

    /**
     * @brief Distribution kurtosis (fourth standardized moment)
     * @return Excess kurtosis (kurtosis - 3)
     */
    virtual double getKurtosis() const = 0;

    // =============================================================================
    // RANDOM NUMBER GENERATION - Pure Virtual (Must Override)
    // =============================================================================

    /**
     * @brief Generate single random sample from distribution
     * @param rng Random number generator
     * @return Single random sample
     */
    virtual double sample(std::mt19937& rng) const = 0;

    /**
     * @brief Generate multiple random samples from distribution
     * @param rng Random number generator
     * @param n Number of samples to generate
     * @return Vector of random samples
     * @note This implementation calls sample(rng) n times. Most classes override it, and an
     *       override may draw from @p rng in another order: from the same generator state,
     *       sample(rng, n) need not equal n calls of sample(rng). The distribution of the values
     *       is the same, and either call repeats exactly for the same state.
     */
    virtual std::vector<double> sample(std::mt19937& rng, size_t n) const {
        std::vector<double> samples;
        samples.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            samples.push_back(sample(rng));
        }
        return samples;
    }

    // =============================================================================
    // PARAMETER ESTIMATION - Pure Virtual (Must Override)
    // =============================================================================

    /**
     * @brief Fit distribution parameters to data using Maximum Likelihood Estimation
     * @param data Vector of observations
     * @throws std::invalid_argument if data is empty or contains invalid values
     */
    virtual void fit(const std::vector<double>& data) = 0;

    /**
     * @brief Reset distribution to default parameter values
     */
    virtual void reset() noexcept = 0;

    // =============================================================================
    // DISTRIBUTION METADATA - Pure Virtual (Must Override)
    // =============================================================================

    /**
     * @brief Get number of parameters for this distribution
     * @return Number of free parameters
     * @note Used for AIC/BIC calculations
     */
    virtual int getNumParameters() const = 0;

    /**
     * @brief Get distribution name
     * @return Human-readable distribution name
     */
    virtual std::string_view getDistributionName() const noexcept = 0;

    /**
     * @brief Get string representation of distribution with current parameters
     * @return Formatted string description
     */
    virtual std::string toString() const = 0;

    // =============================================================================
    // DISTRIBUTION PROPERTIES - Pure Virtual (Must Override)
    // =============================================================================

    /**
     * @brief Check if distribution is discrete
     * @return true if discrete, false if continuous
     */
    virtual bool isDiscrete() const = 0;

    /**
     * @brief Get distribution support lower bound
     * @return Minimum possible value (or -infinity)
     */
    virtual double getSupportLowerBound() const = 0;

    /**
     * @brief Get distribution support upper bound
     * @return Maximum possible value (or +infinity)
     */
    virtual double getSupportUpperBound() const = 0;

    // =============================================================================
    // INFORMATION THEORY METRICS - Virtual (Override Optional)
    // =============================================================================

    /**
     * @brief Differential entropy (continuous) or entropy (discrete) of the distribution.
     * @return Entropy in nats; NaN if not analytically computable for this distribution.
     * @note Distributions that do not override this return NaN.
     */
    [[nodiscard]] virtual double getEntropy() const {
        return std::numeric_limits<double>::quiet_NaN();
    }

    /**
     * @brief Median of the distribution.
     * @return Median value; every libstats distribution overrides this.
     * @note Added to the interface so Laplace, Cauchy, and future distributions can expose
     *       a well-defined median even when the mean is undefined.
     *       Distributions that do not override this return NaN.
     */
    [[nodiscard]] virtual double getMedian() const {
        return std::numeric_limits<double>::quiet_NaN();
    }
};

// =============================================================================
// DERIVED STATISTICAL PROPERTIES (Helper Functions)
// =============================================================================

/**
 * @brief Calculate standard deviation from variance
 * @param distribution Distribution to query
 * @return Standard deviation σ = √Var(X)
 */
inline double getStandardDeviation(const DistributionInterface& distribution) {
    double var = distribution.getVariance();
    return var >= 0.0 ? std::sqrt(var) : std::numeric_limits<double>::quiet_NaN();
}

/**
 * @brief Calculate coefficient of variation
 * @param distribution Distribution to query
 * @return CV = σ/|μ| (if μ ≠ 0), +∞ at μ = 0
 *
 * getMean() and getVariance() are two calls, each locked on its own; a concurrent setter
 * between them gave a value of neither parameter state. For a library distribution (every
 * class here derives from ThreadSafeCacheManager) both come from one state, through
 * ThreadSafeCacheManager::readConsistent. Another DistributionInterface implementation is
 * read call by call, as before: its own synchronisation is outside this function's reach.
 * Never call this while holding the distribution's cache_mutex_.
 */
inline double getCoefficientOfVariation(const DistributionInterface& distribution) {
    const auto evaluate = [&distribution] {
        const double mean = distribution.getMean();
        return (mean != 0.0) ? getStandardDeviation(distribution) / std::abs(mean)
                             : std::numeric_limits<double>::infinity();
    };
    if (const auto* cache = dynamic_cast<const ThreadSafeCacheManager*>(&distribution))
        return cache->readConsistent(evaluate);
    return evaluate();
}

}  // namespace stats
