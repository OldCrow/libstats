#pragma once

// Standard library includes
#include <cmath>       // for std::floor, std::log
#include <cstddef>     // for size_t
#include <functional>  // for std::function
#include <limits>      // for std::numeric_limits
#include <vector>      // for std::vector

// Include the common base and split components
#include "distribution_interface.h"
#include "distribution_validation.h"
#include "libstats/common/distribution_base_common.h"

// Platform components
#include "distribution_cache.h"  // Needed for ThreadSafeCacheManager
#include "libstats/platform/platform_constants.h"
#include "libstats/platform/simd_policy.h"

namespace stats {

/**
 * @brief Base class for probability distributions with comprehensive functionality
 *
 * This class provides a complete implementation foundation for statistical distributions,
 * combining the core distribution interface with advanced features like:
 * - Thread-safe caching with performance monitoring
 * - Memory-optimized operations and SIMD batch processing
 * - Comprehensive validation and diagnostics
 * - Numerical utilities and special mathematical functions
 *
 * The class inherits from multiple specialized interfaces to provide a clean
 * separation of concerns while maintaining full backwards compatibility.
 *
 * @note Thread safety: all const methods (getProbability, getLogProbability,
 * getCumulativeProbability, getMean, etc.) are safe to call concurrently from
 * multiple threads. Setters (setMean, setStdDev, fit, etc.) may be called
 * concurrently with const methods; the internal shared_mutex ensures that
 * cache recomputation and parameter reads are mutually consistent.
 *
 * Copy and move assignment lock both objects (std::lock order), so they may run
 * concurrently with const methods on either, as setters may (#184). A concurrent
 * reader of a move's source sees its old or its moved-from state, never a mix;
 * which one is unspecified, so the caller must still not use the source
 * concurrently with a move. Move construction does not lock the source. This follows the same
 * convention as @c std::vector and other STL containers: the source is left in a valid but
 * unspecified state and must not be accessed concurrently during or after the move.
 *
 * @par Usage Example:
 * @code
 * class NormalDistribution : public DistributionBase {
 * public:
 *     // Implement pure virtual methods from DistributionInterface
 *     double getProbability(double x) const override;
 *     double getCumulativeProbability(double x) const override;
 *     // ... other required methods
 *
 * protected:
 *     void updateCacheUnsafe() const override {
 *         // Update cached statistical properties
 *         cached_mean_ = computeMean();
 *         cached_variance_ = computeVariance();
 *         // Mark cache as valid (handled by base class)
 *     }
 * };
 * @endcode
 */
class DistributionBase : public DistributionInterface, public ThreadSafeCacheManager {
   public:
    // =============================================================================
    // RULE OF FIVE - Modern C++20 Implementation
    // =============================================================================

    /**
     * @brief Default constructor with system initialization
     */
    DistributionBase();

    /**
     * @brief Virtual destructor for proper polymorphic cleanup
     */
    virtual ~DistributionBase() = default;

    /**
     * @brief Copy constructor with thread-safe cache handling
     */
    DistributionBase(const DistributionBase& other);

    /**
     * @brief Move constructor with thread-safe state transfer
     */
    DistributionBase(DistributionBase&& other) noexcept;

    /**
     * @brief Copy assignment operator with thread-safe implementation
     */
    DistributionBase& operator=(const DistributionBase& other);

    /**
     * @brief Move assignment operator with thread-safe implementation
     */
    DistributionBase& operator=(DistributionBase&& other) noexcept;

    // =============================================================================
    // CORE PROBABILITY INTERFACE - Must be implemented by derived classes
    // =============================================================================
    // Note: Pure virtual methods from DistributionInterface must be implemented

    /**
     * @brief Log probability density/mass function evaluation (default implementation)
     * @param x Value at which to evaluate the log distribution
     * @return Log probability density/mass at x
     * @note Override for numerical stability when possible
     */
    double getLogProbability(double x) const override {
        // propagate NaN rather than collapsing it to -inf via log(0)
        if (std::isnan(x)) [[unlikely]]
            return std::numeric_limits<double>::quiet_NaN();
        double prob = getProbability(x);
        return prob > 0.0 ? std::log(prob) : -std::numeric_limits<double>::infinity();
    }

    // =============================================================================
    // ENHANCED FUNCTIONALITY - Built on top of core interface
    // =============================================================================

    // Multi-sample method implementation inherited from DistributionInterface

    /**
     * @brief Check if SIMD batch operations should be used for given size
     * @param vector_size Size of the input vector
     * @return True if SIMD operations would be beneficial
     */
    static bool shouldUseSIMDBatch(size_t vector_size) noexcept {
        return arch::simd::SIMDPolicy::shouldUseSIMD(vector_size);
    }

    // =============================================================================
    // SURVIVAL ANALYSIS - Virtual (Override Optional)
    // =============================================================================

    /**
     * @brief Survival function S(x) = 1 - F(x).
     *
     * Probability that the random variable exceeds x. Naturally interpreted
     * as a reliability / survival probability for Weibull, Exponential, Pareto
     * and other positive-support distributions.
     *
     * The default forms 1 - F(x), which cancels to 0 in the upper tail where
     * S(x) is still representable. Every distribution in the library overrides
     * it with the complement formed directly (AR A11); Poisson, Binomial,
     * NegativeBinomial, Geometric and Bernoulli also decide their quantiles'
     * p > ½ on it. The default remains for user-derived classes. Virtual since v2.5.0: an ABI
     * change for code built against an earlier v2.x header that derives from DistributionBase.
     *
     * @param x Evaluation point.
     * @return S(x) in [0, 1].
     */
    [[nodiscard]] virtual double getSurvival(double x) const {
        return 1.0 - getCumulativeProbability(x);
    }

    /**
     * @brief Hazard function h(x) = f(x) / S(x).
     *
     * Instantaneous failure rate (or hazard rate) at x. Returns +inf when
     * the survival function is zero (x past the support upper bound).
     *
     * For a discrete distribution both factors are evaluated at floor(x): the
     * pmf rounds x to nearest and S floors it, so h(x) = pmf(k) / S(k) with
     * k = floor(x), a step function constant on [k, k + 1). NaN propagates.
     *
     * f and S see one parameter state under a concurrent setter
     * (readConsistent): each is a separate locking call.
     *
     * @param x Evaluation point.
     * @return h(x) ≥ 0, or +inf if S(x) = 0.
     */
    [[nodiscard]] double getHazard(double x) const {
        const double at = isDiscrete() ? std::floor(x) : x;
        return readConsistent([this, at] {
            const double s = getSurvival(at);
            if (s <= 0.0)
                return std::numeric_limits<double>::infinity();
            return getProbability(at) / s;
        });
    }

    // getEntropy() promoted to DistributionInterface in v2.0.0 (Step 3A).
    // DistributionBase inherits the NaN default from DistributionInterface;
    // distributions that compute entropy override it directly.

    // =============================================================================
    // DISTRIBUTION COMPARISON - Virtual (Override Optional)
    // =============================================================================

    /**
     * @brief True when `other` is the same distribution with nearly the same parameters.
     *
     * `tolerance` is relative to each parameter. Locations and bounds are measured by the
     * distribution's scale instead (σ for a Gaussian mean, b − a for a uniform bound), and the von
     * Mises direction around the circle. `operator==` compares exactly.
     *
     * The parameters are read from toString(). A class of your own whose toString() is not
     * `Name(key=value, ...)` is equal only when the texts are.
     *
     * @param other Distribution to compare
     * @param tolerance Largest relative difference; 0 accepts only equal parameters
     */
    virtual bool isApproximatelyEqual(const DistributionInterface& other,
                                      double tolerance = 1e-10) const;

    // =============================================================================
    // VALIDATION AND DIAGNOSTICS - Virtual (Override Optional)
    // =============================================================================

    /**
     * @brief Validate distribution fit against data (comprehensive implementation)
     * @param data Vector of observations to validate against
     * @return Validation results with test statistics and p-values
     * @note Performs Kolmogorov-Smirnov and Anderson-Darling tests
     */
    virtual ValidationResult validate(const std::vector<double>& data) const;

    /**
     * @brief Fit distribution with comprehensive diagnostics (comprehensive implementation)
     * @param data Vector of observations
     * @return Detailed fitting results and validation
     * @note Performs fitting with AIC/BIC calculation, residual analysis, and validation
     */
    virtual FitResults fitWithDiagnostics(const std::vector<double>& data);

   protected:
    // =============================================================================
    // NUMERICAL UTILITIES - Protected Static Methods
    // =============================================================================
    // numericalIntegration(), newtonRaphsonQuantile() and their private helpers
    // (adaptiveSimpsonIntegration, betaI_continued_fraction) have been removed
    // in v2.0.0 (Step 3B). No derived class called them through the protected
    // interface. Use detail::adaptive_simpson() and detail::newton_raphson()
    // from math_utils.h directly in distribution subclasses.

    /**
     * @brief Validate data for fitting
     * @param data Data to validate
     * @throws std::invalid_argument if data is invalid
     */
    static void validateFittingData(const std::vector<double>& data);

    /**
     * @brief Calculate empirical CDF from data
     * @param data Sorted data vector
     * @return Vector of empirical CDF values
     */
    static std::vector<double> calculateEmpiricalCDF(const std::vector<double>& data);

    // Special mathematical functions (erf, lgamma, gammaP/Q, betaI) that were
    // formerly duplicated here as protected wrappers have been removed in
    // v2.0.0 (AQ-5). Call stats::detail:: functions from math_utils.h directly.
};

}  // namespace stats
