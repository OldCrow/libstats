#pragma once

// Common distribution includes (consolidates std library and core headers)
#include "libstats/common/distribution_common.h"

// Common platform headers for distributions (consolidates shared platform dependencies)

// Additional standard headers specific to Poisson
#include <array>  // For precomputed factorials

namespace stats {

/**
 * @brief Thread-safe Poisson Distribution for modeling count data and rare events.
 *
 * @details The Poisson distribution is a discrete probability distribution that models
 * the number of events occurring in a fixed interval of time or space, given that
 * these events occur with a known constant average rate and independently of the
 * time since the last event. It's the limiting case of the binomial distribution
 * when n → ∞ and p → 0 while np remains constant.
 *
 * @par Mathematical Definition:
 * - PMF: P(X = k) = (λ^k * e^(-λ)) / k! for k = 0, 1, 2, ..., 0 otherwise
 * - CDF: F(k) = Σ(i=0 to k) (λ^i * e^(-λ)) / i! = Q(k+1, λ) (regularized gamma function)
 * - Parameter: λ > 0 (rate parameter, mean number of events)
 * - Support: k ∈ {0, 1, 2, 3, ...} (non-negative integers)
 * - Non-integer arguments: the PMF and log-PMF round x to the nearest integer (halves away from
 *   zero) and give 0 (−∞) when that is negative: x in (−½, ½) is the count 0, so
 *   pmf(−1e-300) = pmf(0), and x ≤ −½ has mass 0. The CDF and survival floor x instead:
 *   F(x) = F(⌊x⌋), S(x) = S(⌊x⌋), so F(−1e-300) = 0 and S(−1e-300) = 1. At a non-integer x,
 *   pmf(x) is therefore not F(x) − F(x − 1).
 * - Mean: λ
 * - Variance: λ
 * - Mode: ⌊λ⌋ (floor of λ, or λ-1 if λ is integer)
 * - Median: ≈ λ + 1/3 - 0.02/λ (approximation for large λ)
 *
 * @par Key Properties:
 * - **Mean = Variance**: Unique property where E[X] = Var[X] = λ
 * - **Additive**: Sum of independent Poisson(λ₁) and Poisson(λ₂) is Poisson(λ₁ + λ₂)
 * - **Memoryless**: Inter-arrival times follow exponential distribution
 * - **Limiting Distribution**: Binomial(n,p) → Poisson(np) as n→∞, p→0
 * - **Conjugate Prior**: Gamma distribution is conjugate prior for λ
 * - **Overdispersion**: When variance > mean, suggests negative binomial may be better
 *
 * @par Thread Safety:
 * - All methods are fully thread-safe using reader-writer locks
 * - Concurrent reads are optimized with std::shared_mutex
 * - Cache invalidation uses atomic operations for lock-free fast paths
 * - Deadlock prevention via ordered lock acquisition with std::lock()
 *
 * @par Performance Features:
 * - Atomic cache validity flags for lock-free fast path access
 * - Extensive caching of computed values (λ, log(λ), e^(-λ), √λ, log(Γ(λ+1)))
 * - Optimized PMF computation with precomputed factorials and Stirling's approximation
 * - Fast parameter validation with IEEE 754 compliance
 * - Special algorithms for small λ, large λ, and integer λ cases
 *
 * @par Usage Examples:
 * @code
 * // Customer arrivals (average 3 per hour)
 * auto result = PoissonDistribution::create(3.0);
 * if (result.isOk()) {
 *     auto arrivals = std::move(result.unwrap());
 *
 *     // Network packet errors (average 0.1 per second)
 *     auto errorResult = PoissonDistribution::create(0.1);
 *     if (errorResult.isOk()) {
 *         auto errors = std::move(errorResult.unwrap());
 *
 *         // Fit to observed count data
 *         std::vector<double> counts = {2, 1, 4, 3, 2, 5, 1, 3, 2, 4};
 *         arrivals.fit(counts);
 *
 *         // Probability of exactly 5 arrivals
 *         double exactFive = arrivals.getProbability(5);
 *
 *         // Probability of 3 or fewer arrivals
 *         double atMostThree = arrivals.getCumulativeProbability(3);
 *
 *         // Generate random arrival count
 *         std::mt19937 rng(42);
 *         int count = static_cast<int>(arrivals.sample(rng));
 *     }
 * }
 * @endcode
 *
 * @par Applications:
 * - **Queuing Theory**: Customer arrivals, service requests
 * - **Reliability Engineering**: Equipment failures, defects
 * - **Telecommunications**: Call arrivals, packet errors
 * - **Biology**: Mutations, cell counts, bacterial colonies
 * - **Economics**: Rare market events, insurance claims
 * - **Physics**: Radioactive decay, particle detection
 * - **Web Analytics**: Page views, clicks, conversions
 * - **Quality Control**: Defects per unit, accidents per period
 *
 * @par Statistical Properties:
 * - Skewness: 1/√λ (right-skewed, approaches 0 as λ increases)
 * - Kurtosis: 1/λ (excess kurtosis, approaches 0 as λ increases)
 * - Entropy: λ(1 - log(λ)) + e^(-λ) * Σ(k=0 to ∞) (λ^k * log(k!)) / k!
 * - Moment generating function: e^(λ(e^t - 1))
 * - Characteristic function: e^(λ(e^(it) - 1))
 * - Probability generating function: e^(λ(z - 1))
 *
 * @par Computational Algorithms:
 * - **PMF / log-PMF**: `detail::poisson_log_pmf` at every λ, without the lgamma cancellation
 *   at large counts (#172); no normal approximation
 * - **CDF**: Regularized incomplete gamma function Q(k+1, λ); survival P(k+1, λ)
 * - **Quantile**: `detail::discrete_quantile_search` from a normal guess, unbounded (#170)
 * - **Sampling**: Knuth's algorithm for small λ, std::poisson_distribution for large λ
 *
 * @par Numerical Considerations:
 * - Robust handling of factorial overflow using log-space computation
 * - Efficient computation of e^(-λ) for large λ using series expansion
 * - Accurate CDF computation using continued fractions for gamma function
 * - Special handling for λ near machine epsilon and very large λ
 * - IEEE 754 compliant boundary handling for extreme values
 *
 * @par Implementation Details (C++20 Best Practices):
 * - Complex constructors/operators moved to .cpp for faster compilation
 * - Exception-safe design with RAII principles
 * - Optimized parameter validation with comprehensive error messages
 * - Lock-free fast paths using atomic operations
 * - Specialized algorithms for different λ ranges
 *
 * @author libstats Development Team
 * @version 2.0.0
 * @since 2.0.0
 */
class PoissonDistribution : public DistributionBase {
   public:
    // Dispatch metadata — replaces DistributionTraits<PoissonDistribution> (v2.0.0)
    static constexpr detail::DistributionType kDistributionType = detail::DistributionType::POISSON;

    /// PROTOTYPE: the cost row and path of a batch at these parameters.
    [[nodiscard]] detail::CostKey costKey(detail::OperationType op) const noexcept;
    static constexpr bool kIsDiscrete = true;

   public:
    //==========================================================================
    // 1. CONSTRUCTORS AND DESTRUCTOR
    //==========================================================================

    /**
     * @brief Constructs a Poisson distribution with given rate parameter.
     *
     * @param lambda Rate parameter λ (must be positive, default: 1.0)
     * @throws std::invalid_argument if lambda is invalid
     *
     * Implementation in .cpp: Complex validation and cache initialization logic
     */
    explicit PoissonDistribution(double lambda = detail::ONE);

    /**
     * @brief Thread-safe copy constructor
     *
     * Implementation in .cpp: Complex thread-safe copying with lock management,
     * parameter validation, and efficient cache value copying
     */
    PoissonDistribution(const PoissonDistribution& other);

    /**
     * @brief Copy assignment operator
     *
     * Implementation in .cpp: Complex thread-safe assignment with deadlock prevention,
     * atomic lock acquisition using std::lock, and parameter validation
     */
    PoissonDistribution& operator=(const PoissonDistribution& other);

    /**
     * @brief Move constructor (DEFENSIVE THREAD SAFETY)
     * Implementation in .cpp: Thread-safe move with locking for legacy compatibility
     *
     */
    PoissonDistribution(PoissonDistribution&& other) noexcept;

    /**
     * @brief Move assignment operator (DEFENSIVE THREAD SAFETY)
     * Implementation in .cpp: Thread-safe move with deadlock prevention
     *
     */
    PoissonDistribution& operator=(PoissonDistribution&& other) noexcept;

    /**
     * @brief Destructor - explicitly defaulted to satisfy Rule of Five
     * Implementation inline: Trivial destruction, kept for performance
     *
     * Note: C++20 Best Practice - Rule of Five uses complexity-based placement:
     * - Simple operations (destructor) stay inline for performance
     * - Complex operations (copy/move) moved to .cpp for maintainability
     */
    ~PoissonDistribution() override = default;

    //==========================================================================
    // 2. SAFE FACTORY METHODS (Exception-free construction)
    //==========================================================================

    /**
     * @brief Safely create a Poisson distribution without throwing exceptions
     *
     * This factory method provides exception-free construction.
     * See `error_handling.h` for the Result<T> design rationale.
     *
     * @param lambda Rate parameter λ (must be positive)
     * @return Result containing either a valid PoissonDistribution or error info
     *
     * @par Usage Example:
     * @code
     * auto result = PoissonDistribution::create(2.5);
     * if (result.isOk()) {
     *     auto distribution = std::move(result.unwrap());
     *     // Use distribution safely...
     * } else {
     *     std::cout << "Error: " << result.message() << std::endl;
     * }
     * @endcode
     */
    [[nodiscard]] static Result<PoissonDistribution> create(double lambda = detail::ONE) {
        auto validation = validatePoissonParameters(lambda);
        if (validation.isError()) {
            return Result<PoissonDistribution>::makeError(validation.errorCode(),
                                                          validation.message());
        }

        // Use private factory to bypass validation
        return Result<PoissonDistribution>::ok(createUnchecked(lambda));
    }

    //==========================================================================
    // 3. PARAMETER GETTERS AND SETTERS
    //==========================================================================

    /**
     * Gets the rate parameter λ.
     * Thread-safe: acquires shared lock to protect lambda_
     *
     * @return Current rate parameter value
     */
    [[nodiscard]] double getLambda() const noexcept {
        std::shared_lock<std::shared_mutex> lock(cache_mutex_);
        return lambda_;
    }

    /**
     * @brief Fast lock-free atomic getter for rate parameter λ
     *
     * Provides high-performance access to the rate parameter using atomic operations
     * for lock-free fast path. Falls back to locked getter if atomic parameters
     * are not valid (e.g., during parameter updates).
     *
     * @return Current rate parameter value
     *
     * @note This method is optimized for high-frequency access patterns where
     *       the distribution parameters are relatively stable. It uses atomic
     *       loads with acquire semantics for proper memory synchronization.
     *
     * @par Performance Characteristics:
     * - Lock-free fast path: ~2-5ns per call
     * - Fallback to locked path: ~50-100ns per call
     * - Thread-safe without blocking other readers
     *
     * @par Usage Example:
     * @code
     * // High-frequency parameter access in performance-critical loops
     * for (size_t i = 0; i < large_dataset.size(); ++i) {
     *     double lambda = dist.getLambdaAtomic();  // Lock-free access
     *     results[i] = compute_something(data[i], lambda);
     * }
     * @endcode
     */
    [[nodiscard]] double getLambdaAtomic() const noexcept;

    /**
     * Sets the rate parameter λ (exception-based API).
     *
     * @param lambda New rate parameter (must be positive)
     * @throws std::invalid_argument if lambda <= 0 or is not finite
     */
    void setLambda(double lambda);

    /**
     * @brief Sets the rate parameter (exception-based API).
     * Thread-safe: acquires unique lock for cache invalidation
     *
     * @param lambda New rate parameter λ (must be positive)
     * @throws std::invalid_argument if lambda is invalid
     */
    void setParameters(double lambda);

    /**
     * Gets the mean of the distribution.
     * For Poisson distribution, mean = λ
     * Uses direct parameter access for efficiency.
     *
     * @return Mean value (equals λ)
     */
    [[nodiscard]] double getMean() const override;

    /**
     * Gets the variance of the distribution.
     * For Poisson distribution, variance = λ
     * Uses direct parameter access for efficiency.
     *
     * @return Variance value (equals λ)
     */
    [[nodiscard]] double getVariance() const override;

    /**
     * @brief Gets the skewness of the distribution.
     * For Poisson distribution, skewness = 1/√λ
     * Uses cached value to eliminate square root computation.
     *
     * @return Skewness value (1/√λ)
     */
    [[nodiscard]] double getSkewness() const override;

    /**
     * @brief Gets the kurtosis of the distribution.
     * For Poisson distribution, excess kurtosis = 1/λ
     * Uses cached value to eliminate division.
     *
     * @return Excess kurtosis value (1/λ)
     */
    [[nodiscard]] double getKurtosis() const override;

    /**
     * @brief Gets the number of parameters for this distribution.
     * For Poisson distribution, there is 1 parameter: lambda (rate)
     * Inline for performance - no thread safety needed for constant
     *
     * @return Number of parameters (always 1)
     */
    [[nodiscard]] int getNumParameters() const noexcept override;

    /**
     * @brief Gets the distribution name.
     * Inline for performance - no thread safety needed for constant
     *
     * @return Distribution name
     */
    [[nodiscard]] std::string_view getDistributionName() const noexcept override {
        return "Poisson";
    }

    /**
     * @brief Checks if the distribution is discrete.
     * For Poisson distribution, it's discrete
     * Inline for performance - no thread safety needed for constant
     *
     * @return true (always discrete)
     */
    [[nodiscard]] bool isDiscrete() const noexcept override;

    /**
     * @brief Gets the lower bound of the distribution support.
     * For Poisson distribution, support is {0, 1, 2, ...}
     * Inline for performance - no thread safety needed for constant
     *
     * @return Lower bound (0)
     */
    [[nodiscard]] double getSupportLowerBound() const noexcept override;

    /**
     * @brief Gets the upper bound of the distribution support.
     * For Poisson distribution, support is {0, 1, 2, ...}
     * Inline for performance - no thread safety needed for constant
     *
     * @return Upper bound (+infinity)
     */
    [[nodiscard]] double getSupportUpperBound() const noexcept override;

    //==========================================================================
    // 4. RESULT-BASED SETTERS
    //==========================================================================

    /**
     * @brief Safely set the rate parameter λ without throwing exceptions (Result-based API).
     *
     * @param lambda New rate parameter (must be positive)
     * @return VoidResult indicating success or failure
     */
    [[nodiscard]] VoidResult trySetLambda(double lambda) noexcept;

    /**
     * @brief Safely try to set parameters without throwing exceptions
     *
     * @param lambda New rate parameter
     * @return VoidResult indicating success or failure
     *
     * Implementation in .cpp: Complex thread-safe parameter validation and atomic state management
     */
    [[nodiscard]] VoidResult trySetParameters(double lambda) noexcept;

    /**
     * @brief Check if current parameters are valid
     * @return VoidResult indicating validity
     */
    [[nodiscard]] VoidResult validateCurrentParameters() const noexcept;

    //==========================================================================
    // 5. CORE PROBABILITY METHODS
    //==========================================================================

    /**
     * Computes the probability mass function for the Poisson distribution.
     *
     * For Poisson distribution: P(X = k) = (λ^k * e^(-λ)) / k! for k = 0, 1, 2, ...
     * Uses different algorithms based on λ size for optimal performance and accuracy.
     *
     * @param x The value at which to evaluate the PMF, rounded to the nearest integer first
     * @return Probability mass at that count; 0 where it is negative (x ≤ −½), and for ±∞
     */
    [[nodiscard]] double getProbability(double x) const override;

    /**
     * Computes the logarithm of the probability mass function for numerical stability.
     *
     * For Poisson distribution: log(P(X = k)) = k*log(λ) - λ - log(k!) for k = 0, 1, 2, ...
     * Uses log-space computation to avoid overflow for large k or λ.
     *
     * @param x The value at which to evaluate the log-PMF, rounded to the nearest integer first
     * @return Natural logarithm of the probability mass, or -∞ where the count is negative
     */
    [[nodiscard]] double getLogProbability(double x) const override;

    /**
     * Evaluates the CDF at x using the regularized incomplete gamma function.
     *
     * For Poisson distribution: F(k) = Q(k+1, λ) where Q is the regularized gamma function
     * Uses efficient algorithms for different λ ranges.
     *
     * @param x The value at which to evaluate the CDF, floored to a count (0 for x < 0)
     * @return Cumulative probability P(X ≤ x)
     */
    [[nodiscard]] double getCumulativeProbability(double x) const override;

    /**
     * @brief Survival S(x) = P(X > x) = P(k+1, λ), the regularized lower incomplete gamma,
     *        formed as the complement itself (AR A11): relative precision deep in the upper
     *        tail, where 1 − getCumulativeProbability(x) cancels. x maps to a count as in
     *        getCumulativeProbability.
     */
    [[nodiscard]] double getSurvival(double x) const override;

    /**
     * @brief Computes the quantile function (inverse CDF)
     *
     * For p ≤ ½ the smallest k with getCumulativeProbability(k) ≥ p; for p > ½ the smallest k
     * with getSurvival(k) ≤ 1 − p, decided on the survival side because 1 − p is exact there
     * and F(k) near 1 is not. Bracketing search from a normal-approximation guess.
     * Q(0) = 0; Q(1) = +∞, the smallest k with S(k) = 0 on the unbounded support. The search
     * range ends at INT_MAX, past every quantile the λ ≤ 1e6 limit allows.
     *
     * @param p Probability value in [0,1]
     * @return the smallest count k with P(X ≤ k) ≥ p, under the rule above
     * @throws std::invalid_argument if p not in [0,1]
     */
    [[nodiscard]] double getQuantile(double p) const override;

    /**
     * @brief Generate single random sample from distribution
     *
     * Uses Knuth's algorithm for small λ, acceptance-rejection for large λ
     *
     * @param rng Random number generator
     * @return Single random sample (integer value as double)
     */
    [[nodiscard]] double sample(std::mt19937& rng) const override;

    /**
     * @brief Generate multiple random samples from distribution
     * Optimized batch sampling using appropriate algorithm for λ size
     *
     * @param rng Random number generator
     * @param n Number of samples to generate
     * @return Vector of random samples (integer values as doubles)
     */
    [[nodiscard]] std::vector<double> sample(std::mt19937& rng, size_t n) const override;

    //==========================================================================
    // 6. DISTRIBUTION MANAGEMENT
    //==========================================================================

    /**
     * Fits the distribution parameters to the given data using maximum likelihood estimation.
     * For Poisson distribution, MLE gives λ = sample_mean.
     *
     * @param values Vector of observed count data (should be non-negative integers)
     * @throws std::invalid_argument if values is empty or contains negative values
     */
    void fit(const std::vector<double>& values) override;

    /**
     * @brief Parallel batch fitting for multiple datasets
     * Efficiently fits Poisson distribution parameters to multiple independent datasets in parallel
     *
     * @param datasets Vector of datasets, each representing independent observations
     * @param results Vector to store fitted PoissonDistribution objects
     * @throws std::invalid_argument if datasets is empty or results size doesn't match
     */
    static void parallelBatchFit(const std::vector<std::vector<double>>& datasets,
                                 std::vector<PoissonDistribution>& results);

    /**
     * Resets the distribution to default parameters (λ = 1.0).
     * This corresponds to a standard Poisson distribution.
     */
    void reset() noexcept override;

    /**
     * Returns a string representation of the distribution.
     *
     * @return String describing the distribution parameters
     */
    std::string toString() const override;

    //==========================================================================
    // 7. ADVANCED STATISTICAL METHODS
    //==========================================================================

    /**
     * @brief Compute confidence interval for rate parameter λ
     *
     * Uses exact method based on the relationship between Poisson and Chi-square distributions.
     * For observed count data, constructs confidence interval for the underlying rate parameter.
     *
     * @param data Vector of observed count data
     * @param confidence_level Confidence level (e.g., 0.95 for 95% CI)
     * @return Pair of (lower_bound, upper_bound) for λ
     * @throws std::invalid_argument if confidence_level not in (0,1) or data empty
     */

    /**
     * @brief Overdispersion test for Poisson vs Negative Binomial
     *
     * Tests whether the data exhibits overdispersion (variance > mean),
     * suggesting a Negative Binomial model might be more appropriate.
     *
     * @param data Vector of observed count data
     * @param significance_level Significance level for test (default: 0.05)
     * @return Tuple of (test_statistic, p_value, is_overdispersed)
     */

    /**
     * @brief Test for excess zeros in count data
     *
     * Tests whether the data contains more zeros than expected under
     * a Poisson model, suggesting zero-inflated models might be needed.
     *
     * @param data Vector of observed count data
     * @param significance_level Significance level for test (default: 0.05)
     * @return Tuple of (test_statistic, p_value, has_excess_zeros)
     */
    // excessZerosTest, rateStabilityTest, chiSquareGoodnessOfFit moved to
    // stats::analysis::poisson (include/libstats/stats/analysis/poisson_analysis.h) in v2.0.0.

    //==========================================================================
    // 8. GOODNESS-OF-FIT TESTS
    //==========================================================================

    /**
     * @brief Comprehensive Poisson goodness-of-fit test
     *
     * Performs multiple tests to assess whether data follows a Poisson distribution:
     * - Mean-variance equality test
     * - Chi-square goodness-of-fit test
     * - Index of dispersion test
     *
     * @param data Vector of observed count data
     * @param significance_level Significance level for tests (default: 0.05)
     * @return Tuple of (combined_statistic, combined_p_value, follows_poisson)
     */

    //==========================================================================
    // 9. CROSS-VALIDATION METHODS
    //==========================================================================

    /**
     * @brief Generate multiple random integer samples efficiently
     *
     * Optimized for multiple samples with reduced RNG overhead
     *
     * @param rng Random number generator
     * @param count Number of samples to generate
     * @return Vector of random integer samples
     */
    [[nodiscard]] std::vector<int> sampleIntegers(std::mt19937& rng, std::size_t count) const;

    /**
     * @brief Compute probability of exactly k events
     *
     * Convenience method for integer values without rounding
     *
     * @param k Non-negative integer count
     * @return P(X = k)
     */
    [[nodiscard]] double getProbabilityExact(int k) const;

    /**
     * @brief Compute log probability of exactly k events
     *
     * Convenience method for integer values without rounding
     *
     * @param k Non-negative integer count
     * @return log(P(X = k))
     */
    [[nodiscard]] double getLogProbabilityExact(int k) const noexcept;

    /**
     * @brief Compute cumulative probability up to k events
     *
     * Convenience method for integer values
     *
     * @param k Non-negative integer count
     * @return P(X ≤ k)
     */
    [[nodiscard]] double getCumulativeProbabilityExact(int k) const;

    /**
     * @brief Check if the distribution is suitable for normal approximation
     *
     * Returns true if λ is large enough (typically λ > 10) for normal approximation
     *
     * @return true if normal approximation is accurate
     */
    [[nodiscard]] bool canUseNormalApproximation() const noexcept;

    /**
     * Gets the median of the distribution.
     * For Poisson distribution, median ≈ λ + 1/3 - 0.02/λ (approximate formula)
     * Uses cached value for efficiency.
     *
     * @return Median value (approximate)
     */
    [[nodiscard]] double getMedian() const override;

    /**
     * Gets the mode of the distribution.
     * For Poisson distribution, mode = ⌊λ⌋ (floor of λ)
     *
     * @return Mode value
     */
    [[nodiscard]] double getMode() const;

    /**
     * @brief Shannon entropy of the distribution in nats.
     *
     * For small λ (≤ 100): computed exactly via PMF summation truncated
     * when P(k) < 1e-15. For large λ: asymptotic Stirling-based formula
     * H ≈ ½ log(2πeλ) − 1/(12λ).
     *
     * @return Entropy in nats
     */
    [[nodiscard]] double getEntropy() const override;

    //==========================================================================
    // 13. SMART AUTO-DISPATCH BATCH OPERATIONS
    //==========================================================================
    // For all three overloads below: values and results must have the same
    // size (a mismatch throws std::invalid_argument) and must not overlap (#112).
    // An in-place call silently returns wrong values; overlap is caught only by
    // a debug-mode assert in detail::DispatchUtils. Full contract in
    // core/distribution_interface.h.

    /**
     * @brief Smart auto-dispatch batch probability calculation
     *
     * This method automatically selects the optimal execution strategy based on:
     * - Batch size and system capabilities
     * - Available CPU features (SIMD support)
     * - Threading overhead characteristics
     *
     * Users should prefer this method over manual strategy selection.
     *
     * @param values Input values to evaluate
     * @param results Output array for probability densities
     * @param hint Optional performance hints for advanced users
     */
    void getProbability(std::span<const double> values, std::span<double> results,
                        const detail::PerformanceHint& hint = {}) const;

    /**
     * @brief Smart auto-dispatch batch log probability calculation
     *
     * Automatically selects optimal execution strategy for log probability computation.
     *
     * @param values Input values to evaluate
     * @param results Output array for log probability densities
     * @param hint Optional performance hints for advanced users
     */
    void getLogProbability(std::span<const double> values, std::span<double> results,
                           const detail::PerformanceHint& hint = {}) const;

    /**
     * @brief Smart auto-dispatch batch cumulative probability calculation
     *
     * Automatically selects optimal execution strategy for CDF computation.
     *
     * @param values Input values to evaluate
     * @param results Output array for cumulative probabilities
     * @param hint Optional performance hints for advanced users
     */
    void getCumulativeProbability(std::span<const double> values, std::span<double> results,
                                  const detail::PerformanceHint& hint = {}) const;

    //==========================================================================
    // 15. COMPARISON OPERATORS
    //==========================================================================

    /**
     * Equality comparison operator with thread-safe locking
     * @param other Other distribution to compare with
     * @return true if parameters are equal within tolerance
     */
    bool operator==(const PoissonDistribution& other) const;

    /**
     * Inequality comparison operator with thread-safe locking
     * @param other Other distribution to compare with
     * @return true if parameters are not equal
     */
    bool operator!=(const PoissonDistribution& other) const;

    //==========================================================================
    // 16. FRIEND FUNCTION STREAM OPERATORS
    //==========================================================================

    /**
     * @brief Stream input operator
     * @param is Input stream
     * @param dist Distribution to input
     * @return Reference to the input stream
     */
    friend std::istream& operator>>(std::istream& is, stats::PoissonDistribution& dist);

    /**
     * @brief Stream output operator
     * @param os Output stream
     * @param dist Distribution to output
     * @return Reference to the output stream
     */
    friend std::ostream& operator<<(std::ostream& os, const stats::PoissonDistribution& dist);

   private:
    //==========================================================================
    // 17. PRIVATE FACTORY METHODS
    //==========================================================================

    /**
     * @brief Create a distribution without parameter validation (for internal use)
     * @param lambda Rate parameter (assumed valid)
     * @return PoissonDistribution with the given parameter
     */
    static PoissonDistribution createUnchecked(double lambda) noexcept;

    /**
     * @brief Private constructor that bypasses validation (for internal use)
     * @param lambda Rate parameter (assumed valid)
     * @param bypassValidation Internal flag to skip validation
     */
    PoissonDistribution(double lambda, bool bypassValidation) noexcept;

    //==========================================================================
    // 18. PRIVATE BATCH IMPLEMENTATION METHODS
    //==========================================================================

    /** @brief Internal implementation for batch PMF calculation */
    void getProbabilityBatchUnsafeImpl(const double* values, double* results, std::size_t count,
                                       double lambda, double log_lambda,
                                       double exp_neg_lambda) const noexcept;

    /** @brief Internal implementation for batch log PMF calculation */
    void getLogProbabilityBatchUnsafeImpl(const double* values, double* results, std::size_t count,
                                          double lambda, double log_lambda) const noexcept;

    /** @brief Internal implementation for batch CDF calculation */
    void getCumulativeProbabilityBatchUnsafeImpl(const double* values, double* results,
                                                 std::size_t count, double lambda) const noexcept;

    //==========================================================================
    // 19. PRIVATE COMPUTATIONAL METHODS
    //==========================================================================

    // The helpers below take λ (and e^{−λ}) from the caller's cache snapshot, never the members,
    // so one call cannot mix two parameter states under a concurrent setLambda.

    /** @brief Compute PMF for small λ using direct method */
    [[nodiscard]] static double computePMFSmall(int k, double lambda,
                                                double exp_neg_lambda) noexcept;

    /** @brief Compute PMF for large λ in log space */
    [[nodiscard]] static double computePMFLarge(int k, double lambda) noexcept;

    /** @brief Compute log PMF for any λ using log-space arithmetic */
    [[nodiscard]] static double computeLogPMF(int k, double lambda) noexcept;

    /** @brief Compute CDF using regularized incomplete gamma function */
    [[nodiscard]] static double computeCDF(int k, double lambda) noexcept;

    /** @brief Survival P(X > k) = P(k+1, λ), the complement formed directly */
    [[nodiscard]] static double computeSurvival(int k, double lambda) noexcept;

    /** @brief Fast factorial computation with caching */
    [[nodiscard]] static double factorial(int n) noexcept;

    /** @brief Fast log factorial computation using Stirling's approximation */
    [[nodiscard]] static double logFactorial(int n) noexcept;

    /**
     * Updates cached values when parameters change - assumes mutex is already held
     */
    void updateCacheUnsafe() const noexcept override;

    /**
     * Validates parameters for the Poisson distribution
     * @param lambda Rate parameter (must be positive and finite)
     * @throws std::invalid_argument if parameters are invalid
     */
    static void validateParameters(double lambda);

    //==========================================================================
    // 20. PRIVATE UTILITY METHODS
    //==========================================================================

    /** @brief Nearest integer to x (PMF, log-PMF), or −1 when that is not a valid count */
    static int roundToNonNegativeInt(double x) noexcept;

    /** @brief Largest count ≤ x (CDF and survival: F is a right-continuous step function) */
    static int floorToNonNegativeInt(double x) noexcept;

    /** @brief Check if rounded value is a valid count (non-negative integer) */
    static bool isValidCount(double x) noexcept;

    //==========================================================================
    // 21. DISTRIBUTION PARAMETERS
    //==========================================================================

    /** @brief Rate parameter λ (mean number of events) - must be positive */
    double lambda_{detail::ONE};

    /** @brief C++20 atomic copy of parameter for lock-free access */
    mutable std::atomic<double> atomicLambda_{detail::ONE};
    mutable std::atomic<bool> atomicParamsValid_{false};

    //==========================================================================
    // 22. PERFORMANCE CACHE
    //==========================================================================

    /** @brief Cached value of log(λ) for efficiency in PMF calculations */
    mutable double logLambda_{detail::ZERO_DOUBLE};

    /** @brief Cached value of e^(-λ) for efficiency in PMF calculations */
    mutable double expNegLambda_{detail::E_INV};

    /** @brief Cached value of √λ for efficiency in normal approximation */
    mutable double sqrtLambda_{detail::ONE};

    /** @brief Cached value of log(Γ(λ+1)) for Stirling's approximation */
    mutable double logGammaLambdaPlus1_{detail::ZERO_DOUBLE};

    /** @brief Cached value of 1/λ for efficiency in various calculations */
    mutable double invLambda_{detail::ONE};

    //==========================================================================
    // 23. OPTIMIZATION FLAGS
    //==========================================================================

    /** @brief True if λ is small (< 10) for direct computation algorithm */
    mutable bool isSmallLambda_{true};

    /** @brief True if λ is large (> 100) for normal approximation */
    mutable bool isLargeLambda_{false};

    /** @brief True if λ is very large (> 1000) for asymptotic approximations */
    mutable bool isVeryLargeLambda_{false};

    /** @brief True if λ is an integer for optimization */
    mutable bool isIntegerLambda_{true};

    /** @brief True if λ is very small (< 0.1) for series expansion */
    mutable bool isTinyLambda_{false};

    //==========================================================================
    // 24. SPECIALIZED CACHES (if needed)
    //==========================================================================

    /** @brief Pre-computed factorials for small integers (0! to 20!) */
    static constexpr std::array<double, 21> FACTORIAL_CACHE = {
        1.0,                   // 0!
        1.0,                   // 1!
        2.0,                   // 2!
        6.0,                   // 3!
        24.0,                  // 4!
        120.0,                 // 5!
        720.0,                 // 6!
        5040.0,                // 7!
        40320.0,               // 8!
        362880.0,              // 9!
        3628800.0,             // 10!
        39916800.0,            // 11!
        479001600.0,           // 12!
        6227020800.0,          // 13!
        87178291200.0,         // 14!
        1307674368000.0,       // 15!
        20922789888000.0,      // 16!
        355687428096000.0,     // 17!
        6402373705728000.0,    // 18!
        121645100408832000.0,  // 19!
        2432902008176640000.0  // 20!
    };
};

}  // namespace stats
