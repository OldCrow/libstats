#pragma once

#include "libstats/common/distribution_common.h"

namespace stats {

/**
 * @brief Thread-safe Binomial Distribution for modelling success counts.
 *
 * @details Models the number of successes k in n independent Bernoulli trials
 * each with success probability p.
 *
 * @par Mathematical Definition:
 * - PMF:    P(X = k) = C(n,k)·p^k·(1−p)^(n−k)  for k ∈ {0,…,n}
 * - LogPMF: log C(n,k) + k·log(p) + (n−k)·log(1−p), evaluated by detail::binomial_log_pmf
 *   without the n·log n cancellation of the lgamma form (#172)
 * - CDF:    I_{1−p}(n−k, k+1)  via the regularized incomplete beta (existing detail::beta_i)
 * - Quantile: smallest k ∈ {0,…,n} such that CDF(k) ≥ p (S(k) ≤ 1 − p for p > ½); Q(1) is the
 *   support's upper end, n (0 at p = 0)
 * - Parameters: n > 0 (integer trials), p ∈ [0,1] (success probability)
 * - Support: k ∈ {0, 1, …, n} ({0} at p = 0, {n} at p = 1)
 *
 * @par Non-integer arguments:
 * The PMF and log-PMF round x to the nearest integer (halves away from zero) and give 0 (−∞) when
 * that is outside {0,…,n}: x in (−½, ½) is the count 0, so pmf(−1e-300) = pmf(0), and x ≤ −½
 * has mass 0. The CDF and survival floor x instead: F(x) = F(⌊x⌋), S(x) = S(⌊x⌋), so
 * F(−1e-300) = 0 and S(−1e-300) = 1. At a non-integer x, pmf(x) is therefore not
 * F(x) − F(x − 1).
 *
 * @par Moments:
 * - Mean:     n·p
 * - Variance: n·p·(1−p)
 * - Mode:     floor((n+1)·p) or floor((n+1)·p)−1 when (n+1)·p is integer
 * - Skewness: (1−2p)/√(n·p·(1−p))
 * - Excess kurtosis: (1−6p(1−p))/(n·p·(1−p))
 *
 * @par Batch operations:
 * The VECTORIZED path uses a scalar loop — lgamma(k+1) and lgamma(n−k+1) are
 * not in VectorOps.  The value over per-element calls is: logNFact_ = lgamma(n+1),
 * logP_, and log1mP_ are cached loop-invariants, avoiding repeated log and lgamma
 * computations.  The PARALLEL strategy provides genuine multi-core throughput.
 *
 * @par MLE:
 * Given fixed n: p̂ = k̄/n (one-pass, closed-form).
 * When n is unknown, two paths are tried in order:
 * 1. Method of moments: n̂ = round(k̄² / (k̄ − s²)) when the data appears underdispersed
 *    (sample variance < sample mean).
 * 2. Fallback: n̂ = max(round(kᵢ)) — the smallest n consistent with all observations.
 *    **Warning:** this fallback estimator is biased downward and can be severely
 *    inaccurate for large n with limited data; treat it as a lower bound only.
 *
 * @author libstats Development Team
 * @version 2.0.0
 * @since 2.0.0
 */
class BinomialDistribution : public DistributionBase {
   public:
    // Dispatch metadata — replaces DistributionTraits<BinomialDistribution> (v2.0.0)
    static constexpr detail::DistributionType kDistributionType =
        detail::DistributionType::BINOMIAL;

    /// PROTOTYPE: the cost row and path of a batch at these parameters.
    [[nodiscard]] detail::CostKey costKey(detail::OperationType op) const noexcept;
    static constexpr bool kIsDiscrete = true;

   public:
    //==========================================================================
    // 1. CONSTRUCTORS AND DESTRUCTOR
    //==========================================================================

    /**
     * @brief Construct a Binomial distribution.
     * @param n Number of trials (positive integer, default 10)
     * @param p Success probability (in [0,1], default 0.5)
     * @throws std::invalid_argument if n ≤ 0 or p not in [0,1]
     */
    explicit BinomialDistribution(int n = 10, double p = detail::HALF);

    /** @brief Thread-safe copy constructor. */
    BinomialDistribution(const BinomialDistribution& other);

    /** @brief Copy assignment operator. */
    BinomialDistribution& operator=(const BinomialDistribution& other);

    /** @brief Move constructor. */
    BinomialDistribution(BinomialDistribution&& other) noexcept;

    /** @brief Move assignment operator. */
    BinomialDistribution& operator=(BinomialDistribution&& other) noexcept;

    /** @brief Destructor — defaulted. */
    ~BinomialDistribution() override = default;

    //==========================================================================
    // 2. SAFE FACTORY METHODS (Exception-free construction)
    //==========================================================================

    [[nodiscard]] static Result<BinomialDistribution> create(int n = 10, double p = detail::HALF) {
        auto v = validateBinomialParameters(n, p);
        if (v.isError())
            return Result<BinomialDistribution>::makeError(v.errorCode(), v.message());
        return Result<BinomialDistribution>::ok(createUnchecked(n, p));
    }

    //==========================================================================
    // 3. PARAMETER GETTERS AND SETTERS
    //==========================================================================

    /** @brief Get number of trials n. */
    [[nodiscard]] int getN() const noexcept {
        std::shared_lock<std::shared_mutex> lock(cache_mutex_);
        return n_;
    }

    /** @brief Get success probability p. */
    [[nodiscard]] double getP() const noexcept {
        std::shared_lock<std::shared_mutex> lock(cache_mutex_);
        return p_;
    }

    /** @brief Lock-free atomic getter for n. */
    [[nodiscard]] int getNAtomic() const noexcept;

    /** @brief Lock-free atomic getter for p. */
    [[nodiscard]] double getPAtomic() const noexcept;

    /**
     * @brief Set number of trials n.
     * @throws std::invalid_argument if n ≤ 0
     */
    void setN(int n);

    /**
     * @brief Set success probability p.
     * @throws std::invalid_argument if p not in [0,1]
     */
    void setP(double p);

    /**
     * @brief Set both parameters simultaneously.
     */
    void setParameters(int n, double p);

    /** @brief Mean = n·p. */
    [[nodiscard]] double getMean() const override;

    /** @brief Variance = n·p·(1−p). */
    [[nodiscard]] double getVariance() const override;

    /** @brief Skewness = (1−2p)/√(n·p·(1−p)). */
    [[nodiscard]] double getSkewness() const override;

    /** @brief Excess kurtosis = (1−6p(1−p))/(n·p·(1−p)). */
    [[nodiscard]] double getKurtosis() const override;

    /** @brief Number of parameters (always 2). */
    [[nodiscard]] int getNumParameters() const noexcept override { return 2; }

    /** @brief Distribution name. */
    [[nodiscard]] std::string_view getDistributionName() const noexcept override {
        return "Binomial";
    }

    /** @brief Binomial is discrete. */
    [[nodiscard]] bool isDiscrete() const noexcept override { return true; }

    /** @brief Support lower bound: 0. */
    [[nodiscard]] double getSupportLowerBound() const noexcept override {
        return detail::ZERO_DOUBLE;
    }

    /** @brief Support upper bound: n. */
    [[nodiscard]] double getSupportUpperBound() const noexcept override {
        std::shared_lock<std::shared_mutex> lock(cache_mutex_);
        return static_cast<double>(n_);
    }

    //==========================================================================
    // 4. RESULT-BASED SETTERS
    //==========================================================================

    [[nodiscard]] VoidResult trySetN(int n) noexcept;
    [[nodiscard]] VoidResult trySetP(double p) noexcept;
    [[nodiscard]] VoidResult trySetParameters(int n, double p) noexcept;
    [[nodiscard]] VoidResult validateCurrentParameters() const noexcept;

    //==========================================================================
    // 5. CORE PROBABILITY METHODS
    //==========================================================================

    /**
     * @brief PMF at x rounded to the nearest integer k: C(n,k)·p^k·(1−p)^(n−k).
     * Returns 0 where k is outside {0,…,n}, and for ±∞ (see "Non-integer arguments" above).
     */
    [[nodiscard]] double getProbability(double x) const override;

    /**
     * @brief Log-PMF at x rounded to the nearest integer, as getProbability.
     * Returns −∞ where that is outside {0,…,n}, and for ±∞.
     */
    [[nodiscard]] double getLogProbability(double x) const override;

    /**
     * @brief CDF via regularized incomplete beta I_{1−p}(n−k, k+1).
     * O(1) computation using existing detail::beta_i.
     */
    [[nodiscard]] double getCumulativeProbability(double x) const override;

    /**
     * @brief Survival S(x) = P(X > x) = I_p(k+1, n−k), k = ⌊x⌋, formed as the complement itself
     *        (AR A11): relative precision deep in the upper tail, where 1 − CDF cancels.
     */
    [[nodiscard]] double getSurvival(double x) const override;

    /**
     * @brief Smallest k ∈ {0,…,n} such that CDF(k) ≥ p, decided as: for p ≤ ½ the smallest k
     *        with getCumulativeProbability(k) ≥ p; for p > ½ the smallest k with
     *        getSurvival(k) ≤ 1 − p (1 − p is exact there; F(k) near 1 is not).
     *
     * Q(0) = 0. Q(1) is the smallest k with S(k) = 0, the support's upper end: n, or 0 when the
     * success probability is 0.
     * @throws std::invalid_argument if p not in [0,1]
     */
    [[nodiscard]] double getQuantile(double p) const override;

    /** @brief Sample via std::binomial_distribution<int>(n, p). */
    [[nodiscard]] double sample(std::mt19937& rng) const override;

    /** @brief Generate n random samples. */
    [[nodiscard]] std::vector<double> sample(std::mt19937& rng, size_t n) const override;

    //==========================================================================
    // 6. DISTRIBUTION MANAGEMENT
    //==========================================================================

    /**
     * @brief Fit n and p by MLE.
     *
     * p is always estimated as k̄/n̂ (exact MLE for p given n).
     * n is estimated by method of moments when the data is underdispersed
     * (sample variance < sample mean), otherwise falls back to max(round(xᵢ)).
     *
     * @warning The max(obs) fallback for n is biased downward and should be
     *          treated as a lower bound, not a reliable point estimate.
     *
     * @param values Non-negative integer observations
     * @throws std::invalid_argument if values is empty, or holds a non-finite, negative or
     *         beyond-int-range observation
     */
    void fit(const std::vector<double>& values) override;

    /** @brief Parallel batch fitting. */
    static void parallelBatchFit(const std::vector<std::vector<double>>& datasets,
                                 std::vector<BinomialDistribution>& results);

    /** @brief Reset to default (n=10, p=0.5). */
    void reset() noexcept override;

    /** @brief String representation. */
    std::string toString() const override;

    //==========================================================================
    // 12. DISTRIBUTION-SPECIFIC UTILITY METHODS
    //==========================================================================

    /** @brief Mode = floor((n+1)·p) — with tie-breaking for exact integers. */
    [[nodiscard]] double getMode() const;

    /**
     * @brief Entropy in nats.
     *
     * Uses exact PMF summation for n ≤ 1000; falls back to the Stirling
     * approximation ½ log(2πe·n·p·(1−p)) for larger n.
     * All paths use std::log (nats), not std::log2 (bits).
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

    void getProbability(std::span<const double> values, std::span<double> results,
                        const detail::PerformanceHint& hint = {}) const;

    void getLogProbability(std::span<const double> values, std::span<double> results,
                           const detail::PerformanceHint& hint = {}) const;

    void getCumulativeProbability(std::span<const double> values, std::span<double> results,
                                  const detail::PerformanceHint& hint = {}) const;

    //==========================================================================
    // 15. COMPARISON OPERATORS
    //==========================================================================

    bool operator==(const BinomialDistribution& other) const;
    bool operator!=(const BinomialDistribution& other) const;

    //==========================================================================
    // 16. FRIEND FUNCTION STREAM OPERATORS
    //==========================================================================

    friend std::istream& operator>>(std::istream& is, stats::BinomialDistribution&);
    friend std::ostream& operator<<(std::ostream& os, const stats::BinomialDistribution&);

   private:
    //==========================================================================
    // 17. PRIVATE FACTORY METHODS
    //==========================================================================

    static BinomialDistribution createUnchecked(int n, double p) noexcept;
    BinomialDistribution(int n, double p, bool /*bypassValidation*/) noexcept;

    //==========================================================================
    // 18. PRIVATE BATCH IMPLEMENTATION METHODS
    //==========================================================================

    /**
     * @brief Scalar-loop batch PMF / LogPMF.
     *
     * The VECTORIZED path uses a scalar loop because lgamma(k+1) and
     * lgamma(n−k+1) are not in VectorOps.  Cached loop-invariants:
     *   logNFact_ = lgamma(n+1)  — avoids recomputing lgamma(n+1) per element
     *   logP_  = log(p)          — avoids recomputing log per element
     *   log1mP_ = log(1−p)       — avoids recomputing log(1−p) per element
     *
     * When a vector_lgamma primitive is added to VectorOps, the hot path
     * becomes fully SIMD-accelerated (like the Gaussian erf path).
     * Until then, PARALLEL is the recommended strategy for large batches.
     */
    void getLogProbabilityBatchImpl(const double* values, double* results, std::size_t count,
                                    int cached_n, double cached_p, double cached_logP,
                                    double cached_log1mP) const noexcept;

    void getProbabilityBatchImpl(const double* values, double* results, std::size_t count,
                                 int cached_n, double cached_p, double cached_logP,
                                 double cached_log1mP) const noexcept;

    void getCumulativeProbabilityBatchImpl(const double* values, double* results, std::size_t count,
                                           int cached_n, double cached_p) const noexcept;

    //==========================================================================
    // 19. PRIVATE COMPUTATIONAL METHODS
    //==========================================================================

    void updateCacheUnsafe() const noexcept override;

    static void validateParameters(int n, double p) {
        if (n <= 0)
            throw std::invalid_argument("Number of trials n must be a positive integer");
        if (std::isnan(p) || std::isinf(p) || p < detail::ZERO_DOUBLE || p > detail::ONE)
            throw std::invalid_argument("Success probability p must be in [0, 1]");
    }

    //==========================================================================
    // 20–21. DISTRIBUTION PARAMETERS
    //==========================================================================

    /** @brief Number of trials n — must be positive. */
    int n_{10};

    /** @brief Success probability p — must be in [0, 1]. */
    double p_{detail::HALF};

    /** @brief Atomic copies for lock-free access. */
    mutable std::atomic<int> atomicN_{10};
    mutable std::atomic<double> atomicP_{detail::HALF};
    mutable std::atomic<bool> atomicParamsValid_{false};

    //==========================================================================
    // 22. PERFORMANCE CACHE
    //==========================================================================

    /** @brief lgamma(n+1) — the dominant loop-invariant in LogPMF. */
    mutable double logNFact_{detail::ZERO_DOUBLE};

    /** @brief log(p) — avoids per-element log computation. */
    mutable double logP_{detail::ZERO_DOUBLE};

    /** @brief log(1−p) — avoids per-element log computation. */
    mutable double log1mP_{detail::ZERO_DOUBLE};

    //==========================================================================
    // 23. OPTIMIZATION FLAGS
    //==========================================================================

    //==========================================================================
    // 24. SPECIALIZED CACHES
    //==========================================================================

    // Note: Binomial uses standard caching only.
    // Section maintained for template compliance.
};

}  // namespace stats
