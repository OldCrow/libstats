#pragma once

#include "libstats/common/distribution_common.h"

namespace stats {

/**
 * @brief Thread-safe Weibull Distribution for reliability analysis and survival modelling.
 *
 * @details Parameterised by shape k > 0 and scale λ > 0. The distribution is used
 * throughout reliability engineering, materials science, and survival analysis.
 * When k = 1 it reduces to Exponential(rate = 1/λ).
 *
 * @par Mathematical Definition:
 * - PDF:    f(x; k, λ) = (k/λ)·(x/λ)^(k−1)·exp(−(x/λ)^k)  for x ≥ 0
 * - LogPDF: log(k/λ) + (k−1)·log(x/λ) − (x/λ)^k
 *           = logNormConst_ + (k−1)·log(x/λ) − exp(k·log(x/λ))
 * - CDF:    1 − exp(−(x/λ)^k)  for x ≥ 0
 * - Quantile: λ·(−log(1−p))^(1/k)
 * - Parameters: k > 0 (shape), λ > 0 (scale)
 * - Support:  x ∈ [0, ∞)
 *
 * @par Moments:
 * - Mean:     λ·Γ(1 + 1/k)
 * - Variance: λ²·[Γ(1 + 2/k) − Γ(1 + 1/k)²]
 * - Mode:     λ·((k−1)/k)^(1/k) for k > 1;  0 for k ≤ 1
 * - Median:   λ·(ln 2)^(1/k)
 *
 * @par Special Cases:
 * - k = 1: Exponential distribution with rate 1/λ
 * - k = 2: Rayleigh distribution with σ = λ/√2
 * - k < 1: Decreasing failure rate (infant mortality)
 * - k > 1: Increasing failure rate (wear-out)
 *
 * @par Batch SIMD:
 * LogPDF takes log(x/λ) into a temp buffer, then exp(k·log(x/λ)), then the sum. PDF appends
 * vector_exp. The CDF is −expm1(−exp(k·log(x/λ))), with no temp buffer. log(x/λ) is never formed
 * as log x − log λ, which loses the digits that k multiplies. The steps are listed in weibull.cpp.
 * Expected speedup: LogPDF ~8–14×, CDF ~6–10×.
 *
 * @par MLE:
 * Newton–Raphson on the Weibull profile score for k (always converges:
 * derivative g'(k) = Var_k[log x] + 1/k² > 0). Initial estimate from
 * method-of-moments using coefficient-of-variation approximation.
 * After convergence: λ̂ = (Σxᵢ^k/n)^(1/k).
 *
 * @par Applications:
 * - Reliability engineering: component lifetime modelling
 * - Wind energy: wind speed distribution
 * - Materials science: tensile strength, fracture mechanics
 * - Hydrology: flood frequency analysis
 * - Finance: extreme event modelling
 *
 * @author libstats Development Team
 * @version 2.0.0
 * @since 2.0.0
 */
class WeibullDistribution : public DistributionBase {
   public:
    // Dispatch metadata — replaces DistributionTraits<WeibullDistribution> (v2.0.0)
    static constexpr DistributionType kDistributionType = DistributionType::WEIBULL;
    static constexpr bool kIsDiscrete = false;

   public:
    //==========================================================================
    // 1. CONSTRUCTORS AND DESTRUCTOR
    //==========================================================================

    /**
     * @brief Construct a Weibull distribution.
     * @param shape Shape parameter k (must be positive, default 1)
     * @param scale Scale parameter λ (must be positive, default 1)
     * @throws std::invalid_argument if either parameter is not strictly positive or non-finite
     *
     * Default (1, 1) is the standard Exponential(rate=1) distribution.
     * Implementation in .cpp.
     */
    explicit WeibullDistribution(double shape = detail::ONE, double scale = detail::ONE);

    /** @brief Thread-safe copy constructor. Implementation in .cpp. */
    WeibullDistribution(const WeibullDistribution& other);

    /** @brief Copy assignment operator. Implementation in .cpp. */
    WeibullDistribution& operator=(const WeibullDistribution& other);

    /** @brief Move constructor. Implementation in .cpp. */
    WeibullDistribution(WeibullDistribution&& other) noexcept;

    /** @brief Move assignment operator. Implementation in .cpp. */
    WeibullDistribution& operator=(WeibullDistribution&& other) noexcept;

    /** @brief Destructor — defaulted. */
    ~WeibullDistribution() override = default;

    //==========================================================================
    // 2. SAFE FACTORY METHODS (Exception-free construction)
    //==========================================================================

    /**
     * @brief Safely create a Weibull distribution without throwing exceptions.
     * @param shape Shape parameter k (must be positive)
     * @param scale Scale parameter λ (must be positive)
     * @return Result containing a valid WeibullDistribution or error info
     */
    [[nodiscard]] static Result<WeibullDistribution> create(double shape = detail::ONE,
                                                            double scale = detail::ONE) {
        auto validation = validateWeibullParameters(shape, scale);
        if (validation.isError()) {
            return Result<WeibullDistribution>::makeError(validation.errorCode(),
                                                          validation.message());
        }
        return Result<WeibullDistribution>::ok(createUnchecked(shape, scale));
    }

    //==========================================================================
    // 3. PARAMETER GETTERS AND SETTERS
    //==========================================================================

    /** @brief Get shape parameter k. */
    [[nodiscard]] double getShape() const noexcept {
        std::shared_lock<std::shared_mutex> lock(cache_mutex_);
        return shape_;
    }

    /** @brief Get scale parameter λ. */
    [[nodiscard]] double getScale() const noexcept {
        std::shared_lock<std::shared_mutex> lock(cache_mutex_);
        return scale_;
    }

    /**
     * @brief Set shape parameter k.
     * @throws std::invalid_argument if shape <= 0
     */
    void setShape(double shape);

    /**
     * @brief Set scale parameter λ.
     * @throws std::invalid_argument if scale <= 0
     */
    void setScale(double scale);

    /**
     * @brief Set both parameters simultaneously.
     * @throws std::invalid_argument if either is not strictly positive or non-finite
     */
    void setParameters(double shape, double scale);

    /** @brief Mean = λ·Γ(1 + 1/k). */
    [[nodiscard]] double getMean() const override;

    /** @brief Variance = λ²·[Γ(1 + 2/k) − Γ(1 + 1/k)²]. */
    [[nodiscard]] double getVariance() const override;

    /** @brief Skewness (complex gamma expression, computed on demand). */
    [[nodiscard]] double getSkewness() const override;

    /** @brief Excess kurtosis (complex gamma expression, computed on demand). */
    [[nodiscard]] double getKurtosis() const override;

    /** @brief Number of parameters (always 2). */
    [[nodiscard]] int getNumParameters() const noexcept override { return 2; }

    /** @brief Distribution name. */
    [[nodiscard]] std::string_view getDistributionName() const noexcept override {
        return "Weibull";
    }

    /** @brief Weibull is continuous. */
    [[nodiscard]] bool isDiscrete() const noexcept override { return false; }

    /** @brief Support lower bound: 0. */
    [[nodiscard]] double getSupportLowerBound() const noexcept override {
        return detail::ZERO_DOUBLE;
    }

    /** @brief Support upper bound: +∞. */
    [[nodiscard]] double getSupportUpperBound() const noexcept override {
        return std::numeric_limits<double>::infinity();
    }

    //==========================================================================
    // 4. RESULT-BASED SETTERS
    //==========================================================================

    [[nodiscard]] VoidResult trySetShape(double shape) noexcept;
    [[nodiscard]] VoidResult trySetScale(double scale) noexcept;
    [[nodiscard]] VoidResult trySetParameters(double shape, double scale) noexcept;
    [[nodiscard]] VoidResult validateCurrentParameters() const noexcept;

    //==========================================================================
    // 5. CORE PROBABILITY METHODS
    //==========================================================================

    /**
     * @brief PDF at x: exp(LogPDF(x)) for x > 0; handled at x = 0 by shape;
     *        0 for x < 0.
     */
    [[nodiscard]] double getProbability(double x) const override;

    /**
     * @brief Log-PDF at x: log(k) − k·log(λ) + (k−1)·log(x) − (x/λ)^k.
     * Returns −∞ for x < 0; special case at x = 0 depends on shape.
     */
    [[nodiscard]] double getLogProbability(double x) const override;

    /**
     * @brief CDF: 1 − exp(−(x/λ)^k) for x ≥ 0; 0 for x < 0.
     */
    [[nodiscard]] double getCumulativeProbability(double x) const override;

    /**
     * @brief Survival S(x) = 1 − F(x), formed as the complement itself (AR A11), so it keeps full
     * relative precision in the upper tail, where 1 − F(x) cancels to 0, and getHazard stays
     * finite inside the support.
     */
    [[nodiscard]] double getSurvival(double x) const override;

    /**
     * @brief Quantile: λ·(−log(1−p))^(1/k).
     * @throws std::invalid_argument if p not in [0, 1)
     */
    [[nodiscard]] double getQuantile(double p) const override;

    /**
     * @brief Generate one random sample via std::weibull_distribution<double>(k, λ).
     */
    [[nodiscard]] double sample(std::mt19937& rng) const override;

    /** @brief Generate n random samples. */
    [[nodiscard]] std::vector<double> sample(std::mt19937& rng, size_t n) const override;

    //==========================================================================
    // 6. DISTRIBUTION MANAGEMENT
    //==========================================================================

    /**
     * @brief Fit shape and scale by MLE.
     *
     * Uses a method-of-moments initial estimate then refines with
     * Newton–Raphson on the Weibull profile score equation:
     *   g(k) = E_k[log x] − 1/k − s̄ = 0
     * where E_k[·] weights by xᵢ^k. Derivative g'(k) = Var_k[log x] + 1/k²
     * is always positive, guaranteeing convergence.
     * After k converges: λ̂ = (Σxᵢ^k / n)^(1/k).
     *
     * @param values Observed data (must all be strictly positive)
     * @throws std::invalid_argument if values is empty or contains non-positive values
     */
    void fit(const std::vector<double>& values) override;

    /**
     * @brief Parallel batch fitting for multiple independent datasets.
     */
    static void parallelBatchFit(const std::vector<std::vector<double>>& datasets,
                                 std::vector<WeibullDistribution>& results);

    /** @brief Reset to default (shape = 1, scale = 1 — standard Exponential). */
    void reset() noexcept override;

    /** @brief String representation. */
    std::string toString() const override;

    //==========================================================================
    // 12. DISTRIBUTION-SPECIFIC UTILITY METHODS
    //==========================================================================

    /** @brief Mode = λ·((k−1)/k)^(1/k) for k > 1; 0 for k ≤ 1. */
    [[nodiscard]] double getMode() const;

    /** @brief Median = λ·(ln 2)^(1/k). */
    [[nodiscard]] double getMedian() const override;

    /** @brief Entropy = γ·(1 − 1/k) + log(λ/k) + 1 (γ = Euler-Mascheroni). */
    [[nodiscard]] double getEntropy() const override;

    /**
     * @brief True if k = 1 within tolerance (reduces to Exponential(rate = 1/λ)).
     */
    [[nodiscard]] bool isExponential() const noexcept {
        std::shared_lock<std::shared_mutex> lock(cache_mutex_);
        return isExponential_;
    }

    //==========================================================================
    // 13. SMART AUTO-DISPATCH BATCH OPERATIONS
    //==========================================================================
    // For all three overloads below: values and results must have the same
    // size (a mismatch throws std::invalid_argument) and must not overlap (#112).
    // An in-place call silently returns wrong values; overlap is caught only by
    // a debug-mode assert in detail::DispatchUtils. Full contract in
    // core/distribution_interface.h.

    void getProbability(std::span<const double> values, std::span<double> results,
                        const PerformanceHint& hint = {}) const;

    void getLogProbability(std::span<const double> values, std::span<double> results,
                           const PerformanceHint& hint = {}) const;

    void getCumulativeProbability(std::span<const double> values, std::span<double> results,
                                  const PerformanceHint& hint = {}) const;

    //==========================================================================
    // 15. COMPARISON OPERATORS
    //==========================================================================

    bool operator==(const WeibullDistribution& other) const;
    bool operator!=(const WeibullDistribution& other) const;

    //==========================================================================
    // 16. FRIEND FUNCTION STREAM OPERATORS
    //==========================================================================

    friend std::istream& operator>>(std::istream& is, stats::WeibullDistribution&);
    friend std::ostream& operator<<(std::ostream& os, const stats::WeibullDistribution&);

   private:
    //==========================================================================
    // 17. PRIVATE FACTORY METHODS
    //==========================================================================

    static WeibullDistribution createUnchecked(double shape, double scale) noexcept;
    WeibullDistribution(double shape, double scale, bool /*bypassValidation*/) noexcept;

    //==========================================================================
    // 18. PRIVATE BATCH IMPLEMENTATION METHODS
    //==========================================================================

    /**
     * @brief SIMD LogPDF and PDF pipelines; the steps are listed in weibull.cpp.
     *
     * x < 0 gives −∞ (LogPDF) or 0 (PDF); x = 0 gives the limit by shape.
     */
    void getProbabilityBatchUnsafeImpl(const double* values, double* results, std::size_t count,
                                       double cached_shape, double cached_scale,
                                       double cached_shape_minus1,
                                       double cached_log_norm_const) const noexcept;

    void getLogProbabilityBatchUnsafeImpl(const double* values, double* results, std::size_t count,
                                          double cached_shape, double cached_scale,
                                          double cached_shape_minus1,
                                          double cached_log_norm_const) const noexcept;

    /**
     * @brief SIMD CDF pipeline; the steps are listed in weibull.cpp. x ≤ 0 gives 0.
     */
    void getCumulativeProbabilityBatchUnsafeImpl(const double* values, double* results,
                                                 std::size_t count, double cached_scale,
                                                 double cached_shape) const noexcept;

    //==========================================================================
    // 19. PRIVATE COMPUTATIONAL METHODS
    //==========================================================================

    void updateCacheUnsafe() const noexcept override;

    static void validateParameters(double shape, double scale) {
        if (std::isnan(shape) || std::isinf(shape) || shape <= detail::ZERO_DOUBLE) {
            throw std::invalid_argument("Shape (k) must be a positive finite number");
        }
        if (std::isnan(scale) || std::isinf(scale) || scale <= detail::ZERO_DOUBLE) {
            throw std::invalid_argument("Scale (λ) must be a positive finite number");
        }
    }

    //==========================================================================
    // 20. PRIVATE UTILITY METHODS
    //==========================================================================

    // Note: No private utility methods required for this distribution.
    // Section maintained for template compliance.

    //==========================================================================
    // 21. DISTRIBUTION PARAMETERS
    //==========================================================================

    /** @brief Shape parameter k — must be positive. */
    double shape_{detail::ONE};

    /** @brief Scale parameter λ — must be positive. */
    double scale_{detail::ONE};

    //==========================================================================
    // 22. PERFORMANCE CACHE
    //==========================================================================

    /** @brief log(k) — component of logNormConst_ and entropy. */
    mutable double logShape_{detail::ZERO_DOUBLE};

    /** @brief log(λ) — component of logNormConst_, entropy and the moments. */
    mutable double logScale_{detail::ZERO_DOUBLE};

    /** @brief k − 1 — used in the LogPDF SIMD pipeline (step 6). */
    mutable double shapeMinus1_{detail::ZERO_DOUBLE};

    /** @brief log(k/λ) — additive normalisation in LogPDF. */
    mutable double logNormConst_{detail::ZERO_DOUBLE};

    /** @brief Cached mean = λ·Γ(1 + 1/k). */
    mutable double mean_{detail::ONE};

    /** @brief Cached variance = λ²·[Γ(1 + 2/k) − Γ(1 + 1/k)²]. */
    mutable double variance_{detail::ONE};

    //==========================================================================
    // 23. OPTIMIZATION FLAGS
    //==========================================================================

    /** @brief True if k = 1 within tolerance (Exponential(rate = 1/λ)). */
    mutable bool isExponential_{true};

    //==========================================================================
    // 24. SPECIALIZED CACHES
    //==========================================================================

    // Note: Weibull uses standard caching only.
    // Section maintained for template compliance.
};

}  // namespace stats
