#pragma once

/**
 * @file stats/analysis/goodness_of_fit.h
 * @brief Generic goodness-of-fit tests for any libstats distribution.
 *
 * Three tests, each constrained by distribution category:
 *   - kolmogorovSmirnovTest    — ContinuousDistribution only (MC-12)
 *   - andersonDarlingTest      — ContinuousDistribution only (MC-12)
 *   - chiSquaredGoodnessOfFit  — DiscreteDistribution only  (5E, v2.0.0)
 *   - likelihoodRatioTest      — AnyDistribution
 *
 * Extracted in v2.0.0. Migration:
 *   GaussianDistribution::kolmogorovSmirnovTest(data, dist, alpha)
 *   → stats::analysis::kolmogorovSmirnovTest(data, dist, alpha)
 *
 *   DiscreteDistribution::chiSquaredGoodnessOfFitTest(data, dist, alpha)
 *   → stats::analysis::chiSquaredGoodnessOfFit(data, dist, alpha)
 */

#include "libstats/core/distribution_concepts.h"
#include "libstats/core/math_utils.h"  // detail::calculate_ks_statistic, calculate_ad_statistic
#include "libstats/core/statistical_constants.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace stats::detail {

/// P(D_n >= statistic) for the two-sided Kolmogorov-Smirnov statistic. A NaN gives a NaN.
[[nodiscard]] double kolmogorovPValue(double statistic, double n) noexcept;

/// P(A^2 >= statistic) for the limiting law of the Anderson-Darling statistic. A NaN gives a NaN.
[[nodiscard]] double andersonDarlingPValue(double statistic) noexcept;

struct ChiSquaredCells {
    double statistic;  ///< infinite if an observation is impossible, NaN if one is NaN
    int cells;
};

/// Pearson's statistic over cells that cover the whole support, each with an expected count of 5 or
/// more. Observations are rounded to integers.
[[nodiscard]] ChiSquaredCells chiSquaredCells(const std::vector<double>& data,
                                              const DistributionBase& dist);

/// Upper tail of the chi-squared law.
[[nodiscard]] double chiSquaredPValue(double statistic, int degreesOfFreedom) noexcept;

}  // namespace stats::detail

namespace stats::analysis {

// ---------------------------------------------------------------------------
// Kolmogorov-Smirnov test
// ---------------------------------------------------------------------------

/**
 * @brief Kolmogorov-Smirnov goodness-of-fit test.
 *
 * @tparam D Continuous distribution satisfying stats::concepts::ContinuousDistribution.
 *           Applying this test to a discrete distribution is a compile-time error.
 * @param data  Observed data vector (unsorted; sorted internally).
 * @param dist  Distribution to test against.
 * @param alpha Significance level (default 0.05).
 * @return {ks_statistic, p_value, reject_null}
 *
 * p-values up to about 0.11 are twice the exact one-sided tail. Larger ones are the limiting
 * Kolmogorov law at (√n + 0.12 + 0.11/√n)·D (Stephens 1970), within 0.02 of the exact value.
 */
template <concepts::ContinuousDistribution D>
[[nodiscard]] std::tuple<double, double, bool> kolmogorovSmirnovTest(
    const std::vector<double>& data, const D& dist, double alpha = 0.05) {
    if (data.empty())
        throw std::invalid_argument("Data vector cannot be empty");
    if (alpha <= 0.0 || alpha >= 1.0)
        throw std::invalid_argument("Alpha must be in (0, 1)");

    // D inherits DistributionBase; implicit upcast to const DistributionBase&
    const double ks_stat = detail::calculate_ks_statistic(data, dist);

    const double p_value = detail::kolmogorovPValue(ks_stat, static_cast<double>(data.size()));

    return {ks_stat, p_value, p_value < alpha};
}

// ---------------------------------------------------------------------------
// Anderson-Darling test
// ---------------------------------------------------------------------------

/**
 * @brief Anderson-Darling goodness-of-fit test.
 *
 * @tparam D Continuous distribution satisfying stats::concepts::ContinuousDistribution.
 *           Applying this test to a discrete distribution is a compile-time error.
 * @param data  Observed data vector.
 * @param dist  Distribution to test against.
 * @param alpha Significance level (default 0.05).
 * @return {ad_statistic, p_value, reject_null}
 *
 * The p-value is that of the limiting law (Anderson and Darling 1952), for a distribution given
 * in advance. At n = 1 the test rejects 6 % at the 5 % level, from n = 5 on 5 %.
 * With parameters estimated from the same data the p-values are too large.
 */
template <concepts::ContinuousDistribution D>
[[nodiscard]] std::tuple<double, double, bool> andersonDarlingTest(const std::vector<double>& data,
                                                                   const D& dist,
                                                                   double alpha = 0.05) {
    if (data.empty())
        throw std::invalid_argument("Data vector cannot be empty");
    if (alpha <= 0.0 || alpha >= 1.0)
        throw std::invalid_argument("Alpha must be in (0, 1)");

    const double ad_stat = detail::calculate_ad_statistic(data, dist);

    const double p_value = detail::andersonDarlingPValue(ad_stat);

    return {ad_stat, p_value, p_value < alpha};
}

// ---------------------------------------------------------------------------
// Likelihood ratio test
// ---------------------------------------------------------------------------

/**
 * @brief Likelihood ratio test comparing two nested models.
 *
 * Tests H₀: restricted model is adequate against H₁: unrestricted model.
 * The statistic −2(ℓ_r − ℓ_u) is asymptotically χ²(df) where df = Δparameters.
 *
 * @tparam D Any distribution satisfying stats::concepts::AnyDistribution.
 * @param data               Observed data vector.
 * @param restricted         Restricted (null) model.
 * @param unrestricted       Unrestricted (alternative) model.
 * @param alpha              Significance level (default 0.05).
 * @param df                 Degrees of freedom (number of constraints; df > 0).
 *                           Must be specified explicitly (MC-11):
 *                           - Nested models: df = k_unrestricted − k_restricted.
 *                           - Same distribution, different parameters: df = number
 *                             of fixed parameters tested (e.g. 1 for a single mean).
 *                           A zero or negative value causes an exception.
 * @return {lr_statistic, p_value, reject_null}
 *
 * **Migration note (v2.0.0, MC-11):** `df` is now an explicit required parameter.
 * Previous versions silently inferred df, which was ambiguous when both models
 * had the same number of parameters. Callers must supply df.
 */
template <concepts::AnyDistribution D>
[[nodiscard]] std::tuple<double, double, bool> likelihoodRatioTest(const std::vector<double>& data,
                                                                   const D& restricted,
                                                                   const D& unrestricted, int df,
                                                                   double alpha = 0.05) {
    if (data.empty())
        throw std::invalid_argument("Data vector cannot be empty");
    if (alpha <= 0.0 || alpha >= 1.0)
        throw std::invalid_argument("Alpha must be in (0, 1)");
    if (df <= 0)
        throw std::invalid_argument(
            "Degrees of freedom must be positive. "
            "Supply df = k_unrestricted - k_restricted for nested models, or the "
            "number of tested constraints for same-distribution comparisons.");

    double ll_r = 0.0, ll_u = 0.0;
    for (double x : data) {
        ll_r += restricted.getLogProbability(x);
        ll_u += unrestricted.getLogProbability(x);
    }

    const double lr_stat = 2.0 * (ll_u - ll_r);
    // ANA-4: lr_stat <= 0 is a valid result — the restricted model fits at least as
    // well as the unrestricted model (models are equivalent). Return p = 1, no
    // rejection rather than throwing. Callers testing for strict improvement should
    // check lr_stat > 0 themselves.
    if (lr_stat <= 0.0)
        return {0.0, 1.0, false};

    // The upper tail itself: 1 - F cancels to 0 for p below about 1e-16.
    const double p_value = detail::gamma_q(0.5 * df, 0.5 * lr_stat);
    return {lr_stat, p_value, p_value < alpha};
}

// ---------------------------------------------------------------------------
// Chi-squared goodness-of-fit test (discrete distributions only)
// ---------------------------------------------------------------------------

/**
 * @brief Pearson chi-squared goodness-of-fit test for discrete distributions.
 *
 * @tparam D Discrete distribution satisfying stats::concepts::DiscreteDistribution.
 *           Applying this test to a continuous distribution is a compile-time error.
 * @param data             Observed data (values rounded to nearest integer).
 * @param dist             Fitted discrete distribution.
 * @param alpha            Significance level (default 0.05).
 * @param estimated_params Number of parameters estimated from @p data (default 0).
 *                         Pass `dist.getNumParameters()` when the distribution was
 *                         fitted to the same data being tested; omitting this makes
 *                         the test too liberal (df is over-counted).
 * @return {chi2_statistic, p_value, reject_null}
 *
 * The cells cover the whole support, grouped so that each expects 5 or more, and
 * depend on the distribution and the sample size alone: a value that never occurs
 * counts against the fit. df = cells - 1 - estimated_params. An observation outside
 * the support gives an infinite statistic and p = 0, a NaN gives NaN.
 *
 * Added in v2.0.0 (5E). Migration:
 *   DiscreteDistribution::chiSquaredGoodnessOfFitTest(data, dist, alpha)
 *   → stats::analysis::chiSquaredGoodnessOfFit(data, dist, alpha)
 */
template <concepts::DiscreteDistribution D>
[[nodiscard]] std::tuple<double, double, bool> chiSquaredGoodnessOfFit(
    const std::vector<double>& data, const D& dist, double alpha = 0.05, int estimated_params = 0) {
    if (data.size() < 5)
        throw std::invalid_argument(
            "At least 5 observations required for chi-square goodness-of-fit");
    if (alpha <= 0.0 || alpha >= 1.0)
        throw std::invalid_argument("Alpha must be in (0, 1)");

    const auto [chi2, cells] = detail::chiSquaredCells(data, dist);
    const int df = cells - 1 - estimated_params;
    if (df <= 0)
        throw std::invalid_argument(
            "Too few cells with an expected count of 5 or more; collect more data");

    const double p_value = detail::chiSquaredPValue(chi2, df);
    return {chi2, p_value, p_value < alpha};
}

}  // namespace stats::analysis
