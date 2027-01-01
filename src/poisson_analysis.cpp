#include "libstats/stats/analysis/poisson_analysis.h"

#include "libstats/common/distribution_impl_common.h"  // SIMD + parallel (AQ-7)
#include "libstats/core/math_utils.h"
#include "libstats/core/statistical_constants.h"
#include "libstats/distributions/poisson.h"
#include "libstats/stats/analysis/goodness_of_fit.h"
#include "sample_moments.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace stats::analysis::poisson {

// ---------------------------------------------------------------------------
// Exact rate inference
// ---------------------------------------------------------------------------

std::pair<double, double> confidenceIntervalRate(const std::vector<double>& data,
                                                 double confidence_level) {
    if (data.empty())
        throw std::invalid_argument("Data vector cannot be empty");
    if (confidence_level <= 0.0 || confidence_level >= 1.0)
        throw std::invalid_argument("Confidence level must be in (0, 1)");
    for (double x : data)
        if (x < 0.0 || !std::isfinite(x))
            throw std::invalid_argument("Poisson data must be non-negative and finite");

    const double alpha = 1.0 - confidence_level;
    const double n = static_cast<double>(data.size());
    const double total = std::accumulate(data.begin(), data.end(), 0.0);

    // Exact Poisson CI via the chi-squared relationship (Garwood, 1936):
    //   lower = χ²(α/2,  2T)   / (2n)  where T = Σxᵢ
    //   upper = χ²(1-α/2, 2(T+1)) / (2n)
    const double lower =
        (total > 0.0) ? detail::inverse_chi_squared_cdf(alpha / 2.0, 2.0 * total) / (2.0 * n) : 0.0;
    const double upper =
        detail::inverse_chi_squared_cdf(1.0 - alpha / 2.0, 2.0 * (total + 1.0)) / (2.0 * n);

    return {lower, upper};
}

// ---------------------------------------------------------------------------
// Dispersion tests
// ---------------------------------------------------------------------------

std::tuple<double, double, bool> overdispersionTest(const std::vector<double>& data,
                                                    double significance_level) {
    if (data.size() < 2)
        throw std::invalid_argument("At least 2 data points required for overdispersion test");
    if (significance_level <= 0.0 || significance_level >= 1.0)
        throw std::invalid_argument("Significance level must be in (0, 1)");
    for (double x : data)
        if (x < 0.0 || !std::isfinite(x))
            throw std::invalid_argument("Poisson data must be non-negative and finite");

    const std::size_t n = data.size();
    const double nd = static_cast<double>(n);
    const double mean = std::accumulate(data.begin(), data.end(), 0.0) / nd;

    if (mean <= 0.0)
        throw std::invalid_argument("Sample mean must be positive for overdispersion test");

    double var = 0.0;
    for (double x : data)
        var += (x - mean) * (x - mean);
    var /= (nd - 1.0);

    // Dispersion index: D = (n-1)*S²/x̄  ~ χ²(n-1) under H₀: Poisson
    const double dispersion_index = (nd - 1.0) * var / mean;

    // One-sided p-value: P(χ²(n-1) > D)
    const double p_value =
        detail::gamma_q(detail::HALF * (nd - 1.0), detail::HALF * dispersion_index);

    return {var / mean, p_value, p_value < significance_level};
}

std::tuple<double, double, bool> excessZerosTest(const std::vector<double>& data,
                                                 double significance_level) {
    if (data.empty())
        throw std::invalid_argument("Data vector cannot be empty");
    if (significance_level <= 0.0 || significance_level >= 1.0)
        throw std::invalid_argument("Significance level must be in (0, 1)");
    for (double x : data)
        if (x < 0.0 || !std::isfinite(x))
            throw std::invalid_argument("Poisson data must be non-negative and finite");

    const std::size_t n = data.size();
    const std::size_t observed_zeros =
        static_cast<std::size_t>(std::count(data.begin(), data.end(), 0.0));
    const double lambda_hat =
        std::accumulate(data.begin(), data.end(), 0.0) / static_cast<double>(n);

    // Score test against zero inflation (van den Broek 1995). The estimated rate takes up part of
    // the variance: without the term in lambda^2 the test almost never rejects at small rates.
    const double zero = std::exp(-lambda_hat);
    const double variance_zeros =
        static_cast<double>(n) * zero * detail::gamma_p(2.0, lambda_hat);  // 1 - p0 - lambda p0

    if (variance_zeros <= 0.0)
        throw std::runtime_error("Variance of zero count is non-positive");

    const double excess =
        -static_cast<double>(n - observed_zeros) - static_cast<double>(n) * std::expm1(-lambda_hat);
    const double z = excess / std::sqrt(variance_zeros);
    const double p_value = detail::normal_cdf(-z);

    return {z, p_value, p_value < significance_level};
}

std::tuple<double, double, bool> rateStabilityTest(const std::vector<double>& data,
                                                   double significance_level) {
    if (data.size() < 3)
        throw std::invalid_argument("At least 3 data points required for rate stability test");
    if (significance_level <= 0.0 || significance_level >= 1.0)
        throw std::invalid_argument("Significance level must be in (0, 1)");
    for (double x : data)
        if (x < 0.0 || !std::isfinite(x))
            throw std::invalid_argument("Poisson data must be non-negative and finite");

    const std::size_t n = data.size();
    const double nd = static_cast<double>(n);

    if (detail::allEqual(data))
        return {0.0, 1.0, true};  // no trend and no residual: 0 / 0 below

    const double mean_x = 0.5 * (nd + 1.0);
    const double mean_y = detail::sampleMoments(data).mean;
    const double denom = nd * (nd - 1.0) * (nd + 1.0) / 12.0;

    double sum_xy = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        sum_xy += (static_cast<double>(i + 1) - mean_x) * (data[i] - mean_y);
    const double slope = sum_xy / denom;

    double rss = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double res = (data[i] - mean_y) - slope * (static_cast<double>(i + 1) - mean_x);
        rss += res * res;
    }

    const double mse = rss / (nd - 2.0);
    const double se_slope = std::sqrt(mse / denom);
    const double t_stat = slope / se_slope;
    const double p_value = 2.0 * detail::t_cdf(-std::abs(t_stat), static_cast<double>(n - 2));

    return {t_stat, p_value, p_value >= significance_level};
}

// ---------------------------------------------------------------------------
// Goodness-of-fit
// ---------------------------------------------------------------------------

std::tuple<double, double, bool> chiSquareGoodnessOfFit(
    const std::vector<double>& data, const stats::PoissonDistribution& distribution,
    double significance_level, int estimated_params) {
    if (data.size() < 5)
        throw std::invalid_argument("At least 5 data points required for chi-square test");
    if (significance_level <= 0.0 || significance_level >= 1.0)
        throw std::invalid_argument("Significance level must be in (0, 1)");
    for (double x : data)
        if (x < 0.0 || !std::isfinite(x))
            throw std::invalid_argument("Poisson data must be non-negative and finite");

    if (estimated_params < 0)
        throw std::invalid_argument("Number of estimated parameters must not be negative");

    const auto [chi2, cells] = detail::chiSquaredCells(data, distribution);
    const int df = cells - 1 - estimated_params;
    if (df <= 0)
        throw std::runtime_error("Insufficient degrees of freedom for chi-square test");

    const double p_value = detail::chiSquaredPValue(chi2, df);
    return {chi2, p_value, p_value < significance_level};
}

}  // namespace stats::analysis::poisson
