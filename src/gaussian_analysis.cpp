#include "libstats/stats/analysis/gaussian_analysis.h"

#include "libstats/common/distribution_impl_common.h"  // SIMD + parallel (AQ-7)
#include "libstats/core/math_constants.h"
#include "libstats/core/math_utils.h"
#include "libstats/core/statistical_constants.h"
#include "sample_moments.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace stats::analysis::gaussian {

namespace {

double firstNotFinite(const std::vector<double>& x) noexcept {
    const auto it = std::find_if(x.begin(), x.end(), [](double v) { return !std::isfinite(v); });
    return it == x.end() ? 0.0 : std::numeric_limits<double>::quiet_NaN();
}

// c[0] + c[1] x + c[2] x^2 + ...
template <std::size_t N>
double polynomial(const std::array<double, N>& c, double x) noexcept {
    double sum = 0.0;
    for (std::size_t i = N; i-- > 0;)
        sum = sum * x + c[i];
    return sum;
}

// Royston (1995), algorithm AS R94: the weights of the lower half of the ordered sample, negated.
// The upper half mirrors them, and all n squares add up to 1.
std::vector<double> shapiroWilkWeights(std::size_t n) {
    std::vector<double> a(n / 2);
    if (n == 3) {
        a[0] = std::sqrt(0.5);
        return a;
    }
    const double nd = static_cast<double>(n);
    double squares = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = -detail::inverse_normal_cdf((static_cast<double>(i) + 0.625) / (nd + 0.25));
        squares += 2.0 * a[i] * a[i];
    }
    const double norm = std::sqrt(squares), x = 1.0 / std::sqrt(nd);
    const double m0 = a[0], m1 = a[1];
    a[0] = m0 / norm +
           polynomial(std::array{0.0, 0.221157, -0.147981, -2.07119, 4.434685, -2.706056}, x);
    std::size_t fixed = 1;
    double left = squares - 2.0 * m0 * m0, share = 1.0 - 2.0 * a[0] * a[0];
    if (n > 5) {
        a[1] = m1 / norm +
               polynomial(std::array{0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633}, x);
        fixed = 2;
        left -= 2.0 * m1 * m1;
        share -= 2.0 * a[1] * a[1];
    }
    const double scale = std::sqrt(share / left);
    for (std::size_t i = fixed; i < a.size(); ++i)
        a[i] *= scale;
    return a;
}

// Royston's p-value from 1 - W.
double shapiroWilkPValue(double oneMinusW, std::size_t n) {
    const double nd = static_cast<double>(n);
    if (n == 3)  // exact: W is at least 3/4
        return std::clamp(1.0 - 6.0 / detail::PI * std::asin(std::sqrt(std::min(1.0, oneMinusW))),
                          0.0, 1.0);
    const double y = std::log(oneMinusW);
    if (n <= 11) {
        const double limit = -2.273 + 0.459 * nd;
        if (y >= limit)
            return 0.0;
        const double mean = polynomial(std::array{0.5440, -0.39978, 0.025054, -6.714e-4}, nd);
        const double sd =
            std::exp(polynomial(std::array{1.3822, -0.77857, 0.062767, -0.0020322}, nd));
        return detail::normal_cdf((mean + std::log(limit - y)) / sd);
    }
    const double x = std::log(nd);
    const double mean = polynomial(std::array{-1.5861, -0.31082, -0.083751, 0.0038915}, x);
    const double sd = std::exp(polynomial(std::array{-0.4803, -0.082676, 0.0030302}, x));
    return detail::normal_cdf((mean - y) / sd);
}

}  // namespace

// ---------------------------------------------------------------------------
// Normality tests
// ---------------------------------------------------------------------------

std::tuple<double, double, bool> shapiroWilkTest(const std::vector<double>& data, double alpha) {
    if (data.size() < 3 || data.size() > detail::MAX_DATA_POINTS_FOR_SW_TEST)
        throw std::invalid_argument("Shapiro-Wilk test requires 3 to 5000 data points");
    if (alpha <= 0.0 || alpha >= 1.0)
        throw std::invalid_argument("Alpha must be between 0 and 1");

    if (const double bad = firstNotFinite(data); std::isnan(bad))
        return {bad, bad, false};
    if (detail::allEqual(data)) {
        const double none = std::numeric_limits<double>::quiet_NaN();
        return {none, none, false};  // W is 0 / 0
    }

    std::vector<double> x = data;
    std::sort(x.begin(), x.end());
    const std::size_t n = x.size();
    // By the range, so that no square under- or overflows. W does not change.
    const double middle = x[n / 2], range = x.back() - x.front();
    for (double& v : x)
        v = (v - middle) / range;
    const auto [mean, sum_squares] = detail::sampleMoments(x);
    const double norm = std::sqrt(sum_squares);

    // W = r^2, with r the correlation of the ordered sample and the weights. For two unit vectors
    // 1 - r is half the squared distance, so a W near 1 does not cancel.
    const std::vector<double> weights = shapiroWilkWeights(n);
    double distance = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double weight = i < n / 2 ? -weights[i] : i >= n - n / 2 ? weights[n - 1 - i] : 0.0;
        const double d = (x[i] - mean) / norm - weight;
        distance += d * d;
    }
    const double one_minus_r = 0.5 * distance;
    const double one_minus_w = one_minus_r * (2.0 - one_minus_r);
    const double w = 1.0 - one_minus_w;
    const double p_value = shapiroWilkPValue(one_minus_w, n);

    return {w, p_value, p_value < alpha};
}

std::tuple<double, double, bool> jarqueBeraTest(const std::vector<double>& data, double alpha) {
    if (data.size() < 8)
        throw std::invalid_argument("At least 8 data points required for Jarque-Bera test");
    if (alpha <= 0.0 || alpha >= 1.0)
        throw std::invalid_argument("Alpha must be between 0 and 1");

    const std::size_t n = data.size();
    const double mean = detail::sampleMoments(data).mean;
    double largest = 0.0;
    for (double x : data)
        largest = std::max(largest, std::abs(x - mean));

    // In units of the largest deviation: the fourth power of a small one underflows.
    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    for (double x : data) {
        const double d = (x - mean) / largest;
        const double d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    m2 /= static_cast<double>(n);
    m3 /= static_cast<double>(n);
    m4 /= static_cast<double>(n);

    const double skewness = m3 / std::pow(m2, 1.5);
    const double kurtosis = m4 / (m2 * m2) - detail::EXCESS_KURTOSIS_OFFSET;

    // Jarque-Bera (1980): JB = n·(S²/6 + K²/24) where S = skewness, K = excess kurtosis.
    // The denominator for the kurtosis term is 24, not 225 (NEW-MC-1).
    const double jb =
        static_cast<double>(n) * (skewness * skewness / detail::SIX + kurtosis * kurtosis / 24.0);

    const double p_value = detail::gamma_q(detail::ONE, detail::HALF * jb);
    return {jb, p_value, p_value < alpha};
}

// ---------------------------------------------------------------------------
// Confidence intervals
// ---------------------------------------------------------------------------

std::pair<double, double> confidenceIntervalMean(const std::vector<double>& data,
                                                 double confidence_level,
                                                 bool population_variance_known) {
    if (data.empty())
        throw std::invalid_argument("Data vector cannot be empty");
    if (confidence_level <= 0.0 || confidence_level >= 1.0)
        throw std::invalid_argument("Confidence level must be between 0 and 1");

    const std::size_t n = data.size();
    const double mean = std::accumulate(data.begin(), data.end(), 0.0) / static_cast<double>(n);
    const double alpha = 1.0 - confidence_level;
    double margin;

    // MC-7: Use Bessel-corrected (n-1) variance whenever the population variance
    // is not known, regardless of sample size. The biased estimator (n denominator)
    // is reserved for the truly-known-population case.
    if (population_variance_known) {
        // Population variance known: plug-in biased estimator, z critical value.
        const double var = detail::sampleMoments(data).sumSquares / static_cast<double>(n);
        const double z = detail::inverse_normal_cdf(1.0 - alpha * 0.5);
        margin = z * std::sqrt(var) / std::sqrt(static_cast<double>(n));
    } else {
        // Population variance unknown: Bessel-corrected estimator throughout;
        // switch between z (n >= 30, CLT) and t (n < 30) critical values.
        if (n < 2) {
            // Single observation: variance undefined; return degenerate interval.
            return {mean, mean};
        }
        const double var =
            std::inner_product(data.begin(), data.end(), data.begin(), 0.0, std::plus<>(),
                               [mean](double x, double y) { return (x - mean) * (y - mean); }) /
            static_cast<double>(n - 1);
        const double std_err = std::sqrt(var) / std::sqrt(static_cast<double>(n));
        if (n >= 30) {
            const double z = detail::inverse_normal_cdf(1.0 - alpha * 0.5);
            margin = z * std_err;
        } else {
            const double t = detail::inverse_t_cdf(1.0 - alpha * 0.5, static_cast<double>(n - 1));
            margin = t * std_err;
        }
    }
    return {mean - margin, mean + margin};
}

std::pair<double, double> confidenceIntervalVariance(const std::vector<double>& data,
                                                     double confidence_level) {
    if (data.size() < 2)
        throw std::invalid_argument(
            "At least 2 data points required for variance confidence interval");
    if (confidence_level <= 0.0 || confidence_level >= 1.0)
        throw std::invalid_argument("Confidence level must be between 0 and 1");

    const std::size_t n = data.size();
    const double mean = std::accumulate(data.begin(), data.end(), 0.0) / static_cast<double>(n);
    const double var =
        std::inner_product(data.begin(), data.end(), data.begin(), 0.0, std::plus<>(),
                           [mean](double x, double y) { return (x - mean) * (y - mean); }) /
        static_cast<double>(n - 1);

    const double alpha = 1.0 - confidence_level;
    const double df = static_cast<double>(n - 1);
    const double chi2_lo = detail::inverse_chi_squared_cdf(alpha * 0.5, df);
    const double chi2_hi = detail::inverse_chi_squared_cdf(1.0 - alpha * 0.5, df);

    return {df * var / chi2_hi, df * var / chi2_lo};
}

// ---------------------------------------------------------------------------
// T-tests
// ---------------------------------------------------------------------------

std::tuple<double, double, bool> oneSampleTTest(const std::vector<double>& data,
                                                double hypothesized_mean, double alpha) {
    if (data.empty())
        throw std::invalid_argument("Data vector cannot be empty");
    if (alpha <= 0.0 || alpha >= 1.0)
        throw std::invalid_argument("Alpha must be between 0 and 1");

    const std::size_t n = data.size();
    const double mean = std::accumulate(data.begin(), data.end(), 0.0) / static_cast<double>(n);
    const double var =
        std::inner_product(data.begin(), data.end(), data.begin(), 0.0, std::plus<>(),
                           [mean](double x, double y) { return (x - mean) * (y - mean); }) /
        static_cast<double>(n - 1);

    const double t =
        (mean - hypothesized_mean) / (std::sqrt(var) / std::sqrt(static_cast<double>(n)));
    const double p = 2.0 * detail::t_cdf(-std::abs(t), static_cast<double>(n - 1));
    return {t, p, p < alpha};
}

std::tuple<double, double, bool> twoSampleTTest(const std::vector<double>& data1,
                                                const std::vector<double>& data2,
                                                bool equal_variances, double alpha) {
    if (data1.empty() || data2.empty())
        throw std::invalid_argument("Both data vectors must be non-empty");
    if (alpha <= 0.0 || alpha >= 1.0)
        throw std::invalid_argument("Alpha must be between 0 and 1");

    const std::size_t n1 = data1.size(), n2 = data2.size();
    const double m1 = std::accumulate(data1.begin(), data1.end(), 0.0) / static_cast<double>(n1);
    const double m2 = std::accumulate(data2.begin(), data2.end(), 0.0) / static_cast<double>(n2);
    const double v1 =
        std::inner_product(data1.begin(), data1.end(), data1.begin(), 0.0, std::plus<>(),
                           [m1](double x, double y) { return (x - m1) * (y - m1); }) /
        static_cast<double>(n1 - 1);
    const double v2 =
        std::inner_product(data2.begin(), data2.end(), data2.begin(), 0.0, std::plus<>(),
                           [m2](double x, double y) { return (x - m2) * (y - m2); }) /
        static_cast<double>(n2 - 1);

    double t, df;
    if (equal_variances) {
        const double sp = (static_cast<double>(n1 - 1) * v1 + static_cast<double>(n2 - 1) * v2) /
                          static_cast<double>(n1 + n2 - 2);
        t = (m1 - m2) /
            std::sqrt(sp * (1.0 / static_cast<double>(n1) + 1.0 / static_cast<double>(n2)));
        df = static_cast<double>(n1 + n2 - 2);
    } else {
        const double se = std::sqrt(v1 / static_cast<double>(n1) + v2 / static_cast<double>(n2));
        t = (m1 - m2) / se;
        // Welch-Satterthwaite through the first sample's share, which needs no fourth power.
        const double share = (v1 / static_cast<double>(n1)) /
                             (v1 / static_cast<double>(n1) + v2 / static_cast<double>(n2));
        df = 1.0 / (share * share / static_cast<double>(n1 - 1) +
                    (1.0 - share) * (1.0 - share) / static_cast<double>(n2 - 1));
    }

    const double p = 2.0 * detail::t_cdf(-std::abs(t), df);
    return {t, p, p < alpha};
}

std::tuple<double, double, bool> pairedTTest(const std::vector<double>& data1,
                                             const std::vector<double>& data2, double alpha) {
    if (data1.size() != data2.size())
        throw std::invalid_argument("Data vectors must have the same size for paired t-test");
    if (data1.empty())
        throw std::invalid_argument("Data vectors cannot be empty");

    std::vector<double> diff(data1.size());
    std::transform(data1.begin(), data1.end(), data2.begin(), diff.begin(),
                   [](double a, double b) { return a - b; });
    return oneSampleTTest(diff, 0.0, alpha);
}

// ---------------------------------------------------------------------------
// Bayesian inference
// ---------------------------------------------------------------------------

std::tuple<double, double, double, double> bayesianEstimation(const std::vector<double>& data,
                                                              double prior_mean,
                                                              double prior_precision,
                                                              double prior_shape,
                                                              double prior_rate) {
    if (data.empty())
        throw std::invalid_argument("Data vector cannot be empty");

    const std::size_t n = data.size();
    const auto [sm, sum_sq_dev] = detail::sampleMoments(data);

    const double post_prec = prior_precision + static_cast<double>(n);
    const double post_mean =
        (prior_precision * prior_mean + static_cast<double>(n) * sm) / post_prec;
    const double post_shape = prior_shape + static_cast<double>(n) / 2.0;
    const double d = sm - prior_mean;
    const double post_rate = prior_rate + 0.5 * sum_sq_dev +
                             0.5 * (prior_precision * static_cast<double>(n) * d * d) / post_prec;

    return {post_mean, post_prec, post_shape, post_rate};
}

std::pair<double, double> bayesianCredibleInterval(const std::vector<double>& data,
                                                   double credibility_level, double prior_mean,
                                                   double prior_precision, double prior_shape,
                                                   double prior_rate) {
    auto [pm, pp, ps, pr] =
        bayesianEstimation(data, prior_mean, prior_precision, prior_shape, prior_rate);

    const double df = 2.0 * ps;
    const double scale = std::sqrt(pr / (pp * ps));
    const double alpha = 1.0 - credibility_level;
    const double t_crit = detail::inverse_t_cdf(1.0 - alpha * 0.5, df);
    const double margin = t_crit * scale;

    return {pm - margin, pm + margin};
}

// ---------------------------------------------------------------------------
// Robust estimation
// ---------------------------------------------------------------------------

/// Compute IRLS weight for a standardised residual sr.
/// Throws std::invalid_argument on an unrecognised estimator_type.
static double compute_robust_weight(double sr, const std::string& type, double c) {
    const double asr = std::abs(sr);
    if (type == "huber")
        return (asr <= c) ? 1.0 : c / asr;
    if (type == "tukey")
        return (asr <= c) ? std::pow(1.0 - std::pow(sr / c, 2.0), 2.0) : 0.0;
    if (type == "hampel") {
        if (asr <= c)
            return 1.0;
        if (asr <= 2.0 * c)
            return c / asr;
        if (asr <= 3.0 * c)
            return c * (3.0 - asr / c) / asr;  // 1/2 at 2c, where the segments meet; 0 at 3c
        return 0.0;
    }
    throw std::invalid_argument("Unknown estimator type. Use 'huber', 'tukey', or 'hampel'");
}

std::pair<double, double> robustEstimation(const std::vector<double>& data,
                                           const std::string& estimator_type,
                                           double tuning_constant) {
    if (data.empty())
        throw std::invalid_argument("Data vector cannot be empty");

    (void)compute_robust_weight(0.0, estimator_type, tuning_constant);  // throws on an unknown type
    if (const double bad = firstNotFinite(data); std::isnan(bad))
        return {bad, bad};

    const std::size_t n = data.size();
    const auto median_of = [n](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return (n % 2 == 0) ? (v[n / 2 - 1] + v[n / 2]) / 2.0 : v[n / 2];
    };

    // Work with the distances to the median: the stop rule is relative to the scale, and a large
    // common offset would leave rounding noise above it.
    const double median = median_of(data);
    std::vector<double> x(n), abs_dev(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = data[i] - median;
        abs_dev[i] = std::abs(x[i]);
    }
    double loc = 0.0;
    double scale = median_of(abs_dev) * detail::MAD_SCALING_FACTOR;
    if (scale == 0.0)  // half the sample is equal: start from the mean deviation
        scale = std::accumulate(abs_dev.begin(), abs_dev.end(), 0.0) / static_cast<double>(n) *
                std::sqrt(0.5 * detail::PI);

    // Iteratively reweighted least squares. The scale is the weighted RMS without a consistency
    // factor; Hampel takes weight 1 in it (see the header).
    constexpr double kTolerance = 1e-13;
    for (int iter = 0; iter < 1000 && scale > 0.0; ++iter) {
        double sum_w = 0.0, sum_wx = 0.0;
        for (double v : x) {
            const double w =
                compute_robust_weight((v - loc) / scale, estimator_type, tuning_constant);
            sum_w += w;
            sum_wx += w * v;
        }
        const double new_loc = sum_wx / sum_w;

        double wsq = 0.0;
        for (double v : x) {
            const double sr = (v - new_loc) / scale;
            const double w = (estimator_type == "hampel")
                                 ? 1.0
                                 : compute_robust_weight(sr, estimator_type, tuning_constant);
            wsq += w * sr * sr;
        }
        const double new_scale = scale * std::sqrt(wsq / sum_w);

        const bool converged = std::abs(new_loc - loc) < kTolerance * scale &&
                               std::abs(new_scale - scale) < kTolerance * scale;
        loc = new_loc;
        scale = new_scale;
        if (converged)
            break;
    }
    loc += median;
    return {loc, scale};
}

// ---------------------------------------------------------------------------
// Alternative estimators
// ---------------------------------------------------------------------------

std::pair<double, double> methodOfMomentsEstimation(const std::vector<double>& data) {
    if (data.empty())
        throw std::invalid_argument("Data vector cannot be empty");
    const std::size_t n = data.size();
    const double mean = std::accumulate(data.begin(), data.end(), 0.0) / static_cast<double>(n);
    const double var =
        std::inner_product(data.begin(), data.end(), data.begin(), 0.0, std::plus<>(),
                           [mean](double x, double y) { return (x - mean) * (y - mean); }) /
        static_cast<double>(n);
    return {mean, std::sqrt(var)};
}

std::pair<double, double> lMomentsEstimation(const std::vector<double>& data) {
    if (data.size() < 2)
        throw std::invalid_argument("At least 2 data points required for L-moments estimation");

    std::vector<double> sorted = data;
    std::sort(sorted.begin(), sorted.end());
    const std::size_t n = sorted.size();

    const double l1 = std::accumulate(sorted.begin(), sorted.end(), 0.0) / static_cast<double>(n);
    // Hosking (1990) unbiased PWM estimator for L2:
    //   b1 = (1/n) * sum_{i=0}^{n-1} (i / (n-1)) * sorted[i]
    //   l2 = 2*b1 - l1
    // The naive weighted sum gives (n-1)*l2, not l2/2, so divide by (n-1).
    double l2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double w =
            (2.0 * static_cast<double>(i) + 1.0 - static_cast<double>(n)) / static_cast<double>(n);
        l2 += w * sorted[i];
    }
    // SA-3: The throw above guarantees n >= 2, so n - 1 is always positive.
    l2 /= static_cast<double>(n - 1);

    // For Gaussian: λ₂ = σ/√π, so σ = λ₂·√π
    return {l1, l2 * std::sqrt(detail::PI)};
}

std::vector<double> calculateHigherMoments(const std::vector<double>& data, bool center_on_mean) {
    if (data.empty())
        throw std::invalid_argument("Data vector cannot be empty");

    const std::size_t n = data.size();
    const double mean =
        center_on_mean ? std::accumulate(data.begin(), data.end(), 0.0) / static_cast<double>(n)
                       : 0.0;

    std::vector<double> moments(6, 0.0);
    for (double x : data) {
        const double d = center_on_mean ? (x - mean) : x;
        for (int k = 0; k < 6; ++k)
            moments[static_cast<std::size_t>(k)] += std::pow(d, k + 1);
    }
    for (double& m : moments)
        m /= static_cast<double>(n);
    return moments;
}

}  // namespace stats::analysis::gaussian
