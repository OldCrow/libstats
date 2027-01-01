#include "libstats/stats/analysis/gamma_analysis.h"

#include "libstats/common/distribution_impl_common.h"  // SIMD + parallel (AQ-7)
#include "libstats/core/math_utils.h"
#include "libstats/core/statistical_constants.h"
#include "sample_moments.h"

#include <cmath>
#include <stdexcept>

namespace stats::analysis::gamma {

std::tuple<double, double, bool> normalApproximationTest(const std::vector<double>& data,
                                                         double significance_level) {
    if (data.empty())
        throw std::invalid_argument("Data vector cannot be empty");
    if (significance_level <= 0.0 || significance_level >= 1.0)
        throw std::invalid_argument("Significance level must be in (0, 1)");

    const std::size_t n = data.size();
    const double nd = static_cast<double>(n);
    const auto [mean, sum_squares] = detail::sampleMoments(data);
    const double var = sum_squares / nd;

    // Method of moments: shape = mean² / var, and the mean's variance shape / (n rate²) is var / n.
    const double alpha_hat = (var > 0.0) ? (mean * mean / var) : 1.0;
    const double ci_sd = std::sqrt(var / nd);
    const double z_crit = detail::inverse_normal_cdf(1.0 - significance_level / 2.0);

    const double lower = mean - z_crit * ci_sd;
    const double upper = mean + z_crit * ci_sd;

    // The approximation needs a large shape; 30 is a rule of thumb.
    const bool valid = mean > 0.0 && alpha_hat >= 30.0;
    return {lower, upper, valid};
}

}  // namespace stats::analysis::gamma
