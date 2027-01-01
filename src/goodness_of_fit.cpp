#include "libstats/stats/analysis/goodness_of_fit.h"

#include "libstats/core/distribution_base.h"
#include "libstats/core/math_constants.h"
#include "libstats/core/statistical_constants.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace stats::detail {

double kolmogorovPValue(double statistic, double n) noexcept {
    if (std::isnan(statistic))
        return statistic;
    if (statistic >= 1.0)
        return 0.0;
    if (statistic <= 0.0)
        return 1.0;

    // Twice the one-sided tail counts the samples that go beyond the statistic on both sides twice.
    // There are none from 1/2 up, and from 1.2 / sqrt(n) their share is below 2e-4. The one-sided
    // tail is exact (Birnbaum and Tingey 1951), a sum of positive terms:
    //   sum_j (d / q_j) P(Binomial(n, q_j) = j),  q_j = d + j / n.
    if (statistic >= 0.5 || n * statistic * statistic >= 1.44) {
        double tail = 0.0;
        for (double j = 0.0; j < n; j += 1.0) {
            const double q = statistic + j / n;
            if (q >= 1.0)
                break;
            tail += std::exp(binomial_log_pmf(j, n - j, q)) * (statistic / q);
        }
        return std::min(1.0, 2.0 * tail);
    }

    // Stephens (1970): with this argument the limiting law serves finite n.
    const double rootN = std::sqrt(n);
    const double x = (rootN + KS_APPROX_COEFF_1 + KS_APPROX_COEFF_2 / rootN) * statistic;
    if (x < 0.15)
        return 1.0;  // 1 - p is below 1e-22
    double sum = 0.0;
    if (x < 1.18) {  // few terms reach double precision on either side of this point
        for (int j = 1; j <= 5; ++j) {
            const double m = (2 * j - 1) * PI / x;
            sum += std::exp(-m * m / 8.0);
        }
        return std::clamp(1.0 - std::sqrt(2.0 * PI) / x * sum, 0.0, 1.0);
    }
    for (int j = 1; j <= 5; ++j)
        sum += (j % 2 == 1 ? 2.0 : -2.0) * std::exp(-2.0 * j * j * x * x);
    return std::clamp(sum, 0.0, 1.0);
}

double andersonDarlingPValue(double statistic) noexcept {
    if (std::isnan(statistic))
        return statistic;
    if (statistic <= 0.02)
        return 1.0;  // 1 - p is below 1e-25

    // The limiting law is that of sum Z_j^2 / (j (j + 1)), with Z_j standard normal. Smirnov's
    // formula gives the upper tail of such a sum, so no small p-value comes from 1 - F:
    //   p = (1/pi) sum_k (-1)^(k+1) Int exp(-u A / 2) / (u sqrt(|D(u)|)) du,
    //   D(u) = prod_j (1 - u / (j (j + 1))) = -cos(pi/2 sqrt(1 + 4u)) / (pi u),
    // over u from 2k(2k - 1) to 2k(2k + 1). With sqrt(1 + 4u) = 4k + t, t runs from -1 to 1, and
    // the integrand has an inverse square root at both ends: Gauss-Chebyshev quadrature.
    constexpr std::size_t kNodes = 96;
    struct Node {
        double t, weight;
    };
    static const std::array<Node, kNodes> nodes = [] {
        std::array<Node, kNodes> a{};
        for (std::size_t i = 0; i < kNodes; ++i) {
            const double theta = (static_cast<double>(i) + 0.5) * PI / static_cast<double>(kNodes);
            const double half = std::sin(0.5 * std::min(theta, PI - theta));
            // sqrt((1 - t^2) / cos(pi t / 2)), the cosine as the sine of the distance to the end
            a[i] = {std::cos(theta), std::sin(theta) / std::sqrt(std::sin(PI * half * half))};
        }
        return a;
    }();

    double p = 0.0;
    for (int k = 1;; ++k) {
        double term = 0.0;
        for (const Node& node : nodes) {
            const double s = 4.0 * k + node.t;
            const double u = 0.25 * (s - 1.0) * (s + 1.0);
            term += node.weight * std::exp(-0.5 * u * statistic) * s / std::sqrt(u);
        }
        p += k % 2 == 1 ? term : -term;
        if (term <= 1e-17 * std::fabs(p))
            break;
    }
    // (1/pi) (pi / kNodes) sqrt(pi) / 2
    return std::clamp(p * std::sqrt(PI) / (2.0 * static_cast<double>(kNodes)), 0.0, 1.0);
}

ChiSquaredCells chiSquaredCells(const std::vector<double>& data, const DistributionBase& dist) {
    constexpr double kMinExpected = 5.0;  // Cochran (1954)
    const double n = static_cast<double>(data.size());
    const double lowest = dist.getSupportLowerBound();
    const double highest = dist.getSupportUpperBound();

    // The cells come from the distribution and n alone. Cells that follow the data leave out the
    // values that did not occur, which are evidence too.
    std::vector<double> ends, expected;  // the last cell has no entry in ends
    double previous = lowest - 1.0;      // the last value of the cell before
    double below = 0.0, above = 1.0;     // P(X <= previous), P(X > previous)
    for (;;) {
        const auto mass = [&](double k) {  // n P(previous < X <= k)
            if (k == previous + 1.0)
                return n * dist.getProbability(k);
            return n * (below < 0.5 ? dist.getCumulativeProbability(k) - below
                                    : above - dist.getSurvival(k));
        };
        // The smallest k that gives the cell enough: double the step, then bisect.
        double enough = previous + 1.0, tooFew = previous;
        for (double step = 2.0; enough < highest && !(mass(enough) >= kMinExpected) &&
                                n * dist.getSurvival(enough) >= kMinExpected;
             step *= 2.0) {
            tooFew = enough;
            enough = std::min(previous + step, highest);
        }
        while (enough - tooFew > 1.0) {
            const double middle = std::floor(tooFew + 0.5 * (enough - tooFew));
            if (!(middle > tooFew && middle < enough))
                break;  // values above 2^53
            (mass(middle) >= kMinExpected ? enough : tooFew) = middle;
        }
        const double rest = dist.getSurvival(enough);
        if (enough >= highest || !(n * rest >= kMinExpected)) {
            expected.push_back(n * above);  // the rest is too small for a cell of its own
            break;
        }
        expected.push_back(mass(enough));
        ends.push_back(enough);
        previous = enough;
        below = dist.getCumulativeProbability(enough);
        above = rest;
    }

    const int cells = static_cast<int>(expected.size());
    std::vector<double> observed(expected.size(), 0.0);
    bool impossible = false;
    for (double x : data) {
        if (std::isnan(x))
            return {x, cells};
        const double k = std::round(x);
        if (k < lowest || k > highest || std::isinf(k))
            impossible = true;
        else
            observed[static_cast<std::size_t>(std::lower_bound(ends.begin(), ends.end(), k) -
                                              ends.begin())] += 1.0;
    }
    if (impossible)
        return {std::numeric_limits<double>::infinity(), cells};

    double statistic = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double d = observed[i] - expected[i];
        statistic += d * d / expected[i];
    }
    return {statistic, cells};
}

double chiSquaredPValue(double statistic, int degreesOfFreedom) noexcept {
    if (std::isnan(statistic))
        return statistic;
    if (std::isinf(statistic))
        return 0.0;
    return gamma_q(0.5 * degreesOfFreedom, 0.5 * statistic);  // not 1 - F
}

}  // namespace stats::detail
