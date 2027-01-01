#pragma once

// Entropy, in nats, of the binomial, the Poisson and the negative binomial: -sum P(k) log P(k).
// Three methods, by what a sum would cost and where the others hold:
//   - entropyByTerms: the sum itself, outward from the mode;
//   - entropySeries: the normal entropy with its corrections, for a large variance and a large n or
//   r;
//   - negativeBinomialEntropyIntegral: small r and tiny p, where the sum has about 40 / p terms and
//     the law is a gamma's, not a normal's.
// The normal approximation alone was up to 0.94 off, and negative for a small variance.

#include "libstats/core/math_constants.h"
#include "libstats/core/math_utils.h"

#include <algorithm>
#include <cmath>

namespace stats::detail {

// From this variance, and this r, entropySeries is good to about 1e-14.
inline constexpr double kEntropySeriesMin = 1000.0;
// The most terms, roughly, that the negative binomial sums.
inline constexpr double kEntropyMaxTerms = 2000.0;

// -sum exp(l(k)) l(k) for k in [0, last], l the log-pmf, which must fall on both sides of `mode`.
template <typename LogPmf>
[[nodiscard]] double entropyByTerms(double mode, double last, LogPmf&& log_pmf) {
    const auto term = [&](double k) {
        const double l = log_pmf(k);
        const double p = std::exp(l);
        return p > 0.0 ? -p * l : 0.0;
    };
    // p log p also falls once p < 1/e, so from there a negligible term ends its side.
    constexpr double kNegligible = 1e-18;
    double h = term(mode);
    for (double k = mode + 1.0; k <= last; k += 1.0) {
        const double t = term(k);
        h += t;
        if (t <= kNegligible * h)
            break;
    }
    for (double k = mode - 1.0; k >= 0.0; k -= 1.0) {
        const double t = term(k);
        h += t;
        if (t <= kNegligible * h)
            break;
    }
    return h;
}

// log(2 pi e variance) / 2 and the next four orders, in v = 1 / variance and w = 1 / n for the
// binomial, -1 / r for the negative binomial, which is the binomial with n = -r, 0 for the Poisson.
// The coefficients are exact: Stirling's series for the factorials, expanded about the mean, with
// the central moments from the cumulants. The fifth order has coefficients up to 30 where w is not
// small against v.
[[nodiscard]] inline double entropySeries(double log_variance, double v, double w) noexcept {
    const double a1 = -v / 12.0 + w / 3.0;
    const double a2 = (-v / 24.0 + w / 6.0) * v - w * w / 12.0;
    const double a3 =
        ((-19.0 / 360.0 * v + 17.0 / 60.0 * w) * v - w * w / 3.0) * v + w * w * w / 90.0;
    const double a4 = (((-9.0 / 80.0 * v + 23.0 / 30.0 * w) * v - 22.0 / 15.0 * w * w) * v +
                       2.0 / 3.0 * w * w * w) *
                          v +
                      w * w * w * w / 120.0;
    return HALF_LN_2PI + HALF + HALF * log_variance + (a1 + (a2 + (a3 + a4)));
}

// E[-log P(X)] with E[log Gamma(X + 1) - log Gamma(X + r)] from Malmsten's integral
//   log Gamma(z) = int_0^inf ((z - 1) e^-t - (e^-t - e^-zt) / (1 - e^-t)) dt / t,
// which takes the expectation inside as the generating function G(t) = (p / (1 - q e^-t))^r. In
// u = log t the integrand is analytic for |Im u| < pi / 2 and decays at both ends, so the
// trapezoidal rule converges like exp(-pi^2 / step): 1e-17 at 1/4.
[[nodiscard]] inline double negativeBinomialEntropyIntegral(double r, double p) noexcept {
    const double q = ONE - p;
    const double log_p = std::log(p);
    const double log_mean = std::log(r) + std::log(q) - log_p;
    constexpr double kStep = 0.25;
    // Below t = e^-42 / max(1, mean) the integrand is below 1e-18; above 42 / min(1, r) likewise.
    const double first = std::floor((-42.0 - std::max(0.0, log_mean)) / kStep);
    const double last = std::ceil((std::log(42.0) - std::min(0.0, std::log(r))) / kStep);
    double sum = 0.0;
    for (double i = first; i <= last; i += 1.0) {
        const double u = i * kStep;
        if (u < -40.0) {
            // e^-t is 1 here, and t / p is formed from logarithms: t can be below every double.
            sum += (r - ONE) * std::expm1(-r * std::log1p(q * std::exp(u - log_p)));
            continue;
        }
        const double t = std::exp(u);
        const double e = std::exp(-t);
        const double one_minus_e = -std::expm1(-t);
        const double g = std::exp(-r * std::log1p(q * one_minus_e / p));
        // (e^-t - e^-rt) / (1 - e^-t), without the cancellation at small t.
        const double d = t < ONE ? -e * std::expm1((ONE - r) * t) : e - std::exp(-r * t);
        sum += (ONE - r) * e + g * d / one_minus_e;
    }
    // mean * log(q) = r q (log(q) / p): the mean alone can overflow.
    return sum * kStep + lgamma(r) - r * log_p - r * q * (std::log1p(-p) / p);
}

}  // namespace stats::detail
