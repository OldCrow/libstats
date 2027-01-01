#pragma once

// AQ-7/8: simd.h removed from math_utils.h — no SIMD intrinsic types are used
// in these declarations. The SIMD vector function implementations reside in .cpp
// files which include simd.h directly.
#include "libstats/common/utility_common.h"
#include "math_constants.h"
#include "safety.h"
#include "statistical_constants.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

/**
 * @file math_utils.h
 * @brief Mathematical utilities and special functions for libstats
 *
 * This header provides common mathematical functions used across
 * different distributions, including special functions, numerical
 * integration, and optimization routines.
 */

namespace stats {
namespace detail {

// =============================================================================
// C++20 CONCEPTS FOR TYPE SAFETY (imported from utility_common.h)
// =============================================================================

// FloatingPoint and MathFunction concepts are now defined in utility_common.h
// and available through the math namespace

// =============================================================================
// SPECIAL MATHEMATICAL FUNCTIONS
// =============================================================================

/**
 * @brief Error function erf(x) with high precision
 * @param x Input value
 * @return erf(x)
 */
[[nodiscard]] double erf(double x) noexcept;

/**
 * @brief Complementary error function erfc(x) with high precision
 * @param x Input value
 * @return erfc(x) = 1 - erf(x)
 */
[[nodiscard]] double erfc(double x) noexcept;

/**
 * @brief Inverse error function erf^-1(x)
 * @param x Input value in (-1, 1)
 * @return erf^-1(x)
 */
[[nodiscard]] double erf_inv(double x) noexcept;

/**
 * @brief Natural logarithm of the gamma function ln(Γ(x))
 * @param x Input value (x > 0)
 * @return ln(Γ(x))
 */
[[nodiscard]] double lgamma(double x) noexcept;

/**
 * @brief Regularized incomplete gamma function P(a,x) = γ(a,x)/Γ(a)
 * @param a Shape parameter (a > 0)
 * @param x Input value (x >= 0); +inf gives 1 (#224)
 * @return P(a,x)
 *
 * Series below x = a + 1, continued fraction above; from a = 1e4 near the median (|η| ≤ 0.6 in
 * Temme's variable) the uniform asymptotic expansion, which the series and fraction, needing
 * ~9√a terms there, cannot reach for a beyond ~1e10 (#226).
 */
[[nodiscard]] double gamma_p(double a, double x) noexcept;

/**
 * @brief Regularized incomplete gamma function Q(a,x) = 1 - P(a,x)
 * @param a Shape parameter (a > 0)
 * @param x Input value (x >= 0); +inf gives 0 (#224)
 * @return Q(a,x)
 */
[[nodiscard]] double gamma_q(double a, double x) noexcept;

/**
 * @brief P(a, x) for x = m·2^k below DBL_MIN (#216, #251).
 *
 * A caller's argument x·rate or scale/x can leave the normal range while the mass is not
 * small: Gamma(0.005, 0.5).cdf(5e-324) is 0.024, InverseGamma(0.01, 1e-20).cdf(1e308) is
 * 0.9995. There P(a, x) = x^a e^{-x} / Γ(a+1) · (1 + x/(a+1) + ...) is x^a / Γ(a+1) to double,
 * the factors in x being below 1e-307. The argument is passed as a mantissa and a binary
 * exponent because it has no double of its own, and because forming exp(a·log x) loses
 * hundreds of ε (#251). Not for x ≥ DBL_MIN: use gamma_p.
 * @param a Shape parameter (a > 0)
 * @param m Mantissa of the argument, in (0, 2): a product or quotient of two frexp mantissas
 * @param k Binary exponent of the argument, so that x = m·2^k < DBL_MIN
 */
[[nodiscard]] double gamma_p_from_scaled(double a, double m, int k) noexcept;

/**
 * @brief Q(a, x) = 1 − P(a, x) for x = m·2^k below DBL_MIN. See gamma_p_from_scaled.
 */
[[nodiscard]] double gamma_q_from_scaled(double a, double m, int k) noexcept;

/**
 * @brief Regularized incomplete beta function I_x(a,b)
 * @param x Input value in [0,1]
 * @param a First shape parameter (a > 0)
 * @param b Second shape parameter (b > 0)
 * @return I_x(a,b)
 */
[[nodiscard]] double beta_i(double x, double a, double b) noexcept;

/**
 * @brief Regularized incomplete beta function with a precomputed prefactor constant
 *
 * Identical to beta_i(x, a, b) but skips the per-call shape-only part of the prefactor.
 * Use in batch loops where a and b are constant across elements.
 *
 * @param x Input value in [0,1]
 * @param a First shape parameter (a > 0)
 * @param b Second shape parameter (b > 0)
 * @param log_beta_prefix beta_prefactor_constant(a, b) (symmetric, so the I_{1−x}(b, a)
 *        reflection takes the same value)
 * @return I_x(a,b)
 */
[[nodiscard]] double beta_i(double x, double a, double b, double log_beta_prefix) noexcept;

/**
 * @brief I_x(a, b) from x and its complement y = 1 − x held separately
 *
 * For callers that hold 1 − x more exactly than 1 − x re-formed from a rounded x: the
 * Fisher-F arguments d₁x/(d₁x + d₂) and d₂/(d₁x + d₂), each formed by division, and the
 * binomial's 1 − p beside an exact p. The smaller of x and y enters its own log and the
 * other's as log1p(−smaller), so a large shape never multiplies the rounding of a value
 * next to 1. Like beta_i, it returns the small side directly where I is small (see
 * kTailIntegralShape in math_utils.cpp).
 *
 * @param x Input value in [0, 1]
 * @param y 1 − x, to relative precision
 * @param a First shape parameter (a > 0)
 * @param b Second shape parameter (b > 0)
 * @param log_beta_prefix beta_prefactor_constant(a, b)
 * @return I_x(a, b)
 */
[[nodiscard]] double beta_i_pair(double x, double y, double a, double b,
                                 double log_beta_prefix) noexcept;

/**
 * @brief log(s·B(s, t)) for 0 < s ≤ ½ and t ≥ 1, to relative precision as s → 0
 *
 * log s + lbeta(s, t) cancels terms of size |log s| to leave a result of order s; this forms
 * lgamma(1 + s) and lgamma(t + s) − lgamma(t) by their series instead. Fisher-F's extreme-tail
 * complement −expm1(s·log z − log(s·B)) reads it.
 */
[[nodiscard]] double log_small_shape_beta(double s, double t) noexcept;

/**
 * @brief Natural logarithm of the beta function ln(B(a,b))
 * @param a First parameter (a > 0)
 * @param b Second parameter (b > 0)
 * @return ln(B(a,b))
 */
[[nodiscard]] double lbeta(double a, double b) noexcept;

/**
 * @brief The shape-only constant log_beta_prefactor takes
 *
 * −log B(a, b) unless beta_density_uses_stirling(a, b); then the Stirling form's
 * ½·log(ab / (2π(a + b))) + c(a + b) − c(a) − c(b), c the Stirling remainder (#166). Symmetric in
 * a and b.
 */
[[nodiscard]] double beta_prefactor_constant(double a, double b) noexcept;

/**
 * @brief log of x^a·(1 − x)^b / B(a, b), the incomplete-beta prefactor (#166)
 *
 * Direct unless beta_density_uses_stirling(a, b); then in Stirling's form,
 * a·(log1p(u) − u) + b·(log1p(v) − v) + shape_constant with x₀ = a/(a + b),
 * u = (x − x₀)/x₀ and v = (x₀ − x)/(1 − x₀), which avoids the lgamma(a + b) − lgamma(a) −
 * lgamma(b) cancellation. shape_constant = beta_prefactor_constant(a, b). The Beta density is this
 * less log x and log(1 − x).
 */
[[nodiscard]] double log_beta_prefactor(double x, double a, double b,
                                        double shape_constant) noexcept;

/**
 * @brief log_beta_prefactor from x, its complement and their logs, as the caller holds them
 *
 * For a caller that forms 1 − x and both logs more exactly than from x alone: Fisher-F's
 * y = r/(1 + r) and ȳ = 1/(1 + r), with logs by log1p of the smaller argument. The Stirling
 * branch reads x − x₀ from the smaller of x and omx. The direct form is shape_constant +
 * a·log_x + b·log_omx.
 */
[[nodiscard]] double log_beta_prefactor_logs(double x, double omx, double a, double b, double log_x,
                                             double log_omx, double shape_constant) noexcept;

/**
 * @brief Digamma function ψ(x) = d/dx ln Γ(x)
 * @param x Input value (x > 0)
 * @return ψ(x)
 *
 * Uses the asymptotic expansion ψ(x) ≈ ln(x) − 1/(2x) − 1/(12x²) + ...
 * with recurrence ψ(x) = ψ(x+1) − 1/x to ensure x > 6 before the series.
 */
[[nodiscard]] double digamma(double x) noexcept;

/**
 * @brief Trigamma function ψ'(x) = d²/dx² ln Γ(x)
 * @param x Input value (x > 0)
 * @return ψ'(x)
 *
 * Uses recurrence ψ'(x) = ψ'(x+1) + 1/x² to shift x ≥ 6, then
 * the asymptotic expansion (A&S §6.4.12, five Bernoulli-number terms).
 * Accuracy: |error| < 2×10⁻¹⁴ for x > 0.
 * Used by NegativeBinomialDistribution::fit() MLE solver.
 */
[[nodiscard]] double trigamma(double x) noexcept;

// Differences of nearly equal values. corvus gives each special function to full precision, but the
// difference of two of them has only the digits that do not cancel. Use these forms, or the corvus
// function of the other side (erfc, gamma_q, beta_q, expm1, log1pmx), not the subtraction.

/// log(x) − ψ(x) for x > 0, ~1/(2x) at large x.
[[nodiscard]] double log_minus_digamma(double x) noexcept;

/// ψ'(x) − 1/x for x > 0, the negated derivative of log_minus_digamma; ~1/(2x²) at large x.
[[nodiscard]] double trigamma_minus_inverse(double x) noexcept;

/// ψ(b + a) − ψ(b) for a, b > 0, ~a/b at large b.
[[nodiscard]] double digamma_step(double b, double a) noexcept;

/// Entropy of the Gamma distribution with shape a and rate 1: a + lgamma(a) + (1 − a)·ψ(a).
/// The Beta, F and inverse gamma entropies are sums of it and ψ.
[[nodiscard]] double unit_gamma_entropy(double a) noexcept;

/// log(x/m) − (x − m)/m for x, m > 0, ~−½((x − m)/m)² near m. Its mean over data with mean m is
/// mean(log x) − log(m).
[[nodiscard]] double log_ratio_deficit(double x, double m) noexcept;

/**
 * @brief Inverse of the regularized incomplete beta function I_x(a,b)
 * @param p Probability value in [0,1]
 * @param a First shape parameter (a > 0)
 * @param b Second shape parameter (b > 0)
 * @return x such that I_x(a,b) = p
 *
 * Implements the pattern established by inverse_t_cdf and inverse_chi_squared_cdf:
 * normal-approximation initial estimate refined by Newton-Raphson with
 * clamping to (0, 1). Used by BetaDistribution::getQuantile. A NaN, non-positive or infinite
 * shape returns NaN, as beta_i returns NaN for an infinite shape.
 */
[[nodiscard]] double inverse_beta_i(double p, double a, double b) noexcept;

/**
 * @brief x with P(a, x) = p: the Gamma(a, 1) quantile
 * @param a shape (a > 0); NaN otherwise
 * @param p probability; p <= 0 returns 0, p >= 1 returns +inf, NaN returns NaN
 *
 * Solves log P(a, x) = log p below the median and log Q(a, x) = log(1 − p) above it, by Newton
 * in t = log x (#160). Both residuals are concave in t, so the iteration converges from any
 * start; they are formed in the log, finite for every p down to the smallest subnormal (#214,
 * #223). Relative-accurate down to subnormal answers; 0 when the answer underflows. From
 * a = 1e16 the Wilson-Hilferty value, exact to double there, in constant time (#226).
 */
[[nodiscard]] double gamma_p_inv(double a, double p) noexcept;

/**
 * @brief The shape from which the discrete log-pmfs, and the incomplete-gamma corrections of the
 * Gamma CDF, take Stirling's form. The densities switch earlier: the two entries below.
 */
inline constexpr double STIRLING_PREFACTOR_SHAPE = 20.0;

/**
 * @brief The shape from which log_gamma_prefactor and the Gamma density take Stirling's form (#314)
 *
 * The direct form a·log x − lgamma(a) loses about a·log(a)·ε, 53 ulp of the density at shape 19.
 * From 8 it is not used, so at most about 15 ulp are lost.
 */
inline constexpr double STIRLING_GAMMA_DENSITY_SHAPE = 8.0;

/**
 * @brief Whether the Beta(a, b) density, and Fisher-F's, take Stirling's form (#314)
 *
 * min(a, b)·log(max(a, b)) ≥ 16: the direct form loses about that many ε. One huge shape is enough
 * (Beta(19, 1e15) lost 280 ulp). The first two tests settle most shapes without the logarithm.
 */
[[nodiscard]] inline bool beta_density_uses_stirling(double a, double b) noexcept {
    const double lo = std::min(a, b);
    const double hi = std::max(a, b);
    if (lo >= 8.0)  // 8·log 8 = 16.6
        return true;
    if (lo * (hi - 1.0) < 16.0)  // log(hi) ≤ hi − 1
        return false;
    return lo * std::log(hi) >= 16.0;
}

/**
 * @brief log of x^a·e^{−x}/Γ(a), the incomplete-gamma prefactor and x times the Gamma(a, 1) density
 *
 * Direct below a = STIRLING_GAMMA_DENSITY_SHAPE; from there in Stirling's form,
 * a·(log1p(t) − t) + ½·log(a/2π) − c(a) with t = (x − a)/a, which avoids the a·log x − lgamma(a)
 * cancellation (#166).
 */
[[nodiscard]] double log_gamma_prefactor(double a, double x) noexcept;

/// |t| bound below which log1pmx_series holds its accuracy.
inline constexpr double LOG1PMX_SERIES_LIMIT = 0.5;

/// (atanh(s)/s − 1)/s² = 1/3 + s²/5 + s⁴/7 + … from s2 = s², for |s| ≤ ⅓: seventeen terms.
[[nodiscard]] inline double atanh_series_tail(double s2) noexcept {
    // 1/(2k + 1) for k = 17 down to 1, in Horner order, written out: MSVC does not vectorize a
    // caller's loop around an inner loop (C5002, reason 1106), so a coefficient loop here kept the
    // Beta and Gamma Stirling batches scalar there.
    double poly = (1.0 / 35);
    poly = poly * s2 + (1.0 / 33);
    poly = poly * s2 + (1.0 / 31);
    poly = poly * s2 + (1.0 / 29);
    poly = poly * s2 + (1.0 / 27);
    poly = poly * s2 + (1.0 / 25);
    poly = poly * s2 + (1.0 / 23);
    poly = poly * s2 + (1.0 / 21);
    poly = poly * s2 + (1.0 / 19);
    poly = poly * s2 + (1.0 / 17);
    poly = poly * s2 + (1.0 / 15);
    poly = poly * s2 + (1.0 / 13);
    poly = poly * s2 + (1.0 / 11);
    poly = poly * s2 + (1.0 / 9);
    poly = poly * s2 + (1.0 / 7);
    poly = poly * s2 + (1.0 / 5);
    poly = poly * s2 + (1.0 / 3);
    return poly;
}

/**
 * @brief log1p(t) − t for |t| < ½, without the cancellation of the direct difference
 *
 * 2·atanh(s) − t with s = t/(2 + t): 2s − t = −t·s exactly, so log1p(t) − t =
 * −t·s + 2s³·(1/3 + s²/5 + s⁴/7 + …). |s| ≤ ⅓ there, so the odd series' terms fall at least
 * ninefold and seventeen terms reach s³⁴/35 < 4e-18 relative: one division and a fixed polynomial,
 * 1.7 ulp worst case (the direct log1p(t) − t is 7 ulp on [¼, ½)). Branch-free, so batch loops
 * vectorize it; the scalar log1pmx and the Gamma batch density share it.
 */
[[nodiscard]] inline double log1pmx_series(double t) noexcept {
    const double s = t / (2.0 + t);
    const double s2 = s * s;
    return -t * s + 2.0 * s * s2 * atanh_series_tail(s2);
}

/**
 * @brief ½·log(a/2π) − c(a), the shape-only part of log_gamma_prefactor's Stirling form
 *
 * For a ≥ STIRLING_GAMMA_DENSITY_SHAPE; batch callers hoist it out of their loops.
 */
[[nodiscard]] double log_gamma_prefactor_constant(double a) noexcept;

/**
 * @brief log_gamma_prefactor(a, x) in Stirling's form with the hoisted
 * shape_constant = log_gamma_prefactor_constant(a); for a ≥ STIRLING_GAMMA_DENSITY_SHAPE
 */
[[nodiscard]] double log_gamma_prefactor(double a, double x, double shape_constant) noexcept;

/**
 * @brief log of the Poisson(λ) pmf at a count k ≥ 0 (#172)
 *
 * From k or λ = 20, −D(k, λ) − ½·log(2πk) − c(k), with D the deviance k·log(k/λ) + λ − k and c the
 * Stirling error, so no terms of size k·log k cancel; directly below. λ = 0 gives 0 at k = 0 and
 * −∞ above.
 */
[[nodiscard]] double poisson_log_pmf(double k, double lambda) noexcept;

/**
 * @brief log of C(xa + xb, xa)·pa^xa·(1 − pa)^xb for real counts xa, xb ≥ 0 (#172)
 *
 * The binomial pmf with xa successes and xb failures; with real xb = r and the extra factor
 * r/(xa + r) it is the negative-binomial pmf. From xa + xb = 20, Stirling errors and deviances
 * around the means, carried as double-doubles; directly below. pa = 0 or 1 gives the limits:
 * 0 where the other count is zero, −∞ otherwise.
 */
[[nodiscard]] double binomial_log_pmf(double xa, double xb, double pa) noexcept;
/**
 * @brief binomial_log_pmf with lgamma(xa + 1) and lgamma(fl(xa + xb) + 1) supplied
 *
 * For a batch whose xa is fixed: the first is hoisted, the second can come from one
 * vector_lgamma call over the batch. lgamma_xa_plus_1 is read only where
 * xa < STIRLING_PREFACTOR_SHAPE and lgamma_n_plus_1 only where fl(xa + xb) is; a value that is
 * not read may be anything. Same bits as the three-argument form when the supplied values are
 * detail::lgamma's.
 */
[[nodiscard]] double binomial_log_pmf(double xa, double xb, double pa, double lgamma_xa_plus_1,
                                      double lgamma_n_plus_1) noexcept;
// v3.0.0 additions, in corvus argument order (parameters first, probability
// last). Each solves against whichever of p and 1 - p is the smaller, so a
// single call is accurate on both sides of the median; see corvus.h.

/// Inverse complementary error function: erfc(erfc_inv(y)) = y, y in [0, 2].
/// The probit route with no cancellation: Phi^-1(p) = -sqrt(2) * erfc_inv(2p).
[[nodiscard]] double erfc_inv(double y) noexcept;
/// x with Q(a, x) = q: the Gamma(a, 1) upper-tail quantile.
[[nodiscard]] double gamma_q_inv(double a, double q) noexcept;
/// x with 1 - I_x(a, b) = q. Also 1 - x of the Beta(b, a) quantile at full
/// relative precision (the swap identity), which is how t quantiles use it.
[[nodiscard]] double beta_q_inv(double a, double b, double q) noexcept;

// =============================================================================
// SIMD VECTORIZED SPECIAL FUNCTIONS
// =============================================================================

/**
 * @brief Vectorized error function computation using SIMD optimization
 * @param input Input values
 * @param output Output array for erf(input[i])
 * @param size Number of elements to process
 * @note Automatically selects optimal SIMD implementation based on CPU capabilities
 * @note For small arrays, falls back to scalar implementation to avoid overhead
 */
void vector_erf(std::span<const double> input, std::span<double> output) noexcept;

// NOTE: vector_erfc is intentionally absent.
// The Gaussian CDF batch path uses 0.5*(1 + erf(x/√2)) via vector_erf directly
// (see gaussian.cpp getCumulativeProbabilityBatchUnsafeImpl). No distribution
// batch path calls erfc, so a SIMD erfc primitive has no hot-path target.

// Batch special functions (v3.0.0: corvus-backed). Each hands corvus whole
// spans; where one argument is a constant, the adapter fills it per block on
// the stack (see math_utils.cpp). Sizes must match; mismatched spans are a
// no-op. Hot loops in the distributions call these rather than the scalar
// functions above.

/// out[i] = P(a, x[i]) — Gamma/ChiSquared/Erlang CDF shape.
void vector_gamma_p(double a, std::span<const double> x_values, std::span<double> output) noexcept;
/// out[i] = Q(a, x[i]).
void vector_gamma_q(double a, std::span<const double> x_values, std::span<double> output) noexcept;
/// out[i] = Q(a[i], x) — Poisson CDF shape, P(X <= k) = Q(k + 1, λ).
void vector_gamma_q(std::span<const double> a_values, double x, std::span<double> output) noexcept;
/// out[i] = I_{x[i]}(a, b) — Beta/Binomial/Student-t CDF shape.
void vector_beta_i(std::span<const double> x_values, double a, double b,
                   std::span<double> output) noexcept;
/// out[i] = 1 − I_{x[i]}(a, b); raw corvus::beta_q, the complement of vector_beta_i's kernel.
void vector_beta_q_x(std::span<const double> x_values, double a, double b,
                     std::span<double> output) noexcept;
/// out[i] = I_x(a[i], b[i]) with one x — the discrete CDF shape (Binomial, NegativeBinomial),
/// where the count moves the shapes. Raw corvus::beta_p: the caller applies the edge contract.
void vector_beta_p_shapes(std::span<const double> a_values, std::span<const double> b_values,
                          double x, std::span<double> output) noexcept;
/// out[i] = 1 − I_x(a[i], b[i]) with one x; raw corvus::beta_q.
void vector_beta_q_shapes(std::span<const double> a_values, std::span<const double> b_values,
                          double x, std::span<double> output) noexcept;
/// out[i] = lgamma(in[i]).
void vector_lgamma(std::span<const double> input, std::span<double> output) noexcept;
/// out[i] = lbeta(a[i], b[i]).
void vector_lbeta(std::span<const double> a_values, std::span<const double> b_values,
                  std::span<double> output) noexcept;

/**
 * @brief Check if vectorized operations should be used for given array size
 * @param size Number of elements to process
 * @return true if SIMD vectorization is beneficial for this size
 */
[[nodiscard]] bool should_use_vectorized_math(std::size_t size) noexcept;

/**
 * @brief Get minimum array size threshold for vectorized mathematical operations
 * @return Minimum number of elements where vectorization becomes beneficial
 */
[[nodiscard]] std::size_t vectorized_math_threshold() noexcept;

// =============================================================================
// NUMERICAL INTEGRATION
// =============================================================================

// Catalina concept-syntax fallback removed in v2.0.0 (v2.0.0 requires macOS 13+).
#define LIBSTATS_MATHFUNC_TEMPLATE_1(name) template <MathFunction<double> name>
#define LIBSTATS_MATHFUNC_TEMPLATE_2(name1, name2)                                                 \
    template <MathFunction<double> name1, MathFunction<double> name2>
#define LIBSTATS_CONSTRAINED_NODISCARD [[nodiscard]]

/**
 * @brief Adaptive Simpson's rule for numerical integration
 * @param func Function to integrate
 * @param lower_bound Lower integration bound
 * @param upper_bound Upper integration bound
 * @param tolerance Relative tolerance for convergence
 * @param max_depth Maximum recursion depth
 * @return Integral approximation
 */
LIBSTATS_MATHFUNC_TEMPLATE_1(F)
LIBSTATS_CONSTRAINED_NODISCARD double adaptive_simpson(F&& func, double lower_bound,
                                                       double upper_bound,
                                                       double tolerance = detail::DEFAULT_TOLERANCE,
                                                       int max_depth = 20) noexcept;

/**
 * @brief Gauss-Legendre quadrature for smooth functions
 * @param func Function to integrate
 * @param lower_bound Lower integration bound
 * @param upper_bound Upper integration bound
 * @param n_points Number of quadrature points (8, 16, 32, 64)
 * @return Integral approximation
 */
LIBSTATS_MATHFUNC_TEMPLATE_1(F)
LIBSTATS_CONSTRAINED_NODISCARD double gauss_legendre(F&& func, double lower_bound,
                                                     double upper_bound,
                                                     int n_points = 16) noexcept;

// =============================================================================
// ROOT FINDING AND OPTIMIZATION
// =============================================================================

/**
 * @brief Newton-Raphson method for root finding
 * @param func Function for which to find root
 * @param derivative Derivative of the function
 * @param initial_guess Initial guess for the root
 * @param tolerance Convergence tolerance
 * @param max_iterations Maximum number of iterations
 * @return Root approximation
 */
LIBSTATS_MATHFUNC_TEMPLATE_2(F, DF)
LIBSTATS_CONSTRAINED_NODISCARD double newton_raphson(F&& func, DF&& derivative,
                                                     double initial_guess,
                                                     double tolerance = detail::DEFAULT_TOLERANCE,
                                                     int max_iterations = 100) noexcept;

/**
 * @brief Brent's method for root finding (robust bracketing method)
 * @param func Function for which to find root
 * @param lower_bound Lower bracket (func(lower_bound) and func(upper_bound) must have opposite
 * signs)
 * @param upper_bound Upper bracket
 * @param tolerance Convergence tolerance
 * @param max_iterations Maximum number of iterations
 * @return Root approximation
 */
LIBSTATS_MATHFUNC_TEMPLATE_1(F)
LIBSTATS_CONSTRAINED_NODISCARD double brent_root(F&& func, double lower_bound, double upper_bound,
                                                 double tolerance = detail::DEFAULT_TOLERANCE,
                                                 int max_iterations = 100) noexcept;

/**
 * @brief Golden section search for univariate optimization
 * @param func Function to minimize
 * @param lower_bound Lower search bound
 * @param upper_bound Upper search bound
 * @param tolerance Convergence tolerance
 * @return Minimum location
 */
LIBSTATS_MATHFUNC_TEMPLATE_1(F)
LIBSTATS_CONSTRAINED_NODISCARD double golden_section_search(
    F&& func, double lower_bound, double upper_bound,
    double tolerance = detail::DEFAULT_TOLERANCE) noexcept;

// =============================================================================
// STATISTICAL DISTRIBUTION FUNCTIONS
// =============================================================================

/**
 * @brief Student's t-distribution CDF
 * @param t t-statistic value
 * @param df degrees of freedom (df > 0)
 * @return P(T <= t) where T ~ t(df)
 */
[[nodiscard]] double t_cdf(double t, double df) noexcept;

/**
 * @brief t_cdf(t, df) with the hoisted lbeta_a_half = lbeta(df/2, ½); for batch loops
 */
[[nodiscard]] double t_cdf(double t, double df, double lbeta_a_half) noexcept;

/**
 * @brief Inverse Student's t-distribution CDF (quantile function)
 * @param p probability value in (0, 1)
 * @param df degrees of freedom (df > 0)
 * @return t such that P(T <= t) = p where T ~ t(df)
 */
[[nodiscard]] double inverse_t_cdf(double p, double df) noexcept;

/**
 * @brief Chi-squared distribution CDF
 * @param x value (x >= 0)
 * @param df degrees of freedom (df > 0)
 * @return P(X <= x) where X ~ χ²(df)
 */
[[nodiscard]] double chi_squared_cdf(double x, double df) noexcept;

/**
 * @brief Inverse chi-squared distribution CDF (quantile function)
 * @param p probability value in (0, 1)
 * @param df degrees of freedom (df > 0)
 * @return x such that P(X <= x) = p where X ~ χ²(df)
 */
[[nodiscard]] double inverse_chi_squared_cdf(double p, double df) noexcept;

/**
 * @brief Standard normal distribution CDF
 * @param z z-score value
 * @return P(Z <= z) where Z ~ N(0,1)
 */
[[nodiscard]] double normal_cdf(double z) noexcept;

/**
 * @brief Standard normal CDF from the pre-scaled erf argument w = z/√2.
 *
 * The one place the #49 tail branch lives (#110): ½·erfc(−w) for w < 0, ½·(1 + erf(w))
 * otherwise, on the C library's erf and erfc (why: math_utils.cpp). normal_cdf(z) is this at
 * z·INV_SQRT_2; a caller that already holds w (Gaussian's (x − μ)/(σ√2), LogNormal's (log x −
 * μ)/(σ√2)) calls it directly so that no second scaling rounds.
 */
[[nodiscard]] double normal_cdf_from_erf_arg(double w) noexcept;

/**
 * @brief The left-tail arm of normal_cdf_from_erf_arg alone: ½·erfc(−w).
 *
 * For the batch fixups, which take the vectorized ½·(1 + erf(w)) everywhere and then replace
 * the lanes below their own threshold (w < −1) with this, bit for bit what the scalar path
 * returns there.
 */
[[nodiscard]] double normal_cdf_left_tail(double w) noexcept;

/**
 * @brief Inverse standard normal distribution CDF (quantile function)
 * @param p probability value in (0, 1)
 * @return z such that P(Z <= z) = p where Z ~ N(0,1); finite for every p in (0, 1) (#104)
 */
[[nodiscard]] double inverse_normal_cdf(double p) noexcept;

/**
 * @brief Inverse of the standard normal survival function Q(u) = ½·erfc(u/√2)
 * @param s upper-tail probability in (0, ½]; s ≥ ½ returns 0, s = 0 returns +∞
 * @return u = Φ⁻¹(1 − s) ≥ 0, finite for every s > 0
 *
 * Solved in the erfc domain, so no 1 − s is ever formed: accurate to the |ln s|·2⁻⁵²
 * conditioning law deep into the tail. Serves the tails of inverse_normal_cdf and the
 * HalfNormal and TruncatedNormal quantiles (#158).
 */
[[nodiscard]] double inv_survival_normal(double s) noexcept;

/**
 * @brief inv_survival_normal with the target given as log s
 * @param log_s log of the upper-tail probability; −∞ returns +∞, NaN returns NaN
 * @return u = Φ⁻¹(1 − s) ≥ 0
 *
 * The subnormal branch of inv_survival_normal (Newton on log Q(u)), exposed for a target that
 * is a product or sum formed in log space because the value itself is not representable —
 * TruncatedNormal's p·Z at p = denorm_min (#225). log_s ≥ log(DBL_MIN) forwards to
 * inv_survival_normal(exp(log_s)).
 */
[[nodiscard]] double inv_survival_normal_log(double log_s) noexcept;

/**
 * @brief Starting point for a discrete quantile search: the Cornish-Fisher
 *        normal approximation with the skewness term and a continuity
 *        correction.
 * @param p probability in (0, 1)
 * @return an estimate of the quantile, or `mean` when the moments are
 *         degenerate. Only a guess: discrete_quantile_search() corrects it.
 */
[[nodiscard]] inline double discrete_quantile_guess(double p, double mean, double stddev,
                                                    double skewness) noexcept {
    const double z = inverse_normal_cdf(p);
    const double guess = mean + stddev * (z + skewness * (z * z - 1.0) / 6.0) - 0.5;
    return std::isfinite(guess) ? std::ceil(guess) : mean;
}

/**
 * @brief Smallest integer k in [lo, hi] with qualifies(k), for a predicate that is false up
 *        to some count and true from it on; hi when no k in the range qualifies.
 *
 * Gallops outward from `guess` in doubling steps until the answer is
 * bracketed, then bisects. A guess within one of the answer costs two
 * evaluations; a guess off by d costs O(log d). The result does not depend on
 * the guess.
 */
template <typename Pred>
[[nodiscard]] std::int64_t discrete_first_true(Pred&& qualifies, std::int64_t lo, std::int64_t hi,
                                               double guess) {
    std::int64_t g = lo;
    if (guess >= static_cast<double>(hi))
        g = hi;
    else if (guess > static_cast<double>(lo))
        g = static_cast<std::int64_t>(guess);

    // Invariants once bracketed: !qualifies(below) (or below == lo - 1) and
    // qualifies(above) (or above == hi, unchecked: hi is the answer of last resort).
    std::int64_t below, above;
    if (qualifies(g)) {
        above = g;
        below = lo - 1;
        for (std::int64_t step = 1; above > lo; step *= 2) {
            const std::int64_t c = (above - lo > step) ? above - step : lo;
            if (qualifies(c)) {
                above = c;
            } else {
                below = c;
                break;
            }
        }
    } else {
        below = g;
        above = hi;
        for (std::int64_t step = 1; below < hi; step *= 2) {
            const std::int64_t c = (hi - below > step) ? below + step : hi;
            if (c == hi || qualifies(c)) {
                above = c;
                break;
            }
            below = c;
        }
    }
    while (above - below > 1) {
        const std::int64_t mid = below + (above - below) / 2;
        if (qualifies(mid))
            above = mid;
        else
            below = mid;
    }
    return above;
}

/**
 * @brief Smallest integer k in [lo, hi] with cdf(k) >= p, for a non-decreasing
 *        cdf; hi when no k in the range qualifies. See discrete_first_true.
 */
template <typename Cdf>
[[nodiscard]] std::int64_t discrete_quantile_search(Cdf&& cdf, double p, std::int64_t lo,
                                                    std::int64_t hi, double guess) {
    return discrete_first_true([&](std::int64_t k) { return cdf(k) >= p; }, lo, hi, guess);
}

/**
 * @brief The count quantile, decided on the side of the distribution p lies in
 * @param cdf F(k) = P(X ≤ k), non-decreasing in k
 * @param sf  S(k) = P(X > k), non-increasing in k, formed as the complement itself
 * @return for p ≤ ½ the smallest k in [lo, hi] with cdf(k) ≥ p; for p > ½ the smallest k with
 *         sf(k) ≤ 1 − p, raised to the median count Q(½) if below it; hi when no k in the range
 *         qualifies.
 *
 * For p > ½, 1 − p is exact (Sterbenz) and S(k) carries relative precision, where F(k) is a
 * double next to 1 that resolves the tail only to ε/(1 − p) relative: at p = 1 − 1e-15 the
 * CDF-side test accepted counts with S(k) up to 7% above 1 − p. For p ≤ ½ the result is the
 * cdf search's, unchanged.
 *
 * The two rules disagree where F(k) + S(k) misses 1: with F(k) a few ulp below ½ and S(k) a few
 * ulp below ½ too, Q(½) = k + 1 by the CDF but the survival side gives k just above ½, so the
 * quantile stepped down across the seam. A survival-side count k with F(k) < ½ lies below the
 * median count, which is then the answer: Q stays non-decreasing in p (M1 seam probe).
 */
template <typename Cdf, typename Sf>
[[nodiscard]] std::int64_t discrete_quantile_search(Cdf&& cdf, Sf&& sf, double p, std::int64_t lo,
                                                    std::int64_t hi, double guess) {
    if (p <= 0.5)
        return discrete_quantile_search(cdf, p, lo, hi, guess);
    const double tail = 1.0 - p;  // exact for p in [½, 1]
    const std::int64_t k =
        discrete_first_true([&](std::int64_t c) { return sf(c) <= tail; }, lo, hi, guess);
    if (k >= hi || cdf(k) >= 0.5)
        return k;
    return discrete_quantile_search(cdf, 0.5, k + 1, hi, static_cast<double>(k + 1));
}

// REMOVED in v2.4.0: f_cdf / inverse_f_cdf. They were forward-looking stubs
// pre-staged for an F distribution; FDistribution (#56) ships its own
// tail-steered CDF/quantile (small-side incomplete-beta argument, survival
// form) and deliberately does not use them. The stubs formed 1-y by
// subtraction and inverted through an absolute-tolerance Newton, so keeping
// them beside the correct implementation was a misuse trap. Zero callers at
// removal.

/**
 * @brief Gamma distribution CDF
 * @param x value (x >= 0)
 * @param shape shape parameter (alpha > 0)
 * @param scale scale parameter (beta > 0)
 * @return P(X <= x) where X ~ Gamma(shape, scale)
 */
[[nodiscard]] double gamma_cdf(double x, double shape, double scale) noexcept;

/**
 * @brief Inverse gamma distribution CDF (quantile function)
 * @param p probability value in (0, 1)
 * @param shape shape parameter (alpha > 0)
 * @param scale scale parameter (beta > 0)
 * @return x such that P(X <= x) = p where X ~ Gamma(shape, scale); scale * gamma_p_inv(shape, p)
 */
[[nodiscard]] double gamma_inverse_cdf(double p, double shape, double scale) noexcept;

// empirical_cdf, calculate_quantiles, sample_moments, validate_fitting_data
// promoted to stats::analysis:: in v2.0.0 (API rationalization, D3).
// Use: #include "libstats/stats/analysis/statistical_utilities.h"
//      stats::analysis::empirical_cdf(data)  etc.

// =============================================================================
// GOODNESS-OF-FIT TESTING
// =============================================================================

}  // namespace detail
}  // namespace stats

// Forward declaration
namespace stats {
class DistributionBase;
}

namespace stats {
namespace detail {

/**
 * @brief Kolmogorov-Smirnov test statistic calculation
 * @param data Vector of data to test
 * @param dist Distribution to test against
 * @return KS test statistic; NaN when the data or the CDF at a data point is NaN
 */
[[nodiscard]] double calculate_ks_statistic(const std::vector<double>& data,
                                            const DistributionBase& dist) noexcept;

/**
 * @brief Anderson-Darling test statistic calculation
 * @param data Vector of data to test
 * @param dist Distribution to test against
 * @return AD test statistic; NaN when the data or the CDF at a data point is NaN
 */
[[nodiscard]] double calculate_ad_statistic(const std::vector<double>& data,
                                            const DistributionBase& dist) noexcept;

// =============================================================================
// NUMERICAL STABILITY UTILITIES
// =============================================================================

/**
 * @brief Compute log(1 + exp(x)) with numerical stability
 * @param x Input value
 * @return log(1 + exp(x))
 */
[[nodiscard]] inline double log1pexp(double x) noexcept {
    if (x > detail::LOG1PEXP_LARGE_THRESHOLD) [[likely]] {
        return x;  // exp(x) dominates
    } else if (x > detail::LOG1PEXP_SMALL_THRESHOLD) {
        return std::log1p(std::exp(x));
    } else [[unlikely]] {
        return std::exp(x);  // 1 + exp(x) ≈ 1
    }
}

/**
 * @brief Compute log(exp(x) - 1) with numerical stability
 * @param x Input value (x > 0)
 * @return log(exp(x) - 1)
 */
[[nodiscard]] inline double logexpm1(double x) noexcept {
    if (x > detail::LOG1PEXP_LARGE_THRESHOLD) [[likely]] {
        return x;  // exp(x) dominates
    } else {
        return std::log(std::expm1(x));
    }
}

/**
 * @brief Compute log(x + y) given log(x) and log(y) with numerical stability
 * @param log_x log(x)
 * @param log_y log(y)
 * @return log(x + y)
 */
[[nodiscard]] inline double log_sum_exp(double log_x, double log_y) noexcept {
    if (log_x == log_y) {
        return log_x + detail::LN2;  // also two infinities, whose difference would be NaN
    }
    if (log_x > log_y) [[likely]] {
        return log_x + std::log1p(std::exp(log_y - log_x));
    } else {
        return log_y + std::log1p(std::exp(log_x - log_y));
    }
}

/**
 * @brief Check if a floating-point value is finite and safe for computation
 * @param x Value to check
 * @return true if x is finite and safe
 */
template <typename T>
    requires FloatingPoint<T>
LIBSTATS_CONSTRAINED_NODISCARD constexpr bool is_safe_float(T x) noexcept {
    return std::isfinite(x) && std::abs(x) < detail::MAX_DISTRIBUTION_PARAMETER;
}

/**
 * @brief Clamp value to safe range for floating-point computation
 * @param x Value to clamp
 * @param min_val Minimum allowed value
 * @param max_val Maximum allowed value
 * @return Clamped value; NaN for NaN
 */
template <typename T>
    requires FloatingPoint<T>
LIBSTATS_CONSTRAINED_NODISCARD constexpr T clamp_safe(T x, T min_val, T max_val) noexcept {
    if (std::isnan(x)) [[unlikely]] {
        return x;
    }
    return std::clamp(x, min_val, max_val);
}

/**
 * @brief Safe division with zero checking
 * @param numerator Numerator
 * @param denominator Denominator
 * @param default_value Value to return if denominator is zero
 * @return Safe division result; NaN when either argument is NaN
 */
template <typename T>
    requires FloatingPoint<T>
LIBSTATS_CONSTRAINED_NODISCARD constexpr T safe_divide(T numerator, T denominator,
                                                       T default_value = T{0}) noexcept {
    if (std::isnan(numerator)) {
        return numerator;
    }
    if (std::abs(denominator) < detail::ZERO) {
        return default_value;
    }
    return numerator / denominator;
}

#undef LIBSTATS_MATHFUNC_TEMPLATE_1
#undef LIBSTATS_MATHFUNC_TEMPLATE_2
#undef LIBSTATS_CONSTRAINED_NODISCARD

/**
 * @brief Compute log(sum(exp(x_i))) with numerical stability (LogSumExp)
 * @param values Vector of log values
 * @return log(sum(exp(x_i))); NaN if any value is NaN
 */
[[nodiscard]] inline double log_sum_exp(std::span<const double> values) noexcept {
    if (values.empty())
        return detail::MIN_LOG_PROBABILITY;

    // Find maximum value for numerical stability (max_element would skip a NaN, or keep it)
    double max_val = values[0];
    for (double val : values) {
        if (std::isnan(val))
            return val;
        max_val = std::max(max_val, val);
    }

    // Handle edge case where all values are -inf
    if (std::isinf(max_val) && max_val < 0) {
        return detail::MIN_LOG_PROBABILITY;
    }

    // Compute log(sum(exp(x_i - max_val))) + max_val
    double sum_exp = 0.0;
    for (double val : values) {
        if (std::isfinite(val)) {
            sum_exp += std::exp(val - max_val);
        }
    }

    return detail::safe_log(sum_exp) + max_val;
}

/**
 * @brief Compute stable weighted average in log space
 * @param log_values Vector of log values
 * @param log_weights Vector of log weights
 * @return Weighted average in log space
 */
[[nodiscard]] inline double log_weighted_average(std::span<const double> log_values,
                                                 std::span<const double> log_weights) noexcept {
    if (log_values.size() != log_weights.size() || log_values.empty()) {
        return detail::MIN_LOG_PROBABILITY;
    }

    // Compute log(sum(w_i * v_i)) and log(sum(w_i))
    std::vector<double> log_weighted_values(log_values.size());
    for (std::size_t i = 0; i < log_values.size(); ++i) {
        log_weighted_values[i] = log_values[i] + log_weights[i];
    }

    double log_sum_weighted = log_sum_exp(log_weighted_values);
    double log_sum_weights = log_sum_exp(log_weights);

    return log_sum_weighted - log_sum_weights;
}

}  // namespace detail
}  // namespace stats
