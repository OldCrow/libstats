#include "libstats/distributions/truncated_normal.h"

#include "libstats/common/cpu_detection_fwd.h"
#include "libstats/common/distribution_impl_common.h"  // SIMD + parallel (AQ-7)
#include "libstats/core/dispatch_thresholds.h"
#include "libstats/core/dispatch_utils.h"
#include "libstats/core/math_utils.h"
#include "libstats/core/parallel_batch_fit.h"
#include "portable_fma.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace stats {

namespace {
// PARALLEL and WORK_STEALING run the batch kernel over slices of this many elements (#191).
constexpr std::size_t kBatchSlice = 1024;
}  // namespace

namespace {

// Standard normal pdf φ(z); 0 at ±∞ (the correct limit — avoids inf·0 NaNs
// in the moment terms below).
inline double phi_std(double z) noexcept {
    if (std::isinf(z))
        return detail::ZERO_DOUBLE;
    return detail::INV_SQRT_2PI * std::exp(-detail::HALF * z * z);
}

// z·φ(z) with the ±∞ / underflow guard: once φ(z) underflows to 0, the
// product is 0 regardless of how large z is (prevents inf·0 and huge·0
// artifacts in the raw-moment recursion for extreme finite bounds).
inline double zphi(double z, double pdf) noexcept {
    if (!std::isfinite(z) || pdf == detail::ZERO_DOUBLE)
        return detail::ZERO_DOUBLE;
    return z * pdf;
}

// Standardised moments of ξ = (X − μ)/σ on [α, β]: the mean m = E ξ, the central moments
// c2, c3, c4, and η = E ξ² − 1 (the entropy term). The quadrature also returns log Z and the
// standardised entropy h = H − log σ, formed from its own integral of the density (quad set);
// the closed forms leave those two NaN, the caller keeping its erfc-difference Z.
struct TruncMoments {
    double m, c2, c3, c4, eta;
    double log_z = std::numeric_limits<double>::quiet_NaN();
    double h = std::numeric_limits<double>::quiet_NaN();
    bool quad = false;
};

// ξ = (x − μ)/σ, formed before anything is squared: σ² overflows from σ = 1.3e154 and
// underflows below 1.5e-154, both accepted, and −(x − μ)²/(2σ²) read −0·inf or 0·(−inf) = NaN
// there (TN(1e300, 1e299, 1.1e300, 1.5e300).pdf(1.2e300), TN(0, 1e-170, −1e-170, 1e-170).pdf(0)).
// Where x − μ itself overflows (a finite x and μ of opposite sign near ±DBL_MAX) the halves are
// differenced; halving is exact there.
inline double tn_standardize(double x, double mu, double sigma) noexcept {
    const double d = x - mu;
    if (std::isfinite(d) || !std::isfinite(x))
        return d / sigma;
    return (detail::HALF * x - detail::HALF * mu) / (detail::HALF * sigma);
}

// Closed forms from the raw-moment recursion m_k = (k−1)m_{k−2} + (α^{k−1}φα − β^{k−1}φβ)/Z
// (terms with an infinite bound or an underflowed φ are exactly 0 — zphi). The central
// moments are differences of raw moments of size max(1, m²)^(k/2), so they lose
// (max(1, m²)/c2)^(k/2)·ε: exact to a few ε where the window holds the bulk, garbage where
// the window is narrow or deep in a tail — TN(0, 1, 3, 3.0000001) gave a variance of 3e-8
// (true 8.3e-16) and a kurtosis of 4.5e8 (true −1.2); TN(0, 1, 36, 37) a kurtosis 1.3% off
// (M3). truncnorm_moments below keeps these only where c2 ≥ 0.05·max(1, m²) for the mean,
// variance and entropy, and 0.35·max(1, m²) for the skewness and kurtosis, and integrates
// otherwise.
inline TruncMoments truncnorm_moments_closed(double al, double be, double z) noexcept {
    const double pa = phi_std(al), pb = phi_std(be);
    double t1 = pa - pb;
    double t2 = zphi(al, pa) - zphi(be, pb);
    double t3 = zphi(al, zphi(al, pa)) - zphi(be, zphi(be, pb));
    const double t4 = zphi(al, zphi(al, zphi(al, pa))) - zphi(be, zphi(be, zphi(be, pb)));
    // A nearly symmetric window (α ≈ −β) cancels φ(α) − φ(β) and α²φ(α) − β²φ(β) — the mean
    // and third moment — to the ulp of φ: TN(0, 1, −1.0000001, 1) had its mean of −3.5e-8 to
    // 8e-10 and its skewness to 2e-8. With φ(α)/φ(β) = e^g, g = (β − α)(β + α)/2, both are
    // φ(β)·expm1(g) up to a term that does not cancel; used while |g| ≤ 1, where the plain
    // difference would lose more than a digit.
    if (std::isfinite(al) && std::isfinite(be) && pb > detail::ZERO_DOUBLE) {
        const double g = detail::HALF * (be - al) * (be + al);
        if (std::fabs(g) <= detail::ONE) {
            const double em1 = std::expm1(g);
            t1 = pb * em1;
            t2 = pb * ((al - be) + al * em1);
            t3 = pb * (al * al * em1 - detail::TWO * g);
        }
    }
    const double m1 = t1 / z;
    const double m2 = detail::ONE + t2 / z;
    const double m3 = detail::TWO * m1 + t3 / z;
    const double m4 = detail::THREE * m2 + t4 / z;
    TruncMoments r;
    r.m = m1;
    r.c2 = m2 - m1 * m1;
    r.c3 = m3 - detail::THREE * m1 * m2 + detail::TWO * m1 * m1 * m1;
    r.c4 = m4 - detail::FOUR * m1 * m3 + detail::SIX * m1 * m1 * m2 -
           detail::THREE * m1 * m1 * m1 * m1;
    r.eta = m2 - detail::ONE;
    return r;
}

// 20-point Gauss–Legendre rule on [−1, 1]: nodes ±x_i, weights w_i (mpmath, dps 40).
constexpr double kGaussLegendre20[10][2] = {
    {0.076526521133497333755, 0.1527533871307258507},
    {0.22778585114164507808, 0.14917298647260374679},
    {0.37370608871541956067, 0.14209610931838205133},
    {0.510867001950827098, 0.1316886384491766269},
    {0.63605368072651502545, 0.11819453196151841731},
    {0.74633190646015079261, 0.10193011981724043504},
    {0.83911697182221882339, 0.083276741576704748725},
    {0.91223442825132590587, 0.06267204833410906357},
    {0.96397192727791379127, 0.040601429800386941331},
    {0.99312859918509492479, 0.017614007139152118312},
};

// The moments by quadrature, in central form: the mean from a first pass, then
// ∫ (ξ − m)^k e^{−ξ²/2} dξ summed node by node, so an even central moment is a sum of
// non-negative terms and nothing cancels. A left-tail window is mirrored (ξ → −ξ flips the
// sign of m and c3); a right-tail one is cut at α + 50/α, beyond which the density is below
// e^{−50} of its value at α and the discarded share of c4 is under 2e-16. The range is
// split into segments [c, c + 8/(|c| + 4)]: on each, mapped to t ∈ [−1, 1], the exponent
// varies by λt + μt² with λ ≤ 4 and μ ≤ ½, where the 20-point Gauss–Legendre rule is exact
// to ~1e-26 of the segment's own scale (the integrand is entire; its bound on the Bernstein
// ellipse ρ = 10 is e^{33} against ρ^{−40}). The weights are scaled by e^{r²/2}, r the point
// of highest density in the window, so nothing overflows for an accepted window.
inline TruncMoments truncnorm_moments_quad(double al, double be) noexcept {
    const bool mirror = be <= detail::ZERO_DOUBLE;
    const double lo = mirror ? -be : al;
    double hi = mirror ? -al : be;
    if (lo > detail::ONE)
        hi = std::min(hi, lo + 50.0 / lo);
    else if (!std::isfinite(hi))
        hi = lo + 50.0;
    // Node positions are held as offsets y = ξ − lo: a narrow window far from 0 has its
    // width below the ulp of ξ (at (3, 3.0000001) the nodes rounded to 4e-9 of the width),
    // while offsets carry the width to relative ε. The exponent −(ξ² − r²)/2, r the point of
    // highest density in the window, is −y·(y + 2·lo)/2 with r = lo for a window past 0 and
    // −(y + lo)²/2 for one holding it: no cancellation in either.
    const double width = hi - lo;
    const bool tail = lo > detail::ZERO_DOUBLE;
    // First pass about y0 (0 where the mass sits against the lower bound, else the midpoint):
    // m − y0 is then a sum of same-sign terms of the size of the window's scale.
    const double y0 = lo >= detail::ZERO_DOUBLE ? detail::ZERO_DOUBLE : detail::HALF * width;
    double s0 = detail::ZERO_DOUBLE, s1 = detail::ZERO_DOUBLE;
    auto sweep = [&](auto&& accumulate) {
        double cur = detail::ZERO_DOUBLE;
        while (cur < width) {
            const double w = std::min(8.0 / (std::fabs(lo + cur) + 4.0), width - cur);
            const double mid = cur + detail::HALF * w;
            const double half = detail::HALF * w;
            for (const auto& nw : kGaussLegendre20) {
                for (double sgn : {-detail::ONE, detail::ONE}) {
                    const double y = mid + sgn * half * nw[0];
                    const double e = tail ? y * (y + detail::TWO * lo) : (y + lo) * (y + lo);
                    const double weight = nw[1] * half * std::exp(-detail::HALF * e);
                    accumulate(y, weight);
                }
            }
            cur += w;
        }
    };
    sweep([&](double y, double weight) {
        s0 += weight;
        s1 += weight * (y - y0);
    });
    const double my = y0 + s1 / s0;
    const double m = lo + my;
    const double log_s0 = std::log(s0);
    double s2 = detail::ZERO_DOUBLE, s3 = detail::ZERO_DOUBLE, s4 = detail::ZERO_DOUBLE;
    sweep([&](double y, double weight) {
        const double d = y - my;
        const double d2 = d * d;
        s2 += weight * d2;
        s3 += weight * d2 * d;
        s4 += weight * d2 * d2;
    });
    TruncMoments res;
    res.m = mirror ? -m : m;
    res.c2 = s2 / s0;
    res.c3 = (mirror ? -s3 : s3) / s0;
    res.c4 = s4 / s0;
    res.eta = res.c2 + m * m - detail::ONE;
    // Z and the entropy from the same integral (DH3): s0 is ∫ e^{−(ξ² − r²)/2} over the window,
    // r = lo in a tail and 0 otherwise, so Z = φ(r)·√(2π)·s0. The erfc difference
    // Q(α) − Q(β) loses (|α|·w)⁻¹ of its arguments' rounding on a narrow window — log Z, the
    // log-density and the entropy were off by 8.6e-10 at (20, 20 + 1.41e-6) and 1.3e-9 at
    // (37, 37 + 1e-6). With E ξ² = c2 + m², H − log σ = ½log(2π) + log Z + ½E ξ² is
    //   log s0 + ½c2 + ½·my·(my + 2·lo)   in a tail (m² − lo² taken as a product),
    //   log s0 + ½(c2 + m²)                otherwise,
    // sums of terms that do not cancel.
    res.quad = true;
    if (tail) {
        res.log_z = log_s0 - detail::HALF * lo * lo - detail::HALF_LN_2PI;
        res.h = log_s0 + detail::HALF * res.c2 + detail::HALF * my * (my + detail::TWO * lo);
    } else {
        res.log_z = log_s0 - detail::HALF_LN_2PI;
        res.h = log_s0 + detail::HALF * (res.c2 + m * m);
    }
    return res;
}

// The closed forms are kept where c2 ≥ ratio·max(1, m²). The k-th central moment loses
// (max(1, m²)/c2)^(k/2)·ε, so the switch the mean and variance need (0.05: ≤ 20ε in c2) is
// too loose for the skewness and kurtosis: the kurtosis took up to 8e-13 absolute just above
// it (DH3: (−1.5, −0.5513) at c2/m² = 0.07; 2.1e-12 relative at (−3, −1.23396)). Against
// mpmath on 600 random windows the quadrature holds both to 1e-14 absolute up to c2/m² = 0.35
// and the closed forms do better past it (the quadrature's error grows with the window), so
// the third and fourth moments switch there.
constexpr double kMomentClosedRatio = 0.05;
constexpr double kHigherMomentClosedRatio = 0.35;

inline TruncMoments truncnorm_moments(double al, double be, double z,
                                      double closed_ratio = kMomentClosedRatio) noexcept {
    const TruncMoments cm = truncnorm_moments_closed(al, be, z);
    // The quadrature needs the bound the mass sits against to be finite; a window with its
    // only finite bound on the far side of 0 holds the bulk (c2 ≥ 0.36), so this is a guard,
    // not a route.
    const bool quad_possible = std::isfinite(be <= detail::ZERO_DOUBLE ? be : al);
    if (!quad_possible || cm.c2 >= closed_ratio * std::max(detail::ONE, cm.m * cm.m))
        return cm;
    return truncnorm_moments_quad(al, be);
}

// Clamp to [0,1] with explicit branches so NaN passes through unchanged
// (std::clamp/min/max would convert NaN to a bound — a #103 clamp escape).
inline double clamp01(double c) noexcept {
    if (c < detail::ZERO_DOUBLE)
        return detail::ZERO_DOUBLE;
    if (c > detail::ONE)
        return detail::ONE;
    return c;
}

// Near-lower-bound band: within d = (x−a)/σ of the bound such that
// |α|·d ≤ 1/4, every difference-form regime below subtracts two
// independently rounded normal-CDF pieces whose absolute rounding error
// does not shrink with the vanishing true numerator — relative error
// reaches ~0.45 at a+1ulp (v2.4.0 sweep finding). Inside the band the
// numerator is evaluated directly by truncnorm_cdf_near_lower; at the band
// edge the difference forms are still good to a few ε (their term scale is
// ≥ φ(α)·d/ε there), so the handoff is seamless. Non-finite α or d (a or
// α = −∞) makes the product +∞/NaN and the predicate false, which is the
// intended routing — an infinite lower bound has no near-bound band.
inline bool truncnorm_near_lower_band(double d, double alpha) noexcept {
    return d * std::max(detail::ONE, std::fabs(alpha)) <= 0.25;
}

// Just outside the band — within 2^-40 of its edge — the difference form is floored at the
// band's value at the edge (the CDF) or its inverse (the quantile): both sides are accurate to
// a few ε, so the handoff could step down by an ulp or two (TN(0, 1, 0, ∞).F(0.25 + 1 ulp) <
// F(0.25); the quantile at (−1, ∞), (2, ∞), (√3, ∞), (0.742, ∞)), and the monotone contract
// is restored by the floor at the cost of one series sum in a 1e-12-wide sliver. Beyond the
// sliver the true function has moved by ≫ ε·F, so no floor is needed. The batch kernel routes
// sliver lanes through the scalar kernel, keeping them bit-identical to it.
inline bool truncnorm_near_lower_band_or_sliver(double d, double alpha) noexcept {
    return d * std::max(detail::ONE, std::fabs(alpha)) <= 0.25 * (detail::ONE + 0x1p-40);
}

// Scaled CDF numerator via the probabilists'-Hermite expansion
//   S(d, α) = (Φ(α+d) − Φ(α)) / φ(α) = Σ_{n≥1} Tₙ,  Tₙ = (−1)^{n−1} He_{n−1}(α) dⁿ/n!,
// He_{k+1} = α·He_k − k·He_{k−1}. d is formed from x−a, which is exact for
// x this close to a (Sterbenz), so the sum carries full relative precision:
// S lies in [0.75d, 1.3d] throughout the band, so no term cancels against
// the sum and the rounding error is a few ε.
//
// Stopping rule: two consecutive terms both ≤ τ = 1e-17·|sum|. One term
// alone is not evidence — He_{n−1}(α) = 0 exactly when α is a root of a
// Hermite polynomial (0, ±1, ±√3, ±0.742, ±2.334, …), and the series then
// stopped after the linear term with a relative error of d²/6 (1e-2 at
// α = 0, d = 1/4). Consecutive Hermite polynomials share no root, and the
// recurrence bounds every later term by the two before it:
//   |T_{m+2}| ≤ (|α|d/(m+2))·|T_{m+1}| + (m·d²/((m+1)(m+2)))·|T_m|
//            ≤ 0.094·max(|T_m|, |T_{m+1}|)   for |α|d ≤ 1/4, d ≤ 1/4, m ≥ 1,
// so once two consecutive terms are ≤ τ the whole tail is ≤ 0.21·τ: the
// truncation error is below 2.1e-18 relative, whatever α is. ~20 terms
// reach it at the band edge; the 64-term cap is unreachable slack.
inline double truncnorm_hermite_sum(double d, double alpha) noexcept {
    double hkm1 = detail::ONE;   // He_0(α)
    double hk = alpha;           // He_1(α)
    double dn = d;               // dⁿ/n! at n = 1
    double sum = dn;             // n = 1 term: He_0 · d
    double prev = dn;            // |T_{n−1}|
    double sign = -detail::ONE;  // sign of the n = 2 term
    for (int n = 2; n <= 64; ++n) {
        dn *= d / static_cast<double>(n);
        const double term = sign * hk * dn;
        sum += term;
        const double tau = std::fabs(sum) * 1e-17;
        const double abs_term = std::fabs(term);
        if (abs_term <= tau && prev <= tau)
            break;
        prev = abs_term;
        const double hn = alpha * hk - static_cast<double>(n - 1) * hkm1;  // He_n
        hkm1 = hk;
        hk = hn;
        sign = -sign;
    }
    return sum;
}

// Normal tail pieces with the erfc argument u/√2 carried to two doubles. An error of δ relative
// in u/√2 moves erfc by u²·δ relative: a constant error in every Z, and so in every F, of a
// window far out. detail::INV_SQRT_2 (1.0/SQRT_2) is one ulp below the double nearest 1/√2, so
// ½·erfc(u·INV_SQRT_2) read 1.4e-13 high at u = 30 (TN(0, 0.5, 15, ∞) and TN(0, 1e-3, 0.037, ∞)
// 1.18e-13 off near the bound); rounded correctly it is still 3.4e-14 at u = 30 and 8.8e-14 at
// u = 37, while std::erfc itself is within half an ulp there.
constexpr double kInvSqrt2Hi = 0x1.6a09e667f3bcdp-1;    // 1/√2, correctly rounded
constexpr double kInvSqrt2Lo = -4.833646656726457e-17;  // 1/√2 − kInvSqrt2Hi
constexpr double kTwoOverSqrtPi = 1.1283791670955126;   // 2/√π

struct SplitArg {
    double hi, lo;
};

// u/√2 = hi + lo to ~2^-104 relative: the residual of the product spelled as an fma.
inline SplitArg div_sqrt2(double u) noexcept {
    const double hi = u * kInvSqrt2Hi;
    return {hi, detail::fma_portable(u, kInvSqrt2Hi, -hi) + u * kInvSqrt2Lo};
}

// Q(u) = ½·erfc(u/√2), from erfc(hi + lo) = erfc(hi) − lo·(2/√π)·e^{−hi²} (the next term is
// O(lo²·hi), below 1e-28 relative). Exact 0 and 1 at ±∞.
inline double normal_q(double u) noexcept {
    if (!std::isfinite(u))
        return detail::HALF * std::erfc(u * detail::INV_SQRT_2);
    const SplitArg z = div_sqrt2(u);
    return detail::HALF * (std::erfc(z.hi) - z.lo * kTwoOverSqrtPi * std::exp(-z.hi * z.hi));
}

// erfcx(z) = e^{z²}·erfc(z) for z = hi + lo ≥ 0. Below 26 from erfc and e^{hi²}, hi² split
// exactly (hi² = P + P_lo) so that e^{hi²} = e^P·(1 + P_lo) carries no rounding of its
// exponent, and the low part through erfcx'(z) = 2z·erfcx(z) − 2/√π. From 26, where erfc nears
// underflow, the asymptotic series (1/(z√π))·Σ_k (−1)^k·(2k − 1)!!/(2z²)^k, whose eighth term
// is below 2e-18 there; its log-derivative is −(1/z)(1 + O(z⁻²)), so the low part enters as
// the factor 1 − lo/hi (2z·erfcx − 2/√π cancels to nothing there, and is ∞·0 once z² overflows).
inline double erfcx_split(SplitArg z) noexcept {
    if (z.hi < 26.0) {
        const double p = z.hi * z.hi;
        const double p_lo = detail::fma_portable(z.hi, z.hi, -p);
        const double e = std::erfc(z.hi) * std::exp(p) * (detail::ONE + p_lo);
        return e + z.lo * (detail::TWO * z.hi * e - kTwoOverSqrtPi);
    }
    const double r = detail::HALF / (z.hi * z.hi);
    double term = detail::ONE;
    double sum = detail::ONE;
    for (int k = 1; k < 10; ++k) {
        term *= -r * static_cast<double>(2 * k - 1);
        sum += term;
        if (std::fabs(term) < std::numeric_limits<double>::epsilon() * sum)
            break;
    }
    return sum / (z.hi * detail::SQRT_PI) * (detail::ONE - z.lo / z.hi);
}

// Q(u)/Q(v) for u ≥ v ≥ 0, with w = u − v formed by the caller from the inputs:
// e^{−w(u + v)/2}·erfcx(u/√2)/erfcx(v/√2), one exponential of the result's own log, so that a
// ratio of two subnormal or underflowed tails stays a normal double where it is one.
inline double normal_q_ratio(double u, double v, double w) noexcept {
    const double rx = erfcx_split(div_sqrt2(u)) / erfcx_split(div_sqrt2(v));
    return std::exp(std::log(rx) - detail::HALF * w * (u + v));
}

// φ(α)/Z: the factor that turns S(d, α) into the CDF. The same expression in
// the CDF and the quantile keeps F(Q(p)) a round trip at the ulp level. φ(α)
// stays representable at the bound the mass sits against (the factory rejects
// windows whose Z — of the same exp scale — underflows); at the other bound it
// need not, and truncnorm_lower_band_scale takes over.
// α² is split exactly (α² = P + P_lo): e^{−α²/2} rounded from one product carried
// α²/2·ε relative, 5e-14 at α = 30.
inline double truncnorm_band_scale(double alpha, double inv_z) noexcept {
    const double p = alpha * alpha;
    const double p_lo = detail::fma_portable(alpha, alpha, -p);
    return detail::INV_SQRT_2PI *
           (std::exp(-detail::HALF * p) * (detail::ONE - detail::HALF * p_lo)) * inv_z;
}

// φ(α)/Z for the CDF's band, given the window's other bound β and width w = (b − a)/σ. Where
// e^{−α²/2} nears underflow (|α| > 37, with |β| < |α|) the factory's guarantee does not reach
// it: the lower band of a left-tail window and, through the reflection, the upper band of a
// right-tail one (TN(0, 1, 30, 40).S(39.999) = 3e-154 read 0, φ(40) = 1.5e-348). There it is
// φ(β)/Z·e^{w(β + α)/2}, the other bound's scale times the density ratio, whose exponent is
// the result's own log and carries a few ε of it.
inline double truncnorm_lower_band_scale(double alpha, double beta, double w,
                                         double inv_z) noexcept {
    if (std::fabs(alpha) > 37.0 && std::fabs(beta) < std::fabs(alpha))
        return std::exp(detail::HALF * w * (beta + alpha)) * truncnorm_band_scale(beta, inv_z);
    return truncnorm_band_scale(alpha, inv_z);
}

inline double truncnorm_cdf_near_lower(double d, double alpha, double scale) noexcept {
    return clamp01(scale * truncnorm_hermite_sum(d, alpha));
}

// d with S(d, α) = t, for a target inside the band: Newton on S, whose
// derivative is S'(d) = e^{−αd − d²/2} in closed form. S(d) = d − αd²/2 + …,
// so d₀ = t·(1 + αt/2) starts within O((αt)²) ≤ 1/16 relative and the
// quadratic iteration reaches an ulp in ≤ 4 steps; the loop stops on a step
// below 2^-53·d (the 8-step cap is slack). Each S evaluation is accurate to a
// few ε and the Newton correction is the exact residual over the exact
// derivative, so the returned d carries the same few-ε relative error as S.
inline double truncnorm_band_invert(double t, double alpha) noexcept {
    double d = t * (detail::ONE + detail::HALF * alpha * t);
    if (!(d > detail::ZERO_DOUBLE))
        d = t;
    for (int i = 0; i < 8; ++i) {
        const double f = truncnorm_hermite_sum(d, alpha) - t;
        const double step = f * std::exp(alpha * d + detail::HALF * d * d);  // f / S'(d)
        d -= step;
        if (!(d > detail::ZERO_DOUBLE)) {
            d = t;  // cannot happen for a target inside the band; keep the iteration finite
            continue;
        }
        if (std::fabs(step) <= 0x1p-53 * d)
            break;
    }
    return d;
}

// Regime-split scalar CDF (single source of truth: the scalar method, the
// batch scalar kernel, the batch per-lane fixups, and the parallel lambdas
// all call this, so every path is expression-identical).
inline double truncnorm_cdf_scalar(double x, double mu, double sigma, double a, double b,
                                   double alpha, double q_alpha, double phi_alpha, double erf_alpha,
                                   double inv_z, double half_inv_z) noexcept {
    if (x <= a)
        return detail::ZERO_DOUBLE;  // exact, also covers x = −∞
    if (x >= b)
        return detail::ONE;  // exact, also covers x = +∞
    double floor = detail::ZERO_DOUBLE;
    const double d_lower = (x - a) / sigma;
    if (truncnorm_near_lower_band_or_sliver(d_lower, alpha)) {
        const double scale =
            truncnorm_lower_band_scale(alpha, (b - mu) / sigma, (b - a) / sigma, inv_z);
        if (truncnorm_near_lower_band(d_lower, alpha))
            return truncnorm_cdf_near_lower(d_lower, alpha, scale);
        const double d_edge = 0.25 / std::max(detail::ONE, std::fabs(alpha));
        floor = truncnorm_cdf_near_lower(d_edge, alpha, scale);
    }
    const double xi = (x - mu) / sigma;
    double f;
    if (alpha >= detail::ZERO_DOUBLE) {
        // Whole window in the right tail (ξ ≥ α ≥ 0): survival difference
        // Q(α) − Q(ξ) — small same-scale erfc quantities, well-conditioned.
        f = clamp01((q_alpha - normal_q(xi)) * inv_z);
    } else if (xi <= detail::ZERO_DOUBLE) {
        // Left half (α ≤ ξ ≤ 0): reflected erfc difference Φ(ξ) − Φ(α).
        const double phi_xi = normal_q(-xi);
        const double beta = (b - mu) / sigma;
        if (phi_xi < std::numeric_limits<double>::min() && beta <= detail::ZERO_DOUBLE) {
            // Φ(ξ) subnormal or underflowed in a left-tail window: Z is a normal double and F
            // need not be tiny (TN(2, 1, −∞, −28) at x = −37.3: F = 1e-140, read 0; at −36.1,
            // 4.5e-8 off). F = R(ξ, β)·(1 − R(α, ξ))·Φ(β)/Z with R(s, t) = Φ(s)/Φ(t), each
            // ratio formed from scaled tails (normal_q_ratio); R(α, ξ) = 0 for α = −∞, and is
            // below e^{−1/4} outside the near-lower band, so 1 − R keeps its bits.
            const double r_xi = normal_q_ratio(-xi, -beta, (b - x) / sigma);
            const double r_alpha =
                std::isinf(alpha) ? detail::ZERO_DOUBLE : normal_q_ratio(-alpha, -xi, d_lower);
            f = clamp01(r_xi * (detail::ONE - r_alpha) * (normal_q(-beta) * inv_z));
        } else {
            f = clamp01((phi_xi - phi_alpha) * inv_z);
        }
    } else {
        // Straddling lane (α < 0 < ξ): erf difference — both arguments benign,
        // and the expression matches the batch vector_erf chain term-for-term.
        f = clamp01((std::erf(xi * detail::INV_SQRT_2) - erf_alpha) * half_inv_z);
    }
    return f < floor ? floor : f;
}

// Regime-split quantile core (see the header's Quantile notes). p ∈ (0,1)
// is guaranteed by the callers. Both targets are formed as SUMS of
// non-negative quantities (q_low + s_high = 1 identically), and whichever
// half-target is ≤ ½ is inverted in the erfc/survival domain — no cancelled
// difference is ever reconstructed.
//
// Near either bound the sums below lose what the band expansion keeps: at
// α = 0, Φ(α) + p·Z rounds p·Z = 5e-16 to the half-ulp of ½ and the quantile
// at p = 1e-15 came back 1.6e-3 relative off. So a target inside the
// near-bound band — p ≤ F(a + σ·d_max), decided by the same S(d_max, α) the
// CDF uses — is inverted on the band expansion instead, and a target within
// the mirror-image band at the upper bound (1 − p ≤ the reflected window's
// F, with 1 − p exact for p ≥ ½) likewise, since the window (−b, −a) has
// lower bound −β. S(d) ≤ e^{1/4}·d < 1.3d screens most targets out before
// the series is summed.
inline double truncnorm_quantile_core(double p, double mu, double sigma, double a, double b,
                                      double alpha, double beta, double phi_alpha, double q_beta,
                                      double z, double inv_z) noexcept {
    // Floors from the band inversions at their edges, for a target within 2^-40 of an edge
    // (see truncnorm_near_lower_band_or_sliver).
    double x_floor = a, x_ceil = b;
    const double w = (b - a) / sigma;
    if (std::isfinite(alpha)) {
        const double scale = truncnorm_lower_band_scale(alpha, beta, w, inv_z);
        const double d_max = 0.25 / std::max(detail::ONE, std::fabs(alpha));
        if (p <= scale * 1.3 * d_max) {
            const double p_edge = scale * truncnorm_hermite_sum(d_max, alpha);
            if (p <= p_edge) {
                double x = a + sigma * truncnorm_band_invert(p / scale, alpha);
                if (x > b)
                    x = b;
                return x;
            }
            if (p <= p_edge * (detail::ONE + 0x1p-40))
                x_floor = a + sigma * truncnorm_band_invert(p_edge / scale, alpha);
        }
    }
    if (std::isfinite(beta)) {
        const double q = detail::ONE - p;
        const double scale = truncnorm_lower_band_scale(-beta, -alpha, w, inv_z);
        const double d_max = 0.25 / std::max(detail::ONE, std::fabs(beta));
        if (q <= scale * 1.3 * d_max) {
            const double q_edge = scale * truncnorm_hermite_sum(d_max, -beta);
            if (q <= q_edge) {
                double x = b - sigma * truncnorm_band_invert(q / scale, -beta);
                if (x < a)
                    x = a;
                return x;
            }
            if (q <= q_edge * (detail::ONE + 0x1p-40))
                x_ceil = b - sigma * truncnorm_band_invert(q_edge / scale, -beta);
        }
    }
    const double q_low = phi_alpha + p * z;                // Φ target from below
    const double s_high = q_beta + (detail::ONE - p) * z;  // survival target from above
    // A target below DBL_MIN is inverted from its log: the product p·Z (Φ(α) = 0 for an
    // infinite or underflowed lower bound) rounds to 0 at p = denorm_min for Z ≤ ½, and
    // inv_survival_normal(0) was NaN (#225); as a subnormal it carries only a few bits.
    // log p + log Z is exact to an ulp either way. With Φ(α) > 0 (then itself subnormal)
    // the sum is what it is and its log is taken directly. Same for the survival target.
    constexpr double dbl_min = std::numeric_limits<double>::min();
    double xi;
    if (q_low <= s_high) {
        if (q_low < dbl_min) {
            const double log_q =
                phi_alpha == detail::ZERO_DOUBLE ? std::log(p) + std::log(z) : std::log(q_low);
            xi = -detail::inv_survival_normal_log(log_q);
        } else {
            xi = -detail::inv_survival_normal(q_low);
        }
    } else {
        if (s_high < dbl_min) {
            const double log_s =
                q_beta == detail::ZERO_DOUBLE ? std::log1p(-p) + std::log(z) : std::log(s_high);
            xi = detail::inv_survival_normal_log(log_s);
        } else {
            xi = detail::inv_survival_normal(s_high);
        }
    }
    double x = mu + sigma * xi;
    if (x < x_floor)
        x = x_floor;
    if (x > x_ceil)
        x = x_ceil;
    return x;
}

}  // namespace

//==============================================================================
// 1. CONSTRUCTORS AND DESTRUCTOR
//==============================================================================

TruncatedNormalDistribution::TruncatedNormalDistribution(double mean, double standardDeviation,
                                                         double lowerBound, double upperBound)
    : DistributionBase(),
      mean_(mean),
      standardDeviation_(standardDeviation),
      lowerBound_(lowerBound),
      upperBound_(upperBound) {
    validateParameters(mean, standardDeviation, lowerBound, upperBound);
    updateCacheUnsafe();
}

TruncatedNormalDistribution::TruncatedNormalDistribution(const TruncatedNormalDistribution& other)
    : DistributionBase(other) {
    std::shared_lock<std::shared_mutex> lock(other.cache_mutex_);
    mean_ = other.mean_;
    standardDeviation_ = other.standardDeviation_;
    lowerBound_ = other.lowerBound_;
    upperBound_ = other.upperBound_;
    alpha_ = other.alpha_;
    beta_ = other.beta_;
    z_ = other.z_;
    logZ_ = other.logZ_;
    phiAlpha_ = other.phiAlpha_;
    qAlpha_ = other.qAlpha_;
    qBeta_ = other.qBeta_;
    erfAlpha_ = other.erfAlpha_;
    phiBeta_ = other.phiBeta_;
    erfNegBeta_ = other.erfNegBeta_;
    invZ_ = other.invZ_;
    halfInvZ_ = other.halfInvZ_;
    logSigma_ = other.logSigma_;
    invSigmaSqrt2_ = other.invSigmaSqrt2_;
    logPdfNormConst_ = other.logPdfNormConst_;
    distMean_ = other.distMean_;
    distVariance_ = other.distVariance_;
    delta_ = other.delta_;
    eta_ = other.eta_;
    atomicMean_.store(mean_, std::memory_order_release);
    atomicStandardDeviation_.store(standardDeviation_, std::memory_order_release);
    atomicLowerBound_.store(lowerBound_, std::memory_order_release);
    atomicUpperBound_.store(upperBound_, std::memory_order_release);
}

TruncatedNormalDistribution& TruncatedNormalDistribution::operator=(
    const TruncatedNormalDistribution& other) {
    if (this != &other) {
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        mean_ = other.mean_;
        standardDeviation_ = other.standardDeviation_;
        lowerBound_ = other.lowerBound_;
        upperBound_ = other.upperBound_;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        atomicParamsValid_.store(false, std::memory_order_release);
        updateCacheUnsafe();
    }
    return *this;
}

TruncatedNormalDistribution::TruncatedNormalDistribution(
    TruncatedNormalDistribution&& other) noexcept
    : DistributionBase(std::move(other)) {
    mean_ = other.mean_;
    standardDeviation_ = other.standardDeviation_;
    lowerBound_ = other.lowerBound_;
    upperBound_ = other.upperBound_;
    alpha_ = other.alpha_;
    beta_ = other.beta_;
    z_ = other.z_;
    logZ_ = other.logZ_;
    phiAlpha_ = other.phiAlpha_;
    qAlpha_ = other.qAlpha_;
    qBeta_ = other.qBeta_;
    erfAlpha_ = other.erfAlpha_;
    phiBeta_ = other.phiBeta_;
    erfNegBeta_ = other.erfNegBeta_;
    invZ_ = other.invZ_;
    halfInvZ_ = other.halfInvZ_;
    logSigma_ = other.logSigma_;
    invSigmaSqrt2_ = other.invSigmaSqrt2_;
    logPdfNormConst_ = other.logPdfNormConst_;
    distMean_ = other.distMean_;
    distVariance_ = other.distVariance_;
    delta_ = other.delta_;
    eta_ = other.eta_;
    other.mean_ = detail::ZERO_DOUBLE;
    other.standardDeviation_ = detail::ONE;
    other.lowerBound_ = -std::numeric_limits<double>::infinity();
    other.upperBound_ = std::numeric_limits<double>::infinity();
    other.cache_valid_ = false;
    other.cacheValidAtomic_.store(false, std::memory_order_release);
    atomicMean_.store(mean_, std::memory_order_release);
    atomicStandardDeviation_.store(standardDeviation_, std::memory_order_release);
    atomicLowerBound_.store(lowerBound_, std::memory_order_release);
    atomicUpperBound_.store(upperBound_, std::memory_order_release);
}

TruncatedNormalDistribution& TruncatedNormalDistribution::operator=(
    TruncatedNormalDistribution&& other) noexcept {
    if (this != &other) {
        // Both locks, as copy-assignment takes, in std::lock order; the source is written, so
        // exclusively (#184).
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::unique_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        mean_ = other.mean_;
        standardDeviation_ = other.standardDeviation_;
        lowerBound_ = other.lowerBound_;
        upperBound_ = other.upperBound_;
        other.mean_ = detail::ZERO_DOUBLE;
        other.standardDeviation_ = detail::ONE;
        other.lowerBound_ = -std::numeric_limits<double>::infinity();
        other.upperBound_ = std::numeric_limits<double>::infinity();

        cache_valid_ = false;
        other.cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        other.cacheValidAtomic_.store(false, std::memory_order_release);
        atomicParamsValid_.store(false, std::memory_order_release);
        updateCacheUnsafe();
    }
    return *this;
}

//==============================================================================
// 2. PRIVATE FACTORY METHODS
//==============================================================================

TruncatedNormalDistribution TruncatedNormalDistribution::createUnchecked(
    double mean, double standardDeviation, double lowerBound, double upperBound) noexcept {
    return TruncatedNormalDistribution(mean, standardDeviation, lowerBound, upperBound, true);
}

TruncatedNormalDistribution::TruncatedNormalDistribution(double mean, double standardDeviation,
                                                         double lowerBound, double upperBound,
                                                         bool /*bypassValidation*/) noexcept
    : DistributionBase(),
      mean_(mean),
      standardDeviation_(standardDeviation),
      lowerBound_(lowerBound),
      upperBound_(upperBound) {
    updateCacheUnsafe();
}

//==============================================================================
// 3. PARAMETER GETTERS AND SETTERS
//==============================================================================

namespace {
// Shared body for the four single-parameter setters: validation must see the
// NEW candidate value alongside the OTHER current values inside the same
// critical section (NEW-TS-3 pattern from gaussian.cpp).
}  // namespace

void TruncatedNormalDistribution::setMu(double mean) {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(mean, standardDeviation_, lowerBound_, upperBound_);
    mean_ = mean;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void TruncatedNormalDistribution::setSigma(double standardDeviation) {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(mean_, standardDeviation, lowerBound_, upperBound_);
    standardDeviation_ = standardDeviation;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void TruncatedNormalDistribution::setLowerBound(double lowerBound) {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(mean_, standardDeviation_, lowerBound, upperBound_);
    lowerBound_ = lowerBound;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void TruncatedNormalDistribution::setUpperBound(double upperBound) {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(mean_, standardDeviation_, lowerBound_, upperBound);
    upperBound_ = upperBound;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void TruncatedNormalDistribution::setParameters(double mean, double standardDeviation,
                                                double lowerBound, double upperBound) {
    validateParameters(mean, standardDeviation, lowerBound, upperBound);
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    mean_ = mean;
    standardDeviation_ = standardDeviation;
    lowerBound_ = lowerBound;
    upperBound_ = upperBound;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

double TruncatedNormalDistribution::getMean() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    if (!cache_valid_) {
        lock.unlock();
        std::unique_lock<std::shared_mutex> ulock(cache_mutex_);
        if (!cache_valid_)
            updateCacheUnsafe();
        return distMean_;  // snapshot + early return under unique_lock
    }
    return distMean_;
}

double TruncatedNormalDistribution::getVariance() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    if (!cache_valid_) {
        lock.unlock();
        std::unique_lock<std::shared_mutex> ulock(cache_mutex_);
        if (!cache_valid_)
            updateCacheUnsafe();
        return distVariance_;  // snapshot + early return under unique_lock
    }
    return distVariance_;
}

double TruncatedNormalDistribution::getSkewness() const {
    double al, be, z;
    withCacheSnapshot([&] {
        al = alpha_;
        be = beta_;
        z = z_;
    });
    const TruncMoments mo = truncnorm_moments(al, be, z, kHigherMomentClosedRatio);
    return mo.c3 / (mo.c2 * std::sqrt(mo.c2));
}

double TruncatedNormalDistribution::getKurtosis() const {
    double al, be, z;
    withCacheSnapshot([&] {
        al = alpha_;
        be = beta_;
        z = z_;
    });
    const TruncMoments mo = truncnorm_moments(al, be, z, kHigherMomentClosedRatio);
    return mo.c4 / (mo.c2 * mo.c2) - detail::THREE;  // excess kurtosis
}

double TruncatedNormalDistribution::getNormalizationConstant() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    if (!cache_valid_) {
        lock.unlock();
        std::unique_lock<std::shared_mutex> ulock(cache_mutex_);
        if (!cache_valid_)
            updateCacheUnsafe();
        return z_;
    }
    return z_;
}

//==============================================================================
// 4. RESULT-BASED SETTERS
//==============================================================================

VoidResult TruncatedNormalDistribution::trySetMu(double mean) noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateTruncatedNormalParameters(mean, standardDeviation_, lowerBound_, upperBound_);
    if (v.isError())
        return v;
    if (!isWindowRepresentable(mean, standardDeviation_, lowerBound_, upperBound_)) {
        return VoidResult::makeError(ValidationError::InvalidRange,
                                     "Truncation window too deep in the tail: Z underflows");
    }
    mean_ = mean;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult TruncatedNormalDistribution::trySetSigma(double standardDeviation) noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateTruncatedNormalParameters(mean_, standardDeviation, lowerBound_, upperBound_);
    if (v.isError())
        return v;
    if (!isWindowRepresentable(mean_, standardDeviation, lowerBound_, upperBound_)) {
        return VoidResult::makeError(ValidationError::InvalidRange,
                                     "Truncation window too deep in the tail: Z underflows");
    }
    standardDeviation_ = standardDeviation;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult TruncatedNormalDistribution::trySetLowerBound(double lowerBound) noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateTruncatedNormalParameters(mean_, standardDeviation_, lowerBound, upperBound_);
    if (v.isError())
        return v;
    if (!isWindowRepresentable(mean_, standardDeviation_, lowerBound, upperBound_)) {
        return VoidResult::makeError(ValidationError::InvalidRange,
                                     "Truncation window too deep in the tail: Z underflows");
    }
    lowerBound_ = lowerBound;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult TruncatedNormalDistribution::trySetUpperBound(double upperBound) noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateTruncatedNormalParameters(mean_, standardDeviation_, lowerBound_, upperBound);
    if (v.isError())
        return v;
    if (!isWindowRepresentable(mean_, standardDeviation_, lowerBound_, upperBound)) {
        return VoidResult::makeError(ValidationError::InvalidRange,
                                     "Truncation window too deep in the tail: Z underflows");
    }
    upperBound_ = upperBound;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult TruncatedNormalDistribution::trySetParameters(double mean, double standardDeviation,
                                                         double lowerBound,
                                                         double upperBound) noexcept {
    auto v = validateTruncatedNormalParameters(mean, standardDeviation, lowerBound, upperBound);
    if (v.isError())
        return v;
    if (!isWindowRepresentable(mean, standardDeviation, lowerBound, upperBound)) {
        return VoidResult::makeError(ValidationError::InvalidRange,
                                     "Truncation window too deep in the tail: Z underflows");
    }
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    mean_ = mean;
    standardDeviation_ = standardDeviation;
    lowerBound_ = lowerBound;
    upperBound_ = upperBound;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult TruncatedNormalDistribution::validateCurrentParameters() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return validateTruncatedNormalParameters(mean_, standardDeviation_, lowerBound_, upperBound_);
}

//==============================================================================
// 5. CORE PROBABILITY METHODS
//==============================================================================

double TruncatedNormalDistribution::getProbability(double x) const {
    double mu, sd, a, b, logc;
    withCacheSnapshot([&] {
        mu = mean_;
        sd = standardDeviation_;
        a = lowerBound_;
        b = upperBound_;
        logc = logPdfNormConst_;
    });
    if (x < a || x > b)
        return detail::ZERO_DOUBLE;
    // x = ±∞ with an infinite bound falls through the comparisons above
    // (−∞ < −∞ is false) but the formula yields the correct limit:
    // ξ² = ∞ → exp(−∞) = 0. NaN propagates.
    const double xi = tn_standardize(x, mu, sd);
    return std::exp(logc - detail::HALF * (xi * xi));
}

double TruncatedNormalDistribution::getLogProbability(double x) const {
    double mu, sd, a, b, logc;
    withCacheSnapshot([&] {
        mu = mean_;
        sd = standardDeviation_;
        a = lowerBound_;
        b = upperBound_;
        logc = logPdfNormConst_;
    });
    if (x < a || x > b)
        return detail::NEGATIVE_INFINITY;
    // Exact log space; log Z is finite by the supported-window policy, so
    // the result is never NaN and never a clamp constant inside the support.
    const double xi = tn_standardize(x, mu, sd);
    return logc - detail::HALF * (xi * xi);
}

double TruncatedNormalDistribution::getCumulativeProbability(double x) const {
    double mu, sigma, a, b, al, qa, pa, ea, iz, hiz;
    withCacheSnapshot([&] {
        mu = mean_;
        sigma = standardDeviation_;
        a = lowerBound_;
        b = upperBound_;
        al = alpha_;
        qa = qAlpha_;
        pa = phiAlpha_;
        ea = erfAlpha_;
        iz = invZ_;
        hiz = halfInvZ_;
    });
    return truncnorm_cdf_scalar(x, mu, sigma, a, b, al, qa, pa, ea, iz, hiz);
}

// S(x) by reflection: X ↦ −X maps TN(μ, σ, a, b) to TN(−μ, σ, −b, −a) with S(x) = F′(−x), and
// every input of the CDF kernel reflects exactly (negation is exact, and α′ = −β, ξ′ = −ξ,
// (x′ − a′)/σ = (b − x)/σ round as their originals; Z′ is the same erfc difference with its
// terms swapped). The upper tail so inherits the lower tail's regimes and their accuracy, and
// monotonicity and S + F = 1 to rounding follow from the CDF's.
double TruncatedNormalDistribution::getSurvival(double x) const {
    double mu, sigma, a, b, be, qb, pb, enb, iz, hiz;
    withCacheSnapshot([&] {
        mu = mean_;
        sigma = standardDeviation_;
        a = lowerBound_;
        b = upperBound_;
        be = beta_;
        qb = qBeta_;
        pb = phiBeta_;
        enb = erfNegBeta_;
        iz = invZ_;
        hiz = halfInvZ_;
    });
    // Q(α′) = Q(−β) = Φ(β), Φ(α′) = Φ(−β) = Q(β), erf(α′/√2) = erf(−β/√2).
    return truncnorm_cdf_scalar(-x, -mu, sigma, -b, -a, -be, pb, qb, enb, iz, hiz);
}

double TruncatedNormalDistribution::getQuantile(double p) const {
    if (p < detail::ZERO_DOUBLE || p > detail::ONE) {
        throw std::invalid_argument(
            "Probability must be in [0, 1] for Truncated Normal distribution");
    }

    double mu, sigma, a, b, al, be, pa, qb, z, iz;
    withCacheSnapshot([&] {
        mu = mean_;
        sigma = standardDeviation_;
        a = lowerBound_;
        b = upperBound_;
        al = alpha_;
        be = beta_;
        pa = phiAlpha_;
        qb = qBeta_;
        z = z_;
        iz = invZ_;
    });

    if (p == detail::ZERO_DOUBLE)
        return a;
    if (p == detail::ONE)
        return b;
    return truncnorm_quantile_core(p, mu, sigma, a, b, al, be, pa, qb, z, iz);
}

double TruncatedNormalDistribution::sample(std::mt19937& rng) const {
    double mu, sigma, a, b, al, be, pa, qb, z, iz;
    withCacheSnapshot([&] {
        mu = mean_;
        sigma = standardDeviation_;
        a = lowerBound_;
        b = upperBound_;
        al = alpha_;
        be = beta_;
        pa = phiAlpha_;
        qb = qBeta_;
        z = z_;
        iz = invZ_;
    });
    // Inverse-CDF transform — exact in every regime because the quantile is
    // computed tail-stably in the survival domain (see header). No rejection
    // step, so far-tail windows cost the same as central ones.
    std::uniform_real_distribution<double> uniform(std::numeric_limits<double>::min(), detail::ONE);
    return truncnorm_quantile_core(uniform(rng), mu, sigma, a, b, al, be, pa, qb, z, iz);
}

std::vector<double> TruncatedNormalDistribution::sample(std::mt19937& rng, size_t n) const {
    std::vector<double> samples;
    samples.reserve(n);

    double mu, sigma, a, b, al, be, pa, qb, z, iz;
    withCacheSnapshot([&] {
        mu = mean_;
        sigma = standardDeviation_;
        a = lowerBound_;
        b = upperBound_;
        al = alpha_;
        be = beta_;
        pa = phiAlpha_;
        qb = qBeta_;
        z = z_;
        iz = invZ_;
    });
    std::uniform_real_distribution<double> uniform(std::numeric_limits<double>::min(), detail::ONE);
    for (size_t i = 0; i < n; ++i) {
        samples.push_back(
            truncnorm_quantile_core(uniform(rng), mu, sigma, a, b, al, be, pa, qb, z, iz));
    }
    return samples;
}

//==============================================================================
// 6. DISTRIBUTION MANAGEMENT
//==============================================================================

void TruncatedNormalDistribution::fit(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument("Cannot fit distribution to empty data");
    }
    if (values.size() < detail::MIN_DATA_POINTS_FOR_FITTING) {
        throw std::invalid_argument(
            "Insufficient data points for reliable Truncated Normal fitting");
    }

    // Bounds are KNOWN (held fixed at their current values) — the standard
    // formulation; see the header's MLE scope note.
    // The estimate is computed from a snapshot of the bounds and committed under the write lock
    // only if the bounds are unchanged; otherwise it is recomputed for the new window. Writing it
    // through setParameters(mu, sig, a, b) undid a concurrent bound setter (#185).
    for (;;) {
        double a, b;
        withCacheSnapshot([&] {
            a = lowerBound_;
            b = upperBound_;
        });

        double sum = detail::ZERO_DOUBLE;
        for (double v : values) {
            if (!std::isfinite(v) || v < a || v > b) {
                throw std::invalid_argument(
                    "Truncated Normal fit requires finite values within the truncation window");
            }
            sum += v;
        }
        const double n = static_cast<double>(values.size());
        const double xbar = sum / n;
        double ss = detail::ZERO_DOUBLE;
        for (double v : values) {
            const double d = v - xbar;
            ss += d * d;
        }
        const double s2 = ss / n;  // MLE (biased) second central moment
        if (!(s2 > detail::ZERO_DOUBLE)) {
            throw std::invalid_argument("Data has zero variance - cannot fit Truncated Normal");
        }

        // MLE with the bounds fixed. In the natural parameters θ = (μ/σ², −1/(2σ²)) the
        // log-likelihood ℓ(θ) = θ₁·x̄ + θ₂·x̄² − A(θ) is strictly concave: its gradient is the
        // moment residual (x̄ − E X, x̄² − E X²) and its Hessian −Cov(X, X²), so a damped
        // Newton converges from any start. The fixed-point iteration this replaces
        // (σ² ← s²/(1 + η − δ²), μ ← x̄ − σδ) is not a contraction on windows such as
        // (1, 3), (0.5, 2), (8, 9), (5, ∞) and (−0.25, 0.25), where it cycled to its
        // iteration cap on data drawn from the model itself (F3). The data are standardised
        // to mean 0 and variance 1, which keeps the sufficient statistics, the gradient and
        // the Hessian O(1) whatever the units, and the window in those units always holds a
        // point within one standard deviation of 0, so the start (μ, σ) = (0, 1) has a
        // representable Z.
        const double s = std::sqrt(s2);
        const double a_s = (a - xbar) / s, b_s = (b - xbar) / s;  // ±∞ pass through
        struct State {
            double th1, th2, mu, sig, ll;
            TruncMoments mo;
        };
        auto evaluate = [&](double th1, double th2, State& st) -> bool {
            if (!(th2 < detail::ZERO_DOUBLE))
                return false;
            const double var = -detail::HALF / th2;
            st.th1 = th1;
            st.th2 = th2;
            st.sig = std::sqrt(var);
            st.mu = th1 * var;
            const auto nc = computeNormalization(st.mu, st.sig, a_s, b_s);
            if (!nc.valid)
                return false;
            st.mo = truncnorm_moments(nc.alpha, nc.beta, nc.z);
            // ℓ per observation without its constants: Σ(y − μ)²/n = 1 + μ² for standardised y.
            st.ll =
                -std::log(st.sig) - detail::HALF * (detail::ONE + st.mu * st.mu) / var - nc.log_z;
            return std::isfinite(st.ll);
        };
        State st;
        if (!evaluate(detail::ZERO_DOUBLE, -detail::HALF, st)) {
            throw std::runtime_error(
                "Truncated Normal MLE failed: normalization constant underflowed at the start");
        }
        constexpr int kMaxIter = 200;
        constexpr double kGradTol = 1e-10;  // moment match, in units of the sample sd
        bool converged = false;
        for (int iter = 0; iter < kMaxIter; ++iter) {
            // Moments of Y = μ + σξ: E Y, and the central moments σ^k·c_k.
            const double ey = st.mu + st.sig * st.mo.m;
            const double sg2 = st.sig * st.sig;
            const double mu2 = sg2 * st.mo.c2, mu3 = sg2 * st.sig * st.mo.c3,
                         mu4 = sg2 * sg2 * st.mo.c4;
            const double g1 = -ey;                            // ȳ − E Y, ȳ = 0
            const double g2 = detail::ONE - (ey * ey + mu2);  // ȳ² − E Y², ȳ² = 1
            if (std::fabs(g1) <= kGradTol && std::fabs(g2) <= kGradTol) {
                converged = true;
                break;
            }
            // Cov(Y, Y²): Var Y = μ₂, Cov(Y, Y²) = μ₃ + 2·E Y·μ₂, Var Y² = μ₄ − μ₂² + 4·E Y·μ₃ +
            // 4·(E Y)²·μ₂.
            const double v11 = mu2;
            const double v12 = mu3 + detail::TWO * ey * mu2;
            const double v22 =
                mu4 - mu2 * mu2 + detail::FOUR * ey * mu3 + detail::FOUR * ey * ey * mu2;
            const double det = v11 * v22 - v12 * v12;
            if (!(det > detail::ZERO_DOUBLE) || !std::isfinite(det)) {
                throw std::runtime_error(
                    "Truncated Normal MLE failed: singular information matrix");
            }
            const double d1 = (v22 * g1 - v12 * g2) / det;
            const double d2 = (v11 * g2 - v12 * g1) / det;
            // Backtrack on ℓ: the Newton direction ascends by concavity, so a step that does
            // not (or leaves the model, θ₂ ≥ 0 or an underflowed Z) is halved. The slack
            // admits the rounding of ℓ once the residual is at the noise floor.
            double step = detail::ONE;
            State next;
            bool accepted = false;
            for (int k = 0; k < 60; ++k, step *= detail::HALF) {
                if (evaluate(st.th1 + step * d1, st.th2 + step * d2, next) &&
                    next.ll >= st.ll - 1e-12 * (detail::ONE + std::fabs(st.ll))) {
                    accepted = true;
                    break;
                }
            }
            if (!accepted) {
                throw std::runtime_error(
                    "Truncated Normal MLE failed: no ascent step (the sample moments lie "
                    "outside what the window admits)");
            }
            const bool tiny_step =
                std::fabs(step * d1) <= 1e-14 * (detail::ONE + std::fabs(st.th1)) &&
                std::fabs(step * d2) <= 1e-14 * std::fabs(st.th2);
            st = next;
            if (tiny_step) {
                converged = true;  // at the rounding floor of the residual
                break;
            }
        }
        if (!converged) {
            throw std::runtime_error("Truncated Normal MLE did not converge within 200 iterations");
        }
        const double mu = xbar + s * st.mu;
        const double sig = s * st.sig;
        validateParameters(mu, sig, a, b);
        std::unique_lock<std::shared_mutex> lock(cache_mutex_);
        if (lowerBound_ != a || upperBound_ != b)
            continue;  // a bound setter ran during the iteration
        mean_ = mu;
        standardDeviation_ = sig;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        atomicParamsValid_.store(false, std::memory_order_release);
        updateCacheUnsafe();
        return;
    }
}

void TruncatedNormalDistribution::parallelBatchFit(
    const std::vector<std::vector<double>>& datasets,
    std::vector<TruncatedNormalDistribution>& results) {
    detail::batchFitParallel(datasets, results);
}

void TruncatedNormalDistribution::reset() noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    mean_ = detail::ZERO_DOUBLE;
    standardDeviation_ = detail::ONE;
    lowerBound_ = -std::numeric_limits<double>::infinity();
    upperBound_ = std::numeric_limits<double>::infinity();
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

std::string TruncatedNormalDistribution::toString() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    std::ostringstream oss;
    oss << std::setprecision(std::numeric_limits<double>::max_digits10);
    oss << "TruncatedNormalDistribution(mu=" << mean_ << ", sigma=" << standardDeviation_
        << ", a=" << lowerBound_ << ", b=" << upperBound_ << ")";
    return oss.str();
}

//==============================================================================
// 12. DISTRIBUTION-SPECIFIC UTILITY METHODS
//==============================================================================

double TruncatedNormalDistribution::getMode() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    // Density is unimodal: maximal at μ if μ ∈ [a,b], else at the nearer bound.
    if (mean_ < lowerBound_)
        return lowerBound_;
    if (mean_ > upperBound_)
        return upperBound_;
    return mean_;
}

double TruncatedNormalDistribution::getMedian() const {
    return getQuantile(detail::HALF);
}

double TruncatedNormalDistribution::getEntropy() const {
    double ls, lz, eta, al, be, z;
    withCacheSnapshot([&] {
        ls = logSigma_;
        lz = logZ_;
        eta = eta_;
        al = alpha_;
        be = beta_;
        z = z_;
    });
    // Where the moments are integrated, so is the entropy (DH3): log Z + η/2 cancels to the
    // log of the window width there, and the erfc difference's log Z carried 1e-9.
    const TruncMoments mo = truncnorm_moments(al, be, z);
    if (mo.quad)
        return ls + mo.h;
    // H = ½log(2πe) + log σ + log Z + η/2,  η = (αφ(α)−βφ(β))/Z
    return detail::HALF_LN_2PI + detail::HALF + ls + lz + detail::HALF * eta;
}

//==============================================================================
// 13. SMART AUTO-DISPATCH BATCH OPERATIONS
//==============================================================================

void TruncatedNormalDistribution::getProbability(std::span<const double> values,
                                                 std::span<double> results,
                                                 const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::PDF,
        [](const TruncatedNormalDistribution& d, double x) { return d.getProbability(x); },
        [](const TruncatedNormalDistribution& d, const double* vals, double* res, size_t count) {
            double mu, sd, a, b, logc;
            d.withCacheSnapshot([&] {
                mu = d.mean_;
                a = d.lowerBound_;
                b = d.upperBound_;
                sd = d.standardDeviation_;
                logc = d.logPdfNormConst_;
            });
            d.getProbabilityBatchUnsafeImpl(vals, res, count, mu, a, b, sd, logc);
        },
        [](const TruncatedNormalDistribution& d, std::span<const double> vals,
           std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double mu, sd, a, b, logc;
            d.withCacheSnapshot([&] {
                mu = d.mean_;
                a = d.lowerBound_;
                b = d.upperBound_;
                sd = d.standardDeviation_;
                logc = d.logPdfNormConst_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::PDF),
                [&](std::size_t start, std::size_t len) {
                    d.getProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                    mu, a, b, sd, logc);
                });
        },
        [](const TruncatedNormalDistribution& d, std::span<const double> vals,
           std::span<double> res, WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double mu, sd, a, b, logc;
            d.withCacheSnapshot([&] {
                mu = d.mean_;
                a = d.lowerBound_;
                b = d.upperBound_;
                sd = d.standardDeviation_;
                logc = d.logPdfNormConst_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len, mu, a,
                                                b, sd, logc);
            });
        });
}

void TruncatedNormalDistribution::getLogProbability(std::span<const double> values,
                                                    std::span<double> results,
                                                    const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::LOG_PDF,
        [](const TruncatedNormalDistribution& d, double x) { return d.getLogProbability(x); },
        [](const TruncatedNormalDistribution& d, const double* vals, double* res, size_t count) {
            double mu, sd, a, b, logc;
            d.withCacheSnapshot([&] {
                mu = d.mean_;
                a = d.lowerBound_;
                b = d.upperBound_;
                sd = d.standardDeviation_;
                logc = d.logPdfNormConst_;
            });
            d.getLogProbabilityBatchUnsafeImpl(vals, res, count, mu, a, b, sd, logc);
        },
        [](const TruncatedNormalDistribution& d, std::span<const double> vals,
           std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double mu, sd, a, b, logc;
            d.withCacheSnapshot([&] {
                mu = d.mean_;
                a = d.lowerBound_;
                b = d.upperBound_;
                sd = d.standardDeviation_;
                logc = d.logPdfNormConst_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::LOG_PDF),
                [&](std::size_t start, std::size_t len) {
                    d.getLogProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len,
                                                       mu, a, b, sd, logc);
                });
        },
        [](const TruncatedNormalDistribution& d, std::span<const double> vals,
           std::span<double> res, WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double mu, sd, a, b, logc;
            d.withCacheSnapshot([&] {
                mu = d.mean_;
                a = d.lowerBound_;
                b = d.upperBound_;
                sd = d.standardDeviation_;
                logc = d.logPdfNormConst_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getLogProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start, len, mu,
                                                   a, b, sd, logc);
            });
        });
}

void TruncatedNormalDistribution::getCumulativeProbability(
    std::span<const double> values, std::span<double> results,
    const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::CDF,
        [](const TruncatedNormalDistribution& d, double x) {
            return d.getCumulativeProbability(x);
        },
        [](const TruncatedNormalDistribution& d, const double* vals, double* res, size_t count) {
            double mu, sigma, a, b, al, be, qa, pa, ea, iz, hiz, iss2;
            d.withCacheSnapshot([&] {
                mu = d.mean_;
                sigma = d.standardDeviation_;
                a = d.lowerBound_;
                b = d.upperBound_;
                al = d.alpha_;
                be = d.beta_;
                qa = d.qAlpha_;
                pa = d.phiAlpha_;
                ea = d.erfAlpha_;
                iz = d.invZ_;
                hiz = d.halfInvZ_;
                iss2 = d.invSigmaSqrt2_;
            });
            d.getCumulativeProbabilityBatchUnsafeImpl(vals, res, count, mu, sigma, a, b, al, be, qa,
                                                      pa, ea, iz, hiz, iss2);
        },
        [](const TruncatedNormalDistribution& d, std::span<const double> vals,
           std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double mu, sigma, a, b, al, be, qa, pa, ea, iz, hiz, iss2;
            d.withCacheSnapshot([&] {
                mu = d.mean_;
                sigma = d.standardDeviation_;
                a = d.lowerBound_;
                b = d.upperBound_;
                al = d.alpha_;
                be = d.beta_;
                qa = d.qAlpha_;
                pa = d.phiAlpha_;
                ea = d.erfAlpha_;
                iz = d.invZ_;
                hiz = d.halfInvZ_;
                iss2 = d.invSigmaSqrt2_;
            });
            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::CDF),
                [&](std::size_t start, std::size_t len) {
                    d.getCumulativeProbabilityBatchUnsafeImpl(vals.data() + start,
                                                              res.data() + start, len, mu, sigma, a,
                                                              b, al, be, qa, pa, ea, iz, hiz, iss2);
                });
        },
        [](const TruncatedNormalDistribution& d, std::span<const double> vals,
           std::span<double> res, WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;
            double mu, sigma, a, b, al, be, qa, pa, ea, iz, hiz, iss2;
            d.withCacheSnapshot([&] {
                mu = d.mean_;
                sigma = d.standardDeviation_;
                a = d.lowerBound_;
                b = d.upperBound_;
                al = d.alpha_;
                be = d.beta_;
                qa = d.qAlpha_;
                pa = d.phiAlpha_;
                ea = d.erfAlpha_;
                iz = d.invZ_;
                hiz = d.halfInvZ_;
                iss2 = d.invSigmaSqrt2_;
            });
            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                d.getCumulativeProbabilityBatchUnsafeImpl(vals.data() + start, res.data() + start,
                                                          len, mu, sigma, a, b, al, be, qa, pa, ea,
                                                          iz, hiz, iss2);
            });
        });
}

//==============================================================================
// 14. EXPLICIT STRATEGY BATCH OPERATIONS
//==============================================================================

//==============================================================================
// 15. COMPARISON OPERATORS
//==============================================================================

namespace {
// Tolerant equality that also treats matching infinities as equal
// (|∞ − ∞| is NaN, which would compare unequal under the plain form).
inline bool param_equal(double x, double y) noexcept {
    return (x == y) || (std::fabs(x - y) < detail::ULTRA_HIGH_PRECISION_TOLERANCE);
}
}  // namespace

bool TruncatedNormalDistribution::operator==(const TruncatedNormalDistribution& other) const {
    // d == d would lock the same shared_mutex twice from one thread (undefined).
    if (this == &other)
        return true;
    std::shared_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
    std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
    std::lock(lock1, lock2);
    return param_equal(mean_, other.mean_) &&
           param_equal(standardDeviation_, other.standardDeviation_) &&
           param_equal(lowerBound_, other.lowerBound_) &&
           param_equal(upperBound_, other.upperBound_);
}

bool TruncatedNormalDistribution::operator!=(const TruncatedNormalDistribution& other) const {
    return !(*this == other);
}

//==============================================================================
// 16. STREAM OPERATORS
//==============================================================================

std::ostream& operator<<(std::ostream& os, const TruncatedNormalDistribution& d) {
    return os << d.toString();
}

std::istream& operator>>(std::istream& is, TruncatedNormalDistribution& d) {
    std::string line;
    if (!std::getline(is, line)) {
        is.setstate(std::ios::failbit);
        return is;
    }
    const size_t start = line.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) {
        is.setstate(std::ios::failbit);
        return is;
    }
    line = line.substr(start);
    if (!line.starts_with("TruncatedNormalDistribution(")) {
        is.setstate(std::ios::failbit);
        return is;
    }
    // Tokenize "key=value" fields between the parentheses on ','; each of mu, sigma, a, b exactly
    // once and nothing else. A substring search found "a=" inside "sigma=" (AR D2).
    const size_t open = line.find('(');
    const size_t close = line.find(')', open);
    if (close == std::string::npos) {
        is.setstate(std::ios::failbit);
        return is;
    }
    const std::string body = line.substr(open + 1, close - open - 1);
    const char* const keys[] = {"mu", "sigma", "a", "b"};
    double values[4] = {};
    bool seen[4] = {};
    size_t pos = 0;
    while (pos <= body.size()) {
        size_t comma = body.find(',', pos);
        if (comma == std::string::npos)
            comma = body.size();
        const std::string field = body.substr(pos, comma - pos);
        pos = comma + 1;
        const size_t eq = field.find('=');
        const size_t ks = field.find_first_not_of(" \t");
        if (eq == std::string::npos || ks == std::string::npos || ks >= eq) {
            is.setstate(std::ios::failbit);
            return is;
        }
        const std::string key = field.substr(ks, field.find_last_not_of(" \t", eq - 1) - ks + 1);
        const std::string value = field.substr(eq + 1);
        int idx = -1;
        for (int i = 0; i < 4; ++i)
            if (key == keys[i])
                idx = i;
        if (idx < 0 || seen[idx]) {
            is.setstate(std::ios::failbit);
            return is;
        }
        try {
            size_t used = 0;
            values[idx] = detail::parse_double(value, &used);
            if (value.find_first_not_of(" \t", used) != std::string::npos) {
                is.setstate(std::ios::failbit);
                return is;
            }
        } catch (...) {
            is.setstate(std::ios::failbit);
            return is;
        }
        seen[idx] = true;
    }
    if (!(seen[0] && seen[1] && seen[2] && seen[3])) {
        is.setstate(std::ios::failbit);
        return is;
    }
    auto result = d.trySetParameters(values[0], values[1], values[2], values[3]);
    if (result.isError())
        is.setstate(std::ios::failbit);
    return is;
}

//==============================================================================
// 18. PRIVATE BATCH IMPLEMENTATION METHODS
//
// PDF/LogPDF are the Gaussian log-space pipeline plus the cached −log Z
// offset, with the bounded-support compute+fixup pattern (B). The fixup
// pass re-reads `values` after `results` is written — legal at the
// distribution layer under the documented no-overlap contract (#112).
//
// CDF: the vector_erf chain computes the straddling-branch expression
// (erf(w) − erf(α/√2))·(0.5/Z). That form is 100% cancelled garbage when
// the whole window sits in one tail (α ≥ 0 or β ≤ 0) — those regimes run
// the regime-split scalar kernel per lane instead (correctness over
// throughput). For straddling windows, per-lane fixups overwrite the lanes
// where the scalar path takes an erfc branch (ξ ≤ 0) with the scalar
// path's exact expression — bit-identical to getCumulativeProbability —
// plus the exact-0/1 bound lanes and the [0,1] clamp on every lane.
// Non-fixed lanes (α < 0 < ξ) may differ from scalar only by vector_erf's
// documented ulp band and the w-rounding difference ((x−μ)·(1/(σ√2)) vs
// ((x−μ)/σ)·(1/√2)) — ≲ 2e-15 absolute, same class as the Gaussian batch
// CDF's non-fixed band (#49 gate).
//==============================================================================

void TruncatedNormalDistribution::getProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double mu, double a, double b,
    double sigma, double log_pdf_norm) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            if (x < a || x > b) {
                results[i] = detail::ZERO_DOUBLE;
                continue;
            }
            const double xi = tn_standardize(x, mu, sigma);
            results[i] = std::exp(log_pdf_norm - detail::HALF * (xi * xi));
        }
        return;
    }

    // Step 1: results = ξ = (x − μ)/σ, as the scalar path forms it (never through σ²)
    for (std::size_t i = 0; i < count; ++i)
        results[i] = tn_standardize(values[i], mu, sigma);
    // Step 2: results = ξ²
    arch::simd::VectorOps::vector_multiply(results, results, results, count);
    // Step 3: results = −ξ²/2
    arch::simd::VectorOps::scalar_multiply(results, -detail::HALF, results, count);
    // Step 4: results += −log σ − log Z − ½log(2π)
    arch::simd::VectorOps::scalar_add(results, log_pdf_norm, results, count);
    // Step 5: results = exp(·) — underflows cleanly to 0 in the far tail
    arch::simd::VectorOps::vector_exp(results, results, count);

    // Fixup: outside [a, b] → 0. NaN lanes compare false and propagate.
    for (std::size_t i = 0; i < count; ++i) {
        if (values[i] < a || values[i] > b)
            results[i] = detail::ZERO_DOUBLE;
    }
}

void TruncatedNormalDistribution::getLogProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double mu, double a, double b,
    double sigma, double log_pdf_norm) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    if (!use_simd) {
        for (std::size_t i = 0; i < count; ++i) {
            const double x = values[i];
            if (x < a || x > b) {
                results[i] = detail::NEGATIVE_INFINITY;
                continue;
            }
            const double xi = tn_standardize(x, mu, sigma);
            results[i] = log_pdf_norm - detail::HALF * (xi * xi);
        }
        return;
    }

    // Steps 1–4 of the PDF pipeline (no exp) — exact log space.
    for (std::size_t i = 0; i < count; ++i)
        results[i] = tn_standardize(values[i], mu, sigma);
    arch::simd::VectorOps::vector_multiply(results, results, results, count);
    arch::simd::VectorOps::scalar_multiply(results, -detail::HALF, results, count);
    arch::simd::VectorOps::scalar_add(results, log_pdf_norm, results, count);

    // Fixup: outside [a, b] → −∞.
    for (std::size_t i = 0; i < count; ++i) {
        if (values[i] < a || values[i] > b)
            results[i] = detail::NEGATIVE_INFINITY;
    }
}

void TruncatedNormalDistribution::getCumulativeProbabilityBatchUnsafeImpl(
    const double* values, double* results, std::size_t count, double mu, double sigma, double a,
    double b, double alpha, double beta, double q_alpha, double phi_alpha, double erf_alpha,
    double inv_z, double half_inv_z, double inv_sigma_sqrt2) const noexcept {
    const bool use_simd = arch::simd::SIMDPolicy::shouldUseSIMD(count);

    // Same-tail windows (α ≥ 0 or β ≤ 0): every lane needs the erfc-domain
    // regime split — the vector_erf chain below would be pure cancellation.
    // Run the regime-split scalar kernel per lane (see section banner).
    if (!use_simd || alpha >= detail::ZERO_DOUBLE || beta <= detail::ZERO_DOUBLE) {
        for (std::size_t i = 0; i < count; ++i) {
            results[i] = truncnorm_cdf_scalar(values[i], mu, sigma, a, b, alpha, q_alpha, phi_alpha,
                                              erf_alpha, inv_z, half_inv_z);
        }
        return;
    }

    // Straddling window (α < 0 < β): vectorized erf chain.
    // Step 1: results = x − μ
    arch::simd::VectorOps::scalar_add(values, -mu, results, count);
    // Step 2: results = (x − μ)/(σ√2)
    arch::simd::VectorOps::scalar_multiply(results, inv_sigma_sqrt2, results, count);
    // Step 3: results = erf((x − μ)/(σ√2))
    arch::simd::VectorOps::vector_erf(results, results, count);
    // Step 4: results −= erf(α/√2)
    arch::simd::VectorOps::scalar_add(results, -erf_alpha, results, count);
    // Step 5: results ·= 0.5/Z
    arch::simd::VectorOps::scalar_multiply(results, half_inv_z, results, count);

    // Per-lane fixups (#49 pattern): ξ is recomputed with the SCALAR path's
    // exact expressions, so every fixed-up lane is bit-identical to
    // getCumulativeProbability(x). NaN lanes fall through every comparison
    // and keep the (NaN) vectorized result via the pass-through clamp.
    for (std::size_t i = 0; i < count; ++i) {
        const double x = values[i];
        if (x <= a) {
            results[i] = detail::ZERO_DOUBLE;
        } else if (x >= b) {
            results[i] = detail::ONE;
        } else if (truncnorm_near_lower_band_or_sliver((x - a) / sigma, alpha)) {
            // Near-lower-bound lanes (and the floored sliver past the band)
            // take the series path in every regime — route through the
            // scalar kernel so the lane is bit-identical to
            // getCumulativeProbability(x).
            results[i] = truncnorm_cdf_scalar(x, mu, sigma, a, b, alpha, q_alpha, phi_alpha,
                                              erf_alpha, inv_z, half_inv_z);
        } else {
            const double xi = (x - mu) / sigma;
            if (xi <= detail::ZERO_DOUBLE) {
                results[i] = truncnorm_cdf_scalar(x, mu, sigma, a, b, alpha, q_alpha, phi_alpha,
                                                  erf_alpha, inv_z, half_inv_z);
            } else {
                results[i] = clamp01(results[i]);
            }
        }
    }
}

//==============================================================================
// 19. PRIVATE COMPUTATIONAL METHODS
//==============================================================================

TruncatedNormalDistribution::NormalizationConstants
TruncatedNormalDistribution::computeNormalization(double mean, double sigma, double a,
                                                  double b) noexcept {
    NormalizationConstants n{};
    // ±∞ bounds flow through directly: (±∞ − μ)/σ = ±∞ for finite μ, σ > 0.
    n.alpha = (a - mean) / sigma;
    n.beta = (b - mean) / sigma;

    // Tail pieces — each full relative precision on its own small side.
    // erfc(−∞) = 2 and erfc(+∞) = 0 make every formula below collapse
    // correctly for infinite bounds (verified by test, not assumed).
    n.q_alpha = normal_q(n.alpha);
    n.q_beta = normal_q(n.beta);
    n.phi_alpha = normal_q(-n.alpha);
    n.erf_alpha = std::erf(n.alpha * detail::INV_SQRT_2);

    // Regime-split Z (see header): never the cancelling Φ(β) − Φ(α) form.
    if (n.alpha >= detail::ZERO_DOUBLE) {
        n.z = n.q_alpha - n.q_beta;  // right tail: small − smaller
    } else if (n.beta <= detail::ZERO_DOUBLE) {
        const double phi_beta = normal_q(-n.beta);
        n.z = phi_beta - n.phi_alpha;  // left tail: reflection
    } else {
        // Straddling: erf difference — opposite signs, adds magnitudes.
        n.z = detail::HALF * (std::erf(n.beta * detail::INV_SQRT_2) - n.erf_alpha);
    }
    // A same-tail window inside the near-lower band is Z = φ(α)·S(w, α), w = (b − a)/σ, by the
    // band's own series: the erfc difference above loses Q(α)/Z of its terms' rounding there
    // (6e-11 relative at (0, 1e-6)), and the CDF and survival read that error straight through
    // in the band, where nothing cancels it. The whole window then sits in the band, so every
    // F inside it is a ratio of two series.
    if (n.alpha >= detail::ZERO_DOUBLE || n.beta <= detail::ZERO_DOUBLE) {
        const double w = (b - a) / sigma;
        if (truncnorm_near_lower_band(w, n.alpha))
            n.z = truncnorm_band_scale(n.alpha, detail::ONE) * truncnorm_hermite_sum(w, n.alpha);
    }

    // Z must be a normal double: a subnormal Z (≈ 3e-316 for the window (−40, −38)) has lost
    // most of its bits and 1/Z overflows, so the CDF read NaN where the pdf was finite (DH D9).
    n.valid = std::isfinite(n.z) && n.z >= std::numeric_limits<double>::min();
    n.log_z = n.valid ? std::log(n.z) : detail::NEGATIVE_INFINITY;
    return n;
}

void TruncatedNormalDistribution::updateCacheUnsafe() const noexcept {
    const auto nc = computeNormalization(mean_, standardDeviation_, lowerBound_, upperBound_);
    // nc.valid is guaranteed by the factory/setter window checks; this
    // method only re-derives cached values from already-accepted parameters.
    alpha_ = nc.alpha;
    beta_ = nc.beta;
    z_ = nc.z;
    phiAlpha_ = nc.phi_alpha;
    qAlpha_ = nc.q_alpha;
    qBeta_ = nc.q_beta;
    erfAlpha_ = nc.erf_alpha;
    // The reflected window's pieces, spelled as computeNormalization spells α's.
    phiBeta_ = normal_q(-nc.beta);
    erfNegBeta_ = std::erf(-nc.beta * detail::INV_SQRT_2);
    invZ_ = detail::ONE / z_;
    halfInvZ_ = detail::HALF / z_;

    // Standardised mean and variance; the closed forms where they hold, quadrature where
    // they cancel (M3). Where the quadrature ran, its log Z replaces the erfc difference's
    // for the density (DH3); z_ and the CDF keep the erfc pieces, whose errors cancel at b
    // (or the band series, for a same-tail window inside the band — computeNormalization).
    const TruncMoments mo = truncnorm_moments(alpha_, beta_, z_);
    logZ_ = mo.quad ? mo.log_z : nc.log_z;

    logSigma_ = std::log(standardDeviation_);
    invSigmaSqrt2_ = detail::ONE / (standardDeviation_ * detail::SQRT_2);
    logPdfNormConst_ = -logSigma_ - logZ_ - detail::HALF_LN_2PI;

    delta_ = mo.m;
    eta_ = mo.eta;
    distMean_ = mean_ + standardDeviation_ * delta_;
    // σ² over- or underflows where σ·(σ·c2) need not (σ = 1e-170: 0 for a variance of 3e-341).
    const double sd2 = standardDeviation_ * standardDeviation_;
    distVariance_ = (std::isfinite(sd2) && sd2 >= std::numeric_limits<double>::min())
                        ? sd2 * mo.c2
                        : standardDeviation_ * (standardDeviation_ * mo.c2);

    cache_valid_ = true;
    cacheValidAtomic_.store(true, std::memory_order_release);
    atomicMean_.store(mean_, std::memory_order_release);
    atomicStandardDeviation_.store(standardDeviation_, std::memory_order_release);
    atomicLowerBound_.store(lowerBound_, std::memory_order_release);
    atomicUpperBound_.store(upperBound_, std::memory_order_release);
    atomicParamsValid_.store(true, std::memory_order_release);
}

//==============================================================================
// 20–24. PLACEHOLDERS (maintained for template compliance)
//==============================================================================

}  // namespace stats
