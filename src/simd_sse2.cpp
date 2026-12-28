// SSE2-specific SIMD implementations
// This file is compiled ONLY with SSE2 flags to ensure safety

#include "libstats/common/cpu_detection_fwd.h"       // Use lightweight forward declarations
#include "libstats/common/platform_constants_fwd.h"  // Use lightweight forward declarations
#include "libstats/common/simd_implementation_common.h"  // VectorOps class + cpu_detection_fwd + platform_constants_fwd
#include "libstats/core/math_constants.h"
#include "libstats/core/statistical_constants.h"
#include "libstats/platform/simd.h"

#include <cmath>
#include <emmintrin.h>  // SSE2 intrinsics

namespace stats {
namespace simd {
namespace ops {

// All SSE2 functions use double-precision (64-bit) values
// SSE2 processes 2 doubles per 128-bit register

double VectorOps::dot_product_sse2(const double* a, const double* b, std::size_t size) noexcept {
    // Runtime safety check - bail out if SSE2 not supported
    if (!stats::arch::supports_sse2()) {
        return dot_product_fallback(a, b, size);
    }

    __m128d sum = _mm_setzero_pd();
    constexpr std::size_t SSE2_DOUBLE_WIDTH = arch::simd::SSE_DOUBLES;
    const std::size_t simd_end = (size / SSE2_DOUBLE_WIDTH) * SSE2_DOUBLE_WIDTH;

    // Process pairs of doubles
    for (std::size_t i = 0; i < simd_end; i += SSE2_DOUBLE_WIDTH) {
        __m128d va = _mm_loadu_pd(&a[i]);
        __m128d vb = _mm_loadu_pd(&b[i]);
        __m128d prod = _mm_mul_pd(va, vb);
        sum = _mm_add_pd(sum, prod);
    }

    // Extract horizontal sum
    double result[2];
    _mm_storeu_pd(result, sum);
    double final_sum = result[0] + result[1];

    // Handle remaining elements
    for (std::size_t i = simd_end; i < size; ++i) {
        final_sum += a[i] * b[i];
    }

    return final_sum;
}

void VectorOps::vector_add_sse2(const double* a, const double* b, double* result,
                                std::size_t size) noexcept {
    if (!stats::arch::supports_sse2()) {
        return vector_add_fallback(a, b, result, size);
    }

    constexpr std::size_t SSE2_DOUBLE_WIDTH = arch::simd::SSE_DOUBLES;
    const std::size_t simd_end = (size / SSE2_DOUBLE_WIDTH) * SSE2_DOUBLE_WIDTH;

    for (std::size_t i = 0; i < simd_end; i += SSE2_DOUBLE_WIDTH) {
        __m128d va = _mm_loadu_pd(&a[i]);
        __m128d vb = _mm_loadu_pd(&b[i]);
        __m128d vresult = _mm_add_pd(va, vb);
        _mm_storeu_pd(&result[i], vresult);
    }

    // Handle remaining elements
    for (std::size_t i = simd_end; i < size; ++i) {
        result[i] = a[i] + b[i];
    }
}

void VectorOps::vector_subtract_sse2(const double* a, const double* b, double* result,
                                     std::size_t size) noexcept {
    if (!stats::arch::supports_sse2()) {
        return vector_subtract_fallback(a, b, result, size);
    }

    constexpr std::size_t SSE2_DOUBLE_WIDTH = arch::simd::SSE_DOUBLES;
    const std::size_t simd_end = (size / SSE2_DOUBLE_WIDTH) * SSE2_DOUBLE_WIDTH;

    for (std::size_t i = 0; i < simd_end; i += SSE2_DOUBLE_WIDTH) {
        __m128d va = _mm_loadu_pd(&a[i]);
        __m128d vb = _mm_loadu_pd(&b[i]);
        __m128d vresult = _mm_sub_pd(va, vb);
        _mm_storeu_pd(&result[i], vresult);
    }

    for (std::size_t i = simd_end; i < size; ++i) {
        result[i] = a[i] - b[i];
    }
}

void VectorOps::vector_multiply_sse2(const double* a, const double* b, double* result,
                                     std::size_t size) noexcept {
    if (!stats::arch::supports_sse2()) {
        return vector_multiply_fallback(a, b, result, size);
    }

    constexpr std::size_t SSE2_DOUBLE_WIDTH = arch::simd::SSE_DOUBLES;
    const std::size_t simd_end = (size / SSE2_DOUBLE_WIDTH) * SSE2_DOUBLE_WIDTH;

    for (std::size_t i = 0; i < simd_end; i += SSE2_DOUBLE_WIDTH) {
        __m128d va = _mm_loadu_pd(&a[i]);
        __m128d vb = _mm_loadu_pd(&b[i]);
        __m128d vresult = _mm_mul_pd(va, vb);
        _mm_storeu_pd(&result[i], vresult);
    }

    for (std::size_t i = simd_end; i < size; ++i) {
        result[i] = a[i] * b[i];
    }
}

void VectorOps::scalar_multiply_sse2(const double* a, double scalar, double* result,
                                     std::size_t size) noexcept {
    if (!stats::arch::supports_sse2()) {
        return scalar_multiply_fallback(a, scalar, result, size);
    }

    __m128d vscalar = _mm_set1_pd(scalar);
    constexpr std::size_t SSE2_DOUBLE_WIDTH = arch::simd::SSE_DOUBLES;
    const std::size_t simd_end = (size / SSE2_DOUBLE_WIDTH) * SSE2_DOUBLE_WIDTH;

    for (std::size_t i = 0; i < simd_end; i += SSE2_DOUBLE_WIDTH) {
        __m128d va = _mm_loadu_pd(&a[i]);
        __m128d vresult = _mm_mul_pd(va, vscalar);
        _mm_storeu_pd(&result[i], vresult);
    }

    for (std::size_t i = simd_end; i < size; ++i) {
        result[i] = a[i] * scalar;
    }
}

void VectorOps::scalar_add_sse2(const double* a, double scalar, double* result,
                                std::size_t size) noexcept {
    if (!stats::arch::supports_sse2()) {
        return scalar_add_fallback(a, scalar, result, size);
    }

    __m128d vscalar = _mm_set1_pd(scalar);
    constexpr std::size_t SSE2_DOUBLE_WIDTH = arch::simd::SSE_DOUBLES;
    const std::size_t simd_end = (size / SSE2_DOUBLE_WIDTH) * SSE2_DOUBLE_WIDTH;

    for (std::size_t i = 0; i < simd_end; i += SSE2_DOUBLE_WIDTH) {
        __m128d va = _mm_loadu_pd(&a[i]);
        __m128d vresult = _mm_add_pd(va, vscalar);
        _mm_storeu_pd(&result[i], vresult);
    }

    for (std::size_t i = simd_end; i < size; ++i) {
        result[i] = a[i] + scalar;
    }
}

// SSE2 blend helper — must be defined before vector_log_sse2 and vector_erf_sse2 use it.
// Selects true_val where mask = all-ones, false_val elsewhere (no SSE4.1 blendv).
#define SSE2_BLEND(mask, true_val, false_val)                                                      \
    _mm_or_pd(_mm_and_pd((mask), (true_val)), _mm_andnot_pd((mask), (false_val)))

// SSE2 2-wide vector_exp and vector_log: same SLEEF Horner polynomial as AVX,
// ported to __m128d. No FMA on SSE2 — use mul+add. No _mm_round_pd (SSE4.1) —
// use magic-number rounding. No _mm_cvtepi32_epi64 (SSE4.1) — use unpacklo+slli.
// Unlocks vector_erf_sse2's inner exp call: erf regions 3-4 now run 2-wide.

void VectorOps::vector_exp_sse2(const double* values, double* results, std::size_t size) noexcept {
    if (!stats::arch::supports_sse2()) {
        return vector_exp_fallback(values, results, size);
    }

    // Constants (identical coefficients to AVX/AVX2/AVX-512 paths)
    const __m128d ln2_inv = _mm_set1_pd(1.4426950408889634073599246810019);
    const __m128d ln2_hi = _mm_set1_pd(0.693147180369123816490e+00);
    const __m128d ln2_lo = _mm_set1_pd(1.90821492927058770002e-10);
    // No edge is patched afterwards: a blend with a constant compiles to a masked load, which
    // runs about 12x slower for as long as the constant's page is unmapped
    // (docs/PERFORMANCE_MEASUREMENT_AUDIT.md, M1). Instead, exp_max lies just past the last x
    // whose exp is finite (709.7827128933840), so that every x above that, +inf included,
    // overflows to +inf in the 2^n scaling. _mm_min_pd and _mm_max_pd return their second
    // operand when either is NaN, so with x second a NaN passes through.
    const __m128d exp_max = _mm_set1_pd(710.0);
    // exp_min sits below the true underflow-to-zero threshold (exp(x) rounds to 0
    // for x < -745.1332...), so clamped lanes still produce 0 via the two-step 2^n
    // scaling below. The old -708.0 clamp pinned every x < -708 to ~3.3e-308
    // instead of flushing through the subnormal range.
    const __m128d exp_min = _mm_set1_pd(-746.0);
    const __m128d half = _mm_set1_pd(0.5);
    const __m128d one = _mm_set1_pd(1.0);
    // Magic-number rounding constant: 2^52 + 2^51 = 6755399441055744; adding it to x
    // rounds x (as double) to integer in the binade [2^51, 2^52], then subtracting it back
    // yields round(x) without SSE4.1 _mm_round_pd.
    const __m128d magic = _mm_set1_pd(6755399441055744.0);

    const __m128d c1 = _mm_set1_pd(0.1666666666666669072e+0);
    const __m128d c2 = _mm_set1_pd(0.4166666666666602598e-1);
    const __m128d c3 = _mm_set1_pd(0.8333333333314938210e-2);
    const __m128d c4 = _mm_set1_pd(0.1388888888914497797e-2);
    const __m128d c5 = _mm_set1_pd(0.1984126989855865850e-3);
    const __m128d c6 = _mm_set1_pd(0.2480158687479686264e-4);
    const __m128d c7 = _mm_set1_pd(0.2755723402025388239e-5);
    const __m128d c8 = _mm_set1_pd(0.2755762628169491192e-6);
    const __m128d c9 = _mm_set1_pd(0.2511210703042288022e-7);
    const __m128d c10 = _mm_set1_pd(0.2081276378237164457e-8);

    constexpr std::size_t W = arch::simd::SSE_DOUBLES;  // 2
    const std::size_t simd_end = (size / W) * W;

    for (std::size_t i = 0; i < simd_end; i += W) {
        __m128d x = _mm_min_pd(exp_max, _mm_loadu_pd(&values[i]));
        x = _mm_max_pd(exp_min, x);

        // Range reduction: n = round(x / ln2) via magic-number trick
        __m128d n_float = _mm_add_pd(_mm_mul_pd(x, ln2_inv), magic);
        n_float = _mm_sub_pd(n_float, magic);  // n_float = round(x/ln2)

        // r = x - n*ln2_hi - n*ln2_lo  (two-part ln2 for precision)
        __m128d r = _mm_sub_pd(x, _mm_mul_pd(n_float, ln2_hi));
        r = _mm_sub_pd(r, _mm_mul_pd(n_float, ln2_lo));

        // 10-term Horner polynomial P(r)
        __m128d r2 = _mm_mul_pd(r, r);
        __m128d poly = c10;
        poly = _mm_add_pd(_mm_mul_pd(poly, r), c9);
        poly = _mm_add_pd(_mm_mul_pd(poly, r), c8);
        poly = _mm_add_pd(_mm_mul_pd(poly, r), c7);
        poly = _mm_add_pd(_mm_mul_pd(poly, r), c6);
        poly = _mm_add_pd(_mm_mul_pd(poly, r), c5);
        poly = _mm_add_pd(_mm_mul_pd(poly, r), c4);
        poly = _mm_add_pd(_mm_mul_pd(poly, r), c3);
        poly = _mm_add_pd(_mm_mul_pd(poly, r), c2);
        poly = _mm_add_pd(_mm_mul_pd(poly, r), c1);
        // Complete: exp(r) = 1 + r + r^2*(0.5 + r*P(r))
        poly = _mm_add_pd(_mm_mul_pd(poly, r), half);
        poly = _mm_add_pd(_mm_mul_pd(poly, r2), r);
        poly = _mm_add_pd(poly, one);

        // Scale by 2^n in two steps: n = n1 + n2 with n1 = n>>1, so each factor
        // 2^n1, 2^n2 has biased exponent n_k + 1023 in [485, 1535] and stays a
        // normal double even when n reaches -1076 (x = -746). The second multiply
        // rounds once into the subnormal range, giving graceful underflow to 0.
        // _mm_cvttpd_epi32 gives [n0, n1, 0, 0] as 4x32-bit (truncation is exact:
        // n_float is already integral); _mm_unpacklo_epi32 with zero gives
        // [n0, 0, n1, 0] as 32-bit = [n0, n1] as 64-bit. Zero-extension of
        // negative n_k is harmless: only the low 12 bits of n_k + 1023 survive
        // the 52-bit shift into the IEEE 754 exponent field.
        __m128i n_i32 = _mm_cvttpd_epi32(n_float);  // [n0,n1,0,0] as 4x32-bit
        __m128i n1_i32 = _mm_srai_epi32(n_i32, 1);  // floor(n/2), arithmetic shift
        __m128i n2_i32 = _mm_sub_epi32(n_i32, n1_i32);
        const __m128i zero = _mm_setzero_si128();
        const __m128i bias = _mm_set1_epi64x(1023LL);
        __m128i e1 = _mm_slli_epi64(_mm_add_epi64(_mm_unpacklo_epi32(n1_i32, zero), bias), 52);
        __m128i e2 = _mm_slli_epi64(_mm_add_epi64(_mm_unpacklo_epi32(n2_i32, zero), bias), 52);
        __m128d scale1 = _mm_castsi128_pd(e1);
        __m128d scale2 = _mm_castsi128_pd(e2);

        __m128d result = _mm_mul_pd(_mm_mul_pd(poly, scale1), scale2);
        _mm_storeu_pd(&results[i], result);
    }

    for (std::size_t i = simd_end; i < size; ++i)
        results[i] = std::exp(values[i]);
}

void VectorOps::vector_log_sse2(const double* values, double* results, std::size_t size) noexcept {
    if (!stats::arch::supports_sse2()) {
        return vector_log_fallback(values, results, size);
    }

    const __m128d one = _mm_set1_pd(1.0);
    const __m128d half = _mm_set1_pd(0.5);
    const __m128d two = _mm_set1_pd(2.0);
    const __m128d ln2_hi = _mm_set1_pd(0.693147180559945286226764);
    const __m128d ln2_lo = _mm_set1_pd(2.319046813846299558417771e-17);
    const __m128d sqrt2 = _mm_set1_pd(1.4142135623730950488016887242097);
    const __m128d neg_inf = _mm_set1_pd(-std::numeric_limits<double>::infinity());
    const __m128d pos_inf = _mm_set1_pd(std::numeric_limits<double>::infinity());
    const __m128d nan_val = _mm_set1_pd(std::numeric_limits<double>::quiet_NaN());
    const __m128d zero = _mm_setzero_pd();

    // SLEEF atanh series coefficients (identical to AVX/AVX2 paths)
    const __m128d c1 = _mm_set1_pd(0.6666666666667333541e+0);
    const __m128d c2 = _mm_set1_pd(0.3999999999635251990e+0);
    const __m128d c3 = _mm_set1_pd(0.2857142932794299317e+0);
    const __m128d c4 = _mm_set1_pd(0.2222214519839380009e+0);
    const __m128d c5 = _mm_set1_pd(0.1818605932937785996e+0);
    const __m128d c6 = _mm_set1_pd(0.1525629051003428716e+0);
    const __m128d c7 = _mm_set1_pd(0.1532076988502701353e+0);

    constexpr std::size_t W = arch::simd::SSE_DOUBLES;  // 2
    const std::size_t simd_end = (size / W) * W;

    for (std::size_t i = 0; i < simd_end; i += W) {
        __m128d x = _mm_loadu_pd(&values[i]);

        // Scale subnormal inputs by 2^54 before bit-level exponent/mantissa
        // extraction below: subnormals have no implicit leading mantissa bit, so
        // the "exponent field + forced mantissa bias" trick is only valid for
        // normalized doubles. Without this, log(denormal) silently returns a
        // value up to ~35 natural-log-units off (e.g. log(denorm_min()) came out
        // as -709.09 instead of -744.44). Same fix as vector_log_avx/avx2/avx512;
        // ported here 2026-07-19 after native SSE2 testing (via
        // LIBSTATS_MAX_SIMD_TIER) surfaced the gap for the first time.
        const __m128d min_normal = _mm_set1_pd(2.2250738585072014e-308);
        const __m128d scale_up = _mm_set1_pd(18014398509481984.0);  // 2^54
        __m128d is_denormal = _mm_cmplt_pd(x, min_normal);
        __m128d scaled_x = SSE2_BLEND(is_denormal, _mm_mul_pd(x, scale_up), x);

        // Exponent extraction: cast to int, srli_epi64 by 52, mask 11-bit field, subtract 1023.
        // _mm_srli_epi64 shifts each 64-bit element right: exponent lands in bits [0..10].
        // _mm_shuffle_epi32 + _mm_cvtepi32_pd converts the two 32-bit exponent values to double
        // without SSE4.1 _mm_cvtepi64_pd: the exponent fits in 32 bits (0..2046).
        __m128i xi = _mm_castpd_si128(scaled_x);
        __m128i exp_i = _mm_srli_epi64(xi, 52);
        exp_i = _mm_and_si128(exp_i, _mm_set1_epi64x(0x7FFLL));
        // exp_i = [exp0:64, exp1:64]; lower 32 bits of each 64-bit lane hold the value.
        // Shuffle to [exp0_lo32, exp1_lo32, _, _] then cvtepi32_pd uses positions [0] and [1].
        __m128i exp_i32 = _mm_shuffle_epi32(exp_i, _MM_SHUFFLE(0, 0, 2, 0));
        __m128d e = _mm_cvtepi32_pd(exp_i32);
        e = _mm_sub_pd(e, _mm_set1_pd(1023.0));
        // Undo the 2^54 scaling's contribution to the exponent for denormal lanes.
        e = SSE2_BLEND(is_denormal, _mm_sub_pd(e, _mm_set1_pd(54.0)), e);

        // Mantissa: clear exponent field, set exponent to 1023 (=> m in [1,2))
        __m128i mant_mask = _mm_set1_epi64x(0x000FFFFFFFFFFFFFLL);
        __m128i exp_bias = _mm_set1_epi64x(0x3FF0000000000000LL);
        __m128d m = _mm_castsi128_pd(_mm_or_si128(_mm_and_si128(xi, mant_mask), exp_bias));

        // Range adjust: if m > sqrt(2), halve m and increment e
        __m128d need_adj = _mm_cmpgt_pd(m, sqrt2);
        m = SSE2_BLEND(need_adj, _mm_mul_pd(m, half), m);
        e = SSE2_BLEND(need_adj, _mm_add_pd(e, one), e);

        // xr = (m-1)/(m+1); Horner: t = c7 + xr^2*(c6 + ... + xr^2*c1)
        __m128d xr = _mm_div_pd(_mm_sub_pd(m, one), _mm_add_pd(m, one));
        __m128d xr2 = _mm_mul_pd(xr, xr);
        __m128d t = c7;
        t = _mm_add_pd(_mm_mul_pd(t, xr2), c6);
        t = _mm_add_pd(_mm_mul_pd(t, xr2), c5);
        t = _mm_add_pd(_mm_mul_pd(t, xr2), c4);
        t = _mm_add_pd(_mm_mul_pd(t, xr2), c3);
        t = _mm_add_pd(_mm_mul_pd(t, xr2), c2);
        t = _mm_add_pd(_mm_mul_pd(t, xr2), c1);

        // log(m) = 2*xr + xr^3*t
        __m128d xr3 = _mm_mul_pd(xr, xr2);
        __m128d log_m = _mm_add_pd(_mm_mul_pd(xr, two), _mm_mul_pd(xr3, t));

        // log(x) = e*ln2_hi + log_m + e*ln2_lo  (same ordering as AVX2/NEON)
        __m128d result = _mm_add_pd(_mm_mul_pd(e, ln2_hi), log_m);
        result = _mm_add_pd(result, _mm_mul_pd(e, ln2_lo));

        // Special cases (x not in (0, +inf)) behind a branch: with AVX-512VL enabled the
        // blends compile to masked loads of their constants, which are slow while the
        // constants' page is unmapped (docs/PERFORMANCE_MEASUREMENT_AUDIT.md, M1).
        const __m128d ordinary = _mm_and_pd(_mm_cmpgt_pd(x, zero), _mm_cmplt_pd(x, pos_inf));
        if (_mm_movemask_pd(ordinary) != 3) [[unlikely]] {
            result = SSE2_BLEND(_mm_cmpeq_pd(x, zero), neg_inf, result);
            result = SSE2_BLEND(_mm_cmpeq_pd(x, pos_inf), pos_inf, result);
            result = SSE2_BLEND(_mm_cmplt_pd(x, zero), nan_val, result);
            result = SSE2_BLEND(_mm_cmpunord_pd(x, x), x, result);
        }

        _mm_storeu_pd(&results[i], result);
    }

    // Plain std::log like every other tier's tail: the previous `> 0 ? log : -inf` form
    // mapped NaN and negatives to -inf in the tail while the vector body gave NaN, so the
    // result depended on lane position (review 2026-08-21, NV1). log(0) = -inf is libm's.
    for (std::size_t i = simd_end; i < size; ++i)
        results[i] = std::log(values[i]);
}

void VectorOps::vector_pow_sse2(const double* base, double exponent, double* results,
                                std::size_t size) noexcept {
    if (!stats::arch::supports_sse2()) {
        return vector_pow_fallback(base, exponent, results, size);
    }

    // SSE2 lacks pow intrinsics, use scalar math
    for (std::size_t i = 0; i < size; ++i) {
        results[i] = std::pow(base[i], exponent);
    }
}

void VectorOps::vector_pow_elementwise_sse2(const double* base, const double* exponent,
                                            double* results, std::size_t size) noexcept {
    if (!stats::arch::supports_sse2()) {
        // Fallback to scalar implementation
        for (std::size_t i = 0; i < size; ++i) {
            results[i] = std::pow(base[i], exponent[i]);
        }
        return;
    }

    // SSE2 lacks pow intrinsics, use scalar math for element-wise power
    for (std::size_t i = 0; i < size; ++i) {
        results[i] = std::pow(base[i], exponent[i]);
    }
}

// Clean-room quadrant-reduction cos/sin (issue #95), SSE2 plain-arithmetic
// form -- ported structurally from libhmm's cos_pd/sin_pd(__m128d) (issue
// #74 there), itself ported from this project's own vector_cos_neon. See
// docs/NEON_TRIG_DERIVATION.md and docs/NEON_TRIG_DIVERGENCE_AUDIT.md for
// the mathematics; scripts/gen_trig_cleanroom_table.py regenerates
// src/trig_cleanroom_data.inc, the one table every tier includes (#107).
// No third-party source.
#include "trig_cleanroom_data.inc"

// SSE2 blend helper — no _mm_blendv_pd before SSE4.1. Selects trueValue where
// mask = all-ones, falseValue where mask = all-zeros (distinct from the
// SSE2_BLEND macro above, which is scoped to vector_log_sse2/vector_erf_sse2
// and already #undef'd by this point in the file).
[[nodiscard]] static inline __m128d sse2_blend(__m128d mask, __m128d trueValue,
                                               __m128d falseValue) noexcept {
    return _mm_or_pd(_mm_and_pd(mask, trueValue), _mm_andnot_pd(mask, falseValue));
}

// Reduction shared by cos_sse2/sin_sse2 cores: x = n*(pi/2) + r, n =
// round(x*2/pi) via the cvt round-trip (exact-product lemma holds for
// |n| <= 5,340,354, i.e. |x| <= kTrigDMax = 2^23); r/rlo carry the reduced
// argument compensated. SSE2 has no FMA, so every step is plain mul+add/sub;
// this loses nothing here because every nf*p_k product is exact by the
// 30-bit-split construction (kTrigPio2) -- a plain rounded subtract after an
// exact multiply commits the identical single rounding step an FMA would.
// n32 has no SSE4.1 cvtepi32_epi64: bit0/bit1 are read off a duplicated
// 32-bit shuffle instead of a true 64-bit sign-extension (sufficient: only
// the low 2 bits of each lane are ever inspected).
static inline void trig_reduce_2pd(__m128d x, __m128d& r, __m128d& rlo, __m128i& n64) noexcept {
    const __m128i n32 = _mm_cvtpd_epi32(_mm_mul_pd(x, _mm_set1_pd(kTrigTwoOverPi)));
    const __m128d nf = _mm_cvtepi32_pd(n32);  // exact
    n64 = _mm_shuffle_epi32(n32, _MM_SHUFFLE(1, 1, 0, 0));

    r = _mm_sub_pd(x, _mm_mul_pd(nf, _mm_set1_pd(kTrigPio2[0])));  // exact (step 1)
    rlo = _mm_setzero_pd();
    for (int k = 1; k < 4; ++k) {
        const __m128d pk = _mm_set1_pd(kTrigPio2[k]);
        const __m128d rk = _mm_sub_pd(r, _mm_mul_pd(nf, pk));
        const __m128d e = _mm_sub_pd(_mm_sub_pd(r, rk), _mm_mul_pd(nf, pk));
        rlo = _mm_add_pd(rlo, e);
        r = rk;
    }
}

// Degree-6 minimax parity cores on u = r*r; cos's 1 - u/2 head is split into
// an exact (h, hl) pair (kTrigCosC[0] == -0.5 exactly, generator-asserted).
static inline void trig_cores_2pd(__m128d r, __m128d rlo, __m128d& s_core,
                                  __m128d& c_core) noexcept {
    const __m128d u = _mm_mul_pd(r, r);

    __m128d ps = _mm_set1_pd(kTrigSinC[6]);
    for (int i = 5; i >= 0; --i)
        ps = _mm_add_pd(_mm_set1_pd(kTrigSinC[i]), _mm_mul_pd(ps, u));
    s_core = _mm_add_pd(r, _mm_add_pd(rlo, _mm_mul_pd(_mm_mul_pd(r, u), ps)));

    __m128d pc = _mm_set1_pd(kTrigCosC[6]);
    for (int i = 5; i >= 1; --i)
        pc = _mm_add_pd(_mm_set1_pd(kTrigCosC[i]), _mm_mul_pd(pc, u));
    const __m128d one_c = _mm_set1_pd(1.0);
    const __m128d half_c = _mm_set1_pd(0.5);
    const __m128d h = _mm_sub_pd(one_c, _mm_mul_pd(u, half_c));  // 1 - u/2, exact
    const __m128d hl =
        _mm_sub_pd(_mm_sub_pd(one_c, h), _mm_mul_pd(u, half_c));  // (1-h) - u/2, exact
    __m128d mc = _mm_add_pd(hl, _mm_mul_pd(_mm_mul_pd(u, u), pc));
    mc = _mm_sub_pd(mc, _mm_mul_pd(r, rlo));  // first-order effect of compensated reduction
    c_core = _mm_add_pd(h, mc);
}

void VectorOps::vector_cos_sse2(const double* input, double* output, std::size_t size) noexcept {
    if (!stats::arch::supports_sse2()) {
        return vector_cos_fallback(input, output, size);
    }

    // Clean-room quadrant-reduction cos(x) for |x| <= kTrigDMax (2^23);
    // scalar fixup beyond (and for inf; NaN self-propagates, see the
    // reduction comment on trig_reduce_2pd and NEON's fixupSpecial note).
    // Quadrant table: q=0:+c 1:-s 2:-c 3:+s -> swap core on bit0, sign on
    // bit1 XOR bit0 (both taken from the low bits of n's two's-complement
    // form). Expect ~1.5 ULP landing here (plain Horner, no FMA) vs ~0.8 for
    // the FMA tiers -- see trig_reduce_2pd's comment for why the reduction
    // itself loses nothing.
    constexpr std::size_t W = arch::simd::SSE_DOUBLES;
    const std::size_t simd_end = (size / W) * W;
    const __m128d domain_bound = _mm_set1_pd(kTrigDMax);
    const __m128d sign_mask = _mm_set1_pd(-0.0);
    const __m128i one_i = _mm_set1_epi64x(1);

    for (std::size_t i = 0; i < simd_end; i += W) {
        __m128d x = _mm_loadu_pd(&input[i]);
        __m128d ax = _mm_andnot_pd(sign_mask, x);

        __m128d r, rlo;
        __m128i n64;
        trig_reduce_2pd(x, r, rlo, n64);
        __m128d s_core, c_core;
        trig_cores_2pd(r, rlo, s_core, c_core);

        const __m128i bit0 = _mm_and_si128(n64, one_i);
        const __m128i bit1 = _mm_and_si128(_mm_srli_epi64(n64, 1), one_i);
        // all-ones iff bit0 set (0 - 1 = -1 = all-ones; 0 - 0 = 0), for sse2_blend.
        const __m128d swap_mask = _mm_castsi128_pd(_mm_sub_epi64(_mm_setzero_si128(), bit0));
        const __m128d cv = sse2_blend(swap_mask, s_core, c_core);
        const __m128i sign_bit = _mm_xor_si128(bit1, bit0);
        const __m128d sign_v = _mm_castsi128_pd(_mm_slli_epi64(sign_bit, 63));
        _mm_storeu_pd(&output[i], _mm_xor_pd(cv, sign_v));

        // Out-of-domain / inf fixup decided from the pre-store REGISTER value
        // `x`, so this stays correct when output aliases input.
        const int mask = _mm_movemask_pd(_mm_cmpgt_pd(ax, domain_bound));
        if (mask) {
            alignas(16) double xbuf[2];
            _mm_store_pd(xbuf, x);
            if (mask & 1)
                output[i + 0] = std::cos(xbuf[0]);
            if (mask & 2)
                output[i + 1] = std::cos(xbuf[1]);
        }
    }

    for (std::size_t i = simd_end; i < size; ++i) {
        output[i] = std::cos(input[i]);
    }
}

void VectorOps::vector_sin_sse2(const double* input, double* output, std::size_t size) noexcept {
    if (!stats::arch::supports_sse2()) {
        return vector_sin_fallback(input, output, size);
    }

    // Clean-room quadrant-reduction sin(x) -- see vector_cos_sse2's comment
    // for the domain contract and reduction discipline; identical here.
    // Quadrant table: q=0:+s 1:+c 2:-s 3:-c -> swap core on bit0 (opposite
    // selection order from cos), sign on bit1 alone. Computed from the
    // quadrant table directly, NOT cos(x - pi/2) (that composition loses
    // accuracy through the extra subtraction).
    constexpr std::size_t W = arch::simd::SSE_DOUBLES;
    const std::size_t simd_end = (size / W) * W;
    const __m128d domain_bound = _mm_set1_pd(kTrigDMax);
    const __m128d sign_mask = _mm_set1_pd(-0.0);
    const __m128i one_i = _mm_set1_epi64x(1);

    for (std::size_t i = 0; i < simd_end; i += W) {
        __m128d x = _mm_loadu_pd(&input[i]);
        __m128d ax = _mm_andnot_pd(sign_mask, x);

        __m128d r, rlo;
        __m128i n64;
        trig_reduce_2pd(x, r, rlo, n64);
        __m128d s_core, c_core;
        trig_cores_2pd(r, rlo, s_core, c_core);

        const __m128i bit0 = _mm_and_si128(n64, one_i);
        const __m128i bit1 = _mm_and_si128(_mm_srli_epi64(n64, 1), one_i);
        const __m128d swap_mask = _mm_castsi128_pd(_mm_sub_epi64(_mm_setzero_si128(), bit0));
        const __m128d sv = sse2_blend(swap_mask, c_core, s_core);
        const __m128d sign_v = _mm_castsi128_pd(_mm_slli_epi64(bit1, 63));
        __m128d result = _mm_xor_pd(sv, sign_v);
        // IEEE sign-of-zero: for x = -0 the core computes (-0) + (+0) = +0,
        // dropping the sign; sin(+/-0) must be +/-0 exactly. x == 0 matches
        // both zeros and no other double, so blend x itself back in.
        result = sse2_blend(_mm_cmpeq_pd(x, _mm_setzero_pd()), x, result);
        _mm_storeu_pd(&output[i], result);

        const int mask = _mm_movemask_pd(_mm_cmpgt_pd(ax, domain_bound));
        if (mask) {
            alignas(16) double xbuf[2];
            _mm_store_pd(xbuf, x);
            if (mask & 1)
                output[i + 0] = std::sin(xbuf[0]);
            if (mask & 2)
                output[i + 1] = std::sin(xbuf[1]);
        }
    }

    for (std::size_t i = simd_end; i < size; ++i) {
        output[i] = std::sin(input[i]);
    }
}

}  // namespace ops
}  // namespace simd
}  // namespace stats

#define LIBSTATS_BATCH_KERNELS_SSE2
#define LIBSTATS_BATCH_KERNELS_TABLE kBatchKernelsSse2
#include "batch_kernels.inc"
