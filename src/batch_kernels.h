#pragma once

// Batch kernels shared by the distributions: one source (batch_kernels.inc), compiled into every
// tier's translation unit over a small vector wrapper, and reached through batchKernels().
//
// Rules for a kernel:
//  - It settles the edge of the support in the same pass, by a select. A second pass that patches
//    results branches per element and costs more than the arithmetic (#361).
//  - Edge values arrive as run-time parameters. A constant in a select compiles to a masked load,
//    which is slow for as long as its page is unmapped (docs/PERFORMANCE_MEASUREMENT_AUDIT.md, M1).
//  - An out-of-support element must not reach exp as −∞: the result underflows, which is slow
//    (1.6x for a quarter of the batch on Zen 4). Give exp an ordinary argument there, such as 0,
//    and settle the result after it.
//  - The operations and their order are the scalar tail's, so every tier and every position in the
//    batch give the same bits.
//  - No variable is named near or far: the Windows headers define both as macros.
//  - y may be the output array; x may not, unless y and x are the same array.

#include <cstddef>
#include <cstdint>
#include <limits>

namespace stats::detail {

// Where x lies outside [lo, hi] the result is `out`; NaN is not outside and goes through the
// formula. To make a bound exclusive, pass the next representable value.
struct SupportRange {
    double lo;
    double hi;
    double out;
};

inline constexpr SupportRange kAnywhere{-std::numeric_limits<double>::infinity(),
                                        std::numeric_limits<double>::infinity(), 0.0};

// The AVX tier (no FMA) starts each pass with up to three single elements, after which its output
// is 32-byte aligned: on Ivy Bridge a misaligned output cost cheap kernels up to 1.32x
// (docs/bench-evidence/2026-12-29-I-step44/). Passes shorter than this do not repay it. An
// element's bits do not depend on its place in the batch, so results are the same. The later tiers
// gain nothing.
inline constexpr std::size_t kAlignedHeadMin = 1024;

struct BatchKernels {
    // x outside: out; NaN: x; else in.
    void (*constant)(const double* x, double* r, std::size_t n, double in, SupportRange s);
    // x < lo: 0; x > hi: above; else (x - origin) / width.
    void (*linear_cdf)(const double* x, double* r, std::size_t n, double origin, double width,
                       double lo, double hi, double above);
    // x < lo: 0; x >= hi: above; else (floor(x) - lo + 1) * inv_range. lo and hi are int values.
    void (*discrete_cdf)(const double* x, double* r, std::size_t n, double lo, double hi,
                         double inv_range, double above);
    // y
    void (*settle)(const double* y, const double* x, double* r, std::size_t n, SupportRange s);
    // x == lo: at_lo; x == hi: at_hi; outside: out; else y
    void (*settle_ends)(const double* y, const double* x, double* r, std::size_t n, double at_lo,
                        double at_hi, SupportRange s);
    // y * c + k
    void (*affine)(const double* y, const double* x, double* r, std::size_t n, double c, double k,
                   SupportRange s);
    // y * c + k, for a support without bounds. Returns false if some |x| is 1e150 or more, or x is
    // NaN: there x * x may have overflowed on the way to y, and the caller must check.
    bool (*affine_checked)(const double* y, const double* x, double* r, std::size_t n, double c,
                           double k);
    // (y + shift) * c
    void (*shift_scale)(const double* y, const double* x, double* r, std::size_t n, double shift,
                        double c, SupportRange s);
    // (x + shift) / d
    void (*shift_divide)(const double* x, double* r, std::size_t n, double shift, double d,
                         SupportRange s);
    // (y * y) * c + k
    void (*square_affine)(const double* y, const double* x, double* r, std::size_t n, double c,
                          double k, SupportRange s);
    // z = x + shift; (z * z) * c + k. -0 as the shift or as k changes nothing.
    void (*shift_square_affine)(const double* x, double* r, std::size_t n, double shift, double c,
                                double k);
    // (x * c) * x
    void (*scale_square)(const double* x, double* r, std::size_t n, double c, SupportRange s);
    // (p * a + q * b) + k
    void (*weighted_sum)(const double* p, const double* q, double* r, std::size_t n, double a,
                         double b, double k);
    // z = (x - mu) / sigma; (z * z) * c + k
    void (*standard_square)(const double* x, double* r, std::size_t n, double mu, double sigma,
                            double c, double k, SupportRange s);
    // |x + shift| * c + k
    void (*abs_affine)(const double* x, double* r, std::size_t n, double shift, double c, double k);
    // (lx + (x * x) * c) + k, with lx = log(x)
    void (*log_plus_square)(const double* lx, const double* x, double* r, std::size_t n, double c,
                            double k, SupportRange s);
    // z = lx + shift; ((z * z) * c - lx) + k, with lx = log(x)
    void (*lognormal_log_density)(const double* lx, const double* x, double* r, std::size_t n,
                                  double shift, double c, double k, SupportRange s);
    // (lx * c - e) + k, with lx = log(x) and e = (x / scale)^shape; at x = 0, at_zero
    void (*weibull_log_density)(const double* e, const double* lx, const double* x, double* r,
                                std::size_t n, double c, double k, double at_zero, SupportRange s);
    // (-e - z) + k, with e = exp(-z)
    void (*gumbel_log_density)(const double* e, const double* z, double* r, std::size_t n, double k,
                               SupportRange s);
    // z >= 0: 1 / (1 + e); else e / (1 + e), with e = exp(-|z|)
    void (*logistic_cdf)(const double* e, const double* z, double* r, std::size_t n);
    // z = (x - location) * inv_scale; c / (1 + z * z). Returns false if some |z| > 1e150 or z is
    // NaN: there the caller must recompute.
    bool (*cauchy_density)(const double* x, double* r, std::size_t n, double location,
                           double inv_scale, double c);
    // (lx * c + k) + x * d, with lx = log(x)
    void (*log_linear)(const double* lx, const double* x, double* r, std::size_t n, double c,
                       double k, double d);
    // log1pmx_series((beta * x - alpha) / alpha). Returns false if some argument is outside the
    // series' range or NaN: there the caller must recompute.
    bool (*gamma_series)(const double* x, double* r, std::size_t n, double alpha, double beta);
    // withRateProductRounding((alpha * series + k) - lx, alpha, beta, x, beta * x) of gamma.cpp,
    // with lx = log(x). Null on the tiers without a fused multiply-add.
    void (*gamma_finish)(const double* series, const double* lx, const double* x, double* r,
                         std::size_t n, double alpha, double beta, double k);
    // a * log1pmx_series((x - x0) / x0) + b * log1pmx_series((x0 - x) / y0). Returns false as
    // gamma_series does.
    bool (*beta_series)(const double* x, double* r, std::size_t n, double a, double b, double x0,
                        double y0);
    // The same with either series, out of its range, replaced by lu - u or lv - v; lu = log(x / x0)
    // and lv = log((1 - x) / y0), with u and v beta_series' arguments.
    void (*beta_far)(const double* x, const double* lu, const double* lv, double* r, std::size_t n,
                     double a, double b, double x0, double y0);
    // ((series + k) - lx) - l1mx, with lx = log(x) and l1mx = log(1 - x)
    void (*beta_finish)(const double* series, const double* lx, const double* l1mx, double* r,
                        std::size_t n, double k);
    // lu - ((u - 1) - x) / u, with u = 1 + x and lu = log(u). Returns false if some x is 0,
    // infinite, NaN or not above -1: there the caller must recompute.
    bool (*log1p_finish)(const double* lu, const double* u, const double* x, double* r,
                         std::size_t n);
    // |x| < 0.5: x * (1 + x/2! + ... + x^15/16!); else e - one, with e = exp(x) and one = 1.
    // Returns false if some x is 0, infinite or NaN: there the caller must recompute.
    bool (*expm1_finish)(const double* e, const double* x, double* r, std::size_t n, double one);
    // y + reciprocalArgumentCorrection(x, inv_x, alpha, beta) of inverse_gamma.cpp. Null on the
    // tiers without a fused multiply-add.
    void (*add_reciprocal_correction)(const double* y, const double* inv_x, const double* x,
                                      double* r, std::size_t n, double alpha, double beta);
};

// The table of the best tier this CPU runs, the same tier as VectorOps.
const BatchKernels& batchKernels() noexcept;

}  // namespace stats::detail
