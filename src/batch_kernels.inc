// The one source of the batch kernels (batch_kernels.h). Each tier's translation unit defines
// LIBSTATS_BATCH_KERNELS_TABLE, the name of the table to define, and includes this file at global
// scope. Everything but the table has internal linkage: each unit is built with its own
// instruction-set flags, so a shared inline function could reach a CPU that cannot run it.

#include "batch_kernels.h"

#if defined(LIBSTATS_BATCH_KERNELS_FMA)
    #include <cmath>
#endif

#if defined(LIBSTATS_BATCH_KERNELS_AVX512) || defined(LIBSTATS_BATCH_KERNELS_AVX)
    #include <immintrin.h>
#elif defined(LIBSTATS_BATCH_KERNELS_SSE2)
    #include <emmintrin.h>
#elif defined(LIBSTATS_BATCH_KERNELS_NEON)
    #include <arm_neon.h>
#endif

namespace stats::detail {
namespace {

// Named constants, so no kernel calls std::numeric_limits: cl.exe emits what is called as a function
// of its own, compiled for this file's tier, which the linker may give to the whole program (#343).
[[maybe_unused]] constexpr double kInf = std::numeric_limits<double>::infinity();
[[maybe_unused]] constexpr double kMinNormal = std::numeric_limits<double>::min();
[[maybe_unused]] constexpr double kMaxFinite = std::numeric_limits<double>::max();

// One element: the tails, and the whole batch without SIMD.
struct ScalarVec {
    using R = double;
    using M = bool;
    static constexpr std::size_t W = 1;
    static R load(const double* p) { return *p; }
    static void store(double* p, R v) { *p = v; }
    static R set(double d) { return d; }
    static R add(R a, R b) { return a + b; }
    static R sub(R a, R b) { return a - b; }
    static R mul(R a, R b) { return a * b; }
    static R div(R a, R b) { return a / b; }
    static R abs(R a) { return a < 0.0 ? -a : a + 0.0; }  // -0 + 0 is +0
    static M lt(R a, R b) { return a < b; }
    static M eq(R a, R b) { return a == b; }
    static M isnan(R a) { return a != a; }
    static M either(M a, M b) { return a || b; }
    static bool all(M m) { return m; }
    static R select(M m, R yes, R no) { return m ? yes : no; }
#if defined(LIBSTATS_BATCH_KERNELS_FMA)
    static R fma(R a, R b, R c) { return std::fma(a, b, c); }    // a * b + c, rounded once
    static R fms(R a, R b, R c) { return std::fma(a, b, -c); }   // a * b - c, rounded once
    static R fnma(R a, R b, R c) { return std::fma(-a, b, c); }  // c - a * b, rounded once
#endif
    // For |a| < 2^31 only.
    static R floor(R a) {
        const R t = static_cast<double>(static_cast<int>(a));
        return t > a ? t - 1.0 : t;
    }
};

#if defined(LIBSTATS_BATCH_KERNELS_AVX512)
struct Vec {
    using R = __m512d;
    using M = __mmask8;
    static constexpr std::size_t W = 8;
    static R load(const double* p) { return _mm512_loadu_pd(p); }
    static void store(double* p, R v) { _mm512_storeu_pd(p, v); }
    // In a register, or a compiler may fold it into an operation under a mask (M1).
    static R set(double d) { return stats::simd::ops::held(_mm512_set1_pd(d)); }
    static R add(R a, R b) { return _mm512_add_pd(a, b); }
    static R sub(R a, R b) { return _mm512_sub_pd(a, b); }
    static R mul(R a, R b) { return _mm512_mul_pd(a, b); }
    static R div(R a, R b) { return _mm512_div_pd(a, b); }
    static R abs(R a) { return _mm512_abs_pd(a); }
    static R fma(R a, R b, R c) { return _mm512_fmadd_pd(a, b, c); }
    static R fms(R a, R b, R c) { return _mm512_fmsub_pd(a, b, c); }
    static R fnma(R a, R b, R c) { return _mm512_fnmadd_pd(a, b, c); }
    static M lt(R a, R b) { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); }
    static M eq(R a, R b) { return _mm512_cmp_pd_mask(a, b, _CMP_EQ_OQ); }
    static M isnan(R a) { return _mm512_cmp_pd_mask(a, a, _CMP_UNORD_Q); }
    static M either(M a, M b) { return static_cast<M>(a | b); }
    static bool all(M m) { return m == 0xFF; }
    static R select(M m, R yes, R no) { return _mm512_mask_blend_pd(m, no, yes); }
    static R floor(R a) {
        return _mm512_roundscale_pd(a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    }
};
#elif defined(LIBSTATS_BATCH_KERNELS_AVX)
struct Vec {
    using R = __m256d;
    using M = __m256d;
    static constexpr std::size_t W = 4;
    static R load(const double* p) { return _mm256_loadu_pd(p); }
    static void store(double* p, R v) { _mm256_storeu_pd(p, v); }
    static R set(double d) { return _mm256_set1_pd(d); }
    static R add(R a, R b) { return _mm256_add_pd(a, b); }
    static R sub(R a, R b) { return _mm256_sub_pd(a, b); }
    static R mul(R a, R b) { return _mm256_mul_pd(a, b); }
    static R div(R a, R b) { return _mm256_div_pd(a, b); }
    static R abs(R a) { return _mm256_andnot_pd(_mm256_set1_pd(-0.0), a); }
    #if defined(LIBSTATS_BATCH_KERNELS_FMA)
    static R fma(R a, R b, R c) { return _mm256_fmadd_pd(a, b, c); }
    static R fms(R a, R b, R c) { return _mm256_fmsub_pd(a, b, c); }
    static R fnma(R a, R b, R c) { return _mm256_fnmadd_pd(a, b, c); }
    #endif
    static M lt(R a, R b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
    static M eq(R a, R b) { return _mm256_cmp_pd(a, b, _CMP_EQ_OQ); }
    static M isnan(R a) { return _mm256_cmp_pd(a, a, _CMP_UNORD_Q); }
    static M either(M a, M b) { return _mm256_or_pd(a, b); }
    static bool all(M m) { return _mm256_movemask_pd(m) == 0xF; }
    static R select(M m, R yes, R no) { return _mm256_blendv_pd(no, yes, m); }
    static R floor(R a) { return _mm256_floor_pd(a); }
};
#elif defined(LIBSTATS_BATCH_KERNELS_SSE2)
struct Vec {
    using R = __m128d;
    using M = __m128d;
    static constexpr std::size_t W = 2;
    static R load(const double* p) { return _mm_loadu_pd(p); }
    static void store(double* p, R v) { _mm_storeu_pd(p, v); }
    static R set(double d) { return _mm_set1_pd(d); }
    static R add(R a, R b) { return _mm_add_pd(a, b); }
    static R sub(R a, R b) { return _mm_sub_pd(a, b); }
    static R mul(R a, R b) { return _mm_mul_pd(a, b); }
    static R div(R a, R b) { return _mm_div_pd(a, b); }
    static R abs(R a) { return _mm_andnot_pd(_mm_set1_pd(-0.0), a); }
    static M lt(R a, R b) { return _mm_cmplt_pd(a, b); }
    static M eq(R a, R b) { return _mm_cmpeq_pd(a, b); }
    static M isnan(R a) { return _mm_cmpunord_pd(a, a); }
    static M either(M a, M b) { return _mm_or_pd(a, b); }
    static bool all(M m) { return _mm_movemask_pd(m) == 3; }
    static R select(M m, R yes, R no) {
        return _mm_or_pd(_mm_and_pd(m, yes), _mm_andnot_pd(m, no));
    }
    // For |a| < 2^31 only: SSE2 has no floor instruction.
    static R floor(R a) {
        const R t = _mm_cvtepi32_pd(_mm_cvttpd_epi32(a));
        return _mm_sub_pd(t, _mm_and_pd(_mm_cmpgt_pd(t, a), _mm_set1_pd(1.0)));
    }
};
#elif defined(LIBSTATS_BATCH_KERNELS_NEON)
struct Vec {
    using R = float64x2_t;
    using M = uint64x2_t;
    static constexpr std::size_t W = 2;
    static R load(const double* p) { return vld1q_f64(p); }
    static void store(double* p, R v) { vst1q_f64(p, v); }
    static R set(double d) { return vdupq_n_f64(d); }
    static R add(R a, R b) { return vaddq_f64(a, b); }
    static R sub(R a, R b) { return vsubq_f64(a, b); }
    static R mul(R a, R b) { return vmulq_f64(a, b); }
    static R div(R a, R b) { return vdivq_f64(a, b); }
    static R abs(R a) { return vabsq_f64(a); }
    static R fma(R a, R b, R c) { return vfmaq_f64(c, a, b); }
    static R fms(R a, R b, R c) { return vfmaq_f64(vnegq_f64(c), a, b); }
    static R fnma(R a, R b, R c) { return vfmsq_f64(c, a, b); }
    static M lt(R a, R b) { return vcltq_f64(a, b); }
    static M eq(R a, R b) { return vceqq_f64(a, b); }
    static M isnan(R a) { return vceqzq_u64(vceqq_f64(a, a)); }
    static M either(M a, M b) {
        M m = vorrq_u64(a, b);
        // Hides m: before a select, AppleClang 21 turns "a or b" into "not a and not b", one more
        // operation per vector (Uniform PDF 1.18x on M1).
#if defined(__GNUC__) || defined(__clang__)
        __asm__("" : "+w"(m));
#endif
        return m;
    }
    static bool all(M m) { return (vgetq_lane_u64(m, 0) & vgetq_lane_u64(m, 1)) != 0; }
    static R select(M m, R yes, R no) { return vbslq_f64(m, yes, no); }
    static R floor(R a) { return vrndmq_f64(a); }
};
#else
using Vec = ScalarVec;
#endif

// Calls body(tag, i) for each vector of Vec::W elements, then for each element left over. r is the
// output the body stores to.
template <class Body>
inline void forEach(std::size_t n, [[maybe_unused]] const double* r, const Body& body) {
    std::size_t i = 0;
#if defined(LIBSTATS_BATCH_KERNELS_AVX) && !defined(LIBSTATS_BATCH_KERNELS_FMA)
    // AVX tier only: single elements up to a 32-byte boundary of r, so that no store straddles one
    // (batch_kernels.h, kAlignedHeadMin).
    if (n >= kAlignedHeadMin) {
        const std::size_t head = (32 - reinterpret_cast<std::uintptr_t>(r) % 32) % 32 / 8;
        for (; i < head; ++i) {
    #if defined(__GNUC__) || defined(__clang__)
            __asm__("" : "+r"(i));  // as in the tail below
    #endif
            body(ScalarVec{}, i);
        }
    }
#endif
#if defined(LIBSTATS_BATCH_KERNELS_NEON)
    // The end is fixed first: with i + W <= n AppleClang 21 keeps a second counter, two more
    // instructions per vector, which the cheapest kernels feel on M1.
    for (const std::size_t end = n - n % Vec::W; i < end; i += Vec::W)
        body(Vec{}, i);
#else
    for (; i + Vec::W <= n; i += Vec::W)
        body(Vec{}, i);
#endif
    for (; i < n; ++i) {
        // Hides i, so that no compiler vectorizes the tail: it is shorter than a vector, so the
        // vector loop never runs, yet clang adds one with constants under masks (M1).
#if defined(__GNUC__) || defined(__clang__)
        __asm__("" : "+r"(i));
#endif
        body(ScalarVec{}, i);
    }
}

template <class V>
inline typename V::R settle(typename V::R x, typename V::R r, const SupportRange& s) {
    return V::select(V::either(V::lt(x, V::set(s.lo)), V::lt(V::set(s.hi), x)), V::set(s.out), r);
}

void constantKernel(const double* x, double* r, std::size_t n, double in, SupportRange s) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        V::store(r + i, V::select(V::isnan(v), v, settle<V>(v, V::set(in), s)));
    });
}

void linearCdfKernel(const double* x, double* r, std::size_t n, double origin, double width,
                     double lo, double hi, double above) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        auto q = V::div(V::sub(v, V::set(origin)), V::set(width));
        q = V::select(V::lt(v, V::set(lo)), V::set(0.0), q);
        V::store(r + i, V::select(V::lt(V::set(hi), v), V::set(above), q));
    });
}

void discreteCdfKernel(const double* x, double* r, std::size_t n, double lo, double hi,
                       double inv_range, double above) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        const auto below = V::lt(v, V::set(lo));
        const auto inside = V::lt(v, V::set(hi));  // or below
        // lo in the lanes outside, so that floor and the scalar conversion stay in range
        const auto safe = V::select(below, V::set(lo), V::select(inside, v, V::set(lo)));
        auto q = V::mul(V::add(V::sub(V::floor(safe), V::set(lo)), V::set(1.0)), V::set(inv_range));
        q = V::select(below, V::set(0.0), V::select(inside, q, V::set(above)));
        V::store(r + i, V::select(V::isnan(v), v, q));
    });
}

void settleKernel(const double* y, const double* x, double* r, std::size_t n, SupportRange s) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        V::store(r + i, settle<V>(V::load(x + i), V::load(y + i), s));
    });
}

void settleEndsKernel(const double* y, const double* x, double* r, std::size_t n, double at_lo,
                      double at_hi, SupportRange s) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        auto q = settle<V>(v, V::load(y + i), s);
        q = V::select(V::eq(v, V::set(s.lo)), V::set(at_lo), q);
        V::store(r + i, V::select(V::eq(v, V::set(s.hi)), V::set(at_hi), q));
    });
}

// Here and in squareAffineKernel, y == x gets a loop of its own with one load: the compiler cannot
// merge the two, and on Ivy Bridge the second costs up to 1.3x where the input is misaligned
// (docs/bench-evidence/2026-12-30-I-f9/).
void affineKernel(const double* y, const double* x, double* r, std::size_t n, double c, double k,
                  SupportRange s) {
    if (y == x) {
        forEach(n, r, [=]<class V>(V, std::size_t i) {
            const auto v = V::load(x + i);
            V::store(r + i, settle<V>(v, V::add(V::mul(v, V::set(c)), V::set(k)), s));
        });
        return;
    }
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        const auto q = V::add(V::mul(V::load(y + i), V::set(c)), V::set(k));
        V::store(r + i, settle<V>(v, q, s));
    });
}

bool affineCheckedKernel(const double* y, const double* x, double* r, std::size_t n, double c,
                         double k) {
    bool ordinary = true;
    forEach(n, r, [=, &ordinary]<class V>(V, std::size_t i) {
        ordinary &= V::all(V::lt(V::abs(V::load(x + i)), V::set(1e150)));
        V::store(r + i, V::add(V::mul(V::load(y + i), V::set(c)), V::set(k)));
    });
    return ordinary;
}

void shiftScaleKernel(const double* y, const double* x, double* r, std::size_t n, double shift,
                      double c, SupportRange s) {
    // kAnywhere: nothing lies outside, so x is neither read nor tested.
    if (s.lo == kAnywhere.lo && s.hi == kAnywhere.hi) {
        forEach(n, r, [=]<class V>(V, std::size_t i) {
            V::store(r + i, V::mul(V::add(V::load(y + i), V::set(shift)), V::set(c)));
        });
        return;
    }
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        const auto q = V::mul(V::add(V::load(y + i), V::set(shift)), V::set(c));
        V::store(r + i, settle<V>(v, q, s));
    });
}

void shiftDivideKernel(const double* x, double* r, std::size_t n, double shift, double d,
                       SupportRange s) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        V::store(r + i, settle<V>(v, V::div(V::add(v, V::set(shift)), V::set(d)), s));
    });
}

void squareAffineKernel(const double* y, const double* x, double* r, std::size_t n, double c,
                        double k, SupportRange s) {
    if (y == x) {
        forEach(n, r, [=]<class V>(V, std::size_t i) {
            const auto v = V::load(x + i);
            const auto q = V::add(V::mul(V::mul(v, v), V::set(c)), V::set(k));
            V::store(r + i, settle<V>(v, q, s));
        });
        return;
    }
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        const auto w = V::load(y + i);
        const auto q = V::add(V::mul(V::mul(w, w), V::set(c)), V::set(k));
        V::store(r + i, settle<V>(v, q, s));
    });
}

void shiftSquareAffineKernel(const double* x, double* r, std::size_t n, double shift, double c,
                             double k) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto z = V::add(V::load(x + i), V::set(shift));
        V::store(r + i, V::add(V::mul(V::mul(z, z), V::set(c)), V::set(k)));
    });
}

void scaleSquareKernel(const double* x, double* r, std::size_t n, double c, SupportRange s) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        V::store(r + i, settle<V>(v, V::mul(V::mul(v, V::set(c)), v), s));
    });
}

void weightedSumKernel(const double* p, const double* q, double* r, std::size_t n, double a,
                       double b, double k) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto t = V::add(V::mul(V::load(p + i), V::set(a)), V::mul(V::load(q + i), V::set(b)));
        V::store(r + i, V::add(t, V::set(k)));
    });
}

void standardSquareKernel(const double* x, double* r, std::size_t n, double mu, double sigma,
                          double c, double k, SupportRange s) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        const auto z = V::div(V::sub(v, V::set(mu)), V::set(sigma));
        const auto q = V::add(V::mul(V::mul(z, z), V::set(c)), V::set(k));
        V::store(r + i, settle<V>(v, q, s));
    });
}

void absAffineKernel(const double* x, double* r, std::size_t n, double shift, double c, double k) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto a = V::abs(V::add(V::load(x + i), V::set(shift)));
        V::store(r + i, V::add(V::mul(a, V::set(c)), V::set(k)));
    });
}

void logPlusSquareKernel(const double* lx, const double* x, double* r, std::size_t n, double c,
                         double k, SupportRange s) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        const auto q = V::add(V::load(lx + i), V::mul(V::mul(v, v), V::set(c)));
        V::store(r + i, settle<V>(v, V::add(q, V::set(k)), s));
    });
}

void lognormalLogDensityKernel(const double* lx, const double* x, double* r, std::size_t n,
                               double shift, double c, double k, SupportRange s) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto l = V::load(lx + i);
        const auto z = V::add(l, V::set(shift));
        const auto q = V::sub(V::mul(V::mul(z, z), V::set(c)), l);
        V::store(r + i, settle<V>(V::load(x + i), V::add(q, V::set(k)), s));
    });
}

void weibullLogDensityKernel(const double* e, const double* lx, const double* x, double* r,
                             std::size_t n, double c, double k, double at_zero, SupportRange s) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        auto q = V::add(V::sub(V::mul(V::load(lx + i), V::set(c)), V::load(e + i)), V::set(k));
        q = settle<V>(v, q, s);
        V::store(r + i, V::select(V::eq(v, V::set(0.0)), V::set(at_zero), q));
    });
}

void gumbelLogDensityKernel(const double* e, const double* z, double* r, std::size_t n, double k,
                            SupportRange s) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto t = V::load(z + i);
        const auto q = V::sub(V::mul(V::load(e + i), V::set(-1.0)), t);
        V::store(r + i, settle<V>(t, V::add(q, V::set(k)), s));
    });
}

void logisticCdfKernel(const double* e, const double* z, double* r, std::size_t n) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(e + i);
        const auto one = V::set(1.0);
        const auto top = V::select(V::lt(V::load(z + i), V::set(0.0)), v, one);
        V::store(r + i, V::div(top, V::add(one, v)));
    });
}

bool cauchyDensityKernel(const double* x, double* r, std::size_t n, double location,
                         double inv_scale, double c) {
    bool ordinary = true;
    forEach(n, r, [=, &ordinary]<class V>(V, std::size_t i) {
        const auto z = V::mul(V::sub(V::load(x + i), V::set(location)), V::set(inv_scale));
        ordinary &= V::all(V::lt(V::abs(z), V::set(1e150)));
        V::store(r + i, V::div(V::set(c), V::add(V::set(1.0), V::mul(z, z))));
    });
    return ordinary;
}

void logLinearKernel(const double* lx, const double* x, double* r, std::size_t n, double c,
                     double k, double d) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto q = V::add(V::mul(V::load(lx + i), V::set(c)), V::set(k));
        V::store(r + i, V::add(q, V::mul(V::load(x + i), V::set(d))));
    });
}

// detail::log1pmx_series (math_utils.h), operation for operation: change both together.
template <class V>
inline typename V::R log1pmxSeries(typename V::R t) {
    const auto two = V::set(2.0);
    const auto s = V::div(t, V::add(two, t));
    const auto s2 = V::mul(s, s);
    auto poly = V::set(1.0 / 35);
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 33));
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 31));
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 29));
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 27));
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 25));
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 23));
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 21));
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 19));
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 17));
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 15));
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 13));
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 11));
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 9));
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 7));
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 5));
    poly = V::add(V::mul(poly, s2), V::set(1.0 / 3));
    return V::sub(V::mul(V::mul(V::mul(two, s), s2), poly), V::mul(t, s));
}
constexpr double kLog1pmxSeriesLimit = 0.5;  // LOG1PMX_SERIES_LIMIT (math_utils.h)

bool gammaSeriesKernel(const double* x, double* r, std::size_t n, double alpha, double beta) {
    bool in_range = true;
    forEach(n, r, [=, &in_range]<class V>(V, std::size_t i) {
        const auto y = V::mul(V::set(beta), V::load(x + i));
        const auto t = V::div(V::sub(y, V::set(alpha)), V::set(alpha));
        in_range &= V::all(V::lt(V::abs(t), V::set(kLog1pmxSeriesLimit)));
        V::store(r + i, log1pmxSeries<V>(t));
    });
    return in_range;
}

// log1p(t) - t from the series, or as l - t beyond its range.
template <class V>
inline typename V::R log1pmxEither(typename V::R t, typename V::R l) {
    const auto near_one = V::lt(V::abs(t), V::set(kLog1pmxSeriesLimit));
    return V::select(near_one, log1pmxSeries<V>(t), V::sub(l, t));
}

#if defined(LIBSTATS_BATCH_KERNELS_FMA)
void gammaFinishKernel(const double* series, const double* lx, const double* x, double* r,
                       std::size_t n, double alpha, double beta, double k) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        const auto a = V::set(alpha);
        const auto l = V::sub(V::add(V::mul(a, V::load(series + i)), V::set(k)), V::load(lx + i));
        const auto y = V::mul(V::set(beta), v);
        const auto e = V::fms(V::set(beta), v, y);
        const auto rel = V::div(e, y);
        const auto second = V::mul(V::mul(V::mul(V::set(0.5), a), rel), rel);
        const auto q = V::fma(rel, V::sub(a, y), V::sub(l, second));
        // l itself where y is not a normal double, the product was exact or l is not finite
        const auto keep =
            V::either(V::either(V::lt(y, V::set(kMinNormal)), V::lt(V::set(kMaxFinite), y)),
                      V::either(V::eq(e, V::set(0.0)), V::lt(V::set(kMaxFinite), V::abs(l))));
        V::store(r + i, V::select(keep, l, q));
    });
}
#endif

bool betaSeriesKernel(const double* x, double* r, std::size_t n, double a, double b, double x0,
                      double y0) {
    bool in_range = true;
    forEach(n, r, [=, &in_range]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        const auto limit = V::set(kLog1pmxSeriesLimit);
        const auto u = V::div(V::sub(v, V::set(x0)), V::set(x0));
        const auto w = V::div(V::sub(V::set(x0), v), V::set(y0));
        in_range &= V::all(V::lt(V::abs(u), limit));
        in_range &= V::all(V::lt(V::abs(w), limit));
        V::store(r + i, V::add(V::mul(V::set(a), log1pmxSeries<V>(u)),
                               V::mul(V::set(b), log1pmxSeries<V>(w))));
    });
    return in_range;
}

void betaFarKernel(const double* x, const double* lu, const double* lv, double* r, std::size_t n,
                   double a, double b, double x0, double y0) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        const auto u = V::div(V::sub(v, V::set(x0)), V::set(x0));
        const auto w = V::div(V::sub(V::set(x0), v), V::set(y0));
        V::store(r + i, V::add(V::mul(V::set(a), log1pmxEither<V>(u, V::load(lu + i))),
                               V::mul(V::set(b), log1pmxEither<V>(w, V::load(lv + i)))));
    });
}

void betaFinishKernel(const double* series, const double* lx, const double* l1mx, double* r,
                      std::size_t n, double k) {
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto q = V::sub(V::add(V::load(series + i), V::set(k)), V::load(lx + i));
        V::store(r + i, V::sub(q, V::load(l1mx + i)));
    });
}

// Finite and not 0.
template <class V>
inline bool allOrdinary(typename V::R x) {
    const auto a = V::abs(x);
    return V::all(V::lt(V::set(0.0), a)) &&
           V::all(V::lt(a, V::set(kInf)));
}

bool log1pFinishKernel(const double* lu, const double* u, const double* x, double* r,
                       std::size_t n) {
    bool ordinary = true;
    forEach(n, r, [=, &ordinary]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        const auto w = V::load(u + i);
        ordinary &= allOrdinary<V>(v) && V::all(V::lt(V::set(-1.0), v));
        const auto lost = V::sub(V::sub(w, V::set(1.0)), v);
        V::store(r + i, V::sub(V::load(lu + i), V::div(lost, w)));
    });
    return ordinary;
}

bool expm1FinishKernel(const double* e, const double* x, double* r, std::size_t n, double one) {
    bool ordinary = true;
    forEach(n, r, [=, &ordinary]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        ordinary &= allOrdinary<V>(v);
        auto p = V::set(1.0 / 20922789888000.0);  // 1/16!, then 1/15! down to 1/1!
        p = V::add(V::mul(p, v), V::set(1.0 / 1307674368000.0));
        p = V::add(V::mul(p, v), V::set(1.0 / 87178291200.0));
        p = V::add(V::mul(p, v), V::set(1.0 / 6227020800.0));
        p = V::add(V::mul(p, v), V::set(1.0 / 479001600.0));
        p = V::add(V::mul(p, v), V::set(1.0 / 39916800.0));
        p = V::add(V::mul(p, v), V::set(1.0 / 3628800.0));
        p = V::add(V::mul(p, v), V::set(1.0 / 362880.0));
        p = V::add(V::mul(p, v), V::set(1.0 / 40320.0));
        p = V::add(V::mul(p, v), V::set(1.0 / 5040.0));
        p = V::add(V::mul(p, v), V::set(1.0 / 720.0));
        p = V::add(V::mul(p, v), V::set(1.0 / 120.0));
        p = V::add(V::mul(p, v), V::set(1.0 / 24.0));
        p = V::add(V::mul(p, v), V::set(1.0 / 6.0));
        p = V::add(V::mul(p, v), V::set(1.0 / 2.0));
        p = V::add(V::mul(p, v), V::set(1.0));
        const auto large = V::sub(V::load(e + i), V::set(one));
        V::store(r + i, V::select(V::lt(V::abs(v), V::set(0.5)), V::mul(v, p), large));
    });
    return ordinary;
}

#if defined(LIBSTATS_BATCH_KERNELS_FMA)
void addReciprocalCorrectionKernel(const double* y, const double* inv_x, const double* x, double* r,
                                   std::size_t n, double alpha, double beta) {
    const bool stirling = alpha >= 8.0;  // STIRLING_GAMMA_DENSITY_SHAPE (math_utils.h)
    forEach(n, r, [=]<class V>(V, std::size_t i) {
        const auto v = V::load(x + i);
        const auto inv = V::load(inv_x + i);
        const auto one = V::set(1.0);
        const auto am1 = V::set(alpha - 1.0);
        const auto t = V::mul(V::set(beta), inv);
        const auto e = V::fnma(inv, v, one);
        auto q = V::sub(V::mul(am1, e), V::div(V::fnma(t, v, V::set(beta)), v));
        if (stirling) {
            const auto product = V::fms(V::set(beta), inv, t);
            const auto first = V::sub(V::sub(V::set(alpha), t), one);
            const auto second = V::mul(e, V::sub(V::mul(V::set(0.5), am1), t));
            q = V::mul(e, V::sub(V::add(first, second), product));
        }
        // 0 where t is not a normal double: the delegate's own edge handling stands
        const auto skip = V::either(V::lt(t, V::set(kMinNormal)),
                                    V::lt(V::set(kMaxFinite), t));
        V::store(r + i, V::add(V::load(y + i), V::select(skip, V::set(0.0), q)));
    });
}
#endif

}  // namespace

extern const BatchKernels LIBSTATS_BATCH_KERNELS_TABLE;
const BatchKernels LIBSTATS_BATCH_KERNELS_TABLE = {
    .constant = constantKernel,
    .linear_cdf = linearCdfKernel,
    .discrete_cdf = discreteCdfKernel,
    .settle = settleKernel,
    .settle_ends = settleEndsKernel,
    .affine = affineKernel,
    .affine_checked = affineCheckedKernel,
    .shift_scale = shiftScaleKernel,
    .shift_divide = shiftDivideKernel,
    .square_affine = squareAffineKernel,
    .shift_square_affine = shiftSquareAffineKernel,
    .scale_square = scaleSquareKernel,
    .weighted_sum = weightedSumKernel,
    .standard_square = standardSquareKernel,
    .abs_affine = absAffineKernel,
    .log_plus_square = logPlusSquareKernel,
    .lognormal_log_density = lognormalLogDensityKernel,
    .weibull_log_density = weibullLogDensityKernel,
    .gumbel_log_density = gumbelLogDensityKernel,
    .logistic_cdf = logisticCdfKernel,
    .cauchy_density = cauchyDensityKernel,
    .log_linear = logLinearKernel,
    .gamma_series = gammaSeriesKernel,
#if defined(LIBSTATS_BATCH_KERNELS_FMA)
    .gamma_finish = gammaFinishKernel,
#else
    .gamma_finish = nullptr,
#endif
    .beta_series = betaSeriesKernel,
    .beta_far = betaFarKernel,
    .beta_finish = betaFinishKernel,
    .log1p_finish = log1pFinishKernel,
    .expm1_finish = expm1FinishKernel,
#if defined(LIBSTATS_BATCH_KERNELS_FMA)
    .add_reciprocal_correction = addReciprocalCorrectionKernel,
#else
    .add_reciprocal_correction = nullptr,
#endif
};

}  // namespace stats::detail
