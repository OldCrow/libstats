// See probe_loops.h. Built once per tier with PROBE_TIER set to base, avx, avx2 or avx512.
// Plain loops only: no library header with inline functions, because a copy of one compiled here
// for AVX-512 could be the copy the linker keeps for the whole program.
#include "probe_loops.h"

#include <cstdint>

#if defined(_MSC_VER)
    #define PROBE_NOINLINE __declspec(noinline)
#else
    #define PROBE_NOINLINE __attribute__((noinline))
#endif
#define PROBE_CAT_(a, b) a##b
#define PROBE_CAT(a, b) PROBE_CAT_(a, b)
#define PROBE_STR_(a) #a
#define PROBE_STR(a) PROBE_STR_(a)

namespace probe {
namespace {

PROBE_NOINLINE void forward(const double* in, double* out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        out[i] = in[i] + 1.0;
}

// Within a block the walk is forward, so the compiler needs no lane reversal; the blocks go last
// to first, as memmove does for overlapping spans. Left alone, clang vectorizes across blocks with
// shuffles at AVX-512, which is a different loop.
PROBE_NOINLINE void backward(const double* in, double* out, std::size_t n) {
#if defined(__clang__)
    #pragma clang loop vectorize(disable)
#endif
    for (std::size_t b = n / 8; b-- > 0;) {
        const double* const s = in + 8 * b;
        double* const d = out + 8 * b;
        double t[8];
        for (std::size_t k = 0; k < 8; ++k)
            t[k] = s[k] + 1.0;
        for (std::size_t k = 0; k < 8; ++k)
            d[k] = t[k];
    }
}

// Each 4 KiB of input goes to a stack block half a page from the output, then to the output.
PROBE_NOINLINE void buffered(const double* in, double* out, std::size_t n) {
    constexpr std::size_t kChunk = 512;
    alignas(64) double stack[3 * kChunk];
    const auto page = [](const double* p) {
        return static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(p) & 4095U);
    };
    const std::size_t want = (page(out) + 2048U) & 4095U & ~std::size_t{63};
    double* const block = stack + ((want - page(stack)) & 4095U) / sizeof(double);
    for (std::size_t o = 0; o < n; o += kChunk) {
        for (std::size_t i = 0; i < kChunk; ++i)
            block[i] = in[o + i];
        for (std::size_t i = 0; i < kChunk; ++i)
            out[o + i] = block[i] + 1.0;
    }
}

PROBE_NOINLINE void interior(const double* v, double* r, std::size_t n, const Edges& e) {
    const double lo = e.lo;
    const double width = e.hi - e.lo;
    for (std::size_t i = 0; i < n; ++i)
        r[i] = (v[i] - lo) / width;
}

// As src/uniform.cpp writes it.
PROBE_NOINLINE void clampPass(const double* v, double* r, std::size_t n, const Edges& e) {
    const double lo = e.lo;
    const double hi = e.hi;
    for (std::size_t i = 0; i < n; ++i) {
        if (v[i] < lo) {
            r[i] = 0.0;
        } else if (v[i] > hi) {
            r[i] = 1.0;
        }
    }
}

PROBE_NOINLINE void conditional(const double* v, double* r, std::size_t n, const Edges& e) {
    interior(v, r, n, e);
    clampPass(v, r, n, e);
}

// The audit's candidate for F3: count first, store only when something is outside.
PROBE_NOINLINE void guarded(const double* v, double* r, std::size_t n, const Edges& e) {
    interior(v, r, n, e);
    const double lo = e.lo;
    const double hi = e.hi;
    std::size_t outside = 0;
    for (std::size_t i = 0; i < n; ++i)
        outside += static_cast<std::size_t>(v[i] < lo) + static_cast<std::size_t>(v[i] > hi);
    if (outside != 0)
        clampPass(v, r, n, e);
}

// The candidate for #361: the edges blended in from the loaded value, one store per element. A NaN
// fails both comparisons and keeps the interior's NaN, as in the two-pass form.
PROBE_NOINLINE void onePass(const double* v, double* r, std::size_t n, const Edges& e) {
    const double lo = e.lo;
    const double hi = e.hi;
    const double width = hi - lo;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = v[i];
        double t = (x - lo) / width;
        t = x < lo ? 0.0 : t;
        t = x > hi ? 1.0 : t;
        r[i] = t;
    }
}

}  // namespace

extern const Loops PROBE_CAT(loops_, PROBE_TIER);
const Loops PROBE_CAT(loops_, PROBE_TIER) = {
    PROBE_STR(PROBE_TIER), forward, backward, buffered, interior, conditional, guarded, onePass};

}  // namespace probe
