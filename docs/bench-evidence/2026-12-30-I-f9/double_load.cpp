// Desk test: Exponential LogPDF's loop (affine, y == x) with one or two loads of x per vector.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <immintrin.h>
#include <limits>
#include <new>
#include <vector>
using V = __m256d;
template <bool Two, bool Sq>
__attribute__((noinline)) void kern(const double* y, const double* x, double* r, std::size_t n,
                                    double c, double k) {
    const V vc = _mm256_set1_pd(c), vk = _mm256_set1_pd(k), lo = _mm256_set1_pd(0),
            hi = _mm256_set1_pd(std::numeric_limits<double>::infinity()),
            out = _mm256_set1_pd(-std::numeric_limits<double>::infinity());
    std::size_t i = 0;
    auto one = [&](std::size_t j) {
        double w = x[j];
        double q = (Sq ? w * w : w) * c + k;
        r[j] = (w < 0) ? -1 / 0.0 : q;
    };
    std::size_t h = (32 - reinterpret_cast<std::uintptr_t>(r) % 32) % 32 / 8;
    for (; i < h; ++i)
        one(i);
    for (; i + 4 <= n; i += 4) {
        V v = _mm256_loadu_pd(x + i);
        V w = Two ? _mm256_loadu_pd(y + i) : v;
        if (Sq)
            w = _mm256_mul_pd(w, w);
        V q = _mm256_add_pd(_mm256_mul_pd(w, vc), vk);
        V m = _mm256_or_pd(_mm256_cmp_pd(v, lo, _CMP_LT_OQ), _mm256_cmp_pd(hi, v, _CMP_LT_OQ));
        _mm256_storeu_pd(r + i, _mm256_blendv_pd(q, out, m));
    }
    for (; i < n; ++i)
        one(i);
}
int main() {
    using C = std::chrono::steady_clock;
    for (std::size_t n : {4096ul, 16384ul, 102400ul}) {
        std::size_t bytes = 2 * n * 8 + 5 * 4096;
        char* b = (char*)::operator new(bytes, std::align_val_t{4096});
        std::fill(b, b + bytes, 0);
        double* x = (double*)b;
        for (std::size_t i = 0; i < n; ++i)
            x[i] = 0.001 * (i % 997);
        std::size_t base = (n * 8 + 4095) / 4096 * 4096 + 8192 + 2048;
        using F = void (*)(const double*, const double*, double*, std::size_t, double, double);
        F f[4] = {kern<true, false>, kern<false, false>, kern<true, true>, kern<false, true>};
        std::vector<double> t[4][3];
        std::size_t reps = std::max<std::size_t>(1, 2000000 / n);
        for (int s = 0; s < 400; ++s)
            for (int a = 0; a < 4; ++a)
                for (int o = 0; o < 3; ++o) {
                    double* r = (double*)(b + base + 8 * o);
                    auto t0 = C::now();
                    for (std::size_t q = 0; q < reps; ++q) {
                        f[a](x, x, r, n, -1.3, 0.26);
                        __asm__ volatile("" ::: "memory");
                    }
                    t[a][o].push_back(
                        std::chrono::duration<double, std::nano>(C::now() - t0).count() /
                        (reps * n));
                }
        const char* nm[] = {"Exp two loads", "Exp one load", "HalfN two loads", "HalfN one load"};
        for (int a = 0; a < 4; ++a) {
            double m[3];
            for (int o = 0; o < 3; ++o) {
                auto& v = t[a][o];
                std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                m[o] = v[v.size() / 2];
            }
            printf("%6zu %-16s aligned %.3f ns  8 off %.2fx (%.3f)  16 off %.2fx\n", n, nm[a], m[0],
                   m[1] / m[0], m[1], m[2] / m[0]);
        }
        ::operator delete(b, std::align_val_t{4096});
    }
}
