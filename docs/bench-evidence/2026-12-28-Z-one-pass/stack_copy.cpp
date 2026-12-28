// The copy through the stack (F1): 32 page spacings, blocks of 1,024 and 256, plain and copied.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <span>
#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"

#include <cmath>
#include <cstdio>
#include <vector>
using namespace stats;
using PS = detail::PerformanceHint::PreferredStrategy;
using CK = std::chrono::steady_clock;
template <class D>
void call(const D& d, int op, PS s, const double* a, double* b, std::size_t n) {
    detail::PerformanceHint h;
    h.strategy = s;
    std::span<const double> i(a, n);
    std::span<double> o(b, n);
    if (op == 0)
        d.getProbability(i, o, h);
    else if (op == 1)
        d.getLogProbability(i, o, h);
    else
        d.getCumulativeProbability(i, o, h);
}
inline void fill(double* x, std::size_t N, double lo, double hi, bool in) {
    unsigned long long s = 88172645463325252ull;
    for (std::size_t i = 0; i < N; ++i) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        x[i] = lo + (hi - lo) * (double(s >> 11) * 0x1p-53);
        if (in)
            x[i] = std::trunc(x[i]);
    }
}
template <class F>
double once(F f, int K) {
    auto z = CK::now();
    for (int k = 0; k < K; ++k)
        f();
    return std::chrono::duration<double>(CK::now() - z).count() / K * 1e9;
}
inline double* mem(std::size_t n) {
    static std::vector<std::vector<double>> v;
    v.emplace_back(n + 1024);
    auto p = (reinterpret_cast<std::uintptr_t>(v.back().data()) + 4095) & ~std::uintptr_t(4095);
    return reinterpret_cast<double*>(p);
}

template <class D>
void run(const char* nm, const D& d, int op, double lo, double hi) {
    static double* M = mem(20000 + 34 * 512);
    double* x = M;
    const std::size_t n = 4096;
    for (int off : {64, 128, 1024}) {
        double sum[4] = {0, 0, 0, 0}, w[4] = {0, 0, 0, 0}, best = 1e18;
        for (int s = 0; s < 32; ++s) {
            fill(x, n, lo, hi, false);
            double* r = x + (n / 512 + 1 + s) * 512 + off / 8;
            double b[4] = {1e18, 1e18, 1e18, 1e18};
            for (int rep = 0; rep < 8; ++rep)
                for (int q = 0; q < 4; ++q) {
                    int m = rep & 1 ? 3 - q : q;
                    std::size_t B = m & 1 ? 256 : 1024;
                    auto f = [&] {
                        for (std::size_t i = 0; i < n; i += B) {
                            if (m < 2)
                                call(d, op, PS::FORCE_VECTORIZED, x + i, r + i, B);
                            else {
                                alignas(4096) static double st[2048];
                                double* u =
                                    st +
                                    (((reinterpret_cast<std::uintptr_t>(r + i) + 2048) & 4095) / 8);
                                std::copy_n(x + i, B, u);
                                call(d, op, PS::FORCE_VECTORIZED, u, r + i, B);
                            }
                        }
                    };
                    once(f, 1);
                    b[m] = std::min(b[m], once(f, 6));
                }
            for (int m = 0; m < 4; ++m) {
                sum[m] += b[m] / 32;
                w[m] = std::max(w[m], b[m]);
            }
            best = std::min(best, b[0]);
        }
        std::printf(
            "%s.%c off=%d best %.3f | plain1024 %.2f/%.2f plain256 %.2f/%.2f copy1024 %.2f/%.2f "
            "copy256 %.2f/%.2f (mean/worst)\n",
            nm, "PLC"[op], off, best / n, sum[0] / best, w[0] / best, sum[1] / best, w[1] / best,
            sum[2] / best, w[2] / best, sum[3] / best, w[3] / best);
    }
}
int main() {
    run("gaussian", GaussianDistribution(0.7, 1.9), 1, -6, 8);
    run("laplace", LaplaceDistribution(0.4, 1.7), 1, -9, 9);
    run("uniform", UniformDistribution(-1.3, 2.7), 2, -2, 3);
    run("exponential", ExponentialDistribution(1.7), 0, 0, 6);
    run("lognormal", LogNormalDistribution(0.3, 0.8), 0, 0.01, 10);
    run("gumbel", GumbelDistribution(0.3, 1.2), 1, -3, 8);
}
