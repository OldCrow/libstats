// Fastest of 7 timings, ns per element, each row at each size. Linked once with each library.
#include <algorithm>
#include <chrono>
#include <cstddef>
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
void run(const char* nm, const D& d, double lo, double hi, bool in = false) {
    static double *x = mem(110000), *r = mem(110000) + 256;
    fill(x, 102400, lo, hi, in);
    for (int op = 0; op < 3; ++op)
        for (std::size_t n : {1, 4, 16, 64, 1024, 16384, 102400})
            for (int off : {0, 1}) {
                if (off && n < 1024)
                    continue;
                double b = 1e18;
                auto f = [&] { call(d, op, PS::FORCE_VECTORIZED, x, r + off, n); };
                once(f, 3);
                double t0 = once(f, 3);
                if (n > 16384 && t0 / n > 12)
                    continue;
                int K = std::max(1, int(5e4 / t0));
                for (int rep = 0; rep < 7; ++rep)
                    b = std::min(b, once(f, K));
                std::printf("%s,%c,%zu,%d,%.4f\n", nm, "PLC"[op], n, off * 8, b / n);
            }
}
int main() {
    run("gaussian", GaussianDistribution(0.7, 1.9), -6, 8);
    run("lognormal", LogNormalDistribution(0.3, 0.8), 0.01, 10);
    run("uniform", UniformDistribution(-1.3, 2.7), -2, 3);
    run("exponential", ExponentialDistribution(1.7), 0, 6);
    run("rayleigh", RayleighDistribution(1.7), 0, 7);
    run("halfnormal", HalfNormalDistribution(1.7), 0, 7);
    run("weibull", WeibullDistribution(1.7, 2.3), 0, 7);
    run("pareto", ParetoDistribution(1.3, 2.7), 1, 20);
    run("gumbel", GumbelDistribution(0.4, 1.7), -5, 12);
    run("laplace", LaplaceDistribution(0.4, 1.7), -9, 9);
    run("logistic", LogisticDistribution(0.4, 1.7), -9, 9);
    run("cauchy", CauchyDistribution(0.4, 1.7), -20, 20);
    run("truncnormal", TruncatedNormalDistribution(0.4, 1.7, -2, 5), -3, 6);
    run("vonmises", VonMisesDistribution(0.4, 3.7), -3.1, 3.1);
    run("gamma", GammaDistribution(2.5, 1.3), 0, 8);
    run("gammaL", GammaDistribution(150.5, 1.3), 80, 150);
    run("beta", BetaDistribution(2.3, 3.7), 0, 1);
    run("gamma19", GammaDistribution(19.5, 1.3), 5, 28);
    run("beta19", BetaDistribution(19, 60), 0.1, 0.4);
    run("betaAsym", BetaDistribution(3, 1e6), 1e-7, 1e-5);
    run("betaL", BetaDistribution(120.5, 80.5), 0.4, 0.8);
    run("chisq", ChiSquaredDistribution(4.5), 0, 15);
    run("studentt", StudentTDistribution(5.5), -6, 6);
    run("studenttL", StudentTDistribution(300), -6, 6);
    run("fisherf", FDistribution(5.5, 8.5), 0, 6);
    run("invgamma", InverseGammaDistribution(2.5, 1.3), 0.05, 4);
    run("erlang", ErlangDistribution(4, 1.3), 0, 10);
    run("poisson", PoissonDistribution(7.3), 0, 20, true);
    run("poissonL", PoissonDistribution(400.3), 350, 450, true);
    run("binomial", BinomialDistribution(40, 0.37), 0, 41, true);
    run("negbinomial", NegativeBinomialDistribution(5.5, 0.37), 0, 30, true);
    run("geometric", GeometricDistribution(0.37), 0, 12, true);
    run("bernoulli", BernoulliDistribution(0.37), 0, 2.9, true);
    run("discrete", DiscreteDistribution(-3, 9), -5, 12, true);
}
