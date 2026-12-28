// batch_bits: one hash per batch call, to show whether two builds return the same bits.
//
// Every distribution, at ordinary and extreme parameters: PDF, LogPDF and CDF under each forced
// strategy at twelve sizes, on ordinary inputs and on inputs with an edge value (zero, a subnormal,
// a support bound, infinity, NaN) at a fifth of the places; then quantiles, survival, fit and
// moments, and the exp and log kernels. All NaNs count as one value. The inputs are literals, not
// quantiles, so two builds see the same doubles. Compare two runs with diff; the hashes of two
// machines or compilers differ where the C library does.
//
// With an argument, each value of the largest size is printed too, as "#" lines.
//
// scripts/sweep_ab.sh builds this file against both commits, so it uses public headers only.

#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"
#include "libstats/platform/simd.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iterator>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace stats;
using Hint = detail::PerformanceHint;
using Strategy = Hint::PreferredStrategy;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kMax = std::numeric_limits<double>::max();
constexpr double kMin = std::numeric_limits<double>::min();
constexpr std::size_t kInputs = 20000;
constexpr std::size_t kPoints = 4000;  // for the scalar functions and fit

bool g_dump = false;

struct Hash {
    std::uint64_t h = 14695981039346656037ULL;
    void add(double v) {
        h ^= std::bit_cast<std::uint64_t>(std::isnan(v) ? kNaN : v);
        h *= 1099511628211ULL;
        h ^= h >> 29;
    }
};

void print(const std::string& name, const char* what, const char* how, std::size_t n, Hash hash) {
    std::printf("%s,%s,%s,%zu,%016llx\n", name.c_str(), what, how, n,
                static_cast<unsigned long long>(hash.h));
}

struct Random {
    std::uint64_t s = 88172645463325252ULL;
    std::uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    double unit() { return static_cast<double>(next() >> 11) * 0x1p-53; }
};

template <class D>
void call(const D& d, int op, Strategy strategy, std::span<const double> in,
          std::span<double> out) {
    Hint hint;
    hint.strategy = strategy;
    if (op == 0)
        d.getProbability(in, out, hint);
    else if (op == 1)
        d.getLogProbability(in, out, hint);
    else
        d.getCumulativeProbability(in, out, hint);
}

template <class D>
void run(const std::string& name, const D& d, double lo, double hi, bool integer = false) {
    Random random;
    std::vector<double> x(kInputs), p(kInputs), r(kInputs);
    for (std::size_t i = 0; i < kInputs; ++i) {
        p[i] = random.unit();
        x[i] = lo + (hi - lo) * p[i];
        if (integer)
            x[i] = std::trunc(x[i]);
    }
    const double edges[] = {kNaN,
                            kInf,
                            -kInf,
                            0.0,
                            -0.0,
                            5e-324,
                            -5e-324,
                            1e-310,
                            kMin,
                            lo,
                            hi,
                            lo - 1,
                            hi + 1,
                            std::nextafter(lo, -kInf),
                            std::nextafter(hi, kInf),
                            -1.3,
                            2.7,
                            1.0,
                            1.3,
                            -2.0,
                            5.0,
                            -3.0,
                            9.0,
                            1e300,
                            -1e300,
                            kMax,
                            -kMax,
                            0.5,
                            1e-300,
                            2147483647.0,
                            -2147483649.0,
                            1e17,
                            8.5};
    std::vector<double> mixed(x);
    for (double& v : mixed) {
        const std::uint64_t s = random.next();
        if ((s >> 20) % 5 == 0)
            v = edges[(s >> 32) % std::size(edges)];
    }

    static constexpr std::size_t kSizes[] = {1,   3,   7,   8,    64,   255,
                                             256, 257, 513, 1024, 4099, kInputs};
    static constexpr const char* kOps[] = {"pdf", "logpdf", "cdf"};
    static constexpr struct {
        const char* name;
        Strategy strategy;
    } kStrategies[] = {{"S", Strategy::FORCE_SCALAR},
                       {"V", Strategy::FORCE_VECTORIZED},
                       {"P", Strategy::FORCE_PARALLEL}};
    for (const bool edge : {false, true}) {
        const std::vector<double>& in = edge ? mixed : x;
        const std::string label = name + (edge ? "/edge" : "");
        for (int op = 0; op < 3; ++op) {
            for (const auto& s : kStrategies) {
                for (const std::size_t n : kSizes) {
                    call(d, op, s.strategy, std::span<const double>(in.data(), n),
                         std::span<double>(r.data(), n));
                    Hash hash;
                    for (std::size_t i = 0; i < n; ++i)
                        hash.add(r[i]);
                    print(label, kOps[op], s.name, n, hash);
                    if (g_dump && n == kInputs)
                        for (std::size_t i = 0; i < n; ++i)
                            std::printf("#%s,%s,%s,%zu,%a,%a\n", label.c_str(), kOps[op], s.name, i,
                                        in[i], r[i]);
                }
            }
        }
    }

    Hash quantiles, survival, fitted, moments;
    for (std::size_t i = 0; i < kPoints; ++i) {
        quantiles.add(d.getQuantile(p[i]));
        survival.add(d.getSurvival(x[i]));
    }
    print(name, "quantile", "S", kPoints, quantiles);
    print(name, "survival", "S", kPoints, survival);
    try {
        D f = d;
        f.fit(std::vector<double>(x.begin(), x.begin() + kPoints));
        fitted.add(f.getMean());
        fitted.add(f.getVariance());
    } catch (const std::exception&) {
        fitted.h = 0;  // the inputs are outside the support
    }
    print(name, "fit", "S", kPoints, fitted);
    moments.add(d.getMean());
    moments.add(d.getVariance());
    moments.add(d.getEntropy());
    print(name, "moments", "S", 1, moments);
}

// Half-integers and the neighbours of every quarter: Discrete's rounding.
void runDiscrete(int a, int b) {
    const std::string name = "discrete[" + std::to_string(a) + ":" + std::to_string(b) + "]";
    const DiscreteDistribution d(a, b);
    run(name, d, std::max(a, -20) - 3.0, std::min(b, 20) + 3.0, true);
    std::vector<double> x;
    for (double k = std::max(a, -9) - 3.0; k <= std::min(b, 9) + 3.0; k += 0.25)
        x.insert(x.end(), {k, std::nextafter(k, kInf), std::nextafter(k, -kInf)});
    std::vector<double> r(x.size());
    Hash hash;
    for (int op = 0; op < 3; ++op) {
        call(d, op, Strategy::FORCE_VECTORIZED, x, r);
        for (const double v : r)
            hash.add(v);
    }
    print(name, "quarters", "V", x.size(), hash);
}

template <class Kernel>
void runKernel(const std::string& name, const Kernel& kernel, double lo, double hi) {
    std::vector<double> edges = {
        kNaN, -kNaN,  kInf,    -kInf,  0.0,     -0.0, 1.0,
        -1.0, 5e-324, -5e-324, 1e-310, -1e-310, kMin, std::nextafter(kMin, 0.0),
        kMax, -kMax,  1e5,     -1e5};
    // Around exp's overflow, its underflow to zero and to a subnormal, and the kernels' clamps.
    for (const double centre :
         {709.782712893383996732223, 709.0, 710.0, -745.13321910194122, -708.39641853226408}) {
        double up = centre, down = centre;
        for (int i = 0; i < 200; ++i) {
            edges.insert(edges.end(), {up, down});
            up = std::nextafter(up, kInf);
            down = std::nextafter(down, -kInf);
        }
    }
    Random random;
    std::vector<double> x(200000), r(x.size());
    for (double& v : x) {
        const std::uint64_t u = random.next();
        v = u % 4 == 0   ? edges[(u >> 8) % edges.size()]
            : u % 4 == 1 ? std::bit_cast<double>(random.next())
                         : lo + (hi - lo) * random.unit();
    }
    kernel(x.data(), r.data(), x.size());
    Hash all, brief;
    for (const double v : r)
        all.add(v);
    print("kernel_" + name, "-", "-", x.size(), all);
    if (g_dump)
        for (std::size_t i = 0; i < x.size(); ++i)
            std::printf("#kernel_%s,-,-,%zu,%a,%a\n", name.c_str(), i, x[i], r[i]);
    for (std::size_t n = 1; n < 40; ++n) {  // every split between vectors and tail, and in place
        kernel(x.data() + n * 7, r.data(), n);
        std::for_each_n(r.begin(), n, [&](double v) { brief.add(v); });
        kernel(r.data(), r.data(), n);
        std::for_each_n(r.begin(), n, [&](double v) { brief.add(v); });
    }
    print("kernel_" + name, "-", "short", 40, brief);
}

void runAll() {
    using arch::simd::VectorOps;
    runKernel(
        "exp", [](const double* a, double* b, std::size_t n) { VectorOps::vector_exp(a, b, n); },
        -800, 800);
    runKernel(
        "log", [](const double* a, double* b, std::size_t n) { VectorOps::vector_log(a, b, n); }, 0,
        50);

    run("gaussian(0,1)", GaussianDistribution(0, 1), -9, 9);
    run("gaussian(.7,1.9)", GaussianDistribution(0.7, 1.9), -15, 16);

    run("uniform(-1.3,2.7)", UniformDistribution(-1.3, 2.7), -2, 3);
    run("uniform(0,1)", UniformDistribution(0, 1), -0.5, 1.5);
    run("uniform(-9,-2)", UniformDistribution(-9, -2), -12, 0);

    run("exponential(1.7)", ExponentialDistribution(1.7), 0, 20);
    run("exponential(1)", ExponentialDistribution(1), -2, 20);
    run("exponential(1e300)", ExponentialDistribution(1e300), -1e-300, 1e-299);
    run("exponential(1e-300)", ExponentialDistribution(1e-300), 0, 1e302);

    run("lognormal(.3,.8)", LogNormalDistribution(0.3, 0.8), 0.01, 30);
    run("lognormal(-3,2.5)", LogNormalDistribution(-3, 2.5), -1, 3);
    run("lognormal(300,.1)", LogNormalDistribution(300, 0.1), 0, 1e300);

    run("weibull(1.7,2.3)", WeibullDistribution(1.7, 2.3), 0, 15);
    run("weibull(1,2.3)", WeibullDistribution(1, 2.3), -1, 15);
    run("weibull(.5,2.3)", WeibullDistribution(0.5, 2.3), -1, 15);
    run("weibull(40,1.3)", WeibullDistribution(40, 1.3), 0, 3);
    run("weibull(1.5,1e-300)", WeibullDistribution(1.5, 1e-300), 0, 1e-299);

    run("pareto(1.3,2.7)", ParetoDistribution(1.3, 2.7), 1, 40);
    run("pareto(1e-5,.3)", ParetoDistribution(1e-5, 0.3), 0, 40);
    run("pareto(1e200,1)", ParetoDistribution(1e200, 1.0), 0, 1e201);
    run("pareto(1e-200,1.5)", ParetoDistribution(1e-200, 1.5), 0, 1e120);

    run("rayleigh(1.7)", RayleighDistribution(1.7), 0, 12);
    run("rayleigh(1e-3)", RayleighDistribution(1e-3), -0.001, 0.02);
    run("halfnormal(1.7)", HalfNormalDistribution(1.7), 0, 14);
    run("halfnormal(1e-3)", HalfNormalDistribution(1e-3), -0.001, 0.01);

    run("cauchy(.4,1.7)", CauchyDistribution(0.4, 1.7), -50, 50);
    run("cauchy(0,1)", CauchyDistribution(0, 1), -50, 50);
    run("cauchy(0,1e-300)", CauchyDistribution(0, 1e-300), -1e10, 1e10);
    run("laplace(.4,1.7)", LaplaceDistribution(0.4, 1.7), -20, 20);
    run("laplace(-1e308,1e-3)", LaplaceDistribution(-1e308, 1e-3), -1e308, 1e308);
    run("logistic(.4,1.7)", LogisticDistribution(0.4, 1.7), -30, 30);
    run("logistic(1e3,.01)", LogisticDistribution(1e3, 0.01), 998, 1002);
    run("gumbel(.4,1.7)", GumbelDistribution(0.4, 1.7), -6, 30);
    run("gumbel(-1e3,.01)", GumbelDistribution(-1e3, 0.01), -1001, -998);
    run("vonmises(.4,3.7)", VonMisesDistribution(0.4, 3.7), -3.1, 3.1);
    run("vonmises(.4,120)", VonMisesDistribution(0.4, 120), -1, 1.8);
    run("vonmises(0,.01)", VonMisesDistribution(0, 0.01), -7, 7);

    run("truncnormal(.4,1.7,-2,5)", TruncatedNormalDistribution(0.4, 1.7, -2, 5), -3, 6);
    run("truncnormal(0,1,-inf,1.5)", TruncatedNormalDistribution(0, 1, -kInf, 1.5), -9, 3);
    run("truncnormal(0,1,-.5,inf)", TruncatedNormalDistribution(0, 1, -0.5, kInf), -2, 9);
    run("truncnormal(0,1,4,9)", TruncatedNormalDistribution(0, 1, 4, 9), 3, 10);

    run("gamma(2.5,1.3)", GammaDistribution(2.5, 1.3), 0, 20);
    run("gamma(1,1.3)", GammaDistribution(1, 1.3), -1, 20);
    run("gamma(.5,1.3)", GammaDistribution(0.5, 1.3), -1, 20);
    run("gamma(40,2)", GammaDistribution(40, 2), 0, 60);
    run("gamma(150.5,1.3)", GammaDistribution(150.5, 1.3), 60, 180);
    run("gamma(1e6,1.3)", GammaDistribution(1e6, 1.3), 7.6e5, 7.8e5);
    run("gamma(50,1e-300)", GammaDistribution(50, 1e-300), 0, 1e302);
    run("chisquared(4.5)", ChiSquaredDistribution(4.5), 0, 30);
    run("chisquared(300)", ChiSquaredDistribution(300), 0, 600);
    run("erlang(4,1.3)", ErlangDistribution(4, 1.3), 0, 20);
    run("erlang(60,1.3)", ErlangDistribution(60, 1.3), 0, 100);

    run("beta(2.3,3.7)", BetaDistribution(2.3, 3.7), 0, 1);
    run("beta(.5,.7)", BetaDistribution(0.5, 0.7), 0, 1);
    run("beta(1,1)", BetaDistribution(1, 1), -0.2, 1.2);
    run("beta(1,3)", BetaDistribution(1, 3), -0.1, 1);
    run("beta(3,1)", BetaDistribution(3, 1), 0, 1.1);
    run("beta(60,60)", BetaDistribution(60, 60), 0, 1);
    run("beta(120.5,80.5)", BetaDistribution(120.5, 80.5), 0.3, 0.9);
    run("beta(2e5,3e5)", BetaDistribution(2e5, 3e5), 0.35, 0.45);

    run("inversegamma(2.5,1.3)", InverseGammaDistribution(2.5, 1.3), 0.01, 20);
    run("inversegamma(.5,1)", InverseGammaDistribution(0.5, 1), -1, 20);
    run("inversegamma(150,300)", InverseGammaDistribution(150, 300), 0, 5);
    run("inversegamma(2.5,1e-300)", InverseGammaDistribution(2.5, 1e-300), 0, 1e-298);

    run("studentt(5.5)", StudentTDistribution(5.5), -10, 10);
    run("studentt(300)", StudentTDistribution(300), -6, 6);
    run("fisherf(5.5,8.5)", FDistribution(5.5, 8.5), 0, 12);
    run("poisson(7.3)", PoissonDistribution(7.3), 0, 40, true);
    run("poisson(400.3)", PoissonDistribution(400.3), 250, 550, true);
    run("binomial(40,.37)", BinomialDistribution(40, 0.37), 0, 41, true);
    run("negbinomial(5.5,.37)", NegativeBinomialDistribution(5.5, 0.37), 0, 60, true);
    run("geometric(.37)", GeometricDistribution(0.37), 0, 40, true);
    run("bernoulli(.37)", BernoulliDistribution(0.37), 0, 2.99, true);
    runDiscrete(-3, 9);
    runDiscrete(0, 5);
    runDiscrete(-6, -1);
    runDiscrete(3, 3);
    runDiscrete(-1000000000, 1000000000);
}

}  // namespace

int main(int argc, char**) {
    g_dump = argc > 1;
    try {
        runAll();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "batch_bits: %s\n", e.what());
        return 1;
    }
    return 0;
}
