// Per-call times for one cell, spaced as strategy_profile -g, pinned.
// usage: calldump2 DIST OP N GAP_US CALLS WARM_US > csv
//   DIST gaussian|lognormal|cauchy|uniform; OP pdf|logpdf|cdf; WARM_US: 256-bit FMA work run
//   just before each timed call (0 = none), to test the AVX upper-lane power-up.
#include "libstats/distributions/cauchy.h"
#include "libstats/distributions/gaussian.h"
#include "libstats/distributions/lognormal.h"
#include "libstats/distributions/uniform.h"
#include "libstats/libstats.h"
#include "bench/profile_inputs.h"
#include "bench/sustained_timing.h"
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <random>
#include <algorithm>
#include <span>
#include <string>

static double avxSink = 0;
static void avxWarm(double us) {
    using C = std::chrono::steady_clock;
    const auto end = C::now() + std::chrono::nanoseconds(static_cast<long>(us * 1000));
    __m256d a = _mm256_set1_pd(1.0000001), b = _mm256_set1_pd(0.9999999), c = _mm256_set1_pd(0.5);
    while (C::now() < end)
        for (int i = 0; i < 64; ++i) c = _mm256_fmadd_pd(a, c, b);
    double o[4];
    _mm256_storeu_pd(o, c);
    avxSink += o[0];
}

template <class D>
static void run(const D& d, const std::string& op, std::span<const double> x, std::span<double> y,
                double gap, int calls, double warm, int touch) {
    stats::detail::PerformanceHint h{
        stats::detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED, std::nullopt};
    using C = std::chrono::steady_clock;
    printf("i,call_ns,ref,tput\n");
    for (int i = 0; i < calls; ++i) {
        if (warm > 0) avxWarm(warm);
        if (touch) { double acc = 0; for (double v : x) acc += v; for (auto& v : y) v = acc; avxSink += acc; }
        auto a = C::now();
        if (op == "pdf") d.getProbability(x, y, h);
        else if (op == "logpdf") d.getLogProbability(x, y, h);
        else d.getCumulativeProbability(x, y, h);
        double ns = std::chrono::duration<double, std::nano>(C::now() - a).count();
        double r = bench_timing::refStepNs(), t = bench_timing::tputStepNs();
        printf("%d,%.0f,%.4f,%.4f\n", i, ns, r, t);
        if (gap > 0) bench_timing::busyGap(gap - 12);
    }
}

int main(int argc, char** argv) {
    std::string d = argv[1], op = argv[2];
    size_t n = std::stoul(argv[3]);
    double gap = std::stod(argv[4]);
    int calls = std::stoi(argv[5]);
    double warm = std::stod(argv[6]);
    int touch = argc > 7 ? std::stoi(argv[7]) : 0;
    stats::initialize_performance_systems();
    bench_timing::ClockPin pin(bench_timing::pinSpinnersFromEnv(3));
    pin.hold(true);
    std::mt19937 g(42);
    std::string nm = d == "gaussian" ? "Gaussian" : d == "lognormal" ? "LogNormal"
                   : d == "cauchy" ? "Cauchy" : "Uniform";
    auto x = profile_inputs::make(nm, n, g);
    if (argc > 8 && std::stoi(argv[8])) std::sort(x.begin(), x.end());
    std::vector<double> y(n);
    std::span<const double> xs(x);
    std::span<double> ys(y);
    if (d == "gaussian") run(stats::GaussianDistribution::create(0, 1).unwrap(), op, xs, ys, gap, calls, warm, touch);
    else if (d == "lognormal") run(stats::LogNormalDistribution::create(0, 1).unwrap(), op, xs, ys, gap, calls, warm, touch);
    else if (d == "cauchy") run(stats::CauchyDistribution::create(0, 1).unwrap(), op, xs, ys, gap, calls, warm, touch);
    else run(stats::UniformDistribution::create(0, 1).unwrap(), op, xs, ys, gap, calls, warm, touch);
    fprintf(stderr, "%g\n", avxSink + y[n / 2]);
}
