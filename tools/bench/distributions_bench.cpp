// Same-source microbenchmark, compiled against v2.4.1 and dev/v2.5.0-corvus.
// Reports ns/element for batch cdf/pdf/logpdf at 1e6 elements (auto dispatch), scalar cdf at
// 1e5, and quantile at 1e4.
//
// Timing (#320): each cell runs its own work for 0.15 s, then is timed for at least 0.25 s in
// blocks, and reports the fastest block (sustained_timing.h). The earlier minimum of seven calls
// was short enough to read the CPU clock the previous cell left behind: a batch PDF timed
// straight after a parallel batch CDF read up to 1.44x slower with identical code.
//
// Buffers: bench_buffers.h fixes where the output sits relative to the input. Until 2026-12-24
// they were separate heap vectors, so a ratio against an earlier record is comparable, but its
// absolute ns are not.
//
// The last two columns are the lowest and highest reference-clock step of the row's cells
// (ref_step_ns): rows, or two binaries, whose steps differ ran at different clock speeds. The row
// "gauss_under" is the Gaussian where every density and CDF value is subnormal or zero (M11 of
// docs/PERFORMANCE_MEASUREMENT_AUDIT.md): the other rows time ordinary results only.
#include "bench_buffers.h"
#include "libstats/distributions/beta.h"
#include "libstats/distributions/binomial.h"
#include "libstats/distributions/exponential.h"
#include "libstats/distributions/gamma.h"
#include "libstats/distributions/gaussian.h"
#include "libstats/distributions/lognormal.h"
#include "libstats/distributions/poisson.h"
#include "libstats/distributions/student_t.h"
#include "libstats/distributions/von_mises.h"
#include "libstats/distributions/weibull.h"
#include "sustained_timing.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <span>
using clk = std::chrono::steady_clock;
static double sink = 0.0;
static double ref_low = 0.0, ref_high = 0.0;  // the reference-clock steps of the current row
template <class F>
double ns_per(std::size_t n, F&& f) {
    const bench_timing::CellTiming t = bench_timing::timeCell(f);
    ref_low = ref_low == 0.0 ? t.ref_step_ns : std::min(ref_low, t.ref_step_ns);
    ref_high = std::max(ref_high, t.ref_step_ns);
    return t.min_ns / static_cast<double>(n);
}
template <class D>
void bench(const char* name, D& d, double lo, double hi, bool integer) {
    ref_low = ref_high = 0.0;
    const std::size_t N = 1'000'000, NS = 100'000, NQ = 10'000;
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u(lo, hi);
    bench_buffers::InOut xy(N), quantile_in(NQ);
    const std::span<const double> xs = xy.in();
    const std::span<double> ys = xy.out();
    const std::span<const double> ps = quantile_in.in();
    for (auto& v : xy.in()) {
        v = u(rng);
        if (integer)
            v = std::round(v);
    }
    std::uniform_real_distribution<double> up(1e-6, 1 - 1e-6);
    for (auto& v : quantile_in.in())
        v = up(rng);
    double cdf_b = ns_per(N, [&] {
        d.getCumulativeProbability(xs, ys);
        sink += ys[N / 2];
    });
    double pdf_b = ns_per(N, [&] {
        d.getProbability(xs, ys);
        sink += ys[N / 2];
    });
    double lpdf_b = ns_per(N, [&] {
        d.getLogProbability(xs, ys);
        sink += ys[N / 2];
    });
    double cdf_s = ns_per(NS, [&] {
        double a = 0;
        for (std::size_t i = 0; i < NS; ++i)
            a += d.getCumulativeProbability(xs[i]);
        sink += a;
    });
    double pdf_s = ns_per(NS, [&] {
        double a = 0;
        for (std::size_t i = 0; i < NS; ++i)
            a += d.getProbability(xs[i]);
        sink += a;
    });
    double lpdf_s = ns_per(NS, [&] {
        double a = 0;
        for (std::size_t i = 0; i < NS; ++i)
            a += d.getLogProbability(xs[i]);
        sink += a;
    });
    double q = ns_per(NQ, [&] {
        double a = 0;
        for (std::size_t i = 0; i < NQ; ++i)
            a += d.getQuantile(ps[i]);
        sink += a;
    });
    std::printf("%-12s %9.3f %9.3f %9.3f %9.3f %9.3f %9.3f %9.3f %7.4f %7.4f\n", name, pdf_b,
                lpdf_b, cdf_b, pdf_s, lpdf_s, cdf_s, q, ref_low, ref_high);
}
// LIBSTATS_BENCH_WARMUP_SECONDS=N: spin N seconds before the first measurement, so every row is
// taken in the sustained-frequency regime. Off by default. Needed on the Zen 4 box, where boost
// steps down ~1.5x some 8-15 s into a run and lands on different rows of the two binaries. The
// per-cell warm-up above does not replace it: that covers a 50-100 ms clock recovery, not a
// boost budget that runs out seconds into the process.
static void warmup() {
    const std::string s = bench_timing::envValue("LIBSTATS_BENCH_WARMUP_SECONDS");
    const double secs = s.empty() ? 0.0 : std::atof(s.c_str());
    if (secs <= 0.0)
        return;
    volatile double x = 1.0;
    const auto end = clk::now() + std::chrono::duration<double>(secs);
    while (clk::now() < end)
        for (int i = 0; i < 1000; ++i)
            x = x * 1.0000001 + 1e-9;
    std::printf("(warm-up %.0f s)\n", secs);
}
int main() {
    warmup();
    std::printf("%-12s %9s %9s %9s %9s %9s %9s %9s %7s %7s\n", "ns/elem", "pdf@1e6", "lpdf@1e6",
                "cdf@1e6", "pdf-sc", "lpdf-sc", "cdf-sc", "quantile", "ref-min", "ref-max");
    auto g = stats::GammaDistribution::create(2.5, 1.5);
    bench("gamma", *g, 0.0, 20.0, false);
    auto b = stats::BetaDistribution::create(2.0, 5.0);
    bench("beta", *b, 0.0, 1.0, false);
    auto po = stats::PoissonDistribution::create(12.0);
    bench("poisson", *po, 0.0, 40.0, true);
    auto t = stats::StudentTDistribution::create(7.0);
    bench("student_t", *t, -8.0, 8.0, false);
    auto bi = stats::BinomialDistribution::create(50, 0.3);
    bench("binomial", *bi, 0.0, 50.0, true);
    auto n = stats::GaussianDistribution::create(0.0, 1.0);
    bench("gaussian", *n, -5.0, 5.0, false);
    bench("gauss_under", *n, -45.0, -37.7, false);
    auto ln = stats::LogNormalDistribution::create(0.0, 1.0);
    bench("lognormal", *ln, 0.01, 10.0, false);
    auto vm = stats::VonMisesDistribution::create(0.0, 3.0);
    bench("von_mises", *vm, -3.14, 3.14, false);
    auto w = stats::WeibullDistribution::create(1.5, 2.0);
    bench("weibull", *w, 0.01, 6.0, false);
    auto e = stats::ExponentialDistribution::create(1.3);
    bench("exponential", *e, 0.0, 6.0, false);
    std::printf("(sink %g)\n", sink);
}
