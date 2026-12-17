// Usage: probe3 <spinners> <rounds>; per call: ref loop, kernel, ref loop. Reports median ns/elem,
// median GHz (from the ref loops) and median cycles/elem (ns x GHz per call).
#include "libstats/distributions/beta.h"
#include "libstats/distributions/cauchy.h"
#include "libstats/distributions/gamma.h"
#include "libstats/distributions/poisson.h"
#include "libstats/distributions/student_t.h"
#include "bench/profile_inputs.h"
#include "bench/sustained_timing.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
using H = stats::detail::PerformanceHint;
using clk = std::chrono::steady_clock;
static double nsSince(clk::time_point t0) { return std::chrono::duration<double, std::nano>(clk::now() - t0).count(); }
__attribute__((noinline)) static double refGHz() {  // 200k dependent adds, 1 cycle each
    unsigned long long a = 0; const auto t0 = clk::now();
    for (int i = 0; i < 200000; ++i) __asm__ volatile("add $1, %0" : "+r"(a));
    return 200000.0 / nsSince(t0);
}
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
template <class D, class F> static void cell(const char* name, const D& d, std::size_t n, const char* op, F call) {
    std::mt19937 gen(42);
    const auto x = profile_inputs::make(name, n, gen);
    std::vector<double> y(n);
    const std::span<const double> xs(x); const std::span<double> ys(y);
    std::vector<double> ns, gh, cyc;
    for (int i = 0; i < 31; ++i) call(d, xs, ys);  // warm
    for (int i = 0; i < 101; ++i) {
        bench_timing::busyGap(2000.0);
        const double g0 = refGHz();
        const auto t0 = clk::now(); call(d, xs, ys); const double t = nsSince(t0) / n;
        const double g = 0.5 * (g0 + refGHz());
        ns.push_back(t); gh.push_back(g); cyc.push_back(t * g);
    }
    std::printf("%s,%zu,%s,%.3f,%.3f,%.3f\n", name, n, op, med(ns), med(gh), med(cyc)); std::fflush(stdout);
}
int main(int argc, char** argv) {
    const int spinners = std::atoi(argv[1]);
    std::atomic<bool> stop{false}; std::vector<std::thread> th;
    for (int i = 0; i < spinners; ++i) th.emplace_back([&] { unsigned long long a = 0; while (!stop.load(std::memory_order_relaxed)) __asm__ volatile("add $1, %0" : "+r"(a)); });
    const H h{H::PreferredStrategy::FORCE_VECTORIZED, std::nullopt};
    const auto beta = stats::BetaDistribution::create(2.0, 5.0).unwrap();
    const auto st = stats::StudentTDistribution::create(5.0).unwrap();
    const auto poi = stats::PoissonDistribution::create(3.5).unwrap();
    const auto gam = stats::GammaDistribution::create(2.0, 1.0).unwrap();
    const auto cau = stats::CauchyDistribution::create(0.0, 1.0).unwrap();
    auto cdf = [&](auto& d, auto xs, auto ys) { d.getCumulativeProbability(xs, ys, h); };
    cell("Beta", beta, 8192, "cdf", cdf);
    cell("StudentT", st, 8192, "cdf", cdf);
    cell("Poisson", poi, 8192, "cdf", cdf);
    cell("Gamma", gam, 8192, "cdf", cdf);
    cell("Cauchy", cau, 8192, "pdf", [&](auto& d, auto xs, auto ys) { d.getProbability(xs, ys, h); });
    stop = true; for (auto& t : th) t.join();
}
