// Usage: probe2 <spin:0|1> <Name:n:op>... ; prints ns/element and GHz measured right after each cell.
#include "libstats/distributions/beta.h"
#include "libstats/distributions/weibull.h"
#include "libstats/distributions/uniform.h"
#include "libstats/distributions/cauchy.h"
#include "libstats/distributions/poisson.h"
#include "bench/profile_inputs.h"
#include "bench/sustained_timing.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
using H = stats::detail::PerformanceHint;
__attribute__((noinline)) static double ghz() {
    unsigned long long a = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20000000; ++i) __asm__ volatile("add $1, %0" : "+r"(a));
    return 20000000.0 / std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
}
template <class D> static void cell(const char* name, const D& d, std::size_t n, const std::string& op) {
    std::mt19937 gen(42);
    const auto x = profile_inputs::make(name, n, gen);
    std::vector<double> y(n);
    const H h{H::PreferredStrategy::FORCE_VECTORIZED, std::nullopt};
    const std::span<const double> xs(x); const std::span<double> ys(y);
    double g0 = ghz();
    auto t = bench_timing::timeCellSpaced([&] {
        if (op == "pdf") d.getProbability(xs, ys, h);
        else if (op == "logpdf") d.getLogProbability(xs, ys, h);
        else d.getCumulativeProbability(xs, ys, h); }, 2000.0);
    std::printf("%s,%zu,%s,%.3f,%.2f,%.2f\n", name, n, op.c_str(), t.median_ns / n, g0, ghz());
    std::fflush(stdout);
}
int main(int argc, char** argv) {
    std::atomic<bool> stop{false};
    std::thread spinner;
    if (std::atoi(argv[1])) spinner = std::thread([&] { unsigned long long a = 0; while (!stop.load(std::memory_order_relaxed)) __asm__ volatile("add $1, %0" : "+r"(a)); });
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i]; auto p1 = s.find(':'), p2 = s.rfind(':');
        std::string name = s.substr(0, p1), op = s.substr(p2 + 1); std::size_t n = std::stoul(s.substr(p1 + 1, p2 - p1 - 1));
        if (name == "Beta") cell("Beta", stats::BetaDistribution::create(2.0, 5.0).unwrap(), n, op);
        else if (name == "Weibull") cell("Weibull", stats::WeibullDistribution::create(2.0, 1.0).unwrap(), n, op);
        else if (name == "Uniform") cell("Uniform", stats::UniformDistribution::create(0.0, 1.0).unwrap(), n, op);
        else if (name == "Cauchy") cell("Cauchy", stats::CauchyDistribution::create(0.0, 1.0).unwrap(), n, op);
        else if (name == "Poisson") cell("Poisson", stats::PoissonDistribution::create(3.5).unwrap(), n, op);
    }
    stop = true; if (spinner.joinable()) spinner.join();
}
