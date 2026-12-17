#include "libstats/distributions/cauchy.h"
#include "bench/profile_inputs.h"
#include "bench/sustained_timing.h"
#include <cpuid.h>
#include <cstdio>
#include <immintrin.h>
static bool xgetbv1() { unsigned a, b, c, d; __cpuid_count(0xD, 1, a, b, c, d); return a & 4; }
static unsigned long long xinuse() { unsigned lo, hi; __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(1)); return ((unsigned long long)hi << 32) | lo; }
#define P(s) std::fprintf(stderr, "%-36s upperYMM=%llu\n", s, (xinuse() >> 2) & 1)
int main() {
    std::fprintf(stderr, "XGETBV ecx=1 supported: %d\n", xgetbv1());
    P("start");
    const auto d = stats::CauchyDistribution::create(0.0, 1.0).unwrap();
    P("after create");
    std::mt19937 gen(42);
    auto x = profile_inputs::make("Cauchy", 8192, gen);
    P("after make");
    std::vector<double> y(8192);
    P("after vector");
    stats::detail::PerformanceHint h{stats::detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED, std::nullopt};
    d.getProbability(std::span<const double>(x), std::span<double>(y), h);
    P("after getProbability V");
    bench_timing::busyGap(2000.0);
    P("after busyGap");
    std::printf("%zu:%.2f\n", (size_t)8192, 2.07);
    P("after printf");
    auto x2 = profile_inputs::make("Cauchy", 16384, gen);
    P("after make 2");
}
