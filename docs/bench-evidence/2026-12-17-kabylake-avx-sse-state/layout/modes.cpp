#include "libstats/distributions/cauchy.h"
#include "bench/profile_inputs.h"
#include "bench/sustained_timing.h"
#include <cstdio>
#include <cstring>
#include <immintrin.h>
__attribute__((target("avx"), noinline)) static void vzu() { _mm256_zeroupper(); }
__attribute__((noinline)) static void xg() { unsigned lo, hi; __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(1)); }
__attribute__((noinline)) static void nop() { __asm__ volatile(""); }
static int gMode = 0;
int main(int argc, char** argv) {
    const char* m = argc > 1 ? argv[1] : "none";
    gMode = !std::strcmp(m, "vzu") ? 1 : !std::strcmp(m, "xg") ? 2 : !std::strcmp(m, "nop") ? 3 : 0;
    const auto d = stats::CauchyDistribution::create(0.0, 1.0).unwrap();
    std::mt19937 gen(42);
    std::printf("%-5s", m);
    for (std::size_t n : {8192ul, 16384ul, 75000ul, 150000ul}) {
        const auto x = profile_inputs::make("Cauchy", n, gen);
        std::vector<double> y(n);
        stats::detail::PerformanceHint h{stats::detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED, std::nullopt};
        auto t = bench_timing::timeCellSpaced([&] {
            if (gMode == 1) vzu(); else if (gMode == 2) xg(); else if (gMode == 3) nop();
            d.getProbability(std::span<const double>(x), std::span<double>(y), h); }, 2000.0);
        std::printf(" %zu:%.2f", n, t.median_ns / n);
    }
    std::printf("\n");
}
