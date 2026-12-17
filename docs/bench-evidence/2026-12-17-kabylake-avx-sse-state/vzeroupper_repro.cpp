#include "libstats/distributions/cauchy.h"
#include "libstats/libstats.h"
#include "bench/profile_inputs.h"
#include "bench/sustained_timing.h"
#include "tool_utils.h"
#include <cstdio>
#include <immintrin.h>
__attribute__((target("avx"))) static void vzu() { _mm256_zeroupper(); }
static bool gVzu = false;
#include <cstring>
int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "init") == 0) stats::initialize_performance_systems();
    if (argc > 1 && std::strcmp(argv[1], "vzu") == 0) gVzu = true;
    if (argc > 1 && std::strcmp(argv[1], "feat") == 0) { const auto& f = stats::arch::get_features(); std::printf("l3=%zu\n", (std::size_t)f.l3_cache_size); }
    if (argc > 1 && std::strcmp(argv[1], "simd") == 0) std::printf("%s\n", stats::arch::simd::VectorOps::get_active_simd_level().c_str());
    if (argc > 1 && std::strcmp(argv[1], "header") == 0) stats::detail::detail::displayToolHeader("x", "y");
    const auto d = stats::CauchyDistribution::create(0.0, 1.0).unwrap();
    std::mt19937 gen(42);
    for (std::size_t n : {8192ul, 16384ul, 75000ul, 150000ul}) {
        const auto x = profile_inputs::make("Cauchy", n, gen);
        std::vector<double> y(n);
        stats::detail::PerformanceHint h{stats::detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED, std::nullopt};
        auto t = bench_timing::timeCellSpaced([&] { if (gVzu) vzu(); d.getProbability(std::span<const double>(x), std::span<double>(y), h); }, 2000.0);
        std::printf("%zu:%.2f ", n, t.median_ns / n);
    }
    std::printf("\n");
}
