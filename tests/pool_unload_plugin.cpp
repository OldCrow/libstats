// A plugin DLL for test_pool_unload_windows: one exported C function runs a PARALLEL batch, which
// starts libstats' global pool. The host then unloads this DLL with FreeLibrary. Built twice:
// linked to stats.dll (the pool lives in stats.dll, unloaded with the plugin) and to the static
// library (the pool lives in the plugin itself).

#include "libstats/distributions/gaussian.h"

#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

extern "C" __declspec(dllexport) int libstats_unload_run_batch() {
    using stats::detail::PerformanceHint;
    constexpr std::size_t kCount = 200000;
    std::vector<double> xs(kCount), par(kCount), scalar(kCount);
    for (std::size_t i = 0; i < kCount; ++i) {
        xs[i] = -4.0 + 8.0 * static_cast<double>(i) / static_cast<double>(kCount);
    }
    const stats::GaussianDistribution gaussian(0.0, 1.0);
    PerformanceHint parallel;
    parallel.strategy = PerformanceHint::PreferredStrategy::FORCE_PARALLEL;
    PerformanceHint serial;
    serial.strategy = PerformanceHint::PreferredStrategy::FORCE_SCALAR;
    gaussian.getProbability(std::span<const double>(xs), std::span<double>(par), parallel);
    gaussian.getProbability(std::span<const double>(xs), std::span<double>(scalar), serial);
    int mismatched = 0;
    for (std::size_t i = 0; i < kCount; ++i) {
        if (!std::isfinite(par[i]) || std::abs(par[i] - scalar[i]) > 1e-12) {
            ++mismatched;
        }
    }
    return mismatched;
}
