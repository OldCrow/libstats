#include "libstats/core/performance_dispatcher.h"

#include "libstats/core/dispatch_thresholds.h"
#include "libstats/platform/dispatch_switch.h"
#include "libstats/platform/simd_policy.h"

namespace stats {
namespace detail {  // Performance utilities

PerformanceDispatcher::PerformanceDispatcher()
    : simd_level_(arch::simd::SIMDPolicy::getBestLevel()) {}

Strategy PerformanceDispatcher::selectByWork(size_t batch_size, const CostKey& key,
                                             OperationType op_type,
                                             const SystemCapabilities& system) const {
    const double cost = getPathCostNs(simd_level_, key, op_type);
    const double other = workFigureOverrideNs();
    const double figure = other > 0.0 ? other : kParallelWorkNs(simd_level_);
    if (static_cast<double>(batch_size) * cost < figure)
        return Strategy::VECTORIZED;
    return selectMultiThreadedStrategy(key.row, system);
}

Strategy PerformanceDispatcher::selectMultiThreadedStrategy(
    [[maybe_unused]] DistributionType dist_type,
    [[maybe_unused]] const SystemCapabilities& system) noexcept {
    // PARALLEL on every platform (decided 2026-11-25). Work stealing was selected on
    // hyper-threaded macOS on profiling that showed it up to 7:1 ahead there. Those captures ran
    // with its idle workers polling, which held the cores' clock up, and with twice the threads
    // (logical against physical cores); neither is a property of stealing. The pool now sleeps
    // when idle (#333). Strategy::WORK_STEALING and WorkStealingPool were removed in v3.0.0.
    return Strategy::PARALLEL;
}

}  // namespace detail
}  // namespace stats
