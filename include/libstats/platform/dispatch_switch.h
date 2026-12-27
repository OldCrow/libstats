#pragma once

namespace stats {
namespace detail {

/// PROTOTYPE: AUTO dispatches by work (true, the default) or by the crossover table (false). The
/// environment variable LIBSTATS_DISPATCH=table sets the start value; the bench switches per cell.
[[nodiscard]] bool dispatchByWork() noexcept;
void setDispatchByWork(bool on) noexcept;

/// PROTOTYPE: a work figure in ns to use in place of the tier's own, kParallelWorkNs; 0 (the
/// default) keeps the tier's. For the bench, which compares figures in one process.
[[nodiscard]] double workFigureOverrideNs() noexcept;
void setWorkFigureOverrideNs(double ns) noexcept;

}  // namespace detail
}  // namespace stats
