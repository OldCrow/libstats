#pragma once

namespace stats {
namespace detail {

/// PROTOTYPE: AUTO dispatches by work (true, the default) or by the crossover table (false). The
/// environment variable LIBSTATS_DISPATCH=table sets the start value; the bench switches per cell.
[[nodiscard]] bool dispatchByWork() noexcept;
void setDispatchByWork(bool on) noexcept;

}  // namespace detail
}  // namespace stats
