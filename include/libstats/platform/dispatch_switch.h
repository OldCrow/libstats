#pragma once

namespace stats {
namespace detail {

/// A work figure in ns to use in place of the tier's own, kParallelWorkNs; 0 (the
/// default) keeps the tier's. For the bench, which compares figures in one process.
[[nodiscard]] double workFigureOverrideNs() noexcept;
void setWorkFigureOverrideNs(double ns) noexcept;

}  // namespace detail
}  // namespace stats
