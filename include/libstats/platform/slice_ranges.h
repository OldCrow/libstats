#pragma once

#include <algorithm>
#include <cstddef>

/**
 * @file slice_ranges.h
 * @brief How parallelForSlices divides `count` elements among `threads` tasks.
 *
 * Shared by ParallelUtils::parallelForSlices (thread_pool.h) and
 * WorkStealingPool::parallelForSlices (work_stealing_pool.h).
 *
 * The range is cut into blocks of kSliceRangeAlign elements, and the blocks are
 * dealt out evenly: R = min(threads, blocks) contiguous ranges whose block
 * counts differ by at most one, the longer ranges first. The partial final
 * block goes to the last range. So every range but the last is a multiple of
 * kSliceRangeAlign long, every range starts on a multiple of it, the last
 * range ends at `count`, and no range is shorter than one whole block. The
 * longest range is at most ceil(blocks / R) blocks plus the remainder.
 *
 * Each range is then handed to the kernel in calls of `slice` elements; a
 * range's remainder is folded into its last call, so a call is never shorter
 * than min(slice, range) and never longer than 2 * slice - 1, the bounds the
 * #191 sizing gave. A call is therefore never below a kernel's SIMD minimum
 * (at most 8 elements on every tier), and the only tail shorter than a vector
 * is the one ending at `count`, the same elements a single VECTORIZED call
 * ends on.
 *
 * Before (#323, 2026-11-26) the unit of division was the whole `slice`: runs of
 * ceil(S / T) slices, S = count / slice, which leaves threads idle when
 * T < S < 2T (14 slices on 12 threads made 7 tasks). The 2026-11-28 Zen 4
 * prototype sitting showed the result as a sawtooth in the PARALLEL timings
 * between 10,000 and 25,000 elements.
 */

namespace stats {
namespace detail {

/// Range granularity, in elements: a power of two and a multiple of every
/// tier's vector width and SIMD minimum.
inline constexpr std::size_t kSliceRangeAlign = 64;

/// Number of ranges `count` elements are divided into for `threads` tasks.
inline constexpr std::size_t sliceRangeCount(std::size_t count, std::size_t threads) noexcept {
    const std::size_t blocks = std::max<std::size_t>(1, count / kSliceRangeAlign);
    return std::min(std::max<std::size_t>(1, threads), blocks);
}

/// Bounds [begin, end) of range `r` of `ranges` (see sliceRangeCount).
struct SliceRange {
    std::size_t begin;
    std::size_t end;
};

inline constexpr SliceRange sliceRange(std::size_t count, std::size_t ranges,
                                       std::size_t r) noexcept {
    const std::size_t blocks = std::max<std::size_t>(1, count / kSliceRangeAlign);
    const std::size_t base = blocks / ranges;
    const std::size_t extra = blocks % ranges;  // the first `extra` ranges get one more block
    const std::size_t firstBlock = r * base + std::min(r, extra);
    const std::size_t numBlocks = base + (r < extra ? 1 : 0);
    const std::size_t begin = firstBlock * kSliceRangeAlign;
    const std::size_t end = (r + 1 == ranges) ? count : begin + numBlocks * kSliceRangeAlign;
    return {begin, end};
}

/// Call task(start, len) over [begin, end) in pieces of `slice`, the remainder
/// folded into the last piece.
template <typename Task>
void forEachSliceOfRange(std::size_t begin, std::size_t end, std::size_t slice, Task&& task) {
    const std::size_t len = end - begin;
    const std::size_t pieces = std::max<std::size_t>(1, len / slice);
    for (std::size_t p = 0; p < pieces; ++p) {
        const std::size_t start = begin + p * slice;
        task(start, p + 1 == pieces ? end - start : slice);
    }
}

}  // namespace detail
}  // namespace stats
