#pragma once
// Scratch storage for batch kernels that need an intermediate array beside `results`.
//
// Why not a std::vector per call: a heap allocation per batch call costs on every platform, and
// on Windows its cost is bimodal by process — Z (Zen 4) measured 0.6 or 22–28 reference units per
// element for one 64 KiB allocation, which made Laplace LogPDF read 4.8 or 27–35 units by process
// (PLAN.md, placement tests, 2026-12-20). The kernels below get their scratch without the
// allocator:
//
// - forEachChunk: a fixed stack buffer and the kernel's steps applied a chunk at a time. Every
//   step is elementwise, so this changes no value.
// - ThreadScratch: for a kernel that hands the whole transformed span to another distribution's
//   batch call, where chunking would change the delegate's dispatch (a PARALLEL split, for one).
//   A per-thread buffer, grown to the largest count the thread has seen and reused.
//
// And forWholeVectors, for a kernel that must see whole vectors only.
#include <algorithm>
#include <cstddef>
#include <vector>

namespace stats::detail::batch_scratch {

/// Elements per chunk: 512 doubles, 4 KiB; a multiple of every SIMD width (2, 4, 8).
inline constexpr std::size_t kChunk = 512;
/// Capacity a chunk buffer needs: the last chunk takes up to 2·kChunk − 1 elements.
inline constexpr std::size_t kChunkCapacity = 2 * kChunk;

/// Calls f(offset, n) over [0, count) in chunks of kChunk; the last chunk absorbs a remainder
/// shorter than kChunk, so every n is at least min(count, kChunk) and below kChunkCapacity.
template <class F>
inline void forEachChunk(std::size_t count, F f) {
    std::size_t off = 0;
    while (off < count) {
        const std::size_t left = count - off;
        const std::size_t n = left < kChunkCapacity ? left : kChunk;
        f(off, n);
        off += n;
    }
}

/// Doubles in the widest vector (AVX-512).
inline constexpr std::size_t kMaxVectorWidth = 8;

/// Calls kernel(in, out, n) with n a multiple of width (1, 2, 4 or 8) only: once for the whole
/// vectors of x and once more for the rest, padded to a vector by repeating its last element. So
/// each element takes the vector code, and its bits do not depend on where in the batch it stands.
/// The padding repeats an element of the batch, because a constant could take a rare path of the
/// kernel. The kernel must be elementwise; out may be x if the kernel allows that.
template <class Kernel>
inline void forWholeVectors(std::size_t width, const double* x, double* out, std::size_t count,
                            const Kernel& kernel) {
    const std::size_t rest = count & (width - 1);
    const std::size_t whole = count - rest;
    if (whole != 0)
        kernel(x, out, whole);
    if (rest == 0)
        return;
    alignas(64) double in[kMaxVectorWidth];
    alignas(64) double result[kMaxVectorWidth];
    for (std::size_t i = 0; i < width; ++i)
        in[i] = x[whole + std::min(i, rest - 1)];
    kernel(static_cast<const double*>(in), static_cast<double*>(result), width);
    std::copy_n(result, rest, out + whole);
}

/// A per-thread reusable buffer of at least n doubles, valid for the object's lifetime. A nested
/// use on the same thread (a pool worker that runs another batch while one is live) gets its own
/// allocation instead of sharing the buffer. The thread keeps the buffer, sized to the largest
/// count it has seen, up to kKept doubles; a larger one is freed when the batch ends.
class ThreadScratch {
   public:
    /// 1,048,576 doubles, 8 MiB. One batch of 100 million elements left 800 MB with its thread
    /// (docs/SIMD_THREADING_AUDIT.md S15).
    static constexpr std::size_t kKept = std::size_t{1} << 20;

    /// The doubles this thread's buffer holds now.
    static std::size_t kept() noexcept { return state().buffer.capacity(); }

    explicit ThreadScratch(std::size_t n) {
        Slot& slot = state();
        if (!slot.busy) {
            slot.busy = true;
            owner_ = true;
            if (slot.buffer.size() < n)
                slot.buffer.resize(n);
            data_ = slot.buffer.data();
        } else {
            own_.resize(n);
            data_ = own_.data();
        }
    }
    ~ThreadScratch() {
        if (!owner_)
            return;
        Slot& slot = state();
        slot.busy = false;
        if (slot.buffer.capacity() > kKept)
            std::vector<double>().swap(slot.buffer);
    }
    ThreadScratch(const ThreadScratch&) = delete;
    ThreadScratch& operator=(const ThreadScratch&) = delete;

    double* data() noexcept { return data_; }

   private:
    struct Slot {
        std::vector<double> buffer;
        bool busy = false;
    };
    static Slot& state() {
        thread_local Slot slot;
        return slot;
    }

    double* data_ = nullptr;
    bool owner_ = false;
    std::vector<double> own_;
};

}  // namespace stats::detail::batch_scratch
