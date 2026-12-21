// Bench buffers at fixed relative addresses.
//
// A batch call reads its inputs and writes its outputs as two streams. When the output sits a
// little ahead of the input at the same offset within a 4 KiB page, x86-64 cores, which match a
// load against earlier stores by the low address bits, make loads wait on stores they do not
// depend on (4K aliasing), and cheap kernels run up to 2.3x slow. Two separate heap blocks land
// wherever the allocator puts them, which changes from process to process: on Z (Zen 4), Gaussian
// LogPDF ran 3.4x slow in 15 of 17 processes whose output fell 64 bytes past the input modulo 4
// KiB and in none of 23 at 32 bytes, at both SIMD tiers; on I in November, erf ran 1.5x slow at
// two sizes (PLAN.md, 2026-11-24). A bench must fix the placement of what it times, code and
// data alike, or the allocator draws part of every result.
//
// InOut places both streams in one block aligned to a page: the input at the start, the output
// on a later page at kDefaultOutOffset (half a page) beyond the same page offset, as far from
// aliasing as a stride can be in either direction.
//
// Environment: LIBSTATS_BENCH_OUT_OFFSET, the output's offset in bytes beyond the input's page
// offset (0 to 4095, rounded down to a multiple of 64; default 2048), to sweep it on purpose.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <new>
#include <span>
#include <string>

namespace bench_buffers {

inline constexpr std::size_t kPage = 4096;
inline constexpr std::size_t kDefaultOutOffset = 2048;

/// LIBSTATS_BENCH_OUT_OFFSET when set and valid, else kDefaultOutOffset.
/// The Windows CRT deprecates std::getenv (as sustained_timing.h's envValue; this header stands
/// alone, for tests/code_layout_probe.cpp).
inline std::size_t outOffsetFromEnv() {
#ifdef _WIN32
    char* raw = nullptr;
    std::size_t len = 0;
    std::string s;
    if (_dupenv_s(&raw, &len, "LIBSTATS_BENCH_OUT_OFFSET") == 0 && raw != nullptr) {
        s = raw;
        std::free(raw);
    }
#else
    const char* raw = std::getenv("LIBSTATS_BENCH_OUT_OFFSET");
    const std::string s = raw != nullptr ? raw : "";
#endif
    if (!s.empty()) {
        char* end = nullptr;
        const long v = std::strtol(s.c_str(), &end, 10);
        if (*end == '\0' && v >= 0 && v < static_cast<long>(kPage))
            return static_cast<std::size_t>(v) / 64 * 64;
    }
    return kDefaultOutOffset;
}

/// An input and an output stream of `n` doubles each, at a fixed relative placement.
class InOut {
   public:
    explicit InOut(std::size_t n, std::size_t out_offset = outOffsetFromEnv())
        : n_(n), out_at_((n * sizeof(double) + kPage - 1) / kPage * kPage + out_offset) {
        const std::size_t bytes = out_at_ + n * sizeof(double);
        block_ = static_cast<std::byte*>(::operator new(bytes, std::align_val_t{kPage}));
        for (double& v : in())
            v = 0.0;
        for (double& v : out())
            v = 0.0;
    }
    ~InOut() { ::operator delete(block_, std::align_val_t{kPage}); }
    InOut(const InOut&) = delete;
    InOut& operator=(const InOut&) = delete;

    // Through void*: the block is page-aligned and out_at_ a multiple of 64, so both are
    // aligned for double (a direct byte* -> double* cast trips -Wcast-align).
    std::span<double> in() { return {static_cast<double*>(static_cast<void*>(block_)), n_}; }
    std::span<double> out() {
        return {static_cast<double*>(static_cast<void*>(block_ + out_at_)), n_};
    }

   private:
    std::size_t n_;
    std::size_t out_at_;
    std::byte* block_ = nullptr;
};

}  // namespace bench_buffers
