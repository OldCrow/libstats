// A consumer's view of the headers. This file is compiled as a consumer's would be: with libstats'
// include directories and none of the library's own LIBSTATS_HAS_* definitions or SIMD flags.
//
// 1. platform/simd.h states the tiers the library was built with (docs/SIMD_THREADING_AUDIT.md,
//    S10). It used to derive them from this file's own flags, so alignment and vector width
//    differed from the library's.
// 2. libstats.h in its default mode brings in no OS header (#343).
//
// EXPECT_* come from the build's list of SIMD definitions (LIBSTATS_SIMD_DEFINITIONS).

#include "libstats/libstats.h"

#if defined(_WINDOWS_) || defined(_SYS_SYSINFO_H) || defined(_SYS_SYSCTL_H_) ||                    \
    defined(_MACH_MACH_H_) || defined(__DISPATCH_PUBLIC__)
    #error "libstats.h in its default mode includes an OS header"
#endif

#include <cstddef>
#include <gtest/gtest.h>

namespace {

constexpr bool kSse2 =
#ifdef LIBSTATS_HAS_SSE2
    true;
#else
    false;
#endif
constexpr bool kAvx =
#ifdef LIBSTATS_HAS_AVX
    true;
#else
    false;
#endif
constexpr bool kAvx2 =
#ifdef LIBSTATS_HAS_AVX2
    true;
#else
    false;
#endif
constexpr bool kAvx512 =
#ifdef LIBSTATS_HAS_AVX512
    true;
#else
    false;
#endif
constexpr bool kNeon =
#ifdef LIBSTATS_HAS_NEON
    true;
#else
    false;
#endif

TEST(HeaderFacts, TiersAreTheLibrarysOwn) {
    EXPECT_EQ(kSse2, bool{EXPECT_SSE2});
    EXPECT_EQ(kAvx, bool{EXPECT_AVX});
    EXPECT_EQ(kAvx2, bool{EXPECT_AVX2});
    EXPECT_EQ(kAvx512, bool{EXPECT_AVX512});
    EXPECT_EQ(kNeon, bool{EXPECT_NEON});
}

TEST(HeaderFacts, WidthFollowsTheTiers) {
    const std::size_t width = EXPECT_AVX512                  ? 8
                              : (EXPECT_AVX2 || EXPECT_AVX)  ? 4
                              : (EXPECT_SSE2 || EXPECT_NEON) ? 2
                                                             : 1;
    EXPECT_EQ(stats::simd::utils::double_vector_width(), width);
    EXPECT_GE(stats::simd::utils::optimal_alignment(), width * sizeof(double));
}

}  // namespace
