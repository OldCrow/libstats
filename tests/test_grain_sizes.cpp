// The grain sizes and the parallel threshold in platform_constants.h are usable on this machine.

#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"

#include <cstddef>
#include <gtest/gtest.h>
#include <initializer_list>

TEST(GrainSizes, GrainSizesAndThresholdsAreUsable) {
    for (const std::size_t v :
         {stats::arch::get_default_grain_size(), stats::arch::get_optimal_grain_size(),
          stats::arch::get_simple_operation_grain_size()}) {
        EXPECT_GT(v, 0u);
        EXPECT_LT(v, 50000u);
    }
    EXPECT_GT(stats::arch::get_min_elements_for_distribution_parallel(), 0u);
    EXPECT_LT(stats::arch::get_min_elements_for_distribution_parallel(), 100000u);
}
