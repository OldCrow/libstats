#pragma once

/**
 * @file common/distribution_impl_common.h
 * @brief SIMD and thread pool for the distribution source files
 *
 * Include it from a distribution's .cpp only. A public header must not, and neither must a file
 * below the distribution layer, which includes the one it uses (#343).
 */

#include "libstats/platform/simd.h"         // SIMD intrinsics and VectorOps
#include "libstats/platform/thread_pool.h"  // Thread pool
