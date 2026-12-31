// simd_implementation_common.h
// Common includes and declarations for SIMD implementation files
//
// Each kernel file is compiled for its own tier. An inline function of any header it includes is
// too, and the linker may keep that copy for the whole program (#343). So nothing here includes
// <chrono> or a stream, which on Windows bring such functions: hence the forward headers.
// test_portable_kernels checks the result.

#pragma once

#ifndef LIBSTATS_SIMD_IMPLEMENTATION_COMMON_H
    #define LIBSTATS_SIMD_IMPLEMENTATION_COMMON_H

    // Core lightweight headers - always needed
    #include "libstats/core/math_constants.h"  // Mathematical constants used in SIMD computations

    // Forward declarations for heavy headers
    #include "cpu_detection_fwd.h"
    #include "platform_constants_fwd.h"

    // The main SIMD interface is still needed
    #include "libstats/platform/simd.h"

    // Standard library essentials for SIMD operations
    #include <cmath>
    #include <cstddef>
    #include <cstdint>

// Platform-specific SIMD intrinsics are included conditionally in each implementation file
// This avoids pulling in unnecessary intrinsics headers

namespace stats {
namespace simd {
namespace ops {

// Common SIMD helper functions and constants can be declared here
// These are implementation details shared across SIMD variants

// Helper to check alignment (useful across all SIMD implementations)
inline bool is_aligned(const void* ptr, std::size_t alignment) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & (alignment - 1)) == 0;
}

// Common SIMD width constants are in platform_constants_fwd.h
// Additional implementation-specific helpers can be added here as needed

}  // namespace ops
}  // namespace simd
}  // namespace stats

#endif  // LIBSTATS_SIMD_IMPLEMENTATION_COMMON_H
