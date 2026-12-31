#pragma once

// The CPU features each x86 SIMD tier's objects may execute: one predicate per tier for the
// dispatcher (simd_dispatch.cpp), the policy (simd_policy.cpp) and the kernels' own entry guards,
// so a level is never reported, selected or entered on a CPU that lacks part of it.
//
// AVX-512: simd_avx512.cpp uses DQ intrinsics, and clang-cl's /arch:AVX512 lets the compiler emit
// BW and VL forms as well (kmovd; EVEX encodings on xmm/ymm16-31). Every CPU with F and DQ has BW
// and VL today, but a hypervisor can mask CPUID subsets (docs/SIMD_THREADING_AUDIT.md S6).
// AVX2: simd_avx2.cpp assumes FMA, a separate CPUID bit.

#include "libstats/common/cpu_detection_fwd.h"

namespace stats::arch::simd_gates {

inline bool avx512Tier() {
    return stats::arch::supports_avx512() && stats::arch::supports_avx512dq() &&
           stats::arch::supports_avx512bw() && stats::arch::supports_avx512vl();
}

inline bool avx2Tier() {
    return stats::arch::supports_avx2() && stats::arch::supports_fma();
}

}  // namespace stats::arch::simd_gates
