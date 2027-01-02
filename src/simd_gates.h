#pragma once

// The CPU features each x86 SIMD tier's objects may execute: one predicate per tier for the
// dispatcher (simd_dispatch.cpp), the policy (simd_policy.cpp) and the kernels' own entry guards,
// so a level is never reported, selected or entered on a CPU that lacks part of it.
//
// AVX-512: simd_avx512.cpp uses DQ intrinsics, and clang-cl's /arch:AVX512 lets the compiler emit
// BW and VL forms as well (kmovd; EVEX encodings on xmm/ymm16-31). Every CPU with F and DQ has BW
// and VL today, but a hypervisor can mask CPUID subsets (docs/SIMD_THREADING_AUDIT.md S6).
// The same flag lets it emit AVX2 and FMA forms, and cl.exe does (vfmadd213sd, vpsubd), so the tier
// needs all of the AVX2 tier's features too.
// AVX2: simd_avx2.cpp assumes FMA, a separate CPUID bit.
//
// The rules take the feature record, so a test can ask about CPUs it does not run on. They are
// templates because the kernels' files must not include the record's header: an inline function
// of it, compiled there for AVX-512, could be the copy the linker keeps for every CPU.

namespace stats::arch::simd_gates {

template <typename Features>
[[nodiscard]] constexpr bool allowsAvx2Tier(const Features& cpu) noexcept {
    return cpu.avx2 && cpu.fma;
}

template <typename Features>
[[nodiscard]] constexpr bool allowsAvx512Tier(const Features& cpu) noexcept {
    return allowsAvx2Tier(cpu) && cpu.avx512f && cpu.avx512dq && cpu.avx512bw && cpu.avx512vl;
}

// The same for the CPU this process runs on; defined in cpu_detection.cpp.
[[nodiscard]] bool avx512Tier();
[[nodiscard]] bool avx2Tier();

}  // namespace stats::arch::simd_gates
