# libstats Build System Guide

This guide describes the v3.0.0 build system for libstats.

## Baseline

libstats v3.0.0 requires C++20. Each item has two floors:

- the **supported floor**: what these docs state and CI builds at. An issue
  that reproduces only below it may be closed.
- the **enforced floor**: below it configure stops with an error. Between the
  two, configure warns that the build is unsupported and goes on.

| Item | Supported | Enforced | Notes |
|---|---|---|---|
| macOS | 15 | 13 (when `CMAKE_OSX_DEPLOYMENT_TARGET` is set) | The releases Apple patches when a libstats release ships: 15, 26 and 27 for v3.0.0. A host below macOS 15 warns too. |
| AppleClang | 16 (Xcode 16) | 15 | System AppleClang and Apple libc++ only |
| GCC | 13 | 13 | CI's main matrix uses GCC 14; GCC 13 builds in the coverage job and both AVX-512 workflows |
| Clang | 17 | 17 | |
| MSVC | 19.44 (Visual Studio 2022 17.14) | 19.38 (17.8) | 17.14 is serviced until 2032; the correctness build |
| clang-cl | Clang 17 | Clang 17 | The performance build (Ninja), used for every timing and threshold capture; version used: 22.1.3 (VS-bundled) |
| CMake | 3.25 | 3.25 | Debian 12 ships 3.25 |
| Python (scripts) | 3.11 | none | Repository scripts and their self-tests; the library does not need Python |
| Highway | 1.4 | through corvus | A system corvus brings a system Highway |

Supported floors are set per release (PLAN.md step 6, decided 2026-12-12).

## Dependencies

libstats has one library dependency: [corvus](https://github.com/OldCrow/corvus)
(special and elementary functions, MIT), which itself uses Google Highway
(Apache-2.0). `cmake/FindOrFetchCorvus.cmake` resolves it at configure time:

- `find_package(corvus 1.3.0 CONFIG)` first — a system corvus, which in turn
  needs a system Highway ≥ 1.4 (corvus's own find-or-fetch rule). The floor
  is the pinned version, and moves with it.
- Otherwise `FetchContent`, pinned to a release tag (`v1.3.0`). The pin is an
  accuracy pin as much as an API pin: bump it only with a
  characterization-sweep regeneration (`docs/ACCURACY_CHARACTERIZATION.md`);
  the `corvus-pin-currency` CI canary flags drift.

Which path ran is printed at configure time and sets `LIBSTATS_CORVUS_PROVIDER`
(`system` / `fetched`). It matters for one thing: **`install` is supported only
with a system corvus.** A fetched corvus is a build-tree target outside the
export set, so `install(EXPORT)` cannot express `libstats_static`'s
`$<LINK_ONLY:corvus::corvus>` against it — the same rule corvus applies to
Highway. The FetchContent path never installs (it is what pylibstats wheels
use), so it never trips this. To install libstats, install Highway and corvus
first (source builds, `-DCMAKE_INSTALL_PREFIX=<prefix>`, then configure
libstats with `-DCMAKE_PREFIX_PATH=<prefix>`); the CI install-contract leg
does exactly that.

corvus dispatches on its own CPUID. `LIBSTATS_MAX_SIMD_TIER` (below) caps
libstats' arithmetic kernels only; the transcendentals and special functions
run on the tier corvus selects.

## Quick start

```bash
cmake -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure -LE "timing|benchmark"
```

## Presets

`CMakePresets.json` (schema 6, min CMake 3.25):

| Preset | Build type | Directory |
|---|---|---|
| `dev` | `Dev` | `build/` (default workflow) |
| `release` | `Release` | `build-release/` |
| `debug` | `Debug` | `build-debug/` |
| `rel-with-debug` | `RelWithDebInfo` | `build-relwithdebinfo/` (preferred for profiling) |
| `strict` | `Strict` | `build-strict/` |

Deviation from the fleet's shared preset vocabulary: `release` maps to
`build-release/` rather than `build/`, because the default `dev` workflow
already claims `build/`. It is grandfathered alongside the `Dev` build type.

## Build types

| Build type | Purpose |
|---|---|
| `Dev` | Default developer build with light optimisation and debug info |
| `Debug` | Full debug build |
| `Release` | Optimised production build |
| `RelWithDebInfo` | Optimised build with debug symbols |
| `Strict` | Cross-compiler strict warnings with `-Werror` |

`Dev` (the default) and `Strict` (the `-Werror` vehicle) are custom build
types, grandfathered under a CMake House Style exception; do not copy them
into other repos.

Use `Strict` for warning audits:

```bash
cmake -B build-strict -DCMAKE_BUILD_TYPE=Strict
cmake --build build-strict --parallel
```

## CMake options

```bash
# Verbose configure messages
cmake -B build -DLIBSTATS_VERBOSE_BUILD=ON

# Force TBB even on platforms with native threading support
cmake -B build -DLIBSTATS_FORCE_TBB=ON

# Enable runtime CPU checks when cross-compiling
cmake -B build -DLIBSTATS_ENABLE_RUNTIME_CHECKS=ON

# Disable tools, tests or examples (examples default ON only for a top-level build)
cmake -B build -DLIBSTATS_BUILD_TOOLS=OFF -DLIBSTATS_BUILD_TESTS=OFF -DLIBSTATS_BUILD_EXAMPLES=OFF

# Windows: add a global /arch: flag for the build machine's tier. The binary then needs a CPU
# of that tier or above. The default, ON, runs on any x86-64 CPU ("SIMD detection", below)
cmake -B build -DLIBSTATS_PORTABLE=OFF

# Disable OpenMP when GCD (macOS) or the Windows Thread Pool is available, so two
# thread pools do not oversubscribe the cores
cmake -B build -DLIBSTATS_PREFER_PLATFORM_THREADING=ON

# Doxygen documentation target
cmake -B build -DBUILD_DOCS=ON

# Cap the highest compiled x86 SIMD tier (SSE2|AVX|AVX2|AVX512; empty = no cap).
# Runtime dispatch normally picks the highest tier the CPU supports, so lower-tier
# kernels never execute on capable hardware; a cap compiles the higher tiers OUT,
# letting a lower tier run — and be validated or profiled — natively. Used for the
# first native SSE2 run (exposed #74) and the measured kAvx table (2026-09-04
# capped leg). Assert the active tier afterwards: system_inspector --quick, and
# check the archive has no higher-tier vector_* kernel symbols. Since v3.0.0 the
# cap covers libstats' arithmetic kernels only; exp/log/erf/cos/sin and the
# special functions are corvus kernels on corvus's own dispatch.
cmake -B build-avx-cap -DCMAKE_BUILD_TYPE=Release -DLIBSTATS_MAX_SIMD_TIER=AVX

# Experiments only: drop the x86-64 branch padding and loop alignment ("Code layout").
# Every row cost and dispatch threshold assumes them.
cmake -B build-layout-off -DCMAKE_BUILD_TYPE=Release -DLIBSTATS_STABLE_CODE_LAYOUT=OFF
```

Environment, read at run time by `tests/test_concurrency_stress.cpp`:
`LIBSTATS_STRESS_SCALE` (default 1) multiplies the stress test's rounds and
loop time; CI lowers it under ThreadSanitizer.

Environment, read once per process by the library:
`LIBSTATS_THREAD_COUNT` (an integer from 1 to 1024) replaces the thread
pool's detected size (`ThreadPool::getOptimalThreadCount()`: the logical CPUs
since v3.0.0, 4 when the count cannot be read). It exists for
the v3.0.0 thread-count measurements, not as a tuning interface.

## Target layout

The build uses object libraries to preserve layering and improve incremental builds:

1. `libstats_foundation_obj`
2. `libstats_core_utilities_obj`
3. `libstats_platform_obj`
4. `libstats_infrastructure_obj`
5. `libstats_framework_obj`
6. `libstats_distributions_obj`
7. `libstats_simd_obj`

Final targets:

- `libstats_static`
- `libstats_shared`
- `libstats_headers`
- `libstats_simd_interface`

Aliases:

- `libstats::static`
- `libstats::shared`
- `libstats::headers`
- `libstats::simd`

## Include layout

The source tree mirrors the install tree directly: headers live under
`include/libstats/`, so `#include "libstats/core/foo.h"` resolves identically
in the build tree and after `cmake --install` — no shim, symlink, or copy
step is involved (#83 removed the earlier include-shim machinery).

The build tree carries the same dual include contract as the installed
package: `<src>/include` (for `#include "libstats/core/foo.h"`),
`<src>/include/libstats` (for the bare `#include "libstats.h"`), and
`<build>/generated` (for the configure-time-generated `libstats_version.h`).
A second generated header, `libstats_config.h` (template
`cmake/libstats_config.h.in`), is the place for configure-time facts that
public headers branch on, installed beside the hand-written headers so every
consumer sees the same values. v3.0.0 has one: `LIBSTATS_HAS_TBB`, defined
when the build found TBB and links it. `platform/parallel_execution.h` reads
it to choose its backend on libstdc++, whose `std::execution` policies run in
parallel only on TBB (#179). The earlier fact, `LIBSTATS_HAS_CXX17_BESSEL`,
went with the Bessel tiers.

## SIMD detection

SIMD detection lives in `cmake/SIMDDetection.cmake`.

The detector identifies available compile-time backends and adds source files for:

- fallback scalar dispatch
- SSE2
- AVX
- AVX2+FMA
- AVX-512
- NEON

Per-source SIMD flags use `COMPILE_OPTIONS`, not the deprecated `COMPILE_FLAGS` property.

Runtime dispatch still checks CPU capabilities before selecting SIMD paths.

Only the kernel files (`src/simd_*.cpp`) are compiled above the x86-64
baseline, so a binary runs on any x86-64 CPU. `test_portable_objects` checks
the objects. A compiler that targets more by default overrides this: GCC on an
`amd64v3` Ubuntu builds everything for x86-64-v3. Configure says so and leaves the
test out; add `-march=x86-64` to `CMAKE_CXX_FLAGS` for a portable binary there. On Windows, `LIBSTATS_PORTABLE=OFF` gives MSVC and clang-cl a
global `/arch:` flag from the detected (and `LIBSTATS_MAX_SIMD_TIER`-capped)
tier: `/arch:AVX512`, `/arch:AVX2` or `/arch:AVX`, none for SSE2. Before
v3.0.0 that was the default, and a build tree configured then keeps it in its
cache. clang-cl takes cl.exe's `/arch:` flags rather than
`-m` flags because they differ: `/arch:AVX2` includes FMA (with F16C,
BMI1/2, LZCNT and MOVBE) and `/arch:AVX512` adds AVX-512 CD, BW, DQ and VL,
while clang-cl's `-mavx2` lacks FMA and `-mavx512f` is AVX-512 F alone.
Per-file kernel flags come from `cmake/SIMDApplication.cmake`.

## Floating-point contraction

Every libstats target, tests, tools and examples included, compiles with
contraction off (`-ffp-contract=off`; `/clang:-ffp-contract=off` under
clang-cl; cl.exe does not contract by default). `CMakeLists.txt` sets it at
directory scope after corvus, which sets its own, and it follows
`CMAKE_CXX_FLAGS`, so it wins over a parent project's flag. Fused
multiply-adds therefore appear only where the source spells them. Before
v3.0.0 only Gamma, InverseGamma and `portable_fma.cpp` had it: elsewhere the
compiler decided (GCC `fast`, AppleClang and clang-cl `on`), and results
depended on it.

The rule began with Gamma's rate-product correction, which carries the
rounding of fl(βx) as an exact fma residual; a contracted `β·x − α` counted it
twice on AArch64 (CI on 08d48aa). The rule is in `AGENTS.md`, "FP-contraction
rule"; CI's `fma-contraction` leg passes `-mfma -ffp-contract=on` as a parent
project would and checks that the correctness suite still passes
(`docs/CI_CD_GUIDE.md`).

A program that uses libstats compiles the headers' inline functions with its
own flags, which this setting does not reach.

The three compensated sequences in `src/simd_neon.cpp` are safe under
contraction (#84, audited 2026-08-16): every fusion is an explicit
`vfmaq_f64`/`vfmsq_f64`, and the one remaining multiply-then-add is exact
by construction.

## Code layout

On x86-64, libstats' seven object libraries compile with branches padded off
32-byte boundaries and loops aligned to 64 bytes (`cmake/CodeLayout.cmake`):
`-mbranches-within-32B-boundaries -falign-loops=64` under Clang and
AppleClang, the same through `/clang:` under clang-cl,
`-Wa,-mbranches-within-32B-boundaries -falign-loops=64` under GCC, and
`/QIntel-jcc-erratum` under cl.exe, which has no loop-alignment option. A
multi-architecture macOS build gets none.

Without them, on Skylake-family Intel CPUs (the JCC erratum), a kernel's cost
depends on where the linker places libstats in each program: on K, Cauchy
PDF took 1.30× as many cycles at some link offsets as at others. With them it
moved 0.6% at most (`docs/bench-evidence/2026-12-17-kabylake-avx-sse-state/`).
corvus and Highway are not built with them: corvus's CDF paths showed no
offset effect, its cheap span kernels are untested (OldCrow/corvus#127), and
Highway is prebuilt.

A compiler can accept an option and ignore it: clang 23 and AppleClang 21 do so
with the branch padding when they target macOS. So configure compiles
`cmake/CodeLayoutProbe.cpp` with and without each option and warns if the
object is the same. Take no timing record on a Skylake-family CPU from a build
that printed this warning.

`test_code_layout` (label `timing`; x86-64 or AArch64, GCC or Clang, static
library) links one probe at four offsets and fails if any of seven cheap
kernels differs by more than 8% between them. With the options off it failed
every run on K (Cauchy PDF 1.30×); with them on the largest difference was
1.03×. On AArch64, where no options are applied, it checks that none are
needed.

## Threading detection

Threading detection lives in `cmake/Threading.cmake` (`detect_threading_systems()` plus `detect_tbb_unified()`) and sets cache variables for:

- OpenMP
- POSIX threads
- Grand Central Dispatch
- Windows Thread Pool API
- Win32 threads
- TBB

macOS prefers Grand Central Dispatch unless `LIBSTATS_FORCE_TBB=ON` is set.

Batch `PARALLEL` runs on the library's own `std::thread` pool on every
platform. The detected backends serve the `safe_*` wrappers
in `parallel_execution.h`, which pick one at compile time, the same in every
translation unit (#179): `std::execution` where its policies run in parallel
(on libstdc++ only when the build links TBB), else GCD (macOS), else pthreads.
Only `safe_for_each` and `safe_transform` call the pthreads implementations.
The Windows Thread Pool and OpenMP implementations in that header are
unreachable: nothing selects them, and `_OPENMP` in particular must not, being
a per-file compiler flag (#319 has the plan).

## macOS deployment target

The build checks `CMAKE_OSX_DEPLOYMENT_TARGET` against both floors but does not force it:

- If `-DCMAKE_OSX_DEPLOYMENT_TARGET=<version>` is passed and `<version>` is below 13.0, configuration fails with a fatal error. From 13.0 up to 15.0 it warns that the target is unsupported.
- If it is not set, the compiler default is used and configuration prints the supported floor. This avoids the "object file was built for newer macOS version than being linked" linker warnings that occur when the forced target mismatches the system or dependency libraries (e.g. GTest via vcpkg/Homebrew).

To pin explicitly:

```bash
cmake -B build -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0
```

## macOS shared library signing

The shared library target is ad-hoc signed when `codesign` is available. This satisfies macOS Library Validation for locally built libraries.

## Tests

Correctness tests:

```bash
ctest --test-dir build --output-on-failure -LE "timing|benchmark"
```

Timing tests:

```bash
ctest --test-dir build --output-on-failure -j1 -L timing
```

## Tools

Built tools live in `build/tools/` and tests in `build/tests/`, never in
`bin/`. The Windows Visual Studio generator adds a per-config subdirectory
(`build\tools\Release\`).

```bash
./build/tools/system_inspector --quick
./build/tools/simd_verification
./build/tools/strategy_profile
```

## Troubleshooting

### Header not found

For direct ad hoc compilation outside CMake, add both source include roots
and the configured build tree's generated directory, which holds
`libstats_version.h` (see "Include layout"):

```bash
-I./include -I./include/libstats -I<build>/generated
```

### SIMD source does not compile

Run configuration with verbose output:

```bash
cmake -B build -DLIBSTATS_VERBOSE_BUILD=ON
```

Check the SIMD detection summary.

### Timing tests fail under load

Run only correctness tests for normal validation. Timing tests should run serially on an idle machine. They fail under CPU contention because parallel strategies show less speedup on a loaded machine: a measurement problem, not a correctness one.

### Windows SDK reserved identifiers in tests

Several identifiers are reserved by Windows SDK headers and must not be used as variable or function names in test or source files:

| Name | Source | Expands to |
|---|---|---|
| `near` | `windef.h` | empty macro |
| `far` | `windef.h` | empty macro |
| `small` | `rpcndr.h` | `typedef char small` |
| `interface` | `objbase.h` | `struct` |

Using these as identifiers causes parse errors on MSVC even though the code compiles cleanly on macOS/Linux. Use unambiguous alternatives (e.g. `tiny` instead of `small`, `within_tol` instead of `near`).

## Where the build logic lives

The build follows the fleet's
[CMake House Style](https://github.com/OldCrow/standards/blob/main/CMAKE-HOUSE-STYLE.md).
Target-first scoping, `LIBSTATS_`-prefixed options, and warnings PRIVATE and
`PROJECT_IS_TOP_LEVEL`-gated landed in Phase 3B. The install contract
conforms: GNUInstallDirs, the `libstats-targets` export (namespace
`libstats::`), kebab-case `libstats-config.cmake`, `SameMajorVersion`. The
deviations are the grandfathered `Dev`/`Strict` build types ("Build types")
and the `release` preset directory ("Presets").

Threading detection, compiler-flag/warning-set logic and the x86-64 code-layout
options live in `cmake/Threading.cmake`, `cmake/CompilerFlags.cmake` and
`cmake/CodeLayout.cmake`; tests and tools are registered from their own
`tests/CMakeLists.txt` and `tools/CMakeLists.txt` via `add_subdirectory`.
Warnings are applied PRIVATE per-target through `libstats_apply_warnings(target)`
(defined in `cmake/CompilerFlags.cmake`), called on every object library,
the final static/shared libs, tests, and tools — GTest is exempt (fetched
sources never receive our warning flags). Optimization/debug-info flags
for the custom `Dev`/`Strict` build types come from `CMAKE_CXX_FLAGS_DEV`/
`CMAKE_CXX_FLAGS_STRICT`, set with the guarded-FORCE idiom
(`if(NOT var) set(... FORCE)`). A plain unguarded `set(... CACHE STRING)` is
a silent no-op here: CMake auto-creates these per-config cache entries,
empty, for any custom `CMAKE_BUILD_TYPE` at `project()`, before this file is
included.

## The #97 config-header incident

Rule: a configure-time fact a public header branches on goes in the generated
`libstats_config.h`, never in `target_compile_definitions` (`AGENTS.md`, CMake
House Style §7). Breaking it caused #97:

  libstats #97 was the rule's second incident: `$<LINK_ONLY:>` stripped the
  macro from the installed export, so every consumer compiled Tier 2 Bessel
  and an ODR violation against the library's own TUs.

v3.0.0 retired the Bessel tiers and, for a while, the generated
`libstats_config.h` with them; #179 brought the header back for
`LIBSTATS_HAS_TBB`.
