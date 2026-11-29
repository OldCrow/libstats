# AGENTS.md

Project-scoped guidance for AI agents and contributors. This file is loaded on
every turn of every session in this repo, so it carries orientation and routing
only. Depth lives in `docs/` and in skills — see the reading map below.

<!-- Path-scoped rules (.claude/rules/*.md with a paths: filter) were tried here
     on 2026-09-07 and removed the same day. They do work, but only when a file
     is opened with the Read tool: reading the same file with Bash `cat` fires
     nothing, and auto mode steers file access toward Bash. So whether such a
     rule is in context depends on which tool the agent happened to reach for.
     Conventions that must not be missed therefore live in this file. Patterns,
     if you ever do use them, must be repo-relative -- an absolute path matches
     nothing. -->

## Project Overview

libstats is a **design and teaching library**: a demonstration of how to build
statistical software correctly in modern C++20, with genuine SIMD and parallel
performance. One dependency: [corvus](https://github.com/OldCrow/corvus)
(special and elementary functions, MIT), with Google Highway (Apache-2.0)
beneath it — found or fetched at configure time, pinned to a release
(`cmake/FindOrFetchCorvus.cmake`).

**Current status**: v2.5.1 (patch over v2.5.0; no API change) — 27 distributions across 7 families, API additive over
v2.1.0. v1.5.3 is the final v1.x release; v2.0.0
introduced breaking changes, and `MIGRATION_GUIDE.md` has the old→new call
mapping.

Commit-level history is in `CHANGELOG.md` (git-cliff). Per-version validation
matrices and SIMD speedup benchmarks are in `docs/VALIDATION_HISTORY.md`. This
file covers current-state guidance only.

## Session Start

Follow the standard architecture check:
<https://github.com/OldCrow/standards/blob/main/SESSION-START.md>.

Then, because the active SIMD tier changes fundamentally between machines and
code paths, thresholds and test results all depend on it:

- Run `./build/tools/system_inspector --quick` (Windows: `.\build\tools\Release\system_inspector.exe`
  under the Visual Studio generator, `.\build-clangcl\tools\system_inspector.exe` under Ninja/clang-cl)
  to confirm the active SIMD capabilities before interpreting any performance or test result.
- If the machine changed since the last session, say so explicitly, and
  reconfigure — the build directory may not be current for this architecture.
- Benchmark results are **not** comparable across architectures, and dispatch
  thresholds in `include/libstats/core/dispatch_thresholds.h` are
  architecture-specific.

The tier-to-CPU mapping is in `docs/SIMD_OPTIMIZATION_REFERENCE.md`. Which
`simd_*.cpp` files compile per tier, and how `LIBSTATS_MAX_SIMD_TIER` caps them,
is in `cmake/SIMDDetection.cmake` (`apply_simd_tier_cap`).

## Build Commands

```bash
cmake --preset dev                 # default Dev build -> build/
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Other presets: `release` (build-release/), `debug`, `rel-with-debug` (preferred
for profiling), `strict` (warnings as errors, cross-compiler compatibility).
Manual alternative: `cmake -B <dir> -DCMAKE_BUILD_TYPE=<Dev|Release|Debug|RelWithDebInfo|Strict>`.
`install` needs a system corvus (and so a system Highway); a fetched corvus
disables it — `docs/BUILD_SYSTEM_GUIDE.md`, "Dependencies".

Build options (`LIBSTATS_VERBOSE_BUILD`, `LIBSTATS_FORCE_TBB`,
`LIBSTATS_BUILD_TOOLS`, `LIBSTATS_BUILD_TESTS`), build-system features, the
build directory map, and the header tooling are documented in
`docs/BUILD_SYSTEM_GUIDE.md` and `docs/HEADER_TOOLS_GUIDE.md`.

Windows has two builds: clang-cl (Ninja) is the performance build, cl.exe
(Visual Studio x64 Release) the correctness build; both take `/arch:AVX`,
`/arch:AVX2` or `/arch:AVX512` from the detected tier — see Platform-Specific Notes.

### CMake standard

Full rules: [CMake House Style](https://github.com/OldCrow/standards/blob/main/CMAKE-HOUSE-STYLE.md)
in the fleet standards repo; this section is self-sufficient for this repo. libstats deviations:
- Target-first scoping, `LIBSTATS_`-prefixed options, warnings PRIVATE and
  `PROJECT_IS_TOP_LEVEL`-gated: landed (Phase 3B). Where the threading and
  compiler-flag logic lives, and how warnings are applied per target:
  `docs/BUILD_SYSTEM_GUIDE.md`. Optimization/debug-info flags for the custom
  `Dev`/`Strict` build types use the guarded-FORCE idiom
  (`if(NOT var) set(... FORCE)`) — a plain unguarded `set(... CACHE STRING)`
  is a silent no-op here, because CMake auto-creates these per-config cache
  entries empty for any custom `CMAKE_BUILD_TYPE` at `project()`, before this
  file is ever included.
- **Grandfathered custom build types**: `Dev` (default) and `Strict`
  (the `-Werror` vehicle) — kept per house-style exception; not to be
  copied into other repos.
- **A configure-time fact that a public header branches on goes in the
  generated `libstats_config.h`, never in `target_compile_definitions`.**
  The template is `cmake/libstats_config.h.in`, installed beside the hand-written
  headers by the same mechanism as `libstats_version.h`. v3.0.0 has one such fact:
  `LIBSTATS_HAS_TBB`, read by `platform/parallel_execution.h` (#179). Fleet rule:
  [CMake House Style §7](https://github.com/OldCrow/standards/blob/main/CMAKE-HOUSE-STYLE.md#7-install-contract-libhmm-libstats-corvus).
  The #97 export incident that prompted it: `docs/BUILD_SYSTEM_GUIDE.md`.
- Install contract conforms: GNUInstallDirs, `libstats-targets` export
  (namespace `libstats::`), kebab `libstats-config.cmake`, `SameMajorVersion`.
- Presets (`CMakePresets.json`, schema 6, min CMake 3.25): `dev` → `build/`
  (default workflow), `release` → `build-release/`, `debug` →
  `build-debug/`, `rel-with-debug` → `build-relwithdebinfo/`, `strict` →
  `build-strict/`. **Deviation from the shared vocabulary**: `release` maps
  to `build-release/` rather than `build/`, because `build/` is already
  claimed by the default `dev` workflow here — grandfathered alongside the
  `Dev` build type. Windows extras: `windows-clang-cl` → `build-clangcl/`
  and `windows-clang-cl-strict` → `build-clangcl-strict/`, which pin Ninja
  and clang-cl (the house style's one exception to "no `generator` field").

## Platform-Specific Notes

| Machine | OS | CPU | SIMD | Role |
|---|---|---|---|---|
| MacBook Pro 14,1 (2017) | macOS Ventura | Intel Kaby Lake | SSE2+AVX+AVX2+FMA | AVX2/FMA validation |
| Mac Mini M1 | macOS 27 Golden Gate | Apple Silicon M1 | NEON only | ARM/NEON path validation |
| Asus TUF A16 (2025) | Windows 11 Pro | Ryzen 7 7445 (Zen 4) | +**AVX-512** | Windows (clang-cl performance, MSVC correctness), only AVX-512 machine |
| MacBook Pro 9,1 (2012) | Linux Mint 22.3 | Intel Ivy Bridge (i7-3820QM) | SSE2+AVX, no AVX2, no FMA | Linux (GCC, Clang, glibc), only machine that selects the AVX tier natively. In the fleet under macOS Catalina through v1.5.x; back under Linux since 2026-11 |

macOS requires Ventura 13+. On the Zen 4 box a locked screen puts running
processes under Windows power throttling, which reads like a dispatch-threshold
anomaly, and once the display turns off enters Modern Standby, which can
suspend them. Opt measured processes out and hold the display on for the run
(`scripts/windows_quiet_run.ps1`) — see `docs/VALIDATION_HISTORY.md`,
"Zen 4 timing: power throttling".

### Windows Session Setup

Toolchain activation, one-time setup, and the Smart App Control/Defender notes:
[Windows Toolchain](https://github.com/OldCrow/standards/blob/main/WINDOWS-TOOLCHAIN.md).
libstats-specific steps after activating the toolchain:

```powershell
ctest --test-dir build -C Release -LE "timing|benchmark" --output-on-failure
```

Tools link `libstats_static`; the dynamic tests copy `stats.dll` beside
themselves at build time. After any clean rebuild, spot-check
`build\tests\Release\test_gaussian_basic_dynamic.exe` and
`build\tests\Release\test_exponential_basic_dynamic.exe` with
`dumpbin /imports <exe> | Select-String vcruntime` for a stale Debug CRT
(`VCRUNTIME140D.dll` instead of `VCRUNTIME140.dll`).

## Architecture

Strict **layered dependency architecture**, 6 levels: Foundation (constants,
platform detection) → Core Utilities (math, safety, validation) + Platform
(SIMD, threading) → Advanced Infrastructure (caching, performance framework) →
Distribution Framework (base classes, interfaces) → Concrete Distributions →
Complete Library Interface (`libstats.h`).

One batch API: the span overloads, with an optional `detail::PerformanceHint`
(`AUTO` by default; `FORCE_SCALAR`, `FORCE_VECTORIZED`, `FORCE_PARALLEL`,
`MINIMIZE_LATENCY`, `MAXIMIZE_THROUGHPUT`). No hint forces `WORK_STEALING`;
`AUTO` and `MAXIMIZE_THROUGHPUT` reach it only on hyper-threaded macOS. Thread safety
rests on one `shared_mutex` per distribution; scalar and batch paths read one
parameter snapshot (`withCacheSnapshot`/`readConsistent`).

Header layout, include styles, namespace hygiene, and the per-distribution and
analysis header maps are in `docs/HEADER_ARCHITECTURE_GUIDE.md`. The
distribution roster lives in the code and in that guide, not here.

## Coding Conventions

### Code Standards
- **C++20 Required**: Modern features (concepts, spans, execution policies)
- **Header Guards**: Use `#pragma once` (codebase convention)
- **Naming**: CamelCase classes, snake_case functions/variables
- **Memory Management**: Smart pointers, RAII, no raw pointers
- **Error Handling**: Dual API (Result<T> for factories, exceptions for setters)
- **Hooks**: `.pre-commit-config.yaml` runs clang-format (`.clang-format`),
  gersemi (`.gersemirc`), whitespace and LF line-ending fixers, shellcheck,
  detect-secrets and two project checks that both fail a commit
  (`scripts/check_pragma_once.py`, `scripts/check_no_debug.py`: leftover
  debug markers, and `std::cout` in library code outside a DEBUG-gated
  block). clang-format owns include order. Enable locally with `python -m pre_commit install`. The `precommit` CI job runs the
  same config on all files and is the gate. Text is LF (`.gitattributes`).

### Performance Considerations
- Always rebuild after source changes before running tests
- Use `initialize_performance_systems()` for optimal batch performance
- SIMD kernels impose no alignment requirement on caller data: every load/store of a caller buffer is unaligned (`loadu`/`storeu`); aligned ops are used only on internal `alignas` locals
- Parallel execution pays off only above the per-row thresholds in `dispatch_thresholds.h`; only one entry (`kNeon` Uniform PDF) is `NEVER`

### Platform-Specific Conventions
- **macOS**: System AppleClang is the default and only supported v2.x compiler path (Ventura 13+).
- **Build artifacts**: Always in `build/tools/` and `build/tests/`, never `bin/`;
  the Windows Visual Studio generator adds a per-config subdirectory (`build\tools\Release\`)
- **Threading**: batch PARALLEL and WORK_STEALING run on the library's own
  `std::thread` pools on every platform. The `safe_*` wrappers in
  `parallel_execution.h` pick a backend at compile time, the same one in every
  translation unit (#179): `std::execution` where its policies run in parallel
  (on libstdc++ only when the build links TBB), else GCD (macOS), else
  pthreads. Only `safe_for_each` and `safe_transform` call the pthreads
  implementations. The Windows Thread Pool and OpenMP implementations in that
  header are unreachable: nothing selects them, and `_OPENMP` in particular must
  not, being a per-file compiler flag (#319 has the plan)

## Batch API contracts

These three are deliberately kept in this file rather than a doc: violating any
produces silently wrong results or a deadlock, not a build error.

- **Input and output spans must not overlap.** Several batch kernels re-read
  `values` after writing `results` (Gaussian CDF tail fixups, von Mises
  PDF/LogPDF NaN and ±inf fixups, Gamma PDF, LogNormal LogPDF, InverseGamma
  and Cauchy LogPDF fixups — #112), so an in-place call returns wrong values
  silently. This is a documented contract, not an implementation guarantee: the
  debug-mode `LIBSTATS_ASSERT_NO_OVERLAP` beside the size check in
  `detail::DispatchUtils::autoDispatch` compiles away under
  `NDEBUG`, so Release builds do not detect aliasing. Span sizes must match;
  every overload throws otherwise.
- **Exception behaviour differs by strategy.** `ParallelUtils::parallelFor`,
  `parallelReduce` and `parallelStatOperation` wait for all chunks, then
  rethrow the first exception in chunk order (#118, #127).
  `WorkStealingPool::parallelFor` deliberately swallows, because its completion
  latch must be decremented on every path or the caller deadlocks. So
  `Strategy::WORK_STEALING` loses what `Strategy::PARALLEL` reports.
  The `safe_*` wrappers in `parallel_execution.h` are a third case: a callable
  passed to one must not throw. Under `std::execution` and GCD an exception
  ends the program; under pthreads, and for a range below the parallel
  threshold, it reaches the caller (#179).
- **One parameter state per batch holds for every strategy but SCALAR.**
  The VECTORIZED, PARALLEL and WORK_STEALING lambdas take one snapshot;
  `executeStrategy`'s SCALAR case calls the locking scalar method per
  element, so under a concurrent setter a SCALAR batch (forced, or AUTO's
  choice for small counts) can mix states. Decided per-element for v2.x;
  one state under every strategy is a v3 design input.

Dispatch thresholds are per-(architecture, distribution, operation) in
`dispatch_thresholds.h`, derived from the profiling data in
`data/profiles/dispatcher/`.
`scripts/derive_threshold_rows.py` derives the rows from a three-run bundle,
on top of `scripts/analyze_crossovers.py` (the sustained-crossover rule; not
`threshold_validator`); recipe in `data/profiles/dispatcher/README.md`.

## SIMD kernel conventions

- **A SIMD kernel must never re-read its input array after the corresponding
  store.** Decide every edge fixup from already-loaded registers. This binds
  the `VectorOps` kernel layer, where in-place calls are legal
  (`LogSpaceOps::logSumExpArrayFallback` calls `vector_exp` with
  `a == result`); the distribution batch span overloads are the opposite case
  and promise no in-place safety at all (#112). In-place legality is a
  `VectorOps` property; it stops at that layer.
- **Accuracy claims hold only for tiers validated on native silicon.**
  `LIBSTATS_MAX_SIMD_TIER` (cmake/SIMDDetection.cmake) caps the highest
  compiled x86 tier so lower tiers can run natively on capable hardware; the
  first-ever native SSE2 run is what exposed #74, invisible under Rosetta for
  years.
- **Gather-vs-polynomial transcendentals are settled** (#33,
  `docs/SIMD_BENCHMARK_RESULTS.md`): x86 hardware gather is too expensive to
  beat a polynomial; NEON is the opposite, where a table lookup is nearly
  free. Table kernels are a NEON technique here, not an x86 one.
- **The quadrant-reduction trig kernel is duplicated per tier on purpose**
  (#108, decided 2026-11-21): once per x86 file, and inline in the two NEON
  lambdas. Within a file cos and sin share; across tiers the copies differ
  only in intrinsic types. Sharing them would touch four validated tiers at
  once and need every per-tier gate rerun, for no change in behaviour.
  `simd_neon.cpp` states the same preference at `vector_sin_neon`: the body is
  "duplicated here rather than shared so the validated cos kernel above stays
  byte-for-byte untouched". The per-tier `exp`/`log` coefficient sets are
  kept the same way (#221). A change to one copy must be made to all.

### FP-contraction rule

**A new error-free transform (Kahan/Neumaier, TwoSum/Fast2Sum, `fma(a,b,-a*b)`
residuals) must spell every intended fusion explicitly, or scope
`-ffp-contract=off` to that file.** Only `src/gamma.cpp` and
`src/inverse_gamma.cpp` set it (CMakeLists.txt: their rate-product residuals
need fl(βx) to stay rounded; a contracted `β·x − α` double-counted it on
AArch64, CI on 08d48aa). Every other TU takes its compiler default (GCC
`fast`, AppleClang and clang-cl `on`, MSVC off; clang-cl's FMAs are visible in
its Beta and Gamma batch code, 2026-10-05); an unspelled contraction silently
breaks the exactness the transform's proof assumes. CI's `fma-contraction`
leg (clang-17, `-mfma -ffp-contract=on`) runs the correctness suite under
contraction on Linux. The three compensated sequences in
`src/simd_neon.cpp` are safe today (#84, audited 2026-08-16) because every
fusion is an explicit `vfmaq_f64`/`vfmsq_f64` and the one remaining
multiply-then-add is exact by construction.

### Overflow-guard rule

**Test an overflow guard's operand, not the overflowed result, when the
fallback reuses that operand.** Write `x < DBL_MAX / c ? log(c * x) : log(c) + log(x)`,
never `p = c * x; isfinite(p) ? log(p) : log(c) + log(x)`. GCC 14 and 16 (-O1
and up, no fast-math) take an overflowed `c * x`, with `c` a compile-time
constant, to mean `x = ±inf` (and `1 / x` to mean `x = 0`), and fold the
fallback's `log(x)` to `+inf`: von Mises at κ > 2.9e307 and InverseGamma past
the reciprocal range read `+inf` on CI's gcc-14 leg only.
The comparison is strict because `fl(DBL_MAX / c)` may round up. A guard whose
fallback returns a constant is unaffected, and a GCC-against-AppleClang probe
of every other product, quotient and sum guard (about 650k results) found no
other case.

## Testing

```bash
ctest --test-dir build -LE "timing|benchmark"   # correctness, parallel-safe
ctest --test-dir build -j1 -L timing            # timing, on a quiet machine
./build/tools/simd_verification                 # SIMD correctness + performance
./build/tools/strategy_profile                  # forced strategies, threshold tuning
./build/tools/system_inspector --performance    # capability analysis
```

Test categories, labels, and the coverage breakdown are in
`docs/test_architecture.md`. Timing tests fail under CPU contention because
parallel strategies show less speedup on a loaded machine — a measurement
problem, not a correctness one.

**A timing taken in a window shorter than about 100 ms after a change of
threading mode is not a result.** While a parallel section runs, the calling
thread sleeps and its core's clock drops; the serial work that follows runs at
2.1–2.8 GHz instead of 3.5 on the Ivy Bridge machine (Linux `schedutil`) and
takes 50–100 ms to recover. A new process starts cold the same way. The
effect follows the measurement order, so repeating the run reproduces it:
on 2026-11-21 it read as AUTO 1.7× slower than either forced strategy
(InverseGamma PDF), a 1.44× lognormal regression and a 0.72× kernel gain, none
of them real. Before trusting an odd ratio, time the cell again after 0.15 s or
more of the same work. `strategy_profile` and the `tools/bench` programs that
time cells (`distributions_bench`, `elementary_bench`, `table_ab_bench`) do
this per cell through `tools/bench/sustained_timing.h` (#320); the Zen 4 boost
step-down and power throttling (`docs/VALIDATION_HISTORY.md`) are the same class.

**A new regression guard must be shown to fail against the unfixed state, on the
platform it targets, before it is trusted.** Two ways a guard can be
structurally unable to fail, both seen on #97 (the Bessel tier and its guard
were retired in v3.0.0; the lesson stands):

- **It passes on either side of the bug.** Asserting "Tier 2 is accurate to
  1.6e-7" also passes on a Tier 1 build, so it would never notice a regression.
  Make the assertion two-sided: decide the expected state independently — there,
  from `__cpp_lib_math_special_functions` — and require the library to agree.
- **It never runs.** That guard was first appended to a `timing`-labelled
  binary, and CI's correctness run is `-LE "timing|benchmark"`, so it executed on
  no runner. Green CI meant only that it compiled.

Neither is caught by reading the test; both are caught by running it against the
broken build once. Platform matters too — the defect it guarded (libstdc++
throwing `std::domain_error` from `std::cyl_bessel_i` through a `noexcept` frame)
does not reproduce on MSVC at all. Fleet-wide CI workflow rules — runner budget,
bounded parallelism, ISA hazards on hosted runners, action pinning — are in
[CI House Style](https://github.com/OldCrow/standards/blob/main/CI-HOUSE-STYLE.md)
and `docs/CI_CD_GUIDE.md`.

## Reading map — load on demand, not preemptively

- Header layout, include styles, namespace hygiene → `docs/HEADER_ARCHITECTURE_GUIDE.md`
- Orienting on where a change belongs → `docs/architecture-layers.svg` (band
  diagram, VISUAL REFERENCE ONLY: restates the Architecture section and adds
  no constraint; update it when a header directory is added, removed, or
  changes layer). Process detail: `docs/UML/` (four diagrams, `STYLE.md`).
- Build options, build types, build-system internals → `docs/BUILD_SYSTEM_GUIDE.md`,
  `docs/HEADER_TOOLS_GUIDE.md`
- SIMD tiers, kernel design, threshold miscalibration → `docs/SIMD_OPTIMIZATION_REFERENCE.md`
- Batch/parallel usage and supported operations → `docs/PARALLEL_BATCH_PROCESSING_GUIDE.md`
- Test categories, labels, strategy → `docs/test_architecture.md`
- CI workflows and baseline → `docs/CI_CD_GUIDE.md`
- Accuracy characterization, per-version validation → `docs/ACCURACY_CHARACTERIZATION.md`,
  `docs/VALIDATION_HISTORY.md`
- Adding a distribution → the `add-distribution` skill (invoke it; do not
  reconstruct the checklist from memory)
- What each repo document is for, and how they cross-reference →
  [DOC-CONVENTIONS.md](https://github.com/OldCrow/standards/blob/main/DOC-CONVENTIONS.md)
- Session state, decisions, open questions → `PLAN.md`

<!-- Maintainer note: HTML comments are stripped before this file enters context,
     so they cost no tokens. Use them for provenance and reminders to humans.
     This file was restructured 2026-09-07 from 592 lines; the durable/on-demand
     split is recorded in the dotfiles repo STATUS.md. Keep it under ~150 lines:
     anything that only matters for one part of the tree belongs in
     .claude/rules/ with a paths: filter, and any multi-step procedure belongs
     in a skill. -->

## Deferred Items

- `vector_floor` + `vector_blend` primitives across all SIMD backends, to enable
  branchless Discrete CDF and Uniform PDF/LogPDF; low priority given existing
  batch-path speedups (Discrete 8–15x, Uniform 39–54x) from amortization
- SVE (AArch64 beyond NEON) — no hardware in the ecosystem
- SSE4.1 tier — SSE2 magic-number workaround adequate; not worth a dedicated tier

## Open Items

See `PLAN.md` for current status, in-progress work, and open questions.
