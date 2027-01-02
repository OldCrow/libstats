# AGENTS.md

Project-scoped guidance for AI agents and contributors. This file is loaded on
every turn of every session in this repo, so it carries orientation and routing
only. Depth lives in `docs/` and in skills — see the reading map below.

## Project Overview

libstats is a **design and teaching library**: a demonstration of how to build
statistical software correctly in modern C++20, with genuine SIMD and parallel
performance. One dependency: [corvus](https://github.com/OldCrow/corvus)
(special and elementary functions, MIT), with Google Highway (Apache-2.0)
beneath it — found or fetched at configure time, pinned to a release
(`cmake/FindOrFetchCorvus.cmake`).

Release status: `README.md`; history: `CHANGELOG.md` (git-cliff); v1→v2 call
mapping: `MIGRATION_GUIDE.md`. This file covers current-state guidance only.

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
- Benchmark results are **not** comparable across architectures, and the costs
  and work figures in `include/libstats/core/dispatch_thresholds.h` are
  architecture-specific.

## Build Commands

```bash
cmake --preset dev                 # default Dev build -> build/
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Windows has two builds: clang-cl (Ninja) is the performance build, used for
every timing and threshold capture; cl.exe (Visual Studio) is the correctness build.

`install` needs a system corvus (and so a system Highway); a fetched corvus
disables it: `docs/BUILD_SYSTEM_GUIDE.md`, "Dependencies".

### CMake standard

Fleet rules: [CMake House Style](https://github.com/OldCrow/standards/blob/main/CMAKE-HOUSE-STYLE.md);
libstats deviations: `docs/BUILD_SYSTEM_GUIDE.md`, "Where the build logic lives".
- Set flags for the custom `Dev`/`Strict` build types with the guarded-FORCE
  idiom (`if(NOT var) set(... FORCE)`): a plain `set(... CACHE STRING)` is a
  silent no-op, because CMake creates those cache entries empty at `project()`.
- **A configure-time fact that a public header branches on goes in the
  generated `libstats_config.h`, never in `target_compile_definitions`**,
  because an export can drop the definition and leave consumers compiling a
  different branch than the library (#97: an ODR violation). Template
  `cmake/libstats_config.h.in`; incident: `docs/BUILD_SYSTEM_GUIDE.md`.
  It holds the SIMD tiers this build compiled, read by `platform/simd.h`.

## Platform-Specific Notes

The validation machines and their SIMD tiers: `docs/CI_CD_GUIDE.md`, "Release
validation practice"; Windows session setup: its "Windows notes". On the Zen 4
box a locked screen puts running processes under Windows power throttling,
which reads like a dispatch-threshold anomaly, and once the display turns off
enters Modern Standby, which can suspend them. Opt measured processes out and
hold the display on for the run (`scripts/windows_quiet_run.ps1`) — see
`docs/VALIDATION_HISTORY.md`, "Zen 4 timing: power throttling".

## Architecture

Strict **layered dependency architecture**, 6 levels: Foundation (constants,
platform detection) → Core Utilities (math, safety, validation) + Platform
(SIMD, threading) → Advanced Infrastructure (caching, performance framework) →
Distribution Framework (base classes, interfaces) → Concrete Distributions →
Complete Library Interface (`libstats.h`). One batch API: the span overloads
with an optional `stats::PerformanceHint`; the strategies are SCALAR,
VECTORIZED and PARALLEL (WORK_STEALING and its pool were removed in v3.0.0).
A PARALLEL batch is one job on the global pool (`ParallelUtils::parallelForSlices`):
the caller and the helpers it wakes claim pieces, and a per-row work floor
decides how many helpers. AUTO goes parallel when count × cost per element
reaches the tier's `kParallelWorkNs`. A new distribution row needs a cost in every tier's
table in `dispatch_thresholds.h`. Detail: `docs/PARALLEL_BATCH_PROCESSING_GUIDE.md`,
"How a PARALLEL batch runs".

## Batch API contracts

These three are deliberately kept in this file rather than a doc: violating any
produces silently wrong results or a deadlock, not a build error. Kernel lists,
the debug assert and issue history: `docs/PARALLEL_BATCH_PROCESSING_GUIDE.md`.

- **Input and output spans must not overlap.** Several batch kernels re-read
  `values` after writing `results`, so an in-place call returns wrong values
  silently, and the debug-mode overlap assert compiles away under `NDEBUG`.
  Span sizes must match; every overload throws otherwise.
- **Exception behaviour differs by strategy.** `ParallelUtils::parallelFor`
  waits for all chunks, then rethrows the first exception in chunk order.
  `parallelForSlices`, which runs every PARALLEL batch, lets the other pieces
  finish and rethrows the exception of the piece that starts lowest in the
  range.
- **One parameter state per batch holds for every strategy but SCALAR.**
  The VECTORIZED and PARALLEL lambdas take one snapshot;
  `executeStrategy`'s SCALAR case calls the locking scalar method per
  element, so under a concurrent setter a SCALAR batch (`FORCE_SCALAR`, or
  `MINIMIZE_LATENCY` for a few elements) can mix states. Decided per-element for v2.x;
  one state under every strategy is a v3 design input.

## SIMD kernel conventions

- **A SIMD kernel must never re-read its input array after the corresponding
  store.** Decide every edge fixup from already-loaded registers, because
  in-place calls are legal in the `VectorOps` kernel layer
  (`LogSpaceOps::logSumExpArrayFallback` calls `vector_exp` with
  `a == result`). That legality stops at `VectorOps`: the distribution batch
  span overloads promise no in-place safety.
- **A distribution's elementwise loop goes in `src/batch_kernels.inc`**, one
  source compiled for every tier; in the distribution's own file it is compiled
  for the baseline only. Rules (settle the support in the same pass, edge values
  as parameters, no −∞ into `exp`): `src/batch_kernels.h`.
- **Accuracy claims hold only for tiers validated on native silicon**:
  emulation hid #74 under Rosetta for years. `LIBSTATS_MAX_SIMD_TIER` lets a
  lower x86 tier run natively (`docs/SIMD_OPTIMIZATION_REFERENCE.md`, "Kernel
  design decisions").
- **The quadrant-reduction trig kernel is duplicated per tier on purpose**
  (#108, decided 2026-11-21), as are the per-tier `exp`/`log` coefficient
  sets (#221): sharing them would touch four validated tiers at once and need
  every per-tier gate rerun. A change to one copy must be made to all.

### FP-contraction rule

**Every libstats target compiles with `-ffp-contract=off`, so a fused
multiply-add exists only where the source spells one** (`std::fma`,
`detail::fma_portable`, an FMA intrinsic). Left to their defaults, GCC,
AppleClang and clang-cl fuse where they like: results then depend on the
compiler and target, and an error-free transform (TwoSum, Fast2Sum, an
`fma(a,b,-a*b)` residual) loses the exactness its proof assumes. Do not turn
it back on for a file; where a kernel needs the speed, spell the fusion.
History and the NEON audit: `docs/BUILD_SYSTEM_GUIDE.md`, "Floating-point
contraction".

### Overflow-guard rule

**Test an overflow guard's operand, not the overflowed result, when the
fallback reuses that operand.** Write `x < DBL_MAX / c ? log(c * x) : log(c) + log(x)`,
never `p = c * x; isfinite(p) ? log(p) : log(c) + log(x)`: GCC 14 and 16 take
an overflowed `c * x`, with `c` a compile-time constant, to mean `x = ±inf`
(and `1 / x` to mean `x = 0`), and fold the fallback's `log(x)` to `+inf`. The
comparison is strict because `fl(DBL_MAX / c)` may round up. Evidence and
scope: `docs/bench-evidence/2026-10-13-gcc-overflow-guard/README.md`.

### Cancellation rule

**Never subtract two nearly equal computed values where the difference is the
result.** corvus gives each function to the last digits, but the difference of
two of them keeps only the digits that do not cancel; corvus's `USER-GUIDE.md`
says the same of `log1p(t) - t`. Use the function of the other side, or a form
in which the large terms cancel on paper:

| Not | But |
|---|---|
| `1 - F(x)`, `log(1 - F(x))` | `getSurvival(x)`; `erfc`, `gamma_q`, `beta_q` |
| `exp(t) - 1`, `log(1 + t)`, `log1p(t) - t` | `expm1`, `log1p`, `corvus::log1pmx` |
| `1 - I1(k)/I0(k)` | `detail::bessel_i1_i0_complement` |
| `log(x) - digamma(x)`, `trigamma(x) - 1/x` | `detail::log_minus_digamma`, `trigamma_minus_inverse` |
| `digamma(b + a) - digamma(b)` | `detail::digamma_step` |
| `a + lgamma(a) + (1 - a) * digamma(a)` | `detail::unit_gamma_entropy` |
| `log(mean(x)) - mean(log(x))` | the mean of `-detail::log_ratio_deficit(x, mean)` |
| raw moments, `E[X^2] - E[X]^2` | sums of `(x - mean)^2`; a series where the parameter is large |

A solver has the same hazard in its equation, and an absolute tolerance on an
equation whose terms shrink with the parameter stops early: stop on the relative
step. A new moment, entropy or estimator gets rows in
`scripts/gen_cancellation_vectors.py` at ordinary and at extreme parameters.

## Testing

```bash
ctest --test-dir build -LE "timing|benchmark"   # correctness, parallel-safe
ctest --test-dir build -j1 -L timing            # timing, on a quiet machine
./build/tools/simd_verification                 # SIMD correctness, rough speedups
./build/tools/strategy_profile                  # forced strategies, threshold tuning
./build/tools/system_inspector --performance    # capabilities; its timings are a demonstration
```

**A timing run needs the machine to itself**: no builds, sweeps or other
sessions. Wait for a 1-minute load below 0.30 on the Linux box and below 2.0
on the Kaby Lake Mac; on the Zen 4 box, see Platform-Specific Notes. On the
Macs, run every library binary outside the Claude Code sandbox: it hides the
`hw.*cachesize` sysctls, so cache sizes read 0 and the cache-derived tuning
changes without any error. The sandbox also blocks the SSH agent, so a fetch
or push from inside it fails.

**In a validation run, a failure, a new warning or an unexpected oracle row
is a finding.** Stop and report it with evidence; a fix to library code
waits for the user's decision, because the other machines must then rerun.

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
time cells (`distributions_bench`, `elementary_bench`, `dispatch_model_bench`) do
this per cell through `tools/bench/sustained_timing.h` (#320); the Zen 4 boost
step-down and power throttling (`docs/VALIDATION_HISTORY.md`) are the same class.

**A new regression guard must be shown to fail against the unfixed state, on the
platform it targets, before it is trusted**, because a guard can pass on either
side of the bug or never run (a `timing` label keeps it out of CI's correctness
run), and reading the test catches neither. Detail: `docs/test_architecture.md`.

## Reading map — load on demand, not preemptively

- Header layout, include styles, namespace hygiene, distribution roster →
  `docs/HEADER_ARCHITECTURE_GUIDE.md`
- Thread safety, parameter snapshots, mutability → `docs/distribution_mutability.md`
- Orienting on where a change belongs → `docs/architecture-layers.svg` (band
  diagram, VISUAL REFERENCE ONLY: restates the Architecture section and adds
  no constraint; update it when a header directory is added, removed, or
  changes layer). Process detail: `docs/UML/` (four diagrams, `STYLE.md`).
- Presets, build options, build types, build-system internals → `docs/BUILD_SYSTEM_GUIDE.md`,
  `docs/HEADER_TOOLS_GUIDE.md`
- SIMD tiers, kernel design, threshold derivation and miscalibration, deferred
  SIMD work → `docs/SIMD_OPTIMIZATION_REFERENCE.md`
- Batch/parallel usage, hints, supported operations → `docs/PARALLEL_BATCH_PROCESSING_GUIDE.md`
- Test categories, labels, strategy → `docs/test_architecture.md`
- CI workflows, pre-commit hooks, Windows setup, validation machines →
  `docs/CI_CD_GUIDE.md`; fleet CI rules →
  [CI House Style](https://github.com/OldCrow/standards/blob/main/CI-HOUSE-STYLE.md)
- Timing anything, or changing a bench →
  [PERFORMANCE-MEASUREMENT.md](https://github.com/OldCrow/standards/blob/main/PERFORMANCE-MEASUREMENT.md);
  where libstats stands: `docs/PERFORMANCE_MEASUREMENT_AUDIT.md`
- Accuracy characterization, per-version validation → `docs/ACCURACY_CHARACTERIZATION.md`,
  `docs/VALIDATION_HISTORY.md`
- Adding a distribution → the `add-distribution` skill (invoke it; do not
  reconstruct the checklist from memory)
- Finding a numerical method here that belongs in corvus →
  [NUMERICAL-KERNEL-PROMOTION.md](https://github.com/OldCrow/standards/blob/main/NUMERICAL-KERNEL-PROMOTION.md)
- What each repo document is for, and how they cross-reference →
  [DOC-CONVENTIONS.md](https://github.com/OldCrow/standards/blob/main/DOC-CONVENTIONS.md)
- Session state, decisions, open questions → `PLAN.md`

<!-- Maintainer note: HTML comments are stripped before this file enters context.
     A line belongs here only if an agent cannot infer it from the code, build
     files or tools; missing it costs a silently wrong result, a deadlock, a
     wasted validation run or slow-to-notice damage; and it states its reason.
     Everything else has one home in docs/ (reached through the reading map) or
     PLAN.md. Restructured 2026-09-07 from 592 lines (dotfiles STATUS.md) and
     2026-12-04 from 366. -->

## Landing changes

- Documentation work that stands alone on `main` (`main`'s `PLAN.md`, a
  sweep, README and CHANGELOG updates after a release merge) pushes straight
  to `main`, not through a PR, and starts no CI run (`paths-ignore`).
  Documentation of work on a branch, and that branch's own `PLAN.md`, are
  committed on the branch and merge with its code, so `main` never documents
  code it does not have. `git pull --rebase` first: every machine edits
  `PLAN.md`.
- Code, build and CI changes reach `main` only through a PR from a branch
  with one purpose; a release's `dev/` branch is one. Within it, commit and
  push directly whatever serves that purpose, keeping the history coherent.
  An experiment whose outcome is uncertain (the v3.0.0 pool prototype)
  takes one child branch, which merges back by PR; nest no deeper. A push
  to a `dev/` branch starts no CI run: after a code, build or CI change,
  start one (`gh workflow run ci.yml --ref <branch>`) and read it. `main`
  requires verified signatures and no status check, so read the PR's CI
  run before merging by hand (auto-merge and rebase-merge are disabled).

## Open Items

See `PLAN.md` for current status, in-progress work, and open questions.
