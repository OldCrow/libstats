# Scripts

Quick reference for the scripts in `scripts/`.

## Ongoing maintenance

These are part of the normal development workflow and are expected to be used regularly.

- `build.sh` — standard build invocation wrapper
- `format.sh` — run clang-format across the codebase
- `lint.sh` — run clang-tidy linting passes
- `ci-local.sh` — run the CI suite locally before pushing
- `test-cross-compiler.sh` — exercise libstats warning/build profiles on the current host compiler

  **Note:** The script requests build types (`ClangStrict`, `GCCStrict`, `MSVCStrict`
  and their `*Warn` variants) that `CMakeLists.txt` no longer defines; it accepts
  `Debug`, `Release`, `RelWithDebInfo`, `Dev` and `Strict`. Those passes therefore do
  not apply the warning profiles their names suggest. Real GCC and MSVC validation
  needs native runs.

- `check_pragma_once.py` — verify all headers use `#pragma once`
- `check_no_debug.py` — fail on leftover debug markers (`DO NOT COMMIT`, `HACK:`, DEBUG prints, `#define DEBUG`) and on `std::cout` in library code outside a DEBUG-gated block
- `capture_dispatcher_profile.sh` / `capture_dispatcher_profile.ps1` — run
  `tools/strategy_profile` N times (default 3) on a quiet machine, spaced by
  `--gap-us` (default 2000), into one bundle of `strategy_profile_run{1..N}.csv`
  under `build/profiles/dispatcher/`, then copy it to
  `data/profiles/dispatcher/<timestamp>_<platform>_<branch>_sha-<sha>/`. Each
  run waits for a quiet gate and a discarded warm-up; Windows opts each run out
  of power throttling and holds the display on, macOS runs under caffeinate.
  It times SCALAR and VECTORIZED; `--strategies` names others.
  Re-run after any change to the SIMD tier or distribution batch path that might
  change a cost per element.
- `derive_row_costs.py` — turns a tier's three-run bundle and its `params` probe into the two
  cost tables of `dispatch_thresholds.h`, which AUTO and the pool read; `--write` enters them.
- `dispatch_gap_run.py` — the work-figure run: times PARALLEL against VECTORIZED after long
  gaps at six figures around the tier's present one (`tools/bench/dispatch_gap_bench.cpp`), and
  has `dispatch_figure_judge.py` name the best; `--smoke` checks the plumbing.
- `vector_speedup_table.py` — the vector speedup table of `docs/SIMD_BENCHMARK_RESULTS.md`,
  from a bundle.
- `dispatch_model_run.py` — times AUTO against forced VECTORIZED and PARALLEL over every
  distribution behind the quiet gate (`tools/bench/dispatch_model_bench.cpp`), and has
  `dispatch_model_judge.py` list the cells where AUTO is more than 1.25× slower than the
  better one; `--smoke` checks the plumbing.
- `analyze_crossovers.py` — the sustained V→P crossover of a capture (#146): per
  (distribution, op) the smallest size where PARALLEL beats VECTORIZED there and at every
  larger size, combined across runs. AUTO has not used crossovers since v3.0.0.
  The v2.4.0 bundles carry an earlier copy of it.
- `check_run_clock.py` — compares the reference-clock column (`RefStep_ns`,
  `ref_step_ns`) across a capture's or an A/B's runs and flags a run taken at another
  clock state, or a pinned run with cells left off the pinned clock level
  (`ClockPin`, `tools/bench/sustained_timing.h`), and reports cells left irregular after their
  retakes; the capture and A/B scripts log its result.
- `sweep_ab.sh` — shows that a change moves no result: builds two commits in
  worktrees outside the checkout, runs the correctness suite on the new one, and
  compares their fixed and off-grid accuracy sweeps bit for bit with
  `compare_sweeps.py`. A NaN passed on from the input may change its sign: that is noted, not
  failed. For commits that differ on purpose, `--expect` takes a list of what may move
  (`data/accuracy/expected_moves_v300.txt`), and only a move it does not name fails. `--cap` builds both
  at a lower SIMD tier. Linux and macOS; needs no quiet machine.
- `freeze_visit.py` — one machine's checks before `src/` freezes, in one command: suite, results,
  accuracy of what changed, layout options, and the sitting tools as smokes. All platforms. `PLAN.md`,
  "Joint visit runbook".
- `timing_tests_run.py` — builds the suite Release and runs every `timing` test, three passes
  behind the quiet gate, then `simd_verification`; on Windows it opts each program out of power
  throttling, which `ctest` cannot. All platforms; `--smoke` checks the plumbing.
- `cost_check_run.py` — the #156 regression check: times `tools/bench/distributions_bench.cpp` and
  `elementary_bench.cpp` against the library of `main` and of this checkout, three passes, and
  fails a cell whose ratio is over 1.25× the one recorded in November 2026. All platforms;
  `--smoke` checks the plumbing.
- `probe_run.py` — builds and runs the placement probes
  (`tools/bench/probes/`) on one machine behind its quiet gate; Linux, macOS
  and Windows; `--smoke` checks the plumbing. `PLAN.md`, "Probe runbook".
- `probe_analyze.py` — turns one machine's probe results into a report with a
  verdict per probe; `probe_run.py` calls it.
- `step44_run.py` — builds the library at two commits, each with this checkout's
  probe, and times them in turns; on K and C it also runs the slow-cell test. Linux,
  macOS and Windows; `--smoke` checks the plumbing. `PLAN.md`, "4.4 check runbook".
- `step44_analyze.py` — turns that run into a report held to the plan's limits;
  `step44_run.py` calls it.
- `step44_heads.py` — from the same run, what the short first block does for outputs off a
  boundary, per size, old build against new. `PLAN.md`, "Joint visit runbook".
- `PROFILING_METHOD.md` — the binding threshold-measurement method doc.
- `gen_neon_erf_table.py` — regenerates `src/neon_erf_data.inc`, the
  1537-entry precomputed erf table used by `vector_erf_neon`. Re-run if the
  NEON erf approximation accuracy target or grid spacing is changed.
- `gen_*` generators (12 more: `gen_neon_exp_table.py`,
  `gen_neon_log_cleanroom_table.py`, `gen_neon_log_table.py`,
  `gen_trig_cleanroom_table.py`,
  `gen_avx512_exp_table.py`, and the `gen_*_ulp_vectors.py` /
  `gen_*_cdf_vectors.py` reference-vector generators) — each regenerates a
  checked-in table or test-vector `.inc`; regenerate only when the method
  or point selection changes, and re-run the matching gates after.

## Setup utilities

Run once per machine or development environment. Not part of the regular build cycle.

- `setup-pre-commit.sh` — install pre-commit hooks
- `setup_env.sh` — configure the local development environment
- `verify-setup.sh` — sanity-check that the development environment is correctly configured

## Historical or ad-hoc

Scripts that supported specific completed refactoring work have been removed
from the repository (their record lives in git history); nothing currently
occupies this category.

## Guidance

- Prefer `ci-local.sh` for a full pre-push check.
- Use `format.sh` and `lint.sh` individually during development.
- Do not treat every file in `scripts/` as part of the primary supported
  workflow; check a script's entry above before relying on it.
