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
  Re-run after any change to the SIMD tier or distribution batch path that might
  shift a crossover point.
- `summarize_dispatcher_profile.py` — reads a June 2026 harness bundle
  (`strategy_profile_results.csv`) and produces `crossovers.csv`,
  `best_strategies.csv`, and `summary.json`. Historical: its crossovers are
  first crossings, and the capture scripts no longer write that layout; derive
  thresholds with `analyze_crossovers.py` instead.
- `analyze_crossovers.py` — the canonical sustained V→P crossover analysis
  (#146; PROFILING_METHOD.md 2026-09-04 amendment): per (distribution, op) the
  smallest size where PARALLEL beats VECTORIZED there and at every larger size,
  combined across runs; `--table` compares the candidates with an ArchTable.
  The v2.4.0 bundles carry an earlier copy of it.
- `derive_threshold_rows.py` — turns each table's three-run bundle into
  `dispatch_thresholds.h` rows by the rules in its docstring (keep, standing override,
  fork value, candidate); writes per-table decisions and a proposed header. Derived the 2026-10-14 tables.
- `make_candidate_header.py` — rebuilds the v3.0.0 step 7 candidate header from
  `derive_threshold_rows.TABLES` (rows) and `derive_row_costs.py` (costs); `--check`
  says whether the committed candidate is current.
- `check_run_clock.py` — compares the reference-clock column (`RefStep_ns`,
  `ref_step_ns`) across a capture's or an A/B's runs and flags a run taken at another
  clock state, or a pinned run with cells left off the pinned clock level
  (`ClockPin`, `tools/bench/sustained_timing.h`), and reports cells left irregular after their
  retakes; the capture and A/B scripts log its result.
- `sweep_ab.sh` — shows that a change moves no result: builds two commits in
  worktrees outside the checkout, runs the correctness suite on the new one, and
  compares their fixed and off-grid accuracy sweeps bit for bit with
  `compare_sweeps.py`. A NaN passed on from the input may change its sign: that is noted, not
  failed. Linux and macOS; needs no quiet machine.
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
