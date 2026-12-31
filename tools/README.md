# Development Tools

Quick reference for the actively useful tools in `tools/`.

## Current Tool Groups

### Runtime and platform inspection
- `system_inspector` — inspect CPU, cache, SIMD, and runtime capability detection
- `cpp20_features_inspector` — inspect compiler and standard-library feature support

### SIMD and performance validation
- `simd_verification` — validate SIMD correctness and measure speedups across distributions
- `strategy_profile` — canonical forced-strategy profiler for dispatcher threshold tuning across distributions, operations, and batch sizes (flags: `-l/--large`, `-o/--output-csv PATH`; there is no `--runs` — that belongs to the capture script)
- `accuracy_sweep` — deterministic bit-exact accuracy sweep over all 27 distributions: pdf, logpdf, cdf, quantile and survival rows (CSV consumed by `accuracy_vs_mpmath.py`)
- `threshold_validator` — compares measured crossovers against `dispatch_thresholds.h` (first-crossing heuristic; derive thresholds with `scripts/analyze_crossovers.py`, the sustained-crossover rule, #146)
- `quantile_accuracy` — quantile accuracy probe
- `toctou_validator` — TOCTOU validation for the cache/dispatch fast paths
- `copy_move_stress` — concurrent copy/move stress over all 27 distributions (replaced `test_copy_move_stress.cpp`)
- `parameter_recovery_benchmark` — MLE parameter-recovery benchmark
- `gather_throughput_probe`, `neon_table_transcendental_probe` — SIMD design probes (#33-era, kept for re-measurement)
- `accuracy_vs_mpmath.py` — the mpmath accuracy oracle (run with a python that has mpmath; regenerates the ACCURACY_CHARACTERIZATION generated blocks)
- `math_cache_benchmark.py` — math-cache micro-benchmark
- `parallel_batch_fitting_benchmark` — benchmark batch fitting behavior across distributions
- `parallel_correctness_verification` — compare scalar calls made from several threads with sequential ones (it runs no batch)
- `gen_gauss_legendre_tables.py` — generates (or `--check`s) the Gauss–Legendre tables of the von Mises CDF and quantile in `src/von_mises.cpp`; needs mpmath

### Benches (`tools/bench/`)
- `v242_cost_bench.cpp` — per-element cost of the paths v2.5.0 changed, built once against a v2.4.1 tree and once against this branch (build steps in its header comment)
- `v242_compare.py` — joins the two CSVs and reports the rows that moved
- `table_ab_bench.cpp` — AUTO against forced VECTORIZED and PARALLEL for every distribution's batch pdf/logpdf/cdf on the profiler's 28-size grid, built against two trees that differ only in `dispatch_thresholds.h`, to check a threshold-table change; `--gap-us 2000` times it spaced, as the v3.0.0 tables were captured. `scripts/table_ab_run.sh` builds and runs it behind the quiet gate and `scripts/table_ab_judge.py` rules on each changed row (build steps in its header comment)
- `probes/placement_probe.cpp` — the timing probes of `PLAN.md`, "Way ahead to v3.0.0", step 2: aliasing, blocking, edge passes, scratch placement, the slice job's cache line, data ownership and cost across parameters. Not in the default build; `scripts/probe_run.py` builds and runs it

### Header-analysis tools
These remain useful for include and compilation-health work:
- `header_dashboard.py`
- `compilation_benchmark.py`
- `header_analysis.py`
- `static_analysis.py`

See `docs/HEADER_TOOLS_GUIDE.md` for the header-analysis workflow.

## Historical or specialized utilities

The following one-time refactoring tools have been **deleted** from the repository
(v2.0.0 cleanup). They are listed here for historical reference only:
`demo_phase1_optimization.py`, `demo_phase2_optimization.py`,
`replace_magic_numbers.py`, `replace_domain_constants.py`,
`analyze_magic_numbers.py`, `find_unsafe_constructor_usage.py`,
`test_include_analysis.cpp`.

The following header-analysis tools are **archival** (the header optimization
work they supported is complete). They remain in the repository but are not
part of the active development workflow:
- `header_optimization_analysis.py`
- `header_optimization_summary.py`
- `header_insights.py`

## Guidance

- Prefer the compiled C++ tools for release validation and performance checks.
- For dispatcher threshold tuning, prefer `strategy_profile` as the canonical raw data source, read with `scripts/analyze_crossovers.py`.
- Prefer the Python analysis tools for repo-maintenance work.
- Do not treat every file in `tools/` as part of the primary supported workflow; some are archival.
