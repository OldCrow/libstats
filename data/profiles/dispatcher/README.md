# Dispatcher Profiling Data

This directory contains the profiling bundles behind the costs in
`include/libstats/core/dispatch_thresholds.h` (the comment above each cost table
names its bundle) and, up to v2.5.1, behind the crossover tables that file held.
Each subdirectory is a timestamped bundle from a single architecture run,
named `<timestamp>_<platform>_<branch>_sha-<sha>`. Bundles are committed so
raw calibration data accumulates across machines via normal git workflow.

There are two bundle classes:

From v3.0.0 `scripts/capture_dispatcher_profile.sh` and `.ps1` write the
direct-capture layout below (spaced runs, `Gap_us` in every CSV row), with
`logs/run.txt` (gates, warm-ups, runs) and `logs/noise_run<i>.txt`.

## Harness bundles (June 2026, the old `capture_dispatcher_profile.sh`)

- `metadata.json` — machine, OS, SIMD level, compiler, git state
- `manifest.txt` — file listing for the bundle
- `strategy_profile_results.csv` — canonical raw timing data (distribution × operation × batch size × strategy)
- `crossovers.csv` — derived SCALAR→VECTORIZED, VECTORIZED→PARALLEL, PARALLEL→WORK_STEALING crossover points (first-crossing heuristic — superseded, see below)
- `best_strategies.csv` — per-(distribution, operation, batch size) best strategy and speedup vs scalar
- `summary.json` — coverage, strategy win counts, crossover summary
- `logs/` — console output from `system_inspector` and `strategy_profile`

## Direct-capture bundles (v2.4.0, 2026-09-04T*)

Captured via `strategy_profile --large -o <csv>` directly (three quiet
runs), analyzed with the SUSTAINED-crossover rule
(`scripts/PROFILING_METHOD.md`, "Reading crossovers"). The canonical tool
is `scripts/analyze_crossovers.py` (#146); the `analyze_crossovers.py`
copies inside these two bundles are historical record only:

- `metadata.json`, `manifest.txt` — as above (the manifest records capture caveats)
- `strategy_profile_run{1,2,3}.csv` — raw per-run timing data
- `analyze_crossovers.py` — the extraction used at the time (historical copy; use `scripts/analyze_crossovers.py`)
- `sustained_crossovers.txt` — its per-run output, the direct input to the table update
- `logs/*.txt` — suite/tier/configure logs (`.txt`, not `.log` — `.gitignore` excludes `*.log`)
- the Kaby Lake bundle also carries that leg's `accuracy_sweep` CSV

## Provenance of the last crossover tables (R8, re-derived 2026-10-14)

v3.0.0 removed these tables and the scripts that derived them; both are in tag
v2.5.1, apart from the later rows marked v3.0.0 below.

Three quiet `--large` runs per bundle, code head `d1adc95` (Zen 4's bundles
carry `df78931`, a docs-only descendant). `scripts/derive_threshold_rows.py`
derived every table from these bundles; the note above each table in the
header names its bundle.

| Table | Machine | Bundle |
|---|---|---|
| kNeon | Mac Mini M1 (native); one row (Poisson LogPDF) re-derived 2026-11-22 at the v3.0.0 adoption head, provisional | `2026-10-14T04-39-37Z_darwin-arm64_…`, `2026-11-22T17-20-47Z_darwin-arm64_…` |
| kAvx2 | Kaby Lake i7-7820HQ (native) | `2026-10-13T13-11-55Z_darwin-x86_64_…` |
| kAvx512 | Asus TUF A16 Zen 4 (native, clang-cl) | `2026-10-14T02-41-05Z_windows-x86_64_…` |
| kAvx | Ivy Bridge i7-3820QM (native, Linux, GCC 13.3), re-derived 2026-11-21 at the v3.0.0 adoption head | `2026-11-21T21-09-06Z_linux-x86_64_…` |
| kSse2 | delegates to kAvx by design | — |

kAvx came from the capped Kaby Lake build (`2026-10-13T13-58-00Z_…`,
`LIBSTATS_MAX_SIMD_TIER=AVX`) until 2026-11-21; that bundle is now the
"previous capture" the script compares the native one against, and
`2026-11-18T21-29-12Z_linux-x86_64_…` is an earlier native capture, superseded
(taken before #311). The native derivation ends the fork zone at 4096 and has
no Zen 4 direction check: `docs/bench-evidence/2026-11-21-ivybridge-threshold-rows/`.

Zen 4's capped AVX2 and AVX bundles (`2026-10-14T03-05-23Z_…`,
`T03-29-48Z_…`) are the script's direction checks for kAvx2 and kAvx; each
table's previous capture (`2026-10-05T*` for K and M, `2026-10-07T02-10-06Z_…`
for Zen 4) is its standing-override test. The SSE2-capped bundles
(`2026-10-13T14-44-55Z_…`, `2026-10-14T03-54-51Z_…`) feed no table. The
v2.4.0 tables came from the 2026-09-04 bundles (kAvx512 from the PR #143
record).

June bundles remain as the historical record of the pre-repair calibration;
do not derive new thresholds from them (their parallel timings measured
secretly-serial paths for the sliced batch families — see #143).

## Analyzing a bundle

```bash
scripts/analyze_crossovers.py --bundle <bundle-dir> --table kAvx2   # or kNeon|kAvx|kAvx512|kNone
scripts/analyze_crossovers.py run1.csv run2.csv run3.csv            # explicit files, no table
scripts/analyze_crossovers.py --self-test
```

Per (distribution, PDF/LogPDF/CDF) it prints the sustained V→P crossover of
each run (smallest grid size where PARALLEL beats VECTORIZED there and at
every larger size; NEVER if none) and a candidate: the median across runs,
or the max when max/min > 2, NEVER counting as infinity. A crossover at the
64-element grid floor is flagged `floor-run`/`floor` (timing-resolution
artifact). With `--table`, each row is flagged `ok` or `DIFF` against the
encoded value (within one grid step), and `override?` when the table line
carries a comment. The candidate is a starting point, not the encoding:
many encoded rows are deliberate overrides (sweep data, bimodal runs,
contaminated runs) or predate the v2.4.0 legs. The R8 bundles also embed a
copy of the tool for the record; run the one in `scripts/`.

The 2026-10-14 rows came from `scripts/derive_threshold_rows.py`, which
imports this tool, applies the PLAN.md R8 rules per row (keep, standing
override, fork value, candidate) and writes a proposed header
(`--out <dir>`); an A/B with `tools/bench/table_ab_bench.cpp` then
checked the result.

## Capturing a new profile

From `8c55bfc` (2026-11-22, #320) `strategy_profile` times each cell in its
own steady state: 0.15 s of the cell's own work discarded, then at least
0.25 s timed in blocks, median block reported (`scripts/PROFILING_METHOD.md`,
"Per-cell timing"). The grid has 28 sizes (32 with `--large`), the CSV gains
`MinTime_us`, `MeanTime_us` and `Blocks` after the first five columns, and
the log header prints `Timing method: sustained-v1`. A bundle from before
that commit is not comparable cell for cell with one from after; say in the
manifest which it is. A run is at least 0.4 s per cell, and the largest cells take eight calls
each whatever they cost: expect one to two hours for `--large`.

```bash
# Build first (Release), then three spaced, gated runs into one bundle:
scripts/capture_dispatcher_profile.sh --build-dir build-release
# Windows: .\scripts\capture_dispatcher_profile.ps1 -BuildDir build-clangcl
# Complete the bundle's manifest.txt capture notes, then commit and push it.
```
