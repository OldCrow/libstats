# Dispatcher Profiling Method

This document is the authoritative reference for how the numbers in
`include/libstats/core/dispatch_thresholds.h` are measured. Follow it exactly
when you capture profiling runs or enter values, so the tiers stay consistent.

---

## Overview

AUTO goes parallel when batch size × cost per element reaches the SIMD tier's
work figure; a PARALLEL batch wakes one helper per 25 µs of work. Three
numbers are measured on each tier's machine:

| Number | Where it goes | How |
|---|---|---|
| Cost per element of each (distribution, operation) | `kXxxCost` | Steps 1 and 2 |
| Cost at large parameters, where the kernel changes path | `kXxxLargeCost` | Step 2 |
| Work figure | `kParallelWorkNs` | Step 3 |

Step 4 then checks AUTO against both forced strategies.

Up to v2.5.1 the file held a table of crossovers instead: per distribution and
operation, the batch size at which PARALLEL overtakes VECTORIZED. How those
were derived is in this document at tag v2.5.1; "Reading crossovers" below
keeps what the remaining script needs.

---

## Prerequisites

- **Release build** only.  Debug and Dev builds include instrumentation that
  distorts timing.  All profiling runs must use `CMAKE_BUILD_TYPE=Release`.
- **Quiet machine.**  Close background applications.  On macOS, disable
  Time Machine, Spotlight indexing, and any sync processes during runs.
- **No cross-contamination.**  Run on the target architecture only.  Do not
  profile a Kaby Lake binary on an M1 or vice versa.
- **Three runs.**  A cost is the median over them, so one disturbed run does
  not set it.

---

## Measurement artifacts and warm-state bias

Two distinct artifact classes affect profiler measurements.  Understanding
them is necessary to read PARALLEL against VECTORIZED correctly.

### Timer jitter and the sub-64 measurement floor

The profiler measures wall-clock elapsed time per strategy per batch size.
On all target platforms the per-sample jitter (scheduler preemption, timer
interrupt alignment, memory-bus contention) is approximately 0.1–0.2 µs.
For batch sizes below ~64 elements, this jitter exceeds the actual compute
time for any strategy:

- A VECTORIZED loop over 8 doubles finishes in well under 0.1 µs.
- PARALLEL also finishes quickly at that size, but its
  GCD / Thread Pool dispatch latency (typically 1–5 µs warm, 50–200 µs
  cold) contributes an overhead that is also smaller than one timer tick
  when the pool is warm.

When the per-sample jitter exceeds the signal, comparisons are dominated by
noise, and a "PARALLEL wins" at batch=8 means nothing.

**The grid floor requirement**: the profiler's measurement grid must start at
no lower than 64 elements.  The grid lives in `strategy_profile.cpp`
(`initialize_batch_sizes`), which is what enforces this.  Do not add sub-64
batch sizes to it.

### Warm-state bias and how it compounds the floor problem

The timer floor becomes worse when the machine is in a warm state — thread
pool workers active, CPU caches loaded from a preceding build or prior
profiling run.  The two warm-state components interact multiplicatively:

**Warm thread pool (GCD / Windows Thread Pool)**

After a build, GCD workers remain active for tens of seconds.  When the
profiler launches immediately after a build, the first run (R1) executes with
a warm pool.  GCD dispatch latency in this state drops to ~1–2 µs from a
cold-start baseline of 50–200 µs.  This makes parallel appear competitive at
much smaller batch sizes than it is in typical production use (where the pool
is cold on first call).  The effect is most visible at sub-64 sizes where it
pushes the already-noisy measurement toward a false crossover.

**Warm CPU cache**

The build also loads executable code and stack data into L1/L2 caches.  At
sub-64 batch sizes, the entire input array fits inside the warm L1 cache
(64 elements × 8 bytes = 512 bytes; L1 is 32–192 KB on all target CPUs).
VECTORIZED benefits disproportionately: its tight loop runs with zero cache
misses.  PARALLEL also benefits, but the fixed dispatch overhead — even when
pool-warm — still dominates at these sizes.  Paradoxically, a warm cache
worsens the floor problem rather than improving measurement quality, because
both strategies complete faster, narrowing the already-marginal signal below
the timer jitter threshold.

**The compound effect**

A session that starts immediately after a build experiences all of the
following simultaneously:

1. Timer jitter exceeds compute time at sub-64 sizes (floor condition).
2. Warm pool eliminates dispatch overhead → parallel looks faster than at
   cold-start (warm-pool condition).
3. Warm cache reduces compute time for both strategies → signal-to-noise
   ratio falls further (warm-cache condition).

In this combined state, false PARALLEL wins at batch=8–32 are highly probable.
Three runs spread over time, each spaced and after a warm-up of its own,
reduce the effect; the grid floor removes the sizes where it is worst.

**Practical implication**: always wait at least 30 seconds after a build
before starting a profiling session.  This allows GCD workers to idle down,
bringing the pool closer to the cold-start state that production callers
experience.  The capture scripts do this: each run waits for the machine's
quiet gate and then runs a discarded warm-up.

### Per-cell timing (`sustained-v1`, #320)

Until 2026-11-22 a cell was three warm-up calls and the median of seven timed
calls. After a parallel section the calling core's clock takes 50–100 ms to
recover (Ivy Bridge, Linux `schedutil`: 2.1–2.8 GHz against 3.5), so a cell
that short read the state its neighbour left behind, and the fixed cell order
made the bias repeat in every run rather than average out.

Each cell now runs its own work for 0.15 s (discarded), then is timed in
blocks of about 0.5 ms for at least 0.25 s (`tools/bench/sustained_timing.h`).
The CSV keeps `MedianTime_us` in the fifth column, now the median block per
call, and adds `MinTime_us`, `MeanTime_us` and `Blocks`; the analysis scripts
read columns by name. The log
header prints `Timing method: sustained-v1` with the two durations, which
`LIBSTATS_BENCH_CELL_WARMUP_SECONDS` and `LIBSTATS_BENCH_CELL_SECONDS` change.
Bundles captured with the earlier method are not comparable cell for cell.

### Spaced capture (`spaced-v2`)

`strategy_profile --spaced` puts 2 ms of serial work on the calling thread
after every call (`--gap-us N` for another gap) and counts only the time
inside the call. Back to back, the thread pool's workers never sleep between
parallel sections; with a gap they do, and a parallel batch pays for waking
them and for the clock their cores dropped to. That is the caller v3.0.0's
numbers are set for. The warm-up and timed budgets are wall time of the
pattern, gaps included, so a run takes about as long as a back-to-back one.
The log header prints `Timing method: spaced-v2` with the gap, and the CSV's
column `Gap_us` holds it (0 for a back-to-back capture). The last column,
`RefStep_ns` (from 2026-12-17), is the cell's reference-clock sample: ns per
step of a fixed dependent chain, which tracks the core's clock.
`scripts/check_run_clock.py` flags a run whose median sample differs from the
others' by more than 3%: a run at another clock state, which reads as a slower
library (Standards `PERFORMANCE-MEASUREMENT.md`, rule 10).

`spaced-v2` (from 2026-12-19) changes what each gap holds; `spaced-v1` bundles
are not comparable cell for cell with it
(`docs/bench-evidence/2026-12-19-k-spaced-cell-bimodality/`):

- **A warm vector unit.** After about 0.7 ms with no 256-bit instruction,
  Skylake-family cores power down the upper half of the vector unit, and the
  next AVX call runs slowly while it powers up (K: Gaussian PDF 1024 from 2.6
  to 6.8 µs). The caller's next 256-bit code pays that whatever dispatch
  picks, so the last 100 µs of each gap run 256-bit work on the calling
  thread (`LIBSTATS_BENCH_VECTOR_WARM_US`, 0 = off; on hosts with AVX only).
  PARALLEL workers still wake with cold lanes: a small bias toward
  VECTORIZED at the parallel crossover.
- **Fresh inputs.** One input repeated call after call lets the branch
  predictor learn its branches (Uniform CDF 4096: 5.4 µs learned, 22.9 µs
  after a gap). Each gap redraws the inputs from the same generator, from a
  second seed stream, for batches up to `LIBSTATS_BENCH_REFILL_MAX` (default
  16,384; larger ones exceed what a predictor can learn). Every cell's first
  input is the one `spaced-v1` drew.

The log prints a `spaced gap:` line with both settings.

### Spaced capture, corrected (`spaced-v3`, from 2026-12-25)

The measurement audit (`docs/PERFORMANCE_MEASUREMENT_AUDIT.md`) changed what a
cell reads. `spaced-v2` cells are not comparable with these.

- **Inputs change in every gap, at every size.** Sets drawn beforehand are
  copied in, in turn: 262,144 values, at least two sets
  (`profile_inputs::Rotation`). `LIBSTATS_BENCH_REFILL_MAX` now defaults to no
  limit; 0 repeats one input on purpose.
- **Gaussian inputs are N(0, 1)**, not a sorted ramp from −4 to 4.
- **PARALLEL cells are flagged** by the irregularity test below (`Irregular`)
  and counted on the log's `multi-threaded cells` line. `strategy_profile` takes
  them once: in Z's trial of 2026-12-31 two more tries rescued 229 of 905
  irregular cells.
- **A finer clock.** On Windows x64 the bench reads the time-stamp counter:
  `steady_clock` steps by 100 ns there. A cell whose median is under 20 clock
  steps reports the mean of its middle half of calls in `MedianTime_us`.
- **Three more CSV columns:** `Tries`, `Irregular` and `Coarse` (the mean
  above). `analyze_crossovers.py` also lists the rows that move by more than
  2× when read from minima instead of medians.

### Clock pin (from 2026-12-18)

On x86-64 a single-threaded cell's clock follows the turbo limit for the
number of active cores. Background wakeups change that number about 1,000
times a second, too fast for any per-cell correction (K: 3.9, 3.7, 3.6 and
3.5 GHz for 1 to 4 active cores; `docs/bench-evidence/2026-12-18-k-turbo-bins/`).
`strategy_profile` and `dispatch_model_bench` therefore hold every other physical
core busy with a spinner thread while a single-threaded cell is timed, and
park the spinners for a parallel cell. Every cell then runs at the all-core
limit, the clock a parallel cell already runs at. Each cell also records a
throughput reference (`TputStep_ns`: four independent chains of the same
step), which a busy SMT sibling slows by 1.4× and the latency chain does
not. A pinned cell with either reference more than 1.5% from its pinned
level, measured at startup, is retaken, up to three tries in all. Before each
such retake the tool waits, spinners held, until three polls in a row (0.5 s
apart, at most 60 s) find both references on level: a disturbance of about a
minute outlasts back-to-back retakes. The log prints `clock pin
(start)` and `clock pin (end)` with the level and the retake counts, and
`check_run_clock.py` flags a run with more than 1% of its pinned cells still
off the level, and a run whose throughput level is more than 0.5% above the
lowest in its bundle: each run measures its levels at startup, so a run that
starts on a disturbed machine holds its cells to a disturbed level (K: +1.2%
in a run whose first minute ran Uniform's small cells up to 2.5× slow; clean
runs agree to 0.1%). `LIBSTATS_BENCH_PIN_SPINNERS` sets the spinner count (0 turns
the pin off). The default is one fewer than the physical cores on x86-64, and
0 elsewhere until the pin is measured there.

Slow-call episodes: in spaced timing on K, 15–20% of calls run 1.3–3×
slow, in episodes of up to about 100 ms, with or without the pin (cause
unknown; something shares the measuring core). An episode covering most of
a cell moves its median and leaves its minimum, so a single-threaded cell
whose median call is more than 1.10× its fastest, and more than 0.2 µs above
it, is also retaken, pin or no pin. The 0.2 µs floor assumes that the spread
of shorter calls is mostly the clock read and cache state; it is under test. After three tries the tool keeps the most regular try on the level, and
logs it as irregular. `check_run_clock.py` reports the irregular count, and
flags it only with `--irregular-max`: under `spaced-v1` most irregular cells
were the two effects above, not noise, and no threshold is settled. Bundles captured with the pin are
not comparable cell for cell with earlier ones: single-threaded cells read the
all-core clock.

Since v3.0.0
the WORK_STEALING column repeats PARALLEL on every machine; leave it out with
`--strategies SCALAR,VECTORIZED,PARALLEL`.

The standard grid has 28 sizes, stepping by whole 1024-element slices from
3072 to 8192 and through 10240, 12288, 16384 and 20480 (#323). A standard run
is at least 0.4 s per cell: about an hour for 27 distributions, so a three-run
bundle is an afternoon. `--only`, `--sizes` and `--strategies` restrict a run
for a targeted re-check.

---

## Step 1 — Capture profiling bundles

From v3.0.0 (step 7 of PLAN.md's pool design) the capture scripts write one
bundle of N runs, `strategy_profile_run{1..N}.csv`, the layout
`derive_row_costs.py` and `analyze_crossovers.py` read. Each run is spaced (`--gap-us`, default 2000), gated on the machine
being quiet, and preceded by a discarded warm-up. Each script's header lists
every option.

### macOS / Linux (Bash)

```bash
# Three spaced runs, the OS's default gate (Linux load:0.30; Intel Mac load:2.0;
# Apple silicon cpu:15), under caffeinate on macOS:
scripts/capture_dispatcher_profile.sh --build-dir build
scripts/capture_dispatcher_profile.sh --gate load:0.30 --expect-governor schedutil   # I
scripts/capture_dispatcher_profile.sh --large      # when a run reports the 500,000 ceiling
scripts/capture_dispatcher_profile.sh --runs 1 --warmup 3 --gate cpu:100 --only Uniform  # plumbing
```

### Windows (PowerShell 7)

```powershell
.\scripts\capture_dispatcher_profile.ps1 -BuildDir build-clangcl
.\scripts\capture_dispatcher_profile.ps1 -BuildDir build-clangcl -ClockProbe <path>\clock_probe.exe
```

The script opts every measured process out of power throttling and holds the
display on (see "Windows capture" below).

A gate that does not settle, a failed run or (Windows) a standby inside a run
aborts the capture and leaves the partial bundle under the build directory.
A complete bundle is copied into `data/profiles/dispatcher/` (it is NOT
committed); fill in its manifest's capture notes.
**Commit the bundles before deriving the costs** so the raw data is always
available for re-analysis.

---

## Step 2 — Costs per element

A cost is the VECTORIZED time per element: the median over the bundle's runs
and the sizes from 10,000 to 100,000.

```bash
scripts/derive_row_costs.py kAvx512=data/profiles/dispatcher/<bundle>
```

It prints the tier's `kXxxCost` table, to paste over the one in the header with
a comment that names the bundle. PARALLEL cells play no part in it.

The capture times each distribution at one set of parameters. Seven rows take
another code path at large ones; their costs come from the placement probe:

```bash
python3 scripts/probe_run.py --machine <letter> --only params --out <dir>
```

Enter only the tier of the machine measured. SSE2 and builds without SIMD read
`kAvxCost`.

---

## Step 3 — Work figure

The figure is the work, in ns, at which waking the pool pays for itself.
`scripts/dispatch_gap_run.py` times forced VECTORIZED, forced PARALLEL and AUTO
around the present figure, after gaps of different lengths, because the longer
the pool has slept the more a wake costs. Set `kParallelWorkNs` for the tier.
So far its `--figures` mode knows only AVX-512's candidates.
The rule that picks the figure from the run is in `PLAN.md`, "Step 7 runbook".

---

## Step 4 — Check AUTO

```bash
python scripts/dispatch_model_run.py --machine <letter> --out <dir outside the checkout>
```

It times AUTO and both forced strategies over every distribution, spaced by
2 ms, and `scripts/dispatch_model_judge.py` lists each cell where AUTO is more
than 1.25× slower than the better one. Such a cell is a finding for a person to
decide on, not a value to enter: the cost and the figure are the only inputs,
and a wrong one shows at many sizes.

---

## Reading crossovers

AUTO does not use crossovers, but they summarise a capture, and every bundle
from before v3.0.0 was read by them. `scripts/analyze_crossovers.py` prints:

- **The sustained crossover** (2026-09-04): the smallest batch size at which
  PARALLEL beats VECTORIZED at that size and at every larger size in the grid;
  NEVER when there is none. A first crossing is not enough: at 64 elements it
  is often a noise tie that reverses at larger sizes.
- **With a margin** (2026-12-12): PARALLEL beats VECTORIZED only when
  PARALLEL × 1.25 ≤ VECTORIZED. The margin is for spaced bundles. `--margin 1`
  is the earlier rule, which every crossover up to v2.5.1 was derived with.
- **Across runs**: the median, or the largest when they differ by more than 2×.

A capture whose largest crossovers sit at 500,000, the end of the grid, can be
repeated with `--large`, which adds 750,000 to 2,000,000 elements and about
half the time.

---

## Architecture status

The comment above each cost table in
`include/libstats/core/dispatch_thresholds.h` names its bundle.

---

## Windows capture

Use `scripts/capture_dispatcher_profile.ps1` (requires `pwsh`, i.e. PowerShell 7):

```powershell
pwsh -ExecutionPolicy Bypass -File scripts\capture_dispatcher_profile.ps1 -BuildDir build-clangcl
pwsh -ExecutionPolicy Bypass -File scripts\capture_dispatcher_profile.ps1 -BuildDir build-clangcl -Large
```

Do **not** invoke with the legacy `powershell` command — it runs Windows
PowerShell 5.x which lacks the `utf8NoBOM` encoding identifier.

Keep the screen unlocked, or opt each measured process out of Windows power
throttling. A locked screen runs a process at base clock (~1.5× slower scalar
and vectorized, 1.3× parallel), which raises every cost. The
opt-out is per process and not inherited by children. Hold the display on
for the whole capture as well, locked or not: the display turning off enters
Modern Standby, which can suspend the run. Helpers for both:
`scripts/windows_quiet_run.ps1`; the capture script uses them, so its runs
may proceed with the screen locked. See
`docs/VALIDATION_HISTORY.md`, "Zen 4 timing: power throttling".

---

## Known issues with historical bundles

*The "required files" set is bundle-class dependent since v2.4.0*: the
June harness bundles carry the full `capture_dispatcher_profile.sh` layout
(crossovers.csv / best_strategies.csv / summary.json), while the three
v2.4.0 bundles (2026-09-04T*) were captured directly via
`strategy_profile -o` and instead carry raw per-run CSVs +
`analyze_crossovers.py` + `sustained_crossovers.txt` (see
`data/profiles/dispatcher/README.md`; the canonical tool is `scripts/analyze_crossovers.py`, #146).
Resolved issues are recorded below for reference.

**kAvx512 (Windows, 2026-06-22):** Three bundles under
`2026-06-22T02-*_sha-9b2c1a3` contained only `strategy_profile_output.txt`
and `manifest.txt` — no `strategy_profile_results.csv`.  These bundles have
been removed and replaced by six complete bundles captured 2026-06-23.

**kNeon (M1, 2026-06-22, sha-2904d63):** These three bundles had two
compounding defects and have been removed.  First, they used a profiler grid
starting at 8 elements, producing false crossovers below the timer-jitter
floor that were clamped to 64 (see "Measurement artifacts" above).  Second,
the original kNeon encoding derived from them used a buggy PARALLEL-only V→P
definition; the corrected definition was applied to the raw data
(commit e927ebf) but could not undo the sub-64 grid contamination.  Replaced
by the fb8e8b6 bundles (2026-06-24) which use a 64-element grid floor and
reveal true crossovers of 128–75 000 for the previously mis-encoded entries.
