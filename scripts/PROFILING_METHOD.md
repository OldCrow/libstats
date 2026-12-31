# Dispatcher Threshold Profiling Method

This document is the authoritative reference for how dispatch thresholds in
`include/libstats/core/dispatch_thresholds.h` are measured and derived.  Follow this method exactly when you capture profiling runs or encode table
values, so the tables stay consistent across architectures.

---

## Overview

The dispatch table encodes, for each (SIMD tier, distribution, operation)
triple, the minimum batch size at which PARALLEL sustainably outperforms
VECTORIZED (bundles from before v3.0.0 also hold WORK_STEALING, since removed).  Below that
threshold the library uses VECTORIZED; at or above it, it dispatches to the
parallel strategy chosen at runtime by `selectMultiThreadedStrategy()`
(PARALLEL on every platform since v3.0.0).

---

## Prerequisites

- **Release build** only.  Debug and Dev builds include instrumentation that
  distorts timing.  All profiling runs must use `CMAKE_BUILD_TYPE=Release`.
- **Quiet machine.**  Close background applications.  On macOS, disable
  Time Machine, Spotlight indexing, and any sync processes during runs.
- **No cross-contamination.**  Run on the target architecture only.  Do not
  profile a Kaby Lake binary on an M1 or vice versa.
- **Three runs minimum.**  The aggregation rules require at least three runs
  to apply the outlier-discard check.  Use `--runs 5` when bimodal instability
  is suspected on a particular distribution/operation.

---

## Measurement artifacts and warm-state bias

Two distinct artifact classes affect profiler measurements.  Understanding
them is necessary to interpret crossover data correctly and to recognise when
a threshold was derived from noise rather than a real performance difference.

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
noise.  A false "PARALLEL wins" outcome at batch=8 is then detected as a
crossover, which the Step 2 rule clamps to the minimum encodable threshold
(64).  The resulting table entry of 64 has no physical meaning — it reflects
timer granularity, not an actual performance advantage at that batch size.

**The grid floor requirement**: the profiler's measurement grid must start at
no lower than 64 elements.  The grid lives in `strategy_profile.cpp`
(`initialize_batch_sizes`), which is what enforces this.  Do not add sub-64
batch sizes to it.

**Effect on historical data**: the kNeon table encoded from sha-2904d63
bundles (2026-06-22) used a grid starting at 8 elements.  Approximately 12
entries were encoded as 64 from clamped sub-floor crossovers.  The fb8e8b6
recalibration (2026-06-24) with a 64-element grid floor revealed the true
crossovers, which range from 128 to 75 000 for the affected distributions.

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

In this combined state, false crossovers at batch=8–32 are highly probable.
The three-run sequential protocol spreads runs across time: by R2 or R3 the
GCD pool may have shed idle workers (cold-pool outlier in the opposite
direction) and cache state has changed.  This produces the run-to-run spread
that the Step 3 outlier-discard rule is designed to handle.

Warm-state bias at ≥64 is a separate, less severe phenomenon (covered in
Step 4 as the bimodal flag): pool-warm runs show earlier crossovers (e.g.,
64 or 256) while pool-cold runs show later crossovers (e.g., 500 000).  The
three-run rule discards the outlier; the resulting threshold is conservative
but valid.  This is expected and does not require a grid floor change.

**Practical implication**: always wait at least 30 seconds after a build
before starting a profiling session.  This allows GCD workers to idle down,
bringing the pool closer to the cold-start state that production callers
experience.  The capture script's built-in `--sleep 30` default handles this
automatically — it sleeps 30 seconds before each run.  Increase with
`--sleep 60` if bimodal instability persists; use `--sleep 0` only for
smoke tests where measurement accuracy is not required.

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
read columns by name and `threshold_validator` reads the first five. The log
header prints `Timing method: sustained-v1` with the two durations, which
`LIBSTATS_BENCH_CELL_WARMUP_SECONDS` and `LIBSTATS_BENCH_CELL_SECONDS` change.
Bundles captured with the earlier method are not comparable cell for cell.

### Spaced capture (`spaced-v2`)

`strategy_profile --spaced` puts 2 ms of serial work on the calling thread
after every call (`--gap-us N` for another gap) and counts only the time
inside the call. Back to back, the thread pool's workers never sleep between
parallel sections; with a gap they do, and a parallel batch pays for waking
them and for the clock their cores dropped to. That is the caller v3.0.0's
thresholds are set for. The warm-up and timed budgets are wall time of the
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
  input is the one `spaced-v1` drew. `table_ab_bench` does the same.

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
  irregular cells. `table_ab_bench` still retakes them, up to three tries.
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
`strategy_profile` and `table_ab_bench` therefore hold every other physical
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
`analyze_crossovers.py`, `derive_threshold_rows.py` and `derive_row_costs.py`
read. Each run is spaced (`--gap-us`, default 2000), gated on the machine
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
**Commit the bundles before deriving the table** so the raw data is always
available for re-analysis.

---

## Step 2 — Per-run threshold computation

For each (distribution, operation) pair in `crossovers.csv`:

```
V2P  = vectorized_to_parallel column
BEST = best_strategy_at_max_size column

if BEST == "VECTORIZED":
    threshold = NEVER          # Crossover was transient — parallel did not sustain
elif BEST == "SCALAR":
    threshold = NEVER          # Measurement anomaly / scheduler artifact; discard
elif V2P is blank (empty string):
    threshold = 64             # Parallel wins at max_size but crossover below floor
else:
    threshold = max(64, int(V2P))   # Clamp any value below 64 to 64
```

> **Why BEST matters:** A V→P crossover at a small batch size can reflect a
> brief parallel win that is reversed at larger sizes (e.g., GCD's warm-pool
> effect).  Only encoding the crossover when BEST is a parallel strategy
> ensures the threshold represents a *sustainable* advantage.

> **Why blank V→P with a parallel BEST is 64:** The profiler's measurement
> resolution floors out below 64 elements.  If parallel wins at max_size but
> no explicit crossover was detected, the real crossover is at or below the
> measurement floor; encoding 64 is the correct conservative value.

> **SCALAR BEST:** SCALAR winning at max_size indicates a scheduler anomaly
> (e.g., GCD put all 500k elements on the calling thread).  Treat as NEVER.

---

### Amendment 2026-09-04 — sustained-crossover extraction (supersedes the V2P read above)

The v2.4.0 recalibrations (kAvx512/kAvx2/kNeon/kAvx, bundles of
2026-09-03/04) replaced the V2P-column read with the **sustained
crossover**: the smallest batch size at which PARALLEL beats VECTORIZED
*at that size and at every larger size in the grid*; NEVER when no such
suffix exists. The BEST-at-max guard above is necessary but not
sufficient — it still encodes a threshold from an early transient win
that reverses through the mid-range (observed as 64-element noise ties
in `threshold_validator` output), whereas the sustained rule cannot.
Multi-run combination stays per Step 3, read on the sustained values
(the v2.4.0 legs used median-of-3 with a conservative max pick when the
spread exceeds 2×, plus the sub-64 clamp). Reference implementation:
`analyze_crossovers.py` inside the v2.4.0 bundles; #146 tracks folding
this rule into `threshold_validator` so the extraction is tool-enforced
rather than script-copied.

### Amendment 2026-12-12 — the 1.25× margin (v3.0.0's capture on)

PARALLEL beats VECTORIZED in a cell only when PARALLEL × 1.25 ≤
VECTORIZED (gate (6)(d) of the pool design, PLAN.md). The sustained rule
is otherwise unchanged: the smallest size where PARALLEL wins at it and at
every larger size. The margin is meant for bundles taken with
`strategy_profile --spaced` (2 ms gap), the caller v3.0.0's thresholds
serve. `scripts/analyze_crossovers.py` and
`scripts/derive_threshold_rows.py` apply it by default; the derive script
refuses it on a back-to-back bundle. `--margin 1` is the earlier rule
(PARALLEL < VECTORIZED) and reproduces every table derived before the
v3.0.0 capture. `threshold_validator` still reads the first crossing,
without the margin; `analyze_crossovers.py` is the canonical extraction
(#146, closed).

## Step 3 — Three-run aggregation

Given per-run thresholds `{t1, t2, t3}` where NEVER is represented as `None`:

```python
finite   = [t for t in (t1, t2, t3) if t is not None]
n_never  = (t1, t2, t3).count(None)

if len(finite) == 0 or n_never >= 2:
    result = NEVER

elif len(finite) == 3:
    lo, hi = min(finite), max(finite)
    if hi / lo <= 10:
        result = hi           # All three within one OOM → take max (conservative)
    else:
        a, b, c = sorted(finite)
        if b / a <= 10:
            result = b        # Lower two agree → discard high outlier
        elif c / b <= 10:
            result = c        # Upper two agree → discard low outlier
        else:
            result = NEVER    # All three mutually incoherent

elif len(finite) == 2:
    lo, hi = min(finite), max(finite)
    result = hi if hi / lo <= 10 else NEVER

else:  # 1 finite, 2 NEVER
    result = NEVER
```

---

## Step 4 — Bimodal flag and manual override

**Bimodal flag:** When two finite values differ by more than 2 orders of
magnitude (>100×), flag the entry for human review.  The algorithm still
produces a result, but the encoded value must include a comment in
`dispatch_thresholds.h` explaining the decision.

**Common bimodal cause:** GCD (macOS) and Windows Thread Pool exhibit
warm-pool / cold-pool behaviour.  If the thread pool is warm from a prior
batch, parallel wins at small batch sizes (crossover at 64).  On a cold pool,
the startup overhead dominates until 500k or beyond (crossover at 500k).
These two conditions produce the bimodal distribution.  In such cases, the
conservative approach is to use NEVER (or the larger of the coherent pair)
because encoding 64 would dispatch to parallel when the pool is cold and
parallel is actually slower.

**Manual override rule:** After the algorithm produces a result, a human
reviewer may override it when:
1. The bimodal flag is set and the instability is clearly GCD scheduling, not
   a real performance crossover.
2. The change vs. the previous table value looks physically implausible for the
   SIMD tier (e.g., an entry moving from 64 to NEVER when the underlying code
   path is unchanged and identical distributions on the same SIMD tier moved to
   64).

Every manual override **must** be documented in the table comment with the raw
values and the reason.

---

## Step 5 — Ceiling advisory and --large

If the summarizer prints a ceiling advisory:

```
⚠  V→P crossover at measurement ceiling — re-run with --large to resolve:
   Gaussian CDF: V→P = 500000
```

Re-run with `--large` and apply the same three-run method to the extended
data.  The `--large` flag adds batch sizes 750000, 1000000, 1500000, and
2000000.

The `--large` re-run is **advisory** (not mandatory) because:
- It adds ~50% to per-run wall-clock time.
- A V→P at 500000 with BEST = parallel is still a valid conservative threshold
  (it encodes "do not dispatch to parallel below 500k"), even if the true
  crossover is slightly above 500000.
- Use `--large` when precision matters (e.g., the entry affects a hot path in
  production use) or when the current encoding seems implausibly conservative.

---

## Step 6 — Encoding in dispatch_thresholds.h

Update the `kXxx` table for the relevant SIMD tier:

```cpp
// --- ARCH (CPU description, width, cores, OS/scheduler) ---
// data/profiles/dispatcher/TIMESTAMP_arch_branch_sha-SHA/  (run 1)
// data/profiles/dispatcher/TIMESTAMP_arch_branch_sha-SHA/  (run 2)
// data/profiles/dispatcher/TIMESTAMP_arch_branch_sha-SHA/  (run 3)
//
// Three sequential Release-mode bundles on BRANCH (SHA).
// Method: see scripts/PROFILING_METHOD.md.
//
// Key changes vs prior table:
//   - DistributionName Op: OLD → NEW  (reason)
//   ...
// Manual overrides:
//   - DistributionName Op: rule gave X from {a,b,c}; held at Y because REASON.
constexpr ArchTable kArch = {
    /* uniform     */ {PDF, LogPDF, CDF},
    ...
};
```

---

## Architecture status

Each table's measurement provenance is recorded in the comment above it in
`include/libstats/core/dispatch_thresholds.h`. kSse2 shares kAvx by design.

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
and vectorized, 1.3× parallel), which shifts crossovers toward PARALLEL. The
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
