# Dispatcher Profiling Method

How the numbers in `include/libstats/core/dispatch_thresholds.h` are measured.
Follow it exactly when you capture or enter values, so the tiers stay
consistent. The order of a whole sitting, with each machine's options, is in
`PLAN.md`, "Step 7 runbook".

AUTO goes parallel when batch size × cost per element reaches the SIMD tier's
work figure; a PARALLEL batch wakes one helper per 25 µs of work. Three
numbers are measured on each tier's machine, in this order, because each step
uses the one before:

| Number | In the header | Step |
|---|---|---|
| Cost per element of each (distribution, operation) | `kXxxCost` | 1, 2 |
| Cost at large parameters, where the kernel changes path | `kXxxLargeCost` | 2 |
| Work figure | `kParallelWorkNs` | 3 |

Step 4 then checks AUTO against both forced strategies.

Enter only the tier of the machine measured. SSE2 and builds without SIMD read
`kAvxCost`. The comment above each table in the header names its source.

---

## Before a run

- **Release build**, rebuilt at the commit to be measured. The capture stops on
  a stale program.
- **Quiet machine.** No builds, sweeps or other sessions; on macOS no Time
  Machine or Spotlight indexing. Each script waits for the machine's quiet gate
  and gives up if it does not settle.
- **Native machine.** A build capped with `LIBSTATS_MAX_SIMD_TIER` on a newer
  core measures that core: label its numbers so.
- **Smoke first.** `--smoke` on each Python script, or one run of one
  distribution with the capture script, checks the plumbing and keeps no record.
- **Windows:** use `pwsh` (PowerShell 7). The scripts opt each measured process
  out of power throttling, which runs a locked screen's processes about 1.5×
  slower, and hold the display on, because Modern Standby can suspend a run. A
  run that meets a standby is not a record. See `docs/VALIDATION_HISTORY.md`,
  "Zen 4 timing: power throttling".

---

## Step 1: capture

Three spaced runs make one bundle; a cost is the median over them, so one
disturbed run does not set it. Each run times SCALAR and VECTORIZED; on Linux and
macOS each also starts with a longer environment than the last, so that no one
stack position decides a cost. Allow up to an hour a run on Zen 4, longer on the
others.

```bash
scripts/capture_dispatcher_profile.sh --build-dir build         # Linux, macOS
scripts/capture_dispatcher_profile.sh --runs 1 --warmup 3 --gate cpu:100 --only Uniform  # smoke
```

```powershell
.\scripts\capture_dispatcher_profile.ps1 -BuildDir build-clangcl
```

Each script's header lists its options. A gate that does not settle, a failed
run or a standby aborts the capture and leaves the partial bundle under the
build directory. A complete one is copied to `data/profiles/dispatcher/`:

1. Read `logs/clock_check.txt`. It must say `OK: one clock across the runs`.
2. Fill in the capture notes in the manifest.
3. Commit the bundle before you derive anything from it.

---

## Step 2: costs

A cost is the VECTORIZED time per element: the median over the runs and the
sizes from 10,000 to 100,000. PARALLEL cells play no part in it.

The capture times each distribution at one set of parameters. Seven rows take
another code path at large ones; their costs come from the placement probe, at
the first parameters past the switch:

```bash
python3 scripts/probe_run.py --machine <letter> --only params --out <dir>
python3 scripts/derive_row_costs.py kAvx512 --bundle data/profiles/dispatcher/<bundle> \
    --params <dir>/results
```

It prints both tables and lists each cost that moves by more than 1.25×. Look
for a reason for each: a changed kernel, or changed inputs. Then repeat it with
`--write`, which enters the tables with their sources, and rebuild.

---

## Step 3: work figure

The figure is the work, in ns, at which waking the pool pays for itself. The
longer the pool has slept, the more a wake costs, so the run times forced
VECTORIZED and forced PARALLEL after gaps of 2, 20 and 60 ms and after 20 ms
asleep. Every call reads its output, as a caller does.

```bash
python3 scripts/dispatch_gap_run.py --machine <letter> --out <dir>
```

It compares six figures, from 0.7 to 1.75 times the tier's present one, in about
100 minutes. `scripts/dispatch_figure_judge.py` names the figure whose mean
slowdown in its worst gap is lowest. If that is the lowest or the highest of the
six, repeat the run with `--centre` at it.

The judge also prints the evidence against that rule, whether it holds or not.
Keep it with the verdict. A `REVISIT` line goes to the user before the figure is
entered; `PLAN.md`, "Step 7 runbook", says what each one means. Then set
`kParallelWorkNs` and rebuild.

---

## Step 4: check AUTO

```bash
python3 scripts/dispatch_model_run.py --machine <letter> --out <dir>
```

It times AUTO and both forced strategies over every distribution, 2 ms apart,
and `scripts/dispatch_model_judge.py` lists each cell where AUTO is more than
1.25× slower than the better one. Such a cell is a finding for a person to
decide on, not a value to enter: the costs and the figure are the only inputs.

---

## How a cell is timed (`spaced-v3`)

The log's header and the bundle's `metadata.json` name the method. Cells of
different methods are not comparable.

- **Gap.** 2 ms of serial work on the calling thread follow every call, and only
  the time inside the call counts. Back to back, the pool's workers never sleep;
  with a gap they do, and a parallel batch pays for waking them. That is the
  caller the numbers are set for. `--gap-us` sets another gap.
- **Warm-up.** A cell runs its own work for 0.15 s, discarded, then is timed for
  at least 0.25 s. After a parallel section the caller's clock takes 50–100 ms to
  recover, so a shorter cell reads the state its neighbour left.
- **Warm vector unit.** The last 100 µs of each gap are 256-bit work, on hosts
  with AVX: after about 0.7 ms without any, Skylake-family cores power down the
  upper half of the vector unit. PARALLEL's helpers still wake with it cold.
- **Fresh inputs.** Every gap copies in the next of several sets drawn
  beforehand, 262,144 values in all: one input repeated lets the branch predictor
  learn it. `tools/bench/profile_inputs.h` draws them for every bench. The
  Gaussian row is Gaussian(0.7, 1.9): the standard one takes a shorter path.
- **Clock.** On Windows x64 the bench reads the time-stamp counter;
  `steady_clock` steps by 100 ns there. A cell whose median is under 20 clock
  steps reports the mean of its middle half of calls and is marked `Coarse`.
- **Clock pin.** On x86-64 a core's turbo limit follows the number of active
  cores, which background wakeups change about 1,000 times a second. A spinner
  thread holds every other physical core busy while a single-threaded cell is
  timed, so each cell runs at the all-core limit, as a parallel one does.
- **Retakes.** A pinned cell whose reference clock is more than 1.5% off its
  level is taken again, up to three tries, after a wait for the level to return.
  So is a single-threaded cell whose median exceeds its fastest call by more than
  10% and 0.2 µs. PARALLEL cells are only marked `Irregular`: two more tries
  rescued 229 of 905 on Zen 4.
- **Grid.** 28 sizes from 64 to 500,000, in whole 1,024-element slices from 3,072
  to 8,192. Below 64 elements the clock read costs more than the work.
  `--large` goes on to 2,000,000.

Settings: `LIBSTATS_BENCH_CELL_WARMUP_SECONDS`, `LIBSTATS_BENCH_CELL_SECONDS`,
`LIBSTATS_BENCH_VECTOR_WARM_US` (0 is off), `LIBSTATS_BENCH_REFILL_MAX` (0 repeats
one input) and `LIBSTATS_BENCH_PIN_SPINNERS` (0 is off). Leave them alone for a
record. The code and its reasons are in `tools/bench/sustained_timing.h`.

**The CSV.** One row per cell: `MedianTime_us`, `MinTime_us`, `MeanTime_us`,
`Blocks`, `Gap_us`, `RefStep_ns` and `TputStep_ns` (two reference clocks: a
dependent chain, and four independent ones, which also see a busy sibling
thread), `Tries`, `Irregular` and `Coarse`. Read columns by name.

**The clock check.** `scripts/check_run_clock.py` flags a run whose reference
clock differs from the others' by more than 3%, one with more than 1% of its
pinned cells off the level, and one whose throughput level is more than 0.5%
above the lowest. Each reads as a slower library. It prints the irregular share
without a limit.

---

## Reading crossovers

AUTO does not use crossovers, but they summarise a capture, and every bundle
from before v3.0.0 was read by them. They need PARALLEL cells, which a capture
takes only when asked: `--strategies VECTORIZED,PARALLEL` (PowerShell:
`-Strategies 'VECTORIZED,PARALLEL'`). `scripts/analyze_crossovers.py` prints:

- **The sustained crossover**: the smallest batch size at which PARALLEL beats
  VECTORIZED there and at every larger size in the grid; NEVER when there is
  none. A first crossing is often a tie in the noise that reverses later.
- **With a margin**: PARALLEL wins only when PARALLEL × 1.25 ≤ VECTORIZED. The
  margin is for spaced bundles. `--margin 1` is the rule that every crossover up
  to v2.5.1 was derived with.
- **Across runs**: the median, or the largest when they differ by more than 2×.
- **From minima**: the rows that move by more than 2× when read from the fastest
  calls instead of the medians.

If the largest crossovers sit at 500,000, the end of the grid, repeat the capture
with `--large`, which takes about half as long again.

---

## Older bundles

| Method | Captures | Differs by |
|---|---|---|
| (none) | before 2026-11-22 | seven calls a cell, back to back |
| `sustained-v1` | from 2026-11-22 | warm-up and 0.25 s a cell, back to back |
| `spaced-v1` | from 2026-11-26 | a 2 ms gap |
| `spaced-v2` | from 2026-12-19 | warm vector unit; fresh inputs up to 16,384 elements; clock pin |
| `spaced-v3` | from 2026-12-25 | as above |

Two traps: bundles captured before 2026-12-25 say `sustained-v1` in
`metadata.json` whatever their method, so read the log's header; and the
Gaussian row was the standard one, on a sorted ramp up to `spaced-v2`.

The v2.4.0 bundles (`2026-09-04T*`) hold raw CSVs and their own copy of the
analysis script instead of the capture script's files
(`data/profiles/dispatcher/README.md`). How crossover tables were derived is in
this document at tag v2.5.1.
