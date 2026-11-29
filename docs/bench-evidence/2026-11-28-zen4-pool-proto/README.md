# Zen 4: the pool prototype, three rows at every size, 6 against 12 threads

2026-11-28, Asus TUF A16 (Ryzen 7 7445HS, 6 cores / 12 threads, Windows 11, on
AC), clang-cl 22.1.3, Release, `proto/v3.0.0-pool-wake` at `974704a` code (head
`0b14ac9`). Power plan Turbo (`clock_policy.txt`), screen locked, display held
on. Z's sitting of step 4 ("Prototype sitting — runbook", part C).

**L1 on this build**: 0 warnings (libstats and fetched dependencies),
correctness 137/137, `system_inspector --quick` reports AVX-512
(`system_inspector_quick.txt`).

**Method.** `quiet.ps1.txt` runs every process directly, opts it out of
Windows power throttling (`nothrottle.ps1.txt`) and precedes it with a gate
(total CPU under 8% in two 5-second samples) and a clock probe. `run.log` has
both for every launch: gates 3.7 to 6.6%, probes 723 to 759 ms (PowerShell
7.6). `LIBSTATS_BENCH_WARMUP_SECONDS=25`. `batch_gap_bench` was compiled with
clang-cl from `tools/bench/batch_gap_bench.cpp` with the library's own flags
(`/O2 /Ob2 /DNDEBUG -std:c++20 -MD /arch:AVX512`, the four `LIBSTATS_HAS_*`
defines) against this build's `stats_static.lib`, `corvus.lib`, `hwy.lib` and
`hwy_contrib.lib`.

**Modern Standby.** On this machine the display turning off after the screen
locks enters S0 Low Power Idle (Kernel-Power 506), and processes keep running
inside it until its disconnected phase suspends them. A first attempt the same
evening ran mostly in standby and was suspended for 48 minutes between rounds;
it is discarded and its numbers are not used. The 2026-11-27 run was also
in standby from 01:25 (log, 506 at 01:25:27 and 01:36:22), but it was not
suspended, and this run reproduces its PARALLEL/VECTORIZED ratios at every
shared cell within 0.085. This run holds `ES_SYSTEM_REQUIRED |
ES_DISPLAY_REQUIRED` for its lifetime (a per-process request; no setting
changes) and logs every 506/507 event between its start and end: none
(`run.log`).

**Stability.** 11 of 324 timed cells differ by more than 10% between rounds;
the largest round-to-round difference of one PARALLEL/VECTORIZED fraction is
17%. `analyze.py.txt` derives both tables.

## PARALLEL as a fraction of VECTORIZED time (mean of two rounds)

`batch_gap_bench --dist Poisson,LogNormal,GammaCDF --gaps 0,2000,20000`,
`LIBSTATS_THREAD_COUNT` 6 and 12. The last column is the smallest size from
which PARALLEL is at least 1.25x faster (fraction at most 0.80) at every
larger measured size.

| Row | Threads | Gap | 4,096 | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 | 50,000 | 100,000 | 200,000 | 1.25x from |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Poisson PDF | 6 | none | 1.00 | 0.43 | 0.40 | 0.39 | 0.38 | 0.35 | 0.28 | 0.27 | 0.26 | 10,000 |
| Poisson PDF | 12 | none | 1.00 | 0.60 | 0.40 | 0.38 | 0.36 | 0.30 | 0.22 | 0.22 | 0.20 | 10,000 |
| Poisson PDF | 6 | 2 ms | 1.00 | 0.76 | 0.63 | 0.60 | 0.52 | 0.45 | 0.39 | 0.38 | 0.35 | 10,000 |
| Poisson PDF | 12 | 2 ms | 1.00 | 0.66 | 0.45 | 0.59 | 0.34 | 0.30 | 0.23 | 0.22 | 0.20 | 10,000 |
| Poisson PDF | 6 | 20 ms | 1.03 | 0.71 | 0.64 | 0.56 | 0.54 | 0.52 | 0.42 | 0.39 | 0.37 | 10,000 |
| Poisson PDF | 12 | 20 ms | 1.04 | 0.83 | 0.59 | 0.58 | 0.45 | 0.40 | 0.32 | 0.26 | 0.21 | 12,500 |
| LogNormal PDF | 6 | none | 1.00 | 0.89 | 0.78 | 0.71 | 0.61 | 0.54 | 0.40 | 0.31 | 0.18 | 12,500 |
| LogNormal PDF | 12 | none | 1.00 | 1.25 | 1.09 | 0.73 | 0.63 | 0.67 | 0.42 | 0.30 | 0.16 | 15,000 |
| LogNormal PDF | 6 | 2 ms | 1.01 | 1.91 | 1.54 | 1.38 | 0.98 | 1.02 | 0.66 | 0.49 | 0.29 | 50,000 |
| LogNormal PDF | 12 | 2 ms | 0.99 | 1.68 | 1.15 | 1.50 | 0.90 | 0.75 | 0.52 | 0.32 | 0.17 | 25,000 |
| LogNormal PDF | 6 | 20 ms | 1.06 | 2.14 | 1.90 | 1.57 | 1.30 | 1.14 | 0.80 | 0.60 | 0.30 | 100,000 |
| LogNormal PDF | 12 | 20 ms | 1.05 | 2.24 | 1.65 | 1.75 | 1.44 | 1.12 | 0.67 | 0.46 | 0.21 | 50,000 |
| Gamma CDF | 6 | none | 1.00 | 0.32 | 0.28 | 0.32 | 0.32 | 0.27 | 0.27 | 0.26 | 0.25 | 10,000 |
| Gamma CDF | 12 | none | 1.00 | 0.37 | 0.20 | 0.26 | 0.24 | 0.20 | 0.19 | 0.21 | 0.19 | 10,000 |
| Gamma CDF | 6 | 2 ms | 1.00 | 0.37 | 0.38 | 0.33 | 0.33 | 0.38 | 0.31 | 0.28 | 0.26 | 10,000 |
| Gamma CDF | 12 | 2 ms | 1.00 | 0.38 | 0.21 | 0.32 | 0.25 | 0.21 | 0.22 | 0.21 | 0.19 | 10,000 |
| Gamma CDF | 6 | 20 ms | 1.00 | 0.37 | 0.40 | 0.35 | 0.33 | 0.37 | 0.31 | 0.29 | 0.26 | 10,000 |
| Gamma CDF | 12 | 20 ms | 1.00 | 0.39 | 0.28 | 0.34 | 0.25 | 0.24 | 0.22 | 0.21 | 0.19 | 10,000 |

- **The 1.25x crossover at a 2 ms gap**: Poisson PDF 10,000 and Gamma CDF
  10,000 at either thread count; LogNormal PDF 25,000 at 12 threads (0.75)
  and 50,000 at 6.
- **Sleeping workers cost the cheapest row most.** LogNormal PDF runs 2–3 ns
  per element under VECTORIZED, Poisson 10–12. At 10,000 elements
  PARALLEL is 1.7–1.9x slower than VECTORIZED after a 2 ms gap and 2.1–2.2x
  after 20 ms. The 2026-11-27 statement that PARALLEL is never slower than
  VECTORIZED from 10,000 up holds for Poisson and Gamma CDF only.
- **Stop check**: PARALLEL is nowhere more than 1.25x slower than VECTORIZED
  at 25,000 or above. The worst cell there is 1.14 (LogNormal, 25,000, 20 ms,
  6 threads).
- At 4,096 PARALLEL equals VECTORIZED: the fixed gate does not fork (#307).

## 12 threads against 6 (PARALLEL time at 6 / time at 12; above 1, 12 is faster)

| Row | Gap | 4,096 | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 | 50,000 | 100,000 | 200,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Poisson PDF | none | 1.00 | 0.72 | 1.00 | 1.04 | 1.04 | 1.19 | 1.27 | 1.24 | 1.32 |
| Poisson PDF | 2 ms | 1.00 | 1.15 | 1.43 | 1.02 | 1.49 | 1.50 | 1.71 | 1.75 | 1.76 |
| Poisson PDF | 20 ms | 1.00 | 0.86 | 1.09 | 0.96 | 1.22 | 1.26 | 1.30 | 1.53 | 1.75 |
| LogNormal PDF | none | 1.00 | 0.72 | 0.71 | 0.98 | 0.96 | 0.82 | 0.90 | 0.99 | 1.08 |
| LogNormal PDF | 2 ms | 1.01 | 1.11 | 1.34 | 0.91 | 1.15 | 1.35 | 1.27 | 1.51 | 1.69 |
| LogNormal PDF | 20 ms | 1.01 | 0.98 | 1.20 | 0.92 | 0.91 | 1.06 | 1.20 | 1.30 | 1.45 |
| Gamma CDF | none | 1.00 | 0.87 | 1.37 | 1.21 | 1.30 | 1.38 | 1.40 | 1.26 | 1.30 |
| Gamma CDF | 2 ms | 1.00 | 0.98 | 1.85 | 1.03 | 1.33 | 1.77 | 1.39 | 1.34 | 1.36 |
| Gamma CDF | 20 ms | 1.00 | 0.95 | 1.42 | 1.02 | 1.30 | 1.54 | 1.38 | 1.36 | 1.35 |

- **No one thread count is right at every size.** At 10,000 back to back, 6
  threads are faster on all three rows (by 1.15–1.39x); with a gap the two are
  within 16%. From 25,000 up, 12 threads are faster on Poisson PDF and
  Gamma CDF at every gap (1.19–1.77x). LogNormal PDF back to back is the
  exception: 6 threads are as fast or faster up to 100,000, and 12 win only at
  200,000.
- **At 15,000, 12 threads are level with 6** (0.91–1.04) on every row and
  gap but Gamma CDF back to back (1.21), where 12,500 reads up to 1.85. The
  PARALLEL fractions for 12 threads rise from 12,500 to 15,000 on most rows.
  Not traced; the per-thread run of slices (#323, `ceil(S / T)` whole
  slices) is the first place to look.

## Not covered

One machine. The `--init` and `--auto` pool states, and the wake-latency
probe (2026-11-27 has it), were not run.
