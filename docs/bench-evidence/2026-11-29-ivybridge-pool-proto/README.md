# Ivy Bridge: the pool prototype — guards, 4 against 8 threads under two governors, and the trace

2026-11-29, MacBook Pro 9,1 (i7-3820QM, 4 cores / 8 threads, AVX, no AVX2, no
FMA), Linux Mint 22.3, kernel 7.0.0-44, GCC 13.3, glibc 2.39,
`proto/v3.0.0-pool-wake` at `06bc3f1` (code `71f527a`, the even-range split),
Release, corvus v1.2.0 as the prototype pins it. This is I's sitting of the dev
branch's `PLAN.md`, "Prototype sitting — runbook": parts A, C and D. AC power.
Clock policy: `intel_cpufreq` (`intel_pstate` passive), 1.2–3.7 GHz, turbo on;
governor `schedutil` for A, C and D, and `performance` for a second C
(`environment_<governor>.txt`).

## L1 on the prototype

0 warnings of libstats' own; `system_inspector --quick`: 8 logical cores, AVX;
correctness 137/137; `LIBSTATS_HAS_TBB` is defined, so the `safe_*` backend is
`std::execution` (`l1_ctest_summary.txt`, `session.txt`).

## A. The guards, unfixed and fixed (`guards/`)

Five runs of each binary. Unfixed is a scratch worktree of the dev branch at
`1eb88ab` (no pool change) with the guard file added and one line in
`tests/CMakeLists.txt`, Release; fixed is the prototype's
`test_pool_idle_wake_guards` (also 5/5 through ctest).

| | `IdleProcessBurnsNoCpu` | `SubmitWakesAWorker` |
|---|---|---|
| unfixed | **fails 5/5**: 4.68–5.21 s of CPU in 2 s idle, both checks | passes 5/5 (median wake 2.4–2.8 µs) |
| fixed | passes 5/5: 0.04–0.09 ms of CPU, 0 idle worker passes | passes 5/5 (median wake 47–76 µs) |

As the guard file predicts off Windows: the idle guard fails unfixed, and the
latency guard passes either way. The unfixed wake is faster than the fixed one
because the polling workers never sleep; the fixed pool's 47–76 µs is the cost
of a real wake-up on this machine, far inside the guard's 1 ms bound. The
machine was not quiet for A (builds had just ended, load 2.0–6.1); both checks
are far from their bounds.

## C. 4 against 8 threads, spaced and back to back, under two governors

`batch_gap_bench --dist Poisson,LogNormal,GammaCDF` at nine sizes and gaps of 0,
2 ms and 20 ms (busy caller), `LIBSTATS_THREAD_COUNT` 4 and 8, two rounds, once
under `schedutil` and once under `performance` (the user switched the governor
and restored it). Screen locked, nothing else running; every process started
below a 1-minute load of 0.30 (`schedutil` 0.25, 0.27, 0.28, 0.27;
`performance` 0.24, 0.28, 0.25, 0.27; `run_<governor>.txt`). Of 324 cells, 12
(`schedutil`) and 16 (`performance`) differ by more than 1.2× between the
rounds, all PARALLEL; the largest are 2.50× (`schedutil`, Gamma CDF, 8 threads,
25,000, 20 ms) and 1.54× (`performance`). VECTORIZED agrees within 1.04× and
1.09×. The means below carry that.

PARALLEL as a fraction of VECTORIZED (mean of two rounds), and the smallest size
from which PARALLEL is at least 1.25× faster (ratio 0.80 or less) at every
larger size:

**`schedutil`**

| Row | Threads | Gap | 4,096 | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 | 50,000 | 100,000 | 200,000 | 1.25× from |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Poisson PDF | 4 | none | 0.43 | 0.33 | 0.30 | 0.30 | 0.30 | 0.29 | 0.28 | 0.27 | 0.27 | 4,096 |
| Poisson PDF | 8 | none | 0.49 | 0.35 | 0.34 | 0.33 | 0.32 | 0.31 | 0.29 | 0.28 | 0.27 | 4,096 |
| Poisson PDF | 4 | 2 ms | 1.44 | 1.21 | 1.15 | 1.08 | 1.04 | 0.99 | 0.87 | 0.83 | 0.72 | 200,000 |
| Poisson PDF | 8 | 2 ms | 1.29 | 1.03 | 0.91 | 0.87 | 0.84 | 0.77 | 0.74 | 0.36 | 0.28 | 25,000 |
| Poisson PDF | 4 | 20 ms | 1.38 | 1.21 | 1.18 | 1.10 | 1.02 | 0.98 | 0.89 | 0.84 | 0.81 | above 200,000 |
| Poisson PDF | 8 | 20 ms | 1.38 | 0.99 | 0.92 | 0.91 | 0.87 | 0.84 | 0.51 | 0.37 | 0.29 | 50,000 |
| LogNormal PDF | 4 | none | 0.80 | 0.58 | 0.48 | 0.40 | 0.37 | 0.34 | 0.28 | 0.27 | 0.26 | 4,096 |
| LogNormal PDF | 8 | none | 0.75 | 0.54 | 0.49 | 0.46 | 0.42 | 0.39 | 0.32 | 0.28 | 0.26 | 4,096 |
| LogNormal PDF | 4 | 2 ms | 2.89 | 1.86 | 1.82 | 1.42 | 1.38 | 1.26 | 1.01 | 0.87 | 0.82 | above 200,000 |
| LogNormal PDF | 8 | 2 ms | 1.63 | 1.70 | 1.44 | 1.21 | 1.44 | 1.19 | 0.87 | 0.80 | 0.57 | 100,000 |
| LogNormal PDF | 4 | 20 ms | 2.46 | 1.93 | 1.96 | 1.88 | 1.39 | 1.29 | 1.03 | 0.88 | 0.82 | above 200,000 |
| LogNormal PDF | 8 | 20 ms | 1.93 | 1.34 | 1.50 | 1.65 | 1.44 | 1.16 | 0.87 | 0.81 | 0.48 | 200,000 |
| Gamma CDF | 4 | none | 0.28 | 0.27 | 0.27 | 0.27 | 0.27 | 0.27 | 0.27 | 0.27 | 0.27 | 4,096 |
| Gamma CDF | 8 | none | 0.28 | 0.27 | 0.28 | 0.25 | 0.19 | 0.18 | 0.18 | 0.18 | 0.17 | 4,096 |
| Gamma CDF | 4 | 2 ms | 0.82 | 0.62 | 0.54 | 0.44 | 0.36 | 0.29 | 0.27 | 0.27 | 0.27 | 10,000 |
| Gamma CDF | 8 | 2 ms | 0.39 | 0.27 | 0.27 | 0.24 | 0.21 | 0.21 | 0.19 | 0.18 | 0.17 | 4,096 |
| Gamma CDF | 4 | 20 ms | 0.83 | 0.80 | 0.81 | 0.80 | 0.79 | 0.79 | 0.61 | 0.36 | 0.27 | 15,000 |
| Gamma CDF | 8 | 20 ms | 0.40 | 0.26 | 0.78 | 0.76 | 0.70 | 0.41 | 0.28 | 0.23 | 0.24 | 4,096 |

**`performance`**

| Row | Threads | Gap | 4,096 | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 | 50,000 | 100,000 | 200,000 | 1.25× from |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Poisson PDF | 4 | none | 0.42 | 0.33 | 0.30 | 0.30 | 0.30 | 0.29 | 0.28 | 0.27 | 0.27 | 4,096 |
| Poisson PDF | 8 | none | 0.48 | 0.35 | 0.34 | 0.33 | 0.32 | 0.31 | 0.29 | 0.28 | 0.24 | 4,096 |
| Poisson PDF | 4 | 2 ms | 0.69 | 0.51 | 0.49 | 0.47 | 0.41 | 0.38 | 0.32 | 0.29 | 0.28 | 4,096 |
| Poisson PDF | 8 | 2 ms | 0.74 | 0.43 | 0.38 | 0.36 | 0.34 | 0.33 | 0.30 | 0.28 | 0.33 | 4,096 |
| Poisson PDF | 4 | 20 ms | 0.80 | 0.52 | 0.49 | 0.44 | 0.41 | 0.45 | 0.32 | 0.29 | 0.28 | 4,096 |
| Poisson PDF | 8 | 20 ms | 0.75 | 0.49 | 0.46 | 0.43 | 0.34 | 0.39 | 0.30 | 0.29 | 0.25 | 4,096 |
| LogNormal PDF | 4 | none | 0.72 | 0.46 | 0.48 | 0.39 | 0.36 | 0.35 | 0.28 | 0.27 | 0.26 | 4,096 |
| LogNormal PDF | 8 | none | 0.75 | 0.54 | 0.50 | 0.47 | 0.41 | 0.39 | 0.32 | 0.29 | 0.27 | 4,096 |
| LogNormal PDF | 4 | 2 ms | 1.51 | 0.88 | 0.69 | 0.62 | 0.60 | 0.54 | 0.40 | 0.33 | 0.29 | 12,500 |
| LogNormal PDF | 8 | 2 ms | 1.60 | 0.81 | 0.75 | 0.68 | 0.56 | 0.51 | 0.41 | 0.36 | 0.27 | 12,500 |
| LogNormal PDF | 4 | 20 ms | 1.58 | 0.91 | 0.83 | 0.76 | 0.63 | 0.54 | 0.40 | 0.33 | 0.30 | 15,000 |
| LogNormal PDF | 8 | 20 ms | 1.65 | 0.83 | 0.76 | 0.67 | 0.55 | 0.48 | 0.35 | 0.30 | 0.27 | 12,500 |
| Gamma CDF | 4 | none | 0.27 | 0.27 | 0.27 | 0.27 | 0.27 | 0.27 | 0.27 | 0.27 | 0.27 | 4,096 |
| Gamma CDF | 8 | none | 0.28 | 0.27 | 0.25 | 0.25 | 0.21 | 0.18 | 0.18 | 0.18 | 0.17 | 4,096 |
| Gamma CDF | 4 | 2 ms | 0.29 | 0.28 | 0.28 | 0.28 | 0.27 | 0.27 | 0.27 | 0.27 | 0.26 | 4,096 |
| Gamma CDF | 8 | 2 ms | 0.28 | 0.24 | 0.24 | 0.23 | 0.21 | 0.21 | 0.24 | 0.18 | 0.17 | 4,096 |
| Gamma CDF | 4 | 20 ms | 0.29 | 0.28 | 0.28 | 0.28 | 0.27 | 0.27 | 0.27 | 0.27 | 0.27 | 4,096 |
| Gamma CDF | 8 | 20 ms | 0.28 | 0.24 | 0.24 | 0.23 | 0.19 | 0.24 | 0.25 | 0.25 | 0.25 | 4,096 |

8 threads against 4, forced PARALLEL time (below 1: 8 is faster):

**`schedutil`**

| Row | Gap | 4,096 | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 | 50,000 | 100,000 | 200,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Poisson PDF | none | 1.13 | 1.06 | 1.13 | 1.11 | 1.06 | 1.05 | 1.05 | 1.04 | 1.02 |
| Poisson PDF | 2 ms | 0.90 | 0.85 | 0.79 | 0.80 | 0.81 | 0.78 | 0.85 | 0.44 | 0.39 |
| Poisson PDF | 20 ms | 1.00 | 0.82 | 0.77 | 0.82 | 0.85 | 0.85 | 0.58 | 0.44 | 0.36 |
| LogNormal PDF | none | 0.94 | 0.92 | 1.02 | 1.16 | 1.14 | 1.13 | 1.14 | 1.06 | 1.03 |
| LogNormal PDF | 2 ms | 0.57 | 0.91 | 0.79 | 0.84 | 1.03 | 0.95 | 0.86 | 0.92 | 0.70 |
| LogNormal PDF | 20 ms | 0.78 | 0.68 | 0.76 | 0.87 | 1.04 | 0.90 | 0.85 | 0.92 | 0.59 |
| Gamma CDF | none | 1.02 | 1.01 | 1.02 | 0.91 | 0.72 | 0.67 | 0.66 | 0.65 | 0.66 |
| Gamma CDF | 2 ms | 0.48 | 0.44 | 0.50 | 0.55 | 0.59 | 0.74 | 0.69 | 0.66 | 0.66 |
| Gamma CDF | 20 ms | 0.48 | 0.32 | 0.97 | 0.95 | 0.89 | 0.51 | 0.46 | 0.63 | 0.92 |

**`performance`**

| Row | Gap | 4,096 | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 | 50,000 | 100,000 | 200,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Poisson PDF | none | 1.16 | 1.07 | 1.12 | 1.11 | 1.06 | 1.05 | 1.04 | 1.03 | 0.91 |
| Poisson PDF | 2 ms | 1.07 | 0.84 | 0.79 | 0.77 | 0.84 | 0.88 | 0.93 | 0.97 | 1.20 |
| Poisson PDF | 20 ms | 0.98 | 0.98 | 0.97 | 1.00 | 0.85 | 0.90 | 0.93 | 0.98 | 0.91 |
| LogNormal PDF | none | 1.04 | 1.16 | 1.02 | 1.16 | 1.13 | 1.12 | 1.14 | 1.06 | 1.03 |
| LogNormal PDF | 2 ms | 1.07 | 0.91 | 1.09 | 1.13 | 0.97 | 0.97 | 1.02 | 1.15 | 0.92 |
| LogNormal PDF | 20 ms | 1.05 | 0.91 | 0.91 | 0.88 | 0.88 | 0.89 | 0.87 | 0.92 | 0.92 |
| Gamma CDF | none | 1.02 | 1.01 | 0.92 | 0.92 | 0.78 | 0.66 | 0.66 | 0.66 | 0.66 |
| Gamma CDF | 2 ms | 0.96 | 0.86 | 0.87 | 0.83 | 0.76 | 0.79 | 0.91 | 0.66 | 0.66 |
| Gamma CDF | 20 ms | 0.98 | 0.86 | 0.84 | 0.84 | 0.71 | 0.88 | 0.93 | 0.94 | 0.94 |

The same cell under `schedutil` over `performance` (time; above 1:
`schedutil` is slower):

| Row | Strategy | Gap | 4,096 | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 | 50,000 | 100,000 | 200,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Poisson PDF | VECTORIZED | none | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Poisson PDF | VECTORIZED | 2 ms | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Poisson PDF | VECTORIZED | 20 ms | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Poisson PDF | PARALLEL, 4 | none | 1.03 | 1.01 | 1.00 | 1.00 | 1.01 | 1.00 | 1.00 | 1.00 | 1.00 |
| Poisson PDF | PARALLEL, 4 | 2 ms | 2.07 | 2.37 | 2.36 | 2.32 | 2.53 | 2.60 | 2.70 | 2.80 | 2.57 |
| Poisson PDF | PARALLEL, 4 | 20 ms | 1.72 | 2.33 | 2.41 | 2.52 | 2.50 | 2.18 | 2.75 | 2.86 | 2.88 |
| Poisson PDF | PARALLEL, 8 | none | 1.00 | 1.00 | 1.01 | 1.00 | 1.01 | 1.00 | 1.00 | 1.00 | 1.13 |
| Poisson PDF | PARALLEL, 8 | 2 ms | 1.75 | 2.41 | 2.37 | 2.41 | 2.44 | 2.30 | 2.45 | 1.27 | 0.84 |
| Poisson PDF | PARALLEL, 8 | 20 ms | 1.76 | 1.95 | 1.93 | 2.08 | 2.50 | 2.06 | 1.70 | 1.28 | 1.15 |
| LogNormal PDF | VECTORIZED | none | 1.00 | 1.01 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| LogNormal PDF | VECTORIZED | 2 ms | 1.00 | 1.00 | 1.00 | 1.01 | 1.02 | 1.00 | 1.01 | 1.00 | 1.00 |
| LogNormal PDF | VECTORIZED | 20 ms | 1.00 | 1.00 | 1.01 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| LogNormal PDF | PARALLEL, 4 | none | 1.12 | 1.27 | 1.00 | 1.00 | 1.00 | 0.99 | 1.01 | 1.00 | 1.00 |
| LogNormal PDF | PARALLEL, 4 | 2 ms | 1.92 | 2.12 | 2.64 | 2.32 | 2.34 | 2.33 | 2.53 | 2.68 | 2.80 |
| LogNormal PDF | PARALLEL, 4 | 20 ms | 1.56 | 2.11 | 2.39 | 2.48 | 2.21 | 2.40 | 2.55 | 2.69 | 2.76 |
| LogNormal PDF | PARALLEL, 8 | none | 1.00 | 1.00 | 1.00 | 1.00 | 1.01 | 1.01 | 1.00 | 1.00 | 0.99 |
| LogNormal PDF | PARALLEL, 8 | 2 ms | 1.02 | 2.14 | 1.91 | 1.72 | 2.48 | 2.27 | 2.13 | 2.13 | 2.13 |
| LogNormal PDF | PARALLEL, 8 | 20 ms | 1.16 | 1.58 | 1.98 | 2.46 | 2.61 | 2.42 | 2.50 | 2.68 | 1.77 |
| Gamma CDF | VECTORIZED | none | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Gamma CDF | VECTORIZED | 2 ms | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| Gamma CDF | VECTORIZED | 20 ms | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Gamma CDF | PARALLEL, 4 | none | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.01 | 1.00 |
| Gamma CDF | PARALLEL, 4 | 2 ms | 2.81 | 2.25 | 1.92 | 1.58 | 1.31 | 1.07 | 1.00 | 0.99 | 1.00 |
| Gamma CDF | PARALLEL, 4 | 20 ms | 2.85 | 2.89 | 2.87 | 2.89 | 2.91 | 2.93 | 2.26 | 1.35 | 1.00 |
| Gamma CDF | PARALLEL, 8 | none | 1.00 | 1.00 | 1.10 | 0.99 | 0.92 | 1.02 | 1.00 | 1.00 | 1.00 |
| Gamma CDF | PARALLEL, 8 | 2 ms | 1.40 | 1.14 | 1.11 | 1.06 | 1.02 | 1.00 | 0.76 | 0.98 | 1.00 |
| Gamma CDF | PARALLEL, 8 | 20 ms | 1.41 | 1.09 | 3.32 | 3.29 | 3.65 | 1.71 | 1.12 | 0.90 | 0.98 |

1. **A runbook stop condition is met under `schedutil`, on 4 threads only**:
   LogNormal PDF at 25,000 is 1.26× (2 ms) and 1.29× (20 ms) slower under
   PARALLEL than under VECTORIZED. On 8 threads the same cells read 1.19 and
   1.16; under `performance` 0.54 at either gap and 0.51 and 0.48 on 8. Back
   to back the cell reads 0.34–0.39 under both governors.
2. **The gap's cost on this machine is the governor's.** VECTORIZED does not
   move between the governors (0.99–1.02 in every cell: the busy caller keeps
   its own core at the full clock), and neither does PARALLEL back to back
   (0.92–1.13, one cell at 1.27). After a gap, PARALLEL under `schedutil`
   takes 1.6–2.8× the time it takes under `performance` on the two cheap rows
   from 10,000 to 50,000, which is the 3.5-to-1.2 GHz ratio the
   2026-11-23 `pool_wake_bench` run found for woken workers. On Gamma CDF the
   factor fades as the call gets long enough for the clock to come up: 4
   threads at 2 ms, 2.81× at 4,096 and 1.00 from 50,000; at 20 ms it holds at
   2.85–2.93× to 25,000.
3. **The spaced crossover at the 1.25× margin, 2 ms gap.** `schedutil`: Poisson
   PDF 200,000 (4 threads) and 25,000 (8); LogNormal PDF above 200,000 (4) and
   100,000 (8); Gamma CDF 10,000 (4) and 4,096 (8). `performance`: Poisson PDF
   and Gamma CDF 4,096 at either count, LogNormal PDF 12,500. Back to back
   every row reads 4,096 under both.
4. **20 ms is worse than 2 ms under `schedutil`** on 8 threads (Poisson 25,000
   → 50,000, LogNormal 100,000 → 200,000) and on Gamma CDF at 4 (10,000 →
   15,000); under `performance` the two gaps read nearly alike. K's gap cost was
   complete by 2 ms; here the clock keeps falling.
5. **8 against 4 threads.** After a gap under `schedutil`, 8 are faster on
   every row from 10,000 up (0.32–0.97, two cells at 1.03 and 1.04): Poisson
   0.36–0.44 from 100,000, Gamma CDF 0.44–0.74 at 2 ms. Back to back, 4 are
   level or ahead on the two cheap rows under both governors (8 threads at
   0.91–1.16 of the 4-thread time, above 1 in 33 of 36 cells), and Gamma CDF
   favours 8 from 20,000 (0.65–0.78). Under
   `performance` after a gap the two counts are closer (0.66–1.20, 8 ahead in most cells).
6. **One reading not explained by the trace**: `schedutil`, Gamma CDF, 8
   threads, 20 ms: 0.26 at 10,000, then 0.78, 0.76 and 0.70 at 12,500–20,000,
   in both rounds. Under `performance` those cells read 0.19–0.24.

What it decides: on I the size of the spaced crossover is set by the governor,
not by the pool. Thresholds measured at a 2 ms gap under `schedutil`, which is
what an unprivileged process on this machine gets, put the two cheap rows at
25,000–200,000 or beyond; the same build under `performance` puts them at
4,096–12,500. 8 threads are the better count wherever a gap is present.

## D. The trace

`trace/README.md`.

## Not covered

`--init` and `--auto` pool states; `pool_wake_bench`; the trace under
`performance` (the runbook asks for `schedutil` only); ThreadSanitizer (Linux
is CI's). Files: `afk_run.sh.txt` (the session: builds, L1, A, then the quiet
part), `i_proto_run.sh.txt` (C and D), `analyze_c.py.txt` (the tables;
`analysis_<governor>.txt` is its output, with ns per element), `session.txt`
(the session's log: its first run skipped the quiet part on a wrong check of
ctest's summary line, the second ran it).
