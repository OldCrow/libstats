# Kaby Lake: the pool prototype — guards, ThreadSanitizer, and 4 against 8 threads

2026-11-28, MacBook Pro 14,1 (i7-7820HQ, 4 cores / 8 threads, AVX2+FMA),
macOS 13.7.8, AppleClang 15, `proto/v3.0.0-pool-wake` at `0b14ac9` (code
`974704a`), Release, corvus v1.2.0 as the prototype pins it. This is K's
sitting of the dev branch's `PLAN.md`, "Prototype sitting — runbook" (parts A,
B and C). AC power, low-power mode off (`environment.txt`, `pmset -g`).

## L1 on the prototype

0 warnings; `system_inspector --quick`: 8 logical cores, AVX2; correctness
137/137 (`l1_ctest_summary.txt`).

## A. The guards, unfixed and fixed (`guards/`)

Five runs of each. Unfixed is the guard file compiled against the dev branch's
library at `4cf2fb0` (no pool change; the library's own flags); fixed is the
prototype's `test_pool_idle_wake_guards`.

| | `IdleProcessBurnsNoCpu` | `SubmitWakesAWorker` |
|---|---|---|
| unfixed | **fails 5/5**: 2.98–3.03 s of CPU in 2 s idle, both checks | passes 5/5 (median wake 26 µs) |
| fixed | passes 5/5: 0.04–0.10 ms of CPU, 0 idle worker passes | passes 5/5 (median wake 9–12 µs) |

As the guard file predicts for macOS: the idle guard fails unfixed, and the
latency guard, which targets the Windows timer tick, passes either way.

## B. ThreadSanitizer (`tsan_ctest.txt`)

A separate RelWithDebInfo build with `-fsanitize=thread` (0 warnings; the
fetched corvus is built without it, by design). `test_concurrency_stress`,
`test_work_stealing_pool`, `test_thread_pool`,
`test_thread_pool_count_override` and `test_pool_idle_wake_guards`: 5/5 pass,
**no ThreadSanitizer report** (the stress suite took 402 s).

## C. 4 against 8 threads, spaced and back to back

`batch_gap_bench --dist Poisson,LogNormal,GammaCDF` at nine sizes and gaps of
0, 2 ms and 20 ms (busy caller), `LIBSTATS_THREAD_COUNT` 4 and 8, two rounds.
Screen locked; every process started below a 1-minute load of 2.0 (1.91, 1.92,
1.92, 1.91; `run.txt`). No process was suspended. Of 324 cells, 16 differ by
more than 1.2× between the rounds, the largest 1.49× (Gamma CDF, 8 threads,
50,000, back to back); the means below carry that.

PARALLEL as a fraction of VECTORIZED (mean of two rounds), and the smallest size
from which PARALLEL is at least 1.25× faster (ratio 0.80 or less) at every
larger size:

| Row | Threads | Gap | 4,096 | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 | 50,000 | 100,000 | 200,000 | 1.25× from |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Poisson PDF | 4 | none | 0.64 | 0.49 | 0.48 | 0.44 | 0.42 | 0.43 | 0.39 | 0.40 | 0.37 | 4,096 |
| Poisson PDF | 8 | none | 0.62 | 0.43 | 0.39 | 0.39 | 0.36 | 0.44 | 0.30 | 0.29 | 0.26 | 4,096 |
| Poisson PDF | 4 | 2 ms | 1.25 | 0.85 | 0.72 | 0.63 | 0.53 | 0.51 | 0.42 | 0.37 | 0.31 | 12,500 |
| Poisson PDF | 8 | 2 ms | 1.31 | 0.72 | 0.67 | 0.58 | 0.45 | 0.42 | 0.38 | 0.26 | 0.23 | 10,000 |
| Poisson PDF | 4 | 20 ms | 1.27 | 1.04 | 0.67 | 0.62 | 0.53 | 0.53 | 0.42 | 0.37 | 0.34 | 12,500 |
| Poisson PDF | 8 | 20 ms | 1.31 | 0.69 | 0.58 | 0.60 | 0.45 | 0.47 | 0.36 | 0.29 | 0.27 | 10,000 |
| LogNormal PDF | 4 | none | 1.26 | 0.64 | 0.64 | 0.50 | 0.45 | 0.45 | 0.37 | 0.34 | 0.30 | 10,000 |
| LogNormal PDF | 8 | none | 1.32 | 0.75 | 0.67 | 0.62 | 0.50 | 0.46 | 0.33 | 0.27 | 0.28 | 10,000 |
| LogNormal PDF | 4 | 2 ms | 2.70 | 2.09 | 1.38 | 1.31 | 1.03 | 0.86 | 0.61 | 0.44 | 0.34 | 50,000 |
| LogNormal PDF | 8 | 2 ms | 2.78 | 1.55 | 1.51 | 1.37 | 1.08 | 0.95 | 0.58 | 0.41 | 0.32 | 50,000 |
| LogNormal PDF | 4 | 20 ms | 2.76 | 2.09 | 1.44 | 1.18 | 0.91 | 0.83 | 0.61 | 0.42 | 0.39 | 50,000 |
| LogNormal PDF | 8 | 20 ms | 2.73 | 1.65 | 1.52 | 1.28 | 1.01 | 0.87 | 0.55 | 0.33 | 0.25 | 50,000 |
| Gamma CDF | 4 | none | 0.33 | 0.43 | 0.34 | 0.33 | 0.33 | 0.32 | 0.31 | 0.29 | 0.27 | 4,096 |
| Gamma CDF | 8 | none | 0.34 | 0.28 | 0.26 | 0.25 | 0.21 | 0.25 | 0.23 | 0.18 | 0.19 | 4,096 |
| Gamma CDF | 4 | 2 ms | 0.38 | 0.45 | 0.33 | 0.33 | 0.32 | 0.32 | 0.30 | 0.29 | 0.28 | 4,096 |
| Gamma CDF | 8 | 2 ms | 0.36 | 0.31 | 0.40 | 0.28 | 0.25 | 0.29 | 0.21 | 0.19 | 0.18 | 4,096 |
| Gamma CDF | 4 | 20 ms | 0.38 | 0.47 | 0.34 | 0.34 | 0.31 | 0.31 | 0.31 | 0.30 | 0.28 | 4,096 |
| Gamma CDF | 8 | 20 ms | 0.37 | 0.31 | 0.36 | 0.30 | 0.25 | 0.21 | 0.20 | 0.19 | 0.18 | 4,096 |

8 threads against 4, forced PARALLEL time (below 1: 8 is faster):

| Row | Gap | 4,096 | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 | 50,000 | 100,000 | 200,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Poisson PDF | none | 0.99 | 0.89 | 0.81 | 0.91 | 0.86 | 1.04 | 0.77 | 0.75 | 0.70 |
| Poisson PDF | 2 ms | 1.06 | 0.84 | 0.91 | 0.94 | 0.86 | 0.82 | 0.91 | 0.72 | 0.76 |
| Poisson PDF | 20 ms | 1.05 | 0.69 | 0.91 | 1.00 | 0.87 | 0.95 | 0.91 | 0.83 | 0.86 |
| LogNormal PDF | none | 1.08 | 1.17 | 1.03 | 1.22 | 1.08 | 0.97 | 0.86 | 0.78 | 0.87 |
| LogNormal PDF | 2 ms | 1.03 | 0.74 | 1.07 | 1.03 | 1.02 | 1.06 | 0.91 | 0.94 | 0.93 |
| LogNormal PDF | 20 ms | 1.01 | 0.78 | 1.05 | 1.04 | 1.08 | 0.99 | 0.92 | 0.92 | 0.68 |
| Gamma CDF | none | 0.95 | 0.65 | 0.76 | 0.77 | 0.68 | 0.80 | 0.75 | 0.61 | 0.68 |
| Gamma CDF | 2 ms | 0.97 | 0.67 | 1.20 | 0.85 | 0.77 | 0.95 | 0.69 | 0.66 | 0.66 |
| Gamma CDF | 20 ms | 0.98 | 0.68 | 1.04 | 0.88 | 0.75 | 0.68 | 0.64 | 0.61 | 0.61 |

1. **The spaced crossover at the 1.25× margin, 2 ms gap**: Poisson PDF 12,500
   at 4 threads and 10,000 at 8; LogNormal PDF 50,000 at either; Gamma CDF at
   or below 4,096, the smallest size measured. Back to back they are 4,096,
   10,000 and 4,096. So sleeping workers move the cheap and middle rows' gates
   up by 2.5–3× and 5×, and leave the costly row where it was.
2. **20 ms reads as 2 ms** on every row: the cost of a gap is complete by 2 ms
   here, as L7 found on this machine (from about 1 ms).
3. **8 threads are faster than 4 from 50,000 up on every row and gap**
   (0.61–0.94 of the time), and from 10,000 up on Gamma CDF (0.61–0.95, except
   1.04 and 1.20 at 12,500). Between 10,000 and 25,000, 8 threads are mostly
   faster on Poisson (0.69–1.04) and level or slower on LogNormal (0.74–1.22,
   1.03–1.22 back to back).
4. **At 4,096 PARALLEL is not VECTORIZED here**: it forks (Gamma CDF 0.33–0.38,
   LogNormal 1.26–2.78). Z read the two equal at that size.

What it decides: on hyper-threaded macOS one thread count is not right at every
size, as on Z; 8 wins wherever PARALLEL is worth choosing at the 2 ms gate on
the cheap and middle rows (from 50,000), and 4 is never clearly better past
25,000.

## Not covered

`--init` and `--auto` pool states; `pool_wake_bench`; pinning (macOS
treats affinity as a hint). Files: `quiet_run.sh.txt` (the run),
`chain.sh.txt` (started it after the TSan run ended).
