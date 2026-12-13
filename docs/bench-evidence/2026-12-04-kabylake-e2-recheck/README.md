# Kaby Lake: E2 stage 2, first step — the caller's back-to-back cost under the batch wake

2026-12-04 UTC (2026-12-03 local), MacBook Pro 14,1 (i7-7820HQ, 4 cores / 8
threads, AVX2+FMA), macOS 13.7.8, AppleClang 15, Release. Prototype at
`bbb1e20`: the library with `ThreadPool::submitBatch` (`9351aef`), rebuilt for
this run, and `tools/bench/sched_probe.cpp` with `SCHED_WAKE`. Screen locked,
`caffeinate -i -m -s` held; every process started below a 1-minute load of
2.0 (`run.txt`: 1.56–1.99).

**The question** (dev's `PLAN.md`, E2 stage 2, "Added from stage 0" (1)):
K's caller taking part cost up to 1.24× back to back on Gamma CDF in E1 and
stage 0, partly through the workers' late start while it keeps its CPU. Does
the one-operation wake remove that cost? If so, gate (a) (the caller always
takes part) is enough.

**Method.** `k_recheck_run.sh.txt`: `sched_probe` at 8 threads, Gamma CDF
15,000 and 20,000, gap 0, rules `vec`, `even`, `guided` (the caller takes
part) and `guidedNC` (it waits), under `SCHED_WAKE=loop` (one `submitVoid`
per helper) and `batch` (one `submitBatch`), one process per wake; four rounds,
the wake order alternating (loop first in rounds 1 and 3); each process
followed by a traced pass of `guided` and `guidedNC`.

**Correctness.** All 96 rows, timed and traced, bit-identical to `vec`.

## 1. The cost remains, and the batch wake makes it larger

Median ns per element per round (rounds 1–4), and the mean:

| Size | Wake | vec | even | guided | guidedNC | guided ÷ guidedNC per round (ratio of means) |
|---|---|---|---|---|---|---|
| 15,000 | loop | 296.0 | 79.8 | 68.6, 88.4, 94.5, 67.4 (79.7) | 59.7, 66.5, 81.5, 59.7 (66.9) | 1.15, 1.33, 1.16, 1.13 (1.19) |
| 15,000 | batch | 304.5 | 68.9 | 87.5, 92.2, 87.5, 87.5 (88.7) | 59.9, 92.8, 59.6, 59.7 (68.0) | 1.46, 0.99, 1.47, 1.47 (1.30) |
| 20,000 | loop | 301.9 | 77.7 | 76.0, 80.2, 80.7, 68.4 (76.3) | 60.4, 79.4, 79.9, 58.7 (69.6) | 1.26, 1.01, 1.01, 1.17 (1.10) |
| 20,000 | batch | 295.0 | 67.4 | 86.2, 79.0, 86.1, 85.6 (84.2) | 64.7, 83.0, 59.4, 59.2 (66.6) | 1.33, 0.95, 1.45, 1.45 (1.27) |

- **Under the loop wake the cost is as before**: 1.01–1.33 (means 1.10 and
  1.19), E1's and stage 0's range.
- **Under the batch wake it is 1.33–1.47 in three of four rounds.** `guided`
  reads 85.6–87.5 in those rounds, almost the same number every time, while
  `guidedNC` reads 59.2–64.7, with `even` the fastest cells of the run. Round 2's batch
  process was slow throughout (`even` 90–96, `guidedNC` 83–93), and there
  the two rules are level.
- Without the caller, the batch wake is at least as good as the loop
  (`guidedNC` 59.2–64.7 in rounds 1, 3 and 4, against 58.7–81.5 under
  the loop over all four).

## 2. Why: with the batch wake and the caller working, only four threads run

Trace, `guided` under the batch wake, rounds 3 and 4 (both sizes):

| | guided, batch, r3–r4 | guidedNC, batch, r3–r4 | guided, batch, r1–r2 | guided, loop, r1–r4 |
|---|---|---|---|---|
| Runners (caller included) | 4 | 8 | 6–8 | 5–8 |
| Caller's share | 24.6–24.7% | — | 12.5–17.5% | 13.2–24.3% |
| ns per element in pieces | 323–333 | 409–411 | 365–411 | 331–421 |
| First worker starts (µs) | 45–48 | 7.1–8.2 | 18–36 | 25–49 |
| Last worker starts (µs) | 1,202–1,612 | 770–1,088 | 1,032–1,434 | 877–1,311 |
| Last piece ends (µs) | 1,293–1,716 | 885–1,211 | 1,146–1,608 | 1,000–1,458 |
| Submit (µs) | 3.5 | 3.7–4.0 | 4.6–8.2 | 7.6–25.0 |

- **In the stable state the caller and three workers run, one per core.**
  Their pieces run at 323–333 ns per element, against 409–411 when eight
  threads share four cores' hyperthreads; four threads at 330 do about 0.62
  of eight at 410, which roughly fits `guided`'s 1.46× (87.5 against 59.7). The other
  four woken helpers start only as the work runs out (the last at 1.2–1.6 ms),
  and the caller does a quarter of the elements.
- **Without the caller, all eight start at once**: the first worker 7–8 µs
  in, eight runners. The batch wake is fastest when the caller blocks.
- **The loop wake spreads the wakes out** (one `notify_one` per helper, 7.6–25.9
  µs in all), and 5–8 threads run. A reading that fits, not traced (the probe
  does not record the CPU on Intel): after one `notify_all` from a caller
  that keeps running, macOS gives the woken threads the idle physical cores
  and leaves the hyperthread siblings idle until the woken threads block or
  finish.
- **The submit itself is cheap under the batch wake**: 3.5–8.2 µs against
  7.6–25.9 under the loop.

## For step 5

- **Gate (a) is not enough on K**: with the batch wake, the wake the library
  will use, the caller taking part costs 1.33–1.47× back to back on the
  costly row (3 of 4 rounds), more than under the loop. So the
  runbook's next item applies, **the fine gap sweep** on K (busy gaps of 0,
  50, 100, 250 and 500 µs and 1 ms, I as the check), run under the batch
  wake.
- **The cause is how the caller hands out the work, not the wake's cost**, so
  an implementation choice may remove it before any threshold is needed: for
  example the caller waking with the batch and then blocking until the first
  worker claims a piece, or the caller joining only after its helpers have
  started. That is a design question [OPEN, user]; this run does not test it.
- I, M and Z run the same cells as controls (runbook).
- Not covered: which CPUs the four runners used (no CPU tag on Intel); gaps
  other than 0.
