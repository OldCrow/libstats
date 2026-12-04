# Kaby Lake: E2 stage 2 — the caller joining after its first helper starts (`guidedJ`)

2026-12-04 UTC (2026-12-03 local), MacBook Pro 14,1 (i7-7820HQ, 4 cores / 8
threads, AVX2+FMA), macOS 13.7.8, AppleClang 15, Release. Library at `b4ac05b`
(with `submitBatch`); probe `tools/bench/sched_probe.cpp` with the `J` suffix
added in this commit (the run directory's `-dirty` tag; `environment.txt` has
the binary's hash). Screen locked, `caffeinate -i -m -s` held; every process
started below a 1-minute load of 2.0 (`run.txt`: 1.78–1.99).

**The question.** K's re-check (`../2026-12-04-kabylake-e2-recheck/`) found
the caller taking part (`guided`) 1.33–1.47× slower than the caller waiting
(`guidedNC`) back to back on Gamma CDF under the batch wake: a caller that
keeps its CPU after one `notify_all` leaves only four threads running. Does a
caller that **blocks until its first helper enters the job, then claims**
(`guidedJ`) remove that cost while still taking part?

**Method.** `k_join_run.sh.txt` (the re-check's script with `guidedJ` added;
the portable version is `tools/bench/e2_join_run.sh`): 8 threads, Gamma CDF
15,000 and 20,000, gap 0, rules `vec`, `even`, `guided`, `guidedNC`, `guidedJ`,
under `SCHED_WAKE=loop` and `batch`; four rounds, the wake order alternating;
each process followed by a traced pass of the three B rules. `guidedJ` blocks
on the job's condition variable; the first worker to enter wakes it (one lock
per call).

**Correctness.** All 128 rows, timed and traced, bit-identical to `vec`.

## 1. `guidedJ` reads as `guidedNC`; `guided` keeps its cost

Median ns per element, mean of four rounds; ratios per round (ratio of means):

| Size | Wake | vec | even | guided | guidedNC | guidedJ | guided ÷ NC | guidedJ ÷ NC |
|---|---|---|---|---|---|---|---|---|
| 15,000 | loop | 302.6 | 61.0 | 67.9 | 60.0 | 60.5 | 1.08–1.16 (1.13) | 1.00–1.03 (1.01) |
| 15,000 | batch | 306.5 | 74.9 | 86.8 | 61.3 | 62.5 | 1.34–1.46 (1.42) | 0.97–1.07 (1.02) |
| 20,000 | loop | 294.4 | 64.2 | 67.1 | 60.3 | 59.9 | 1.06–1.18 (1.11) | 0.94–1.02 (0.99) |
| 20,000 | batch | 306.5 | 71.2 | 81.5 | 59.1 | 62.5 | 1.17–1.46 (1.38) | 1.05–1.07 (1.06) |

- **The re-check reproduces**: `guided` under the batch wake 85.1–87.3 in 7 of
  8 round-cells, 1.34–1.46× `guidedNC`.
- **`guidedJ` is level with `guidedNC`**: 0.94–1.07 in every round-cell, under
  either wake. Its medians are 59.0–65.4; its 90th percentiles 64–85 against
  `guidedNC`'s 62–78 and `guided`'s 86–102.
- The one consistent residue is 20,000 under the batch wake, 1.05–1.07; in the
  trace `guidedJ` under the batch wake has 7 runners in 5 of 8 cells (both
  sizes), one woken helper finding no piece, which may be part of it.

## 2. Trace: the late join lets every worker start

Gamma CDF, medians over the traced calls, both sizes, four rounds:

| | guided | guidedNC | guidedJ |
|---|---|---|---|
| First worker starts, loop (µs) | 37–49 | 14–22 | 12.7–14.7 |
| First worker starts, batch (µs) | 34–51 | 8.4–10.9 | 8.3–10.1 |
| Runners, loop | 6–8 | 7–8 | 8 |
| Runners, batch | 4 in 5 of 8 cells, else 6–7 | 8 | 7–8 |
| Caller's share | 13.7–24.7% | — | 12.2–13.0% |
| Caller / worker ns per element in pieces | 329–415 / 324–408 | — / 406–414 | 406–413 / 393–411 |

- **Blocking until a helper enters is enough**: the first worker starts as
  soon as when the caller does not take part at all (8–10 µs under the batch
  wake), and all eight threads run. The four-runner state does not occur.
- **On K the caller's share buys nothing**: its pieces run at the workers'
  speed, so `guidedJ` matches `guidedNC` rather than beating it. Where a busy
  caller has a head start (I: up to 3× after a busy 20 ms gap), `guidedJ`
  keeps the caller's share and `guidedNC` gives it up; that is I's test.
- **The wait costs no wake-up on K**: the caller blocks for the first worker's
  8–15 µs, which it would otherwise spend delaying that worker.

## For step 5

- **On K, `guidedJ` removes the caller's back-to-back cost under both
  wakes** (0.94–1.07 of `guidedNC`, against `guided`'s 1.06–1.46). If I keeps
  its gain under `guidedJ`, the caller can always take part with the late
  join, and no threshold (the fine gap sweep) is needed.
- **I next**, with `tools/bench/e2_join_run.sh` at `G=0,2000,20000` (busy
  gaps; I's 3× is after a busy 20 ms) under `schedutil`; M and Z as
  controls at gap 0 (runbook in dev's `PLAN.md`).
- Not covered: gaps other than 0 on K; sleeping gaps; cheap rows, where the
  caller's wait for a helper may cost more than it saves (stage 2's floor
  rules decide when no helper is woken at all).
