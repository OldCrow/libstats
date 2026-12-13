# Ivy Bridge: E2 stage 2 — the caller joining after its first helper starts (`guidedJ`)

2026-12-04 UTC (2026-12-03 local), MacBook Pro 9,1 (i7-3820QM, 4 cores / 8
threads, AVX, no AVX2, no FMA), Linux Mint 22.3, kernel 7.0.0-44, GCC 13.3,
Release. `intel_cpufreq` in passive mode, governor `schedutil`. Library and
probe at `c9687ce` (with `submitBatch` and the `J` suffix; build and command in
`launch.txt`; correctness suite 137/137 with the five `ThreadPoolSubmitBatch`
tests). Claude closed, screen locked. Every process started below a 1-minute
load of 0.30 (`run.txt`: 0.04–0.28).

**The question** (dev's `PLAN.md`, the late-join runbook under E2 stage 2).
On K, `guidedJ` (the caller wakes its helpers, blocks until the first enters
the job, then claims) removed the caller's back-to-back cost. Does it keep
I's gain over `guidedNC` after a busy gap, which E1 and stage 0 found at
0.33–0.39 after 20 ms and 0.87–0.93 after 2 ms with `guided`?

**Method.** `e2_join_run.sh.txt` with `T=8 MAX_LOAD=0.30 G=0,2000,20000`:
Gamma CDF 15,000 and 20,000, busy gaps 0, 2 and 20 ms, rules `vec`, `even`,
`guided`, `guidedNC`, `guidedJ`, under `SCHED_WAKE=loop` and `batch`; four
rounds, the wake order alternating; each process followed by a traced pass of
the three B rules.

**Correctness.** All 240 timed and 144 traced rows bit-identical to `vec`.

## 1. `guidedJ` keeps I's gain at every gap, under both wakes

Median ns per element, mean of four rounds; ratios per round, ratio of means
in brackets. The rounds agree to within 1% in most cells; `guidedNC` after a
busy 20 ms is the widest (406–476).

| Size | Gap | Wake | vec | even | guided | guidedNC | guidedJ | guided ÷ NC | guidedJ ÷ NC |
|---|---|---|---|---|---|---|---|---|---|
| 15,000 | 0 | loop | 780 | 214 | 151.1 | 143.5 | 151.5 | 1.05 (1.05) | 1.05–1.06 (1.06) |
| 15,000 | 0 | batch | 780 | 205 | 143.3 | 143.1 | 142.6 | 1.00–1.01 (1.00) | 1.00 (1.00) |
| 15,000 | 2 ms | loop | 780 | 181 | 147.6 | 170.1 | 147.4 | 0.86–0.87 (0.87) | 0.87 (0.87) |
| 15,000 | 2 ms | batch | 780 | 193 | 148.0 | 169.8 | 146.7 | 0.87 (0.87) | 0.86–0.87 (0.86) |
| 15,000 | 20 ms | loop | 780 | 591 | 154.3 | 468.0 | 155.1 | 0.33 (0.33) | 0.33–0.34 (0.33) |
| 15,000 | 20 ms | batch | 780 | 586 | 173.3 | 471.2 | **154.5** | 0.36–0.37 (0.37) | 0.32–0.33 (0.33) |
| 20,000 | 0 | loop | 779 | 160 | 150.0 | 146.3 | 150.1 | 1.02–1.03 (1.03) | 1.02–1.03 (1.03) |
| 20,000 | 0 | batch | 779 | 155 | 145.3 | 146.1 | 145.2 | 0.99–1.00 (0.99) | 0.99–1.00 (0.99) |
| 20,000 | 2 ms | loop | 779 | 163 | 148.5 | 160.8 | 149.2 | 0.92–0.93 (0.92) | 0.93 (0.93) |
| 20,000 | 2 ms | batch | 779 | 163 | 148.4 | 160.7 | 148.3 | 0.92–0.93 (0.92) | 0.92–0.93 (0.92) |
| 20,000 | 20 ms | loop | 779 | 494 | 166.3 | 422.9 | 164.1 | 0.37–0.41 (0.39) | 0.36–0.41 (0.39) |
| 20,000 | 20 ms | batch | 780 | 492 | 162.8 | 430.1 | 162.7 | 0.37–0.38 (0.38) | 0.37–0.38 (0.38) |

- **`guidedJ` ÷ `guided` is 0.94–1.02 in every cell but one** (0.99–1.02 but
  for one round of 20,000 after 20 ms under the loop), under either wake. The
  exception is in `guidedJ`'s favour: 15,000 after 20 ms under the
  batch wake, 0.89–0.90, where `guided`'s workers run their pieces at
  1,216–1,221 ns per element against `guidedJ`'s 1,111–1,119 (cause not
  traced).
- **I's gain is intact**: after a busy 20 ms `guidedJ` reads 0.32–0.41 of
  `guidedNC`, after 2 ms 0.86–0.93, as `guided` does here and in E1 and
  stage 0.
- **Back to back the batch wake removes the caller's cost on I**: `guided`
  and `guidedJ` 0.99–1.01 of `guidedNC` under it, 1.02–1.06 under the loop.
  K's four-runner state does not occur on I (section 2).
- 90th percentiles follow the medians: after a busy 20 ms `guidedJ` 156–173
  against `guidedNC` 444–497; back to back under the batch wake 146–157
  against 146–150.

## 2. Trace

Gamma CDF, medians over the traced calls, both sizes, four rounds:

| | guided | guidedNC | guidedJ |
|---|---|---|---|
| First worker starts, gap 0, loop / batch (µs) | 31–35 / 10–14 | 9–16 / 12–16 | 29–35 / 11–13 |
| First worker starts, 2 ms, loop / batch (µs) | 40–41 / 29–33 | 55–64 / 20–53 | 40–42 / 15–19 |
| First worker starts, 20 ms, loop / batch (µs) | 66–79 / 27–44 | 20–29 / 17–32 | 67–78 / 17–33 |
| Runners | 8 in every cell | 7 after 2 ms in every cell, else 8 (one 7) | 8 (one cell 7) |
| Caller's share | 11.5–16.6% | — | 12.2–16.5% |
| ns per element in pieces after a busy 20 ms, caller / workers | 1,071–1,131 / 1,102–1,221 | — / 2,638–3,269 | 1,041–1,104 / 1,103–1,122 |

- **The caller's head start is kept**: after a busy 20 ms `guidedJ`'s caller
  and workers run at 1,041–1,122 ns per element, as with `guided`; with
  `guidedNC` the workers run at 2,638–3,269 and the call ends at 6.9–8.6 ms
  against 2.2–4.1. The caller blocks only until its first helper enters
  (15–33 µs under the batch wake), too briefly for `schedutil` to drop the
  package clock it holds.
- **Under the batch wake on I the caller does not delay its first worker
  back to back** (`guided` 10–14 µs, `guidedNC` 12–16), unlike K (34–51
  against 8–11); every thread runs. After a gap `guidedJ` starts its first
  worker sooner than `guided` (15–19 against 29–33 µs after 2 ms).
- **Under the loop wake the J wait changes nothing**: the probe's
  one-at-a-time submit takes 43–145 µs for both caller-joining rules, and
  the first worker has entered before the caller would wait. The loop's
  back-to-back cost on I (1.02–1.06) is that submit loop's, not the join's.
- One traced pass (20,000 after 20 ms, batch, one round) caught `guidedNC`
  with warm workers (1,169 ns per element, end 4.5 ms); its timed medians
  in every round are 426–438.

## For step 5

- **I keeps its gain under `guidedJ`**: after the busy 2 and 20 ms gaps
  `guidedJ` reads as `guided` (0.86–0.93 and 0.32–0.41 of `guidedNC`), and
  back to back under the batch wake it is level with `guidedNC` (0.99–1.00).
  With K's result (`guidedJ` 0.94–1.07 of `guidedNC` back to back), this is
  the condition the plan set: the caller can always take part with the late
  join, and the fine gap sweep and its threshold are not needed. I's
  reading; the user decides, with M and Z as controls.
- Not covered: sleeping gaps (stage 0 found the caller's choice within ±5% on
  I after a sleep); cheap rows, where the caller's wait for a helper may cost
  more than it saves (stage 2's floor rules).
