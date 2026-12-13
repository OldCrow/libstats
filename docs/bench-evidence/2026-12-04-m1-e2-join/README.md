# M1: E2 stage 2 control — the caller joining after its first helper starts (`guidedJ`)

2026-12-04 05:22–05:55 UTC (00:22–00:55 local), Mac Mini M1 (Macmini9,1, 4
performance + 4 efficiency cores, NEON), macOS 27.2.1, AppleClang 21, Release.
Library and probe at `e1535dd` (clean tree; `submitBatch` and the `J` suffix in;
correctness suite 137/137 with the five `ThreadPoolSubmitBatch` tests;
`environment.txt` has the binaries' hashes). Launched detached outside the
sandbox, screen locked, `caffeinate -is` held, Backblaze paused by the user.

**The question.** K's late-join record (`../2026-12-04-kabylake-e2-join/`)
found `guidedJ` (the caller wakes T−1 helpers, blocks on the job's condition
variable until the first enters, then claims) removes the caller's back-to-back
cost that `guided` pays on K under the batch wake; I's
(`../2026-12-03-ivybridge-e2-join/`) found it keeps the caller's gain after a
busy gap. M and Z are controls at gap 0: does the late join cost or gain
anything on a machine where E1 found every B rule level?

**Method.** `e2j_run.sh.txt`: the matrix of `tools/bench/e2_join_run.sh` (8
threads, Gamma CDF 15,000 and 20,000, gap 0, rules `vec`, `even`, `guided`,
`guidedNC`, `guidedJ`, under `SCHED_WAKE=loop` and `batch`; four rounds, the
wake order alternating; each timed process followed by a traced pass of the
three B rules) behind this machine's gate in place of the 1-minute load, which
idles at 2–10 here: ambient CPU (100 − `top`'s idle) below 8% in two
consecutive 10 s windows with the user's nineteen noise processes suspended
(the E1 launcher's method), resumed after each item. All 16 gates passed at
5.0–7.9% (`run.txt`); one retried once (round 1's batch timed pass: a Time
Machine backup and Backblaze's `bzfilelist` held ambient at 8–17% for its
first 5-minute window, `gate_samples.txt`), and round 1's two batch items ran
with `backupd` still at about 13%. The two `python3` entries in `run.txt`'s
top-3 are the gate's own sampling. The tables below come from
`summarize_e2j.py.txt` (`python3 summarize_e2j.py.txt <this folder>`; added
2026-12-08).

**Correctness.** All 160 timed and 48 traced rows bit-identical to `vec`; every
file's header names its wake; no probe hung.

## 1. On M every B rule is level, under either wake

Median ns per element, mean of four rounds; ratios per round (ratio of means):

| Size | Wake | vec | even | guided | guidedNC | guidedJ | guided ÷ NC | guidedJ ÷ NC | even ÷ NC |
|---|---|---|---|---|---|---|---|---|---|
| 15,000 | loop | 294.3 | 69.8 | 63.9 | 63.5 | 63.7 | 0.99–1.03 (1.01) | 0.99–1.02 (1.00) | 1.08–1.14 (1.10) |
| 15,000 | batch | 294.1 | 70.4 | 63.3 | 63.3 | 63.2 | 0.99–1.01 (1.00) | 0.99–1.00 (1.00) | 1.08–1.14 (1.11) |
| 20,000 | loop | 294.1 | 69.1 | 62.3 | 62.7 | 62.3 | 0.99–1.00 (0.99) | 0.99–1.00 (0.99) | 1.10–1.12 (1.10) |
| 20,000 | batch | 294.0 | 68.2 | 62.2 | 62.3 | 62.8 | 1.00–1.00 (1.00) | 1.00–1.04 (1.01) | 1.09–1.10 (1.10) |

- **K's back-to-back cost does not exist on M**: `guided` is 0.99–1.03 of
  `guidedNC` in every round-cell, 0.99–1.01 under the batch wake where K pays
  1.34–1.46.
- **`guidedJ` is level too**: 0.99–1.04, and 0.99–1.02 outside one cell. The
  1.04 is round 1 at 20,000 under the batch wake (64.7, 90th percentile 77
  against 64–66 in rounds 2–4), the item that ran beside the Time Machine
  backup; the other B cells of that process read 62.1–62.4.
- 90th percentiles: `guidedNC` 66–71, `guided` 65–76, `guidedJ` 64–77, `even`
  73–84 (all 16 processes).
- `even` stays 1.08–1.14 behind every B rule, E1's E-core pacing; `vec` ÷
  `guidedNC` 4.61–4.73 at 8 threads, as in E1 (62–63 ns per element).
- **The wake does not move the medians on M** (loop 63.5–63.9 against batch
  63.2–63.3 at 15,000). `SubmitUs` is 4.6–6.1 µs under the loop wake and
  3.3–4.0 under the batch wake: about 1.5 µs saved per call, 0.15% of a 1 ms
  call.

## 2. Trace: eight runners under every rule; the caller's share is a swap, not a gain

Gamma CDF, medians over the traced calls per process; ranges over four rounds
and both sizes:

| | guided | guidedNC | guidedJ |
|---|---|---|---|
| First worker starts, loop (µs) | 13.4–14.4 (one 5.1) | 6.6–9.9 | 6.2–8.8 |
| First worker starts, batch (µs) | 12.6–13.8 | 5.4–8.7 | 5.2–5.9 |
| Runners | 8 | 8 | 8 |
| Caller's share | 17.9–18.6% | — | 17.5–18.5% |
| Caller / worker ns per element in pieces | 315–319 / 495–501 | — / 464–465 | 313–316 / 495–498 |
| Last end, 15,000 / 20,000 (µs) | 938–977 / 1238–1242 | 942–957 / 1238–1250 | 938–954 / 1238–1247 |

- **The late join starts the first worker as early as `guidedNC` does** (5–6
  µs under the batch wake against `guided`'s 13), and all eight threads run
  under every rule. K's four-runner state does not occur on M, so there is
  no cost for the late join to remove.
- **The caller's share is a swap of which thread holds a P core.** The caller
  runs its pieces at 313–319 ns per element on a P core; with it taking part
  the workers' mean piece rises from 464 to 495–501 ns, because one more of
  them runs on the E cluster. The machine's throughput is its four P and
  four E cores either way, and the last piece ends at the same time
  (938–977 µs at 15,000) under all three rules.
- **`guidedJ`'s brief wait does not move the caller to the E cluster**: its
  pieces run at 313–316 ns, `guided`'s 315–319. Stage 0 found a *sleeping*
  caller (a 2 or 20 ms sleep between calls) moves the whole batch to the E
  cluster; a 5–9 µs block on the job's condition variable does not.

## For step 5

- **As a control, M is neutral**: at gap 0 the late join neither costs nor
  gains against `guided` or `guidedNC` (0.99–1.04 in every round-cell), and
  the caller's pieces keep P-core speed through its wait. M is consistent
  with K's and I's reading that the caller can always take part with the late
  join; it adds no evidence for a threshold.
- Not covered on M: gaps (stage 0's E-cluster migration after a sleeping gap
  is a question for the caller's choice in general, not for the late join);
  cheap rows, where the caller's wait for a helper may cost more than it
  saves (stage 2's floor rules).
- Z remains the last control at gap 0.
