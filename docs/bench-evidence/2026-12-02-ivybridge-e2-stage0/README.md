# Ivy Bridge: step 5 experiment E2, stage 0 — a sleeping gap against a busy one

2026-12-03 UTC (2026-12-02 local), MacBook Pro 9,1 (i7-3820QM, 4 cores / 8
threads, AVX, no AVX2, no FMA), Linux Mint 22.3, kernel 7.0.0-44, GCC 13.3,
Release. `intel_cpufreq` in passive mode, governor `schedutil` (the governor of
I's E1 3×), on AC. Library at `71f527a` code (the run reports `24d4fd8`, which
adds only probes and evidence); probe `tools/bench/sched_probe.cpp` at
`24d4fd8` (`launch.txt`). Claude closed, screen locked. Every process started
below a 1-minute load of 0.30 (`run.txt`: 0.23–0.29).

**Method.** The runbook's (dev's `PLAN.md`, "What E2 needs built", stage 0):
`e2_stage0_run.sh.txt` with `T=8 MAX_LOAD=0.30`. Two rounds, each a busy then
a sleeping gap (`SCHED_GAP=sleep`: the caller blocks in `sleep_for`), Gamma
CDF 15,000 and 20,000, rules `vec`, `even`, `guided` (the caller takes part)
and `guidedNC` (it waits), gaps 0, 2 and 20 ms; each followed by a traced pass
of `guided` and `guidedNC` at 20,000. This is the first Linux run of the
script; it needed no change.

**Correctness.** All 96 timed cells bit-identical to `vec`.

**Achieved gaps.** Busy 2,000.0–2,000.2 and 20,000.0–20,000.1 µs. Sleeping
2,154–2,172 µs for 2 ms (1.08×) and 20,157–20,178 µs for 20 ms (1.01×): inside
the runbook's 1.5× stop; Linux does not stretch sleeps as macOS does on K and M.

## Results, mean of the two rounds, ns per element (median call)

The two rounds agree to within 1% in most cells; the widest spread is `even`
(up to 1.2×). Gap 0 has no gap in either mode, so its "sleep" column is a
further pair of back-to-back rounds.

| Size | Gap | vec busy / sleep | even busy / sleep | guided busy / sleep | guidedNC busy / sleep | guided ÷ guidedNC, busy / sleep |
|---|---|---|---|---|---|---|
| 15,000 | 0 | 780 / 780 | 213 / 209 | 151 / 151 | 143 / 143 | 1.05 / 1.05 |
| 15,000 | 2 ms | 780 / 786 | 181 / 241 | 148 / 159 | 169 / 178 | 0.87–0.88 / 0.89–0.90 |
| 15,000 | 20 ms | 780 / **1,611** | 584 / 625 | **155** / 440 | 467 / 477 | **0.33** / 0.92–0.93 |
| 20,000 | 0 | 779 / 779 | 141 / 140 | 150 / 150 | 146 / 146 | 1.03 / 1.03 |
| 20,000 | 2 ms | 779 / 784 | 162 / 221 | 149 / 157 | 161 / 167 | 0.92–0.93 / 0.94–0.95 |
| 20,000 | 20 ms | 780 / **1,305** | 518 / 541 | **168** / 440 | 432 / 463 | **0.39** / 0.94–0.96 |

Trace, Gamma CDF 20,000, rounds 1 / 2 (`trace_r*_*.txt`):

| Gap | Mode | Rule | First worker starts (µs) | Caller share | Caller / worker ns per element in pieces | Last piece ends (µs) |
|---|---|---|---|---|---|---|
| 0 | busy | guided | 33.0 / 33.4 | 12.5 / 12.8% | 1,090 / 1,082, 1,092 / 1,081 | 2,973 / 2,979 |
| 0 | busy | guidedNC | 13.3 / 13.8 | — | — / 1,087, — / 1,086 | 2,896 / 2,889 |
| 2 ms | busy | guided | 38.9 / 39.0 | 13.4 / 13.3% | 1,083 / 1,089, 1,086 / 1,089 | 2,935 / 2,941 |
| 2 ms | busy | guidedNC | 48.9 / 48.4 | — | — / 1,055, — / 1,055 | 3,180 / 3,179 |
| 2 ms | sleep | guided | 61.5 / 60.3 | 13.3 / 12.2% | 1,150 / 1,160, 1,130 / 1,117 | 3,184 / 3,099 |
| 2 ms | sleep | guidedNC | 75.2 / 74.2 | — | — / 1,115, — / 1,073 | 3,369 / 3,267 |
| 20 ms | busy | guided | 66.2 / 65.3 | 12.2 / 12.2% | 1,099 / 1,123, 1,097 / 1,122 | 3,296 / 3,325 |
| 20 ms | busy | guidedNC | 18.2 / 22.6 | — | — / 3,291, — / 2,954 | 9,006 / 8,007 |
| 20 ms | sleep | guided | 102.5 / 103.2 | 12.2 / 12.2% | 3,334 / 3,321, 3,292 / 3,249 | 8,928 / 8,777 |
| 20 ms | sleep | guidedNC | 79.0 / 75.0 | — | — / 3,466, — / 3,394 | 9,524 / 9,400 |

## What it shows

1. **I's 3× does not survive a sleeping caller.** With a busy gap E1 reproduces
   exactly: after 20 ms `guided` ÷ `guidedNC` 0.33–0.39 (E1: 0.33–0.37). With a
   sleeping gap it is 0.92–0.96 after 20 ms and 0.89–0.95 after 2 ms; back to
   back the caller costs 3–5% (1.03–1.05), as in E1. A sleeping caller on I
   reads like K, M and Z: a small gain after a gap, a small cost back to back.
2. **The mechanism is the caller's running core, and on Ivy Bridge it lifts
   the whole package.** After a busy 20 ms the caller and every worker run
   their pieces at 1,097–1,123 ns per element; when the caller instead waits
   (`guidedNC`), the workers run at 2,954–3,291, and when the caller slept
   (either rule) everyone runs at 3,249–3,466, caller included. So a busy
   caller holds `schedutil`'s request for the one package clock, and nothing
   else in the call raises it within its 8–9.5 ms [inference; the ratio, about
   3.0, matches the 1.2 GHz floor against turbo; no frequency sampled]. Z's
   "head start" was the caller's core alone; on I it is every core's.
3. **After a sleep the remaining caller gain is small and comes from the work it
   does**: share 12.2% at the workers' rate, last piece 6–7% sooner than
   `guidedNC` (8,777–8,928 µs against 9,400–9,524), though the first worker
   starts later (102–103 µs against 75–79) [inference: a ninth runner on eight
   logical CPUs, the waker's hand-off cost].
4. **A 2 ms sleep barely cools I; a 20 ms sleep does.** VECTORIZED after 2 ms
   asleep is 1.01× its busy value (Z 1.19–1.25, K's ≈3 ms 1.21–1.26), `guided`
   1.06–1.08×. After 20 ms asleep VECTORIZED is 2.07× slower at 15,000 and
   1.67× at 20,000 (the longer call recovers more of the clock within itself
   [inference]); PARALLEL (`guided`) 2.6–2.8× slower. PARALLEL's lead over
   VECTORIZED falls from 4.6–5.0× to 3.0–3.7×: on this costly row it still wins
   by a wide margin.
5. **`even` suffers from the 2 ms sleep where B does not**: 213–253 against
   161–184 busy, while `guided` moves 6–8%. After a gap `guided` beats `even`
   in both modes (0.26–0.93 of it busy, 0.62–0.85 asleep).

## For step 5

- **I separates gate (b) from (c), in (b)'s favour, but only for a caller that
  keeps running between calls.** For a sleeping caller the choice is within
  ±5% on I as on K, M and Z, and (c) would cost little. For a caller that
  computes between calls (a loop doing other work between batches), (c) makes
  it wait on the costly row after a gap and costs 2.6–3.0× on I; (b) keys on
  the time since the previous call, so it lets that caller join and keeps the
  3×, and makes it wait only back to back, where K's 1.12–1.28 is. The pool
  cannot tell a busy caller from a sleeping one; (b) is right for both, (c)
  only for the sleeper. I's reading, not a decision.
- **Stage 2's floor needs the sleeping key on I too**: after 20 ms asleep
  VECTORIZED is 1.7–2.1× slower, so a per-row cost measured from busy `vec`
  cells understates a sleeping caller's serial cost; after 2 ms it does not
  matter on I.
- Not covered: cheap rows (stage 2); a caller that sleeps for a gap between 2
  and 20 ms; frequency, which was not sampled.
