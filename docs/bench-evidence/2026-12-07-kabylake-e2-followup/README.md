# Kaby Lake: E2 stage 2 follow-ups — the bounded spin and the E-cluster key

2026-12-07 UTC, MacBook Pro 14,1 (i7-7820HQ, 4 cores / 8 threads, AVX2+FMA),
macOS 13.7.8, AppleClang 15, Release. Prototype at `383fe2c`. The library is
K's stage-2 Release build: the sources are unchanged since `1ce48d9` and
`libstats.a` has the same hash. The probe was rebuilt from `383fe2c` with no
warnings. `environment.txt` has the hashes. The screen was locked,
`caffeinate -i -m -s` was held, and the run was outside the Claude Code
sandbox. Every process started below a 1-minute load of 2.0 (`run.txt`:
1.39–1.99). The run went from 01:46 to 03:48 UTC.

**The questions** (dev's `PLAN.md`, "Stage 2 follow-ups"): (a) does a
bounded spin (`SCHED_JOIN_WAIT=spin`) in place of the yield loop let the
50 µs bound fire, keep the first worker's early start, and remove the tail;
(b) the E-cluster key (`/F…E`) as a control on a machine with no efficiency
cores: it should never fire, and each E schedule should read as its twin.

**Method.** `e2_followup_run.sh.txt` (`tools/bench/e2_followup_run.sh` at
`383fe2c`), `PART=both T=8 MAX_LOAD=2.0`, two rounds, every process
`SCHED_WAKE=batch SCHED_JOIN_US=50`. `tables.md` is
`tools/bench/e2_followup_analyze.py` on this directory; section numbers
below refer to it.

**Correctness and gates.** All 2,396 timed and 1,396 traced rows are
bit-identical to `vec`. No probe hung and no gate waited out. Every header
reads `ecpus=0`, and the spin files `join_wait=spin`. Sleeping gaps ran
long on the locked screen as before: 2 ms came out at 2.3–3.2 ms and 20 ms
at 20.7–30.2 ms (section 0 lists the 2 ms cells over 1.5×; accepted as
3 ms, 2026-12-02).

## 1. The spin makes the bound real

`guidedJ`'s traces, means over rounds and cells (section 4), yield / spin:

| State | First worker (µs) | Wait (µs) | Timeout frac | Wait max (µs) | Caller share | Runners |
|---|---|---|---|---|---|---|
| busy 0 | 9.8 / 9.1 | 11.1 / 2.8 | 0.000 / 0.006 | 311 / 375 | 0.14 / 0.23 | 7.2 / 5.7 |
| busy 2 ms | 7.6 / 11.8 | 29.3 / 3.4 | 0.000 / 0.232 | 320 / 335 | 0.04 / 0.10 | 7.0 / 6.5 |
| busy 20 ms | 9.4 / 61.1 | 73.3 / 54.0 | 0.000 / 0.629 | 219 / 176 | 0.07 / 0.24 | 7.2 / 7.2 |
| sleep 2 ms | 46.3 / 82.7 | 98.3 / 46.7 | 0.000 / 0.653 | 532 / 75 | 0.06 / 0.25 | 7.0 / 6.7 |
| sleep 20 ms | 47.7 / 75.6 | 99.6 / 39.1 | 0.000 / 0.456 | 474 / 85 | 0.06 / 0.23 | 7.0 / 7.2 |
| Gamma busy 0 | 9.1 / 39.6 | 276 / 34.9 | 0.000 / 0.244 | 1,759 / 1,287 | 0.09 / 0.21 | 7.8 / 5.0 |
| Gamma sleep 2 ms | 48.8 / 76.8 | 103 / 45.3 | 0.000 / 0.555 | 2,817 / 232 | 0.13 / 0.13 | 8.0 / 8.0 |
| Gamma sleep 20 ms | 48.5 / 89.0 | 105 / 50.2 | 0.007 / 0.615 | 2,365 / 62 | 0.12 / 0.14 | 8.0 / 7.8 |

- **The bound fires**: on 23–65% of calls after a gap, where yield's never
  fired. The median wait is at or under 54 µs. After a sleep the longest
  single wait falls from 0.5–2.8 ms to 62–232 µs.
- **But the first worker starts late again**: after a busy 20 ms gap it
  starts at 61 µs (yield 9.4; `guided` 61.5), and after a sleep at
  76–89 µs (yield 46–49; `guided` 72–85). The spinning caller keeps its
  CPU, so a woken helper waits for one, as under `guided`. The wait
  then ends at the bound, not when a worker enters.
- **K's four-runner state returns on Gamma CDF back to back**: 5.0 runners
  under spin against 7.8 under yield, the first worker at 39.6 µs against
  9.1 (`guided`: 4.8 runners, 40.7 µs).

## 2. Timing

Section 1 (time ÷ the cell's best, geometric mean) and section 2
(spin ÷ yield):

- **Gamma CDF back to back: spin loses the late join's gain.** `guidedJ`
  reads 1.315 of the best under spin against 1.000 under yield (spin ÷ yield
  1.16–1.49), level with `guided` (1.43–1.48). After a 2 ms sleep it reads
  1.144 against 1.018; after 20 ms the two are level.
- **On cheap rows with a full wake spin is level**: `guidedJ` spin ÷ yield
  1.01–1.02 in every state.
- **With one to three helpers, spin cuts the late join's loss after a busy
  gap**: `guidedJ/F25r` spin ÷ yield 0.90 (2 ms) and 0.93 (20 ms), worst
  cell 1.50–1.54 of the best against yield's 2.23–2.34. It is still behind
  `guided/F25r` (1.09–1.14). Back to back and after a sleep it is level
  (0.99–1.03).
- **The tail does not go** (section 3): the largest P90 ÷ median per state
  is 1.33–2.08 for `guidedJ` under spin against 1.22–1.38 under yield.
  K had no tail like M's 6 ms cell to remove.

## 3. The E-cluster key: the control holds

Section 5: `EKeyFrac` is 0.00 in every cell, and each E schedule ÷ its
twin is 0.97–1.01 as a geometric mean per state (0.81–1.13 per cell, the
process-to-process spread seen between the twins themselves). On K the
key never fires and costs nothing.

## For step 5

- **Spin does not replace yield on K.** It makes the bound real, but
  the runbook's condition fails: the first worker no longer starts early.
  A spinning caller holds its CPU, so with 8 threads on 8 logical CPUs and
  K's background load the woken helper waits for one, as under `guided`.
  On Gamma CDF back to back this brings back the four-runner state and its
  1.3× loss, which the late join was adopted to remove.
- **Spin's one gain is the one-helper case after a busy gap**, which the
  provisional rule (join at once with one helper) already covers.
- **The E key is inert on K**, as designed: Intel Macs need no sleeping key.
- M's run decides whether spin keeps the first worker's start on Apple
  silicon; Z's stage 2 is still to come.
