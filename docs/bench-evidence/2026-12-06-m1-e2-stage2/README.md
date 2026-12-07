# M1: E2 stage 2 — floor rules, the late join and its wait on a quiet machine

2026-12-06 21:34–23:14 UTC (16:34–18:14 local), Mac Mini M1 (Macmini9,1, 4
performance + 4 efficiency cores, NEON), macOS 27.2.1, AppleClang 21, Release.
Prototype at `428dddb` (clean; library rebuilt there, 0 warnings, 137/137 with
the five `ThreadPoolSubmitBatch` tests; `environment.txt` has the probe's and
library's hashes, `environment_m.txt` the machine's). Run detached outside the
Claude Code sandbox, screen locked, `caffeinate -is` held, Plex quit and Time
Machine paused by the user.

**The question** (dev's `PLAN.md`, step 5, E2 stage 2; K's and I's records in
`../2026-12-06-kabylake-e2-stage2/` and `../2026-12-05-ivybridge-e2-stage2/`):
how few helpers should a batch wake, as a floor F in µs of work per helper
(floor(N × cost ÷ F) helpers, none meaning the caller runs alone), with the
cost from the row (`r`) or the tier (`t`); does the late join (`guidedJ`) hold
up on cheap rows and after sleeping gaps; and, K's question for M, is the late
join's caller returning tens of µs after its first worker because of macOS or
because of K's background load?

**Method.** `tools/bench/e2_floor_run.sh` unchanged (`e2_floor_run.sh.txt`),
`T=8`, no `JOIN_ALT`, `MAX_LOAD` set high, with `PROBE` pointed at
`m_gate_probe.sh.txt`: M's ambient-CPU gate (100 − `top`'s idle below 8% in
two consecutive 10 s windows, the user's twenty-two noise processes suspended
before each sample and through the process, resumed after it) followed by the
real probe with the same arguments and environment; `m_floor_launch.sh.txt`
checks the tree and binaries and calls the script. Two rounds, the gap modes'
order alternating. Every process `SCHED_WAKE=batch`, `SCHED_JOIN_WAIT=yield`,
`SCHED_JOIN_US=50`. Cheap rows: Poisson and LogNormal PDF at 4,096, 6,000,
10,000, 15,000 and 25,000, busy gaps 0, 2 and 20 ms and sleeping gaps 2 and
20 ms. Gamma CDF at 15,000 and 20,000, sleeping gaps only. 28 schedules per
cell, then a traced pass of the floor-0 rules with `SCHED_CPU=1` (the cluster
each piece and each `vec` call runs on). `tables.md` is
`tools/bench/e2_floor_analyze.py` on this directory; section numbers below
refer to it.

**Correctness and gates.** All 3,024 timed and 432 traced rows bit-identical
to `vec`; no probe hung. All 12 gates passed at 3.3–6.6% ambient (`run.txt`);
one retried once (round 1's second process: a Backblaze transfer at 100% CPU
for its first 5-minute window, `gate_samples.txt`). `vec` per process agrees
within 1.12× in every cell but one (section 7, below). Sleeping gaps ran long
on the locked screen, as on K: 2 ms came out 3.01–3.04 ms and 20 ms 24.4–30.1
ms (median 30.0). The tables label them by the gap asked.

**Costs** (section 1): Poisson 9.15 ns per element, LogNormal 3.91–3.94, the
tier 5.99–6.01, Gamma CDF 292.5; within 1.01× between processes. M's cheap
rows cost 2.4× (Poisson) and 1.5× (LogNormal) less than K's, so each floor
wakes fewer helpers here.

Helpers woken by `guided` (T−1 = 7 at most) at the five sizes:

| Floor | Poisson, row | LogNormal, row | either, tier |
|---|---|---|---|
| 10 µs | 3 5 7 7 7 | 1 2 3 5 7 | 2 3 5 7 7 |
| 25 µs | 1 2 3 5 7 | 0 0 1 2 3 | 0 1 2 3 5 |
| 50 µs | 0 1 1 2 4 | 0 0 0 1 1 | 0 0 1 1 2 |
| 100 µs | 0 0 0 1 2 | 0 0 0 0 0 | 0 0 0 0 1 |

## 1. After a sleep the whole batch is on the E cluster, and the busy cost understates it 8×

Stage 0 found a sleeping caller's batch moving to the E cluster. The per-piece
tag confirms it under every rule (section 7 and the `#cpu` lines): after a
sleeping gap every `vec` call starts on an E core (0.91–1.00 of calls) and
every piece of every B rule runs there (`ElemsOnE` 1.000, 4 E-core runners,
`Runners` 4 at floor 0 though 7 helpers were woken); after a busy gap no `vec`
call starts on E and the B rules put 11–25% of the elements there with 7–8
runners. So after a sleep `vec` runs at the E rate, 82.1–82.9 ns per element
on Poisson and 31.4–33.4 on LogNormal against 9.1 and 3.9–4.1 busy
(8–9×), and Gamma CDF 521–642 against 293 after a 20 ms sleep (after a 2 ms
sleep 326–349: that call starts on P and moves).

Two consequences for the floor:

- **A floor keyed on the busy cost wakes 8× too few helpers after a sleep.**
  F50 and F100 on either cost are 1.8–2.8× the cell's best after a sleep
  (worst cells 3.9×), F25 1.34–1.78×, while F10 and floor 0 are within 1.03–1.15.
- **After a sleep every parallel rule beats `vec` at every size** (best ÷
  `vec` 0.18–0.45 on Poisson, 0.35–0.80 on LogNormal): four E cores against
  one.

## 2. Cheap rows: no single floor on the busy cost fits both states

Time ÷ the cell's best, geometric mean over each state's cells (section 3;
worst cell in brackets):

| Rule, floor | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|---|
| `guided` floor 0 | 1.275 (1.86) | 1.362 (2.27) | 1.602 (2.53) | 1.132 (1.59) | 1.044 (1.18) |
| `guided/F10r` | 1.169 (1.56) | 1.323 (1.95) | 1.520 (2.15) | **1.085** (1.57) | **1.026** (1.10) |
| `guided/F25r` | **1.156** (1.50) | 1.119 (1.78) | 1.181 (1.56) | 1.338 (2.25) | 1.179 (1.67) |
| `guided/F50r` | 1.196 (1.44) | **1.043** (1.30) | **1.036** (1.13) | 1.796 (3.93) | 1.517 (2.23) |
| `guided/F100r` | 1.484 (1.93) | 1.147 (1.40) | 1.121 (1.37) | 2.421 (3.93) | 1.963 (2.99) |
| `guidedJ` floor 0 | 1.291 (1.91) | 1.373 (2.58) | 1.633 (2.39) | 1.154 (1.61) | 1.333 (9.78) |
| `guidedJ/F25r` | 1.228 (1.63) | 1.067 (1.25) | 1.156 (1.38) | 1.406 (2.33) | 1.250 (1.63) |
| `guidedJ/F50r` | 1.215 (1.44) | 1.047 (1.10) | 1.041 (1.11) | 1.786 (3.93) | 1.541 (2.24) |
| `guidedNC` floor 0 | 1.313 (1.94) | 1.368 (2.38) | 1.575 (2.37) | 1.146 (1.61) | 1.076 (1.14) |

- **The busy states want F50 on the row's cost** (1.04 after a gap, 1.20 back
  to back); **the sleeping states want F10 or floor 0** (1.03–1.15), because
  of section 1. `guided/F25r` has the lowest worst state, 1.338, against K's
  1.133 for the same rule: the compromise costs more here.
- **With the sleeping key** (time since the previous call) **scaling the
  cost by the E-cluster rate, F50r would fit every state** [reading, not
  measured: with an 8× cost, F50 after a sleep wakes what F6 wakes on the
  busy cost, between floor 0's and F10r's 1.03–1.15].
- The row's cost beats the tier's in every state but back to back (1.157
  against 1.156); `guidedNC` is last in every state, as on K.
- **M's crossover.** Back to back a parallel rule wins at every size
  (LogNormal 4,096: best 0.89 of `vec`; Poisson 0.69). After a busy gap
  LogNormal gains nothing below 15,000 (best 0.95–1.00 of `vec` at 4,096,
  6,000 and 10,000) and Poisson nothing at 4,096 (1.00), 0.83–0.86 at 6,000;
  floor 0 there runs 1.5–2.5× `vec`. After a sleep, section 1.

## 3. `guidedJ`: the caller's late return is macOS's, not K's load

Traces at floor 0, medians per call, mean of two rounds (section 6):

| State | Rule | First worker (µs) | Runners | Caller share | Join wait (µs) | Join wait p90 (µs) |
|---|---|---|---|---|---|---|
| busy 0 ms | `guided` | 3.9–5.0 | 4–8 | 27–38% | — | — |
| | `guidedJ` | 4.0–4.7 | 4–8 | 0–3% | 6–60 | 27–84 |
| busy 2 ms | `guided` | 16.6–19.6 | 2–8 | 31–88% | — | — |
| | `guidedJ` | 7.2–11.1 | 2–8 | 0–13% | 28–43 | 32–58 |
| busy 20 ms | `guided` | 29.6–30.0 (one helper: 0) | 1–8 | 33–100% | — | — |
| | `guidedJ` | 7.0–10.9 | 1–8 | 0–16% | 28–43 | 32–75 |
| sleep 2 ms, cheap | `guided` | 25.1–26.2 | 4 | 25–28% | — | — |
| | `guidedJ` | 25.6–27.0 | 4 | 0% | 64–537 | 79–576 |
| sleep 20 ms, cheap | `guided` | 32.8–40.9 | 4 | 26–31% | — | — |
| | `guidedJ` | 32.7–38.4 | 4 | 0% | 70–407 | 98–682 |
| sleep 2 ms, Gamma CDF | `guidedJ` | 15.0–15.3 | 8 | 12–14% | 28–31 | 1,607–3,262 |
| sleep 20 ms, Gamma CDF | `guidedJ` | 35.1–40.2 | 4–7.5 | 3–4% | 4,421–4,467 | 6,736–6,963 |

- **The machine was quiet** (ambient 3.3–6.6% at every gate, the noise
  processes suspended), **and the yielding caller still returns late**:
  28–43 µs after a busy gap with the first worker in at 7–11 µs, 10–60 µs
  back to back with it in at 4–5 µs (K: 72–77 and 8–10). After a sleep it
  returns after 64–537 µs on cheap rows and 4.4 ms on Gamma CDF, and takes
  0–4% of the elements. So the late return K saw is the scheduler's, not
  K's load.
- **The wait tracks the batch, not a timer.** On Poisson after a sleep it
  grows from 114 µs at 4,096 to 537 µs at 25,000, each about the batch's
  length on four E cores; back to back from 15 to 60 µs. Reading: once the
  caller yields, a woken helper takes its CPU, and with every core busy the
  caller is not run again until a piece ends. After a sleep the batch has
  four E cores and four helpers running, so the caller waits for the batch.
- **The bound never fires**: `JoinTimeoutFrac` is 0.000 in every traced cell,
  with single waits of 106–682 µs on cheap rows and 10.1 ms on Gamma CDF
  (`JoinWaitMaxUs`). A thread that has yielded cannot check the clock until
  it runs again; the 50 µs bound limits what the caller does when it is
  scheduled, not how long it is away.
- **In timing the wait costs little where every helper runs**: `guidedJ` ÷
  `guided` at floor 0 is 0.77–1.35 per round-cell on cheap rows and
  0.81–1.08 on Gamma CDF (section 4), and with a floor `guidedJ/F50r` reads
  as `guided/F50r` (1.047 against 1.043, 1.041 against 1.036 after busy gaps).
  Unlike K, with one to three helpers after a busy gap `guidedJ` does not
  lose: `guidedJ/F25r` 1.067 against `guided/F25r` 1.119 after 2 ms, 1.156
  against 1.181 after 20 ms. After a sleep it is behind by 0.07
  (`/F25r` 1.406 against 1.338).
- **One cell shows the failure mode**: LogNormal 25,000 after a 20 ms sleep,
  round 2, `guidedJ` at floor 0 read 235 ns per element (P10 10.6, P90 404)
  against 14.3 in round 1 and 13.1–14.2 for `guided` and `guidedNC`: in half
  the calls the caller came back only after about 6 ms, and the call waited
  for it (section 4's 16.61). Nothing else in that process moved.
- **The caller joining at once delays the first worker on M too**, mildly:
  `guided`'s first worker starts at 16.6–19.6 µs after a 2 ms busy gap and
  29.6–30.2 after 20 ms, against 7–12 under `guidedJ` and `guidedNC`
  (back to back all three 4–5 µs). E1 found a third of K's delay on M; this
  is the same effect after a gap. The caller then does 31–100% of a cheap
  batch itself.

## 4. Gamma CDF after a sleep

Every floor-0 rule within 1.02–1.10 of the cell's best (section 3); row floors
never cut helpers below 7 and stay within 1.02–1.14; the tier's F25, F50 and
F100 cost 1.40–2.78× (one to three helpers for a 4–6 ms batch), as on K and
I. `guided` ÷ `guidedNC` 0.93–1.14 per round-cell, `guidedJ` ÷ `guidedNC`
0.93–1.08.

## 5. The bimodality guard

`vec` per process (section 7): max ÷ min 1.00–1.12 in every cell but
LogNormal 15,000 after a 20 ms sleep, 1.31 (33.4 against 25.5 ns per
element; the traced pass of both rounds read 31.8 on E). Not the 1.66 of
stage 0's Gamma CDF; that row read 572/642 and 571/521 (1.10–1.12) here.

## For step 5

- **K's question is answered: the late join's caller returns late on a
  quiet macOS machine.** The yield hands the CPU to a woken helper and the
  caller gets none back until a piece ends; the bound cannot fire while it
  is away. With every helper running this costs a few percent at most (the
  work is done without the caller); with few helpers, or when the caller's
  return is the critical path (one cell at 6 ms), it is the batch. Two
  shapes fit M's data [reading; user decides]: join at once when the floor
  wakes few helpers and late only on a full wake (K's open question; on M
  `guided` with few helpers after a busy gap is within 1.04–1.18 and starts
  its first worker 10–20 µs later than the late join), or keep the caller's
  CPU with a bounded spin instead of a yield, which gives up the reason the
  late join exists on K.
- **M's floor**: the busy states take F50 on the row's cost, the sleeping
  states F10 or none, because a sleeper's cost is the E-cluster rate, 8×
  the busy one. A floor keyed on the busy cost alone has no good single
  value here (`F25r`'s worst state 1.338); with the sleeping key scaling
  the cost, F50r fits every state [reading]. The tier's cost misjudges
  Gamma CDF 1.4–2.8×, as on I and K.
- **M's crossover**: back to back parallel wins from 4,096 up; after a
  busy gap LogNormal below 15,000 and Poisson at 4,096 gain nothing; after a
  sleep parallel wins everywhere because the whole process is on the E
  cluster.
- Not covered: the sleeping key itself (no rule used it); `SCHED_JOIN_US`
  100 (K and I found no difference, and on M the bound does not fire).
