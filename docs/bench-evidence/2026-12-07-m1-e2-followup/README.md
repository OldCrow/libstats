# M1: E2 stage 2 follow-ups — the bounded spin against yield, and the E-cluster key

2026-12-07 01:09–03:14 UTC (2026-12-06 20:09–22:14 local), Mac Mini M1
(Macmini9,1, 4 performance + 4 efficiency cores, NEON), macOS 27.2.1,
AppleClang 21, Release. Prototype at `383fe2c` (clean; the library is that of
M's stage 2, unchanged since `731e039`; `environment.txt` has the probe's and
library's hashes, `environment_m.txt` the machine's). Run detached outside the
Claude Code sandbox, screen locked, `caffeinate -is` held, Plex quit and Time
Machine paused by the user.

**The questions** (dev's `PLAN.md`, "Stage 2 follow-ups"). (a) K's and M's
stage 2 found the late join's yielding caller not run again until a piece
ends, so its 50 µs bound never fires and the caller is sometimes parked for
milliseconds. Does a bounded spin (`SCHED_JOIN_WAIT=spin`: the same loop
without giving up the CPU) make the bound real, and what does keeping the
caller's CPU cost: does a spinning caller delay the first worker as a joining
caller does? (b) M's stage 2 found a sleeping caller's whole process on the E
cluster, where a floor on the busy cost wakes 8× too few helpers, and the time
since the previous call cannot tell a 20 ms sleep from a 20 ms busy gap. Does
the E-cluster key (the floor suffix `E`: every helper when the caller starts
on an efficiency core, the floor otherwise) read as floor 0 after a sleep and
as the plain floor after a busy gap?

**Method.** `tools/bench/e2_followup_run.sh` unchanged
(`e2_followup_run.sh.txt`), `T=8`, `PART=both`, `MAX_LOAD` set high, with
`PROBE` pointed at `m_gate_probe.sh.txt`, M's ambient-CPU gate (100 −
`top`'s idle below 8% in two consecutive 10 s windows, the user's twenty-two
noise processes suspended before each sample and through the process) followed
by the real probe; `m_followup_launch.sh.txt` checks the tree and binaries and
calls the script. Every process `SCHED_WAKE=batch`, `SCHED_JOIN_US=50`. Two
rounds. **Wait part**: one wait per process, `yield` and `spin`, the order
alternating per round; `vec`, `guided`, `guided/F25r`, `guidedJ`,
`guidedJ/F25r`, `guidedJ/F50r` on Poisson and LogNormal PDF at 4,096, 6,000,
10,000, 15,000 and 25,000 under busy gaps 0, 2 and 20 ms and sleeping gaps 2
and 20 ms; `vec`, `guided`, `guidedNC`, `guidedJ` on Gamma CDF 15,000 and
20,000 back to back and after the sleeping gaps; each process followed by a
traced pass. **E-key part**: `SCHED_JOIN_WAIT=yield`; `vec`, `guided` and
`guidedJ` at floor 0 and at F25r and F50r, each floor plain and with `E`, the
cheap rows under the same gaps; traced passes of `vec`, `guided/F50r`,
`guided/F50rE`, `guidedJ/F50r`, `guidedJ/F50rE` with `SCHED_CPU=1`.
`tables.md` is `tools/bench/e2_followup_analyze.py` on this directory;
section numbers below refer to it.

**Correctness and gates.** All 2,396 timed and 1,092 traced rows bit-identical
to `vec`; no probe hung. All 40 gates passed at 3.20–7.79% ambient
(`run.txt`), none retried; 18 single windows failed inside gates that then
passed (`gate_samples.txt`: a Backblaze transfer at 02:02 and 03:00, an
`installd` run at 02:17). The gate before round 2's E-key busy-gap traced pass
(03:01) passed at 7.79% with `bztransmit` at 100% of one core in its second
window; that pass's `#cpu` lines read as round 1's (section 6), and a traced
pass's timing is not a result. Sleeping gaps ran long on the locked screen as
in stage 2: 2 ms came out 3.02–3.03 ms and 20 ms 26.7–30.0 ms; the tables
label them by the gap asked (section 0 counts them as over 1.5×). Costs
(`# cost` lines): Poisson 9.150–9.154 ns per element, LogNormal 3.917–3.933,
the tier 5.986–5.999, within 1.004× between processes. The references in the
same process pair (`vec`, `guided`, `guided/F25r`) read 0.99–1.06 between the
spin and yield processes (section 2): the process-to-process spread.

## 1. The spin makes the bound real and removes the parks

Traces at floor 0 and F25r, means over rounds and cells (section 4):

| State | Rule | Join wait, yield → spin (µs) | p90, yield → spin | Max, yield → spin | Timeouts, spin |
|---|---|---|---|---|---|
| busy 0 ms | `guidedJ` | 21.1 → 0.3 | 47.9 → 20.7 | 19,404 → 107 | 0.000 |
| busy 2 ms | `guidedJ` | 39.1 → 10.2 | 46.9 → 12.5 | 166 → 91 | 0.000 |
| busy 20 ms | `guidedJ` | 40.0 → 24.1 | 51.9 → 30.9 | 100 → 65 | 0.008 |
| sleep 2 ms | `guidedJ` | 192.8 → 2.4 | 234.2 → 8.7 | 13,646 → 109 | 0.008 |
| sleep 20 ms | `guidedJ` | 158.6 → 1.7 | 253.9 → 13.5 | 1,555 → 125 | 0.015 |
| sleep 20 ms | `guidedJ/F25r` | 111.3 → 4.3 | 195.5 → 15.9 | 1,698 → 275 | 0.023 |
| Gamma, busy 0 ms | `guidedJ` | 37.4 → 9.7 | 273.8 → 10.5 | 3,785 → 3,244 | 0.000 |
| Gamma, sleep 20 ms | `guidedJ` | 2,810.8 → 1.7 | 6,935.9 → 16.6 | 9,270 → 65 | 0.017 |

- **The caller that spins is back within the bound.** Its median wait is
  0.3–24 µs in every state (after a sleep 1.7–4.3 µs: the first worker is
  already on another E core), the p90 is under 31 µs on cheap rows, and the
  bound fires on 0.1–2.3% of calls where under `yield` it fired on none.
- **The parks go.** Under `yield` 22 of the 212 traced `guidedJ` cells saw a
  single wait over 2 ms (15 after a 2 ms sleep, 4 after 20 ms, 3 back to
  back; the largest 19.4 ms, Poisson 4,096 back to back). Under `spin` two did
  (3.2 and 3.3 ms, a spinner preempted), and no other cell's maximum passed
  0.3 ms.
- **The caller takes part again**: its share is 0.27–0.43 under `spin` on
  cheap rows against 0.02–0.05 under `yield` after a gap, and 0.18 against
  0.18 on Gamma CDF back to back.

## 2. But a spinning caller delays the first worker after a busy gap, as a joining one does

First worker's start, µs, means over rounds and cells (section 4):

| State | `guided` | `guidedJ` yield | `guidedJ` spin | `guidedJ/F25r` yield | `guidedJ/F25r` spin |
|---|---|---|---|---|---|
| busy 0 ms | 4.6 | 4.3 | 4.7 | 3.4 | 6.5 |
| busy 2 ms | 19.2 | 9.7 | 19.3 | 7.3 | 18.5 |
| busy 20 ms | 26.8 | 8.2 | 29.7 | 6.6 | 23.2 |
| sleep 2 ms | 25.3 | 25.8 | 25.4 | 17.6 | 19.3 |
| sleep 20 ms | 33.8 | 35.5 | 35.9 | 25.7 | 27.0 |
| Gamma, busy 0 ms | 12.6 (`guidedNC` 5.5) | 5.2 | 13.7 | — | — |

- **After a busy gap the spinning caller's first worker starts at 19–30 µs,
  where the yielding caller's starts at 7–10 and `guided`'s at 19–27.** On
  Gamma CDF back to back 13.7 against 5.2 (`guided` 12.6, `guidedNC` 5.5). So
  on M the worker delay stage 2 attributed to the caller joining at once
  comes from the caller holding a CPU, not from its claiming: the yield hands
  a running P core to the first woken helper, which otherwise waits for an
  idle core to come up. Back to back on cheap rows and after a sleep (the
  caller on an E core, the helpers on the other three) there is no delay to
  hand over, and the two waits read alike.
- **In timing `spin` loses where the late join lives.** `guidedJ` under
  `spin` ÷ under `yield` (section 2): busy 2 ms 1.125 [1.02–1.41], busy
  20 ms 1.204 [0.99–2.15]; `guidedJ/F25r` 1.087 and 1.109; `guidedJ/F50r`
  1.084 and 1.094; back to back 1.03–1.04; after sleeps 0.99–1.06 (the
  references 1.00–1.06 in the same pairs); Gamma CDF 0.96–1.02. The worst
  cells are LogNormal 4,096 and 6,000 after a busy 20 ms gap, 2.0–2.2× (18.8–19.6
  against 8.8–9.1 ns per element, where `vec` reads about 4): a 30–60 µs
  call that waits 20 µs for its first helper. Time ÷ the cell's best
  (section 1): `guidedJ` after a busy 20 ms gap 1.906 (worst 4.86) under
  `spin` against 1.582 (2.27) under `yield`.

## 3. The tail in timing

Largest P90 ÷ median over a state's cells (section 3): `spin` lowers
`guidedJ`'s after sleeps (1.33–1.42 against 1.58–1.60; `/F50r` 1.14–1.33
against 1.86) and on Gamma CDF after a 2 ms sleep (1.94 against 2.28), and
raises it back to back (2.27–2.31 against 1.57–2.10). The parks of section 1
are single calls in cells of hundreds to tens of thousands: they move the
maximum, not the P90, and stage 2's one 16.6× cell (half a process's calls
waiting about 6 ms) did not recur in this run under either wait.

## 4. The E-cluster key reads as predicted

Time ÷ the cell's best, geometric mean over the state's cells (worst), each
`E` schedule ÷ its plain twin, and the fraction of calls in which the key
fired (section 5):

| Schedule | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|---|
| `guided` floor 0 | 1.208 (1.47) | 1.406 (2.42) | 1.538 (2.17) | **1.027** (1.12) | **1.019** (1.07) |
| `guided/F25r` | **1.067** (1.35) | 1.123 (1.68) | 1.195 (1.57) | 1.189 (1.80) | 1.186 (1.64) |
| `guided/F25rE` | 1.072; ÷twin 1.005; key 0.00 | 1.130; 1.006; 0.00 | 1.207; 1.010; 0.00 | 1.027; **0.864**; 0.99 | 1.024; **0.863**; 0.98 |
| `guided/F50r` | 1.125 (1.47) | **1.025** (1.22) | **1.035** (1.16) | 1.642 (2.54) | 1.542 (2.26) |
| `guided/F50rE` | 1.132; ÷twin 1.006; key 0.00 | 1.022; 0.997; 0.00 | 1.031; 0.996; 0.00 | 1.028; **0.626**; 0.99 | 1.021; **0.663**; 1.00 |
| `guidedJ/F50r` | 1.148 (1.47) | 1.025 (1.06) | 1.040 (1.13) | 1.665 (2.54) | 1.568 (2.26) |
| `guidedJ/F50rE` | 1.146; ÷twin 0.999; key 0.00 | 1.025; 1.000; 0.00 | 1.039; 0.999; 0.00 | 1.020; **0.613**; 0.98 | 1.044; **0.666**; 0.99 |

- **After a sleep the key fires on 98–100% of calls and the `E` schedules
  read as floor 0**: ÷ floor 0 0.986–1.005, ÷ their twins 0.61–0.67 (F50)
  and 0.83–0.86 (F25), worst twin cells 0.41–0.57. The `#cpu` traces
  (section 6) show 3.8–4.0 E-core runners under the `E` schedules against
  the twins' 1.9, every call starting on an E core (0.95–0.995).
- **After a busy gap and back to back the key does not fire** (0.00; 0.02 on
  `guidedJ/F25rE` back to back) **and the `E` schedules read as their twins**:
  ÷ twin 0.996–1.013, cells 0.94–1.11 (process spread).
- **So one rule fits every state on M**: `guided/F50rE` is within 1.02–1.03
  of the best after every gap, busy or sleeping, and 1.13 back to back
  (where F50 wakes too few helpers for a 4,096-element call; floor 0 reads
  1.21 there and F25 1.07). Its worst state is 1.132, against 1.338 for stage
  2's best single floor on the busy cost (`guided/F25r`); `guided/F25rE`'s
  worst is 1.207 (busy 20 ms). `guidedJ/F50rE` reads the same as
  `guided/F50rE` within 0.02 in every state.

## For step 5

- **The spin is not a replacement for the yield on M.** It does what it was
  built to do, a real bound (the caller back within 0.3–24 µs, 0–2% timeouts)
  and no multi-millisecond parks (2 traced cells in 212 against 22), but a
  caller that keeps its CPU delays its first worker after a busy gap by the
  same 10–20 µs a caller that joins at once does, and that is where the late
  join is kept (full wakes after a gap): `guidedJ` costs 12–20% more in the
  geometric mean there, 2.0–2.2× on the smallest LogNormal calls. On M the
  yield's gain is the running core it hands over, not the claim it defers.
  Open for K: whether a spinning caller brings back K's four-runner state
  (the caller present, only four of eight threads running); M has no
  hyperthreads and cannot show it. If K shows it, the yield stays on macOS
  and the parks are its price; the one-helper rule removes the cells where a
  parked caller is the whole batch, but not the rare park on a full wake.
- **The E-cluster key is confirmed as Apple silicon's sleeping key**: it
  fires exactly in the sleeping states, never after a busy gap of the same
  length, and turns the busy floor's 8× under-wake after a sleep into floor
  0's 1.02–1.03. With it `guided/F50rE` is the best single rule M has
  measured, within 1.02–1.13 of the best in every state.
- Not covered: the key on Intel (K runs the same matrix as the control, where
  `ecpus=0` and every `E` schedule should read as its twin); a spin with a
  shorter bound or a spin-then-yield hybrid (neither changes the core the
  caller holds during the wake); QoS levers (stage 0's `SCHED_*_QOS`), which
  are the other way to shorten a parked caller's wait.

M's reading; the join mechanism is the user's, with K's run to come and Z's
stage 2 still open.
