# Zen 4: E2 stage 2 control — the caller joining after its first helper starts (`guidedJ`)

2026-12-04, Asus TUF A16 (Ryzen 7 7445HS, 6 cores / 12 threads, Windows 11, on
AC), clang-cl 22.1.3, Release, `proto/v3.0.0-pool-wake` at `ffbc620` (library
with `submitBatch`, `9351aef`; the probe's `J` suffix, `c9687ce`). Correctness on
this build the same afternoon: 137/137, the five `ThreadPoolSubmitBatch` tests
passing. Power plan Turbo, screen locked, display held on.

**The question.** K's late-join record (`../2026-12-04-kabylake-e2-join/`)
found that on K the caller taking part at once (`guided`) costs 1.06–1.46×
`guidedNC` back to back, and that a caller which wakes its helpers and joins only
once the first has started (`guidedJ`) removes that cost. I
(`../2026-12-03-ivybridge-e2-join/`) found `guidedJ` keeps the caller's gain
after a busy gap; M (`../2026-12-04-m1-e2-join/`) is a neutral control. Z is the
last control: does `guidedJ` stay level with `guided` and `guidedNC` at 12
threads, back to back, under either wake?

**Method.** `e2join.ps1.txt`: the matrix of `tools/bench/e2_join_run.sh` (12
threads, gap 0) through dev's `scripts/windows_quiet_run.ps1`. Four rounds, the
wake order alternating (odd rounds `SCHED_WAKE=loop` then `batch`, even rounds
`batch` then `loop`); each wake: Gamma CDF 15,000 and 20,000, rules `vec`, `even`,
`guided`, `guidedNC` and `guidedJ`, then a traced pass of `guided`, `guidedNC`
and `guidedJ`. Every probe process launched directly and opted out of power
throttling, the display held on, the 8% CPU gate and a clock probe before each,
and each probe's arguments, wake and thread count logged. `run.txt`: 16
processes in 10 minutes, every exit 0; gates 2.3–5.9%; no Modern Standby event.
`environment.txt` has the probe's and the library's hashes. `tables.md` is
`tabulate_join.py.txt` run on this folder (K's tables were computed inline; the
script reproduces their layout).

**Correctness.** All 80 timed and 48 traced rows bit-identical to `vec`.

## 1. On Z every B rule is level, under either wake

`guided` and `guidedJ` as a fraction of `guidedNC`, round by round (r1–r4):

| Size | Wake | `guided` ÷ `guidedNC` | `guidedJ` ÷ `guidedNC` | `guidedJ` ÷ `guided` |
|---|---|---|---|---|
| 15,000 | loop | 0.98, 1.03, 0.97, 0.97 | 0.98, 1.00, 0.96, 0.98 | 1.00, 0.97, 0.99, 1.01 |
| 15,000 | batch | 0.99, 0.99, 1.00, 0.97 | 0.99, 0.99, 0.99, 0.96 | 1.00, 1.00, 0.99, 1.00 |
| 20,000 | loop | 1.01, 1.00, 0.99, 1.00 | 1.01, 1.00, 0.99, 1.00 | 1.00, 1.00, 0.99, 1.00 |
| 20,000 | batch | 1.00, 1.00, 0.99, 1.01 | 1.00, 1.00, 1.01, 1.01 | 1.00, 1.00, 1.01, 1.00 |

Medians, ns per element, mean of four rounds (range):

| Size | Wake | `vec` | `even` | `guided` | `guidedNC` | `guidedJ` |
|---|---|---|---|---|---|---|
| 15,000 | loop | 105.4 (104.1–106.7) | 21.1 | 20.1 (19.7–20.7) | 20.3 (20.1–20.6) | 20.0 (19.8–20.1) |
| 15,000 | batch | 105.9 (104.1–106.6) | 21.2 (21.1–21.3) | 19.9 (19.7–20.1) | 20.2 (20.0–20.6) | 19.8 (19.8–19.9) |
| 20,000 | loop | 104.1 (104.1–104.2) | 20.8 | 18.8 (18.7–19.1) | 18.8 (18.7–19.0) | 18.8 (18.7–19.1) |
| 20,000 | batch | 104.2 (104.0–104.2) | 20.9 (20.8–21.1) | 18.8 (18.7–19.0) | 18.7 (18.7–18.8) | 18.8 (18.7–18.9) |

- **`guided` ÷ `guidedNC` is 0.97–1.03 and `guidedJ` ÷ `guidedNC` 0.96–1.01** in
  every round-cell, under either wake. K's back-to-back cost does not occur on Z,
  so there is none for the late join to remove, and it costs nothing (`guidedJ`
  ÷ `guided` 0.97–1.01).
- **The wake does not move the medians** (each rule's loop and batch means within
  1%).

## 2. Trace: twelve runners under every rule

Range over the four rounds:

| Size | Wake | Rule | Caller's share | First worker (µs) | Runners | Call end (µs) | Submit (µs) |
|---|---|---|---|---|---|---|---|
| 15,000 | loop | `guided` | 0.102 | 5.3–5.4 | 12 | 288–305 | 18.0–18.3 |
| 15,000 | loop | `guidedNC` | 0 | 5.3 | 12 | 297–301 | 19.1–19.2 |
| 15,000 | loop | `guidedJ` | 0.102 | 5.3–5.4 | 12 | 290–294 | 18.1–18.2 |
| 15,000 | batch | `guided` | 0.102 | 4.7–5.5 | 12 | 292–296 | 17.8–17.9 |
| 15,000 | batch | `guidedNC` | 0 | 0.9–5.5 | 12 | 295–298 | 16.6–17.9 |
| 15,000 | batch | `guidedJ` | 0.102 | 0.9–5.5 | 12 | 291–298 | 16.6–17.9 |
| 20,000 | loop | `guided` | 0.102–0.104 | 5.3–5.4 | 12 | 368–369 | 18.1–18.5 |
| 20,000 | loop | `guidedNC` | 0 | 5.2–5.4 | 12 | 369–370 | 19.1–19.6 |
| 20,000 | loop | `guidedJ` | 0.102–0.104 | 5.3–5.5 | 12 | 369–372 | 18.0–18.8 |
| 20,000 | batch | `guided` | 0.102–0.104 | 0.7–5.5 | 12 | 368–379 | 16.7–18.5 |
| 20,000 | batch | `guidedNC` | 0 | 0.7–7.0 | 11–12 | 368–384 | 16.7–21.0 |
| 20,000 | batch | `guidedJ` | 0.093–0.104 | 0.7–5.6 | 12 | 368–376 | 16.7–17.9 |

- **K's four-runner state does not occur on Z**: all 12 threads run under every
  rule and wake (`guidedNC` once 11). The first worker starts within 5.6 µs (7.0
  once) whether the caller joins at once, late or not at all.
- **The caller does 9.3–10.4% of the elements** joining at once or late.
- **The submit figure on Gamma CDF is 16.6–21.0 µs under both wakes**, where on
  LogNormal the batch wake brought Z's to about 1 µs (unquiet note, 2026-12-02,
  dev's `PLAN.md` stage-1 entry) and M's reads 3.3–6.1. On Z's Gamma CDF row that
  figure does not measure the wake; not traced. Some batch-wake cells read a first
  worker at 0.7–0.9 µs, a worker already running when the call began; not traced
  either.

## For step 5

- **Z is a neutral control, as M is**: every B rule level under either wake;
  the late join neither helps nor costs here.
- With K (the late join removes the back-to-back cost) and I (it keeps the busy
  caller's gain after a gap), the four machines are consistent with the caller
  always taking part through the late join, and with no fine gap sweep or
  back-to-back threshold [Z's reading; the user decides].

## Not covered

Gaps other than 0 (I's run covers them). Cheap rows (the floor rules of stage 2).
