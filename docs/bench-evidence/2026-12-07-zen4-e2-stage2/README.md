# Zen 4: E2 stage 2 — floor rules, the late join and its wait at 12 threads

2026-12-07 16:23–17:51 local, Asus TUF A16 (Ryzen 7 7445HS, 6 cores / 12
threads, AVX-512, on AC), Windows 11, clang-cl 22.1.3 (VS-bundled), Release.
Prototype at `e4cf24f` (clean; `environment.txt` has the probe's and library's
hashes). Power plan Turbo, screen locked, display held on, every probe process
opted out of power throttling; no Modern Standby entry or exit during the run
(`run.txt`).

**The question** (dev's `PLAN.md`, step 5, E2 stage 2; I's, K's and M's
records in `../2026-12-05-ivybridge-e2-stage2/`,
`../2026-12-06-kabylake-e2-stage2/` and `../2026-12-06-m1-e2-stage2/`): how
few helpers should a batch wake, as a floor F in µs of work per helper
(floor(N × cost ÷ F) helpers, none meaning the caller runs alone), with the
cost from the row (`r`) or the tier (`t`); does the late join (`guidedJ`) hold
up on cheap rows and after sleeping gaps; and does the yielding caller return
late on Windows, as it does on K and M?

**Method.** `e2_floor_z.ps1.txt` (`tools/bench/e2_floor_z.ps1` at `e4cf24f`):
the matrix of `tools/bench/e2_floor_run.sh` at 12 threads, two rounds, the gap
modes' order alternating, a 180 s start delay, the 8% CPU gate and a clock
probe before each process (`run.txt`: gates 1.6–4.6%, clock probe 628–706 ms).
Every process `SCHED_WAKE=batch`, `SCHED_JOIN_WAIT=yield`, `SCHED_JOIN_US=50`;
no `JOIN_ALT` (K and I found the bound's value makes no difference). Cheap rows:
Poisson and LogNormal PDF at 4,096, 6,000, 10,000, 15,000 and 25,000, busy gaps
0, 2 and 20 ms and sleeping gaps 2 and 20 ms. Gamma CDF at 15,000 and 20,000,
sleeping gaps only. 28 schedules per cell, then a traced pass of the floor-0
rules. `tables.md` is `tools/bench/e2_floor_analyze.py` on this directory;
section numbers below refer to it.

**Correctness and gates.** All 3,024 timed rows and every traced row
bit-identical to `vec`; no probe hung; every gate passed first time; every
process exited 0. `vec` per process agrees within 1.10× in every cell but
four LogNormal cells after a sleep (section 7: 1.28–1.46). Sleeping gaps:
2 ms came out 2.02–3.18 ms (median 2.53; the Windows timer), 20 ms
20.2–21.0 ms. The tables label them by the gap asked; section 0 lists the 88
2 ms cells over 1.5×.

**Finding: the probe's build has 13 warnings.** `sched_probe.build.txt`:
every one is clang-cl's `'getenv' is deprecated` (the MSVC CRT's
`_CRT_INSECURE_DEPRECATE`) at `sched_probe.cpp` lines 610–782, because the
build line does not define `_CRT_SECURE_NO_WARNINGS`. They do not change the
code generated. The stage-2 task's "warning-free under clang-cl" was not met
on this build line; the warnings were known when the probe was staged (dev's
`PLAN.md`, Z's session state). Not fixed here: a fix belongs in the probe,
with the user's decision.

**Costs** (section 1): Poisson 10.40–10.41 ns per element, LogNormal
2.06–2.08, the tier 4.63–4.65, Gamma CDF 104.3–104.7; within 1.01× between
processes. Z's cheap rows cost about half of K's and less than M's, so each
floor wakes fewer helpers here.

Helpers woken by `guided` (T−1 = 11 at most) at the five sizes:

| Floor | Poisson, row | LogNormal, row | either, tier |
|---|---|---|---|
| 10 µs | 4 6 10 11 11 | 0 1 2 3 5 | 1 2 4 6 11 |
| 25 µs | 1 2 4 6 10 | 0 0 0 1 2 | 0 1 1 2 4 |
| 50 µs | 0 1 2 3 5 | 0 0 0 0 1 | 0 0 0 1 2 |
| 100 µs | 0 0 1 1 2 | 0 0 0 0 0 | 0 0 0 0 1 |

## 1. Cheap rows: a floor of 10 µs on the row's cost is the best single choice

Time ÷ the cell's best, geometric mean over each state's cells (worst cell in
brackets), from section 3:

| Schedule | busy 0 | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|---|
| `guided` floor 0 | **1.021** (1.12) | 1.222 (2.42) | 1.345 (2.87) | 1.122 (1.88) | 1.483 (3.15) |
| `guided/F10r` | 1.180 (1.76) | **1.082** (1.31) | 1.188 (1.69) | **1.101** (1.65) | 1.242 (1.88) |
| `guided/F25r` | 1.364 (2.16) | 1.112 (1.51) | **1.129** (1.25) | 1.321 (2.06) | **1.157** (1.45) |
| `guided/F50r` | 1.627 (2.65) | 1.217 (1.59) | 1.138 (1.41) | 1.430 (1.88) | 1.213 (1.51) |
| `guidedJ` floor 0 | 1.191 (2.01) | 1.222 (2.49) | 1.362 (2.85) | 1.099 (1.81) | 1.500 (3.11) |
| `guidedJ/F10r` | 1.191 (1.76) | 1.127 (1.59) | 1.274 (3.18) | 1.167 (1.90) | 1.406 (2.79) |
| `guidedNC` floor 0 | 1.418 (2.16) | 1.311 (2.39) | 1.503 (3.22) | 1.220 (1.83) | 1.456 (3.01) |

- **`guided/F10r` has the lowest worst state**: at most 1.242 of the best,
  against 1.364 for F25r, 1.483 for floor 0 and 1.627 for F50r. Back to back
  it costs 0.16 over floor 0 (1.180 against 1.021), because LogNormal below
  15,000 wakes 0–3 helpers where floor 0's 11 win (section 2: LogNormal
  10,000 at floor 0 is 0.46 of `vec`).
- **After a gap, waking every helper costs most on small batches.** At floor
  0 after a busy 20 ms gap, LogNormal at 4,096 takes 7.9 ns per element
  against `vec`'s 3.0 (2.6×); after a 20 ms sleep, 24.3 against 8.1 (3.0×).
  A floor that wakes none or few is the cell's best there (section 2).
- **The row's cost beats the tier's** for every rule in every state, bar
  `guided` at F10 back to back (tier 1.175, row 1.180). The tier over-helps
  LogNormal (1–11 helpers at F10t against 0–5) and under-helps Poisson.
- **`guidedNC` is last in every state.** Back to back the caller's share is
  worth more here than on K: `guided` ÷ `guidedNC` at floor 0 is 0.47–0.70 on
  LogNormal and 0.83–0.95 on Poisson (section 4).
- **Z's best floor is lower than K's (25 µs) in µs, not in helpers.** Z's
  costs are 2–3× K's, so F10r here wakes about what F25r wakes on K for the
  same N. [Reading: a floor in µs of work is not machine-invariant
  across these two; the cross-machine choice is the user's.]

## 2. `guidedJ`: the caller does not return late on Windows

Traces at floor 0, medians per call, mean of two rounds (section 6):

| State | First worker (µs), all three rules | `guidedJ` join wait (µs) | p90 (µs) | Timeout frac |
|---|---|---|---|---|
| busy 0 ms | 0.9–1.4 (`guidedNC` Poisson ≥ 15,000: 4.3–4.5) | 0.0–0.1 | 0.1–0.8 | 0.000 |
| busy 2 ms | 8.0–8.9 | 0.0–0.1 | 0.1 | 0.000 |
| busy 20 ms | 15.0–17.0 | 0.1 | 0.2–0.3 | 0.000–0.010 |
| sleep 2 ms | 9.2–14.2 | 0.1 | 0.1–0.2 | 0.000 |
| sleep 20 ms | 35.2–52.8 | 0.3–0.5 | 0.6–0.9 | 0.000 |

- **The yielding caller is back within 1 µs** in every traced cell (p90 at
  most 0.9 µs), against 8–112 µs on K and 28–537 µs on M. The late return K
  and M saw is macOS's scheduler; on Windows `SwitchToThread`'s yield does
  not lose the caller's CPU. The 50 µs bound fired in one cell (LogNormal
  25,000 after busy 20 ms, 1% of calls).
- **The caller joining at once does not delay the first worker on Z**:
  `guided`, `guidedJ` and `guidedNC` start their first worker within 1–2 µs
  of each other in every state except sleep 20 ms, where single-cell spread
  is ±8 µs in every direction.
- **Back to back, `guidedJ` loses on small LogNormal batches**:
  `guidedJ` ÷ `guided` 1.67–1.98 at 4,096 and 6,000, 1.04–1.16 above
  (section 4). There the batch is 8–12 µs; `guidedJ` runs 4.5–5.5 runners
  with a caller share of 0 against `guided`'s 5.5–9 with 13%. **The cost is
  the wake, not the join** (the traces' `SubmitUs`, the time from the call's
  start until `submitBatch` returns): waking 11 helpers takes 16.6–17.3 µs
  under `guidedJ`, and waking 12 takes 18.4–18.7 under `guidedNC`, while the workers start at
  about 1 µs and the last piece ends at 6.5–8.5 µs. The helpers finish the
  batch before the caller leaves `submitBatch`, so it finds no piece left,
  and the call ends only when the wake returns. `guidedJ` reads as
  `guidedNC` here (4.15–4.20 against 4.47–4.49 ns per element at 4,096),
  which never joins. `guided`'s wake returns in 12.8–14.4 µs at 4,096 but
  2.7–3.0 µs at 6,000, its median call falling in the fast mode: `guided`'s
  and `guidedJ`'s P10 are 1.07–1.66 ns per element, so both have fast and
  slow calls (`guidedNC`'s P10 1.97–3.44). Not separated: what makes an
  11-helper `submitBatch` take 3 µs on
  one call and 17 µs on another [guess, not measured: whether the workers
  are still awake from the previous call]. A floor removes the case: F10r
  wakes 0 helpers at 4,096 and 1 at 6,000 on LogNormal.
- **Elsewhere `guidedJ` is level with `guided`**: 0.81–1.33 per round-cell,
  most within 0.92–1.10, and within 0.02 of it at floor 0 after every gap
  (section 3). With a floor it falls behind after busy 20 ms and sleep 20 ms
  (`/F10r` 1.274 and 1.406 against 1.188 and 1.242).

## 3. Gamma CDF after a sleep

Every floor-0 rule within 1.00–1.04 of the cell's best (section 3), and
`guided`, `guidedJ` and `guidedNC` 0.95–1.02 of each other per round-cell
(section 4). Row floors never cut helpers below 11 (N × 104 ns ÷ 100 µs ≥ 15)
and stay within 1.00–1.05: every `/F…r` schedule is floor 0 under another
name. The tier's cost under-helps it, as designed: F25t wakes 2–3 helpers
(2.1–3.6× the best), F50t one (2.9–6.3×), F100t none (4.8–5.8×). Twelve runners in
every traced cell; first worker at about 9 µs after 2 ms and 46–53 µs after
20 ms.

## 4. After a sleep the caller alone is slow

`vec` after a sleep reads Poisson 19.2–21.0 ns per element against a busy cost
of 10.4, LogNormal 4.0–8.1 against 2.06, and Gamma CDF 122–135 against 104
(section 2). The clock drops while the caller sleeps, as on K. After a 2 ms
sleep parallel wins from 4,096 on Poisson (best 0.54 of `vec`) and from
10,000 on LogNormal (0.70); after a 20 ms sleep LogNormal gains at most 20%
below 25,000. The three bimodal `vec` cells (section 7: LogNormal 6,000 after
2 ms, 4,096 and 6,000 after 20 ms, 1.34–1.46) are in this state. Their
ratios to `vec` are less certain than the rest; so are those of LogNormal
10,000 after 20 ms (1.28).

## 5. Crossover

Back to back a parallel rule wins from 4,096 on Poisson (0.52 of `vec`) and
from 6,000 on LogNormal (0.71; at 4,096 the best is a floor that wakes none,
1.00). After a busy 2 ms gap LogNormal gains nothing below 15,000 (0.99–1.00)
and Poisson wins from 4,096 (0.78). After a busy 20 ms gap LogNormal gains
5–8% at most at every size, and Poisson at 4,096 3%.

## 6. The late join by helpers woken, across the four machines

`tools/bench/e2_join_by_helpers.py` on I's, K's, M's and this directory:
`guidedJ` ÷ `guided` per round-cell, geometric mean, by the helpers the floor
woke. Z's:

| State | 0 | 1 | 2 | 3–10 | 11 |
|---|---|---|---|---|---|
| busy 0 | 1.00 | 1.06 | 1.00 | 1.00–1.01 | 1.12 (to 1.98) |
| busy gap | 1.00 | **1.45** (to 2.85) | 1.00 | 0.98–1.03 | 1.01 |
| sleep | 1.04 | **1.25** (to 1.99) | 1.07 | 0.95–1.11 | 1.03 |

With one helper after a busy gap: I 1.17, K 1.31, M 1.08, Z 1.45; from
two up, 0.92–1.07 everywhere. Z confirms I's, K's and M's provisional
reading: the late join loses with one helper and is level from two. On Z
the caller's yield costs under 1 µs, so the loss is not a late return.
[Reading: `guidedJ`'s caller idles until the first worker starts, 8–16 µs
after a gap on Z, and with one helper that wait is a large share of a
two-way split.] The 11-helper 1.12 back to back is section 2's LogNormal
at 4,096 and 6,000.

## For step 5

- **Z's floor: 10 µs on the row's cost** has the lowest worst state (at most
  1.242 of the best; 1.180 back to back). The row's cost beats the tier's.
  Against K's 25 µs and M's 50 µs busy / 10 µs sleeping, the floor in µs
  differs by machine. [Reading; the user decides whether the floor is per
  tier, per machine cost, or a helper count.]
- **The late join's late return is macOS's.** On Windows the yielding
  caller is back within 1 µs and the bound almost never fires. So the late
  join's cost on K and M is not a property of the rule but of the platform's
  yield. On Z the late join loses back to back on LogNormal at 4,096 and
  6,000 (1.7–2.0× `guided`) because the 11-helper wake outlasts the batch
  (`guidedNC` loses the same; a floor never wakes 11 helpers there), and with
  one helper after a gap (1.45; section 6), as on I, K and M: join at once
  with one helper, late from two.
- **`guidedNC` is never best on cheap rows**: the caller takes part.
- Gamma CDF after a sleep does not separate the floor-0 rules or the row
  floors on Z.
- Not covered: the sleeping key (no rule used it); `SCHED_JOIN_US` 100.
