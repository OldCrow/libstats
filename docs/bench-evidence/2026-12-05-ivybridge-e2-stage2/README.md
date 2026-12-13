# Ivy Bridge: E2 stage 2 — the floor rules, with `guidedJ` against `guided` and `guidedNC`

2026-12-06 UTC (2026-12-05 local), MacBook Pro 9,1 (i7-3820QM, 4 cores / 8
threads, AVX, no AVX2, no FMA), Linux Mint 22.3, kernel 7.0.0-44, GCC 13.3,
Release. `intel_cpufreq` in passive mode, governor `schedutil`, on AC. Library
and probe at `1ce48d9` (library code `731e039`, corvus v1.2.1; build, smoke
and command in `launch.txt`; correctness 137/137 with the five
`ThreadPoolSubmitBatch` tests). Claude closed, screen locked. Every process
started below a 1-minute load of 0.30 (`run.txt`: 0.02–0.29); 2 h 18 min in
all.

**The question** (dev's `PLAN.md`, "Stage 2 — where it stands and what each
machine needs"). Which floor F, and which cost (the row's or the tier's), lets
a cheap row's call wake floor(N × cost ÷ F) helpers without losing to
VECTORIZED or to floor 0; does the late join (`guidedJ`, bound 50 µs, yield
wait) cost anything on cheap rows or after a sleep; and is the bound's value
(50 against 100 µs) sensitive. On I the bound takes effect after a sleep,
where workers start 75–103 µs late.

**Method.** `e2_floor_run.sh.txt` with `T=8 MAX_LOAD=0.30 JOIN_ALT=100`: per
round `cheap_busy` (Poisson and LogNormal PDF, 4,096–25,000, busy 0, 2,
20 ms), `cheap_sleep` (sleeping 2, 20 ms), `gamma_sleep` (Gamma CDF 15,000
and 20,000, sleeping 2, 20 ms), 28 schedules per cell; the same for `guidedJ`
at a 100 µs bound; a traced pass at floor 0. Two rounds, the gap modes' order
alternating. `tables.md` is `e2_floor_analyze.py`'s output; the figures below
come from it.

**Correctness.** All 4,104 timed rows and the 432 rows of the traced passes
bit-identical to `vec`. No sleeping gap over 1.5× the one asked (2 ms:
2,164–2,174 µs; 20 ms: 20,165–20,176). `vec` steady per cell across processes
(max ÷ min ≤ 1.06; none over the 1.3 bimodality guard).

**Two disturbances, both outside the probe.** (1) In `r2_sleep_cheap_j100`,
20 consecutive cells (LogNormal 6,000 asleep 20 ms but its `vec`, all of
10,000 asleep 2 ms, and 10,000 asleep 20 ms's `vec`) slept about 100 µs short of every other sleeping cell
(2,066 against 2,171 µs; 20,068 against 20,172) and ran at the busy clock
(`vec` 12.8–13.4 ns against 40.5–43.5): the package was held awake from
outside the probe [inference; nothing logged it]. One Gamma CDF cell in
`r2_sleep_gamma` has the same signature. Section 5 of `tables.md` reads these
as a 0.65–0.67 bound sensitivity; they are not. (2) `r2_busy_cheap_j100`'s
process started cold: its cost lines read 6% high (Poisson 35.98, LogNormal
12.74 against 33.96–34.05 and 12.00–12.08 elsewhere), as does its first cell
(Poisson 4,096 back to back, `vec` 36.06 against 34.07; section 5's 1.22);
its later `vec` cells match round 1 within 3%. Everything below excludes
neither, but no conclusion rests on those cells.

## 1. On I a cheap call costs 3.2–3.6× more after a sleep

`vec`, ns per element, mean of two rounds:

| Row | Busy, any gap | Asleep 2 ms | Asleep 20 ms |
|---|---|---|---|
| Poisson | 33.97–34.18 | 107.98–113.51 | 108.04–112.58 |
| LogNormal | 11.95–12.58 | 40.86–43.46 | 40.74–42.89 |
| Gamma CDF | 780 (stage 0) | 787–791 | 1,233–1,568 |

Stage 0 found a 2 ms sleep "barely cools I" (Gamma CDF 1.01×); that holds
only for a call long enough to recover its own clock (12 ms). A cheap call
(50 µs–1 ms) after a 2 ms sleep runs at the low clock throughout [inference:
3.2–3.5× is the floor-against-turbo ratio stage 0 saw; no frequency sampled].
So the busy cost the rule uses understates a sleeping caller's cost 3.2–3.6×
on I's cheap rows, and the sleeping key matters on I after 2 ms too.

## 2. Floor 0 wins back to back; small calls after a gap want none

Each rule at floor 0 against `vec` (`tables.md` §2; best of the 28 in the last
column):

| Row | Size | State | vec | guided | guidedNC | guidedJ | Best ÷ vec |
|---|---|---|---|---|---|---|---|
| LogNormal | 4,096 | busy 0 | 11.97 | **7.75** | 8.30 | 8.02 | 0.65 |
| LogNormal | 4,096 | busy 2 ms | **12.45** | 18.63 | 34.50 | 18.66 | 1.00 |
| LogNormal | 4,096 | busy 20 ms | **12.58** | 19.47 | 28.66 | 19.14 | 1.00 |
| LogNormal | 4,096 | asleep 2 ms | 42.31 | 58.80 | 63.05 | 60.75 | 0.95 (F25r) |
| LogNormal | 6,000 | busy 2 ms | 12.32 | 13.97 | 27.91 | 13.93 | 1.00 (F100r) |
| LogNormal | 6,000 | asleep 20 ms | 41.68 | 45.21 | 44.22 | 44.90 | 0.92 (F100t) |
| LogNormal | 10,000 | busy 2 ms | 12.28 | **9.35** | 20.25 | 9.53 | 0.76 |
| LogNormal | 10,000 | asleep 2 ms | 40.86 | **30.13** | 32.31 | 30.70 | 0.74 |
| Poisson | 4,096 | busy 2 ms | 34.11 | **22.12** | 48.51 | 22.46 | 0.64 |
| Poisson | 4,096 | asleep 20 ms | 108.04 | **72.94** | 76.73 | 73.09 | 0.66 |
| Poisson | 25,000 | busy 0 | 34.10 | **7.86** | 8.09 | 7.89 | 0.23 |

- **Back to back every parallel rule wins at every size**, LogNormal 4,096
  included (49 µs of work; 0.65 of `vec`).
- **After a gap, busy or asleep, LogNormal below about 75 µs of work loses to
  `vec`** at floor 0: 4,096 1.39–1.55×, 6,000 1.08–1.16×. 10,000 (120 µs)
  wins (0.73–0.80). Poisson wins at every size and state (0.23–0.68 of
  `vec`; its smallest call is 140 µs).
- **I's busy-caller effect holds on cheap rows**: after a busy 2 or 20 ms gap
  `guided` reads 0.36–0.57 of `guidedNC` (`tables.md` §4; one round of
  LogNormal 4,096 after 20 ms 0.92), and `guidedNC` loses to `vec` at every
  LogNormal size and at Poisson up to 6,000. A
  waiting caller lets the package clock drop, as stage 0 found on Gamma
  CDF. Back to back the caller gains 2–11% (0.89–0.98); after a sleep
  0.87–1.03.

## 3. The floors: per-row cost, F25 at best, and only after a gap

Time ÷ the cell's best, geometric mean over the state's cells (worst cell in
brackets), cheap rows (`tables.md` §3):

| Rule | Cost / F | busy 0 | busy 2 ms | busy 20 ms | asleep 2 ms | asleep 20 ms |
|---|---|---|---|---|---|---|
| guided | 0 | **1.003** (1.01) | 1.061 (1.50) | 1.072 (1.55) | 1.065 (1.47) | 1.064 (1.39) |
| guided | row 25 | 1.104 (1.38) | **1.045** (1.18) | **1.046** (1.19) | **1.039** (1.32) | **1.053** (1.32) |
| guided | row 100 | 1.582 (1.99) | 1.134 (1.48) | 1.136 (1.44) | 1.154 (1.40) | 1.154 (1.44) |
| guided | tier 25 | 1.081 (1.31) | 1.085 (1.54) | 1.090 (1.56) | 1.089 (1.53) | 1.094 (1.46) |
| guidedJ | 0 | 1.011 (1.03) | 1.064 (1.50) | 1.077 (1.52) | 1.076 (1.52) | 1.067 (1.39) |
| guidedJ | row 25 | 1.146 (2.13) | 1.085 (1.50) | 1.097 (1.52) | 1.076 (1.39) | 1.078 (1.43) |
| guidedJ | row 50 | 1.292 (2.14) | 1.118 (1.35) | 1.118 (1.37) | 1.098 (1.30) | 1.133 (1.37) |

- **No single floor fits both states on I.** Floor 0 is best back to back
  (1.003) and costs 6–7% after a gap, its worst cell LogNormal 4,096 at
  1.39–1.55×. Under `guided` any floor of 25 µs or more costs 8–65% back to back, where
  helpers are cheap. A floor applied only after a gap (`guided`, F25 row
  cost) would take the gapped states from 1.061–1.072 to 1.039–1.053 and
  their worst cell from 1.39–1.55 to 1.18–1.32: a 1.5–2.5% gain in the
  geometric mean.
- **Under `guidedJ` no floor beats floor 0 in any state** (row 0 best in all
  five; tier 10 level). The floors that help `guided` after a gap hurt
  `guidedJ` back to back more (row 25: 1.146, worst 2.13).
- **The row's cost is the safer of the two.** At F ≥ 25 the tier's cost
  (20.2 ns, the geometric mean) over-helps LogNormal (12.0) and under-helps
  Poisson (34.0); on Gamma CDF (780) it under-helps by design: at tier 100
  Gamma CDF reads 1.58–1.68× its best (worst 1.99), at tier 50 1.04–1.07.
  Under the row's cost every floor keeps Gamma CDF within 1.02 of its best
  (worst 1.03). At F10 the two costs are level.
- Gamma CDF after a sleep (`tables.md` §2): `guided` and `guidedJ` 0.88–0.95
  of `guidedNC`, 0.20 of `vec` after 2 ms and 0.28–0.34 after 20 ms.

## 4. The late join costs 0–3% on cheap rows; the bound fires after a sleep

`guidedJ` ÷ `guided` at floor 0, per round (`tables.md` §4): 0.99–1.03 back to
back (LogNormal 1.00–1.03, Poisson 0.99–1.01), 0.94–1.03 after a busy gap,
0.96–1.07 after a sleep, Gamma CDF 0.99–1.07.

Trace at floor 0 (`tables.md` §6, medians per call):

| State | First worker (µs), guided / guidedJ / guidedNC | `guidedJ` wait (µs), median / p90 | Timeouts at 50 µs |
|---|---|---|---|
| busy 0 | 8.2–8.9 / 8.4–9.1 / 8.6–9.7 | 3.5–4.7 / 4.7–5.8 | 0 |
| busy 2, 20 ms | 11.2–15.6 / 12.2–13.8 / 13.4–15.9 | 7.7–9.1 / 9.2–14.3 | 0–0.001 |
| asleep 2, 20 ms, cheap | 77–84 / 83–88 / 84–97 | 40–46 / 52–355 | 9–23% |
| asleep, Gamma CDF | 41–70 / 34–93 / 52–86 | 15–45 / 21–53 | 0–24% |

- **Back to back and after a busy gap the wait is short** (median 3.5–9 µs)
  and almost never reaches the bound; all threads run in most cells, but at
  LogNormal 4,096–6,000 after a gap 5–7 do (the call ends before the last
  wakes).
- **After a sleep the caller waits 40–46 µs and hits the 50 µs bound on
  9–23% of calls**; the first worker starts at 77–97 µs whichever rule. The
  bound caps the caller's idle time near 50 µs; p90s of 110–355 µs appear in
  six 20 ms cells [inference: preemption, as Z saw at the maximum].
- **The bound's value is insensitive between 50 and 100 µs**: `guidedJ` at
  100 ÷ at 50 is 0.97–1.06 at floor 0 and 0.99–1.05 over the floors in every
  cell but the three disturbed ones (section on disturbances).

## For step 5

- **On I, floor 0 with the per-row cost is the rule to beat, and with
  `guidedJ` it is the best rule in every state measured.** A floor only
  helps `guided` after a gap, by 1.5–2.5% in the geometric mean, and costs
  8–65% back to back; under `guidedJ` it helps nowhere. If a floor ships, it
  should use the row's cost (the tier's costs Gamma CDF up to 1.7× at
  F100) and be keyed on the time since the previous call.
- **The real crossover on I is LogNormal below about 75 µs of work after a
  gap** (1.08–1.55× slower than `vec`), not a floor question back to back.
  That is the threshold's job (the dispatch threshold that sends such calls to
  VECTORIZED), and it moves with the gap.
- **The late join's bound fires after a sleep on I (9–24% of calls) and costs
  nothing measurable**; 50 and 100 µs read the same. I's reading; the user
  decides, with K, M and Z.
- Not covered: frequency (not sampled); gaps between 2 and 20 ms; the outside
  wake that held the package for 20 cells is unidentified.
