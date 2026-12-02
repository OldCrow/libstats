# M1: step 5 experiment E2, stage 0 — a sleeping gap against a busy one, with P/E placement

2026-12-02 UTC (2026-12-01 local), Mac Mini M1 (4 P + 4 E cores, NEON), macOS
27.2.1, AppleClang, Release. Library at `71f527a` code (the run reports
`c871b95`); probe `tools/bench/sched_probe.cpp` at `e77e56d` plus `SCHED_CPU`
(below; uncommitted at run time, committed as `70d44fd` after clang-format,
no code change). Screen locked, `caffeinate -is`
held, `powermetrics --samplers cpu_power -i 5000` alongside (started by the
user). M owes nothing under stage 0; it was run because Z and K were done and I
was unavailable, and to see whether M moves work between its P and E cores.

**Method.** The runbook's matrix (dev's `PLAN.md`, "What E2 needs built", stage
0) through M's gate instead of the 1-minute load (`e2s0_run.sh.txt`; ambient
CPU below 8% in two 10 s windows, the user's 19 noise processes suspended,
approved for this sitting): two rounds, each a busy then a sleeping gap
(`SCHED_GAP=sleep`), Gamma CDF 15,000 and 20,000, rules `vec`, `even`,
`guided` (the caller takes part) and `guidedNC` (it waits), gaps 0, 2 and 20
ms, 8 threads; each followed by a traced pass of `guided` and `guidedNC` at
20,000. **M extra**: the traced passes run with `SCHED_CPU=1`, and the same
traced pass at 4 threads. Gates passed at 4.0–7.0% ambient (`run.txt`); one 5-min
window failed before r1's sleeping pass (Spotlight, Time Machine's `backupd`
seen in the samples) and passed on retry.

**`SCHED_CPU=1`** (new, macOS on Apple silicon only): `pthread_cpu_number_np`
at each piece's start and end and at each call's start; a `#cpu` line per cell
with medians over the timed calls of the elements run on E cores (by the
piece's start CPU), the caller's own elements on them, the pieces that changed
CPU or cluster, ns per element of pieces on each cluster and the E-core runners;
and the fractions of calls that started on an E core and whose last-ending
piece ran on one. **CPUs 0–3 are the E cores, 4–7 the P cores**: checked before
the run by timing a fixed dependent loop per CPU number (8 threads: 109.4–109.7
µs per block on 0–3, 74.1–74.6 on 4–7), as `powermetrics` numbers them. The
tag costs two register reads per piece; the timed passes do not use it.

**Correctness.** All 144 cells bit-identical to `vec`.

## The sleeping gaps meet the runbook's stop condition

| Gap asked | Busy, achieved | Sleeping, achieved (median per cell) | over 1.5× |
|---|---|---|---|
| 2 ms | 2.000 | 3.006–3.019 ms | 16 of 16 |
| 20 ms | 20.000 | 28.4–30.0 ms | 13 of 16 (by under 0.2%) |

K's cause (macOS stretches short sleeps while the user is idle): unlocked, the
same `sleep_for(2 ms)` lasted 2.50 ms (`environment.txt`) and 20 ms lasted
24.4–25.0 ms (a smoke pass before the run, not committed). So **the sleeping
cells here are a ≈3 ms and a ≈30 ms gap**, accepted as such and not rerun
[user, 2026-12-02]. The 20 ms cells are at the 1.5×
line, not past it by a margin; the P/E finding below shows in the unlocked
smoke at 24–25 ms as well (`guidedNC`: 96% of elements on E cores, 94% of calls
starting on one), so it does not depend on the stretch.

## Results, mean of the two rounds, ns per element (median call)

| Size | Gap | vec busy / sleep | even busy / sleep | guided busy / sleep | guidedNC busy / sleep | guided ÷ guidedNC, busy / sleep |
|---|---|---|---|---|---|---|
| 15,000 | 0 | 293.7 / 294.1 | 68.4 / 72.4 | 63.2 / 63.0 | 63.1 / 63.6 | 1.00 / 0.99 |
| 15,000 | 2 ms (sleep ≈3) | 293.5 / 316.5 | 68.6 / 148.4 | 63.7 / 136.1 | 63.7 / 120.6 | 1.00 / 1.13 |
| 15,000 | 20 ms (sleep ≈30) | 292.9 / 581.8 | 71.0 / 414.0 | 64.3 / 400.8 | 64.2 / 400.3 | 1.00 / 1.00 |
| 20,000 | 0 | 292.7 / 293.0 | 67.9 / 67.6 | 62.0 / 62.1 | 62.0 / 62.1 | 1.00 / 1.00 |
| 20,000 | 2 ms (sleep ≈3) | 293.1 / 330.3 | 68.2 / 121.7 | 62.4 / 128.2 | 62.3 / 102.5 | 1.00 / 1.25 |
| 20,000 | 20 ms (sleep ≈30) | 292.8 / 532.9 | 69.1 / 362.4 | 63.0 / 328.5 | 63.2 / 316.8 | 1.00 / 1.04 |

Gap 0 has no gap in either mode. The ≈3 ms sleeping cells are bimodal between
rounds (traced 8-thread pass: `guided` 91.5 then 120.4, `guidedNC` 114.8 then
86.1; 4 threads 160 then 96), so their 1.13–1.25 is not a caller cost.

## Placement: where the pieces ran (Gamma CDF 20,000, traced, both rounds)

| Threads | Gap | Elements on E | Calls start on E | P / E ns per element in pieces | Runners | ns per element |
|---|---|---|---|---|---|---|
| 8 | any busy, and sleep 0 | 27–28% | 0% | 315 / 836–875 | 8 | 62–65 |
| 8 | sleep ≈3 ms | 34–47% | 22–26% | 376–614 / 876–889 | 8 | 86–120 |
| 8 | sleep ≈30 ms | **98–100%** | **90–100%** | — / 1,334–1,398 | 6–8.5 | 322–354 |
| 4 | any busy, and sleep 0 | 0% (`guidedNC` 11%: one worker) | 0% | 314 / — | 4 | 81–82 |
| 4 | sleep ≈3 ms | 0–11% | 0–14% | 325–626 / — | 4 | 95–161 |
| 4 | sleep ≈30 ms | **95–100%** | **90–100%** | — / 1,379–1,403 | 4 | 325–361 |

Under the busy gap the caller never starts on an E core; at 8 threads its
pieces run on P (315 ns) and four of its workers on E (836–875 ns), so the
caller's head start in E1's traces is the P/E split: the caller is always a P
runner and half the workers are E runners. At 4 threads everything is on P.
Pieces that change CPU mid-piece are 0–23%, cluster 0–15%.

## What it shows

1. **After a ≈30 ms sleep macOS runs the whole batch on the E cluster.** The
   caller wakes on an E core in 90–100% of calls and 95–100% of the elements
   run there, at 4 and at 8 threads, under either rule; the P cluster is idle.
   With 8 threads, 6–8.5 runners (median) share 4 E cores. E pieces run at 1,334–1,403 ns
   per element against 836–875 after a busy gap (the E cluster's clock too is
   down) and 315 on P. The workers sleep between calls under both gap modes;
   what changes is only the caller. That reads as the scheduler placing the
   process's threads together by recent utilisation: a caller busy 4% of the
   time moves the whole batch to E [inferred; `powermetrics` at 5 s cannot
   resolve a 6 ms call].
2. **That costs more than K's half-speed package.** After the ≈30 ms sleep
   VECTORIZED is 1.8–2.0× slower (293 → 533–582, its one thread on an E core)
   and PARALLEL 5.0–6.2× (63–64 → 317–401); PARALLEL's lead over VECTORIZED
   falls from 4.6× to 1.45–1.7×. K's sleep cost it 1.83–1.90× and kept a 4.2×
   lead; Z's kept it whole.
3. **The caller's choice is level after the sleep** (`guided` ÷ `guidedNC`
   1.00–1.04), as on K and Z, and level after a busy gap (1.00). The caller's
   head start on M after a busy gap is real (315 against 497 ns per element at
   8 threads, share 18.2–18.7%) but comes from cluster placement, not from a
   warm core, and the sleep removes it by moving the caller to E. M does not
   separate gate (b) from (c).
4. **The ≈3 ms sleep sits between the two states**: about a quarter of calls
   start on E, P pieces slow to 325–626 ns, and rounds disagree by up to 1.7×.
   A caller sleeping a few ms on M lands in a mixed, unstable placement.
5. `powermetrics` (`powermetrics_summary.md`): the P cluster's active
   frequency falls from 2,940–3,110 MHz in busy items to 2,100–2,740 in sleeping
   ones, while E residency rises from 47–56% to 50–70% at 8 threads. An item
   mixes gaps 0, 2 and 20 ms, so this only agrees with the traces in direction.

## For step 5

- **On M a caller that sleeps between batches loses the P cluster, not only
  its warm clock.** Any floor stage 2 sets from M's sleeping cells is a floor
  for E cores, at a quarter of the P rate; the busy-gap floor is a P-cluster
  floor. M's per-row cost needs both, or the sleeping case as its own key.
- **A remedy to test, not adopt**: the pool's workers run at the default QoS
  (`thread_pool.cpp` sets none; `work_stealing_pool.cpp` sets
  `USER_INITIATED`). Whether a higher worker QoS keeps the workers on P while
  the caller sleeps is a short probe experiment (the QoS a library may set on
  its own threads is a design question; the caller's QoS is the user's).
- M, like K, does not separate gate (b) from (c); I's run decides.
- Not covered: the 2 ms and 20 ms sleeping gaps as asked (≈3 and ≈30 ms
  here); cheap rows (stage 2); per-call frequency.
