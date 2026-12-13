# M1: the pool prototype on the even-range split — 4 against 8 threads, and the trace

2026-11-29, Mac Mini M1 (Macmini9,1: 4 performance + 4 efficiency cores, NEON),
macOS 27.2.1, AppleClang 21.0.0, `proto/v3.0.0-pool-wake` at `06bc3f1` (code
`71f527a`, the even-range split), Release, corvus v1.2.0 as the prototype pins
it. This is M's sitting of the dev branch's `PLAN.md`, "Prototype sitting —
runbook" (parts C and D; A and B were K's and Z's), run once, on the split.
Mains power, desktop (`environment.txt`, `pmset -g`).

## L1 on the prototype

0 warnings; `system_inspector --quick`: 8 logical cores, NEON; correctness
137/137 in 139 s (`l1_ctest_summary.txt`).

## Conditions

Screen locked, `caffeinate` held, launched detached outside the sandbox
(`quiet_run.sh.txt`). Gate before every binary: ambient CPU (100 − `top`'s
idle) below 8% in two consecutive 10 s windows, with nineteen of the user's
processes stopped (`SIGSTOP`) before each sample and resumed after each item:
the 2026-11-24 list (indexing, media analysis, sync) plus Bartender 7,
FollowUpUI, Siri and Grammarly, which held ambient at 13–15% on their own
tonight. The four part C processes started at 6.7, 6.9, 4.7 and 4.4%; the
eighteen trace cells at 3.8–7.7% (`run.txt`). Not suspendable and present
through the run: Backblaze's `bzfilelist` (5–12% of a core), `locationd`, and
Time Machine's `backupd` between items (gated out; it blocked the gate for 20–30
min at a time). Two earlier launches tonight were abandoned to Time Machine and
a Spotlight pass (`mds` at 25–50% for twelve minutes); their partial rounds are
not records and are not here. `powermetrics --samplers cpu_power -i 5000`,
started by the user with sudo, ran alongside (`powermetrics_c.md`: per process,
mean E- and P-cluster active residency; the raw log is not committed).

## C. 4 against 8 threads, spaced and back to back

`batch_gap_bench --dist Poisson,LogNormal,GammaCDF` at nine sizes and gaps of
0, 2 ms and 20 ms (busy caller), `LIBSTATS_THREAD_COUNT` 4 and 8, two rounds
(`r<k>_gap_t<n>.csv`; `report.py.txt` makes the tables). Round-to-round: 324 cells, 8 differ by more than 1.2×; largest 1.45× (Poisson PDF, 4 threads, 100,000, none, PARALLEL), 1.70× (LogNormal PDF, 8 threads, 4,096, 20 ms, PARALLEL), 2.00× (Poisson PDF, 4 threads, 50,000, none, PARALLEL).
Stop check (PARALLEL more than 1.25× slower than VECTORIZED at 25,000 or above): none.

## C. PARALLEL as a fraction of VECTORIZED (mean of two rounds)

| Row | Threads | Gap | 4,096 | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 | 50,000 | 100,000 | 200,000 | 1.25× from |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Poisson PDF | 4 | none | 1.16 | 0.68 | 0.61 | 0.57 | 0.51 | 0.46 | 0.53 | 0.36 | 0.29 | 10,000 |
| Poisson PDF | 4 | 2 ms | 1.43 | 0.90 | 0.75 | 0.70 | 0.58 | 0.52 | 0.39 | 0.33 | 0.30 | 12,500 |
| Poisson PDF | 4 | 20 ms | 1.51 | 0.96 | 0.85 | 0.77 | 0.62 | 0.56 | 0.42 | 0.34 | 0.31 | 15,000 |
| Poisson PDF | 8 | none | 1.17 | 0.71 | 0.62 | 0.57 | 0.50 | 0.48 | 0.36 | 0.30 | 0.26 | 10,000 |
| Poisson PDF | 8 | 2 ms | 1.78 | 0.83 | 0.75 | 0.68 | 0.58 | 0.50 | 0.37 | 0.30 | 0.27 | 12,500 |
| Poisson PDF | 8 | 20 ms | 2.38 | 1.17 | 0.96 | 0.85 | 0.67 | 0.61 | 0.41 | 0.32 | 0.28 | 20,000 |
| LogNormal PDF | 4 | none | 1.42 | 1.20 | 0.91 | 0.83 | 0.71 | 0.66 | 0.51 | 0.39 | 0.33 | 20,000 |
| LogNormal PDF | 4 | 2 ms | 2.80 | 1.43 | 1.32 | 1.54 | 1.01 | 0.88 | 0.59 | 0.44 | 0.35 | 50,000 |
| LogNormal PDF | 4 | 20 ms | 2.11 | 1.59 | 1.54 | 1.54 | 1.28 | 1.00 | 0.62 | 0.46 | 0.37 | 50,000 |
| LogNormal PDF | 8 | none | 1.98 | 1.18 | 1.03 | 0.90 | 0.78 | 0.68 | 0.50 | 0.40 | 0.31 | 20,000 |
| LogNormal PDF | 8 | 2 ms | 3.08 | 1.73 | 1.40 | 1.19 | 0.98 | 0.85 | 0.57 | 0.41 | 0.32 | 50,000 |
| LogNormal PDF | 8 | 20 ms | 3.75 | 2.46 | 1.95 | 1.59 | 1.29 | 1.14 | 0.69 | 0.45 | 0.34 | 50,000 |
| Gamma CDF | 4 | none | 0.31 | 0.29 | 0.29 | 0.29 | 0.29 | 0.28 | 0.28 | 0.28 | 0.28 | 4,096 |
| Gamma CDF | 4 | 2 ms | 0.32 | 0.30 | 0.30 | 0.29 | 0.29 | 0.28 | 0.28 | 0.28 | 0.28 | 4,096 |
| Gamma CDF | 4 | 20 ms | 0.33 | 0.30 | 0.30 | 0.29 | 0.26 | 0.27 | 0.28 | 0.28 | 0.28 | 4,096 |
| Gamma CDF | 8 | none | 0.28 | 0.25 | 0.24 | 0.24 | 0.23 | 0.24 | 0.23 | 0.23 | 0.23 | 4,096 |
| Gamma CDF | 8 | 2 ms | 0.27 | 0.25 | 0.24 | 0.24 | 0.23 | 0.24 | 0.23 | 0.23 | 0.23 | 4,096 |
| Gamma CDF | 8 | 20 ms | 0.29 | 0.26 | 0.25 | 0.25 | 0.23 | 0.24 | 0.23 | 0.24 | 0.23 | 4,096 |

## 8 threads against 4, forced PARALLEL time (below 1: 8 is faster)

| Row | Gap | 4,096 | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 | 50,000 | 100,000 | 200,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Poisson PDF | none | 1.01 | 1.05 | 1.02 | 1.01 | 0.98 | 1.02 | 0.66 | 0.77 | 0.90 |
| Poisson PDF | 2 ms | 1.25 | 0.93 | 1.00 | 0.96 | 1.00 | 0.96 | 0.95 | 0.92 | 0.89 |
| Poisson PDF | 20 ms | 1.57 | 1.21 | 1.12 | 1.10 | 1.09 | 1.08 | 0.97 | 0.93 | 0.91 |
| LogNormal PDF | none | 1.41 | 0.98 | 1.14 | 1.08 | 1.09 | 1.03 | 0.97 | 1.02 | 0.94 |
| LogNormal PDF | 2 ms | 1.10 | 1.21 | 1.06 | 0.78 | 0.96 | 0.96 | 0.98 | 0.93 | 0.90 |
| LogNormal PDF | 20 ms | 1.78 | 1.55 | 1.27 | 1.03 | 1.01 | 1.14 | 1.11 | 0.99 | 0.92 |
| Gamma CDF | none | 0.89 | 0.84 | 0.82 | 0.83 | 0.81 | 0.83 | 0.84 | 0.82 | 0.82 |
| Gamma CDF | 2 ms | 0.85 | 0.83 | 0.81 | 0.81 | 0.82 | 0.85 | 0.84 | 0.83 | 0.85 |
| Gamma CDF | 20 ms | 0.88 | 0.88 | 0.83 | 0.86 | 0.82 | 0.83 | 0.83 | 0.86 | 0.83 |

## ns per element, VECTORIZED (V) and PARALLEL (P), mean of two rounds

| Row | Threads | Gap | 4,096 | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 | 50,000 | 100,000 | 200,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Poisson PDF | 4 | none | 9.1 / 10.6 | 9.2 / 6.2 | 9.1 / 5.5 | 9.1 / 5.2 | 9.2 / 4.7 | 9.3 / 4.3 | 9.6 / 5.1 | 10.1 / 3.6 | 9.2 / 2.7 |
| Poisson PDF | 4 | 2 ms | 9.1 / 13.1 | 9.2 / 8.2 | 9.1 / 6.9 | 9.1 / 6.4 | 9.1 / 5.3 | 9.2 / 4.8 | 9.2 / 3.6 | 9.2 / 3.1 | 9.3 / 2.8 |
| Poisson PDF | 4 | 20 ms | 9.2 / 13.9 | 9.2 / 8.9 | 9.2 / 7.8 | 9.2 / 7.0 | 9.2 / 5.7 | 9.2 / 5.2 | 9.2 / 3.9 | 9.2 / 3.2 | 9.2 / 2.8 |
| Poisson PDF | 8 | none | 9.1 / 10.7 | 9.2 / 6.5 | 9.1 / 5.6 | 9.1 / 5.2 | 9.1 / 4.6 | 9.2 / 4.4 | 9.2 / 3.3 | 9.3 / 2.8 | 9.3 / 2.4 |
| Poisson PDF | 8 | 2 ms | 9.1 / 16.3 | 9.2 / 7.6 | 9.1 / 6.8 | 9.1 / 6.2 | 9.1 / 5.3 | 9.1 / 4.6 | 9.2 / 3.4 | 9.2 / 2.8 | 9.2 / 2.5 |
| Poisson PDF | 8 | 20 ms | 9.1 / 21.8 | 9.2 / 10.7 | 9.2 / 8.8 | 9.2 / 7.8 | 9.2 / 6.2 | 9.2 / 5.6 | 9.2 / 3.7 | 9.2 / 2.9 | 9.2 / 2.6 |
| LogNormal PDF | 4 | none | 3.8 / 5.4 | 4.0 / 4.8 | 4.0 / 3.7 | 4.0 / 3.3 | 4.0 / 2.8 | 3.9 / 2.6 | 3.9 / 2.0 | 4.0 / 1.5 | 4.0 / 1.3 |
| LogNormal PDF | 4 | 2 ms | 3.9 / 10.9 | 3.9 / 5.6 | 4.0 / 5.3 | 4.0 / 6.1 | 3.9 / 4.0 | 3.9 / 3.4 | 3.9 / 2.3 | 3.9 / 1.7 | 3.9 / 1.4 |
| LogNormal PDF | 4 | 20 ms | 4.0 / 8.5 | 4.0 / 6.3 | 4.1 / 6.2 | 4.0 / 6.2 | 4.0 / 5.1 | 3.9 / 3.9 | 3.9 / 2.4 | 3.9 / 1.8 | 3.9 / 1.4 |
| LogNormal PDF | 8 | none | 3.9 / 7.7 | 4.0 / 4.7 | 4.0 / 4.2 | 4.0 / 3.6 | 4.0 / 3.1 | 3.9 / 2.7 | 3.9 / 1.9 | 3.9 / 1.6 | 4.0 / 1.2 |
| LogNormal PDF | 8 | 2 ms | 3.9 / 12.0 | 3.9 / 6.8 | 4.0 / 5.6 | 4.0 / 4.8 | 3.9 / 3.8 | 3.9 / 3.3 | 3.9 / 2.2 | 3.9 / 1.6 | 3.9 / 1.3 |
| LogNormal PDF | 8 | 20 ms | 4.0 / 15.1 | 4.0 / 9.7 | 4.1 / 8.0 | 4.0 / 6.4 | 4.0 / 5.1 | 3.9 / 4.5 | 3.9 / 2.7 | 3.9 / 1.8 | 3.9 / 1.3 |
| Gamma CDF | 4 | none | 293.2 / 92.2 | 293.4 / 86.3 | 293.4 / 86.2 | 293.1 / 85.1 | 292.8 / 83.5 | 293.0 / 82.9 | 293.1 / 81.7 | 293.1 / 81.7 | 294.2 / 81.8 |
| Gamma CDF | 4 | 2 ms | 294.0 / 94.7 | 293.2 / 87.7 | 293.1 / 86.8 | 293.0 / 85.5 | 292.6 / 84.0 | 293.0 / 83.2 | 293.2 / 82.4 | 293.3 / 81.6 | 293.6 / 81.4 |
| Gamma CDF | 4 | 20 ms | 293.6 / 97.6 | 293.7 / 88.1 | 293.6 / 88.8 | 298.3 / 85.9 | 324.1 / 85.2 | 305.3 / 83.3 | 292.7 / 82.1 | 293.6 / 81.6 | 293.7 / 81.5 |
| Gamma CDF | 8 | none | 293.7 / 82.0 | 293.8 / 72.4 | 293.7 / 70.5 | 293.4 / 70.4 | 292.8 / 68.0 | 292.8 / 69.2 | 293.2 / 68.3 | 293.3 / 67.2 | 293.8 / 67.3 |
| Gamma CDF | 8 | 2 ms | 292.9 / 80.2 | 294.1 / 72.8 | 294.4 / 70.2 | 293.0 / 69.1 | 293.0 / 68.8 | 293.3 / 70.5 | 302.5 / 69.5 | 293.6 / 68.2 | 294.0 / 68.8 |
| Gamma CDF | 8 | 20 ms | 293.2 / 85.7 | 294.5 / 77.8 | 293.4 / 74.0 | 293.4 / 73.8 | 301.9 / 69.7 | 293.0 / 69.1 | 292.9 / 68.2 | 293.6 / 69.8 | 293.4 / 68.0 |

1. **The spaced crossover at the 1.25× margin, 2 ms gap**: Poisson PDF 12,500
   at 4 and at 8 threads; LogNormal PDF 50,000 at either; Gamma CDF at or below
   4,096. Back to back: 10,000, 20,000 and 4,096. The same gates as K's at 2 ms.
2. **20 ms costs more than 2 ms here**, unlike K, where 20 ms reads as 2 ms.
   Poisson's gate moves to 15,000 (4 threads) and 20,000 (8); LogNormal's stays
   at 50,000 but 25,000 reads 1.00 (4) and 1.14 (8) against 0.88 and 0.85 at
   2 ms. Below 12,500 the 8-thread cost after 20 ms is 1.3–1.5× the cost after
   2 ms (Poisson at 4,096: 2.38 against 1.78; LogNormal 3.75 against 3.08).
   Gamma CDF does not move with the gap at all (0.23–0.33 everywhere).
3. **8 threads against 4**: Gamma CDF is 0.81–0.89 at every size and gap, so
   the four extra workers buy 1.2×, not 2× (part D says why). Poisson is faster
   on 8 only from 50,000 back to back (0.66–0.90) and after 2 ms (0.89–0.95),
   and slower after 20 ms below 50,000 (1.08–1.21). LogNormal on 8 is level or
   slower below 50,000 at every gap (0.96–1.21 after 2 ms, 1.01–1.78 after
   20 ms) and faster only from 100,000 after a gap.
4. **Three odd cells, two of them one transient.** Poisson at 4 threads back
   to back read 6.8 and 4.3 ns at 50,000 and 100,000 in round 1 against 3.4 and
   2.9 in round 2, with VECTORIZED raised in the same stretch (11.1 against
   9.2), and Gamma CDF's VECTORIZED after 20 ms read 304–357 ns at 15,000–25,000
   in round 1 against 292 in round 2: one episode in the first process, round 2
   clean, re-checked in `followup/` (F1). The third is repeatable: LogNormal at
   4 threads after 2 ms reads 5.9 and 6.4 ns at 15,000 in the two rounds,
   against 5.3 at 12,500 and 3.9 at 20,000, and nothing like it at 8 threads
   (4.7); traced in `followup/` (F2).
5. **At 4,096 PARALLEL forks** here as on K (Poisson 1.16–2.38, LogNormal
   1.42–3.75); Gamma CDF 0.27–0.33.

Cluster residency per process (mean over the 5 s samples inside it):

| Process | Samples | E residency % | E MHz | P residency % | P MHz | per-CPU active % (0–3 E, 4–7 P) |
|---|---|---|---|---|---|---|
| C round 1 threads 4 | 46 | 42.4 | 1404 | 99.2 | 3143 | 23 19 15 13 49 42 37 30 |
| C round 1 threads 8 | 46 | 33.4 | 1335 | 99.1 | 3151 | 20 18 15 14 41 40 36 33 |
| C round 2 threads 4 | 46 | 26.4 | 1218 | 98.7 | 3144 | 13 10 7 5 40 31 37 38 |
| C round 2 threads 8 | 46 | 49.5 | 1398 | 97.8 | 3127 | 30 26 23 21 47 41 36 29 |

The P cluster is active through every process; the E cluster 26–50%, more
with 8 threads in round 2 (49.5%) and less with 4 (26.4%), with `bzfilelist`
and the agents also on it. Per-worker placement is not told apart by the probe.

## D. The trace (`trace/`)

`trace/README.md` has the per-cell table and the readings. In short: **no
stranded range on M**, and no two-valued cell; Gamma CDF at 8 threads reads
67.5–69.9 ns at 20,000 and 68.6–72.4 at 15,000 at every gap from 0 to 20 ms,
with all 8 workers used. What bounds the 8-thread call is the efficiency
cores: four ranges end at 800–850 µs and four at 1,330–1,350 µs, so the four
performance cores idle for the last 40% of every call, and 8 threads are
1.2× faster than 4 (81.9 ns), 7 threads 76.5. LogNormal at 10,000 reads
4.7–5.0 ns back to back at every thread count, and after a gap the cost rises
with the count (2 ms: 5.6 at 4 threads to 7.0 at 8; 20 ms: 5.9–6.5 to 9.4–10.2),
the later workers starting 37–71 µs in and their pieces running at about half
the back-to-back rate.

## What it decides

On M one thread count is not right at every size either, for a different
reason than on K and Z. 8 threads are worth having only on the costly row
(1.2×) and on the cheap rows from 50,000 back to back; after a 20 ms gap they
lose below 50,000 on every row. With one range per thread dealt evenly by
elements, the 8-thread call on the costly row is paced by the efficiency
cores: a work-proportional split, or more ranges than threads, would let the
performance cores take more (about 50 ns against 68 at 20,000 if the four fast
cores took their share, an estimate from the two piece rates, 316 and 520 ns
per element). A minimum work per range would keep LogNormal and Poisson from
waking workers whose wake-up costs more than their range.

## F. Follow-up (`followup/`)

Run after D under the same gate (`followup.sh.txt`; starts at 4.0–7.8%
ambient, `followup/run.txt`).

**F1, the round-1 episode re-checked** (`r3_*.csv`, `r4_*.csv`, one round each):
Poisson PDF at 4 threads back to back reads 4.25, 3.37, 2.93 and 2.71–2.75 ns at
25,000–200,000 in both, against round 2's 4.2, 3.4, 2.9 and 2.7 and round 1's
4.3, 6.8, 4.3 and 2.7; Gamma CDF's VECTORIZED after 20 ms reads 294, 296–301 and
294 at 15,000–25,000 against round 2's 292 and round 1's 304, 357 and 319. Round
1's three cells were one transient, and the C tables' means carry it: read
those cells from round 2 (Poisson 4 threads back to back crosses at 10,000 in
round 2 alone, as the table says; the 50,000 cell's 0.53 is 0.36 in round 2).

**F2, LogNormal PDF at 15,000 on 4 threads after 2 ms, traced** (`trace_r1.txt`,
`trace_r2.txt`: 12,500, 15,000 and 20,000 on 4 threads, 15,000 on 8, gaps 0,
2 ms, 20 ms). At 4 threads after 2 ms the workers wake at 8, 19–20 and 31 µs at
every size, and only 3 of the 4 are used: the first finishes its range before
the fourth wakes and takes the unclaimed range itself (6 pieces on one worker
at 12,500 and 15,000, 8 at 20,000). Per element that reads 5.3–5.6 at 12,500,
5.6–5.7 at 15,000 and 4.0 at 20,000 (back to back 4.0, 3.6, 2.9), with the
piece rate falling from 7.4 to 6.3 ns as the ranges lengthen. So the bench's
1.54 at 15,000 is the top of a plateau from 12,500 (P/V 1.40–1.42 in the
trace), not a dip at 15,000, and 20,000 is where the wake-up is amortized. At
8 threads 15,000 reads 4.7 after 2 ms with 6 workers used, as in the bench.

## Not covered

`--init` and `--auto` pool states; which core each worker ran on (the probe
cannot tell P from E; `powermetrics` gives only cluster residency). Files:
`quiet_run.sh.txt` and `trace_run.sh.txt` (the run), `followup.sh.txt`,
`report.py.txt`, `pm_summary.py.txt`, `gate_samples.txt` (the readings that
failed the gate, with the top consumers).

## Stop conditions

None met: no correctness failure (137/137), and PARALLEL is never more than
1.25× slower than VECTORIZED at 25,000 or above (the closest is LogNormal at
8 threads after 20 ms, 1.14 at 25,000).
