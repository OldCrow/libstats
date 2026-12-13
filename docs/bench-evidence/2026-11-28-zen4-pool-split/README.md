# Zen 4: the even-range task split against the sitting before it, 10,000 to 25,000

2026-11-28, Asus TUF A16 (Ryzen 7 7445HS, 6 cores / 12 threads, Windows 11, on
AC), clang-cl 22.1.3, Release, `proto/v3.0.0-pool-wake` at `a85ee31`
(`parallelForSlices` deals even 64-element ranges, one per thread;
`include/libstats/platform/slice_ranges.h`). L1 on this build: 0 warnings,
correctness 137/137, AVX-512. Power plan Turbo, screen locked, display held on.

**Method.** The same bench, rows, gaps, thread counts and rounds as part C of
the sitting before it (`../2026-11-28-zen4-pool-proto/`, `974704a` code), at
the five sizes the change affects: `batch_gap_bench --dist
Poisson,LogNormal,GammaCDF --sizes 10000,12500,15000,20000,25000 --gaps
0,2000,20000`, `LIBSTATS_THREAD_COUNT` 6 and 12, two rounds. The bench was
rebuilt against this commit's library with the same flags. `quiet.ps1.txt`
uses dev's `scripts/windows_quiet_run.ps1`: every process launched directly and
opted out of power throttling, the display held on, a gate (CPU under 8% in
two 5-second samples) and a clock probe before each. `run.log`: gates 2.7 to
6.8%, probes 715 to 741 ms, no Modern Standby event in the run.
`compare.py.txt` derives the tables; it imports `analyze.py.txt` from the
sitting before.

**What is comparable.** VECTORIZED does not touch the pool, yet it reads up to
10.6% apart between the two sittings: differences under about 1.1x are within
sitting-to-sitting variation. Within this run, 10 of 180 timed cells differ by
more than 10% between rounds, the largest by 18%.

## PARALLEL ns/element: before, after, and the ratio (after / before)

| Row | Threads | Gap | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 |
|---|---|---|---|---|---|---|---|
| Poisson PDF | 6 | none | 4.5 → 4.2 (0.93) | 4.2 → 3.9 (0.93) | 4.1 → 3.7 (0.92) | 3.9 → 3.6 (0.91) | 3.7 → 3.6 (0.97) |
| Poisson PDF | 12 | none | 6.2 → 4.6 (0.74) | 4.2 → 4.0 (0.95) | 3.9 → 3.7 (0.95) | 3.8 → 3.4 (0.90) | 3.1 → 3.2 (1.02) |
| Poisson PDF | 6 | 2 ms | 8.0 → 7.5 (0.95) | 6.8 → 6.7 (0.98) | 6.6 → 6.1 (0.92) | 5.9 → 5.4 (0.92) | 5.3 → 5.3 (1.01) |
| Poisson PDF | 12 | 2 ms | 6.9 → 5.3 (0.76) | 4.8 → 4.6 (0.96) | 6.5 → 4.5 (0.68) | 4.0 → 4.0 (0.99) | 3.5 → 3.4 (0.98) |
| Poisson PDF | 6 | 20 ms | 8.9 → 9.2 (1.03) | 8.1 → 8.7 (1.07) | 7.1 → 7.5 (1.05) | 6.8 → 6.9 (1.02) | 6.5 → 6.6 (1.01) |
| Poisson PDF | 12 | 20 ms | 10.4 → 8.5 (0.81) | 7.5 → 6.9 (0.92) | 7.5 → 6.2 (0.83) | 5.5 → 5.2 (0.94) | 5.2 → 4.8 (0.93) |
| LogNormal PDF | 6 | none | 1.9 → 1.8 (0.98) | 1.6 → 1.6 (0.98) | 1.5 → 1.5 (1.02) | 1.3 → 1.2 (0.99) | 1.1 → 1.1 (0.99) |
| LogNormal PDF | 12 | none | 2.6 → 2.7 (1.02) | 2.3 → 2.2 (0.96) | 1.5 → 1.9 (1.25) | 1.3 → 1.6 (1.18) | 1.4 → 1.3 (0.94) |
| LogNormal PDF | 6 | 2 ms | 4.0 → 4.0 (1.00) | 3.4 → 3.5 (1.05) | 3.0 → 3.2 (1.08) | 2.3 → 2.6 (1.15) | 2.2 → 2.2 (0.99) |
| LogNormal PDF | 12 | 2 ms | 3.6 → 2.8 (0.77) | 2.5 → 2.4 (0.94) | 3.3 → 2.2 (0.68) | 2.0 → 1.8 (0.91) | 1.6 → 1.7 (1.00) |
| LogNormal PDF | 6 | 20 ms | 6.1 → 5.8 (0.94) | 5.4 → 5.1 (0.93) | 4.3 → 4.4 (1.02) | 3.5 → 3.6 (1.05) | 3.0 → 3.0 (1.00) |
| LogNormal PDF | 12 | 20 ms | 6.3 → 5.3 (0.84) | 4.5 → 4.4 (0.97) | 4.6 → 4.0 (0.86) | 3.8 → 3.2 (0.84) | 2.8 → 2.9 (1.03) |
| Gamma CDF | 6 | none | 33.8 → 28.4 (0.84) | 29.1 → 27.7 (0.95) | 33.2 → 27.5 (0.83) | 32.9 → 27.1 (0.82) | 28.2 → 27.1 (0.96) |
| Gamma CDF | 12 | none | 38.9 → 22.0 (0.57) | 21.2 → 21.6 (1.02) | 27.5 → 21.3 (0.78) | 25.3 → 20.9 (0.82) | 20.4 → 20.5 (1.01) |
| Gamma CDF | 6 | 2 ms | 38.8 → 40.8 (1.05) | 39.7 → 41.2 (1.04) | 34.9 → 40.4 (1.16) | 34.2 → 40.2 (1.18) | 39.4 → 38.7 (0.98) |
| Gamma CDF | 12 | 2 ms | 39.6 → 22.1 (0.56) | 21.4 → 21.7 (1.01) | 33.7 → 22.2 (0.66) | 25.7 → 21.1 (0.82) | 22.3 → 21.5 (0.97) |
| Gamma CDF | 6 | 20 ms | 39.6 → 43.1 (1.09) | 42.4 → 43.5 (1.02) | 36.8 → 41.7 (1.13) | 35.0 → 41.9 (1.20) | 39.0 → 41.2 (1.06) |
| Gamma CDF | 12 | 20 ms | 41.5 → 28.4 (0.68) | 29.9 → 26.6 (0.89) | 35.9 → 26.2 (0.73) | 26.9 → 23.5 (0.87) | 25.3 → 23.6 (0.93) |

- **The sawtooth is gone at 12 threads.** Gamma CDF reads 20.5–22.2 ns per
  element at every size back to back and after 2 ms, where it read 38.9 and
  27.5 back to back at the two sizes the old sizing left threads idle. Those
  cells (10,000 and 15,000 at 12 threads) gain 1.16–1.79x on every row with a
  gap, most on Gamma CDF; the sizes the old sizing already balanced (12,500,
  25,000) move by at most 1.12x.
- **6 threads after a gap read slower on Gamma CDF at 15,000 and 20,000**
  (1.13–1.20x) and on LogNormal at 20,000 after 2 ms (1.15x). At those sizes
  the old sizing used 5 of the 6 threads and the split uses all 6; that one
  more woken worker costs more than its share is a reading, not traced.
  Back to back the same cells are faster (0.82–0.83 on Gamma CDF).
- **LogNormal PDF back to back at 12 threads reads slower at 15,000 and
  20,000** (1.25x, 1.18x). The old sizing ran 7 and 10 tasks there, the split
  12; LogNormal costs 1–2 ns per element and is the row where 6 threads beat
  12 back to back at every size here. The old sizing's idle threads helped this
  row by accident.

## PARALLEL as a fraction of VECTORIZED (mean of two rounds), before in brackets

| Row | Threads | Gap | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 | 1.25x from (before) |
|---|---|---|---|---|---|---|---|---|
| Poisson PDF | 6 | none | 0.39 (0.43) | 0.36 (0.40) | 0.35 (0.39) | 0.33 (0.38) | 0.33 (0.35) | 10,000 (10,000) |
| Poisson PDF | 12 | none | 0.44 (0.60) | 0.38 (0.40) | 0.36 (0.38) | 0.33 (0.36) | 0.29 (0.30) | 10,000 (10,000) |
| Poisson PDF | 6 | 2 ms | 0.68 (0.76) | 0.60 (0.63) | 0.50 (0.60) | 0.48 (0.52) | 0.44 (0.45) | 10,000 (10,000) |
| Poisson PDF | 12 | 2 ms | 0.49 (0.66) | 0.41 (0.45) | 0.38 (0.59) | 0.35 (0.34) | 0.28 (0.30) | 10,000 (10,000) |
| Poisson PDF | 6 | 20 ms | 0.77 (0.71) | 0.67 (0.64) | 0.58 (0.56) | 0.55 (0.54) | 0.51 (0.52) | 10,000 (10,000) |
| Poisson PDF | 12 | 20 ms | 0.72 (0.83) | 0.55 (0.59) | 0.49 (0.58) | 0.41 (0.45) | 0.38 (0.40) | 10,000 (12,500) |
| LogNormal PDF | 6 | none | 0.87 (0.89) | 0.77 (0.78) | 0.73 (0.71) | 0.61 (0.61) | 0.54 (0.54) | 12,500 (12,500) |
| LogNormal PDF | 12 | none | 1.27 (1.25) | 1.05 (1.09) | 0.91 (0.73) | 0.75 (0.63) | 0.63 (0.67) | 20,000 (15,000) |
| LogNormal PDF | 6 | 2 ms | 1.89 (1.91) | 1.66 (1.54) | 1.52 (1.38) | 1.24 (0.98) | 1.04 (1.02) | none (none) |
| LogNormal PDF | 12 | 2 ms | 1.32 (1.68) | 1.10 (1.15) | 1.05 (1.50) | 0.81 (0.90) | 0.74 (0.75) | 25,000 (25,000) |
| LogNormal PDF | 6 | 20 ms | 2.07 (2.13) | 1.89 (1.90) | 1.62 (1.57) | 1.40 (1.30) | 1.19 (1.14) | none (none) |
| LogNormal PDF | 12 | 20 ms | 1.82 (2.23) | 1.60 (1.65) | 1.51 (1.75) | 1.23 (1.44) | 1.13 (1.12) | none (none) |
| Gamma CDF | 6 | none | 0.27 (0.32) | 0.27 (0.28) | 0.26 (0.32) | 0.26 (0.32) | 0.26 (0.27) | 10,000 (10,000) |
| Gamma CDF | 12 | none | 0.21 (0.37) | 0.21 (0.20) | 0.20 (0.26) | 0.20 (0.24) | 0.20 (0.20) | 10,000 (10,000) |
| Gamma CDF | 6 | 2 ms | 0.39 (0.37) | 0.39 (0.38) | 0.39 (0.33) | 0.38 (0.33) | 0.37 (0.38) | 10,000 (10,000) |
| Gamma CDF | 12 | 2 ms | 0.21 (0.38) | 0.21 (0.21) | 0.21 (0.32) | 0.20 (0.25) | 0.21 (0.21) | 10,000 (10,000) |
| Gamma CDF | 6 | 20 ms | 0.41 (0.37) | 0.41 (0.40) | 0.40 (0.35) | 0.40 (0.33) | 0.39 (0.37) | 10,000 (10,000) |
| Gamma CDF | 12 | 20 ms | 0.27 (0.39) | 0.25 (0.28) | 0.25 (0.34) | 0.22 (0.25) | 0.22 (0.24) | 10,000 (10,000) |

"1.25x from" is the smallest size from which PARALLEL is at least 1.25x faster
at every larger size measured here; with 25,000 the largest, "none" means not
within these sizes (the sitting before has the larger ones).

- **The 1.25x crossover at a 2 ms gap does not move**: Poisson PDF and Gamma
  CDF 10,000 at either count, LogNormal PDF 25,000 at 12 threads and above
  25,000 at 6. Back to back, LogNormal at 12 threads moves from 15,000 to
  20,000 (the slowdown above); after 20 ms, Poisson at 12 moves from 12,500 to
  10,000.
- **Stop check**: PARALLEL is nowhere more than 1.25x slower than VECTORIZED
  at 25,000 (worst 1.19, LogNormal, 20 ms, 6 threads; 1.14 before).

## 12 threads against 6 (PARALLEL time at 6 / time at 12), before in brackets

| Row | Gap | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 |
|---|---|---|---|---|---|---|
| Poisson PDF | none | 0.91 (0.72) | 0.98 (1.00) | 1.00 (1.04) | 1.05 (1.04) | 1.13 (1.19) |
| Poisson PDF | 2 ms | 1.43 (1.15) | 1.46 (1.43) | 1.37 (1.02) | 1.37 (1.49) | 1.55 (1.50) |
| Poisson PDF | 20 ms | 1.09 (0.86) | 1.26 (1.09) | 1.22 (0.96) | 1.31 (1.22) | 1.37 (1.26) |
| LogNormal PDF | none | 0.68 (0.72) | 0.73 (0.71) | 0.79 (0.98) | 0.80 (0.96) | 0.85 (0.82) |
| LogNormal PDF | 2 ms | 1.44 (1.11) | 1.49 (1.34) | 1.44 (0.91) | 1.47 (1.15) | 1.33 (1.35) |
| LogNormal PDF | 20 ms | 1.09 (0.98) | 1.16 (1.20) | 1.10 (0.92) | 1.14 (0.91) | 1.03 (1.06) |
| Gamma CDF | none | 1.29 (0.87) | 1.28 (1.37) | 1.29 (1.21) | 1.30 (1.30) | 1.32 (1.38) |
| Gamma CDF | 2 ms | 1.84 (0.98) | 1.90 (1.85) | 1.82 (1.03) | 1.91 (1.33) | 1.80 (1.77) |
| Gamma CDF | 20 ms | 1.52 (0.95) | 1.64 (1.42) | 1.59 (1.02) | 1.78 (1.30) | 1.75 (1.54) |

- **The thread-count answer is now smooth in size and set by cost and gap.**
  Gamma CDF: 12 threads faster at every size and gap (1.28–1.91x), where the
  sitting before read 0.87–1.85 depending on the size. Poisson PDF: level back
  to back (0.91–1.13), 12 faster with a gap (1.09–1.55). LogNormal PDF: 6
  faster back to back at every size (0.68–0.85), 12 faster with a gap
  (1.03–1.49).

## Not covered

Sizes above 25,000 (not re-run). K's machine, where the same sizing left 8 threads 5–7
tasks between 10,000 and 20,000. Whether the extra woken worker explains the
6-thread readings after a gap.
