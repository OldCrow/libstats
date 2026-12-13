# Kaby Lake: the even-range task split against the first sitting, 10,000 to 25,000

2026-11-29, MacBook Pro 14,1 (i7-7820HQ, 4 cores / 8 threads, macOS 13.7.8, on
AC), AppleClang 15, Release, `proto/v3.0.0-pool-wake` at `71f527a` (the split
is `a85ee31`; the later commits are a test brace and Z's evidence). corvus
v1.2.0, the prototype's pin. L1 on this build: 0 warnings, correctness
137/137, AVX2. Screen locked.

**Method.** The same bench, rows, gaps, thread counts and rounds as part C of
K's first sitting (`../2026-11-28-kabylake-pool-proto/`, `974704a` code), at
the five sizes the change affects: `batch_gap_bench --dist
Poisson,LogNormal,GammaCDF --sizes 10000,12500,15000,20000,25000 --gaps
0,2000,20000`, `LIBSTATS_THREAD_COUNT` 4 and 8, two rounds. The bench was
rebuilt against this commit's library with the flags of the library's own
translation units. `quiet_run.sh.txt` is the first sitting's script with the
sizes, binary and output folder changed. It holds `caffeinate` and starts each
run only when the 1-minute load is below 2.0: `run.txt` reads 1.75 to 1.99 at
the four starts. `compare.py.txt` derives the tables (`python3
compare.py.txt <this folder> ../2026-11-28-kabylake-pool-proto`).

**What is comparable.** VECTORIZED does not touch the pool, yet it reads up to
11.6% apart between the two sittings, so differences under about 1.1× are
within sitting-to-sitting variation. Within this run, 7 of 180 timed cells
differ by more than 10% between rounds. The largest is LogNormal PDF at 4
threads, 2 ms, 10,000 (34.5%); the next is Gamma CDF at 8 threads, 20 ms,
12,500 (23.3%).

## Tasks per call under the old sizing

The split runs one range per thread at every size here.

| Threads | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 |
|---|---|---|---|---|---|
| 4 | 3 | 4 | 4 | 4 | 4 |
| 8 | 5 | 6 | 7 | 7 | 8 |

At 4 threads the old sizing left one thread idle only at 10,000. At 8 threads
it left one to three idle from 10,000 to 20,000.

## PARALLEL ns/element: before → split (split / before)

| Row | Threads | Gap | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 |
|---|---|---|---|---|---|---|---|
| Poisson | 4 | none | 11.2 → 8.3 (0.74) | 11.2 → 7.8 (0.70) | 10.1 → 7.5 (0.75) | 9.8 → 7.3 (0.74) | 9.9 → 7.1 (0.72) |
| Poisson | 8 | none | 10.0 → 8.6 (0.86) | 9.1 → 7.8 (0.86) | 9.2 → 7.4 (0.80) | 8.4 → 6.7 (0.79) | 10.3 → 6.7 (0.65) |
| Poisson | 4 | 2 ms | 19.8 → 17.7 (0.90) | 16.6 → 15.4 (0.93) | 14.3 → 13.4 (0.94) | 12.3 → 12.1 (0.98) | 11.8 → 10.6 (0.89) |
| Poisson | 8 | 2 ms | 16.6 → 16.3 (0.98) | 15.1 → 14.0 (0.93) | 13.4 → 12.6 (0.94) | 10.5 → 10.6 (1.01) | 9.7 → 9.6 (0.99) |
| Poisson | 4 | 20 ms | 23.7 → 17.6 (0.74) | 15.3 → 15.0 (0.98) | 14.1 → 13.4 (0.95) | 12.5 → 11.8 (0.95) | 12.1 → 10.6 (0.87) |
| Poisson | 8 | 20 ms | 16.3 → 15.5 (0.95) | 13.9 → 13.3 (0.96) | 14.2 → 11.9 (0.84) | 10.8 → 10.9 (1.00) | 11.5 → 9.7 (0.84) |
| LogNormal | 4 | none | 4.1 → 4.3 (1.04) | 4.1 → 3.7 (0.90) | 3.3 → 3.4 (1.04) | 3.0 → 3.0 (1.00) | 3.0 → 2.7 (0.90) |
| LogNormal | 8 | none | 4.8 → 5.3 (1.09) | 4.2 → 4.3 (1.02) | 4.0 → 3.8 (0.97) | 3.2 → 3.3 (1.03) | 2.9 → 2.9 (0.99) |
| LogNormal | 4 | 2 ms | 14.8 → 10.0 (0.67) | 9.7 → 9.3 (0.97) | 8.9 → 9.0 (1.01) | 7.0 → 7.3 (1.04) | 6.0 → 6.1 (1.02) |
| LogNormal | 8 | 2 ms | 10.9 → 12.2 (1.12) | 10.3 → 10.5 (1.02) | 9.2 → 8.6 (0.93) | 7.2 → 7.1 (1.00) | 6.3 → 6.0 (0.95) |
| LogNormal | 4 | 20 ms | 15.1 → 11.4 (0.75) | 10.0 → 9.8 (0.98) | 8.4 → 8.6 (1.02) | 6.5 → 6.9 (1.07) | 6.3 → 5.9 (0.93) |
| LogNormal | 8 | 20 ms | 11.7 → 12.3 (1.05) | 10.6 → 10.1 (0.96) | 8.8 → 8.7 (0.99) | 7.0 → 6.9 (0.98) | 6.2 → 5.8 (0.93) |
| GammaCDF | 4 | none | 136.7 → 90.9 (0.67) | 105.4 → 91.0 (0.86) | 102.0 → 88.8 (0.87) | 100.5 → 87.2 (0.87) | 99.8 → 85.3 (0.86) |
| GammaCDF | 8 | none | 88.3 → 71.3 (0.81) | 80.0 → 61.3 (0.77) | 78.9 → 60.6 (0.77) | 68.2 → 59.1 (0.87) | 80.2 → 58.1 (0.73) |
| GammaCDF | 4 | 2 ms | 137.3 → 94.0 (0.68) | 98.5 → 92.8 (0.94) | 98.3 → 90.1 (0.92) | 93.1 → 87.4 (0.94) | 93.0 → 85.7 (0.92) |
| GammaCDF | 8 | 2 ms | 92.4 → 91.1 (0.99) | 117.7 → 90.7 (0.77) | 83.3 → 89.3 (1.07) | 72.0 → 86.3 (1.20) | 88.8 → 84.2 (0.95) |
| GammaCDF | 4 | 20 ms | 137.0 → 95.0 (0.69) | 101.2 → 91.9 (0.91) | 101.2 → 89.7 (0.89) | 96.3 → 87.1 (0.90) | 94.3 → 86.2 (0.91) |
| GammaCDF | 8 | 20 ms | 93.4 → 63.5 (0.68) | 104.8 → 68.5 (0.65) | 88.6 → 60.6 (0.68) | 72.3 → 60.8 (0.84) | 63.8 → 56.4 (0.88) |

- **The idle-thread sizes gain most, as on Z.** At 4 threads, 10,000 (3 tasks
  before) reads 0.67–0.75 of its old time on Gamma CDF at every gap, on
  LogNormal after a gap and on Poisson after 20 ms. At 8 threads, Gamma CDF
  back to back and after 20 ms reads 0.65–0.87 at 10,000–20,000.
- **Sizes the old sizing already balanced also read faster.** Poisson PDF back
  to back reads 0.70–0.75 at 4 threads at every size, including the four with
  4 tasks before, and Gamma CDF 0.86–0.87. These ratios are larger than the
  sitting-to-sitting variation, and PARALLEL/VECTORIZED moves by the same
  amount (below). Not traced.
- **Gamma CDF at 8 threads after a 2 ms gap reads as 4 threads.** It holds
  83–91 ns per element at every size in both rounds, the same as 4 threads
  (85–95). Back to back and after 20 ms the same row reads 56–76. Against the
  first sitting that is 1.07× and 1.20× slower at 15,000 and 20,000, and level
  elsewhere. The first sitting read 70–118 here, noisily, with no gap at which
  8 threads ran clearly faster. Poisson and LogNormal show no such step. Not
  traced. Z's second cost (6 threads slower after a gap on Gamma CDF at
  15,000–20,000) does not appear at 4 threads on K (0.92–0.94).
- **LogNormal PDF at 8 threads, 10,000, reads slower**: 1.09× back to back and
  1.12× after 2 ms. That is the same kind of cost as Z's LogNormal back to back
  at 12 threads (1.25× and 1.18× at 15,000 and 20,000), on the row that costs
  the fewest ns per element, and at the size where the old sizing ran 5 tasks
  on 8 threads.

## PARALLEL as a fraction of VECTORIZED (mean of two rounds), before in brackets

| Row | Threads | Gap | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 | 1.25x from (before) |
|---|---|---|---|---|---|---|---|---|
| Poisson | 4 | none | 0.37 (0.49) | 0.36 (0.48) | 0.34 (0.44) | 0.34 (0.42) | 0.33 (0.43) | 10,000 (10,000) |
| Poisson | 8 | none | 0.40 (0.43) | 0.36 (0.39) | 0.34 (0.39) | 0.31 (0.36) | 0.31 (0.44) | 10,000 (10,000) |
| Poisson | 4 | 2 ms | 0.80 (0.85) | 0.72 (0.72) | 0.62 (0.63) | 0.56 (0.53) | 0.49 (0.51) | 12,500 (12,500) |
| Poisson | 8 | 2 ms | 0.76 (0.72) | 0.65 (0.67) | 0.59 (0.58) | 0.49 (0.45) | 0.45 (0.42) | 10,000 (10,000) |
| Poisson | 4 | 20 ms | 0.76 (1.04) | 0.70 (0.67) | 0.61 (0.62) | 0.55 (0.53) | 0.49 (0.53) | 10,000 (12,500) |
| Poisson | 8 | 20 ms | 0.71 (0.69) | 0.62 (0.58) | 0.55 (0.60) | 0.50 (0.45) | 0.45 (0.47) | 10,000 (10,000) |
| LogNormal | 4 | none | 0.72 (0.64) | 0.60 (0.64) | 0.55 (0.50) | 0.47 (0.45) | 0.43 (0.45) | 10,000 (10,000) |
| LogNormal | 8 | none | 0.86 (0.75) | 0.72 (0.67) | 0.63 (0.62) | 0.53 (0.50) | 0.46 (0.46) | 12,500 (10,000) |
| LogNormal | 4 | 2 ms | 1.36 (2.09) | 1.28 (1.38) | 1.32 (1.31) | 1.09 (1.03) | 0.91 (0.86) | none (none) |
| LogNormal | 8 | 2 ms | 1.71 (1.55) | 1.54 (1.51) | 1.27 (1.37) | 1.07 (1.08) | 0.89 (0.95) | none (none) |
| LogNormal | 4 | 20 ms | 1.55 (2.09) | 1.42 (1.44) | 1.24 (1.18) | 1.00 (0.91) | 0.87 (0.83) | none (none) |
| LogNormal | 8 | 20 ms | 1.71 (1.65) | 1.44 (1.52) | 1.26 (1.28) | 1.00 (1.01) | 0.87 (0.87) | none (none) |
| GammaCDF | 4 | none | 0.31 (0.43) | 0.31 (0.34) | 0.30 (0.33) | 0.30 (0.33) | 0.29 (0.32) | 10,000 (10,000) |
| GammaCDF | 8 | none | 0.25 (0.28) | 0.21 (0.26) | 0.21 (0.25) | 0.20 (0.21) | 0.20 (0.25) | 10,000 (10,000) |
| GammaCDF | 4 | 2 ms | 0.32 (0.45) | 0.32 (0.33) | 0.30 (0.33) | 0.30 (0.32) | 0.29 (0.32) | 10,000 (10,000) |
| GammaCDF | 8 | 2 ms | 0.31 (0.31) | 0.31 (0.40) | 0.30 (0.28) | 0.29 (0.25) | 0.29 (0.29) | 10,000 (10,000) |
| GammaCDF | 4 | 20 ms | 0.33 (0.47) | 0.31 (0.34) | 0.30 (0.34) | 0.30 (0.31) | 0.29 (0.31) | 10,000 (10,000) |
| GammaCDF | 8 | 20 ms | 0.21 (0.31) | 0.24 (0.36) | 0.21 (0.30) | 0.21 (0.25) | 0.19 (0.21) | 10,000 (10,000) |

"1.25x from" is the smallest size from which PARALLEL is at least 1.25× faster
at every larger size measured here. With 25,000 the largest size, "none"
means not within these sizes; the first sitting puts LogNormal PDF at 50,000.

- **The 1.25× crossover at a 2 ms gap does not move**: Poisson PDF 12,500 at 4
  threads and 10,000 at 8, Gamma CDF 10,000 at both, LogNormal PDF above
  25,000 at both. After 20 ms, Poisson at 4 threads moves from 12,500 to 10,000.
  Back to back, LogNormal at 8 threads moves from 10,000 to 12,500 (the cost
  above).
- **Stop check**: PARALLEL is nowhere slower than VECTORIZED at 25,000. The
  worst cell is 0.91, LogNormal PDF at 4 threads after 2 ms.

## 8 threads against 4 (PARALLEL time at 4 / time at 8), before in brackets

| Row | Gap | 10,000 | 12,500 | 15,000 | 20,000 | 25,000 |
|---|---|---|---|---|---|---|
| Poisson | none | 0.96 (1.12) | 1.00 (1.23) | 1.02 (1.09) | 1.09 (1.17) | 1.06 (0.96) |
| Poisson | 2 ms | 1.09 (1.19) | 1.10 (1.10) | 1.07 (1.07) | 1.14 (1.17) | 1.10 (1.22) |
| Poisson | 20 ms | 1.14 (1.46) | 1.13 (1.10) | 1.13 (1.00) | 1.09 (1.15) | 1.09 (1.05) |
| LogNormal | none | 0.82 (0.85) | 0.86 (0.97) | 0.89 (0.82) | 0.90 (0.93) | 0.94 (1.03) |
| LogNormal | 2 ms | 0.81 (1.35) | 0.89 (0.93) | 1.05 (0.97) | 1.02 (0.98) | 1.02 (0.95) |
| LogNormal | 20 ms | 0.93 (1.29) | 0.97 (0.95) | 0.98 (0.96) | 1.00 (0.93) | 1.01 (1.01) |
| GammaCDF | none | 1.28 (1.55) | 1.48 (1.32) | 1.46 (1.29) | 1.48 (1.47) | 1.47 (1.24) |
| GammaCDF | 2 ms | 1.03 (1.49) | 1.02 (0.84) | 1.01 (1.18) | 1.01 (1.29) | 1.02 (1.05) |
| GammaCDF | 20 ms | 1.50 (1.47) | 1.34 (0.97) | 1.48 (1.14) | 1.43 (1.33) | 1.53 (1.48) |

- **The thread-count answer is smoother in size than before, as on Z, except
  for Gamma CDF at 2 ms.** Gamma CDF: 8 threads faster back to back and after
  20 ms at every size (1.28–1.53), level after 2 ms (1.01–1.03). Poisson PDF:
  level to 8 slightly faster (0.96–1.14). LogNormal PDF: 4 faster back to back
  at every size (0.82–0.94), and after 2 ms at 10,000 and 12,500 (0.81, 0.89);
  level from 15,000 up.

## Traced

`trace/README.md` (same day, quiet) traces both readings with a per-piece
timeline of the PARALLEL path:

- **Gamma CDF at 8 threads is not a gap effect.** Each cell reads either
  57.6–63.5 or 84–109 ns per element, at any gap from 0 to 20 ms. In a slow
  call one range waits about 1 ms in the queue, until the first worker to
  finish takes it. 8 workers is every logical CPU on K. At 7 threads it never
  happens (63.6–68.6 ns in every cell).
- **LogNormal PDF at 10,000 is the wake-up cost.** After a gap every thread
  count from 4 to 8 reads 10–12 ns per element; the later workers start 55–80
  µs into a call that has 15–20 µs of work per range. Back to back, 8 threads
  are 1.08–1.21× slower than 4–6.

## Not covered

- Sizes above 25,000 (not re-run).
- Why balanced sizes at 4 threads also read faster.
- What else was runnable during the slow Gamma CDF cells.
