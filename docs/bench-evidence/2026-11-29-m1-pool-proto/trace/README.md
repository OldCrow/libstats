# M1: the trace of runbook part D on the even-range split

2026-11-29, the same machine, build and library as `../README.md`
(`06bc3f1`, code `71f527a`). Screen locked, `caffeinate` held, every cell
started below 8% ambient CPU with the noise processes stopped (3.8–7.7%,
`run.txt`); 20 of the 38 cells waited on Time Machine first.

**Method.** `pool_trace.cpp.txt` (the prototype's `tools/bench/pool_trace.cpp`)
runs the PARALLEL path of the two rows as the library does:
`ParallelUtils::parallelForSlices(n, 1024, …)` on the global pool. Each piece
calls the public batch with FORCE_VECTORIZED and records which worker ran it
and when it started and ended, relative to the call's start. Input, parameters,
busy gap and timing loop are `batch_gap_bench`'s. Per cell it prints the
median call in ns per element and medians over the timed calls of: workers
used, most pieces on one worker, last piece start and end (µs), and each
worker's start and end by start rank. `trace_run.sh.txt` ran the runbook's
matrix twice (`r1.txt`, `r2.txt`) with this machine's gate in place of the
1-minute load. P and E cores are not told apart by the probe; on this machine
the per-worker end times tell them apart (below). The probe reproduces the
bench: Gamma CDF at 8 threads, 20,000, 67.5–69.9 ns here against 68.0–69.7 in
`../r<k>_gap_t8.csv`.

## D. The trace: per cell, both rounds (ns per element; workers used; most pieces on one worker; last start / last end µs; piece ns per element)

| Row | Size | Threads | Gap | round 1 | round 2 |
|---|---|---|---|---|---|
| LogNormal PDF | 10,000 | 4 | 0 ms | 5.0; 2; 6; 38 / 47; 5 | 5.0; 2; 6; 38 / 47; 5 |
| LogNormal PDF | 10,000 | 4 | 2 ms | 5.6; 3; 4; 38 / 54; 7 | 5.7; 3; 4; 46 / 54; 7 |
| LogNormal PDF | 10,000 | 4 | 20 ms | 5.9; 3; 4; 49 / 56; 7 | 6.5; 3; 4; 55 / 62; 7 |
| LogNormal PDF | 10,000 | 5 | 0 ms | 4.8; 3; 3; 24 / 44; 6 | 4.8; 3; 3; 25 / 44; 6 |
| LogNormal PDF | 10,000 | 5 | 2 ms | 6.2; 3; 3; 32 / 60; 9 | 6.3; 3; 3; 32 / 60; 9 |
| LogNormal PDF | 10,000 | 5 | 20 ms | 8.6; 3; 4; 70 / 83; 5 | 8.4; 3; 4; 39 / 80; 8 |
| LogNormal PDF | 10,000 | 6 | 0 ms | 4.7; 4; 3; 24 / 43; 5 | 4.8; 4; 3; 24 / 44; 6 |
| LogNormal PDF | 10,000 | 6 | 2 ms | 6.8; 4; 3; 36 / 66; 10 | 6.7; 4; 3; 36 / 63; 10 |
| LogNormal PDF | 10,000 | 6 | 20 ms | 9.7; 4; 3; 47 / 92; 10 | 8.9; 4; 3; 46 / 86; 9 |
| LogNormal PDF | 10,000 | 7 | 0 ms | 5.0; 4; 3; 26 / 44; 6 | 4.9; 4; 3; 26 / 44; 6 |
| LogNormal PDF | 10,000 | 7 | 2 ms | 6.9; 5; 3; 37 / 65; 11 | 6.9; 4; 3; 38 / 66; 11 |
| LogNormal PDF | 10,000 | 7 | 20 ms | 9.3; 5; 3; 53 / 91; 12 | 8.8; 5; 3; 45 / 81; 12 |
| LogNormal PDF | 10,000 | 8 | 0 ms | 4.8; 4; 3; 28 / 44; 6 | 5.0; 4; 4; 28 / 45; 6 |
| LogNormal PDF | 10,000 | 8 | 2 ms | 6.9; 5; 4; 37 / 66; 12 | 7.0; 5; 4; 38 / 67; 11 |
| LogNormal PDF | 10,000 | 8 | 20 ms | 10.2; 5; 3; 71 / 97; 11 | 9.4; 5; 3; 51 / 91; 12 |
| Gamma CDF | 20,000 | 4 | 0 ms | 81.7; 4; 4; 1018 / 1630; 316 | 81.5; 4; 4; 1015 / 1627; 316 |
| Gamma CDF | 20,000 | 4 | 2 ms | 82.0; 4; 4; 1026 / 1636; 317 | 81.9; 4; 4; 1025 / 1635; 316 |
| Gamma CDF | 20,000 | 4 | 20 ms | 82.0; 4; 4; 1026 / 1637; 316 | 81.9; 4; 4; 1024 / 1634; 316 |
| Gamma CDF | 20,000 | 7 | 0 ms | 76.4; 7; 2; 943 / 1523; 404 | 76.4; 7; 2; 943 / 1524; 404 |
| Gamma CDF | 20,000 | 7 | 2 ms | 76.5; 7; 2; 940 / 1527; 404 | 76.6; 7; 2; 943 / 1529; 405 |
| Gamma CDF | 20,000 | 7 | 20 ms | 77.8; 7; 2; 976 / 1552; 404 | 77.9; 7; 2; 978 / 1553; 404 |
| Gamma CDF | 20,000 | 8 | 0 ms | 69.2; 8; 2; 902 / 1380; 421 | 67.5; 8; 2; 884 / 1347; 420 |
| Gamma CDF | 20,000 | 8 | 0.25 ms | 69.3; 8; 2; 899 / 1380; 421 | 68.0; 8; 2; 888 / 1355; 419 |
| Gamma CDF | 20,000 | 8 | 0.5 ms | 68.2; 8; 2; 893 / 1361; 420 | 68.1; 8; 2; 890 / 1356; 419 |
| Gamma CDF | 20,000 | 8 | 1 ms | 68.9; 8; 2; 897 / 1375; 421 | 68.0; 8; 2; 890 / 1355; 419 |
| Gamma CDF | 20,000 | 8 | 2 ms | 68.3; 8; 2; 894 / 1363; 420 | 68.1; 8; 2; 891 / 1357; 419 |
| Gamma CDF | 20,000 | 8 | 3 ms | 68.2; 8; 2; 893 / 1360; 419 | 68.1; 8; 2; 893 / 1358; 419 |
| Gamma CDF | 20,000 | 8 | 5 ms | 69.0; 8; 2; 904 / 1376; 420 | 68.2; 8; 2; 894 / 1360; 419 |
| Gamma CDF | 20,000 | 8 | 10 ms | 69.8; 8; 2; 914 / 1391; 420 | 69.2; 8; 2; 916 / 1379; 419 |
| Gamma CDF | 20,000 | 8 | 20 ms | 69.9; 8; 2; 918 / 1393; 420 | 69.6; 8; 2; 921 / 1387; 419 |
| Gamma CDF | 15,000 | 8 | 0 ms | 69.1; 8; 1; 43 / 1034; 421 | 68.6; 8; 1; 41 / 1026; 421 |
| Gamma CDF | 15,000 | 8 | 0.25 ms | 71.1; 8; 1; 48 / 1063; 421 | 68.8; 8; 1; 47 / 1028; 420 |
| Gamma CDF | 15,000 | 8 | 0.5 ms | 69.5; 8; 1; 49 / 1040; 421 | 68.9; 8; 1; 49 / 1030; 420 |
| Gamma CDF | 15,000 | 8 | 1 ms | 69.2; 8; 1; 51 / 1036; 420 | 68.7; 8; 1; 50 / 1028; 420 |
| Gamma CDF | 15,000 | 8 | 2 ms | 69.5; 8; 1; 49 / 1040; 421 | 68.7; 8; 1; 51 / 1027; 420 |
| Gamma CDF | 15,000 | 8 | 3 ms | 69.5; 8; 1; 51 / 1039; 420 | 68.7; 8; 1; 51 / 1027; 420 |
| Gamma CDF | 15,000 | 8 | 5 ms | 69.9; 8; 1; 51 / 1046; 421 | 70.1; 8; 1; 55 / 1048; 420 |
| Gamma CDF | 15,000 | 8 | 10 ms | 71.2; 8; 1; 70 / 1065; 421 | 70.8; 8; 1; 66 / 1058; 421 |
| Gamma CDF | 15,000 | 8 | 20 ms | 72.4; 8; 1; 101 / 1083; 421 | 71.3; 8; 1; 76 / 1066; 421 |
Gamma CDF 15,000 at 8 threads: 18 cells, 68.6–72.4 ns per element, median 69.5
Gamma CDF 20,000 at 4 threads: 6 cells, 81.5–82.0 ns per element, median 81.9
Gamma CDF 20,000 at 7 threads: 6 cells, 76.4–77.9 ns per element, median 76.5
Gamma CDF 20,000 at 8 threads: 18 cells, 67.5–69.9 ns per element, median 68.3
LogNormal PDF 10,000 at 4 threads: 6 cells, 5.0–6.5 ns per element, median 5.6
LogNormal PDF 10,000 at 5 threads: 6 cells, 4.8–8.6 ns per element, median 6.2
LogNormal PDF 10,000 at 6 threads: 6 cells, 4.7–9.7 ns per element, median 6.8
LogNormal PDF 10,000 at 7 threads: 6 cells, 4.9–9.3 ns per element, median 6.9
LogNormal PDF 10,000 at 8 threads: 6 cells, 4.8–10.2 ns per element, median 7.0

## 1. Gamma CDF: no stranded range, but the efficiency cores pace the call

Gamma CDF, 20,000 elements, 8 threads: ranges of 2,500 elements, two pieces each.

- **Every cell reads one value, at every gap**: 67.5–69.9 ns per element at
  20,000 and 68.6–72.4 at 15,000, 8 workers used, 2 pieces (one range) each,
  no worker running two ranges, in all 36 cells of both rounds. K's slow value
  (one range waiting about 1 ms for a CPU) does not occur here. 20 ms adds
  2–4% to the call; 0.25 ms to 10 ms nothing.
- **The call is bound by the efficiency cores.** Per-worker end times are
  bimodal: four workers end at 797–850 µs and four at 1,313–1,356 µs
  (`r1.txt`, 20,000, 8 threads, gap 0: `7/797 15/1328 23/1313 26/1332 29/1338
  33/1038 40/836 43/845`). A range of 2,500 elements takes 790 µs at the
  4-thread piece rate (316 ns per element, every worker on a performance core)
  and about 1,300 µs on an efficiency core (520 ns per element), the mean
  piece rate at 8 threads being 420. So the four performance cores are idle
  for the last 40% of every 8-thread call. At 7 threads it is 3 fast and 4
  slow ranges (ends 917–949 and 1,493–1,509 µs; 76.4–77.9 ns), at 4 threads
  four equal ranges (1,588–1,628 µs; 81.5–82.0 ns).
- **Cost.** 8 threads are 1.2× faster than 4 and 1.12× faster than 7. If the
  four fast cores took work in proportion to their rate, the call would end
  near 1,000 µs, about 50 ns per element: 1.35× over what the even split
  reads. Not measured, an estimate from the two piece rates.

## 2. LogNormal PDF at 10,000: the wake-up cost rises with the thread count and with the gap

LogNormal PDF, 10,000 elements; a range at 8 threads is 1,250 elements, about
6 µs of work at the back-to-back piece rate.

| Threads | Back to back (r1, r2) | 2 ms gap | 20 ms gap |
|---|---|---|---|
| 4 | 5.0, 5.0 | 5.6, 5.7 | 5.9, 6.5 |
| 5 | 4.8, 4.8 | 6.2, 6.3 | 8.6, 8.4 |
| 6 | 4.7, 4.8 | 6.8, 6.7 | 9.7, 8.9 |
| 7 | 5.0, 4.9 | 6.9, 6.9 | 9.3, 8.8 |
| 8 | 4.8, 5.0 | 6.9, 7.0 | 10.2, 9.4 |

- **Back to back every count reads 4.7–5.0 ns** (the last piece starts at
  24–38 µs, only 2–4 workers used: the first workers take several ranges
  before the rest wake).
- **After a gap the cost grows with the count**: 5.6 to 7.0 ns at 2 ms, 5.9 to
  10.2 at 20 ms. The later workers start 37–71 µs into the call (8 threads,
  20 ms: `9/43 30/48 44/76 47/80 50/83 59/85 71/77`), and the pieces run at
  11–12 ns per element against 5–6 back to back: woken cores run the first
  pieces at about half speed, and with 8 threads more of them are efficiency
  cores. K read 10–12 ns at every count after a gap; here 4 threads cost
  little after a gap and 8 cost twice as much.
- **Reading.** Below about 10 µs of work per range an extra worker costs more
  than it brings, and on M the cost of each extra woken worker is larger after
  20 ms than after 2 ms. The 2 ms gate includes the 2 ms cost; the 20 ms cost
  is above it on the cheap rows (`../README.md`, C.2).

## For step 5

- A thread count equal to the logical CPU count is not exposed on M to K's
  stranded range: with four slow cores there is always a fast worker free to
  take one. It is exposed to the even split: on the costly row the fast cores
  finish first and wait, so 8 threads buy 1.2× over 4. More ranges than
  threads, taken by whichever worker is free, would let the fast cores take
  more; the estimate above is 1.35×.
- A minimum range size in work would keep the cheap rows from waking workers
  that cost more than their range, more so after long gaps, where M's woken
  workers start later and run slower than K's.
