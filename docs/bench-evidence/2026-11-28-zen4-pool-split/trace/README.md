# Zen 4: the pool trace (runbook part D)

2026-11-29, the same machine, build and library as `../README.md` (Asus TUF
A16, Ryzen 7 7445HS, 6 cores / 12 threads, Windows 11, on AC; clang-cl 22.1.3,
Release, library code `a85ee31`; the run reports head `927e98d`, which adds
only tools and other machines' evidence). L1 on this library: 0 warnings,
137/137. Power plan Turbo, screen locked, display held on.

**Method.** K's and I's (`../../2026-11-29-kabylake-pool-split/trace/README.md`,
`../../2026-11-29-ivybridge-pool-proto/trace/README.md`). `pool_trace.cpp.txt`
is the probe, built with the library's own flags against this build's
`stats_static.lib` (`environment.txt` has both hashes). `quiet.ps1.txt` runs the
matrix of `tools/bench/pool_trace_run.sh` with T_LOW 6 and T_HIGH 12 through
dev's `scripts/windows_quiet_run.ps1`: every process launched directly and
opted out of power throttling, the display held on, a gate (total CPU under
8% in two 5-second samples) and a clock probe before each. `run.txt`: 22
processes, all exit 0; gates 2.1 to 7.2%; probes 691 to 760 ms; no Modern
Standby event in the run. Two rounds (`r1.txt`, `r2.txt`). `tabulate.py.txt`
derives the tables. Per cell: the median call in ns per element and, as
medians over the timed calls, the workers used, the most pieces on one worker,
each worker's start by start rank, the call end and the piece ns per element.

The probe reproduces the bench of `../README.md`: Gamma CDF 20,000 reads 20.9
ns per element at 12 threads back to back (bench 20.9), 27.3 at 6 (27.1) and
40.1 at 6 after 2 ms (40.2); 15,000 at 12, 21.2 (21.3).

## 1. Gamma CDF at 12 threads: no stranded range

12 threads is every logical CPU here. Gamma CDF, 20,000 elements: ranges of
1,664 elements (the last 1,696), one piece each.

| Gap | ns per element (r1, r2) | Workers | Most pieces on one | 11th worker starts (µs) | 12th worker starts (µs) | Call ends (µs) | Piece ns per element |
|---|---|---|---|---|---|---|---|
| none | 20.9, 20.8 | 12, 12 | 1, 1 | 26, 25 | 26, 26 | 414, 413 | 207, 207 |
| 250 µs | 20.9, 20.9 | 12, 12 | 1, 1 | 26, 26 | 26, 26 | 414, 414 | 207, 210 |
| 500 µs | 20.9, 20.9 | 12, 12 | 1, 1 | 26, 26 | 26, 26 | 414, 414 | 220, 220 |
| 1 ms | 21.0, 20.9 | 12, 12 | 1, 1 | 27, 26 | 28, 27 | 415, 414 | 219, 220 |
| 2 ms | 21.6, 22.0 | 12, 12 | 1, 1 | 29, 37 | 29, 38 | 426, 438 | 220, 221 |
| 3 ms | 22.9, 23.2 | 12, 12 | 1, 1 | 46, 54 | 68, 60 | 449, 457 | 220, 223 |
| 5 ms | 23.1, 23.2 | 12, 12 | 1, 1 | 47, 55 | 60, 61 | 454, 455 | 220, 223 |
| 10 ms | 23.7, 24.2 | 12, 12 | 1, 1 | 54, 58 | 63, 76 | 463, 473 | 223, 223 |
| 20 ms | 23.2, 23.1 | 12, 12 | 1, 1 | 50, 46 | 59, 47 | 455, 452 | 224, 224 |

Gamma CDF, 15,000 elements, 12 threads (ranges of 1,216–1,280, one piece each):

| Gap | ns per element (r1, r2) | Workers | Most pieces on one | 11th worker starts (µs) | 12th worker starts (µs) | Call ends (µs) | Piece ns per element |
|---|---|---|---|---|---|---|---|
| none | 21.3, 21.2 | 12, 12 | 1, 1 | 26, 26 | 26, 26 | 316, 314 | 208, 208 |
| 250 µs | 21.1, 21.0 | 12, 12 | 1, 1 | 26, 26 | 26, 26 | 314, 313 | 216, 218 |
| 500 µs | 21.1, 21.0 | 12, 12 | 1, 1 | 26, 26 | 27, 26 | 314, 313 | 220, 220 |
| 1 ms | 21.1, 21.0 | 12, 12 | 1, 1 | 26, 26 | 27, 27 | 315, 314 | 221, 221 |
| 2 ms | 24.5, 24.2 | 12, 12 | 1, 1 | 60, 57 | 74, 64 | 361, 356 | 222, 222 |
| 3 ms | 24.2, 23.6 | 12, 12 | 1, 1 | 54, 46 | 72, 58 | 355, 348 | 223, 223 |
| 5 ms | 24.3, 24.4 | 12, 12 | 1, 1 | 51, 46 | 61, 56 | 354, 355 | 223, 222 |
| 10 ms | 25.8, 24.2 | 12, 12 | 1, 1 | 67, 54 | 80, 61 | 368, 353 | 223, 224 |
| 20 ms | 25.1, 26.1 | 12, 12 | 1, 1 | 63, 76 | 73, 105 | 366, 378 | 221, 221 |

- **No 12-thread cell reads two values.** In all 36 cells all 12 workers run
  one range each; 20,000 reads 20.8–24.2 ns per element and 15,000 reads
  21.0–26.1, rising with the gap, and the two rounds agree within 7%. K's slow
  value (one range left in the queue for a whole range's time) does not appear.
  K's runs started at a 1-minute load of 1.8–2.0, about two other runnable
  threads; this machine's gate starts each process with the CPU 93–98% idle. The
  K reading that a thread per logical CPU strands a range when other work is
  runnable is consistent with this, and is not tested by it.
- **Gaps up to 1 ms cost nothing; from 2–3 ms the workers wake late.** Back to
  back and after 250 µs to 1 ms, the last worker starts at 26–28 µs. From 2 ms
  (15,000) or 3 ms (20,000) it starts at 47–105 µs and the call is 1.10–1.23×
  longer (2 ms on 20,000: 1.04–1.06×); the pieces run at 207–224 ns per element
  throughout. So up to 1 ms the workers
  are still awake.

## 2. Gamma CDF 20,000 at 6 and 11 threads

| Threads | Gap | ns per element (r1, r2) | Workers | Most pieces on one | Second-last worker starts (µs) | Last worker starts (µs) | Call ends (µs) | Piece ns per element |
|---|---|---|---|---|---|---|---|---|
| 6 | none | 27.3, 27.4 | 6, 6 | 3, 3 | 14, 14 | 16, 16 | 540, 542 | 156, 156 |
| 6 | 2 ms | 40.1, 40.1 | 6, 6 | 3, 3 | 35, 35 | 37, 37 | 800, 801 | 174, 175 |
| 6 | 20 ms | 36.1, 41.2 | 6, 6 | 3, 3 | 38, 40 | 40, 42 | 711, 810 | 166, 175 |
| 11 | none | 23.1, 23.0 | 11, 11 | 1, 1 | 25, 24 | 27, 26 | 454, 454 | 209, 209 |
| 11 | 2 ms | 23.6, 25.1 | 11, 10 | 1, 2 | 37, 33 | 39, 36 | 469, 493 | 214, 212 |
| 11 | 20 ms | 24.7, 26.3 | 11, 10 | 1, 2 | 44, 47 | 49, 74 | 483, 516 | 216, 212 |

- **6 threads after a gap: one slow worker, not a late one.** Every worker
  starts by 42 µs. Most end at 537–576 µs, as back to back (527–541); one or
  two end at 614–784 µs (`r*.txt`, the start/end lines). The call is 1.32–1.51× longer
  than back to back. This is the 6-thread cost after a gap in `../README.md`
  (Gamma CDF 1.13–1.20× slower on the split at 15,000 and 20,000). Why one or
  two workers of six run their range up to about 1.4× longer than the rest
  after a gap is not traced.
- **11 threads: a waiting range in round 2.** After 2 and 20 ms in round 2,
  10 workers run and one runs two ranges; the second range starts at 227 and
  293 µs (`LastStartUs`), so it waited most of a range's time (about 400 µs) for
  a worker, with a twelfth logical CPU unused by the pool. Round 1 shows it in no cell, and 12 threads
  in none. Back to back, 11 threads are 1.10× slower than 12 (23.0 against
  20.9); after a gap 1.06–1.14×.

## 3. LogNormal PDF at 10,000: the first workers take most ranges

LogNormal PDF, 10,000 elements: 832–1,664-element ranges, 1.5–3 µs of work
each at 1.8 ns per element.

| Threads | Back to back (r1, r2) | 2 ms gap | 20 ms gap |
|---|---|---|---|
| 6 | 1.8, 1.8 | 4.3, 4.2 | 5.9, 6.5 |
| 7 | 1.8, 1.8 | 4.2, 4.1 | 6.1, 7.1 |
| 8 | 1.9, 1.9 | 3.8, 4.2 | 6.1, 6.9 |
| 9 | 2.1, 2.1 | 2.8, 3.2 | 5.9, 6.7 |
| 10 | 2.3, 2.3 | 2.6, 2.6 | 6.2, 6.3 |
| 11 | 2.5, 2.4 | 2.6, 2.6 | 5.1, 5.8 |
| 12 | 2.6, 2.6 | 2.8, 2.8 | 5.2, 5.3 |

Workers used, most pieces on one, and first and last piece start (µs), round 1:

| Threads | Back to back | 2 ms gap | 20 ms gap |
|---|---|---|---|
| 6 | 4 used, 2 on one, 4.4–11.6 | 3, 3, 9.3–27.9 | 4, 3, 16.2–34.9 |
| 8 | 5, 3, 4.4–13.9 | 4, 3, 8.7–24.2 | 4, 3, 16.4–36.3 |
| 10 | 5, 3, 4.3–18.1 | 5, 3, 8.1–19.9 | 5, 5, 17.3–39.5 |
| 12 | 6, 4, 4.3–21.9 | 6, 3, 8.0–22.8 | 6, 6, 18.4–42.0 |

(`tabulate.py.txt` prints every count and both rounds; round 2 reads the same
within one worker and 5 µs.)

- **At most half the workers ever run.** The ranges are 1.5–3 µs of work, and
  the first worker starts 4 µs into the call back to back, 8–10 µs after 2 ms
  and 16–20 µs after 20 ms. Before the later workers wake, the first ones have
  taken several ranges each (up to 6 on one).
- **Back to back, more threads are slower**: 12 threads 1.44× slower than 6–7
  (2.6 against 1.8 ns), because each extra queued range waits for a woken
  worker: the last piece starts at 11.6 µs on 6 threads and 21.9 on 12. The
  bench's 6-against-12 back to back at 10,000 is 0.68 (`../README.md`).
- **After 2 ms, more threads are faster** (2.6–2.8 ns from 10 threads, 3.8–4.3
  on 6–8), and after 20 ms every count reads 5.1–7.1. The call is bound by the
  first workers' wake-up, which grows with the gap.

## For step 5

- **Thread count.** On Z under its quiet gate, a thread per logical CPU (12)
  strands no range in 36 cells and is the fastest count for Gamma CDF at every
  gap; 11 threads are 1.06–1.14× slower and showed a waiting range in two cells.
  This does not support logical CPUs minus one on Z. What it does not cover:
  other runnable work, the case K's reading is about.
- **Minimum work per range.** LogNormal at 10,000 has ranges of 1.5–3 µs of
  work, below the 4–20 µs the first worker takes to start, so at most half the
  workers run and every extra one costs. A minimum range in work of several
  times the wake-up (tens of µs after a gap) would keep this row on fewer
  threads.
- **Gap.** Up to 1 ms the workers are still awake; the cost of a gap starts at
  2–3 ms and is 1.04–1.23× on Gamma CDF at 12 threads.
