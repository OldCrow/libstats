# Z, E3: claim cost and large sizes, 2026-12-08

E3 of step 5 in dev's `PLAN.md` ("E3. Overhead and large sizes"), on Z:
Zen 4, 6C/12T, AVX-512, Windows 11, clang-cl Release. Prototype head
`3c5702e`; the probe was built after the library (hashes in
`environment.txt`). Launcher: `e3_z.ps1.txt` (three rounds, the thread
counts' order alternating, power throttling off, display held on, an 8%
CPU gate before each process). Log: `run.txt`; tables: `tables.md`, made by
`tools/bench/e3_analyze.py`.

The run took 20:56–21:58 with the screen locked. All 30 processes exited 0;
no Modern Standby entry or exit; every gate passed at 7% or less. The gate
held one process for 12 minutes (21:28–21:40) and one for 3 (21:42–21:45);
what was running then is not recorded. 1,476 rows, all bit-identical to
the single call.

## Results

**Large sizes: no regression.** Gamma CDF, LogNormal and Poisson PDF at
50,000, 100,000 and 200,000 elements, busy gaps 0 and 2 ms and a 2 ms
sleep, 12 and 6 threads: 54 cells. The library's job (`libq`) takes
0.60–0.99 of the even split (`ranges1`) by the median of three rounds, and
at most 1.018 in its worst round (Poisson 50,000, busy 2 ms, 12 threads).
No cell of any rule is above 1.05; `guided`, `guidedJ` and `even` are at
most 0.994.

**Claim cost: the counter shows contention only where the library never
goes.** At 196,608 elements, ns per element:

| Row | Threads | pieces of 64 | 256 | 1,024 | 4,096 | `guided` | `libq` |
|---|---|---|---|---|---|---|---|
| Poisson, gap 0 | 1 | 12.997 | 12.727 | 12.668 | 12.667 | 12.698 | 12.643 |
| Poisson, gap 0 | 12 | 2.139 | 2.157 | 2.186 | 2.413 | 2.130 | 2.129 |
| LogNormal, gap 0 | 1 | 3.254 | 2.227 | 2.022 | 2.033 | 2.037 | 3.422 |
| LogNormal, gap 0 | 12 | 0.998 | 0.520 | 0.459 | 0.495 | 0.418 | 0.418 |

- Poisson (a 64-element piece is 0.8 µs of work): a piece adds 21 ns at
  one thread, kernel call included, and nothing measurable at 4 to 12
  threads. Pieces of 64 are within 5% of `guided` at 4 threads and more.
- LogNormal (a 64-element piece is 0.13 µs): a piece adds 78 ns at one
  thread, and pieces of 64 at 12 threads take 2.4 times `guided`'s time.
  That is contention on the two counters, mixed with a row that is
  memory-bound at this size (pieces of 4,096 gain 4.1× on 12 threads).
  Pieces of 256, the library's minimum, take 1.24 times `guided`'s time,
  and of 1,024, 1.10.
- `guided` is the fastest rule, or within 2% of it, in every cell at 4
  threads and more; `libq` equals it. Its pieces start at
  remaining ÷ (2 × runners), 8,192 here at 12 threads, and reach 256 only
  at the end of a call.

So nothing here argues for per-worker queues, and nothing reopens
`guided` against fixed pieces.

## Not explained, and one finding outside the pool

- **Two-thread cells are bimodal.** Poisson, gap 0, 2 threads: P10 is
  6.3 ns (a clean 2×) and P90 7.7 ns for every rule, and a rule's median
  falls on either side (4,096 and 1,024 at 6.39, the rest at 7.6–7.9;
  `libq` 6.49 in round 3). With a 2 ms gap every rule reads 7.6–8.0. The
  "per 64-piece" column of `tables.md` is not usable at 2 threads. Cause
  not found; Z ships with 12 threads.
- **One LogNormal call over 196,608 elements is slower than the same work
  in pieces.** `vec` is 3.2–3.4 ns per element, and one thread claiming
  pieces of 1,024 or 4,096 is 2.0. The large-size part shows the same
  step in `vec` alone: 2.11 at 50,000, 2.19 at 100,000, 3.30 at 200,000.
  Poisson shows none (12.64 against 12.67). The library makes one call
  when it has no helper (`libq` at one thread, 3.42). Cause not tested
  [inference: a multi-pass kernel whose passes leave the cache]. This
  concerns the VECTORIZED path at large sizes, not the pool job.
- `vec` after a 2 ms sleep is slower than after a busy gap (Gamma CDF
  108–114 against 104–106 ns; LogNormal 3.5–6.2 against 2.1–3.3): the
  cold-clock effect in `AGENTS.md`, "Testing". The ratios to `ranges1`
  are taken within one process and one gap mode.
