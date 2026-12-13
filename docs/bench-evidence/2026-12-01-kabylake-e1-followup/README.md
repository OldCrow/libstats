# Kaby Lake: E1 follow-up, piece size and the caller's cost

2026-12-01 UTC, the same machine, build and library as `../2026-12-01-kabylake-e1-sched/`
(`71f527a` code; the run reports `a17a6fb`, which adds only evidence and the
probe). Screen locked, `caffeinate` held; every quiet process, and each round's
loaded half, started below a 1-minute load of 2.0 (`run.txt`: 1.65–1.98).

**Two questions from the first E1 run.** (1) Why B still leaves a slow tail on
Gamma CDF at 8 threads, and whether smaller pieces remove it. (2) Why the caller
taking part cost 1.02–1.20× on Gamma CDF at 7 threads.

**Changes to `tools/bench/sched_probe.cpp`.**
- `claimK` takes any K and `guidedD` any divisor; the suffix `NC` drops the
  caller from any B rule.
- **Each thread calls its own copy of the distribution.** The public batch call
  takes the distribution's `shared_mutex`; the library's PARALLEL path takes it
  once per batch. With one shared object, as in the first run, small pieces on 8
  threads measured that lock: in an unquiet smoke run LogNormal 10,000 with 16
  pieces per thread read 9.1 ns per element on one object and 5.6 on copies.
  Futures stay slow either way (ranges8 23–31 ns), so the first run's verdict on
  approach A stands. `SCHED_SHARED=1` restores the single object.
- `SCHED_TRACE=1` records who ran each piece (the caller is runner 0) and
  when, and prints per cell the medians of: the caller's submit loop, its share
  of the elements, the caller's and the workers' ns per element inside pieces,
  the first and last worker start, the last piece end, the longest piece and the
  runners used.

**Method.** `k_e1b_run.sh.txt`: ten rules (`vec`, `even`, `ranges2`, `claim4`,
`claim8`, `claim16`, `claim16NC`, `guided`, `guided4`, `guidedNC`), the first
run's rows, sizes and gaps, at 8 and 7 threads (4 threads had no straggler in
the first run), quiet and with two busy-looping processes, two rounds; plus a
traced quiet pass of Gamma CDF 20,000 and LogNormal 10,000 under the six B
rules at 8 and 7 threads per round (`trace_r*_t*.txt`). Tables: `analysis.md`
from `analyze_e1b.py.txt`.

**Correctness and spread.** All 480 timed cells bit-identical to `vec`. 70 of
480 cells differ by more than 10% between rounds, the largest 116% (Gamma CDF
under `spin2` at 2 ms).

## 1. B removes the slow tail on a quiet machine; the rules without the caller do it best

Gamma CDF, 15,000 and 20,000 at 0, 2 and 20 ms, quiet: 12 round-cells per rule.

| Threads | Rule | Median, range (mean) | 90th percentile, range (mean) | 90th percentile > 95 |
|---|---|---|---|---|
| 8 | even | 58–91 (71.7) | 87–109 (92.0) | 3 of 12 |
| 8 | claim4, claim16, guided | 60–84 (67.6–71.0) | 74–89 (85.3–86.2) | 0 |
| 8 | claim16NC | 57–77 (64.4) | 69–87 (76.5) | 0 |
| 8 | guidedNC | 58–89 (66.4) | 68–91 (75.4) | 0 |
| 7 | even | 64–68 (65.8) | 95–100 (97.4) | 12 of 12 |
| 7 | claim4, claim16, guided | 70–81 (74.3–77.1) | 79–89 (85.5–87.3) | 0 |
| 7 | claim16NC | 63–68 (65.3) | 68–76 (70.4) | 0 |
| 7 | guidedNC | 63–66 (64.6) | 68–75 (70.5) | 0 |

- **The first run's tail was mostly the shared lock and the caller.** With
  per-thread copies, every B rule keeps the 90th percentile under 92; without
  the caller under 92 with a mean of 70–77, against 92–97 for `even`.
- **Smaller pieces do not matter on Gamma CDF once the caller is out.**
  `claim16NC` (pieces of about 100 µs) and `guidedNC` (first pieces about 500
  µs) read alike. `guided4` and `claim8` add nothing over their neighbours.
- **On cheap rows small fixed pieces cost.** LogNormal 10,000: `claim16` and
  `claim16NC` read 0.85–1.06 of `even`; `claim4`, `guided` and `guidedNC`
  0.77–0.89. A piece of 64–128 elements is under 1 µs of work, and its claim,
  call and completion count are a large part of it. Poisson 10,000: every B rule
  0.78–0.94.
- **With two spinners**, after 20 ms every B rule reads 0.68–0.86 of `even` on
  Gamma CDF; back to back and after 2 ms the cells are bimodal (0.74–1.59 of
  `even`) and no rule is reliably better. Oversubscription is not a scheduling
  problem B can solve.

## 2. The caller's cost: workers start late when the caller keeps its CPU

Trace, Gamma CDF 20,000, medians over the calls, rounds 1 / 2:

| Threads | Rules | First worker starts (µs) | Runners used | Last piece ends (µs) |
|---|---|---|---|---|
| 7 | caller joins | 13.5–23.6 / 45.9–61.7 | 7 / 5–7 | 1,251–1,320 / 1,306–1,530 |
| 7 | NC | 10.6–22.6 | 7 | 1,245–1,285 |
| 8 | caller joins | 39.7–63.1 | 5–8 | 1,226–1,514 |
| 8 | NC | 12.0–29.4 | 5–8 (8 in 8 of 12) | 1,132–1,552 |

- **When the caller blocks, the first worker starts within 11–15 µs (20–29
  after 20 ms at 8 threads); when it keeps working, the first worker starts
  40–63 µs in at 8 threads, and in round 2 at 7**, and in
  several cells only 4 or 5 of the 6 or 7 woken workers get a piece before the
  work runs out. The caller does 13–22% of the elements, at 333–421 ns per
  element against the workers' 357–410, which does not make up for the late
  start. About 61 µs is also the first start after a gap on LogNormal when the
  caller joins (round 2: 60.7–63.5 µs). A reading that fits, not traced: macOS
  runs a woken thread quickly on the core of a waker that then blocks, and
  otherwise waits for an idle core to wake. Whether Linux and Windows do the
  same is what E1 on I and Z will show.
- **The submit loop**, the caller waking its helpers one `submitVoid` at a time,
  takes 6–14 µs on Gamma CDF (one cell 22) and 15–28 µs back to back on
  LogNormal, about half of a 35–50 µs call. A real B would wake its helpers in
  one operation; the probe does not test that.

## 3. LogNormal 10,000 after a gap: why B does not reach VECTORIZED

Trace, after 2 or 20 ms: the first worker starts 11–64 µs in, the call ends at
57–105 µs, and VECTORIZED takes about 71 µs. Inside pieces the caller runs at
15–25 ns per element and the workers at 11–23, against VECTORIZED's 7.1: two
threads share each core at 8 threads, and back to back pieces already run at
11–12 ns against 6.1. So on K this row after a gap is bound by the wake-up and
by hyper-threading, not by the scheduling rule; a minimum work per range (E2)
is what keeps it off the pool.

## For step 5

- **Candidate: B with guided pieces and the caller not taking part** (`guidedNC`).
  It is the best or level-best rule on all three rows on K, and keeps Gamma CDF's
  90th percentile at 68–91 where `even` reaches 109. `claim16NC` matches it on
  Gamma CDF but costs on cheap rows; any fixed piece count needs a minimum piece
  size in work.
- **Caller taking part: against, on K** (later worker starts, fewer runners).
  Kept in the matrix for I, M and Z, because the mechanism is a scheduler one.
- **Wake helpers in one operation**: 15–28 µs of the submit loop on cheap rows
  is overhead the probe has and a real implementation need not.
- **E1 on I, M and Z** should run with per-thread copies and a trace pass. The
  rules: `vec`, `even`, `ranges2`, `claim4`, `claim16`, `claim16NC`, `guided`,
  `guidedNC`; `claim8` and `guided4` add nothing on K.
- Not covered: why the woken workers start late when the caller keeps running
  (a scheduler reading, not traced); oversubscription, which no rule fixes.
