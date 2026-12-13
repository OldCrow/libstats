# Z, E4 follow-up: what a PARALLEL LogNormal call of 10,000 waits on, 2026-12-09

E4 on Z (`../2026-12-09-zen4-e4/`) stopped on LogNormal PDF at 10,000–15,000
after a gap: FORCE_PARALLEL up to 1.70× slower than VECTORIZED. This run
traces it. Same machine, library build and prototype head (`fa023c5`; code
`f579e3c`) as E4; 12 threads (the default); clang-cl Release.

**Method.** `e4_trace_z.ps1.txt` builds `sched_probe` with a library TU's
flags (0 warnings, `probe_build.txt`) and runs it from a fresh directory with
the screen locked, 21:21–21:33. Rows LogNormal and Poisson (the control),
10,000 and 15,000 elements, busy gaps 0, 2 and 20 ms and sleeping gaps 2 and
20 ms. Schedules: `vec`; `lib`, the library's job as a distribution calls it;
`guided/F10r`, the probe's copy of that rule (guided pieces, 10 µs floor over
the row's cost measured in the process: LogNormal 2.06–2.18 ns, Poisson
10.4); `guided/F25r`, the same at a 25 µs floor. Every process `SCHED_WAKE=batch`
(the library's `submitBatch`), `SCHED_JOIN_WAIT=yield`, `SCHED_JOIN_US=50`.
Two rounds, timed (`r<k>_busy.csv`, `r<k>_sleep.csv`) and traced
(`r<k>_trace_*.csv`, `#trace` lines; two clock reads per piece, not a timing
record). Eight processes exit 0, gates at 5.8% or less, no standby event
(`run.txt`); every row bit-identical to `vec`.

## Results

**1. The probe reproduces the library.** `guided/F10r` ÷ `vec` is within a few
percent of `lib` ÷ `vec` in every cell, at 10,000 (two helpers) and 15,000
(three). LogNormal 10,000, `lib` ÷ `vec` by round: back to back 0.82, 0.82;
busy 2 ms 1.29, 1.28; busy 20 ms 1.68, 1.51; sleep 2 ms 1.02, 1.10; sleep 20 ms
1.89, 1.59. So E4's loss is the rule, and the probe's traces show it.

**2. The caller is held in the wake, not by late helpers.** In the traced
LogNormal cells under `guided/F10r` (mean of the rounds), the caller reaches
its first claim (`SubmitUs`) only after the call to `submitBatch` returns:

| LogNormal, `guided/F10r` | SubmitUs | first / last worker start µs | last end µs | caller's share |
|---|---:|---:|---:|---:|
| 10,000 back to back | 13.7 | 0.6 / 16.0 | 17.0 | 0.08 |
| 10,000 busy 2 ms | 18.5 | 8.0 / 25.9 | 27.4 | 0.22 |
| 10,000 busy 20 ms | 26.2 | 15.7 / 40.4 | 41.9 | 0.24 |
| 10,000 sleep 2 ms | 32.1 | 12.9 / 38.0 | 39.8 | 0.11 |
| 10,000 sleep 20 ms | 82.5 | 46.8 / 102.5 | 105.5 | 0.17 |

The call ends 1–3 µs after the caller's first claim, every time; the caller
alone takes 20.6–27.0 µs back to back and after busy gaps (`guided/F25r`,
one runner). With
two or more helpers `submitBatch` calls `notify_all`
(`src/thread_pool.cpp`, "One wake for the batch"), which wakes all 11 idle
workers. With one helper it calls `notify_one`: LogNormal 15,000 under
`guided/F25r` (one helper) reaches its first claim at 1.5 µs back to back,
1.9 busy 2 ms, 4.3 busy 20 ms, 6.1 sleep 2 ms and 16.1 sleep 20 ms, against
13.6, 18.6, 35.1, 31.6 and 78.8 µs under `guided/F10r` (three helpers,
`notify_all`). Poisson pays the same 15–99 µs wake, but its batch is about
100 µs of work, so PARALLEL still wins at every cell (0.26–0.82).

[Inference, untested] What holds the caller is the `notify_all` waking 11
threads (or their contention on the queue's mutex after it), not the two or
three it needs; the cost grows with the gap as the idle cores go deeper.
`SCHED_WAKE=loop` (one `submitVoid`, so one `notify_one`, per helper) would
test that on the same cells.

**3. A 25 µs floor removes the loss at 10,000 after a busy gap, not all of it.**
`guided/F25r` ÷ `vec`, by round: LogNormal 10,000 busy 0.94–1.01 (no helper,
the caller alone); 15,000 busy 20 ms 1.11, 1.17, 1.16, 1.18 (still above 1.10
in both rounds); 15,000 sleep 20 ms 0.97–1.32. Poisson keeps most of its gain:
10,000 busy 20 ms 0.69–0.82 against 0.58–0.64 at 10 µs.

**Not explained.** After a sleeping gap the caller-alone schedule
(`guided/F25r` at 10,000, one kernel call, as `vec` makes) reads 1.19–1.36×
`vec` at 2 ms. The cells interleave the schedules within a gap, so a cell's
timing depends on what ran before it; sleeping cells vary more between rounds
than busy ones throughout.
