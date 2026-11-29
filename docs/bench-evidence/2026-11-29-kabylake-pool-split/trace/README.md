# Kaby Lake: tracing the two readings of the split re-run

2026-11-29, the same machine, build and library as `../README.md`
(`71f527a` code; the run reports `b200c2a`, which adds only that folder).
Screen locked, `caffeinate` held, every process started below a 1-minute load
of 2.0 (`run.txt`: 1.82–1.97).

**Method.** `pool_trace.cpp.txt` runs the PARALLEL path of the two rows as the
library does: `ParallelUtils::parallelForSlices(n, 1024, …)` on the global
pool. Each piece calls the public batch with FORCE_VECTORIZED and records which
worker ran it and when it started and ended, relative to the call's start. The
input, the distribution parameters, the busy gap on the calling thread and the
timing loop (0.4 s warm-up, then at least 1 s and 20 calls, median call) are
`batch_gap_bench`'s. Per cell it prints the median call in ns per element, and
medians over the timed calls of: workers used, most pieces on one worker,
last piece start, last piece end (µs), and each worker's start and end by start
rank. A range at these sizes is one piece of 1,024 or more elements, so a worker
with twice the usual piece count ran two ranges. `trace_run.sh.txt` ran the
matrix twice (`r1.txt`, `r2.txt`). The probe's own cost is one public batch call
per piece and a clock read either side; it reproduces the bench's figures (Gamma
CDF at 8 threads, 20,000: 57.6–63.5 or 84–109 ns, against 56–76 and 83–91 in
the bench).

## 1. Gamma CDF at 8 threads: a range that waits a whole range for a CPU

Gamma CDF, 20,000 elements, 8 threads: ranges of 2,500 elements, two pieces each.

- **Each cell reads one of two values, at any gap.** Either 57.6–63.5 ns per
  element, with 8 workers running one range each and the call ending near
  1,150 µs; or 84–109 ns, with 5–7 workers, one of which runs two ranges (4
  pieces) and ends near 1,650 µs. In round 1 the slow value appears at gaps 250
  µs to 5 ms; in round 2 at no gap, 500 µs, 1 ms and 5 ms. 2 ms is fast in round
  2. At 15,000 (one piece per range) the slow value, 86–89 ns, appears in 6 of
  18 cells at gaps from 0 to 20 ms: in five of them one range starts 640–680 µs
  late, in the sixth one range runs slowly.
- **The slow case is one range left in the queue for a whole range's time.** In
  the slow cells most workers start within about 90 µs. One or two start up to
  1.2 ms late or not at all, and the worker that started first finishes its
  range at about 1,050 µs and then takes the range nobody claimed. So for about
  1 ms one of the 8 workers did not run.
  Seven workers do not have this problem: 63.6–68.6 ns in all six cells, with 7
  workers and 2 pieces each in every one. Four workers read 87–100 ns, the rate
  without hyper-threading.
- **Reading [DERIVED, not traced further].** 8 workers is every logical CPU on K.
  When anything else on the machine is runnable (a load of 1.8–1.97 means about
  two such threads on average), one woken worker has no CPU, and with one range
  per worker no other worker can take that range until it has finished its own.
  The old sizing ran 5–7 tasks here, which left CPUs free; that is why it never
  showed this. The bench run read the slow value through the whole 2 ms block of
  Gamma CDF at 8 threads in both rounds and the fast value either side; the trace
  shows it is not tied to the gap, so in the bench it lined up with that block
  by timing. What the other runnable work was is not recorded.
- **Cost.** A fast 8-thread cell is about 1.05–1.10× faster than 7 threads; a
  slow one is 1.4–1.8× slower than a fast one, and 1.2–1.7× slower than 7
  threads.

## 2. LogNormal PDF at 10,000: the gap's wake-up cost, almost independent of the thread count

LogNormal PDF, 10,000 elements; a range at 8 threads is about 1,250 elements,
15–20 µs of work.

| Threads | Back to back (r1, r2) | 2 ms gap | 20 ms gap |
|---|---|---|---|
| 4 | 5.0, 4.3 | 9.8, 11.5 | 10.7, 9.9 |
| 5 | 5.0, 4.7 | 10.0, 11.3 | 10.5, 10.8 |
| 6 | 4.9, 4.6 | 9.8, 11.2 | 10.1, 10.6 |
| 8 | 5.4, 5.2 | 9.8, 12.1 | 10.7, 11.9 |

- **After a gap every thread count reads about 10–12 ns per element.** The
  first worker starts 10–15 µs into the call; the others 55–80 µs (5–30 µs back
  to back). The ranges are shorter than that wait, so the first workers often
  take several ranges before the last one starts (3–4 workers used at 4–6
  threads after 2 ms). The call is bound by the wake-up, not by the work or the
  number of ranges. That one worker wakes quickly and the rest do not fits the
  calling thread's core being awake from the busy gap and the others idle; not
  traced.
- **Back to back, 8 threads read 1.08–1.21× slower than 4–6.** The last piece
  starts at 30–31 µs against 21–23 µs at 5 and 6 threads: three more workers to
  wake for 15–20 µs of work each. This is the bench's 1.09× at 8 threads,
  10,000, back to back; its 1.12× after 2 ms is within the round-to-round spread
  here (9.8 and 12.1 at 8 threads).
- **Reading.** Not a defect of the split: below about 15–20 µs of work per range
  an extra worker costs more than it brings, on K as on Z (LogNormal, 12
  threads). The 2 ms gate already includes the wake-up cost, which is why
  LogNormal's crossover after a gap is above 25,000 on K.

## For step 5

- A thread count equal to the logical CPU count is exposed on K to a 1.4–1.8×
  slow call whenever other work is runnable, because one range per thread lets
  no other worker take a stranded range. Options: one thread fewer than logical
  CPUs (here 1.05–1.10× slower at best, never slow), or more ranges than
  threads, so that a stranded range is smaller and can be taken.
- A minimum range size (in work, not elements) would keep cheap rows like
  LogNormal from waking workers that cost more than their range.
