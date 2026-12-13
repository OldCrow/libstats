# Z, E4 follow-up: wake, floor and late claim together, 2026-12-09

The wake comparison (`../2026-12-09-zen4-e4-wake/`) left three questions
open (dev's PLAN.md, "Traced on Z" under the E4 runbook): the wake, the
Windows floor and the 1.10× condition after long gaps. This run crosses
them. Same machine, library build and code as E4; probe and launcher at
`7b7c951` (`sched_probe` gains `SCHED_WAKE=chain`, the Ivy review's gap 1,
and `SCHED_LATE_CLAIM`); 12 threads (the default); clang-cl Release; probe
0 warnings (`probe_build.txt`).

**Method.** `e4_trace_z.ps1 -Combos batch:0,loop:0,chain:0,loop:100,chain:100
-Rows LogNormal,Poisson,GammaCDF -TraceRows LogNormal,Poisson -Timed
vec,lib,guided/F10r,guided/F25r -Traced vec,guided/F10r,guided/F25r`. Pairs
are wake:late-claim percentage: `batch` is today's `submitBatch` (one
`notify_all` for two or more helpers); `loop` one `submitVoid` (lock, push,
`notify_one`) per helper; `chain` one task from the caller, each helper
submitting the next before it claims; late claim 100: a helper that arrives
with less than one floor's worth of elements unclaimed leaves. Floors 10 µs
(`F10r`, Windows today) and 25 µs (`F25r`). 10,000 and 15,000 elements; busy
gaps 0, 2, 20 ms, sleeping 2 and 20 ms; two rounds, the second reversed.
23:01–23:57 with the screen locked; 40 processes exit 0, gates at 6.0% or
less, no standby event (`run.txt`); every row bit-identical to `vec`.
`lib` ÷ `vec` (the library's own wake under every pair) is the control; it
agrees within the run's spread. `tabulate.py.txt` makes the tables below
from the CSVs; ratios are the mean of the rounds, (min–max).

## Results

**1. The chain loses wherever it wakes more than one helper.** Each link
costs a wake, in series: Poisson 10,000 after a busy 2 ms gap starts its
last helper at 67.8 µs against 37.5 under `batch`, and runs on 3 runners of
11 because the work ends first. `guided/F10r` ÷ `vec`, `batch` → `chain`:
Poisson 10,000 busy 2 ms 0.47 → 0.68, 15,000 busy 2 ms 0.34 → 0.66; Gamma
CDF 10,000 busy 20 ms 0.24 → 0.34. The caller's own cost is the lowest of
the three (1.6–4.1 µs), and on LogNormal 10,000 after a busy 20 ms gap the
chain reads 1.21 against `loop`'s 1.39, because its one helper wakes too late
to take part.

**2. The late claim has no consistent effect.** At 10 µs it moves a few
cells beyond the rounds' spread, in both directions: LogNormal 15,000 busy
20 ms 1.18 → 1.27 under `loop`, Poisson 15,000 busy 2 ms 0.66 → 0.58 under
`chain`. At 25 µs it costs LogNormal 15,000 back to back 0.62 → 1.01–1.05
(its one helper declines) and gains
LogNormal 10,000 after a 20 ms sleep 1.13 → 0.89–0.91 under `loop` and
`chain`, cells with no helper at 25 µs whose spread is 0.79–1.32.

**3. `loop` is better than `batch` for a few helpers, slightly worse for a
full wake.** `guided/F10r` ÷ `vec`, `batch` → `loop`: LogNormal 10,000
(2 helpers) back to back 0.82 → 0.69, busy 2 ms 1.32 → 0.99, busy 20 ms 1.59
→ 1.39, sleep 20 ms 1.91 → 1.61; LogNormal 15,000 (3) busy 20 ms 1.34 →
1.18. Poisson 10,000 (10 helpers) back to back 0.34 → 0.37, busy 2 ms 0.47 →
0.52; 15,000 (11) busy 2 ms 0.34 → 0.36. Gamma CDF: no difference. No helper
count between 4 and 9 was run, so where the two cross is not measured.

**4. After a long gap at 10,000, the caller pays for the wake even when no
helper takes part.** Traced, LogNormal 10,000 after a busy 20 ms gap under
`loop`: the caller spends 6.5 µs submitting, then does every element
(CallerShare 1.00), and the call ends at 36.3 µs against `vec`'s 26–28. The
loss there is the wake itself (and possibly a slower kernel while helpers
wake on sibling cores; not separated), not a helper's late piece; the E4
wake entry's inference of a late helper's claimed piece does not hold for
this cell.

**5. No pair and floor meets the 1.10× condition in every cell.** The best
for LogNormal is `loop` at 25 µs: 10,000 reads 1.00–1.06 back to back and
after busy gaps, 1.13 (0.93–1.32) after a 20 ms sleep; 15,000 (one helper,
woken with one `notify_one` under every wake) reads 1.06 and 1.12 after a busy 20 ms gap and
1.18 and 1.26 after a 20 ms sleep, more than 1.10 in both rounds. At 25 µs
Poisson gives up some of its gain against 10 µs: 15,000 busy 2 ms 0.36 →
0.45 under `loop`.

## Reading

[DERIVED] The chain and the late claim are out. The wake choice is `loop`
for a few helpers and `batch` for a full one, with the cut-off between 3
and 10 helpers unmeasured. [Inference] The remaining loss on the cheapest
row after a long gap is the cost of waking at all; only a floor that wakes
no helper there removes it, and a 20 ms sleep before a single-helper batch
of 15,000 still loses 18–26% at 25 µs. Whether that is a stop is the 1.10×
condition's question, not the wake's.
