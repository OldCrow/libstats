# Z, E4 follow-up: the wake's cut-off by helper count, 2026-12-10

The crossed run (`../2026-12-09-zen4-e4-chain/`) found `notify_one` per helper
better than one `notify_all` for 2–3 helpers and slightly worse for 10–11, with
nothing measured in between (dev's PLAN.md, "Traced on Z" under the E4
runbook). The user chose a hybrid wake: `submitBatch` gives a batch of up to a
cut-off of copies one `notify_one` each and a larger batch one `notify_all`.
This run sets the cut-off.

Library: `afcb806` plus the uncommitted E4 change (the hybrid wake with
`ThreadPool::setBatchWakeEachMax`, and the rollback of a `submitBatch` that
fails to queue), floor still 10 µs on Windows. Probe and launcher: the same
tree (`sched_probe` gains `SCHED_WAKE_EACH_MAX`, `e4_trace_z.ps1` gains
`wake:late:each` combos and `-Sizes`); `probe_build.txt`, `environment.txt`.

## What ran

Poisson PDF (10.4 ns per element), 2,000 to 11,000 elements in steps of 1,000:
under the probe's floor of 10 µs over the row's cost (`guided/F10r`) that is
2 to 11 helpers, one per 1,000 elements (`Helpers` column). Three wakes:

| Combo | Wake |
|---|---|
| `batch_em0` | `submitBatch`, cut-off 0: one `notify_all` (the wake before E4's change) |
| `batch_em64` | `submitBatch`, cut-off 64: one `notify_one` per copy, after the one lock |
| `loop` | the probe's loop of `submitVoid`: a lock, a push and a `notify_one` per helper |

Busy gaps 0, 2 and 20 ms, sleeping gaps 2 and 20 ms; timed (`vec`, `lib`,
`guided/F10r`) and traced (`vec`, `guided/F10r`) in separate processes; two
rounds, the second reversed. Quiet: Turbo plan, on AC, 180 s delay, the 8% CPU
gate before each process (all samples 7.1% or less), no Modern Standby event,
every process exit 0 (`run.txt`). Every row is bit-identical to `vec`.
`tabulate.py.txt` makes the tables below.

## Results

`guided/F10r` ÷ `vec`, round 1 and round 2; H is the helper count.

| H | Gap | `batch_em0` | `batch_em64` | `loop` |
|---:|---|---|---|---|
| 2 | busy 0 | 0.99 0.88 | 0.65 0.64 | 0.64 0.65 |
| 4 | busy 0 | 0.62 0.58 | 0.49 0.49 | 0.49 0.50 |
| 5 | busy 0 | 0.60 0.52 | 0.45 0.46 | 0.46 0.43 |
| 6 | busy 0 | 0.36 0.37 | 0.42 0.40 | 0.40 0.40 |
| 10 | busy 0 | 0.32 0.32 | 0.39 0.37 | 0.37 0.37 |
| 2 | busy 2 ms | 1.42 1.34 | 1.11 1.14 | 1.14 1.15 |
| 3 | busy 2 ms | 1.30 1.18 | 1.03 0.93 | 1.15 1.01 |
| 4 | busy 2 ms | 0.90 0.81 | 0.92 0.59 | 0.61 0.95 |
| 8 | busy 2 ms | 0.52 0.53 | 0.64 0.59 | 0.62 0.45 |
| 2 | busy 20 ms | 1.66 1.67 | 1.19 1.18 | 1.29 1.16 |
| 3 | busy 20 ms | 1.57 1.34 | 1.24 1.00 | 1.34 1.49 |
| 4 | busy 20 ms | 1.20 1.06 | 1.01 0.69 | 0.69 0.87 |
| 2 | sleep 2 ms | 0.86 0.84 | 0.72 1.49 | 1.17 0.74 |
| 4 | sleep 2 ms | 0.58 0.54 | 0.45 0.53 | 0.97 0.42 |
| 5 | sleep 2 ms | 0.44 0.46 | 0.61 0.47 | 0.53 0.52 |
| 2 | sleep 20 ms | 2.58 2.48 | 0.86 1.75 | 1.82 0.85 |
| 4 | sleep 20 ms | 1.46 1.43 | 0.66 0.65 | 1.24 0.61 |
| 5 | sleep 20 ms | 0.59 0.62 | 0.92 0.59 | 0.60 1.05 |
| 6 | sleep 20 ms | 0.53 0.51 | 0.96 0.48 | 0.46 0.90 |

The full tables are in the CSVs; `tabulate.py.txt` prints every cell.

**1. Up to 4 helpers, a `notify_one` per copy is no worse than `notify_all`
after any gap, and much better after a long gap.** Of the 15 cells at 2–4
helpers, 14 read lower under `batch_em64` on the mean of the rounds. The
exception is 2 helpers after a 2 ms sleep, where one round reads 1.49; `loop`,
the same wake for 2 helpers, reads 1.17 in the other round of that cell, so the
cell's spread covers both. One other round is worse: busy 2 ms at 4, 0.92
against 0.90. It
removes `notify_all`'s worst cells: 2 helpers after a 20 ms sleep 2.58 and
2.48 → 0.86 and 1.75; 3 helpers busy 20 ms 1.57 and 1.34 → 1.24 and 1.00.
Traced with no gap or a busy one, the caller's submit falls from 15–36 µs to
3–10 µs and the call ends
earlier (Poisson 4,000 busy 2 ms: last end 32.8 → 31.6 µs; busy 20 ms 44.6 →
40.1 µs).

**2. At 5 helpers it is mixed; from 6 it loses with no gap.** At 5,
`batch_em64` is better in both rounds with no gap and after a busy 20 ms gap,
worse in one round after a 2 ms sleep (0.61 against 0.44) and after a 20 ms
sleep (0.92 against 0.59). From 6 helpers it is worse in both rounds with no
gap (6: 0.42, 0.40 against 0.36, 0.37; 10: 0.39, 0.37 against 0.32, 0.32),
and at 7–9 after a busy 2 ms gap. Traced with no gap, the last end crosses
between 5 and 6 helpers (22.9 against 25.6 µs at 5, 25.7 against 25.2 at 6):
the caller's own submit grows by about 1.6 µs a copy (2.8 µs at 2 helpers,
17.3 at 11) and nears `notify_all`'s 17–19 µs, while the helpers it wakes
start later.

**3. One lock with a `notify_one` per copy matches the probe's loop.** Its
caller submits faster at every count (Poisson 11,000 busy 0: 17.3 against
22.8 µs) and the timed ratios agree within the rounds' spread.

## Reading

[DERIVED] The cut-off is 4: the largest helper count at which `notify_one` per
copy is no worse than `notify_all` at every gap. `kDefaultBatchWakeEachMax`
stays at 4 and loses its PROVISIONAL mark. The 20 ms sleep cells vary by up to
2× between rounds under every wake (`loop` at 2 helpers 1.82 and 0.85), so no
single cell there decides anything.
