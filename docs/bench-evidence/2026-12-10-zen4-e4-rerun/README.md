# Z, E4 rerun after the E4 change, 2026-12-10

E4 on Z (`../2026-12-09-zen4-e4/`) stopped on LogNormal PDF at
10,000–15,000 after a gap. The user decided three changes (dev's PLAN.md,
"E4 change" under the E4 runbook): the wake, a `notify_one` per copy up to 4
copies (`../2026-12-10-zen4-e4-sweep/`) and one `notify_all` above; the
Windows floor 25 µs, as on macOS and Linux; and the stop condition after
gaps of 20 ms or more, 1.25× on the mean instead of 1.10× in both rounds.
The same change makes `submitBatch` all or nothing when a push throws
(the pool review's gap 2). This is E4 again on that library, with the same
runner (`e4_z.ps1`) and analyzer (`e4_analyze.py`, amended for the new
condition).

Library: `afcb806` plus the uncommitted E4 change (`environment.txt` hashes
`stats_static.lib`); clang-cl Release, 12 threads (the default).

## Correctness

| Check | Result | File |
|---|---|---|
| clang-cl and cl.exe Release builds, incremental | exit 0, 0 compiler warnings each | — |
| `ctest -LE "timing\|benchmark" -j 6`, cl.exe | 140/140 (139 and the new rollback test) | `ctest_correctness_msvc.txt` |
| `ctest -j 6`, clang-cl, every label | 156/156 | `ctest_full_clangcl.txt` |
| `test_pool_submit_batch_rollback` and `test_pool_nested_concurrent`, `until-fail:20` | 20/20 each | — |
| `accuracy_sweep - --strategy-identity parallel` | `mismatched=0`, hash `8b24693940573814` at 12, 6 and 7 threads, as in E4; the scalar control exits 2, 2,142 mismatched | `identity.txt` |
| idle-wake and slow-worker guards, `until-fail:5` | 5/5 each | `ctest_guards_x5.txt` |

The rollback test fails on the unfixed `submitBatch` (copies of a batch
that threw ran or stayed queued at k = 3–8) and passes on the fixed one.

## The quiet run

11:05–11:23, two rounds, the second reversed; Turbo plan, on AC, 180 s
delay, every gate at 7.9% or less, ten processes exit 0, no standby event
(`run.txt`). `analysis.md` is `e4_analyze.py`'s output; P ÷ V is
FORCE_PARALLEL ÷ FORCE_VECTORIZED, mean of the rounds.

**One stop: LogNormal PDF 15,000 after a 20 ms sleep, P ÷ V 1.32 on the
mean (1.47 and 1.19)**, above the long-gap condition's 1.25. PARALLEL reads
7.74 and 7.65 ns per element, VECTORIZED 5.27 and 6.42. E4 read 1.05 there.
At 25 µs the floor gives LogNormal 15,000 one helper where 10 µs gave three.
The crossed run's 1.18 and 1.26 in the same cell came from the same floor
and a `notify_one` wake.

Every other cell meets the amended condition. Against E4, LogNormal:

| Size, gap | E4 | Rerun |
|---|---:|---:|
| 10,000, busy 2 ms | 1.36 | 1.00 |
| 10,000, busy 20 ms | 1.70 | 0.95 |
| 10,000, sleep 2 ms | 1.51 | 1.01 |
| 10,000, sleep 20 ms | 1.47 | 1.02 |
| 15,000, busy 20 ms | 1.31 | 1.12 |
| 15,000, sleep 20 ms | 1.05 | 1.32 |

The 25 µs floor gives up part of the gain at larger sizes, as the crossed
run found: LogNormal back to back 25,000 0.41 → 0.53, 50,000 0.25 → 0.36;
Poisson busy 2 ms 10,000 0.43 → 0.63, 15,000 0.32 → 0.40. Gamma CDF is
unchanged. The crossovers (1.25×) are those of E4 at busy gaps, except
LogNormal busy 2 ms, 25,000 → 50,000.

## The long-gap cell repeated

`longgap/`: the same runner, library and gate, cut to LogNormal 10,000,
15,000 and 25,000 after a busy and a sleeping 20 ms gap, and a trace of
15,000, six rounds (11:28–11:38, gates 6.3% or less, every process exit 0,
no standby event; `longgap/e4_z_longgap.ps1.txt`). P ÷ V per round:

| Gap | 10,000 | 15,000 | 25,000 |
|---|---|---|---|
| busy 20 ms | 0.97 1.01 0.91 1.03 0.88 1.03 | 0.50 1.15 1.00 0.54 1.12 0.63 | 1.00 0.47 0.77 0.94 0.49 0.50 |
| sleep 20 ms | 0.79 0.83 0.92 1.05 0.94 1.01 | 0.87 0.90 0.99 0.57 1.03 1.06 | 0.69 0.41 0.97 0.82 0.55 0.81 |

LogNormal 15,000 after a 20 ms sleep reads 0.57–1.06, mean 0.90; no cell
reads above 1.15. The stop does not reproduce in a process that runs only
this row. The two sittings differ in the clock probe before each process
(the best of five 2,000,000-step loops): 625–655 ms here against 689–815 ms
in the full run, whose second round read 781 and 815 ms before its sleeping
and busy lines. [Inference, untested] The full run's cell ran on a slower
clock state, or after other rows had changed the cores' state in the same
process, and the one-helper batch is the most sensitive to either.

## The full E4 repeated [user, 2026-12-10]

`repeat/`: `e4_z.ps1` again, same library (`stats_static.lib` hash equal),
18:03–18:21, two rounds, every gate at 5.9% or less, ten processes exit 0,
no standby event; clock probe 679–737 ms. `repeat/analysis.md`: **no stop
condition.** Worst P ÷ V 1.18, LogNormal 10,000 after a 20 ms sleep.

LogNormal P ÷ V per round (r1, r2), rerun → repeat:

| Size, gap | Rerun | Repeat |
|---|---|---|
| 10,000, busy 2 ms | — (mean 1.00) | 1.05 1.00 |
| 10,000, busy 20 ms | — (mean 0.95) | 1.04 1.10 |
| 10,000, sleep 2 ms | — (mean 1.01) | 1.10 1.02 |
| 10,000, sleep 20 ms | — (mean 1.02) | 1.21 1.15 |
| 15,000, busy 20 ms | — (mean 1.12) | 1.14 1.16 |
| 15,000, sleep 2 ms | — (mean 1.01) | 1.03 1.24 |
| 15,000, sleep 20 ms | 1.47 1.19 | 1.11 1.06 |

Every other row and crossover is as in the rerun within its spread
(Poisson 10,000 busy 2 ms 0.63 → 0.58; LogNormal busy 2 ms crossover
50,000 → 25,000, E4's).

## Reading

[DERIVED] The E4 change removes E4's stop at 10,000 after every gap and at
15,000 after a busy 20 ms gap. Under the amended condition the rerun stopped
once, on the cell the crossed run named, by 0.07 on the mean; a six-round
repeat of that cell and a repeat of the full E4 both meet the condition
(1.11 and 1.06 there). The cheapest row after a long gap moves between
about 1.0 and 1.5 from sitting to sitting on Z, with its worst readings
after a 20 ms sleep at 10,000–15,000: the first-wake cost the release
documents state. Of the two full sittings with the change, the first
stops on that cell and the second meets every condition.
