# K, E4, 2026-12-10: stopped on LogNormal PDF at 4,096 and 10,000

E4 on the Kaby Lake Mac (i7-7820HQ, 4 cores, 8 threads, AVX2), by dev's
PLAN.md "E4 runbook" and `tools/bench/E4_BRIEF_KMI.md`. Prototype head
`d90f8e6` (`4466ec9` plus the brief), Apple clang 15.0.0, Release, the
default 8 threads.

**Result: correctness is clean; the quiet measurement stops on four cells,
all LogNormal PDF.** Three of the four are not the long-gap condition, so
the repeat rule does not apply and no repeat was run. No library code was
changed.

## Correctness

| Check | Result | File |
|---|---|---|
| Release build, incremental | exit 0, 0 warnings | `build.log.txt` |
| `system_inspector --quick` | AVX2 | `k_e4_run.txt` |
| `ctest -LE "timing\|benchmark" -j 4` | 140/140 | `ctest.log.txt` |
| `test_pool_nested_concurrent`, `until-fail:20` | 20/20 | `nested20.log.txt` |
| `test_pool_submit_batch_rollback`, `until-fail:20` | 20/20 | `rollback20.log.txt` |
| identity, `parallel`, at 8, 4 and 7 threads | `mismatched=0`, hash `adb0bb765d3e93d` each | `k_e4_run.txt` |
| identity, `scalar` control | exit 2, 1,935 mismatched | `k_e4_run.txt` |
| idle-wake and slow-worker guards, `until-fail:5` | 5/5 each | `guards5.log.txt` |
| ThreadSanitizer build (`build-tsan`, RelWithDebInfo) | exit 0, 0 warnings | — |
| ThreadSanitizer, the correctness set, `--parallel 2` | 140/140, 0 `WARNING: ThreadSanitizer` | `tsan_ctest.log.txt` |
| ThreadSanitizer, `test_pool_nested_concurrent`, `until-fail:5` | 5/5, 0 warnings | `tsan_nested5.log.txt` |
| `batch_gap_bench` and `pool_trace`, built after the library | 0 warnings each | — |

**Two `STOP:` lines in `k_e4_run.txt` are the script's error, not
findings**: "correctness is not 140/140" and "TSan correctness is not
140/140". `k_e4.sh` looked for ctest's older summary wording; ctest 4.5.1
prints `100% tests passed out of 140`. Both runs exit 0 with 140 `Passed`
lines and no `Failed`, `Timeout` or `Not Run`.

## The quiet run

22:05–22:22 local (03:05–03:22 UTC), two rounds, the second reversed; on AC
power, the display off from 22:02 (`pmset -g log`), 180 s delay, every gate
between 1.64 and 1.96 against 2.0, ten processes exit 0 (`run.txt`).
`analysis.md` is `e4_analyze.py`'s output; P ÷ V is FORCE_PARALLEL ÷
FORCE_VECTORIZED, mean of the rounds.

### The stops

| Cell | P ÷ V | Condition |
|---|---|---|
| LogNormal 4,096, busy 2 ms | 1.42, 1.42 | above 1.10 in both rounds |
| LogNormal 4,096, sleep 2 ms | 1.45, 1.46 | above 1.10 in both rounds |
| LogNormal 10,000, busy 2 ms | 1.15, 1.20 | above 1.10 in both rounds |
| LogNormal 4,096, busy 20 ms | 1.67 (mean) | above 1.25, long gap |

Near the conditions without meeting them: LogNormal 10,000 busy 20 ms 1.25,
LogNormal 4,096 sleep 20 ms 1.24, Poisson 4,096 busy 2 ms and 20 ms 1.08.

LogNormal PDF, median ns per element, both rounds:

| Size, gap | VECTORIZED | PARALLEL |
|---|---|---|
| 4,096, back to back | 5.86, 5.87 | 5.38, 4.78 |
| 4,096, busy 2 ms | 8.28, 8.27 | 11.78, 11.78 |
| 4,096, busy 20 ms | 8.61, 8.40 | 14.72, 13.60 |
| 4,096, sleep 2 ms | 21.71, 21.76 | 31.51, 31.87 |
| 4,096, sleep 20 ms | 21.79, 21.92 | 27.19, 26.94 |
| 10,000, back to back | 6.03, 6.05 | 3.36, 3.37 |
| 10,000, busy 2 ms | 7.19, 7.15 | 8.29, 8.61 |
| 10,000, busy 20 ms | 7.39, 7.17 | 9.21, 8.96 |
| 10,000, sleep 2 ms | 21.29, 21.40 | 15.47, 15.47 |

The two rounds agree to within a few percent in every stop cell, and the
unquiet smoke pass read 1.46 in the sleep 2 ms cell before the run.

### What the numbers are consistent with [inference, not traced]

The AVX2 row cost of LogNormal PDF in `dispatch_thresholds.h` is 7.19 ns
(`kAvx2Cost`, provisional), so the floor gives one helper per 3,477
elements: one helper at 4,096 and two at 10,000. Measured back to back,
VECTORIZED costs 5.86 ns here, so the whole 4,096 call is 24 µs of work,
under the 25 µs floor, and a cost of 5.86 would give 4,096 no helper. After
a gap the call with one helper costs about 14 µs more than VECTORIZED at a
busy 2 ms gap (25 µs more at 20 ms, 40 µs more after a 2 ms sleep). Z's
row cost (2.1 ns, AVX-512) wakes no helper at 4,096 or 10,000, so Z's E4
did not exercise this cell. The trace cells below run the job without a
floor and do not show it. Not tested: the same cells with the row cost at
the measured value.

### The rest

Every Gamma CDF and Poisson cell meets the conditions, as does LogNormal
from 15,000. The worst P ÷ V at 25,000 or above is 0.72 (LogNormal, busy
20 ms).

Crossovers (1.25×), beside the even-split sitting at 8 threads
(`2026-11-28-kabylake-pool-proto`):

| Row | Back to back | Busy 2 ms | Busy 20 ms | Sleep 2 ms | Sleep 20 ms | Even split, 0 / 2 / 20 ms |
|---|---|---|---|---|---|---|
| Gamma CDF | 4,096 | 4,096 | 4,096 | 4,096 | 4,096 | 4,096 / 4,096 / 4,096 |
| Poisson | 4,096 | 10,000 | 10,000 | 4,096 | 4,096 | 4,096 / 10,000 / 10,000 |
| LogNormal | 10,000 | 25,000 | 25,000 | 10,000 | 10,000 | 10,000 / 50,000 / 50,000 |

Poisson's and LogNormal's crossovers still move with a busy gap (a result,
not a stop); LogNormal's moved down from 50,000 to 25,000 against the even
split. After a sleep they do not move between 2 ms and 20 ms.

Trace cells (table B in `analysis.md`): Gamma CDF 15,000 and 20,000 run at
59–63 ns per element at every gap with 7.5–8 workers, against 60–88 on the
even split, and the last range ends at 874–1,225 µs against 971–1,528.
LogNormal 10,000 reads 4.85 ns back to back and 9.4–9.5 after a gap,
against 5.33 and 11.0–11.3.

## Unexpected

- The stops above.
- VECTORIZED itself slows after a gap on this row: 5.9 ns back to back,
  8.3–8.6 after a busy gap, 21.7 after a sleep, as K's earlier sittings
  found.
- One `caffeinate` started by `k_e4.sh night` was still running after the
  script ended.

## Files

`k_e4.sh.txt` (K's script), `e4_run.sh.txt`, `k_e4_run.txt` (the script's
log: preparation, the smoke pass, the night run), `run.txt` (the quiet
run's gates), `environment.txt`, `policy_after.txt`, the ten CSVs,
`analysis.md`, and the logs named in the table.
