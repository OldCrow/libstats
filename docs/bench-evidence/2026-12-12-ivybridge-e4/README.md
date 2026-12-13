# E4 on I (Ivy Bridge), 2026-12-12

**Done on the repeat.** The first full run stopped once, on the long-gap
condition in its one- or two-helper case (LogNormal PDF at 4,096 after a
busy 2 ms gap, P ÷ V 1.254 on the mean). The repeat of the full E4 on the
same library and conditions met every condition (worst 1.23, the same
cell). By the repeat rule the first run's stop is a result.

Authority: dev's PLAN.md, "E4 runbook" (with the condition decided
2026-12-12 for cells where the floor wakes one or two helpers), and
`tools/bench/E4_BRIEF_KMI.md`. Nothing here departs from either.

## Machine and build

- i7-3820QM, 4 cores / 8 threads, AVX (no AVX2, no FMA), Linux Mint,
  `intel_cpufreq` passive, governor `schedutil` before and after each run.
- Prototype head `4583501` (`4466ec9` plus tools and evidence; no library
  change). GCC 13.3.0, Release, `build-release/`.
- `system_inspector --quick`: 8 logical cores, AVX (`i_e4_run.txt`).
- Build: 0 warnings (`build.log.txt`). `batch_gap_bench` and `pool_trace`
  built after the library with its flags and
  `-DLIBSTATS_HAS_AVX=1 -DLIBSTATS_HAS_SSE2=1`, linked with `-ltbb`
  (this build has `LIBSTATS_HAS_TBB`): 0 warnings each.
- Driver: `i_e4.sh.txt` (adapted from K's `k_e4.sh`); session log
  `i_e4_run.txt`, the quiet part's console `quiet_nohup.log.txt`.

## Correctness (14:41–14:53 EST, after the daily AIDE check ended)

| Step | Result | Evidence |
|---|---|---|
| ctest `-LE "timing\|benchmark" -j 4` | 140/140 | `ctest.log.txt` |
| `test_pool_nested_concurrent` ×20 | 20/20, no timeout | `nested20.log.txt` |
| `test_pool_submit_batch_rollback` ×20 | 20/20 | `rollback20.log.txt` |
| identity, 8 / 4 / 7 threads | `mismatched=0`, `2bbe58c1e650ecc5` each | `identity.txt` |
| scalar control | exit 2, 1,926 mismatched | `identity.txt` |
| guards ×10 | 10/10 each | `guards10.log.txt` |

`i_e4_run.txt` holds one `STOP: correctness is not 140/140`: the script's
error. ctest 4.4 prints `100% tests passed out of 140`, without "0 tests
failed"; `ctest.log.txt` has 140 Passed lines. The note after it in the log
records the fix to the pattern (the same error as K's script).

## Quiet measurement

Screen locked, nothing else running, `LIBSTATS_THREAD_COUNT` unset
(8 threads). Gate: 1-minute load below 0.30.

| Run | UTC | Gate at each start | Processes | Stop |
|---|---|---|---|---|
| first (this folder) | 21:40–22:03 | 0.02–0.29 | 10 of 10 exit 0 | one, below |
| repeat (`repeat/`) | 22:03–22:28 | 0.22–0.29 | 10 of 10 exit 0 | none |

`repeat/environment.txt` records load 3.29: read as the first run ended,
before the 180 s delay; the repeat's first gated start read 0.22. Both
runs used the same binaries (sha256 in each `environment.txt`).
`analysis.md` and `repeat/analysis.md` are `e4_analyze.py --machine I`'s
output.

### The stop cell, LogNormal PDF at 4,096 (2 helpers on kAvx)

P ÷ V per round:

| Gap | First run | Repeat |
|---|---|---|
| back to back | 0.68, 0.68 | 0.63, 0.67 |
| busy 2 ms | 1.22, 1.29 (mean 1.254: **stop**) | 1.21, 1.24 (mean 1.23) |
| busy 20 ms | 1.26, 1.13 | 1.14, 1.27 |
| sleep 2 ms | 1.14, 1.12 | 1.12, 1.00 |
| sleep 20 ms | 1.11, 1.11 | 1.10, 1.15 |

PLAN.md predicted this cell ("Scope of K's stop across the fleet"). Under
the condition before 2026-12-12 (1.10× in both rounds at gaps up to 2 ms),
busy 2 ms and sleep 2 ms would stop in both runs. Under the decided
condition (1.25× on the mean after any gap where the floor wakes one or two
helpers) the cell sits on the bound: 1.254 and 1.23. Back to back the same
cell gains about a third (0.63–0.68), which is the trade E2 chose.

### Table A, summary (both runs agree)

- No other cell is above 1.0. At 25,000 and above the worst is 0.44
  (LogNormal, busy 20 ms).
- Crossovers (PARALLEL at least 1.25× faster from this size on), Gamma
  CDF / LogNormal / Poisson, the same in both runs:

  | Gap | Gamma CDF | LogNormal | Poisson | Even split, 8 threads |
  |---|---:|---:|---:|---|
  | back to back | 4,096 | 4,096 | 4,096 | 4,096 / 4,096 / 4,096 |
  | busy 2 ms | 4,096 | 10,000 | 4,096 | 4,096 / 100,000 / 25,000 |
  | busy 20 ms | 4,096 | 15,000 | 4,096 | 4,096 / 200,000 / 50,000 |
  | sleep 2 ms | 4,096 | 10,000 | 4,096 | not measured |
  | sleep 20 ms | 4,096 | 10,000 | 4,096 | not measured |

- The (i)/(ii) question for I under `schedutil`: the crossover moves with
  the gap only on LogNormal, one size step (10,000 to 15,000 at busy
  20 ms). The even split's 25,000 stop condition (LogNormal 1.19× slower)
  is gone: LogNormal at 25,000 reads 0.40–0.44 in every state.

### Table B, traces (mean of the rounds, first run / repeat)

| Cell | Gap | ns/elem | Last end µs | Earlier ns/elem | Earlier last end µs |
|---|---|---:|---:|---:|---:|
| GammaCDF 15,000 | 20 ms | 178.3 / 178.5 | 2602 / 2597 | 596.1 | 8869 |
| GammaCDF 20,000 | 20 ms | 148.8 / 154.0 | 2938 / 3049 | 458.0 | 9090 |
| LogNormal 10,000 | 2 ms | 9.59 / 9.57 | 87 / 87 | 21.24 | 195 |
| LogNormal 10,000 | 20 ms | 9.93 / 10.22 | 88 / 91 | 19.06 | 167 |

Every trace cell now has all 8 workers taking part (the earlier trace had
6–7 on LogNormal), and the call ends within about 0.2–0.7 ms of the last
piece's start on Gamma CDF, against 1.6–5.6 ms. I's late eighth worker no
longer sets the call's time. Full tables in `analysis.md`.

## Unexpected

Nothing beyond the script's ctest-wording error above.
