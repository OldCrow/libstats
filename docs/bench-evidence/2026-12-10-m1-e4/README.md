# E4 on M, 2026-12-10

Step 5's E4 (dev's `PLAN.md`, "E4 runbook"; brief: `tools/bench/E4_BRIEF_KMI.md`) on M:
Apple M1, 4 P + 4 E cores, NEON, macOS 27.2.1, AppleClang 21.0.0, corvus v1.2.1.
Prototype head `d90f8e6` (`4466ec9` plus the brief; library, tests and tools as
`4466ec9`). One detached launch, screen locked, under `caffeinate`, every binary
outside the Claude Code sandbox: `m_e4.sh.txt` (the sitting) and `m_gate.sh.txt`
(M's ambient-CPU gate in front of each bench process). `tools/bench/e4_run.sh` and
`e4_analyze.py` ran unchanged. 03:00–03:30 UTC, 2026-12-11 (22:00–22:30 local,
2026-12-10). Per-step log: `run_m.txt`; summary: `SUMMARY.txt`.

**Stopped: one stop condition, as written.** Poisson PDF at 100,000 after a 2 ms
sleep, FORCE_PARALLEL 1.25× and 1.24× slower than FORCE_VECTORIZED (condition: more
than 1.10× in both rounds after gaps up to 2 ms). The repeat rule does not apply (not
the long-gap condition). Every correctness check and M's addition met its condition.
The user decides.

## Correctness

| Step | Result |
|---|---|
| (1) Release build, `--clean-first` | 0 warnings, 224 compile steps (`build.log`); `system_inspector` NEON, 8 logical cores |
| (2) `-LE "timing\|benchmark"`, `-j 4` | **139/140 on the first pass**; `test_thread_pool` failed (below); alone, `until-fail:5`, 5/5 (`ctest_retry.log`) |
| (3) `test_pool_nested_concurrent`, `until-fail:20` | 20/20 (`repeat_nested.log`) |
| (3) `test_pool_submit_batch_rollback`, `until-fail:20` | 20/20 (`repeat_rollback.log`) |
| (4) identity, default (8), 4 and 7 threads | `calls=4779 mismatched=0 hash=4f4cfc92e89b7c79` each, exit 0 (`identity.txt`): M's native-checks hash |
| (4) scalar control | `mismatched=1701`, exit 2 |
| (5) guards, `until-fail:5` | 5/5 each (`guards.log`) |

**The first-pass failure.** `ThreadPoolIntegration.ParallelForSlicesFloorAboveTheBatchIsOneCallOnTheCaller`
(`tests/test_thread_pool.cpp:917–918`) asserts that a floor above the batch makes one
call on the caller. On Apple silicon `runSliceJob` ignores the floor when the caller is
on an efficiency core and wakes every helper (`src/thread_pool.cpp:379–382`, the
E-cluster key decided in E2). When the test's thread starts on E (here under
`ctest -j 4` at load 21–51), the batch is split and the assertions fail; on P it
passes. The test predates nothing in E4 (`0bd8651`, 2026-12-07) and passed in M's
native checks by placement. It is a test that does not allow for the key, not a pool
defect [reading; the test's thread placement was not recorded]. The same test failed
in the evening's unquiet smoke pass, beside a 60 s watchdog failure of
`ConcurrencyGates.PoissonMedianUnderSetLambda` (a writer that never pauses against
200,000 `getMedian` reads; 3/3 alone in about 4 s; reader starvation under load
[inference, untested]), which did not recur here. The user decided before launch
(`RETRY_KNOWN=1`) that failures confined to these two tests are rerun alone and, if
they pass, recorded as a finding instead of a stop.

## M adds: the woken-helper rerun

`sched_probe` built at the head after the library (`-Wall -Wextra`, 0 warnings, no
x86 definitions), `SCHED_GAP=sleep ... Poisson,LogNormal 10000,15000 2000,20000
vec,lib`, three passes (`lib_rule.txt`, `lib_rule2.txt`, `lib_rule3.txt`; per-line
reading in `woken_helpers.txt`). Every data row `BitIdentical=1`.

| Row | Size | Sleep | Floor helpers | `EKeyFrac` (3 passes) | `MinWokenOnE` | `WokenOnP` where calls started on P |
|---|---|---|---:|---|---:|---|
| LogNormal | 10,000 | 2 ms | 1 | 1.00, 1.00, 1.00 | 7 | none on P |
| LogNormal | 10,000 | 20 ms | 1 | 1.00, 1.00, 1.00 | 7 | none on P |
| LogNormal | 15,000 | 2 ms | 2 | 0.985, 1.00, 1.00 | 7 | 2 (5 calls) |
| LogNormal | 15,000 | 20 ms | 2 | 1.00, 1.00, 1.00 | 7 | none on P |
| Poisson | 10,000 | 2 ms | 3 | 0.953, 0.960, 1.00 | 7 | 3 (15 and 13 calls) |
| Poisson | 10,000 | 20 ms | 3 | 1.00, 1.00, 1.00 | 7 | none on P |
| Poisson | 15,000 | 2 ms | 5 | 1.00, 1.00, 1.00 | 7 | none on P |
| Poisson | 15,000 | 20 ms | 5 | 1.00, 1.00, 1.00 | 7 | none on P |

Expected met in every cell: `EKeyFrac` 0.9–1.0, `MinWokenOnE=7`, `WokenOnP` equal to
the floor's helpers. The runners on E stay at 3–4 (the E cluster's size), as in the
native checks: the key wakes all seven, and only the E cluster runs them.

## The quiet measurement

Ten processes, each behind the gate (ambient CPU below 8% in two consecutive 10 s
windows, the user's noise processes paused through the process, `app_inkwell` added
for this sitting with the user's approval); every gate passed at its first window,
3.2–4.5% (`run.txt`); every process exit 0. Backblaze paused and Time Machine manual
by the user. VallumES's system extension (root) ran at about 25%, as in every M
sitting since 2026-11-29. `LIBSTATS_THREAD_COUNT` unset (8). Spotlight was indexing
the fresh build between processes (its pause holds only through a gated process).

### (A) P ÷ V, mean of two rounds; crossover where PARALLEL is at least 1.25× faster at every larger size

Even-split baseline: `2026-11-29-m1-pool-proto`, 8 threads (no sleeping gaps there).

| Row | Gap | 4,096 | 10,000 | 15,000 | 25,000 | 50,000 | 100,000 | 200,000 | Crossover | Even split |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GammaCDF | busy 0 ms | 0.24 | 0.22 | 0.21 | 0.21 | 0.20 | 0.20 | 0.20 | 4,096 | 4,096 |
| GammaCDF | busy 2 ms | 0.25 | 0.22 | 0.22 | 0.21 | 0.20 | 0.20 | 0.20 | 4,096 | 4,096 |
| GammaCDF | busy 20 ms | 0.26 | 0.23 | 0.22 | 0.21 | 0.20 | 0.20 | 0.20 | 4,096 | 4,096 |
| GammaCDF | sleep 2 ms | 0.88 | 0.72 | 0.47 | 0.28 | 0.21 | 0.21 | 0.20 | 10,000 | - |
| GammaCDF | sleep 20 ms | 0.32 | 0.62 | 0.68 | 0.59 | 0.45 | 0.33 | 0.22 | 4,096 | - |
| LogNormal | busy 0 ms | 1.00 | 0.75 | 0.63 | 0.69 | 0.43 | 0.34 | 0.27 | 10,000 | 20,000 |
| LogNormal | busy 2 ms | 1.00 | 1.05 | 0.90 | 0.96 | 0.53 | 0.38 | 0.30 | 50,000 | 50,000 |
| LogNormal | busy 20 ms | 1.00 | 1.07 | 0.90 | 1.03 | 0.62 | 0.41 | 0.32 | 50,000 | 50,000 |
| LogNormal | sleep 2 ms | 0.70 | 0.46 | 0.39 | 0.34 | 0.30 | 0.39 | 0.62 | 4,096 | - |
| LogNormal | sleep 20 ms | 0.83 | 0.51 | 0.43 | 0.36 | 0.32 | 0.29 | 0.30 | 10,000 | - |
| Poisson | busy 0 ms | 0.72 | 0.57 | 0.49 | 0.41 | 0.33 | 0.27 | 0.24 | 4,096 | 10,000 |
| Poisson | busy 2 ms | 1.01 | 0.68 | 0.63 | 0.46 | 0.34 | 0.28 | 0.25 | 10,000 | 12,500 |
| Poisson | busy 20 ms | 1.03 | 0.67 | 0.76 | 0.50 | 0.37 | 0.30 | 0.26 | 10,000 | 20,000 |
| **Poisson** | **sleep 2 ms** | 0.42 | 0.32 | 0.30 | 0.28 | 0.47 | **1.24** | 1.02 | none | - |
| Poisson | sleep 20 ms | 0.47 | 0.34 | 0.31 | 0.29 | 0.27 | 0.34 | 0.57 | 4,096 | - |

Cells above 1.00 in either round: Poisson sleep 2 ms 100,000 (1.25, 1.24) and 200,000
(1.03, 1.01); LogNormal busy 20 ms 10,000 (1.07, 1.08) and 25,000 (1.03, 1.03);
LogNormal busy 2 ms 10,000 (1.06, 1.04); Poisson busy 20 ms 4,096 (1.02, 1.05); three
more at 1.00–1.02, all at 4,096. Below 1.25 at 25,000 and above everywhere on the mean.

**Crossovers.** Busy 2 ms: GammaCDF 4,096, LogNormal 50,000, Poisson 10,000 (even
split 4,096, 50,000, 12,500). Busy 20 ms: 4,096, 50,000, 10,000 (even split 4,096,
50,000, 20,000). After a 2 ms sleep: 10,000, 4,096, none (the stop cell). After a
20 ms sleep: 4,096, 10,000, 4,096. Every busy crossover is at or below the even
split's, and the 2 ms and 20 ms busy crossovers are the same: on M the crossover no
longer moves between 2 and 20 ms of busy gap. After a sleep it moves, and on
Poisson it is not monotone in size.

### The stop cell

Median ns per element (`r1_gap_sleep.csv`, `r2_gap_sleep.csv`; busy 2 ms beside it):

| Size | V, sleep 2 ms | P, sleep 2 ms | V, sleep 20 ms | P, sleep 20 ms | V, busy 2 ms | P, busy 2 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 25,000 | 82.1, 82.1 | 23.0, 22.8 | 82.6, 82.2 | 23.9, 23.8 | 9.15 | 4.14, 4.23 |
| 50,000 | 46.8, 46.8 | 21.8, 21.8 | 82.3, 82.4 | 22.3, 22.1 | 9.17 | 3.07, 3.11 |
| 100,000 | 13.6, 14.0 | 17.0, 17.3 | 62.4, 64.5 | 21.5, 21.7 | 9.19 | 2.52, 2.55 |
| 200,000 | 11.5, 11.8 | 11.9, 11.9 | 35.4, 39.1 | 21.1, 21.1 | 9.20 | 2.29, 2.30 |

[Reading, not traced.] After a sleep the caller starts on the E cluster (M's stage-0
and stage-2 finding; here `EKeyFrac` 1.00). VECTORIZED is one busy thread: on E it
runs at about 82 ns per element, and the longer the call the more of it macOS runs
after moving that thread to a P core, hence 82 → 47 → 14 → 12 per element as the
size grows. PARALLEL wakes all seven helpers (the key), and the batch runs at
the E cluster's rate, 22 ns per element, until 200,000, where P cores come up within
the call. At 100,000 both calls take about 1.4–1.7 ms, and the one thread reaches a
P core sooner than eight do. After a 20 ms sleep the P cluster is slower to come up
for both (V 62 at 100,000), and PARALLEL wins. No floor or wake rule acts on this
cell: at 100,000 the floor already wakes every helper, and on E so does the key.
Earlier M sittings measured sleeping gaps only at 15,000 and 20,000 (E2 stage 0), so
this is the first reading above 25,000 after a sleep on M.

**Corrected 2026-12-11** by the traced repeat (`2026-12-11-m1-e4-cell/`): after a
2 ms sleep VECTORIZED starts on a performance core in 88–97% of calls, and only
3–8% move mid-call; the batch stays on the efficiency cluster. The 1.24 here is a
performance core near full clock beating four efficiency cores, and the repeat read
0.56–0.64 in this cell. The mid-call move above holds after 20 ms sleeps (34–77% of
calls). On these results the user amended the stop condition for Apple silicon;
under it this run meets every condition.

### (B) Trace cells, mean of two rounds; earlier trace at 8 threads (`2026-11-29-m1-pool-proto/trace/`)

| Cell | Gap | ns/elem | Workers | Last start µs | Last end µs | Earlier ns/elem | Earlier workers | Earlier last start | Earlier last end |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GammaCDF 15,000 | 0 ms | 63.27 | 8.0 | 851 | 947 | 68.86 | 8.0 | 42 | 1030 |
| GammaCDF 15,000 | 2 ms | 64.37 | 8.0 | 856 | 963 | 69.10 | 8.0 | 50 | 1034 |
| GammaCDF 15,000 | 20 ms | 64.13 | 8.0 | 872 | 959 | 71.82 | 8.0 | 88 | 1075 |
| GammaCDF 20,000 | 0 ms | 62.04 | 8.0 | 1142 | 1238 | 68.36 | 8.0 | 893 | 1363 |
| GammaCDF 20,000 | 2 ms | 62.65 | 8.0 | 1118 | 1250 | 68.21 | 8.0 | 893 | 1360 |
| GammaCDF 20,000 | 20 ms | 63.16 | 8.0 | 1143 | 1261 | 69.76 | 8.0 | 919 | 1390 |
| LogNormal 10,000 | 0 ms | 4.63 | 6.0 | 31 | 42 | 4.92 | 4.0 | 28 | 44 |
| LogNormal 10,000 | 2 ms | 7.21 | 7.0 | 48 | 66 | 6.99 | 5.0 | 37 | 66 |
| LogNormal 10,000 | 20 ms | 8.96 | 7.0 | 50 | 84 | 9.80 | 5.0 | 61 | 94 |

**The straggler.** Gamma CDF is 7–11% faster per element and ends 71–129 µs sooner.
The last piece now starts 87–132 µs before the call ends: a late helper takes one
guided piece, where under the even split a range starting at 893 µs set the end. The
E-core pacing seen on 2026-11-29 (E ranges ending at 1,330–1,350 µs against 800–850)
no longer sets the call's time. LogNormal 10,000 runs on more workers and ends no
later.

## What it decides, as far as M goes

1. **Can PARALLEL still lose to VECTORIZED?** After busy gaps, by at most 1.08 (the
   floor's purpose met). After a 2 ms sleep, yes: 1.24 at 100,000, the stop.
2. **The (i)/(ii) question.** On M the busy crossover no longer moves from 2 ms to
   20 ms. After a sleep it does, and not monotonically on Poisson.
3. **The straggler.** The call is no longer paced by the slowest worker.

## Files

`build.log`, `ctest.log` (the failing first pass, kept), `ctest_summary.txt`,
`ctest_retry.log`, `repeat_nested.log`, `repeat_rollback.log`, `identity.txt`,
`guards.log`, `system_inspector.txt`, `*_build.log` (probe and benches), `lib_rule*.txt`,
`woken_helpers.txt`, the ten CSVs, `run.txt` (gate readings), `run_m.txt`,
`SUMMARY.txt`, `environment_start.txt`, `environment.txt`, `environment_m.txt`
(hashes, `pmset -g`, assertions), `policy_after.txt`, `assertions_end.txt`,
`e4_analyze.txt`, `m_e4.sh.txt`, `m_gate.sh.txt`.
