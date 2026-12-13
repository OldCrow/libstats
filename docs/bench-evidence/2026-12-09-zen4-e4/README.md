# Z, E4: correctness and the quiet measurement of the rule as it ships, 2026-12-09

E4 of step 5 in dev's `PLAN.md` ("E4 runbook" under E4), on Z: Zen 4, 6C/12T,
AVX-512, Windows 11, clang-cl Release, power plan Turbo, on AC. Prototype head
`f579e3c` (step 0). `LIBSTATS_THREAD_COUNT` unset: 12 threads, the default.

**Result: one stop condition, as written.** FORCE_PARALLEL is more than 1.10×
slower than FORCE_VECTORIZED in both rounds for LogNormal PDF at 10,000 (busy
gaps of 2 and 20 ms, sleeping gaps of 2 and 20 ms) and at 15,000 (busy 20 ms).
No other row or size meets a stop condition. The correctness half has none.

## Correctness

| Step | Result | File |
|---|---|---|
| (a) `system_inspector --quick` | 12 logical, 6 physical, AVX-512 | `system_inspector_quick.txt` |
| (b) clean Release build of the whole tree | 423/423, 0 compiler warnings (the log's two "warning" lines are one CMake deprecation notice in Highway's `CMakeLists.txt`) | `library_build.log` |
| (c) `ctest -LE "timing\|benchmark" -j 6` | 139/139 | `ctest_correctness.txt` |
| (d) `test_pool_nested_concurrent`, `until-fail:20` | 20/20, 71 s | `ctest_nested_x20.txt` |
| (e) `accuracy_sweep - --strategy-identity parallel` | `mismatched=0`, hash `8b24693940573814` at 12, 6 and 7 threads (Z's native-checks hash); the scalar control exits 2, 2,142 mismatched | `identity.txt` |
| (f) idle-wake and slow-worker guards, `until-fail:5` | 5/5 each | `ctest_guards_x5.txt` |

## The quiet run

`e4_z.ps1.txt` (the launcher at `f579e3c`) from a fresh directory outside the
repo, screen locked, 20:06–20:23. It built `batch_gap_bench` and `pool_trace`
with a library TU's flags, 0 warnings (`bench_build.txt`; hashes in
`environment.txt`). Two rounds, the second in reverse order; all ten processes
exited 0; every gate passed at 7.2% or less; no Modern Standby entry or exit
(`run.txt`). Tables: `tables.md`, from `tools/bench/e4_analyze.py --machine Z`.

**What it decides** (the runbook's three questions):

1. **PARALLEL can still lose to VECTORIZED below the crossover**, on LogNormal
   only. Back to back it does not (10,000: 0.82). After a gap, at 10,000:
   busy 2 ms 1.36, busy 20 ms 1.70, sleep 2 ms 1.51, sleep 20 ms 1.47; at
   15,000 busy 20 ms 1.31. In ns per element, busy 20 ms at 10,000:
   VECTORIZED 2.61–2.71, PARALLEL 4.52 in both rounds. Gamma CDF and Poisson
   are at or below 1.00 at every size from 10,000, and 0.94–1.03 at 4,096.
   LogNormal at 4,096, busy 20 ms, reads 1.22 on the mean but 1.37 and 1.07
   by round, so it meets no condition.
2. **The crossovers at busy gaps are the even split's**: LogNormal 15,000 at
   0 ms, 25,000 at 2 ms, 50,000 at 20 ms; Gamma CDF 10,000 throughout; Poisson
   10,000 (the even split's 12,500 at 20 ms is not a measured size here).
   After a sleep: LogNormal 25,000 at 2 ms and 50,000 at 20 ms, the others
   10,000. So the 1.25× crossover still moves with the gap for LogNormal, at
   20 ms and after a sleep, as it did under the even split.
3. **The straggler**: Gamma CDF 15,000 and 20,000 end 6–13% earlier than the
   even split's trace in five of the six cells, with all 12 workers used; at
   15,000 and 20 ms it ends 2% later (379 µs against 372). LogNormal 10,000 (the trace calls the job without a
   floor) runs at 1.44 ns per element back to back against 2.63, with 9
   workers against 6.

**Inference, untested:** the floor gives LogNormal PDF 4,761 elements per
helper (Windows 10 µs over the AVX-512 table's 2.1 ns), so two helpers at
10,000 and three at 15,000, for a call that takes about 21 µs on the caller
alone. After a gap the helpers start late and each holds a
piece, so the call waits for them; the floor is priced on a back-to-back cost.

## Stop and report

Per the runbook, no library change without the user's decision. K, M and I
have not started E4.
