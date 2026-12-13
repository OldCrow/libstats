# K native checks, 2026-12-07

Step (3) of "Implementing the decided rule" in dev's `PLAN.md`, run by its
"Native-checks runbook" on K: Kaby Lake, 4C/8T, AVX2 with FMA, macOS 13.7.8,
AppleClang 15.0.0. Prototype head `3e96f77`, corvus v1.2.1. No timing here is
a result; the machine ran no other build or session, load 1.7–2.5. Every
binary ran outside the Claude Code sandbox. Script: `k_native_checks.sh.txt`;
full log: `run.txt`.

**No stop condition was met.**

| Step | Result |
|---|---|
| (a) `system_inspector --quick` | AVX2, FMA, 8 logical / 4 physical cores |
| (b) Release build, all targets | 0 warnings (`build.log`) |
| (c) correctness, `-LE "timing\|benchmark"` | 138/138 (`ctest.log`) |
| (d) identity, default (8) threads | `calls=4779 mismatched=0 hash=adb0bb765d3e93d`, exit 0 |
| (d) identity, `LIBSTATS_THREAD_COUNT=4` | `calls=4779 mismatched=0 hash=adb0bb765d3e93d`, exit 0 |
| (d) identity, `LIBSTATS_THREAD_COUNT=7` | `calls=4779 mismatched=0 hash=adb0bb765d3e93d`, exit 0 |
| (d) scalar control | `mismatched=1935`, exit 2 (Z: 2,142) |
| (e) slow-worker guard, `until-fail:5` | 5/5 pass (`guard5.log`) |
| (f) probe build, `-Wall -Wextra` | 0 warnings |
| (f) `lib` rule, three passes | 96 data rows, all `BitIdentical=1`; header `T=8`, `ecpus=0` |

The hash is the same at the three thread counts and differs from Z's
AVX-512 hash (`8b24693940573814`, clang-cl), as the runbook expects.

## The `lib` rule control (`lib_rule*.txt`)

On K every call is a P call. In all 48 `#lib` lines across the three passes,
`CallsOnE=0` and `OverOnP=0`. The runners never exceed the floor's helpers
plus one:

| Row, size | `ElementsPerHelper` | `FloorHelpers` | median / max `RunnersOnP` |
|---|---|---|---|
| Poisson 10,000 | 1,004 | 7 | 8 / 8 (7 / 8 in one sleep cell at 20 ms) |
| Poisson 15,000 | 1,004 | 7 | 8 / 8 (7 / 8 in one sleep cell at 20 ms) |
| LogNormal 10,000 | 3,477 | 2 | 3 / 3 |
| LogNormal 15,000 | 3,477 | 4 | 5 / 5 |

Poisson's floor asks for 9 and 14 helpers, which the pool of 8 caps at 7.

## ThreadSanitizer on macOS (`tsan_ctest.log`)

`build-tsan`, RelWithDebInfo, `-fsanitize=thread -fno-omit-frame-pointer`,
tools and examples off, 0 build warnings. The whole correctness set with
`LIBSTATS_STRESS_SCALE=0.1` and `tests/tsan.supp`, `--parallel 2`: **138/138,
no `WARNING: ThreadSanitizer`**. The slow-worker guard's timed check held
under instrumentation.

## The guard on the even split (`unfixed_guard.txt`)

A scratch worktree at `3e42948` (the even split, before the job), with
`tests/test_pool_slow_worker_guard.cpp` from `3e96f77` added. Release build,
reusing `build-release`'s corvus v1.2.1 source. **Both checks fail, as
expected.** That tree's default is 4 threads. The slow thread ran its whole
even share, 16,384 of 65,536 elements, in every trial, and every call took
160.4–160.5 ms against the 120 ms bound. On the job (`fixed_guard.txt`, 8
threads), the slow thread ran 8,192 of 131,072 elements and each call took
80.2 ms. The worktree is removed; nothing from it is committed.
