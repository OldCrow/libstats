# Test timing audit (PLAN.md, step 6)

Zen 4, clang-cl 23.1.7 Release, 2027-01-02, at `48682470`. Covers every test that depends on a clock, a sleep or the
number of cores. The library was not changed. The numbers were taken on an idle machine, but not behind the quiet
gate: they are no record. K, I and M have not run the changed tests yet; they do so at their sitting
(`scripts/timing_tests_run.py`).

"Planted" means that the defect was built into a scratch copy and the test was run against it.

## Result

- All 18 timing cases passed 12 of 12 quiet runs. `test_code_layout` failed 4 of 8: a fault of the test, fixed.
- Most of the speedup gates could not fail for the reason they name. With **every SIMD kernel replaced by its scalar
  fallback**, no speedup case failed, and none of the correctness tests tried. Two new tests now fail on that.
- No test failed under load (16 busy threads on 12 logical CPUs) or in shuffled order.

## Findings, most severe first

- [x] **T1. A total loss of SIMD passed every gate.** `tests/include/validators.h`, `getSIMDValidationThreshold`. The
  baseline is a loop of public scalar calls, each of which takes the distribution's lock, so a batch wins without SIMD:
  Gaussian 2.9×, Discrete 22×, Uniform 19–28×, Cauchy 2.6×, Pareto 1.95×, against bars of 1.08–1.3. Fixed with
  `SimdSpeedGates.Exp` and `.Cos` (`tests/test_simd_speed_gates.cpp`, label `timing`): the dispatched kernel against a
  bare loop of the standard function, bar 1.5×. And with `BatchKernels.TheActiveTierIsNotTheFallback`
  (`tests/test_batch_kernels.cpp`), which needs no clock and so runs in CI.
- [x] **T2. `test_code_layout` failed 4 of 8 quiet runs.** `tests/code_layout_probe.cpp`, `measure()`. It timed single
  calls. Windows' `steady_clock` ticks every 100 ns and a Uniform PDF call takes about 1,000 ns, so one tick moved the
  reading by 8.3–10% against a bar of 8%; every failure read 1.083–1.085×. It now times 16 calls as one sample: 20 of
  20 runs pass, the largest ratio 1.062×.
- [x] **T3. Both `AutoDispatchAssessment` cases passed with AUTO fixed to SCALAR.** `tests/test_gaussian_enhanced.cpp`,
  `tests/test_gamma_enhanced.cpp`. The bar was AUTO ≤ 5× (Gamma 2×) the scalar time, and SCALAR reads 1×. Above 100
  elements the bar is now 0.7×. Zen 4 reads 0.05–0.1×; the slowest tier, Ivy Bridge, has Gaussian PDF at 5.2× and Gamma
  PDF at 3.4× the scalar speed (`docs/SIMD_BENCHMARK_RESULTS.md`), that is 0.19× and 0.29×.
- [x] **T4. The thresholds had dead branches.** `tests/include/validators.h`. They chose bars by `__AVX512F__` and
  `__AVX2__`, which describe the test's own build. That is the x86-64 baseline by default, so the calibrated bars never
  applied. Removed; the bars in force are unchanged.
- [x] **T5. Gamma's batch case had its own bars, 0.5× and 0.2×.** `tests/test_gamma_enhanced.cpp`. It passed at half the
  scalar speed. It now uses the shared bars.
- [x] **T6. `DiscreteEnhancedTest.CachingSpeedupVerification` was a correctness test kept out of CI.** Its clock bounds
  (100 µs for four getters) tested nothing, and their label hid its value checks. Now `CachedMomentsFollowTheParameters`,
  without a clock, in CI's run.
- [x] **T7. `ErfPerformance` and `GammaPerformance` accepted a slowdown of 2×.** `tests/test_math_comprehensive.cpp`. The
  bar is now 1×; Zen 4 reads 9.5× and 4.5×. They stay green without SIMD in libstats, because these kernels are corvus's.
- [x] **T8. `simd_verification` exits 0 when a check fails** (`tools/simd_verification.cpp:950`). A script that reads the
  exit code would miss it. `scripts/timing_tests_run.py` reads its summary instead; the tool is unchanged.
- [ ] **T9. Five of six PARALLEL speedup bars pass when PARALLEL runs serially** (`LIBSTATS_THREAD_COUNT=1`): all but
  Poisson's. They compare with the scalar loop. Covered by `test_parallel_batch_gates`, `ParallelBatchFittingSpeedup` and,
  without a clock, `test_dispatch_by_work`. Removal: see below.

## Which planted defect each gate now catches

| Defect | Caught before | Caught now |
|---|---|---|
| no SIMD kernels | nothing | `SimdSpeedGates.Exp`, `.Cos` (1.00×, 1.01×), `TheActiveTierIsNotTheFallback`; 3 of 3 runs |
| AUTO always SCALAR | `test_dispatch_by_work` (2 cases) | also both `AutoDispatchAssessment`; 3 of 3 runs |
| AUTO always VECTORIZED | `test_dispatch_by_work` (1 case) | the same |
| AUTO always PARALLEL | nothing | nothing: the per-row work floor then runs a small batch on the caller alone |
| PARALLEL runs serially | Poisson, `ParallelBatchFittingSpeedup`, `test_parallel_batch_gates` | the same |
| one link offset 12% slower | not tried | `test_code_layout`, all 7 kernels; 3 of 3 runs |
| 1.7 µs more per call | `AutoDispatchAssessment` at 5 elements | the same |

To repeat T1, compile the scalar kernels into the active slot and run the new gates:

```cpp
// src/simd_dispatch.cpp:558, batchKernels():
return kBatchKernelsFallback;   // TheActiveTierIsNotTheFallback fails; the *_enhanced cases pass
```

To repeat T2, print one reading of the old probe on Windows: `uniform_pdf call 1000 ns`, then `900 ns`, nothing between.

## Checked and left alone

- `test_submit_failure`: 8 s quiet, 14 s loaded, because a 2 ms sleep lasts a 15.6 ms tick on Windows. Limit 120 s.
- `GammaQuantileAccuracy.LargeShape`: 20 ms against a 1 s hang guard.
- `test_pool_idle_wake_guards`, `test_pool_slow_worker_guard`, `test_parallel_exception_propagation`, `test_benchmark`,
  `test_thread_pool`: 5 to 8 loaded runs each, no failure.
- Tests that assert a strategy at a fixed size (`test_dispatch_by_work`, `test_system_capabilities`) use the cost tables
  that the sittings replace. The closest, Gamma CDF at 1,408 elements, has 3.7× (AVX-512) to 11.5× (AVX) the work it
  needs, so a new capture should not move it.

## Open: removals, for the user to decide

These cases can fail only if a batch becomes slower than a loop of locking calls. T1's gates and
`test_parallel_batch_gates` cover the rest.

- The PARALLEL bar (not the value checks) in `SIMDAndParallelBatchImplementations` of Gaussian, Gamma, Discrete,
  Exponential and Uniform.
- `VectorizedSpeedup` of Cauchy, Laplace, LogNormal, Pareto, Rayleigh and Weibull.

Recommendation: remove the five PARALLEL bars, keep the six `VectorizedSpeedup` cases. They are cheap, have not failed
falsely, and would show a batch path that fell back to one call per element.
