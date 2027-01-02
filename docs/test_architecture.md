# Test Architecture

This document describes the v3.x test organisation.

## Test categories

| Category | Label | Notes |
|---|---|---|
| Correctness | none | Safe for parallel CI runs |
| Timing-sensitive | `timing` | Run serially on a quiet machine |
| Benchmark | `benchmark` | Not part of normal correctness validation |

`ctest -N` lists the tests; the number depends on the platform and the compiler.
The `run_tests_correctness` target leaves out some correctness tests too: those
whose names match `stress|comprehensive|dynamic`.

Every correctness case has been seen to fail on a defect planted for it
(`docs/TEST_CORRECTNESS_AUDIT.md`). A new case needs the same: name the defect,
plant it in a scratch copy, see the case fail.

**Cap the memory of a planted defect.** One that broke the thread count filled
87 GB of committed memory and took the machine down. On Windows, run the tests in
a job object with a limit; on Linux, under `ulimit -v`.

## Standard correctness command

```bash
ctest --test-dir build --output-on-failure -LE "timing|benchmark"
```

## Split timing cases

A binary that mixes correctness and timing cases is registered twice
(`libstats_split_timing_cases` in `tests/CMakeLists.txt`, #212): `<name>`
runs everything except its timing cases, unlabelled, and `<name>_timing`
runs only those, labelled `timing`. A case is timing when it asserts on a
duration, speedup or ratio of times; printing one does not count. Labelling
a whole binary `timing` would keep its correctness cases out of CI's
correctness run. `<name>_timing_split_names` checks that every named case
still exists.

A speedup measured against a loop of public scalar calls does not show that SIMD
runs, because each call takes a lock. `test_simd_speed_gates` and
`BatchKernels.TheActiveTierIsNotTheFallback` show that. For a record, run
`scripts/timing_tests_run.py`, not ctest. Evidence: `docs/TEST_TIMING_AUDIT.md`.

## Gate and accuracy tests

- `test_*_gates.cpp`: contract and regression gates (`test_contract_gates`,
  `test_batch_nan_gates`, `test_support_boundary_gates`,
  `test_concurrency_gates`, `test_simd_dispatch_gates`, `test_trig_ulp_gates`,
  `test_log_special_gates`; `test_parallel_batch_gates` is `timing`).
- Accuracy gates against high-precision references: checked-in vectors from
  `scripts/gen_*_vectors.py` (mpmath: 40 digits for the von Mises, Gaussian
and LogNormal CDFs; 200- to 320-bit precision for the SIMD trig/exp/log kernels), and tests with
  mpmath reference values in the source (`test_gamma_density_accuracy`,
  `test_gamma_quantile_accuracy`, `test_incomplete_gamma_beta_accuracy`,
  `test_probit_accuracy`, `test_tail_and_tie_accuracy`,
  `test_survival_tails`, `test_student_t_tails`, `test_von_mises_tails`
  and others).
- `test_vector_ops`: the dispatched `VectorOps` calls against scalar references, at every tail
  length; a new operation gets a check there.
- `test_distribution_api`: the interface every distribution shares (setters, refused values, `==`,
  moments, mode, median, entropy, sampling), one case each; also run against the shared library.
  A new distribution gets a case there.
- `test_distribution_identities` and `test_io_fit_fuzz`: oracle-free
  identities and round trips over all 27 distributions, and stream/fit
  fuzzing.

A new regression guard must be shown to fail against the unfixed state, on
the platform it targets, before it is trusted; see `AGENTS.md`, "Testing".
Two ways a guard can be structurally unable to fail, both seen on #97:

- **It passes on either side of the bug.** Asserting "Tier 2 is accurate to
  1.6e-7" also passes on a Tier 1 build, so it would never notice a
  regression. Make the assertion two-sided: decide the expected state
  independently (there, from `__cpp_lib_math_special_functions`) and require
  the library to agree.
- **It never runs.** That guard was first appended to a `timing`-labelled
  binary, and CI's correctness run is `-LE "timing|benchmark"`, so it
  executed on no runner. Green CI meant only that it compiled.

Reading the test catches neither; running it once against the broken build
catches both. Platform matters too: the defect it guarded (libstdc++
throwing `std::domain_error` from `std::cyl_bessel_i` through a `noexcept`
frame) does not reproduce on MSVC.

## Stress test

`test_concurrency_stress` races every distribution's readers against writer
programs (setters, fit, stream, assignment), runs two-writer rounds and a
strategy differential, and asserts values and progress only, so it is a
correctness test. A 120 s per-race watchdog turns a deadlock into a failure.
It runs serially (`RUN_SERIAL`), as does `test_concurrency_gates`. The
environment variable `LIBSTATS_STRESS_SCALE` (default 1) multiplies its
rounds and loop time; CI's ThreadSanitizer leg sets 0.1.

## Pool tests

`test_thread_pool` covers the PARALLEL job's call shape (block-aligned calls
that cover every element once), the work floor's caller-alone case and the
exception contract. `test_pool_idle_wake_guards` holds the idle-CPU and wake
guards. `test_pool_slow_worker_guard` makes the first helper to enter the
kernel slow and requires that it ran at most three quarters of an even share
and that the call finished in under 0.75 of the even split's time; it fails
on the even split (shown on Zen 4 under both compilers). It measures time but
is a correctness test (`RUN_SERIAL`, not `timing`), so CI runs it.

`accuracy_sweep - --strategy-identity parallel` compares `FORCE_PARALLEL`
with `FORCE_VECTORIZED` bit for bit: every instance's PDF, LogPDF and CDF
grid tiled to nine sizes from 4,096 to 100,003. It prints the calls, the
mismatched calls and a hash of the output (per ISA), and exits 2 on a
mismatch. `scalar` in place of `parallel` is the control: it must mismatch.

## Analysis tests

Generic analysis coverage:

- `test_analysis_reference.cpp`: every statistic, p-value and interval against reference values
  (`scripts/gen_analysis_reference_values.py`); a new analysis function gets a row there
- `test_goodness_of_fit.cpp`
- generic `stats::analysis` functions in enhanced distribution tests

Distribution-specific analysis coverage:

- `test_gaussian_analysis.cpp`
- `test_poisson_analysis.cpp`
- `test_discrete_analysis.cpp`
- `test_distribution_analysis.cpp` (exponential, gamma, binomial)

## Copy/move tests

Concurrent copy/move stress testing lives in `tools/copy_move_stress.cpp`,
covering all 27 distributions under multi-threaded copy/move load. The
`noexcept`-move static assertions
(`std::is_nothrow_move_constructible_v<D>` / `_assignable_v<D>`) live in
`tests/test_copy_move_cache.cpp`.

## SIMD tests

`simd_verification` is the primary SIMD correctness and performance validation tool:

```bash
./build/tools/simd_verification
```

CI can validate SIMD compilation, but real-machine SIMD runtime validation is still needed for release confidence.

## Adding tests

Use GTest for new correctness tests unless a small standalone executable is more appropriate. Register new GTest files with `create_libstats_gtest` in `tests/CMakeLists.txt`.

Keep timing assertions out of correctness tests. If a test depends on wall-clock speed, label it `timing`.
