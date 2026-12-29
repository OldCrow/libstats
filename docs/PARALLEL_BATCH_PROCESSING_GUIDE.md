# libstats Parallel and Batch Processing Guide

This guide describes the v2.x batch API for probability, log-probability, and CDF evaluation.

## Design model

Batch APIs use C++20 spans:

- input: `std::span<const double>`
- output: `std::span<double>`

The caller owns storage. The distribution writes results into the output span. Input and output spans must have the same size.

Manual strategy-specific v1.x methods were removed in v2.0.0. Use the unified span API plus `detail::PerformanceHint`.

## Basic usage

```cpp
#include "libstats/distributions/gaussian.h"
#include <span>
#include <vector>

int main() {
    auto normal = stats::GaussianDistribution::create(0.0, 1.0).unwrap();

    std::vector<double> x = {-2.0, -1.0, 0.0, 1.0, 2.0};
    std::vector<double> pdf(x.size());

    normal.getProbability(std::span<const double>(x),
                          std::span<double>(pdf));
}
```

## Supported batch operations

All standard distributions expose the same three batch operations:

```cpp
dist.getProbability(values, results, hint);
dist.getLogProbability(values, results, hint);
dist.getCumulativeProbability(values, results, hint);
```

`hint` is optional. With the default hint, libstats auto-dispatches based on batch size, operation type, distribution type, and system capabilities.

There is no batch quantile or batch survival. `getQuantile`, `getSurvival`
and `getHazard` are scalar methods.

## One parameter state per batch

A batch call under `VECTORIZED` or `PARALLEL` takes one
parameter snapshot and evaluates every element on it, so a concurrent setter
cannot mix two states into one result span. `SCALAR` is the exception: it
calls the locking scalar method per element, so it can mix states under a
concurrent setter. Only `FORCE_SCALAR`, and `MINIMIZE_LATENCY` for a few
elements, choose it; `AUTO` never does. Per-element is the v2.x behaviour.

## One result per element

A batch call gives an element the same bits whatever the batch's length, the
element's place in it and the strategy (`AUTO`, `FORCE_VECTORIZED`,
`FORCE_PARALLEL` or `MAXIMIZE_THROUGHPUT`), on one machine and build. The
elements after the last whole vector run through the vector code too, padded,
and so does a batch of one. `test_batch_agreement` guards this.

The scalar methods call the C library, so their last bits may differ from a
batch's. So may those of `FORCE_SCALAR`, and of `MINIMIZE_LATENCY` for up to 8
elements (4 on SSE2 and NEON), which run the scalar methods.

## Aliasing

The input and output spans of every batch overload must not overlap. The
size check (`values.size() == results.size()`, enforced) says nothing about
overlap, and several kernels re-read `values` after `results` has been
written — the Gaussian CDF tail fixups, every density that settles its
support after a `log` or an `exp` (Gamma, Beta, LogNormal, Weibull, Pareto) and
the InverseGamma and Cauchy LogPDF fixups — so an in-place call
(`dist.getCumulativeProbability(buf, buf, hint)`) returns wrong values with
no error (#112). Use a separate output buffer. The
lower-level `VectorOps` kernels *are* in-place safe by design; that guarantee
does not extend to the distribution layer.

The contract is documented rather than enforced by aliasing-safe tail
fixups. Debug builds carry an assert
(`LIBSTATS_ASSERT_NO_OVERLAP`) beside the size check in
`detail::DispatchUtils::autoDispatch`. Every batch overload reaches
`autoDispatch`, directly or through its delegate; Cauchy LogPDF repeats the
size check and the overlap assert on the caller's spans before delegating. An
aliased call therefore trips immediately in a Debug build. Under `NDEBUG` the
assert compiles out, so an aliased call in a Release build returns wrong values
silently.

## Exceptions from batch kernels

`ParallelUtils::parallelForSlices`, which backs `Strategy::PARALLEL`,
propagates an exception thrown inside a piece: the thread that threw skips the
rest of its piece, every other piece still runs, and when all are done the
caller rethrows the exception of the piece that starts lowest in the range
(#118). Pieces are claimed at run time, so which elements share the throwing
piece varies from call to call; the lowest throwing element's exception is the
one reported. `ParallelUtils::parallelFor` waits for every chunk, then harvests
its futures in order and rethrows the first exception.
`ParallelUtils::parallelReduce` and `parallelStatOperation` share that contract
(#127); their combine step does not run when a chunk threw.

## PerformanceHint

`detail::PerformanceHint` lets advanced callers influence dispatch without using removed strategy-specific APIs.

```cpp
stats::detail::PerformanceHint hint;
hint.strategy = stats::detail::PerformanceHint::PreferredStrategy::MAXIMIZE_THROUGHPUT;

dist.getProbability(std::span<const double>(values),
                    std::span<double>(results),
                    hint);
```

Available preferences:

| Hint | Meaning |
|---|---|
| `AUTO` | Let libstats choose the strategy (default) |
| `FORCE_SCALAR` | Use scalar loop |
| `FORCE_VECTORIZED` | Use SIMD/vectorized path |
| `FORCE_PARALLEL` | Use standard parallel path |
| `MINIMIZE_LATENCY` | Scalar loop up to 8 elements (4 on SSE2 and NEON), `FORCE_VECTORIZED` above |
| `MAXIMIZE_THROUGHPUT` | The dispatcher's multi-threaded choice: `PARALLEL` on every platform since v3.0.0 |

`WORK_STEALING` and `WorkStealingPool` were removed in v3.0.0 (until then `AUTO` and `MAXIMIZE_THROUGHPUT` chose them on hyper-threaded macOS).

A `PARALLEL` batch (forced or chosen) is one job on the thread pool, described
next, at any size: v3.0.0 has no element gate for it (#307). A direct
`parallelForSlices` call without a work floor still runs on the caller below
`arch::get_min_elements_for_parallel()` (1,536–8,192 elements, by SIMD
tier). `FORCE_PARALLEL` asks for that job, not
for a thread count: a batch whose work is below one helper's floor runs as
one kernel call on the caller, as `FORCE_VECTORIZED` does.

## How a PARALLEL batch runs

Since v3.0.0 a PARALLEL batch is one job on the global `ThreadPool`
(`ParallelUtils::parallelForSlices`; the job is in `src/thread_pool.cpp`).

- **Pieces are claimed, not dealt.** The caller and its helpers take pieces
  from one atomic index. A claim is max(256, remaining ÷ (2 × runners))
  elements, rounded down to 64-element blocks, so pieces shrink as the batch
  runs out and a slow or late thread holds one piece, not a fixed share. Each
  piece reaches the kernel in calls of the distribution's slice, so every
  strategy returns VECTORIZED's bits.
- **The work floor sets the helpers.** A helper is worth waking only for
  about a wake's worth of work: helpers = min(threads − 1, pieces − 1,
  count ÷ elements per helper), where elements per helper is the floor
  (`kWakeFloorNs`: 25 µs on every platform) over the
  VECTORIZED cost per element of the batch's code path on the SIMD tier in use
  (`detail::elementsPerHelperOf`, the cost tables in
  `core/dispatch_thresholds.h`). With no helper the caller runs the batch
  alone. A direct `parallelForSlices` call without the argument has no floor.
  `scripts/derive_row_costs.py` derives a cost table from a dispatcher bundle.
- **One wake.** The helpers are woken with one `ThreadPool::submitBatch`.
- **The caller takes part.** When it wakes every helper (threads − 1) it
  first yields until one has entered the job, for at most 50 µs, because on
  macOS a caller that keeps its CPU delays the workers it has just woken;
  with fewer helpers it starts at once. A caller that is itself a pool
  worker never waits, so a batch called from inside a pool task cannot
  deadlock.
- **Apple silicon.** If the caller is on an efficiency core at the call's
  start, every helper is woken and the caller starts at once: after a sleep
  the process sits on the efficiency cluster, where the floor's cost, measured
  on a performance core, wakes too few.
- **Thread count.** The pool has one thread per logical CPU
  (`std::thread::hardware_concurrency`); `LIBSTATS_THREAD_COUNT` overrides it.

`ParallelUtils::parallelFor`, `parallelReduce` and `parallelStatOperation`
keep one pool task per chunk.

## Strategy selection

The default dispatcher considers:

- batch size
- operation type (`PDF`, `LogPDF`, `CDF`)
- distribution type
- current CPU SIMD capabilities
- for eight distributions, the parameters, where they select another code path

Since v3.0.0 `AUTO` goes parallel by work: when batch size × cost per element
reaches one figure per SIMD tier (`detail::kParallelWorkNs`: AVX-512 40 µs,
NEON 65, AVX2 115, AVX and below 95; all but AVX-512's provisional). Seven
rows have a second cost for large parameters, where their kernels leave the
usual path; `costKey` on the distribution picks it. Setting
`LIBSTATS_DISPATCH=table` in the environment restores the per-row crossover
table and the element gate, for comparison.

How much work a wake needs depends on how long the pool has rested: on Zen 4
PARALLEL breaks even at about 30 µs after 2 ms and 50 µs after 60. So a batch
just above the figure can run slower than `FORCE_VECTORIZED` when calls
are far apart.

The figures, costs and tables live in:

```text
include/libstats/core/dispatch_thresholds.h
```

These values are architecture-specific. Performance results from AVX, AVX2, NEON, and AVX-512 systems should not be compared directly.

## Output storage

The output span must be pre-sized:

```cpp
std::vector<double> results(values.size());
dist.getLogProbability(values, results);
```

The function does not allocate output memory. This keeps batch paths predictable and avoids hidden allocations in hot loops.

### Where the output lies relative to the input

A batch runs slower when the output starts a short way past the input, counted
within a 4 KiB page: when `(results - values) mod 4096` bytes is small but not
zero. The processor takes each load for one that must wait for an earlier
store. Results do not change, only the time.

| Processor | Slow distance past the input | Worst case measured |
|---|---|---|
| Zen 4 | 64 to 256 bytes, for about one pair of pages in 16 | 13× at 1,024 elements, 5× at 16,384 |
| Kaby Lake, Coffee Lake | 16 to 96 bytes, in a few cheap kernels | 1.5–1.6× |
| Ivy Bridge | 24 bytes | 2.0× |
| Apple M1 | one kernel at one size (Gaussian LogPDF, 16,384 elements) | 1.25× |

Measured in December 2026; the Zen 4 row after the Gaussian densities went to
one pass, the others before. On Zen 4, over 32 page spacings at the worst
distance, Gaussian LogPDF takes 1.5 to 1.7 times its usual time on average.
Cheap kernels such as Laplace and Gaussian LogPDF or Uniform CDF suffer most;
one that costs several nanoseconds per element hides it. Allocators do hand out
such pairs: two `aligned_allocator` vectors often lie a small multiple of 64
bytes apart. Where the time matters, start the output half a page (2,048 bytes)
from the input within the page, for instance by allocating 512 elements more
than needed and choosing the start.

The library does not work around this. Copying each block through the stack
removed the worst cases but slowed ordinary ones
(`docs/bench-evidence/2026-12-28-Z-one-pass/`).

## Error handling

Batch operations throw `std::invalid_argument` when:

- input and output span sizes differ
- the distribution-specific implementation rejects an invalid input shape

Individual out-of-support values are generally represented by distribution semantics:

- PDF/PMF: usually `0.0`
- LogPDF/LogPMF: usually `-inf`
- CDF: clamped to `[0, 1]` as appropriate

NaN propagates through every scalar and batch method of every distribution
(`getQuantile(NaN)` included); ±inf inputs follow the distribution's limits.

Discrete distributions take non-integer x by two rules: the PMF and log-PMF
round to the nearest integer (halves away from zero), while the CDF and
survival floor. So pmf(x) ≠ F(x) − F(x − 1) at non-integer x.

## Parallel batch fitting

All 27 distributions expose:

```cpp
Distribution::parallelBatchFit(datasets, results);
```

where:

- `datasets` is `std::vector<std::vector<double>>`
- `results` is `std::vector<Distribution>`

Example:

```cpp
std::vector<std::vector<double>> datasets = {sample1, sample2, sample3};
std::vector<stats::GaussianDistribution> results;

stats::GaussianDistribution::parallelBatchFit(datasets, results);
```

`parallelBatchFit` is an output-parameter API in v2.x.

## SIMD validation

Use:

```bash
./build/tools/simd_verification
```

This validates SIMD correctness and reports per-operation geometric mean speedups. It is the right tool to verify that SIMD paths are active and correct on a given machine.

## Timing tests

Timing-sensitive tests are labelled separately and should run alone on a quiet machine:

```bash
ctest --test-dir build --output-on-failure -j1 -L timing
```

Correctness suites should exclude timing tests:

```bash
ctest --test-dir build --output-on-failure -LE "timing|benchmark"
```

## Migration from v1.x

Removed v1.x API:

- strategy-specific suffix methods for PDF, LogPDF, and CDF batch operations

v2.x replacement:

```cpp
stats::detail::PerformanceHint hint;
hint.strategy = stats::detail::PerformanceHint::PreferredStrategy::FORCE_PARALLEL;

dist.getProbability(std::span<const double>(values),
                    std::span<double>(results),
                    hint);
```

Removed v1.x vector-returning base API:

- vector-returning batch helpers on `DistributionBase`

v2.x replacement:

```cpp
std::vector<double> y(values.size());
dist.getProbability(std::span<const double>(values),
                    std::span<double>(y));
```

## Practical guidance

- Call `stats::initialize_performance_systems()` for optimal batch performance.
- Use the default hint unless profiling shows a reason to override it.
- Use `MINIMIZE_LATENCY` for batches of one or two elements in latency-sensitive code, if their last bits need not match a longer batch's.
- Use `MAXIMIZE_THROUGHPUT` to take the platform's multi-threaded strategy for large batches.
- Pre-size output vectors and reuse them across calls.
- Profile in Release builds only.
- Re-run `system_inspector --quick` and `simd_verification` when moving between machines.
