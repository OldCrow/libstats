# libstats v1 → v2 Migration Guide

This guide covers every breaking change in v2.0.0 and how to update existing code.
The last two sections list the behaviour changes from v2.4.x to v2.5.0 and the
breaking changes from v2.5 to v3.0.0.

## Namespace

**v1.x:** `libstats::` was the primary namespace.
**v2.0.0:** `stats::` is the primary namespace. `libstats::` is retained as an alias
(`namespace libstats = stats;`) for source compatibility, but all new code should use `stats::`.

```cpp
// v1.x
libstats::GaussianDistribution::create(0.0, 1.0);
libstats::initialize_performance_systems();

// v2.0.0
stats::GaussianDistribution::create(0.0, 1.0);
stats::initialize_performance_systems();
```

The alias means existing code compiles without changes, but the primary namespace in
headers, documentation, and examples is now `stats::`.

---

## Platform baseline

| Requirement | v1.x | v2.0.0 |
|---|---|---|
| macOS minimum | 10.15 Catalina | 13 Ventura |
| AppleClang | 13+ | **15+** (Xcode 15+) |
| GCC | 10+ | **13+** |
| Clang | 14+ | **17+** |
| MSVC | 2019 | **2022 17.8+** (19.38+) |

The alternate Homebrew LLVM compiler path is removed in v2.0.0. Use system AppleClang on macOS.

---

## Analysis utilities extracted to `stats::analysis`

All statistical analysis methods that were static members of distribution classes have
moved to the `stats::analysis` namespace. The v1.x methods are gone; there are no
deprecated wrappers.

### Generic tests (all distributions)

| v1.x call | v2.0.0 call |
|---|---|
| `D::kolmogorovSmirnovTest(data, dist, alpha)` | `stats::analysis::kolmogorovSmirnovTest(data, dist, alpha)` |
| `D::andersonDarlingTest(data, dist, alpha)` | `stats::analysis::andersonDarlingTest(data, dist, alpha)` |
| `D::likelihoodRatioTest(data, r, u, alpha)` | `stats::analysis::likelihoodRatioTest(data, r, u, df, alpha)` — see [LRT df change](#likelihoodratiotest-requires-explicit-df) |
| `D::informationCriteria(data, dist)` | `stats::analysis::informationCriteria(data, dist)` |
| `D::kFoldCrossValidation(data, k, seed)` | `stats::analysis::kFoldCrossValidation<D>(data, k, seed)` |
| `D::leaveOneOutCrossValidation(data)` | `stats::analysis::leaveOneOutCrossValidation<D>(data)` |
| `D::bootstrapParameterConfidenceIntervals(data, level, n, seed)` | `stats::analysis::bootstrapMeanVarianceCI<D>(data, level, n, seed)` |

Include the relevant header:

```cpp
#include "libstats/stats/analysis/goodness_of_fit.h"   // KS, AD, LRT
#include "libstats/stats/analysis/information_criteria.h"
#include "libstats/stats/analysis/cross_validation.h"
#include "libstats/stats/analysis/bootstrap.h"
```

Or the umbrella:

```cpp
#include "libstats/stats/analysis/analysis.h"
```

### Gaussian-specific tests

| v1.x call | v2.0.0 call |
|---|---|
| `GaussianDistribution::shapiroWilkTest(data, alpha)` | `stats::analysis::gaussian::shapiroWilkTest(data, alpha)` |
| `GaussianDistribution::jarqueBeraTest(data, alpha)` | `stats::analysis::gaussian::jarqueBeraTest(data, alpha)` |
| `GaussianDistribution::oneSampleTTest(data, mu0, alpha)` | `stats::analysis::gaussian::oneSampleTTest(data, mu0, alpha)` |
| `GaussianDistribution::twoSampleTTest(d1, d2, eq, alpha)` | `stats::analysis::gaussian::twoSampleTTest(d1, d2, eq, alpha)` |
| `GaussianDistribution::pairedTTest(d1, d2, alpha)` | `stats::analysis::gaussian::pairedTTest(d1, d2, alpha)` |
| `GaussianDistribution::confidenceIntervalMean(data, level, known)` | `stats::analysis::gaussian::confidenceIntervalMean(data, level, known)` |
| `GaussianDistribution::confidenceIntervalVariance(data, level)` | `stats::analysis::gaussian::confidenceIntervalVariance(data, level)` |
| `GaussianDistribution::robustEstimation(data, type, c)` | `stats::analysis::gaussian::robustEstimation(data, type, c)` |
| `GaussianDistribution::bayesianEstimation(data, ...)` | `stats::analysis::gaussian::bayesianEstimation(data, ...)` |

```cpp
#include "libstats/stats/analysis/gaussian_analysis.h"
```

### Poisson, Exponential, Gamma, Binomial

Per-distribution analysis headers follow the same extraction pattern:

```cpp
#include "libstats/stats/analysis/poisson_analysis.h"    // stats::analysis::poisson::*
#include "libstats/stats/analysis/exponential_analysis.h" // stats::analysis::exponential::*
#include "libstats/stats/analysis/gamma_analysis.h"       // stats::analysis::gamma::*
#include "libstats/stats/analysis/binomial_analysis.h"    // stats::analysis::binomial::*
```

---

## `likelihoodRatioTest` requires explicit `df`

The `df` (degrees of freedom) parameter is now required and moves before `alpha`.

```cpp
// v1.x — df was inferred (unreliably) from parameter counts
auto [lr, p, reject] = stats::analysis::likelihoodRatioTest(data, restricted, unrestricted);

// v2.0.0 — df is explicit
// For nested models differing in 1 parameter (e.g. fixed mean vs free mean):
auto [lr, p, reject] = stats::analysis::likelihoodRatioTest(data, restricted, unrestricted, 1);
// For joint test on all k parameters of the same distribution type:
auto [lr, p, reject] = stats::analysis::likelihoodRatioTest(data, restricted, unrestricted, 2);
```

Rule of thumb: `df` = number of parameters constrained under the null hypothesis.

---

## KS and AD tests require continuous distributions

`kolmogorovSmirnovTest` and `andersonDarlingTest` are now constrained to
`stats::concepts::ContinuousDistribution`. Passing a discrete distribution
(Poisson, Binomial, etc.) is a **compile-time error**.

```cpp
// v1.x — compiled, silently gave incorrect p-values for discrete data
stats::analysis::kolmogorovSmirnovTest(poisson_data, poisson_dist);

// v2.0.0 — compile-time error; use the correct test instead
stats::analysis::poisson::chiSquareGoodnessOfFit(poisson_data, poisson_dist, 0.05);
```

---

## Batch API changes

### Span-based batch API (primary)

The span-based batch overload is the primary interface in v2.0.0:

```cpp
// v2.0.0
std::vector<double> xs(1000), ys(1000);
dist.getProbability(std::span<const double>(xs), std::span<double>(ys));
dist.getLogProbability(std::span<const double>(xs), std::span<double>(ys));
dist.getCumulativeProbability(std::span<const double>(xs), std::span<double>(ys));
```

### Strategy-suffix methods removed

All `*WithStrategy` methods, `getBatchProbabilities`, `getBatchLogProbabilities`,
`getBatchCumulativeProbabilities`, and `getBatchQuantiles` are **removed**.

```cpp
// v1.x (removed in v2.0.0)
dist.getProbabilityBatch(xs.data(), ys.data(), n);
dist.getProbabilitiesWithStrategy(xs, ys, SIMD_STRATEGY);

// v2.0.0
dist.getProbability(std::span<const double>(xs), std::span<double>(ys));
// or with an explicit hint:
detail::PerformanceHint hint;
hint.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
dist.getProbability(std::span<const double>(xs), std::span<double>(ys), hint);
```

---

## `Result<T>` API change

`Result<T>` was redesigned from a plain aggregate struct to a discriminated union
(`std::variant<T, ErrorInfo>`). The public **fields** are gone; use the methods below.

| Old (v1.x – v2.0.0-pre) | New (v2.0.0) |
|---|---|
| `result.value` | `*result` or `result.unwrap()` (both lvalue refs) |
| `std::move(result.value)` | `std::move(result).unwrap()` |
| `result.error_code` | `result.errorCode()` |
| `result.message` | `result.message()` |

```cpp
// v2.0.0
auto result = stats::GaussianDistribution::create(0.0, 1.0);
if (result.isOk()) {
    auto& g = *result;           // operator* returns T&
    // or to move out:
    auto g = std::move(result).unwrap();
} else {
    std::cerr << result.message() << "\n";  // note: method call
}
```

`makeError()` no longer constructs the value type on the error path.
`isOk()` and `isError()` are unchanged.

### `VoidResult` success sentinel

v1.x used `Result<bool>` with `ok(true)` as the sentinel for void-returning
operations. v2.0.0 introduces `VoidResult = Result<std::monostate>` to make
the absence of a meaningful value explicit.

```cpp
// v1.x
Result<bool> validateFoo(double x) {
    if (bad) return Result<bool>::makeError(code, msg);
    return Result<bool>::ok(true);
}

// v2.0.0
VoidResult validateFoo(double x) {
    if (bad) return VoidResult::makeError(code, msg);
    return VoidResult::ok({});
}
```

---

## Parameter validators moved to free functions

`validateBetaParameters`, `validateChiSquaredParameters`, `validateStudentTParameters`
(and all other `validate*Parameters` functions) are no longer private static
members of their distribution classes. They are now free functions returning
`VoidResult`, defined in `include/libstats/core/error_handling.h`, `namespace stats`.

```cpp
// v1.x
BetaDistribution::validateBetaParameters(alpha, beta);  // private, class-internal use only

// v2.0.0
#include "libstats/core/error_handling.h"
stats::VoidResult r = stats::validateBetaParameters(alpha, beta);
if (r.isError()) { /* ... */ }
```

If you were relying on these as private implementation details (uncommon —
they weren't part of the public API in v1.x), switch to calling the free
function directly.

---

## Distribution concepts replace `DistributionTraits<D>` SFINAE

v1.x used `DistributionTraits<D>` template specializations (SFINAE) to
constrain generic code to valid distribution types. v2.0.0 replaces this with
C++20 concepts in `stats::concepts` (`include/libstats/core/distribution_concepts.h`):

| Concept | Requirement |
|---|---|
| `AnyDistribution<D>` | Base contract: scalar PDF/CDF/quantile, span-based batch `getProbability`, `getMean`/`getVariance`/`getSkewness`/`getKurtosis`, `sample()`, identity queries, `getEntropy()`, and the `kDistributionType`/`kIsDiscrete` static members |
| `ContinuousDistribution<D>` | `AnyDistribution<D> && !D::kIsDiscrete` |
| `DiscreteDistribution<D>` | `AnyDistribution<D> && D::kIsDiscrete` |
| `FittableDistribution<D>` | `AnyDistribution<D>` + `std::default_initializable<D>` + `fit(const std::vector<double>&)` — required by the bootstrap and cross-validation templates |

Two practical consequences for custom distributions:
- **`getSkewness()`/`getKurtosis()` are now required** by `AnyDistribution`;
  the earlier trait contract did not require them. A custom distribution
  missing either method no longer satisfies the concept.
- Passing a custom distribution to `stats::analysis` templates now produces a
  concept-based compile error (naming the unsatisfied requirement) instead of
  an opaque SFINAE failure, if it doesn't satisfy the relevant concept.

---

## `SIMDPolicy::Level` unified with `SIMDLevel`

v1.x had two parallel enums for the same concept: a standalone `SIMDLevel`
and `SIMDPolicy`'s own nested level enum. v2.0.0 makes `SIMDPolicy::Level` a
type alias for the canonical `SIMDLevel` (`include/libstats/platform/simd_policy.h`):

```cpp
using Level = SIMDLevel;  // was a separate nested enum in v1.x
```

Code that only used `SIMDPolicy::Level::X` values is unaffected; code that
compared or converted between the two former enum types no longer needs to,
since there is only one type now.

---

## `DistributionType` relocated and renamed

v1.x declared the distribution-kind enum as `LibDistributionType` in
`include/core/performance_dispatcher.h`. v2.0.0 extracts it to its own header
as the canonical `detail::DistributionType`:

```cpp
// v1.x
#include "libstats/core/performance_dispatcher.h"
libstats::LibDistributionType t = ...;

// v2.0.0
#include "libstats/core/distribution_type.h"
stats::detail::DistributionType t = ...;
```

See also "Removed symbols" below — `LibDistributionType` itself is gone, not
just relocated; `detail::DistributionType` is a distinct (richer) enum, not
a renamed alias of the old one.

---

## Legacy `validation.h`/`validation.cpp` deleted

v1.x shipped a free-function validation module (`include/core/validation.h`,
`stats::detail` namespace, snake_case names) alongside the distribution-class
static methods covered above — two parallel APIs for the same goodness-of-fit
tests. v2.0.0 deletes this module entirely; both v1.x paths converge on the
single `stats::analysis` API:

```cpp
// v1.x — free-function path (validation.h)
#include "libstats/core/validation.h"
stats::detail::KSTestResult r = stats::detail::kolmogorov_smirnov_test(data, dist);

// v1.x — distribution-class static-method path (see Analysis utilities above)
GaussianDistribution::kolmogorovSmirnovTest(data, dist, alpha);

// v2.0.0 — single path
#include "libstats/stats/analysis/goodness_of_fit.h"
stats::analysis::kolmogorovSmirnovTest(data, dist, alpha);
```

---

## Build system changes

### CMake target name

```cmake
# Install target name — unchanged from v1.5.3 through v2.x
target_link_libraries(your_target PRIVATE libstats::libstats_static)

# Build-tree only (FetchContent / add_subdirectory): the alias libstats::static
# also works, but it is NOT installed — find_package consumers must use
# libstats::libstats_static (see cmake/libstats-config.cmake.in).
```

### Build type `CROSS_PLATFORM` removed

Use `Strict` instead:

```bash
# v1.x
cmake -B build -DCMAKE_BUILD_TYPE=CROSS_PLATFORM

# v2.0.0
cmake -B build -DCMAKE_BUILD_TYPE=Strict
```

### CMake flag removed

`LIBSTATS_HAS_REQUIRES_EXPRESSIONS` is no longer defined. C++20 concepts are
available unconditionally on all v2.x baseline compilers.

### Include paths

Headers are accessed via the `libstats/` prefix in both build and install trees:

```cpp
#include "libstats/libstats.h"                          // full interface
#include "libstats/distributions/gaussian.h"            // single distribution
#include "libstats/stats/analysis/goodness_of_fit.h"   // analysis
```

---

## Removed symbols

| Symbol | Removed in | Replacement |
|---|---|---|
| `LibDistributionType` enum | v2.0.0 | `detail::DistributionType` |
| `MemoryPool`, `SmallVector`, `StackAllocator`, `simd_vector` | v2.0.0 | Standard containers |
| `refineWithCapabilities()` | v2.0.0 | No replacement (had no effect on dispatch) |
| `getKLDivergence()` on `DistributionBase` | v2.0.0 | Compute manually from `getLogProbability` |
| All `*WithStrategy` batch methods | v2.0.0 | `getProbability(span, span, hint)` |
| `getBatchProbabilities` / `getBatchLogProbabilities` / etc. | v2.0.0 | Span-based overloads |
| Alternate LLVM compiler path (macOS) | v2.0.0 | System AppleClang |

---

## v2.4 → v2.5.0: behaviour changes

v2.5.0 has no source API change: code that compiled against v2.4.1 compiles
unchanged. It is not a binary drop-in, and some results change.

### ABI and object layout

- `DistributionBase::getSurvival` is now `virtual`. A class built against an
  earlier v2.x header that derives from `DistributionBase` must be rebuilt.
- Object layouts change (the cache-validity flag type, and private members
  removed and added). Rebuild everything that includes libstats headers.

### Results that change

- **Survival.** All 27 distributions override `getSurvival` with the
  complement formed directly, so upper-tail values that `1 − F` rounded to 0
  are now nonzero. The `1 − F` default remains for user-derived classes.
- **Hazard.** `getHazard` reads f and S from one parameter state. For
  discrete distributions it evaluates both at `floor(x)`, so it is a step
  function.
- **Discrete quantiles** (Poisson, Binomial, NegativeBinomial, Geometric,
  Bernoulli). For p > ½ the count is the smallest k with S(k) ≤ 1 − p
  (for p ≤ ½, the smallest k with F(k) ≥ p, as before), and quantiles are
  non-decreasing across p = ½. Q(1) is the support's upper end:
  Geometric(1).Q(1) was +∞ and is 0; Binomial(10, 0).Q(1) was 10 and is 0.
  Poisson and NegativeBinomial searches are unbounded, and past 2^53 the
  result is the smallest double count that meets the rule
  (Geometric(1e-20).Q(½) = 6.93e19; it was capped at 9.0e15). Discrete's
  quantile is the smallest k whose library CDF reaches p, ties included.
- **Discrete pmf at non-integers.** Every discrete class rounds x to the
  nearest integer (halves away from zero); CDF and survival floor it.
  Poisson returned 0 on (−½, 0), and Discrete returned 0 at every
  non-integer (Discrete(0, 3).pmf(2.4) is now ¼).
- **`getQuantile(NaN)`** returns NaN in all 27 classes; four threw and
  seven returned a finite value.
- **von Mises.** The CDF is exact (quadrature) up to κ = 1e20; up to v2.4.1
  it took a wrapped normal above κ = 1000. `getKurtosis()` returns the
  standardized circular kurtosis (ρ₂ − ρ₁⁴)/(1 − ρ₁)², ρₚ = Iₚ(κ)/I₀(κ)
  (Mardia and Jupp 2000), the circular counterpart of excess kurtosis: 0 for
  the wrapped normal, about 2/κ for large κ. It returned 0 before (#276).
- **Accuracy.** Quantiles, deep tails and large-parameter densities and
  CDFs change in their trailing digits or more where v2.4.1 was wrong
  (Gamma family, Beta, Student-t, FisherF, TruncatedNormal, discrete
  log-pmfs at large counts, the normal quantile in its tails). See
  `CHANGELOG.md` and `docs/ACCURACY_CHARACTERIZATION.md`.
- **Gaussian sampling.** `sample(rng)` no longer returns a thread-local
  Box–Muller spare left by a previous call, so identically seeded
  generators give identical draws. Each call returns the old
  first-of-pair draw.
- **Student-t `fit`** searches ν up to 1e8 and returns exactly 1e8, the
  Gaussian limit, if the likelihood still rises there; it clamped at 1000.
- **Stream output.** `operator<<` writes `max_digits10` digits in all 27
  classes, and `operator>>` reads that output back exactly (Poisson's
  reader failed on its own output; TruncatedNormal's misread a bound).
- **Thread counts.** `SystemCapabilities` reads physical cores from the CPU
  detector instead of assuming logical / 2, so `MAXIMIZE_THROUGHPUT` picks
  `PARALLEL`, not `WORK_STEALING`, on Macs without SMT (M1).

### Parameters now rejected

Constructors, setters, `trySet*`, `create` and `fit` share one validator per
distribution, so all five accept the same range:

- a subnormal scale for Cauchy, Laplace, Logistic and Gumbel;
- Student-t ν < DBL_MIN;
- Gaussian and LogNormal σ outside [√DBL_MIN, 1e10] (Gaussian's `create`
  and `trySet*` accepted σ > 1e10 before; LogNormal had no upper bound);
- for ChiSquared, Erlang, FisherF, InverseGamma, Bernoulli and Geometric,
  any parameter whose derived value their delegate rejects;
- `fit` on degenerate data for Binomial (non-finite, negative or
  out-of-range values) and Gamma (one point, or zero variance) throws.

### Batch and concurrency

- One batch call evaluates on one parameter snapshot under `VECTORIZED`,
  `PARALLEL` and `WORK_STEALING`. `SCALAR` (forced, or AUTO's choice for
  small counts) still calls the locking scalar method per element.
- `WORK_STEALING` still swallows a throwing kernel's exceptions, silently;
  `PARALLEL` rethrows the first. Each `WORK_STEALING` call waits
  on its own latch only.
- AUTO picks a different strategy for some (distribution, operation, size)
  cells: the threshold rows of all four measured tables (`kAvx512`,
  `kAvx2`, `kAvx`, `kNeon`) were re-derived on 2026-10-14/15
  (`include/libstats/core/dispatch_thresholds.h`).
- A forced `PARALLEL` below the fork threshold runs the batch kernel
  instead of a per-element scalar loop (ee11e62), and returns
  `VECTORIZED`'s bits at every size (045acd9).
- Move assignment locks both objects; setters validate under the lock.

### Build

- clang-cl is supported on Windows and takes cl.exe's `/arch:` flags.
- The `run_tests` target is `run_tests_correctness` (the Visual Studio
  generator reserves `RUN_TESTS`).

### Removed internal names

These were in `stats::detail` and had no in-tree caller:
`DispatchUtils::executeWithStrategy`, the generic
`validateParameter`/`validatePositiveParameter`/`validateNonNegativeParameter`
helpers, and `DistributionMeta::is_delegation_wrapper`.

## v2.5 → v3.0.0

### Work-stealing strategy and pool removed

`Strategy::WORK_STEALING`, `stats::WorkStealingPool`,
`stats::GlobalWorkStealingPool` and `libstats/platform/work_stealing_pool.h`
are gone. Since v3.0.0's guided PARALLEL job, a slow or late worker no longer
holds up a batch, which was the pool's purpose.

- A `switch` over `stats::detail::Strategy` has three cases: `SCALAR`,
  `VECTORIZED`, `PARALLEL`. Delete the `WORK_STEALING` case.
- `PerformanceHint::MAXIMIZE_THROUGHPUT` is unchanged and selects
  `PARALLEL`.
- Code that ran its own tasks on `GlobalWorkStealingPool` or a
  `WorkStealingPool` can use `stats::ParallelUtils::getGlobalThreadPool()`
  (`submit` returns a `std::future`), or its own task scheduler. A batch
  call made from inside your own parallel loop neither deadlocks nor
  oversubscribes: when no helper is free, the caller does the work itself.
- Strategy profiles (`strategy_profile`) no longer have a `WORK_STEALING`
  column.

### Atomic getters removed

`getMeanAtomic()`, `getLambdaAtomic()` and the other 37 `get*Atomic()`
getters are gone. No earlier release marked them deprecated. Drop the
suffix: `getMean()` returns the same value and is safe to call from any
thread. It takes a shared lock, about 2 ns more per uncontended call. In a
loop, read the parameter once before the loop.

### Parallel reductions removed

`stats::ParallelUtils::parallelReduce`, `parallelSum`, `parallelMean`,
`parallelVariance` and `parallelStatOperation`, and
`stats::arch::safe_reduce`, are gone. No earlier release marked them
deprecated.

- Use `std::reduce`, `std::transform_reduce` or `std::accumulate`, or sum
  each slice inside `stats::ParallelUtils::parallelForSlices` and combine
  the slice sums yourself.
- **Check old results if you passed `parallelReduce` a start value other
  than the operation's identity** (0 for a sum, 1 for a product). It applied
  that value once per chunk and once more at the end: summing 1,000 ones
  from 10 gave 1,510 on one machine, not 1,010.
- `stats::arch::get_adaptive_grain_size` is gone too. Pass 0 as the grain
  size of `parallelFor` for the default, or read it from
  `stats::arch::get_default_grain_size()`.
- `parallelFor`, `parallelForSlices` and `parallelTransform` stay.

### `safe_*` algorithm wrappers removed

`stats::arch::safe_fill`, `safe_transform`, `safe_for_each`, `safe_sort`,
`safe_partial_sort`, `safe_inclusive_scan`, `safe_exclusive_scan`,
`safe_find`, `safe_find_if`, `safe_count` and `safe_count_if` are gone, with
`has_execution_policies()`, `execution_support_string()` and the
`LIBSTATS_PAR`, `LIBSTATS_PAR_UNSEQ`, `LIBSTATS_SEQ` and `LIBSTATS_HAS_*`
macros of the backends they chose from. So is `platform/parallel_execution.h`,
with `get_optimal_thread_count`, `should_use_parallel` and
`should_use_distribution_parallel`; libstats chooses its own thread use. No
earlier release marked any of them deprecated.

- Use the standard algorithm of the same name, with a `std::execution` policy
  if your standard library runs it in parallel, or
  `stats::ParallelUtils::parallelFor` for a loop on the library's pool.
- libstats no longer looks for or links TBB or OpenMP. If your code relied on
  libstats to bring in TBB, link it yourself.
- The CMake options `LIBSTATS_FORCE_TBB` and
  `LIBSTATS_PREFER_PLATFORM_THREADING` are gone; CMake warns that they are
  unused if you still pass them.

### Unused helpers removed

These helpers in `stats::detail` are gone. libstats did not use them, and no
earlier release marked them deprecated.

| Removed | Use |
|---|---|
| `chi_squared_cdf(x, k)`, `gamma_cdf(x, shape, scale)` | `getCumulativeProbability` of `ChiSquaredDistribution(k)` or `GammaDistribution(shape, 1 / scale)` |
| `log1pexp(x)` | `x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x))` |
| `logexpm1(x)` | `x > 37 ? x : std::log(std::expm1(x))` |
| `check_bounds`, `check_matrix_bounds`, `safe_matrix_index`, `safe_pointer_offset`, `LIBSTATS_ASSERT_BOUNDS`, `LIBSTATS_ASSERT_MATRIX_BOUNDS` | the container's `at()`, or your own check |
| `check_probability`, `check_log_probability`, `check_vector_finite`, `is_safe_float`, `is_probability_distribution`, `safe_divide`, `safe_array_size`, `verify_simd_alignment`, `LIBSTATS_ASSERT_ALIGNMENT` | your own check |
| `normalize_probabilities`, `recover_from_underflow`, `handle_nan_values`, `RecoveryStrategy`, `log_weighted_average` | your own code; **check old results**, see below |
| `ConvergenceDetector` | your own test; **check old results**, see below |
| `brent_root`, `newton_raphson`, `golden_section_search`, `adaptive_simpson`, `gauss_legendre` | a numerical library; these had no definition, so no call compiled |
| `stats::MathFunction` | `std::is_invocable_r_v<double, F, double>` |

- `ConvergenceDetector::add_value` returned true for NaN and for repeated
  infinities, so a diverged iteration read as converged.
- `normalize_probabilities` returned zeros when the sum overflowed, and equal
  shares when it was below 1e-30.
- `log_weighted_average` returned 0 when every weight was zero.

### `fit` throws where the data gives no estimate

`fit` accepts any data for which its estimate is defined and throws
`std::invalid_argument` for the rest. It no longer returns a parameter the data
did not give.

| Class | v2 | v3 |
|---|---|---|
| Exponential, Rayleigh | reject 0 | accept 0, unless every value is 0 |
| Poisson | needs five values | needs one |
| Gaussian | rejects a standard deviation of 1e-12 or less | rejects only equal values |
| LogNormal | equal values: `sigma` = 1e-6 | throws |
| Pareto | equal values: `alpha` = 1 | throws |
| Beta | equal values: `alpha` and `beta` where the iteration stopped | throws |
| Cauchy | equal values: `gamma` = 1e-12 or 1 | throws if one value is half the sample or more |
| Von Mises | equal values: `kappa` = 1e6 or more | throws |
| Erlang | equal values: `k` = 1 | throws |
| Gamma, Gumbel | equal values: throw, or return rounding noise, by the value | always throw |
| NegativeBinomial | variance no larger than the mean: `r` where the search stopped | `r` = 1e6 · max(1, mean), close to Poisson |

`parallelBatchFit` reports such a dataset as a `std::runtime_error`, as it does
any other failed fit. It throws after it has tried every dataset, so the other
results hold their fits; a failed one is unchanged. The message gives the number
of failures and the index of the first.
Rayleigh's failure to give an estimate was a `std::runtime_error` and is now a
`std::invalid_argument`.

### `FDistribution::fit` maximises the likelihood

It matched the sample's mean and variance before, so every fitted `d1` and `d2`
changes. Data for which one of them has no finite estimate, common below 100
values, gives 1e6 for it. Values all equal to 1 throw.

### `ChiSquaredDistribution::fit` maximises the likelihood

It returned the sample mean before, so every fitted `k` changes.

### `operator==` is exact

Two distributions are equal when their parameters are. `==` allowed an absolute
difference of 1e-8 (1e-15 in some classes), which made every pair of small
parameters equal. Copies and distributions built from the same values compare
equal as before. Where parameters come from two computations, use
`isApproximatelyEqual`, whose tolerance is relative (default 1e-10):

```cpp
// before
if (fitted == expected) { ... }

// after
if (fitted.isApproximatelyEqual(expected, 1e-9)) { ... }
```

`isApproximatelyEqual` itself compared mean, variance and support within an
absolute tolerance. It now compares the parameters, so check any tolerance you
pass to it.

### Infinite moments are infinite

`getMean`, `getVariance`, `getSkewness` and `getKurtosis` return `+inf` where
the moment diverges and `NaN` only where it has no value. Skewness and kurtosis
have none where the variance is infinite. These returned `NaN` before:

| Class | Now `+inf` |
|---|---|
| `InverseGammaDistribution` | mean at `alpha <= 1`, variance at `<= 2`, skewness at `2 < alpha <= 3`, kurtosis at `2 < alpha <= 4` |
| `FDistribution` | mean at `d2 <= 2`, variance at `<= 4`, skewness at `4 < d2 <= 6`, kurtosis at `4 < d2 <= 8` |
| `StudentTDistribution` | kurtosis at `2 < nu <= 4` |

`ParetoDistribution`'s skewness and kurtosis at `alpha <= 2` change the other way,
from `+inf` to `NaN`.

Replace a `std::isnan` test on these with `!std::isfinite`. `NaN` remains for
every Cauchy moment and for Student-t's mean and
variance at `nu <= 1`, kurtosis at `nu <= 2`, and skewness at `nu <= 3`.

### One text format

`toString()` and `operator<<` write `<Class>(key=value, key=value)` in every
class: ASCII, a comma and a blank between fields, and a `.` as the decimal
point whatever the locale. What changes from v2:

- `Poisson(λ=3.5)` is now `PoissonDistribution(lambda=3.5)`.
- `DiscreteUniform(a=1, b=6)` is now `DiscreteDistribution(a=1, b=6)`.
- These had no blank after the comma: Binomial, Cauchy, Erlang, F, Gumbel,
  InverseGamma, Laplace, Logistic, LogNormal, NegativeBinomial, Pareto,
  Von Mises and Weibull.

`operator>>` still reads the v2 text. It now stops after the `)` in every
class; Gaussian, Uniform, Discrete, Beta and TruncatedNormal used to discard
the rest of the line. A count that is not a whole number sets `failbit`:
Binomial used to truncate `n`.

### `PerformanceHint` and `DistributionType` leave `detail`

Write `stats::PerformanceHint` and `stats::DistributionType`. The
`stats::detail` names are aliases of the same types, so existing code compiles.

`PerformanceHint::thread_count` is gone; it never had an effect. Where you
wrote `{strategy, std::nullopt}`, write `{strategy}`.

### Headers no longer bring in OS and threading headers

`libstats.h` without `LIBSTATS_FULL_INTERFACE` and `platform/simd.h` stopped
including `<windows.h>`,
`<sys/sysctl.h>`, `<thread>`, `<mutex>` and others. If a file of yours no
longer compiles, include the header it uses. `common/platform_common.h` and
the unused `common/libstats_{container,string,vector}_common.h` are gone.

`LIBSTATS_HAS_AVX` and its siblings now state what the libstats build contains,
not what your compiler flags allow. To guard your own intrinsics, test
`__AVX__` or the like.

### Windows builds are portable by default

`LIBSTATS_PORTABLE` is now ON: only the SIMD kernels are compiled above the
x86-64 baseline, and the library picks them at run time. A binary built on one
machine therefore runs on any x86-64 CPU. In v2.5 a default build carried a
global `/arch:` flag and faulted on a CPU below the build machine's tier.

- An existing build tree keeps OFF in its cache. Delete the tree, or configure
  it once with `-DLIBSTATS_PORTABLE=ON`.
- `-DLIBSTATS_PORTABLE=OFF` restores the v2.5 build.
- If you already passed `-DLIBSTATS_PORTABLE=ON`, for wheels say, nothing changes.
- Linux and macOS builds are not affected.

### Supported floors raised

v3.0.0 states two floors per item (`docs/BUILD_SYSTEM_GUIDE.md`,
"Baseline"). The supported floor is what CI builds at and what issues are
taken against; the enforced floor is where configure stops.

| Item | v2.5 | v3.0.0 supported | v3.0.0 enforced |
|---|---|---|---|
| macOS | 13 | 15 | 13 (deployment target) |
| AppleClang | 15 | 16 (Xcode 16) | 15 |
| MSVC | 19.38 | 19.44 (VS 2022 17.14) | 19.38 |
| Python (scripts) | unstated | 3.11 | none |

A build between the two floors configures with a CMake warning and is
unsupported: it works today, but an issue that reproduces only there may be
closed. To build without the warning, move to the supported floor.
