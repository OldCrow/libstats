# Changelog

All notable changes to libstats will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.0.0] - Unreleased

corvus adoption (milestone #6; was v2.5.0's scope until the renumbering of
2026-10-04). corvus becomes the special-function engine: every local
special-function core is retired, and the installed package depends on
corvus. The major bump is the new dependency
(`find_dependency(corvus 1.3.0 CONFIG)` under `SameMajorVersion`) and the
removal of the work-stealing strategy and pool (Breaking, below); the rest of
the API is additive over v2.5.0.

The branch was rebuilt on the v2.5.0 release on 2026-10-24: v2.5.0's
correctness fixes, concurrency fixes and re-derived dispatch tables are all
kept; where the two sides had rewritten the same path, v2.5.0's code stands
and only its special-function calls were re-pointed at corvus.

### Breaking
- `Strategy::WORK_STEALING`, `WorkStealingPool`, `GlobalWorkStealingPool` and
  the header `libstats/platform/work_stealing_pool.h` are removed. No hint
  had reached the strategy since AUTO stopped selecting it, and PARALLEL's
  guided job now does the load balancing it was for. `MAXIMIZE_THROUGHPUT`
  selects PARALLEL, as before. `DispatchUtils::autoDispatch` takes three
  callables (scalar, batch, parallel), not four. Code that named the pool
  or the strategy no longer compiles; see `MIGRATION_GUIDE.md`.
- The 39 `get*Atomic()` getters are removed from 23 distributions, with the
  parameter copies only they read (#220). Call the getter without the
  suffix.
- `ParallelUtils::parallelReduce`, `parallelSum`, `parallelMean`,
  `parallelVariance` and `parallelStatOperation`, `arch::safe_reduce`
  and `arch::get_adaptive_grain_size` are removed (#284). No library code
  calls them, and `parallelReduce`
  added `init` once per chunk, so a reduction from a non-zero start gave a
  wrong total. See `MIGRATION_GUIDE.md`.
- `fit` accepts any data for which its estimate is defined and throws
  `std::invalid_argument` for the rest (#220). Exponential and Rayleigh accept
  0, Poisson one value, and Gaussian any spread above 0. Beta, Cauchy, Erlang,
  Gamma, Gumbel, LogNormal, Pareto and Von Mises throw on equal values, where
  they could return a made-up parameter. NegativeBinomial returns
  `r = 1e6 * max(1, mean)` for counts with no more variance than their mean,
  where `r` depended on the sample size.
  Cauchy's fit no longer stops at `gamma` = 1e-12 and works at every scale of
  the data; its results change in their last digits. See `MIGRATION_GUIDE.md`.
- `operator==` and `!=` of the distributions compare the parameters exactly. They
  allowed an absolute difference of 1e-8 or 1e-15, depending on the class, so
  `ExponentialDistribution(1e-9)` equalled `ExponentialDistribution(5e-9)`. Code
  that compares parameters computed in two ways must allow for rounding itself;
  see `MIGRATION_GUIDE.md`.
- `isApproximatelyEqual` compares the parameters, with a relative tolerance;
  locations and bounds are measured by the distribution's scale. It compared
  mean, variance and support within an absolute tolerance, so a Cauchy differed
  from itself and `StudentTDistribution(1.2)` equalled `StudentTDistribution(1.9)`.
- `parallelBatchFit` tries every dataset before it throws, and its message gives
  the number that failed and the index of the first (#220). It left the rest of
  the failing chunk unfitted and named only the chunk.
- A moment that diverges is `+inf`; `NaN` means it has no value, as skewness and
  kurtosis have none where the variance is infinite (#220).
  `InverseGammaDistribution` and `FDistribution` returned `NaN` for every
  divergent moment, `StudentTDistribution` for the kurtosis at `2 < nu <= 4`,
  and `ParetoDistribution` `+inf` for all of them. Code that tested these with
  `std::isnan` must test `std::isfinite`; see `MIGRATION_GUIDE.md`.
- One text format for `toString()` and `operator<<`:
  `<Class>(key=value, key=value)`, ASCII and independent of the locale (#220).
  `Poisson(λ=3.5)` becomes `PoissonDistribution(lambda=3.5)`,
  `DiscreteUniform(...)` becomes `DiscreteDistribution(...)`, and 13 classes
  gain a blank after the comma. `operator>>` reads the v2 text too, and stops
  after the `)`; five classes discarded the rest of the line. See
  `MIGRATION_GUIDE.md`.
- `PerformanceHint::thread_count` is removed: it never had an effect (#220).
  `{strategy, std::nullopt}` becomes `{strategy}`.
- The `stats::arch::safe_*` algorithm wrappers are removed, with every backend
  behind them: `std::execution`, Grand Central Dispatch, the Windows thread
  pool, OpenMP and pthreads (#319). No library code called them. libstats no
  longer detects or links TBB or OpenMP, and the CMake options
  `LIBSTATS_FORCE_TBB` and `LIBSTATS_PREFER_PLATFORM_THREADING` are gone.
  `platform/parallel_execution.h` goes with them, and so do its unused
  `get_optimal_thread_count`, `should_use_parallel` and
  `should_use_distribution_parallel`. See `MIGRATION_GUIDE.md`.
- Removed installed headers that hold no libstats API: `common/platform_common.h`,
  `common/libstats_container_common.h`, `common/libstats_string_common.h` and
  `common/libstats_vector_common.h`, with `stats::platform_utils` (#343).
  `platform/simd.h` and `libstats.h` in its default mode no longer bring in OS
  or threading headers (`<windows.h>` among them): include what your own code
  uses.
- Supported floors raised, with a separate enforced floor
  (`docs/BUILD_SYSTEM_GUIDE.md`, "Baseline"): macOS 15 (the releases Apple
  patches; 13 before), AppleClang 16 / Xcode 16 (15), MSVC 19.44 / Visual
  Studio 2022 17.14 (19.38), Python 3.11 for the repository scripts (none
  stated). Builds down to AppleClang 15, MSVC 19.38 and a macOS 13 target
  still configure, with a warning; below them configure stops, as before.
  GCC 13, Clang 17 and CMake 3.25 are unchanged.

### Changed
- `FDistribution::fit` is a maximum-likelihood fit (#220). It matched the mean
  and variance, which works only for `d2` above 4, and returned the end of a
  range for other data: `d1` = 0.001 for a sample of F(2, 2). See
  `MIGRATION_GUIDE.md`.
- `PerformanceHint` and `DistributionType` are now `stats::PerformanceHint` and
  `stats::DistributionType`; the `stats::detail` names remain as aliases
  (#220).
- Documented: `sample(rng, n)` need not equal n calls of `sample(rng)` from the
  same generator state. It never did in nine classes (#220).
- `GaussianDistribution::fit` uses one algorithm at every size: two passes over
  fixed blocks, on the calling thread. The same data gives the same bits on
  every platform, build and thread count (#283), and the result is more
  accurate: in test samples near 10^6 the standard deviation was up to 3.5e5 ulp
  off and is now within 1. `LogNormalDistribution::fit` is now the same fit of the
  logarithms. Fitted parameters change in their low-order digits.
- Floating-point contraction is off for all of libstats (it was off in three
  files). Results no longer depend on whether the compiler fused `a*b + c`,
  so many change in their last bits; ill-conditioned densities, where the
  last bits are amplified, move by more, in both directions. On the same
  Zen 4 machine a `LIBSTATS_PORTABLE` build now returns the same values as a
  native one, except Gaussian `fit` (#283) and the sign of a returned NaN.
- Windows: `LIBSTATS_PORTABLE` is ON by default. Only the SIMD kernels are
  compiled above the x86-64 baseline, so a binary runs on any x86-64 CPU; a
  default build used to fault on a CPU below the build machine's tier. An
  existing build tree keeps its cached value: delete it, or pass
  `-DLIBSTATS_PORTABLE=ON`. `-DLIBSTATS_PORTABLE=OFF` restores the old build.
- CI: pull requests into `dev/**` branches run the full workflow; new floor
  legs (`macos-15` with Xcode 16.0, MSVC on `windows-2022`) each assert the
  compiler they are named for; the scripts compile and self-test under
  Python 3.11. The "Code Quality Checks" job is removed: clang-tidy and
  cppcheck ran report-only and could never fail; an enforced cppcheck is
  #349. The MSVC developer-environment action runs on the clang-cl leg only.
- The global pool's worker threads are named `libstats-w0`, `libstats-w1`,
  ... for debuggers, profilers and traces (Windows, Linux, macOS).
- Every `detail::` special function — erf/erfc/erf_inv, lgamma/lbeta,
  digamma/trigamma, gamma_p/gamma_q, beta_i (all three forms),
  inverse_beta_i, `gamma_p_inv` and the Bessel I₀/I₁ helpers — is a corvus
  call. `gamma_p_inv` moved at the v1.2.0 pin: v2.5.0's log-x Newton solver
  (#160) and its closure are gone, and with them the Wilson-Hilferty
  shortcut for shape ≥ 1e16 (#226), which returned the shape itself at 1e32
  where the p = 0.1 and 0.9 quantiles lie 0.711 ulp away; corvus rounds
  them correctly and `GammaQuantileAccuracy.LargeShape` now expects that.
  A single value goes through corvus's scalar forms, which v1.3.0 has for
  every function, not a length-1 span; the bits are the same (#339). The pre-adoption edge contracts (NaN in, NaN out; out-of-domain
  reads 0 or 1 as before; the I_½(a, a) = ½ tie) are kept as guards around
  the call. `beta_i_pair(x, 1 − x, …)` takes whichever side is small, as
  `beta_p(a, b, x)` or `beta_q(b, a, 1 − x)`.
- The `vector_*` adapters hand corvus whole spans, filling constant
  arguments per 256-lane block. Beta and Poisson CDF batch paths run on
  them; Gamma and Student-t keep v2.5.0's per-element loops (the rate-product
  correction, #216, and the deep-tail kernel, #159, live there) on the
  corvus-backed scalars.
- The probit (`inverse_normal_cdf`, `inv_survival_normal`) is
  −√2·erfc⁻¹(2p) on the small side; the A&S-seeded Newton solver of v2.5.0
  remains only for subnormal targets (`inv_survival_normal_log`, #225).
- `lgamma` no longer needs the `lgamma_r` detour (#173): corvus writes no
  `signgam`.
- `vector_erf` is corvus on x86 (1.3× AVX2 to 2.7× AVX-512 faster than the
  retired kernels). `vector_exp/log/cos/sin/pow` stay libstats' own tier
  kernels: routing them through corvus was tried on the adoption branch and
  reverted for throughput (2026-10-03).
- `install` is supported only with a system corvus
  (`cmake/FindOrFetchCorvus.cmake`); the package config carries
  `find_dependency(corvus)`. A fetched corvus (and the Highway it fetches)
  compiles as Release with no gcov or sanitizer instrumentation whatever
  libstats' own configuration: it is a dependency, not the code under test,
  and Highway kernels at -O0 made the coverage leg time out.
- Windows: clang-cl presets (`windows-clang-cl`, `-strict`), the Strict
  build type under clang-cl, and a CI leg through the preset; a configure
  warning when a fetched corvus was compiled by cl.exe.

### Added
- `detail::erfc_inv`, `gamma_q_inv`, `beta_q_inv`, `log_bessel_i0_scaled`
  as a corvus call, and a span-first-argument `vector_gamma_q` for Poisson.
- `cmake/FindOrFetchCorvus.cmake` (find_package first with a 1.3.0
  floor, FetchContent pinned to v1.3.0); the `corvus-pin-currency` CI canary;
  the CI install-contract leg installs Highway and corvus into its prefix;
  the sanitizer leg compiles corvus and Highway under ASan/UBSan.
- `tools/bench/`: `elementary_bench`, `distributions_bench`,
  `corvus_scaling_bench` and the Zen 4 / Kaby Lake comparatives under
  `docs/bench-evidence/`.

### Removed
- The per-distribution crossover tables, `PerformanceDispatcher::selectStrategy`
  and `detail::getParallelThreshold` with its relatives. AUTO goes parallel when
  batch size × cost per element reaches one figure of work per SIMD tier
  (`PerformanceDispatcher::selectByWork`; #307, #353), and never picks SCALAR.
  The tool `threshold_validator`, which compared a capture with the tables, goes
  with them.
- Tools `toctou_validator`, `parallel_correctness_verification` and
  `quantile_accuracy`. The test suite caught each of four planted defects of the
  kinds they look for; the tools missed three (`test_concurrency_stress`,
  `test_distribution_identities` and the per-distribution tests cover them).
- Helpers in `stats::detail` that nothing in libstats called. Five had no
  definition, so a call did not compile: `brent_root`, `newton_raphson`,
  `golden_section_search`, `adaptive_simpson`, `gauss_legendre`. Six gave wrong
  results in some cases: `ConvergenceDetector` (NaN read as converged),
  `normalize_probabilities`, `recover_from_underflow`, `log_weighted_average`,
  `safe_divide` and `gamma_cdf`. The rest: `chi_squared_cdf`, `log1pexp`,
  `logexpm1`, `is_safe_float`, `handle_nan_values`, `RecoveryStrategy`,
  `is_probability_distribution`, `check_bounds`, `check_matrix_bounds`,
  `check_probability`, `check_log_probability`, `check_vector_finite`,
  `safe_matrix_index`, `safe_pointer_offset`, `safe_array_size`,
  `verify_simd_alignment`; the macros `LIBSTATS_ASSERT_BOUNDS`,
  `LIBSTATS_ASSERT_MATRIX_BOUNDS` and `LIBSTATS_ASSERT_ALIGNMENT`; the concept
  `stats::MathFunction`. The migration guide names replacements.
- The local special-function cores (series, continued fractions, Temme
  tails, the logit-Newton beta inverse; the gamma inverse's closure stays
  until the pin bump), the Bessel tiers (`std::cyl_bessel_i` / A&S) with
  `LIBSTATS_HAS_CXX17_BESSEL` and the generated `libstats_config.h` (#97),
  the x86 erf kernels in the SIMD TUs. `test_bessel_tier` → `test_bessel`.

### Fixed
- Quantiles far in a power-law tail keep their digits: Student-t, F, InverseGamma,
  Weibull and Pareto were 100 to 700 eps off at small shapes (#334). A Weibull
  quantile no longer reads 0 when its power underflows and its scale does not.
- The TruncatedNormal density and its moments keep their digits on a window that is
  narrow beside its distance from the mean: 1,600 eps off for the density, 3,200 for
  the variance (#318). The median of a symmetric window is exactly the mean (#277).
- A von Mises quantile at p near 0 or 1 stays at its own end of the circle for every
  mu. `mu - pi` could round onto the other end, where the CDF reads 1 (#215).
- A moved-from Bernoulli, Geometric, ChiSquared or Erlang is its default distribution
  throughout. Its moments and probabilities were those of another one (#269).
- The AVX-512 kernels run only where the CPU also reports AVX2 and FMA. The
  compiler may use both there, and cl.exe did, so a virtual machine that offers
  AVX-512 and hides either could stop on an illegal instruction. No such machine
  was reported.
- `ValidationResult::getWorstPValue` returns NaN when either p-value is NaN. It
  ignored a NaN Anderson-Darling p-value.
- `UniformDistribution::uniformityTest` returns a p-value. It returned
  2 min(T, 2 - T) of its statistic T, as large as 2, and did not reject any of 8,000
  samples, uniform or not. It now needs 3 observations and returns NaN for data
  with a NaN.
- `ChiSquaredDistribution::fit` is the maximum-likelihood fit it was documented as.
  It returned the sample mean, whose variance is 1.4 times larger at k = 3 and 6.9
  times at k = 0.3. Every fitted k changes.
- The Weibull density, CDF and survival function and the Pareto density keep their
  digits at a large shape. They subtracted two logarithms: 2.5e-10 relative error for
  Weibull at shape and scale 1e5, and 6e-11 for Pareto.
- The fits of Logistic, Erlang and Gumbel no longer depend on the units of the data.
  For values near 1e-180 or 1e180 the squares left double's range: Logistic and
  Erlang returned wrong parameters, Gumbel threw. Rayleigh fits data below 1e-30,
  which it refused. Erlang's shape comes from the deviations from the mean, which
  keeps its digits at large shapes.
- Beta, F and negative binomial samples have the right spread at every shape. At
  shapes of 1e16 the variance was up to 18% too large with Microsoft's standard
  library, and 2.6 times too large at 1e17. Streams change from shape 2^30,
  the Gamma's too.
- The skewness and kurtosis of Binomial, Bernoulli and NegativeBinomial are no longer
  0 where the variance is below 1e-30, nor is F's skewness where d1 squared
  overflows. Pareto's mean and variance are finite wherever they should be.
- Student-t samples follow the CDF below nu = 1. The chi-squared variate
  underflowed, so at nu = 0.01 2.4% of the samples were infinite where 0.08% is
  right. Samples drawn below nu = 1 change; the others do not.
- `DiscreteDistribution::chiSquaredGoodnessOfFitTest` and `discreteUniformityTest`
  count every observation. They dropped NaN and values outside the range, so a
  sample with half its values impossible gave p = 1. Such a value now gives an
  infinite statistic and p = 0, a NaN gives NaN, and values are rounded to
  integers.
- Beta's mean, variance, skewness, kurtosis, mode and entropy are right at every
  shape (#369). Their products overflowed or underflowed: the variance was 0 or
  NaN from shapes of about 1e103, and the mean of Beta(1e308, 1e308) was 0.
- The truncated normal's variance, skewness and kurtosis are right on windows
  narrower than 1e-154 sigma (#273); the variance was 0.
- The hypothesis tests reject true hypotheses at the stated level, and their
  p-values change. `shapiroWilkTest` uses Royston's weights and p-value, as R and
  SciPy do: it rejected less than 0.1% of normal samples at the 5% level, and 10%
  of exponential samples of size 20 where it now rejects 84%.
  `excessZerosTest` allows for the estimated rate and is one-sided; it rejected
  0.25% at rate 1 and called too few zeros an excess.
  `andersonDarlingTest`, `kolmogorovSmirnovTest` and the two p-values of
  `validate` compute the tail instead of a one-term formula, which was off by a
  factor of 2 to 10 away from p = 0.05 for Anderson-Darling.
- `chiSquaredGoodnessOfFit`, `frequencyTest` and `poisson::chiSquareGoodnessOfFit`
  take their cells from the distribution, over its whole support. They left out
  the values beyond the smallest and largest observation, so a die that never
  showed a 1 or a 6 in 30 rolls passed (p = 0.16, now 0.0095), and a small last
  cell rejected up to 12% of true hypotheses. An impossible observation gives
  p = 0. `poisson::chiSquareGoodnessOfFit` takes the number of estimated
  parameters as an optional last argument; the default stays 1.
- Analysis functions no longer depend on the units or a common offset of the data:
  `robustEstimation` (also where half the values are equal, which gave NaN),
  `jarqueBeraTest`, Welch's `twoSampleTTest`, `sample_moments`,
  `confidenceIntervalMean` with known variance, `bayesianEstimation` and
  `normalApproximationTest`. `twoProportionZTest` accepts counts whose sum exceeds
  `int`, and `rateStabilityTest` calls a constant count stable.
- `shapiroWilkTest`, `runsTest`, `robustEstimation`, `frequencyTest` and
  `chiSquaredGoodnessOfFit` return NaN for data with a NaN, and Shapiro-Wilk also
  for constant data. They gave a normal-looking result.
- `LogSpaceOps::logSumExp` returns NaN when either value is NaN, as
  `logSumExpArray` does; it dropped the NaN. `logMatrixVectorMultiply` and its
  transposed form follow, also for a product of log-zero and `+inf`.
  `logSumExp(+inf, +inf)` is `+inf`; it was NaN.
- `LogSpaceOps::safeLog` and `precomputeLogMatrix` return NaN for a NaN
  probability; they returned log-zero. Zero and negative values still give
  log-zero.
- `VectorOps::double_vector_width` returns the doubles in a SIMD register. It
  returned a tuning constant: 48 on Apple Silicon (NEON holds 2) and 4 on
  AVX-512 CPUs (8). `VectorOps::min_simd_size` and
  `detail::vectorized_math_threshold` return the size from which the library
  uses SIMD; on Apple Silicon they returned 48, not 4. No result changes.
- `detail::safe_log`, `safe_exp`, `safe_sqrt`, `clamp_probability`,
  `clamp_log_probability` and their `vector_` forms return NaN for NaN; they
  returned the value they clamp to. `LogSpaceOps::isLogZero(NaN)` is false.
  `detail::log_sum_exp` of a span returns NaN when any value is NaN; it
  skipped the NaN or returned a wrong finite number. `detail::clamp_safe`
  returns NaN for NaN too; it returned its default.
- `detail::log_sum_exp(x, x)` of two equal infinities is that infinity; it was
  NaN.
- `stats::analysis::kolmogorovSmirnovTest`, `andersonDarlingTest` and
  `validate` return NaN for the statistic and the p-value when the data or the
  CDF is NaN. All-NaN data gave a Kolmogorov-Smirnov statistic of 0 and p = 1,
  a perfect fit.
- `getEntropy()` of the negative binomial, and of the binomial above n = 1000,
  was the normal approximation: 0.94 off for Binomial(1001, 1e-5), and negative
  there. Both are now good to about 1e-12 relative. The geometric's lost digits
  for small p, and 1 nat below p = 1e-16. The Poisson's, 1e-4 off at lambda = 20
  and less above, is good to about 1e-13 everywhere.
- `andersonDarlingTest` uses the survival function in the upper tail. One
  observation more than about 8.3 standard deviations above a Gaussian made the
  statistic infinite and the p-value 0; the statistic is 1.79 for such a sample
  of 20. Data with the outlier below were right.
- Values formed from nearly equal terms keep their digits at every parameter:
  the Weibull variance, skewness and kurtosis (the kurtosis was 20% off at shape
  1e4, the variance negative at 1e13); the LogNormal skewness and kurtosis
  (100% and 11% off at sigma 1e-8); the Beta, F, Student-t and inverse gamma
  entropies (up to 5e-2 off at 1e13).
- `fit()` of the Gamma, inverse gamma, Beta, negative binomial and von Mises
  converges on the relative step. At large shapes it stopped early or solved a
  rounded equation: 98% off for a negative binomial with r near 5e8, 3e-4 for
  a Gamma shape of 1e11. At ordinary shapes estimates move by about 1e-7 or less.
- `FDistribution::fit` finds the maximum where the likelihood is nearly flat, with
  one of the parameters in the hundreds or above. It stopped short there: 1e-6
  off, and far from the limit of 1e6 when it should have reached it.
- `likelihoodRatioTest` and `chiSquaredGoodnessOfFit` compute the p-value from
  the upper tail. They returned 1 - F, which is 0 for any p below about 1e-16
  and had lost digits above it.
- `robustEstimation("hampel")` gave half the weight to residuals between two and
  three times the tuning constant, so the weight jumped from 1/2 to 1/4. It now
  falls from 1/2 to 0 as Hampel's function does; estimates change for data with
  residuals there.
- The Cauchy CDF and survival function return the subnormal tail where
  `(x - x0) / gamma` overflows; they returned 0.
- `BinomialDistribution::getMedian` and `NegativeBinomialDistribution::getMedian`
  return the median; they inherited a `NaN` (#220).
- `FDistribution`'s variance, skewness and kurtosis and
  `InverseGammaDistribution`'s variance no longer overflow in an intermediate
  product: F(5, 1e160) returned `NaN` for a variance of 0.4. Nor does
  `ParetoDistribution`'s kurtosis, `NaN` from `alpha` near 1e103.
- A task submission that fails part way (out of memory) no longer leaves queued
  tasks that use the caller's data: `ParallelUtils::parallelFor` waits for them
  before it throws, and `parallelBatchFit` waits and then fits only the
  datasets no task has. It used to fit every dataset again beside the running
  tasks, a data race (#181).
- CPU features are detected once. A thread that arrived just after the first
  detection could repeat it and leak the first result.
- A Cauchy or InverseGamma batch of more than 1,048,576 elements no longer
  leaves its scratch buffer, as large as the batch, with the thread.
- `platform/simd.h` takes the SIMD tiers from the build of libstats, not from
  the flags of the file that includes it. A consumer compiled for another tier
  than the library saw another `SIMD_ALIGNMENT` and vector width, a violation
  of the one-definition rule.
- Poisson batch CDF floored its count like the scalar path only in the
  scalar strategy; the corvus block path rounded it (DH3 P1).
- Batch kernels no longer allocate a temporary on every call. Beta, Cauchy,
  Gamma, Gumbel, InverseGamma, Laplace, Logistic, LogNormal, Rayleigh and
  Weibull, and `LogSpaceOps::logSumExpArray`, now work in the output span,
  in stack chunks, or (Cauchy and InverseGamma, which hand the whole span to
  another distribution) in a per-thread buffer the thread keeps and reuses.
  The allocation cost on every platform, and on Windows it was bimodal by
  process: on a Zen 4 machine Laplace LogPDF ran about 6× slower in about
  half of all processes. Results are unchanged bit for bit.
- `VectorOps::vector_pow` and `vector_pow_elementwise` returned NaN for a
  negative base, ignored the special cases (`pow(x, 0)`, `pow(1, inf)`) and
  differed from `std::pow` by up to 1319 ulp on AVX, AVX2, AVX-512 and NEON,
  and in place the AVX fixup read the overwritten base. Every tier now calls
  `std::pow` per element, as SSE2 and the fallback did.
- `LogSpaceOps::logSumExpArray` now returns NaN when any element is NaN, at
  every size. The SIMD path (8 or more elements on AVX2 and AVX-512, 4 on
  SSE2 and NEON) returned a finite wrong value, and the scalar path skipped
  the NaN.
- `ParallelUtils::parallelFor` and `parallelBatchFit` deadlocked when called
  from a pool worker, for example inside another `parallelFor`. On a worker
  they now run on the calling thread.
- The AVX-512 tier is selected only on a CPU with AVX-512 F, DQ, BW and VL,
  the subsets its code uses, and the AVX2 kernels' own entry checks now
  require FMA as dispatch does.
- The global thread pool no longer starts more threads than the process may
  run on (Windows affinity mask in one processor group, Linux
  `sched_getaffinity`).
- `LIBSTATS_MAX_SIMD_TIER` now caps a fetched corvus as well
  (`CORVUS_DISABLED_TARGETS`); before, a capped build ran corvus's kernels at
  the CPU's best target. A system corvus cannot be capped and CMake warns.

### Pending before release
- Regenerate `docs/ACCURACY_CHARACTERIZATION.md` on all
  three ISAs, re-measure the dispatch costs and work figures, the
  native M1 / Kaby Lake / Zen 4 record legs, and the pylibstats pin.
## [2.5.1] - 2026-11-25

Patch release over v2.5.0 — no API change. Six library fixes, a fourth
fleet machine, and CI that enforces the pre-commit hooks. Validated
natively on four machines, each on code identical to `7069adc`:
AVX-512 (Zen 4; MSVC 19.52 and clang-cl 22.1.3), AVX2 (Kaby Lake,
AppleClang 15), NEON (M1, AppleClang 21) and AVX (Ivy Bridge; GCC 13.3
and Clang 18). Every build is warning-free and correctness is 132/132 on each; timing is
14/14 on each machine (Zen 4: clang-cl only); the accuracy sweep reads 26,882 rows with 0
contract violations per ISA. #156 (throughput of the special-function
CDFs and quantiles) is not addressed here; it belongs to v3.0.0.

### Fixed
- Cauchy quantile below a tail probability of 1e-9 is finite at subnormal
  p whenever the answer is finite; it returned ±inf there. Elsewhere in
  that region results move by at most 2 ulp (#316).
- `ExponentialDistribution::setParameters(double)` is defined; it was
  declared only (#268).
- Gaussian `fit()` counts the between-chunk variance in full on its
  parallel path (#308).
- `logical_cores` and `physical_cores` take the operating system's
  bound. CPUID leaf 1 reported 16 logical processors on a 4-core,
  8-thread Ivy Bridge, and the pools were sized from it (#289).
- The Intel_Legacy default grain is a default, no longer that tier's
  32,768 maximum, which left Sandy Bridge and Ivy Bridge batches with a
  single chunk (#288).
- `ThreadPool::getOptimalThreadCount()` is computed once. It made system
  calls on every parallel batch, about 10 µs per batch under glibc
  (#324).

### Added
- Ivy Bridge (AVX without AVX2 or FMA, Linux, GCC and Clang) as the
  fourth fleet machine: its accuracy block and baseline, and the first
  native measurements of the AVX tier (#301).
- Three regression gates: `Issue268_ExponentialSetParametersIsDefined`,
  `Issue316_CauchyQuantileFiniteAtSubnormalP`, and, on Linux,
  `OptimalThreadCountMakesNoSystemCallPerCall`.

### Changed
- `docs/ACCURACY_CHARACTERIZATION.md`: all four ISA blocks regenerated
  at the release code. Only the Cauchy rows move.
- Standalone tools link TBB where libstdc++'s parallel algorithms need
  it, so `cpp20_features_inspector` links with `libtbb-dev` installed
  (#290, in part).

### Tests and CI
- CI runs the pre-commit hooks; the project's own hooks are ported to
  Python and each can fail (#296).
- A weekly canary reports its own failures as an issue; the image under
  versioned tools is pinned and the macOS leg floats (#294, #295).
- The Documentation workflow uploads the Pages artifact in the build
  job, which ends an intermittent deploy failure (#332).
- A complex distribution's SIMD speed-up expectation is the base value
  below AVX-512 (#312); the work-stealing exception test passes an
  explicit grain (#288); the ThreadSanitizer suppression covers
  libstdc++ 14 (#298).

## [2.5.0] - 2026-10-16

Correctness and accuracy release — no source API change; the public API
stays additive over v2.1.0. 75 issues closed (#137, #157–#177, #180,
#183–#212, #216, #223–#242, #264, #274–#276) from one branch
(`dev/v2.4.2`, 156 commits), each fix with a regression gate shown to
fail on the code before it. Every one of the 27 distributions was swept
against an mpmath oracle on all three fleet ISAs (AVX-512/clang-cl, AVX2
and NEON/AppleClang): 26,882 rows per ISA including the new survival
rows, 190 oracle self-checks, 0 contract violations (v2.4.1: 32 on each
ISA). The correctness run grows 86 → 132 tests, all of them in CI;
CI gains ThreadSanitizer and FMA-contraction legs; the dispatch tables
are re-derived from fresh captures and verified by a loaded A/B.

### Fixed — accuracy
- Quantiles: Gaussian/LogNormal and the probit return finite values for
  p < 2^-54 (#158); Student-t in the deep tail and at large ν (#159,
  #233); Gamma/Erlang/ChiSquared at every p and at extreme shapes (#160,
  #223, #226); Beta to the accuracy law at every p — `inverse_beta_i`
  dropped its 1e-8 stop and clamp and its tiny-shape cancellation (#137,
  #230, #232); Poisson, Binomial and NegativeBinomial/Geometric search
  from a normal guess, unbounded, and return the smallest k with
  F(k) ≥ p, ties included (#170, #171, #204); discrete quantiles are
  non-decreasing across p = ½ and reach Q(1); NaN in gives NaN out in
  every class (#194).
- Incomplete gamma and beta to double precision at large shape (#166);
  the discrete log-pmfs without the lgamma cancellation at large counts
  (#172); stable log-beta normalisers; `log1pmx` in atanh form; the
  constants `SQRT_PI`, `INV_SQRT_2` and four others correctly rounded.
- Lower-tail CDFs of Weibull, Exponential, Rayleigh and Pareto through
  log1p/expm1; Geometric CDF in closed form (#202); Gamma/Erlang CDF where
  x·rate overflows (#224); the Gamma and InverseGamma rate product
  corrected to second order, also under FMA contraction; Fisher-F CDF
  with a subnormal intermediate (#216) and at `DBL_MAX` for tiny d2
  (#242); Student-t CDF beyond |t| = √ν; Beta CDF at shapes below 1e-3
  (#229) and above the branch point for b < 1.
- von Mises: CDF and quantile by a fixed-cost quadrature in
  w = κ(1 − cos θ) (closes #111); density at large κ without cancellation;
  entropy with both signs right (#234); the standardized circular
  kurtosis (#276); no hang at κ ≥ 6.5e15 (#231); the normal limit above
  κ = 1000.
- TruncatedNormal: near-bound CDF series and quantile (#201, #225),
  half-infinite windows, far-tail windows with a subnormal normaliser
  (#205), variance/skewness/kurtosis on narrow windows (#236), `fit` on
  well-posed windows (#239).
- Support edges and limits: Gamma/ChiSquared/Weibull at x = 0 with shape
  < 1 (#161); Rayleigh and Weibull at +∞ (#164); Poisson logpdf −∞ out of
  support (#165); NegativeBinomial/Geometric `cdf(1e300)` (#206); Gamma,
  Weibull and Uniform contract edges; subnormal and overflowing scale
  parameters in Rayleigh, HalfNormal and Uniform (#203, #240).
- Moments and fits: Gamma entropy from shape ~1e10 (#235); Student-t fit
  for ν ≤ 2 and past ν = 1000 with a Gaussian limit (#237); Weibull fit
  scale-invariant (#238); Gamma fit on degenerate data throws (#207);
  Binomial fit rejects bad observations (#195); the coefficient of
  variation from one parameter state.
- `getSurvival` is complement-native in every distribution: the eleven
  that computed 1 − F returned exact 0 in the upper tail, and
  `getHazard` returned +∞ inside the support (#197).
- Samplers: Beta at small shapes in log space (#228); von Mises at tiny
  κ (#231); Fisher-F without spurious +∞ (#242); Uniform when b − a
  overflows (#240); Gaussian without a `thread_local` Box–Muller spare,
  so seeded streams are reproducible (#188).

### Fixed — concurrency and contracts
- One parameter snapshot per call: scalar methods and batch lambdas no
  longer mix two parameter states (Binomial, NegativeBinomial, von
  Mises, Beta; #175); PARALLEL and WORK_STEALING run the
  VECTORIZED kernel over 1024-element slices in every operation (#191),
  with a partial last slice folded into the previous one so every
  strategy returns the same bits; the Student-t PARALLEL CDF is no longer
  a serial loop (#176).
- Locks: setters validate under the lock (#183); move-assignment locks
  both objects (#184); TruncatedNormal `fit` commits only if the bounds
  are unchanged (#185); vector `sample` draws from one state (#186);
  owners reject what their delegates reject (#227); lock-free getters
  read the new parameters after copy/move assignment (#192); copy/move
  constructors copy the cache (#163); the WORK_STEALING lambdas wait on
  their own latch, not the global pool (#180); `SystemCapabilities`
  reads the physical core count from the CPU detector (#190).
- Casts and UB: counts stay in `double` until validated (#167); the
  `lgamma` `signgam` write is avoided in library code (#173; the one
  libstdc++ write inside `std::cyl_bessel_i` is #267, v3.0.0).
- Streams: `operator<<` writes full precision in every class (#208);
  Poisson and TruncatedNormal `operator>>` read their own output (#187,
  #193).
- Batch overloads check sizes on empty input and keep the overlap
  assert (#196); exact special-parameter shortcuts fire only on exact
  equality (#199).

### Added
- Oracle and sweep: `tools/accuracy_sweep` emits both sides of every
  kernel switch and the survival rows; `tools/accuracy_vs_mpmath.py`
  scores relative error down to `DBL_MIN` and ULP distance below it,
  carries 190 self-checks with negative controls, and refuses to rewrite
  the doc from a partial sweep.
- Tests: `test_concurrency_stress` (all 27 distributions: racing
  setters, readers, fits and streams against a one-state oracle, a
  strategy differential, a deadlock watchdog; #210-class),
  `test_distribution_identities` and `test_io_fit_fuzz` (#210),
  `test_survival_tails`, `test_contract_gates`; the timing cases split
  out of mixed binaries so their 214 correctness cases run in CI (#198,
  #212); the batch-fit speedup gate measures above the parallel
  threshold in steady state (#177).
- CI: a ThreadSanitizer leg (Linux, clang-17) and an FMA-contraction leg
  (clang-17, `-mfma`); manual dispatch; the macOS stress-test variance
  documented.
- Tooling: `scripts/analyze_crossovers.py` (the canonical sustained
  V→P crossover; #146), `scripts/derive_threshold_rows.py` (every
  dispatch table from its bundle under one set of rules),
  `tools/bench/table_ab_bench.cpp` (AUTO against the forced strategies
  under two headers) and `tools/bench/v242_cost_bench.cpp` (per-case
  cost against v2.4.1).
- Build: warning-clean under clang-cl, which takes cl.exe's `/arch:`
  flags and is the Windows performance build (6245e4e, 606607f); a
  `.git-blame-ignore-revs` for the clang-format 20.1.8 pass; the manual
  GTest fallback links (#274); macOS ad-hoc codesign is idempotent
  (#162).

### Performance
- Dispatch tables (`dispatch_thresholds.h`) re-derived for kAvx512,
  kAvx2, kAvx and kNeon from three-run captures at the release head,
  then verified by a loaded A/B (`tools/bench/table_ab_bench.cpp`, AUTO
  against the forced strategies under the old and new headers): AUTO rows
  more than 1.25× behind their best forced strategy fell 202 → 24 on NEON
  with the first derivation and 13 → 9 with eight more rows, 208 → 5 on
  AVX-512, and 158 → 2 (AVX2), 146 → 2 (AVX) and 173 → 17 (SSE2) on Kaby
  Lake. The discrete pmfs, the Student-t and von Mises CDFs and Beta
  leave NEVER; most continuous CDFs cross to PARALLEL at 8k–25k instead
  of 25k–2M; the only NEVER cell left is kNeon Uniform PDF.
- Speed work on the accuracy paths: Student-t and Beta densities SIMD at
  every shape; `vector_log1p` and `vector_expm1` where they win; the
  Gamma family's Stirling-form batch density from α = 20; the Binomial
  quantile from a normal guess.
- Costs of the accuracy fixes, against v2.4.1, by parameter band (the
  cost steps at the algorithm switch points; the full table is in
  `docs/VALIDATION_HISTORY.md`): Gamma and Beta densities 1.0× at small
  shapes, 2.6–3.4× from shape 20 (the Stirling prefactor); Student-t at
  ν ≥ 1e3 CDF 4.4–5.2× and quantile 6.5–13× (the large-ν tail paths);
  the von Mises quantile 5–23×, flat in κ (a fixed-cost Newton on the
  exact CDF replaced a grid lookup), while the von Mises CDF is faster
  above κ = 30 (0.8× at 30, 0.2× at 300); the discrete densities
  1.3–1.8× (the Loader-style log-pmf); Gamma and discrete quantiles and
  Poisson CDF at large λ faster everywhere (0.04–0.7×).

### Known limitations
- Thresholds are per distribution, not per shape: Gamma(20), Gamma(1000)
  and Student-t(1000) densities cross to PARALLEL earlier than their
  rows; a v3.0.0 input.
- Deferred to the accuracy patch (milestone #8): #248–#251, #253,
  #257–#265, #273 (TruncatedNormal variance on windows narrower than
  ~1e-154 σ), #277 (the symmetric-window median reads −1.4e-16 on the
  UCRT). To v3.0.0: #247, #252 (correctly rounded I_x, corvus), #266 (the
  shape-20 Stirling switch), #267 (`std::cyl_bessel_i`'s `signgam`
  write, suppressed under TSan).

## [2.4.1] - 2026-09-19

Correctness patch — no API change. Two issues closed (#125, #127) in one
PR (#151), each with fail-first regression gates. Shipped ahead of v2.5.0
as the early patch slice PLAN.md held in reserve for these two bugs.

### Fixed
- NegativeBinomial/Geometric: the public pmf/logpmf/cdf — scalar and both
  batch paths — narrowed their count argument with `static_cast<int>`. Past
  INT_MAX that is UB and ISA-dependent: x86 wrapped (cdf → 0, logpmf →
  −inf), AArch64 saturated (cdf → 1, logpmf constant), so after #116
  `getQuantile` could return a count its own CDF mapped to 0
  (`Geometric(1e-9)`: `cdf(quantile(0.99))` = 0). The count now stays in
  `double` end-to-end; results below INT_MAX are bit-identical (#125).
- NegativeBinomial/Geometric `sample()`: the gamma-Poisson mixture drew
  from `std::poisson_distribution<int>` with rates past INT_MAX (~12 % of
  `Geometric(1e-9)` draws). Rates below 2^30 keep the int path, so seeded
  streams are unchanged; above it the Poisson's normal limit is drawn in
  `double` (#125).
- `ParallelUtils::parallelReduce` and `parallelStatOperation` harvested
  chunk futures with `get()` inside the combine loop, so the first exception
  unwound the caller's frame while sibling chunks still held by-reference
  captures — the use-after-free shape #118 fixed in `parallelFor`. All three
  primitives now share one wait-all-then-harvest helper; the combine step
  does not run when a chunk threw (#127).

### Known limitations
- Past INT_MAX the NegativeBinomial CDF carries up to ~1e-4 absolute error
  from `detail::beta_i`'s log-beta prefix (#126), and for general r the
  logpmf's `lgamma(k+r) − lgamma(k+1)` cancels to ~1e-4 absolute at
  k ~ 1e10 (exact for Geometric). Both are addressed by the v2.5.0 cores.

## [2.4.0] - 2026-09-04

New Distributions (Foundation) — the library grows 19 → 27. Four issues
closed (#54, #55, #56, #57) across ten squash-merged PRs into
`dev/v2.4.0` (#130–#135, #139, #140, #142, #143); correctness suite
grows 58 → 74; every dispatch-threshold table is now measurement-backed.

### Added
- Logistic and Gumbel distributions (#54): new `vector_exp` SIMD batch
  pipelines; log1p/expm1 tail stability; Gumbel ships max-stable
  (`gumbel_r`) only — the min variant is a user-side −X reflection.
- Bernoulli and Erlang distributions (#55): delegation wrappers
  (Binomial n=1, Gamma with integer shape, rate-parameterized); Erlang
  PDF/LogPDF is pure Gamma delegation.
- FisherF and InverseGamma distributions (#56): complement-native
  steered tails via `detail::gamma_q`/steered `beta_i`; F is
  closed-form PDF + steered CDF, not a Beta delegation.
- HalfNormal and TruncatedNormal distributions (#57): regime-split
  erfc normalization Z = Φ(β)−Φ(α) in survival form; the constructor
  rejects truncation windows whose Z underflows double (~±37.5σ);
  inverse-CDF sampling.
- All eight are born compliant with the #103 ±inf-limit and #104
  finite-best-effort-quantile contracts, batch NaN propagation (#102
  class), the no-aliasing contract (#112), and carry no #125-class int
  narrowing — asserted by their enhanced tests from birth.
- `accuracy_sweep` + the mpmath oracle cover all 27 distributions
  (6063 → 9210 rows, oracle self-checks 42 → 72); characterization
  blocks regenerated for AVX-512, AVX2, and NEON.
- `ParallelUtils::parallelForSlices` / `WorkStealingPool::
  parallelForSlices`: element-denominated serial gates with SIMD-slice
  callbacks (#143).
- `LIBSTATS_MAX_SIMD_TIER` capped-build calibration recipe (AGENTS.md
  step 6) and the first measured kAvx table via a capped AVX build —
  also the first native AVX-tier validation since the AVX-only machine
  retired.

### Fixed
- Sliced batch paths never actually forked: 18 lambda sites in
  beta/gamma/lognormal (and the new fisher_f/inverse_gamma) passed
  slice counts to element-denominated `parallelFor` gates, so their
  PARALLEL strategy ran serial below ~8.4M elements — and the June
  threshold calibration measured those secretly-serial paths (#143).
  Post-repair, every tier's thresholds re-measured with sustained
  V→P crossovers; Beta PDF/LogPDF dispatches to VECTORIZED everywhere
  (a real fork is a 0.65–0.92× loss on every measured tier).
- Gamma PDF/LogPDF returned NaN at +inf for every α ≥ 1 and the batch
  LogPDF let the −4605 clamp escape at −inf; scalar and batch guarded,
  healing ChiSquared (k ≥ 2) and Erlang (#130).
- Gamma deep-tail quantiles escaped to garbage (absolute-tolerance
  stop accepted a silently-wrong band, e.g. quantile(1e-15) with true
  CDF ~1e-50): log-domain seed + relative-in-p stopping; batch
  CDF(+inf) lanes fixed for the Gamma family (#142).
- fisher_f denormal-band CDF: beta argument reformulated as
  y = x/(x + d2/d1) (#142).
- truncated_normal near-lower-bound CDF: Hermite-series form takes
  0.32–0.45 relative error at lo+1ulp down to ~1e-14 (#142).
- Stale/provisional dispatch rows retired on measured data: Cauchy CDF
  (#109, closed), von Mises CDF → NEVER on kNeon/kAvx2/kAvx (#144
  tracks the owed kAvx512 cell), Laplace kNeon trial value.

### Changed
- Dead pre-v2.4.0 `f_cdf`/`inverse_f_cdf` stubs deleted; Erlang
  simplified to pure delegation; integration workflow covers all 27
  (#139, #145).
- Enhanced test binaries carry no timing label — the contract gates
  they contain must run in CI's correctness pass (#135).

## [2.3.1] - 2026-08-25

Correctness patch — no API change. Eight issues closed (#102, #105, #106,
#112, #115, #116, #117, #118) across five PRs (#120–#124), each with
fail-first regression gates. Correctness suite grows 53 → 58.

### Fixed
- SIMD: `vector_log_{sse2,avx,avx2,avx512}` gained the missing
  unordered-compare NaN blend — a NaN lane previously exited as 710.188,
  so LogNormal batch `cdf(NaN)` returned 1 and `pdf(NaN)` returned 0
  through the public API (#105).
- Batch NaN propagation: 16 of 19 distributions returned finite,
  plausible values for NaN batch inputs (uniform batch `pdf(NaN)` gave the
  full in-support density; Discrete batch `cdf(NaN)` gave −214748364.7).
  NaN is now classified ahead of every range check and propagates,
  mirroring each scalar contract; all 19 distributions are gated (#102).
- Von Mises: the κ > 1000 wrapped-normal CDF fallback wrapped x alone
  instead of x − μ, returning F = 0 where the truth is 1 for every x on
  the far side of the ±π seam; new κ = 2000/10000 accuracy-gate buckets
  (#106).
- NegativeBinomial/Geometric: `getQuantile`'s search bound was cast to
  `int` unguarded; past INT_MAX the search collapsed and every quantile
  returned 0 (`Geometric(1e-9).getQuantile(0.5)` = 0, truth ≈ 6.93e8).
  Bound clamped to 2^53 before narrowing to `int64`; the search evaluates
  the incomplete beta directly (#116).
- Stream I/O: `operator>>` round-trip was broken for Discrete, Uniform and
  Beta (whitespace tokenisation vs their own comma-space output); rewritten
  on Gaussian's getline pattern, output formats unchanged (#115).
- CPUID gates: the AVX-512 tier is now gated on AVX-512DQ (the kernels use
  five DQ intrinsics — F alone is an illegal-instruction fault on
  redistributed binaries) and on XCR0[7:5] opmask/ZMM state; the AVX2 tier
  is gated on FMA; the MSVC configure probe executes a DQ instruction;
  `SIMDPolicy` uses the same gates so the two reporting ladders agree
  (#117).
- `ParallelUtils::parallelFor` silently discarded exceptions thrown inside
  chunks, returning partial output as success. It now waits for all chunks,
  then rethrows the first exception (waiting first — harvesting eagerly
  would unwind while sibling chunks still hold by-reference captures)
  (#118). `WorkStealingPool::parallelFor` still swallows by design; the
  asymmetry is documented.

### Changed
- Batch span overloads: the no-aliasing contract (input and output spans
  must not overlap) is documented at every surface and enforced by a
  debug-mode assert at the central dispatch point — several kernels re-read
  inputs after writing results, so in-place calls return wrong values
  silently (#112). Zero cost in Release; the assert is live in Debug and
  Dev configurations.
- `tools/accuracy_sweep.cpp` emits NaN/±inf special rows for the discrete
  family too (previously continuous-only — the gap that hid the discrete
  #102 victims from every sweep on every ISA). Grid grows 5928 → 6063 rows.
- `libstats.pc` is relocatable: `prefix` derives from `${pcfiledir}`, so
  `cmake --install <build> --prefix <other>` (and moving an installed
  tree) no longer leave stale absolute paths baked at configure time.

### Added
- Five unlabelled gate binaries: `test_log_special_gates` (per-tier
  vector_log specials), `test_batch_nan_gates` (all 19 distributions),
  `test_discrete_quantile_bounds`, `test_simd_dispatch_gates` (two-sided
  CPUID/XCR0 vs dispatcher, policy/dispatch agreement),
  `test_parallel_exception_propagation`.

### Fixed (pre-milestone, defensive review 2026-08-21)
- Gaussian: the standard-normal fast path is selected only for exactly
  (0, 1). The previous 1e-8 tolerance made pdf/cdf constant in μ over
  |μ| ≤ 1e-8 and discontinuous at the edge (`Gaussian(5e-9, 1).cdf(0)`
  returned exactly 0.5). Regression test added (review 2026-08-21).
- SSE2 `vector_log` scalar tail now uses plain `std::log` like every other
  tier; it mapped NaN and negative inputs to −inf while the vector body gave
  NaN, so results depended on lane position.

### Changed (pre-milestone, defensive review 2026-08-21)
- Tests: `run_tests`, `run_tests_timing` and `run_all_tests` pass
  `-C $<CONFIG>` (on multi-config generators the timing target ran zero tests
  and exited 0; `run_tests` ran the timing suite it exists to exclude) and the
  timing target fails on zero tests; the five accuracy/tier gates are in
  `run_all_tests`; trig ULP-gate specials lead with ±inf/NaN so 4/8-wide
  tiers evaluate them in-vector; new in-place aliasing test for the
  dispatched `vector_cos`/`vector_sin`; `cos_ulp_vectors.inc` moved to
  `tests/`.
- Tooling: `accuracy_sweep` inserts its NaN/±inf specials at the front of the
  grid (they were evaluated by libm in the scalar tail on AVX-512);
  Gaussian/LogNormal CDF reference generators invert deep-tail targets by a
  root solve (1e-320/1e-300/1e-100 rows now present; 159/160 rows).
- Documentation: input/output spans of the batch overloads must not overlap
  (#112); SIMD kernel conventions moved from PLAN.md into AGENTS.md; test
  counts corrected (53 correctness / 77 targets); object libraries described
  as compilation groupings, not a dependency chain; Cauchy recorded as a
  PDF/LogPDF-only delegate with its CDF thresholds marked stale (#109);
  `platform/internal/` install explained; vcpkg optional for GTest; Windows
  toolchain text version-generic; von Mises fallback error ≈ 0.04/κ; π/2
  split part 3 is not an exact product; `Result::unwrap` throws rather than
  "undefined"; `__pycache__` ignored. Defensive review 2026-08-21: issues
  #105–#118.

## [2.3.0] - 2026-08-20

### Added

- **Accuracy characterization vs mpmath (#46)**: new
  `tools/accuracy_sweep.cpp` (deterministic, bit-exact CSV of scalar and
  FORCE_VECTORIZED batch `pdf`/`logpdf`/`cdf`/`quantile` over
  support-aware grids, 19 distributions × 3 instances, tails to
  `p = 1e-300`) and `tools/accuracy_vs_mpmath.py` (mp.dps = 50 oracle,
  42 unconditional self-checks, law-of-F tail normalization), generating
  `docs/ACCURACY_CHARACTERIZATION.md`. Replaces the issue's pylibstats
  approach, which pins to a released libstats and would characterize the
  wrong code. The oracle carries its own large-parameter machinery where
  mpmath's `betainc`/lower `gammainc` hang or raise (clean-room
  continued-fraction incomplete beta, upper-gamma complement, far-tail
  asymptotic guards, safeguarded log-log false-position quantile
  inversion — each anchored by self-checks). Confirms the four pinned
  accuracy gates and surfaces real findings: inconsistent batch NaN
  propagation across 8 distributions, NaN/clamped returns at `+-inf`
  inputs, quantile NaN/saturation at extreme `p`, and large-parameter
  CDF accuracy limits (binomial `n = 1e6` off 1.3e-2 at the mean) — see
  the doc's Findings section.

### Changed

- **LogNormal CDF lower tail no longer collapses (#49)**: every path
  computed `0.5·(1+erf(z/√2))`, whose lower tail dies on the `1+erf`
  cancellation floor (~1.1e-16 absolute) regardless of erf quality — the
  reason #49's 1-ULP erf swap changed nothing — and returns exactly 0 once
  `std::erf` saturates at −1 (z ≲ −8.3). True max relative error over the
  issue's benchmark grid was 1.0, not the reported 2.62e-7 (a
  metric-flooring artifact). z < 0 now routes through `0.5·erfc(−z/√2)`
  in `detail::normal_cdf` (whose analysis-helper consumers inherit the
  fix) and both LogNormal batch paths; the SIMD path keeps its vectorized
  erf pipeline with a per-lane erfc recompute below erf-argument −1. New
  mpmath-oracle gate with references down to F ≈ 1.9e-307, budgeted by the
  achievable-accuracy law rel(F) ~ |ln F|·2⁻⁵² (a flat deep-tail budget is
  unachievable in double for this formulation); measured max 0.49 of
  budget. Gaussian's CDF had the same defect independently — fixed in the
  entry below, same change set.

- **Gaussian CDF lower tail no longer collapses (#49 pattern)**:
  `GaussianDistribution` never routed through `detail::normal_cdf`, so all
  five of its own CDF sites (scalar, the three parallel lambdas, and the
  SIMD batch kernel) independently reproduced the #49 cancellation bug.
  Same fix: x < μ routes through `0.5·erfc(−z/√2)`; the SIMD batch path
  keeps its vectorized erf pipeline with a per-lane erfc recompute below
  erf-argument −1, deliberately using the scalar path's exact argument
  expression so fixed-up lanes are bit-identical to
  `getCumulativeProbability(x)` (batch and scalar now differ only in the
  −1 ≤ w < 0 plain-erf band, by ≤ 1 ulp of 1). New mpmath-oracle gate
  (`test_gaussian_cdf_accuracy`, references to F ≈ 1e-290, a bucket
  covering the dedicated standard-normal code path) under the same
  |ln F|·2⁻⁵² accuracy law; fail-first max relative error 1.0, post-fix
  max 0.287 of budget.

- **Von Mises CDF rebuilt on the Bessel series, scalar and batch (#51)**:
  `F(x) = (t+π)/(2π) + Σ b_j·sin(j·t)` with `b_j = I_j(κ)/(j·π·I₀(κ))`,
  t = wrap(x−μ), j_max = ⌈10 + 8.5√κ⌉. Coefficients come from Miller's
  backward recurrence normalized by `f_j/f₀` — ratios only, **no Bessel
  function evaluated anywhere**, so no dependency on the platform Bessel
  tier (#47). Replaces a ≥512-point trapezoid (κ ≤ 50, ~1e-6) and a
  wrapped-normal approximation (κ > 50, **~1e-4**). Measured against a
  40-digit mpmath quadrature oracle on Zen 4: scalar max 2.2e-16 and batch
  max 8.9e-16 absolute at every κ bucket through 1000; gates checked in
  (`tests/test_vonmises_cdf_accuracy.cpp`, budgets pinned 2e-15/4e-15,
  demonstrated failing against the old implementation first). The batch
  path evaluates the series with `vector_sin` (#95) — one batch sine +
  axpy per term — and the CDF dispatch thresholds are un-NEVERed
  (provisional values matching PDF's, pending benchmark). κ > 1000 keeps
  the wrapped-normal fallback; κ = 0 is the exact uniform closed form.
- **Von Mises CDF is now μ-centered — behavior fix for μ ≠ 0**: the old
  CDF wrapped x into the absolute interval (−π, π] regardless of μ, which
  contradicted the class's documented F(μ) = 0.5 median invariant and was
  inconsistent with `getQuantile` (whose grid was always μ-centered). The
  series CDF wraps t = x−μ, restoring F(μ) = 0.5 exactly for every μ and
  making CDF/quantile round-trips consistent. Anyone relying on the old
  absolute-domain CDF values for μ ≠ 0 will see different (now correct)
  results.

- **x86 `vector_cos` rebuilt at every tier; `vector_sin` added at every tier
  (#95)**: the four x86 kernels were a 7-term Taylor polynomial at ~1e-10
  absolute (~3e5 ULP; wrong sign near zeros of cos — worst case measured
  ~1e19 ULP on the bit lattice at x ≈ −7.5e6). All four are now the
  clean-room quadrant-reduction kernel already proven in `vector_cos_neon`
  and in libhmm v4.4.0's x86 retarget of the same derivation: measured on
  Zen 4 against 320-bit mpmath references, **max 1 ULP, mean 0.022–0.028
  ULP, all tiers, cos and sin**; 0 ULP on the specials set. SSE2 and AVX
  use a plain-arithmetic form that loses nothing in the argument reduction
  (every n·π/2-part product is exact by the 30-bit-split construction);
  AVX2/AVX-512 use explicit FMA. Domain contract matches NEON: |x| ≤ 2²³
  vectorized, per-lane `std::cos`/`std::sin` fixup beyond, NaN propagates,
  `sin(±0) = ±0` with sign preserved. New per-tier ULP gate
  (`tests/test_trig_ulp_gates.cpp`, references checked in) demonstrated
  failing against the old kernels before the fix landed; it also runs the
  dispatched entry points and a non-lane-multiple tail span. The per-tier
  kernels are now public statics on `VectorOps` for direct gate access.
  `vector_sin` unblocks the #51 von Mises CDF batch path.

- **Cauchy CDF uses the closed-form arctan (#48)**: scalar and batch
  `getCumulativeProbability` no longer delegate to StudentT(1)'s regularized
  incomplete-beta path — the CDF is `1/2 + atan((x−x₀)/γ)/π`, one `atan` per
  element with no iteration. Accuracy improves from the delegation's ~10⁻⁹
  absolute to ~2 ULP, and the lower tail (x < x₀) is computed
  cancellation-free as `atan(−γ/(x−x₀))/π`, holding full relative accuracy
  down to F ≈ 10⁻¹⁶ where the naive form caps at ~ulp(1/2)/F. The batch
  overload now runs its own auto-dispatch (scalar loop until a `vector_atan`
  SIMD primitive exists; parallel/work-stealing above the thresholds) instead
  of allocating a transform buffer and delegating. PDF/LogPDF delegation is
  unchanged. New mpmath-referenced accuracy test (dps=50) that the previous
  implementation fails at up to 2.7×10⁻¹⁰.

## [2.2.0] - 2026-08-16

This release is numbered 2.2.0 rather than 2.1.1 because it is not a
drop-in: the CMake minimum rises from 3.20 to 3.25, install paths move to
GNUInstallDirs, and a new public header `libstats/libstats_config.h` joins
the installed set. The library API itself is unchanged.

### Fixed

- **Installed packages silently compiled the Tier 2 Bessel fallback (#97)**:
  `LIBSTATS_HAS_CXX17_BESSEL` selects between two bodies of the same `inline`
  functions in the installed `libstats/core/bessel.h`, but was applied as a
  `target_compile_definitions` on `libstats_simd_interface`, which the library
  targets pull in as `$<LINK_ONLY:...>`. `LINK_ONLY` propagates the link and
  **strips usage requirements**, so the macro reached the library's own TUs and
  the in-tree tests and never a `find_package` consumer. Every consumer on every
  platform got the low-accuracy tier — measured against a clean install tree,
  `bessel_i0(10)` went from 1.3×10⁻⁸ relative (Tier 2) to 1.5×10⁻¹⁶ (Tier 1) —
  and, because the two bodies differed inside `inline` functions linked into one
  program, it was also an ODR violation. The probe result now travels in a
  generated `libstats_config.h`, following the mechanism already used for
  `libstats_version.h`, which also covers pkg-config and plain-include-path
  consumers.
- **`std::terminate` on negative Bessel arguments under libstdc++ (#97)**: Tier 1
  called `std::cyl_bessel_i` raw, which libstdc++ answers with a thrown
  `std::domain_error` for x < 0 while MSVC does not — so the `noexcept` wrappers
  meant an abort on GCC only. `bessel_i0`/`bessel_i1` now fold to `|x|` and
  restore the sign, matching Tier 2's long-standing behaviour. Latent before
  #97's fix, since no consumer was reaching Tier 1.
- **Top three coefficients of the I1/I0 complement series were wrong (#96)**:
  c8, c9 and c10 of #93's series were incorrect, c10 by 0.199. The cause is
  recorded because the original validation looked convincing — a Vandermonde
  solve is ill-conditioned and degrades at **high** order while staying exact at
  low order, so #93's check that the low coefficients came out dyadic confirmed
  precisely the half a bad solve gets right. Re-derived by exact rational series
  division of the two Hankel expansions and confirmed by numerical extraction at
  dps 220. Shipped accuracy is barely affected (~1.2 ULP against a ~110 ULP
  truncation-dominated total); the fix matters for anyone extending the series.
- **`log I0` was discontinuous at x = 700 (#92)**: Tier 1's asymptotic above the
  cut carried only two terms, truncating at O(x⁻³) — exactly the size of the
  2.14×10⁻¹⁰ step the branch introduced. Extended to five terms; against mpmath
  at dps 60 the seam goes from 0.4→1881 ULP down to 0.4→0.8, and the
  discontinuity to 1.38×10⁻¹³, roughly 1.2 ULP of the result.
- **Circular variance lost ~9 bits at large κ (#93)**: `1 - I1/I0` cancels
  however accurately the ratio is computed, since A(κ) → 1 − 1/(2κ). Adds
  `bessel_i1_i0_complement` and `bessel_i1_over_i0`, each computed directly in
  its own regime and split at κ = 50.
- **Reconfiguring a build directory dropped `Threads::Threads` from the
  installed export (#90)**: `detect_threading_systems()` and
  `detect_tbb_unified()` returned early on a cached completion flag, but cache
  variables persist across configure passes while imported targets do not. Any
  reconfigure left `Threads::Threads` undefined, the consuming `if(TARGET ...)`
  went quiet rather than failing, and the PUBLIC link — which is what
  `install(EXPORT)` writes into `libstats-targets.cmake` — vanished. Same commit
  and prefix could produce a different package depending on how many times its
  build directory had been configured. TBB was exposed the same way. The
  `find_package()` calls move above each guard.
- **`run_tests` ran the entire suite, and the Ninja generator could not
  configure the repo (#94)**: a literal `$` reached `build.ninja` unescaped,
  invalidating the whole file on every platform. Fixing it surfaced that both of
  the target's filters had never worked — `ctest -LE/-E` take CMake regexes,
  where `\|` is an escaped literal pipe, so `"timing\|benchmark"` matched only
  text no label equals. `run_tests` was selecting 72 tests where its own comment
  described 41.
- **GCC `-Wcast-align=strict` on SIMD store buffers**: four `int64_t*` ->
  `__m128i*` casts in the AVX/AVX2 log-exponent paths now go through `void*`
  so the compiler can see the `alignas(16)` guarantee; no runtime change.
- **Strict-build test warnings**: braced an ambiguous `if`/`EXPECT_FALSE`
  (dangling-else) in `test_batch_math_regressions.cpp`, and made an implicit
  `size_t` -> `double` conversion explicit in `benchmark_simd_all`.

### Added

- **`libstats/libstats_config.h`**: a generated, installed header carrying the
  build's Bessel tier as `LIBSTATS_HAS_CXX17_BESSEL`, so consumers compile the
  same bodies the library did (#97).
- **`tests/test_bessel_tier.cpp`**: a two-sided tier canary that decides
  independently via `__cpp_lib_math_special_functions` and then requires
  libstats to agree, plus a negative-argument symmetry test. Deliberately its
  own unlabelled binary — the guards were first written into a `timing`-labelled
  file that CI's `ctest -LE "timing|benchmark"` excludes, so they guarded
  nothing.

### Changed

- **Include tree restructured to mirror the install tree (#83)**: all 79
  headers moved `include/` → `include/libstats/` (pure renames), deleting
  the include-shim machinery — the configure-time symlink on macOS/Linux
  and the flat copy + `libstats_refresh_shim` ALL-target + per-target
  ordering dependencies that dodged MSBuild copy/read races on Windows.
  The build tree now serves the same dual include contract as the installed
  package (`#include "libstats/core/foo.h"` and bare `#include "libstats.h"`);
  the generated `libstats_version.h` moves to `<build>/generated/`. The
  installed package is byte-identical; no consumer-facing change.
- **Build-stack standardization (CMake)**: five CMake presets (`dev`, `release`,
  `debug`, `rel-with-debug`, `strict`) replace ad hoc configure invocations, and
  the CMake minimum rises to 3.25. Install paths now go through GNUInstallDirs,
  with a CI leg that installs to a prefix and smoke-tests `find_package` and
  `pkg-config` consumption. Threading detection, compiler-flag/warning-set
  logic, and SIMD flag application move out of the top-level `CMakeLists.txt`
  into `cmake/Threading.cmake`, `cmake/CompilerFlags.cmake`, and
  `cmake/SIMDApplication.cmake`; warnings are now applied PRIVATE per-target
  via `libstats_apply_warnings()` rather than directory-wide, and the custom
  `Dev`/`Strict` build types get correctly-guarded per-config flags. Test and
  tool registration moved into `tests/CMakeLists.txt` and `tools/CMakeLists.txt`.
  Follow-up cleanup dropped dead flag variables, six no-op inter-tier
  `add_dependencies()` edges that serialized compilation for no correctness
  benefit (~9% faster clean builds), and a duplicated TBB linking block.
- **Docs**: standards references (CMake house style, build-standardization
  record) now point at the `OldCrow/standards` fleet repo instead of an
  unversioned local path.

### CI

- **`ninja-generator` job**: no job exercised the Ninja generator — every other
  one configures with a plain `cmake -B` and no `-G`, giving Visual Studio on
  Windows and Makefiles elsewhere, which is why #94 survived as long as it did.
  The new job configures with `-G Ninja` then runs `ninja -t targets` and
  `ninja -n`, compiling nothing on purpose: the defect class is malformed
  *generated* build files, which configure cleanly and fail only once the
  generator's output is parsed. Verified in both directions against the pre-fix
  and post-fix trees. It must keep tests enabled, since `run_tests` — the target
  carrying the escaping hazard — lives in `tests/CMakeLists.txt`.
- **`reconfigure-export` job**: configures a build directory twice before
  installing, which is the only way #90 was visible.
- **AVX-512 workflow excludes timing/benchmark tests**: the scheduled AVX-512
  run was failing a timing-labelled speedup assertion (0.92x against a 1.84x
  threshold) that is unreliable on shared hosted vCPUs. `ci.yml` already applied
  `-LE "timing|benchmark"` everywhere for this reason; `avx512-testing.yml` was
  the last workflow running the full suite.
- **Strict `-Werror` gate replaces the Debug/Release matrix**: collapses the
  6-way Debug/Release matrix to one Release build per platform/compiler and
  adds a Strict job that finally exercises the long-defined but never-run
  `-Werror` build type — first real runs surfaced genuine conversion warnings
  across sources, tests, and tools (fixed with explicit casts) plus two
  GCC-only false-positive categories (`-Wredundant-decls`, 25 sites;
  `-Wduplicated-branches`, 4) removed from the warning set with rationale —
  alongside a new ASan+UBSan job, docs-path skipping, and a monthly schedule
  canary. Vestigial `release.yml`/`.releaserc.json` semantic-release
  automation removed (superseded by the documented manual release process).
- **Workflow lint fixes**: cleared shellcheck/actionlint findings (SC2129,
  SC2193, SC2086, SC2028, SC2038) surfaced by the new lint-workflows job, and
  gated zizmor on medium+ severity instead of any finding so stylistic
  suggestions stop failing the job.
- **OOM-bounded parallelism**: bounded Strict/Sanitizers/AVX-512 build
  parallelism to the runner's available memory — bare `--parallel` spawned an
  unbounded compile per ready target and OOM-killed hosted runners (exit 143)
  2-3 minutes into the build.
- **zizmor 1.28.0**: bumped past the yanked 1.27.0 release (GHSA-f42p-wjw5-97qh
  — cleartext token logging under verbose debug output); this repo's job never
  ran with the affected flags, but the bump closes the latent exposure.

## [2.1.0] - 2026-07-19

### Security

- **`vector_erf_neon` clean-room replacement (issue #67)**: the NEON error-function
  kernel, shipped since v1.5.0, was found to be a near-verbatim port of glibc's
  LGPL-2.1+ `sysdeps/aarch64/fpu/erf_advsimd.c` (identical hex constants, table
  size/shift-trick, gather pattern). No MIT-licensed equivalent algorithm exists
  upstream, so it was replaced via an isolated clean-room derivation (local Taylor
  expansion about a uniform grid with a compensated hi/lo table) authored with zero
  access to the prior implementation, its table, or the glibc source. The
  replacement carries no third-party license obligations and is strictly more
  accurate than the code it replaced: max 1 ULP (was ~2.29 ULP), 7.1–7.4x speedup
  (on par with the prior ~8.0x). See `docs/NEON_ERF_DERIVATION.md` and
  `docs/NEON_ERF_DIVERGENCE_AUDIT.md` for the provenance record.

### Added

- **Clean-room `vector_exp_neon` table kernel** (issue #33 Q1): tail-corrected
  N=128 table + order-5 polynomial NEON exp kernel, replacing the prior SLEEF
  polynomial. <1 ULP accuracy (mean ~0.001), ~20-27% faster in streaming/hot
  regimes; `simd_verification` VectorExp 2.5-2.6x (up from 2.1x).
- **Clean-room `vector_log_neon`**: compensated (L_hi, L_lo) table kernel
  superseding the earlier "perf null" verdict for a table-based log design.
  Max 0.52 ULP (was 2.0), 1.74x scalar (was 1.28x).
- **Clean-room `vector_cos_neon`**: quadrant-reduction kernel (4-part exact-product
  pi/2 split, compensated (r, rlo), degree-6 minimax cores) replacing the v1.4.0
  Taylor kernel, whose measured error was ~6e8 ULP in [-2pi, 2pi] with sign errors
  near k*pi/2 — a correctness fix for the Von Mises PDF/CDF path. New kernel: max
  0.78 ULP uniform / 0.50 near k*pi/2.

### Fixed

- **x86 `vector_exp_*` subnormal underflow** (all four SIMD tiers: SSE2, AVX, AVX2,
  AVX-512): deep-negative inputs now flush gracefully through subnormals to +0
  (previously clamped at -708.0, up to ~6.7e15 ULP error in the subnormal range);
  also fixes incorrect `+inf` for x > ~709.44.
- **x86 `vector_exp_*` non-finite edge cases**: `NaN` and `x > exp_max` (including
  `+inf`/true overflow) now correctly propagate instead of silently clamping to a
  finite value, matching `std::exp` and the NEON kernel's scalar fixup path.
- **`vector_log_sse2` subnormal inputs** (issue #74): ported the subnormal-input
  2^54 scaling step already present in the AVX/AVX2/AVX-512 log kernels — SSE2
  previously returned results up to ~35 natural-log-units off for subnormal `x`
  (e.g. `log(denorm_min())` returned -709.09 instead of -744.44).
- **AVX-512 `vector_exp`/`vector_cos` rounding**: added the missing
  `_MM_FROUND_NO_EXC` suppress-precision-exception bit to `_mm512_roundscale_pd`
  calls, matching the exception-free rounding already used by AVX2/AVX/SSE2 (no
  behavioral change under default FP-exception masking).
- **Windows/MSVC `LIBSTATS_MAX_SIMD_TIER` link failures**: the global `/arch:`
  flag block now cascades AVX-512 -> AVX2 -> AVX -> SSE2 baseline (matching the
  already-correct per-file SIMD flags), fixing `LNK2019` unresolved-symbol errors
  when capping the compiled tier below AVX-512 on MSVC.

### Removed

- **Stale `vector_erfc` SIMD stub**: removed the unused SIMD `erfc` kernels since
  no distribution batch path calls `erfc()` directly (the Gaussian CDF batch path
  uses `vector_erf` directly). Scalar `erfc()` is retained.

### Validation

- 46/46 correctness tests pass on Kaby Lake AVX2+FMA, Mac Mini M1 NEON, and Asus
  TUF A16 AVX-512. All four x86 SIMD tiers (AVX-512, AVX2, AVX, SSE2) are now
  natively validated on both x86 machines via `LIBSTATS_MAX_SIMD_TIER`.

## [2.0.4] - 2026-07-05

### Refactoring

- **Unified DCL snapshot pattern (`withCacheSnapshot`)**: Extracted the
  double-checked locking + cache snapshot protocol used in every distribution
  into a single `ThreadSafeCacheManager::withCacheSnapshot(SnapshotFn&&)` helper
  (`include/core/distribution_cache.h`). All Pattern A (scalar methods) and
  Pattern B (batch lambda) DCL blocks across 17 distribution source files replaced
  with the unified helper. ~200 occurrences eliminated; no API or behavioural
  change. 69/69 tests pass.

## [2.0.3] - 2026-07-04

### Performance

- **Parallel dispatch threshold recalibration (all four SIMD tiers)**: Full sweep of
  `dispatch_thresholds.h` across kAvx512 (Zen4), kNeon (M1), kAvx2 (Kaby Lake), and kAvx
  using `pylibstats/benchmarks/scipy_comparison.py --sizes` fine-grained sweeps.
  Trough-at-threshold diagnostic identified profiler floor artefacts (64 thresholds) and
  premature dispatch entries; NEVER set where parallel never recovers to SIMD throughput.
  See `docs/SIMD_OPTIMIZATION_REFERENCE.md` for methodology.
  Key kAvx512 changes: Laplace PDF/LogPDF/CDF raised from floor artefacts; Uniform
  PDF/LogPDF/CDF set to NEVER (trivial arithmetic; L2→L3 boundary confirmed with NEVER test).
  Key kNeon changes: Laplace PDF, Rayleigh PDF, LogNormal PDF raised; Binomial/NegBinomial
  CDF set to NEVER.
  Key kAvx2 changes: Uniform CDF NEVER; Gaussian PDF/LogPDF, Exponential PDF/LogPDF/CDF,
  Laplace LogPDF thresholds raised from floor artefacts.
  kAvx re-derived from kAvx2 via ÷2 or ÷1.5 scaling (FMA delta for polynomial-only ops).
- **AMD Precision Boost 2 / TDP interaction documented**: Zen4 Ryzen 7 7445HS frequency
  steps down from boost (~4.5–5 GHz) to TDP-limited sustained frequency under sustained
  100% CPU load. Verified as thermal-stable (≤50°C) power constraint, not thermal throttle.
  Gaussian PDF/LogPDF (1M/400k) and Exponential PDF (250k) thresholds confirmed correct;
  apparent N=90k cliffs in loaded-machine runs are Precision Boost expiry, not dispatch.
  Documented in kAvx512 section header with cold-machine validation data (2026-07-04).

### Documentation

- **`docs/SIMD_OPTIMIZATION_REFERENCE.md`**: new sections covering the trough-at-threshold
  diagnostic, dispatch vs cache boundary distinction (NEVER test), profiler floor artefacts,
  NEVER threshold criteria for trivial SIMD ops, Zen4 cache hierarchy (L2/L3/DRAM) with
  observed boundaries, cross-architecture accuracy differences (Bessel Tier 1 vs Tier 2),
  VonMises accuracy implication, scipy version independence ruling, and known structural
  performance ceilings (VonMises CDF, Cauchy CDF, Binomial).
- **`docs/SIMD_BENCHMARK_RESULTS.md`**: v2.0.2 cross-machine results section added (Zen4
  AVX-512 and Kaby Lake AVX2+FMA), covering peak throughput table, scipy speedup ratios
  at N=100k, full accuracy table with Bessel-tier split for VonMises, and benchmark commands.

## [2.0.2] - 2026-07-02

### Tests

- **`getSIMDValidationThreshold` AMD/Intel split for AVX-512**: split the
  `complex_multiplier` between AMD (0.62) and Intel (0.70) for AVX-512 builds.
  AMD Zen4+ double-pumps AVX-512 through 256-bit execution units, yielding lower
  measured speedup for `lgamma`-heavy distributions (Poisson, Gamma) than true-512
  Intel hardware. Calibrated from observed 1.33×/1.45× Poisson speedup at batch
  5k/50k on Ryzen Zen4 vs the previous unified 1.40×/1.47× threshold. Resolves
  `test_poisson_enhanced` failures on Windows/Zen4. 69/69 tests pass.

## [2.0.1] - 2026-07-02

### Fixed

- **`PoissonDistribution::getEntropy()` returns 0 for λ ∈ (20, 100]**: The exact-summation loop
  exits early when `P(k=0) = exp(−λ) < 1e-15`, which triggers at λ ≳ 34.5. The Stirling
  branch threshold lowered from `λ > 100` to `λ > 20` (approximation error < 0.001 nats
  at λ = 20); the exact loop now only runs for λ ≤ 20 where `exp(−λ) ≫ 1e-15`.
- **`DiscreteDistribution` rejects degenerate distributions (a == b)**: `validateDiscreteParameters`
  (in `error_handling.h`) and `validateParameters` (in `discrete.cpp`) used `a >= b`, incorrectly
  refusing the valid degenerate case (H = log(1) = 0). Relaxed to `a > b`. `getKurtosis()` gains
  a NaN guard for n = 1 to avoid division by zero in the formula −6(n²+1)/(5(n²−1)).

## [2.0.0] - 2026-07-01

### Breaking changes

**Platform baseline raised**
- Minimum macOS raised to 13 Ventura (Catalina / Ivy Bridge support dropped).
- Minimum compilers: AppleClang 15, GCC 13, Clang 17, MSVC 19.38 (VS 2022 17.8).
- Alternate Homebrew LLVM compiler path removed; system AppleClang is the only supported macOS compiler.

**Namespace**
- `stats::` is now the primary namespace. `libstats::` remains as an alias (`namespace libstats = stats;`) for source compatibility, but all new code should use `stats::`.

**Analysis utilities extracted**
- Statistical analysis methods previously on distribution classes have moved to the `stats::analysis` namespace:
  - `GaussianDistribution::shapiroWilkTest` → `stats::analysis::gaussian::shapiroWilkTest`
  - `GaussianDistribution::kolmogorovSmirnovTest` → `stats::analysis::kolmogorovSmirnovTest`
  - `GaussianDistribution::andersonDarlingTest` → `stats::analysis::andersonDarlingTest`
  - `GaussianDistribution::kFoldCrossValidation` → `stats::analysis::kFoldCrossValidation<D>`
  - `GaussianDistribution::bootstrapParameterConfidenceIntervals` → `stats::analysis::bootstrapMeanCI<D>` / `stats::analysis::bootstrapMeanVarianceCI<D>`
  - All 16 distributions: `informationCriteria` → `stats::analysis::informationCriteria`
  - See MIGRATION_GUIDE.md for the complete mapping.

**`likelihoodRatioTest` signature change**
- `df` is now an explicit required parameter (position 4, before `alpha`).
- Old: `likelihoodRatioTest(data, restricted, unrestricted, alpha=0.05)`
- New: `likelihoodRatioTest(data, restricted, unrestricted, df, alpha=0.05)`
- Automatic df inference from parameter counts was removed (it was unreliable for same-type model comparison).

**KS/AD tests constrained to continuous distributions**
- `stats::analysis::kolmogorovSmirnovTest` and `andersonDarlingTest` now require `ContinuousDistribution` (C++20 concept). Passing a discrete distribution is a compile-time error. Use `chiSquaredGoodnessOfFitTest` for discrete distributions.

**Removed APIs**
- Strategy-suffix batch methods (e.g. `getProbabilityBatch`) removed; use the span-based `getProbability(span, span)` overload.
- `CROSS_PLATFORM` build type removed (replaced by unified `Strict` build type).
- `LIBSTATS_HAS_REQUIRES_EXPRESSIONS` CMake flag removed.
- `LibDistributionType` enum removed (`detail::DistributionType` is the canonical enum).

### Fixed

- **Thread safety (Batch 1)**: Gamma copy/move assignment locking; Poisson/Exponential atomic parameter invalidation; Binomial setter TOCTOU race; `cacheValidAtomic_` shadowing removed from derived classes.
- **Mathematical correctness (Batch 2)**: Gamma CDF duplication using live `detail::gamma_p`; Binomial batch NaN guards for p=0/p=1; Poisson quantile overflow (64-bit); Gaussian standardized-value stale cache rebuild.
- **Build system (Batch 3)**: `safe_xgetbv` AVX OS-support check; compiler minimum enforcement in CMake; `Threads::Threads` link for Linux; pkg-config private deps; CI workflow GCC 13; run_all_tests target.
- **AD p-value continuity (MC-6)**: Single monotone formula replaces two-segment piecewise with a jump discontinuity.
- **Gaussian CI variance estimator (MC-7)**: Bessel-corrected (n-1) variance used throughout when population variance is unknown.
- **Binomial MLE bias (MC-10)**: `fit()` uses method-of-moments n̂ = x̄²/(x̄−s²) instead of max(obs) as the n estimate.

### Changed

- `stats::analysis::andersonDarlingTest` p-value uses a single continuous exponential approximation, calibrated to the 5% critical value of the distribution-agnostic AD asymptotic distribution (Stephens 1974).
- `BinomialDistribution::fit()` uses method-of-moments estimation for n, falling back to max(obs) when data is overdispersed relative to Binomial.
- Version constants in `libstats.h` updated to 2.0.0.
- Include shim uses directory symlink on macOS/Linux (live updates, no cmake re-run required); flat copy with build-time refresh on Windows.
- `NOT noexcept` Doxygen warnings removed from all distribution headers; move constructors and assignment operators are `noexcept` throughout.
- **Distribution metadata table** (`include/core/distribution_meta.h`): new canonical `kDistributionMeta[]`
  constexpr array replaces all scattered per-site distribution registration. `consteval validateMetaOrdering()`
  enforces enum-index alignment at compile time. `distributionEnumName()` / `distributionDisplayName()`
  accessors replace incomplete switches in `performance_history.cpp` (was 6/16 cases — silent key collision
  bug) and `tool_utils.h` (was 9/16 cases). `system_inspector.cpp` hardcoded 5-type list replaced with
  metadata iteration.
- **`DistributionType` enum**: GEOMETRIC(16), LAPLACE(17), CAUCHY(18) appended; implementations pending.
- **`dispatch_thresholds.h`**: `ArchTable` replaced with `using ArchTable = std::array<ThresholdRow,
  kDistributionTypeCount>`; `parallelThresholdFromTable` replaces a 15-case switch with an array index
  lookup; all four `kXxx` tables extended with NEVER rows for the three new types.
- **Dispatch profiling infrastructure**: `summarize_dispatcher_profile.py` V→P crossover definition
  corrected to `min(PARALLEL, WORK_STEALING) < VECTORIZED` (was PARALLEL-only); `strategy_profile.cpp`
  batch grid updated; `capture_dispatcher_profile.sh` rewritten; `scripts/PROFILING_METHOD.md` added as
  canonical profiling procedure; kNeon (6 entries), kAvx2 (9 entries), kAvx (inferences) recalibrated;
  16 stale pre-v2.0.0 profile bundles removed.

- **API rationalization**: `CpuTier` enum (`include/platform/internal/cpu_tier.h`) collapses
  24 vendor-string cascades in platform_constants_impl.cpp. Intel CPU classifier functions
  (`is_sandy_ivy_bridge()` etc.) and redundant cache getters removed from `cpu_detection.h`.
  `empirical_cdf`, `calculate_quantiles`, `sample_moments`, `validate_fitting_data` promoted
  from `stats::detail::` to `stats::analysis::` (`statistical_utilities.h`). `getEntropy()`
  moved from `DistributionBase` to `DistributionInterface`; added to `AnyDistribution` concept.
  `numericalIntegration`, `newtonRaphsonQuantile`, `adaptiveSimpsonIntegration`,
  `betaI_continued_fraction` removed from `DistributionBase` (no callers). `isApproximatelyEqual()`
  parameter changed from `const DistributionBase&` to `const DistributionInterface&`.
  `DistributionValidator`, `ExtendedValidationError`, and 9 dead `detail::` functions removed
  from `distribution_validation.h`. `ComputationComplexity` enum and `complexityToString()`
  removed. Three orphaned performance constants removed.
- **Full dispatch threshold recalibration**: kAvx2 (Kaby Lake) and kNeon (M1) re-profiled with
  3-run standard + 3-run --large; Beta thresholds corrected from NEVER to real values on all
  three architectures; kAvx inferences rebased; kNone three-tier complexity split (2048/8192/16384).
- **Correctness suite**: 44 tests (up from 43); new `test_statistical_utilities` and
  `test_discrete_analysis` added; 9 enhanced test files updated to span+PerformanceHint API;
  stale NaN/kurtosis/Bootstrap assertions corrected.

### Fixed (continued)

**Quantile inversion bugs** — found by the new `quantile_accuracy` tool; all pre-existing:
- **`erf_inv` Moro central-region variable substitution** (`math_utils.cpp`): the polynomial was
  evaluated at `z = a²` instead of the correct `z = (a/2)²`, producing an initial estimate of ~2.8
  instead of ~0.48 for `a ≈ 0.5`. This caused Halley's method to diverge over 48 consecutive grid
  points (p ∈ [0.204, 0.252]), propagating incorrect quantiles to Gaussian, LogNormal, and StudentT.
  Fix: use `y = a/2` and multiply by `1/√2` to convert Φ⁻¹ to erf_inv.
- **`GammaDistribution::computeQuantile` Wilson-Hilferty failure** (`gamma.cpp`): for α > 1 at
  very small p the Wilson-Hilferty cube is negative. Clamping to NEWTON_RAPHSON_TOLERANCE (1e-10)
  caused the first Newton step to produce x ≈ 5×10⁶, after which the PDF underflowed and the
  solver exited with the wrong answer (34 failures for Gamma(α=2), propagating to ChiSquared(k=4)).
  Fix: detect negative WH result and substitute the small-p asymptotic
  `x ≈ (p · Γ(α+1))^(1/α) / β`; added bisection fallback when PDF underflows mid-iteration.
- **`inverse_beta_i` Newton oscillation for small/large p** (`math_utils.cpp`): the normal
  approximation initial estimate goes negative (or very small positive) for p near the tails of
  Beta(a,b) when the mean is far from 0. After clamping to 1e-8, Newton-Raphson oscillated
  between the two boundary sentinels (1e-10 and 1−1e-10) and never converged (60 failures for
  Beta(2,3)). Fix: when normal approximation ≤ 0 use the tail asymptotic
  `x ≈ (p·a·B(a,b))^(1/a)`; for p < 0.1 take `max(normal, asymptotic)` to prevent starting below
  the reliable estimate even when the normal approximation is small-but-positive.

**Tools audit fixes:**
- `cpp20_features_inspector`: execution-policy detection tested `std::execution::seq` (a
  compile-time constant that cannot throw) inside a `try/catch`, then set all three of `has_par`,
  `has_par_unseq`, `has_unseq` to `true` simultaneously — actively misreporting `par` and
  `par_unseq` as available on platforms without TBB. Replaced with per-policy `#ifdef` checks
  using `__cpp_lib_parallel_algorithm` and `__cpp_lib_execution`.
- `parallel_batch_fitting_benchmark`: `--threads N` flag was parsed and stored in `config.num_threads`
  but never forwarded to `parallelBatchFit()` (which takes no thread-count argument). Flag removed.
- `parallel_correctness_verification`: all six `Dist::create()` no-argument calls replaced with
  explicit documented parameters via a `createTestDistribution<Dist>()` helper.
- `simd_verification`: `[[maybe_unused]] LARGE_TEST_SIZE` stub and `prim_scalar`/`prim_simd`
  accumulators (accumulated but never read) removed. String-find tolerance dispatch
  (`find("Gaussian")` etc.) replaced with an exact-match `kToleranceTable[]`.
- `strategy_profile`: `--large` help text said "1M and 2M" but adds four sizes (750K, 1M, 1.5M, 2M).
- `system_inspector`: 3 back-to-back duplicate `using namespace stats::detail` declarations removed.

**Test suite audit fixes:**
- Six basic test files (Gaussian, Exponential, Gamma, Discrete, Poisson, Uniform) had empty
  `start/end` timing pairs for the "traditional" baseline in Test 6, leaving `*_traditional`
  vectors as zero-initialized. The correctness check comparing batch output to zeros always
  printed `❌ Large batch auto-dispatch results differ from traditional methods`.
  All six fixed with proper scalar loops.
- `test_lognormal_enhanced.cpp` `VectorizedSpeedup` was a complete no-op: `out` and `scalar_out`
  were never populated, so the `ASSERT_NEAR` compared 0.0 vs 0.0 for all 50,000 elements.
  Fixed with actual FORCE_VECTORIZED and FORCE_SCALAR batch calls.
- `TestInfrastructure` class in `tests.h` declared 7 static methods with no `.cpp` implementation,
  forming a link-error trap if `QUICK_BENCHMARK_COMPARE` macro was ever expanded. Class and macro
  removed. Dead `test_common.h` (no file included it) deleted.
- Three conflicting `approxEqual` implementations with different semantics removed from
  `fixtures.h`; canonical `nearly_equal(a, b, tol=1e-10)` with relative-error formulation added
  to `constants.h`.
- 10 newer-style basic test files had a VECTORIZED-vs-SCALAR correctness check that always passed
  trivially (large_vec / scl_out were never populated). Fixed by the `runBatchTests` template.

**Tools added to all 16 distributions** (were previously limited to 6):
- `parallel_batch_fitting_benchmark`: LogNormal, Pareto, Weibull, Rayleigh, VonMises, Binomial,
  NegBinomial, Beta, ChiSquared, StudentT added with sample generators using `sample()`.
- `parallel_correctness_verification`: same 10 distributions added with explicit `create()` params
  and domain-appropriate input ranges for each distribution type.

### Added

**New distributions (Geometric, Laplace, Cauchy — 2026-06-28):**
- **GeometricDistribution** — Geo(p), discrete, support {0,1,2,...}; delegates to
  NegativeBinomial(r=1, p). PMF(k)=p(1-p)^k; closed-form quantile; MLE: p̂=1/(1+x̄).
- **LaplaceDistribution** — Laplace(μ, b), continuous, standalone (no delegation).
  PDF=(1/2b)exp(-|x-μ|/b); four-step SIMD pipeline (scalar_add→fabs→scalar_multiply→vector_exp);
  MLE: μ̂=median (O(n log n)), b̂=MAD; closed-form quantile and all moments.
- **CauchyDistribution** — Cauchy(x₀, γ), continuous; delegates to StudentT(ν=1) via
  z=(x-x₀)/γ transform. getMean/getVariance/getSkewness/getKurtosis return NaN (moments undefined);
  getMedian()=getMode()=x₀; getEntropy()=log(4πγ); closed-form quantile=x₀+γ·tan(π(p-0.5));
  MLE: median/IQR seed + 20 Fisher-scoring iterations on the Cauchy score equations.
- All three are fully integrated: 5 tools, integration workflow NaN test, 47/47 correctness tests pass.
- Commits: 64eeedc (Geometric), 04e187e (Laplace), 662e4a3 (Cauchy).

**Test infrastructure:**
- `tests/include/basic_test_runner.h`: `BasicDistConfig` struct and `runBatchTests<Dist>()` /
  `runErrorTests()` template functions. Tests 6 and 8 in all 16 basic test files now use the
  shared template, eliminating ~1500 lines of copy-paste and ensuring the large-batch correctness
  check is always a real scalar-vs-batch comparison.
- `tests/include/enhanced_test_suite.h`: `DistTraitsDefaults`, `DistTraits<T>` specialisation
  template, and `DistributionEnhancedTest<T>` typed fixture with four `TYPED_TEST_P` patterns:
  `LogPDFConsistency`, `BatchMatchesScalar`, `QuantileRoundTrip` (continuous only, skipped for
  discrete via `GTEST_SKIP()`), and `InvalidParameters`. All 16 enhanced test files have
  `DistTraits<T>` specialisations and `INSTANTIATE_TYPED_TEST_SUITE_P` calls, adding 64 additional
  typed test cases that run within the existing 44 CTest targets.

**New tools** (`tools/`):
- `quantile_accuracy`: verifies `CDF(getQuantile(p)) ≈ p` across a 1000-point grid from 0.001 to
  0.999 plus near-boundary p ∈ {1e-3, 1e-4, 1e-5, 1e-6} for all 16 distributions. Discrete
  distributions use the floor-property check `CDF(Q(p)) ≥ p`. Analogous to `simd_verification`
  for PDF/LogPDF/CDF. First run immediately identified the three quantile bugs above.
- `parameter_recovery_benchmark`: runs `fit()` at n ∈ {25, 50, 100, 250, 500, 1000, 2500} with
  M=100 replicates for 10 representative distributions, reporting `getMean()` / `getVariance()`
  bias and RMSE vs. true values. Answers: "what sample size gives stable MLE estimates?"
  Supports `--quick` for a fast 3-size preview.
- `threshold_validator`: reads a `strategy_profile` CSV and compares measured S→V crossovers
  against compiled `parallelThresholdFromTable()` values. Reports MATCH / UPDATE↑ / UPDATE↓ /
  ADD THRESH / SET NEVER? per (distribution, operation) row. Closes the profiler→header
  recalibration feedback loop.

**New and updated examples** (`examples/`):
- `logpdf_and_likelihood_demo.cpp` (new): first example demonstrating `getLogProbability()` as an
  actual API call. Covers scalar and batch LogPDF, log-likelihood computation, underflow avoidance
  for n > ~150, model comparison, and fit-and-score anomaly scoring.
- `distribution_families_demo.cpp`: expanded from 9 to all 16 distributions. LogNormal, Weibull,
  Pareto, Rayleigh added to Family 2 (positive-support); Binomial and NegativeBinomial added to
  Family 4 (discrete); VonMises added as Family 5 (circular). Footer corrected from the wrong
  "14 distributions across 6 families" to "16 distributions across 5 families".
- `basic_usage.cpp`: added `getEntropy()` call to the properties section; added Section 9
  "End-to-End: Fit → Validate → Score" demonstrating the most common real-world workflow.
- `performance_learning_demo.cpp` renamed to `performance_dispatch_demo.cpp`: removed inaccurate
  "adaptive learning from execution history" header claim. Added `demonstrate_forced_strategies()`
  showing FORCE_SCALAR / FORCE_VECTORIZED / FORCE_PARALLEL with correctness verification.
  Expanded dispatcher demo to show per-distribution threshold differences (Gaussian PDF vs.
  Exponential PDF vs. Binomial CDF) across the same batch sizes.
- `parallel_execution_demo.cpp`: added `demonstrate_parallel_batch_fit()` with sequential vs.
  parallel comparison on 50 Gaussian and 50 Exponential datasets. Previously the file never called
  any distribution batch operation despite its name.

### Changed (continued)

- **v2 architecture audit cleanup** (`DistributionBase::validate()`): KS/AD tests now skip for
  discrete distributions (returning NaN stats + recommendation to use `chiSquaredGoodnessOfFitTest`).
  `DistributionInterface` gains `getMedian()` with NaN default; 14 concrete `getMedian()` overrides
  added. Orphaned Section 14 Doxygen blocks removed from all 16 distribution headers. Catalina
  concept-syntax fallback (`LIBSTATS_NEEDS_CATALINA_CONCEPT_SYNTAX_FALLBACK`) removed from
  `utility_common.h` and `math_utils.h`. `constants_bridge.h` deleted (zero includes). Prominent
  `NOT YET WIRED` warning added to `PerformanceHint::thread_count` documentation.
- **AGENTS.md**: `Creating New Distributions` checklist expanded from 5 vague steps to 6 precise
  steps documenting every required element: mandatory header members (`kDistributionType`,
  `kIsDiscrete`, noexcept moves, `parallelBatchFit()`), all pure-virtual overrides, the new test
  infrastructure (`basic_test_runner.h`, `enhanced_test_suite.h`, `DistTraits<T>`), all four
  CMakeLists.txt registration locations, the `using Dist = DistDistribution` type alias in
  `libstats.h`, and post-implementation dispatch profiling via `strategy_profile` + `threshold_validator`.
  Test count corrected from stale "23" to "44 CTest targets".

### Validation

- 44/44 correctness tests pass on Kaby Lake AVX2+FMA and Mac Mini M1 NEON.
  Asus TUF A16 (AVX-512): pending re-run of correctness suite (2 new test files added after
  Asus validation; kAvx512 threshold values unchanged so no regressions expected).
- `quantile_accuracy` tool: 26/26 test cases PASS across all 16 distributions (0 FAIL);
  three pre-existing quantile inversion bugs fixed as a result of first tool run.

### Fixed (audit remediation)

**Thread safety — TOCTOU (time-of-check to time-of-use) in cache locking:**
- All 19 distributions' scalar probability methods (`getProbability`, `getLogProbability`,
  `getCumulativeProbability`, `getMean`, `getVariance`, `sample`, etc.) used a double-checked
  locking pattern with a gap between `ulock.unlock()` and `lock.lock()` where a concurrent
  setter could change parameters and invalidate the cache. All scalar methods now snapshot
  cached fields under the still-held unique_lock (early-return pattern) eliminating the gap.
- All 9 Gaussian batch lambdas (PDF/LogPDF/CDF × SIMD/Parallel/WorkStealing) and the
  Binomial parallel batch lambda had the same gap; converted to scope-block snapshot pattern.

**M-6 (const_cast fully resolved):**
- `updateCacheUnsafe()` is `const noexcept`; `const_cast` in batch lambdas was always
  unnecessary. ~111 instances across `gaussian.cpp` (original P1-8 fix caught 3; 108 more
  in 14 other distribution batch lambdas were introduced by TOCTOU agents) all removed.

**5 no-op tests fixed** (audit found 4; a 6th was found and fixed):
- `BinomialEnhancedTest::VectorizedEqualsScalar` and `::ParallelBatchCorrectness`,
  `NegativeBinomialEnhancedTest::VectorizedEqualsScalar` and `::ParallelBatchCorrectness`,
  `VonMisesEnhancedTest::ParallelBatchCorrectness` — output vectors were never populated;
  tests compared zero-vs-zero trivially. All now call real FORCE_VECTORIZED/FORCE_PARALLEL
  dispatch paths with correctness assertions.

**Numerical correctness:**
- `LogSpaceOps::precomputeLogMatrix`: SIMD path called `vector_log` (returns NaN for negative
  inputs); scalar path called `safeLog` (returns −∞). Post-process NaN→−∞ added so both paths
  agree for zero-probability transitions in HMM-style log-space arithmetic.
- `inverse_chi_squared_cdf` bisection upper bound `df + 10√df` too small for extreme p (> 0.9999).
  Iterative doubling loop added to both bisection sites.
- `VonMisesDistribution::getCumulativeProbability`: fixed 512-step trapezoidal rule losing accuracy
  at high κ. For κ > 50 uses normal approximation CDF(v) ≈ Φ((v−μ)√κ); moderate κ scales step
  count with max(512, 64√κ).
- `openmp_reduce` hardcoded `reduction(+:result)` so non-additive `BinaryOp` arguments (multiply,
  min, max) silently produced wrong answers. Replaced with manual per-thread partials.
- `ParetoDistribution::getQuantile`: pre-lock early exit for `p == 0.0` read `scale_` without
  holding any lock. Shared lock now acquired before member access.

### Added (audit remediation)

**`Result<T>` redesigned as discriminated union:**
- `Result<T>` changed from aggregate struct to `class` backed by `std::variant<T, ErrorInfo>`.
  `makeError()` no longer constructs `T` at all — only `ErrorInfo` (code + message) is stored
  on the error path. Equivalent to C++23 `std::expected<T, E>` in C++20.
- Public fields removed; method API: `*result` / `result.unwrap()` (value), `result.errorCode()`,
  `result.message()`. `unwrap()` has lvalue/const-lvalue/rvalue overloads. See MIGRATION_GUIDE.md.

**New entropy implementations:**
- `DiscreteDistribution::getEntropy()`: exact H = log(n) nats where n = b − a + 1.
- `PoissonDistribution::getEntropy()`: exact PMF summation for λ ≤ 100; Stirling asymptotic
  H ≈ ½ log(2πeλ) − 1/(12λ) for λ > 100.

**New tools:**
- `tools/toctou_validator`: concurrent writer/reader race stress test for all 19 distributions.
  Detects HARD violations (NaN/negative/CDF-out-of-bounds) and MIXED violations (PDF value
  inconsistent with all known-valid parameter sets). Exit code 0 = clean, 1 = violations.
- `tools/copy_move_stress`: concurrent copy/move correctness and throughput tool replacing the
  retired `test_copy_move_stress` (which had a hardcoded 5-second timer, no GTest assertions,
  and only covered 16 of 19 distributions). Configurable `--duration-ms`/`--threads`.
  All 19 distributions. Result column is primary; copy rate is diagnostic.

**Other improvements:**
- `LIBSTATS_PREFER_PLATFORM_THREADING` CMake option: when ON with GCD (macOS) or WTP (Windows)
  active, suppresses OpenMP to prevent two independent thread pools over-subscribing the CPU.
- All 19 `getDistributionName()` return values normalised to PascalCase display names from
  `kDistributionMeta` (14 returned `XxxDistribution`, 1 returned `DiscreteUniform`).
- `LogSpaceOps::initialize()` no-op removed along with `LogSpaceInitializer` RAII class and
  `globalLogSpaceInit` static (lookup table it initialised was removed years earlier).
- `LIBSTATS_LIKELY`/`LIBSTATS_UNLIKELY` macros replaced with direct C++20 `[[likely]]`/
  `[[unlikely]]` attributes in `math_utils.h`; macro definitions removed from `utility_common.h`.
- Vestigial `include/common/distribution_platform_common.h` deleted; all 19 distribution headers
  updated to remove the include.
- Doxyfile.in: MathJax 3 CDN enabled, `WARN_NO_PARAMDOC=YES`, `DOT_NUM_THREADS=4`.
- `forward_declarations.h`: Geometric/Laplace/Cauchy forward declarations and type aliases added;
  stale `LibDistributionType` tombstone comment removed.

### Validation

- 46/46 correctness tests pass on Kaby Lake AVX2+FMA and Mac Mini M1 NEON.
  (Test count reduced from 47: `test_copy_move_stress` retired; `test_copy_move_fix` extended
  with compile-time `static_assert` noexcept guards for all 19 distributions.)
- `toctou_validator`: 1,416,531 concurrent reads, 0 violations across all 19 distributions.
- Asus TUF A16 (AVX-512): re-validation required after audit remediation.

---

## [1.5.3_1] - 2026-06-30

### Fixed
- **Linux/TBB transitive linkage hotfix**: `libstats_static` and `libstats_shared`
  now link TBB publicly when `LIBSTATS_HAS_TBB` is enabled. GCC/libstdc++ parallel
  STL backends can route `std::execution` algorithms through TBB, so consumers that
  call parallel algorithms need the TBB dependency propagated transitively. Modern
  CMake `TBB::tbb` is preferred; pkg-config libraries remain a fallback.
- Removed the broken test-only `${TBB_LIBRARIES}` link path. Tests now inherit TBB
  through `libstats_static`, matching downstream consumers.

### Validation
- v1.5.3 smoke build: `cmake -S . -B build-v153-smoke -DLIBSTATS_BUILD_TESTS=OFF
  -DLIBSTATS_BUILD_TOOLS=OFF -DLIBSTATS_BUILD_EXAMPLES=OFF` and
  `cmake --build build-v153-smoke --target libstats_static --parallel`.

---

## [1.5.3] - 2026-06-20

### Fixed

- **BF-1**: Remove incorrect `noexcept` specifier from `UniformDistribution` move constructor; the `@warning` comment directly contradicted the specifier, risking `std::terminate` on lock acquisition failure.
- **BF-2**: Version constants frozen at v1.2.0 corrected to v1.5.3; `CMakeLists.txt` project `VERSION` bumped to 1.5.3.
- **BF-3**: Type aliases (`Gaussian`, `Normal`, `Exponential`, …) moved inside the `LIBSTATS_FULL_INTERFACE` guard; using them on incomplete types caused confusing linker errors on first use.
- **BF-4**: `libstats-config.cmake.in` target names corrected (`libstats::static` → `libstats::libstats_static`) to match CMake-exported names at install time.

### Changed

- **Deprecation sweep**: Added `[[deprecated(...)]]` to all 48 `*WithStrategy` batch methods (16 distributions), `getBatchProbabilities`/`LogProbabilities`/`CumulativeProbabilities`/`Quantiles`, `getKLDivergence`, `MemoryPool`, `SmallVector`, `StackAllocator`, `simd_vector`, and `refineWithCapabilities`. These APIs will be removed in v2.0.0.
- **VonMises**: Added `getMedian()` (= `getMu()`; symmetric distribution). Replaced stale `vector_cos` absence comments with accurate description of the 4-step SIMD pipeline (added in v1.4.0). Renamed `*BatchImpl` → `*BatchUnsafeImpl` for naming convention alignment.
- **CI**: Fixed swallowed AVX-512 compilation failures; updated `clang-format`/`clang-tidy` from version 15 to 17.

### Validation

- 39/39 correctness tests pass on Kaby Lake AVX2+FMA.

---

## [1.5.2] - 2026-06-19

### Fixed
- **C-1 (`gammaQ` infinite recursion — critical)**: `gammaQ` was implemented as
  `1 - gammaP(a, x)`, causing infinite mutual recursion for `x >= a + 1` and
  terminating via `std::terminate` (both functions are `noexcept`). Replaced with a
  standalone Legendre continued-fraction expansion (Lentz's algorithm). Every
  distribution whose CDF uses the regularised incomplete gamma function — Gamma,
  Chi-Squared, and Poisson — was affected for moderate-to-large observations.
  Added `gammaQuantile(a, p)` (bisection on `gammaP`) as a protected static helper.
- **C-2 (`bayesianCredibleInterval` — critical)**: the `credibility_level` parameter
  was ignored; the function always returned bounds computed with a hardcoded `z = 1.5`.
  Fixed to compute an equal-tailed interval from the exact Gamma posterior via
  `gammaQuantile / post_rate`.
- **N-1 (`safe_log(+inf)`)**: returned `DBL_MAX` instead of `+inf`, misleading
  downstream `std::isinf()` checks. Now returns `+inf`.
- **N-2 (`safe_exp` underflow)**: returned `MIN_PROBABILITY` (1e-300) instead of
  `0.0` for inputs that underflow. IEEE 754 underflow to zero is correct, not an
  error. Both the early guard and the post-`exp` check now return `0.0`.
- **N-3 (`betaI_continued_fraction`)**: the FPMIN guard on `c` fired after
  `aa / c` was already computed, allowing a near-zero `c` from a prior iteration
  to produce `aa / 1e-30 ≈ 1e+30`. Guard now fires before the division.
- **T-1 (`recordPerformance` race)**: `min_time_ns` / `max_time_ns` were updated
  with separate load and store operations on `std::atomic<uint64_t>`, allowing two
  racing threads to silently overwrite each other's result. Replaced with
  compare-exchange loops.
- **T-2 (`WorkStealingPool` destructor)**: destructor set `shutdown_ = true` before
  draining queued tasks. In-flight tasks were abandoned and any `std::future` for
  a dropped task blocked forever. Destructor now calls `waitForAll()` first.
- **T-4 (`GaussianDistribution` copy constructor)**: `DistributionBase(other)` ran
  in the initializer list without holding `other.cache_mutex_`, leaving a window
  where a concurrent `fit()` or `invalidateCache()` could race with the base-class
  copy. Now default-constructs the base class and copies all fields under
  `shared_lock(other.cache_mutex_)`.
- **T-5 (`GammaDistribution` copy constructor)**: acquired `unique_lock` on the
  source for a read-only operation. Changed to `shared_lock`.
- **Q-2 (Newton-Raphson derivative guard)**: replaced `break` with `return x` when
  the derivative is near zero, making the hard-stop intent explicit and avoiding
  the useless remaining iterations.

### Changed
- **Q-1 (`ConvergenceDetector`)**: `history_` changed from `std::vector<double>` to
  `std::deque<double>`; `erase(begin())` replaced with `O(1)` `pop_front()`.
- **A-4 (`RecoveryStrategy`)**: removed the `#undef STRICT/GRACEFUL/ROBUST/ADAPTIVE`
  block (enum values are already renamed to `StrictMode` etc.; no macro names
  conflict). Converted from unscoped to `enum class`.
- **A-2 (`result_of_t`)**: consolidated three identical definitions into a single
  canonical `include/platform/internal/type_traits.h`.
- **A-3 (`parallelTransform`)**: replaced `check_finite(static_cast<double>(size))`
  with a `size == 0` early-return. `size_t` is always finite; the cast was
  semantically wrong and lost precision above 2⁵³.
- **Q-3 (WorkStealingPool startup timeout)**: replaced reuse of
  `MAX_DATA_POINTS_FOR_SW_TEST` (a Shapiro-Wilk sample-size bound) with a named
  `THREAD_STARTUP_TIMEOUT_MS = 5000` local constexpr.
- **A-1 (`LogSpaceOps::initialize`)**: guarded with `std::call_once` to make
  repeated calls from multiple translation units idempotent.
- **F2 (namespace pollution)**: removed dead `using std::shared_lock/shared_mutex/
  unique_lock` from `distribution_common.h`. All distribution `.cpp` files already
  use `std::` qualification.
- **F3 (`Thresholds` struct)**: distribution-specific threshold fields marked
  `[[deprecated]]`; doc comment added pointing to `dispatch_thresholds.h` as the
  authoritative source. Fields are not read by `selectStrategy()`.
- **F4 (`LibDistributionType`)**: removed unused enum from `forward_declarations.h`.
  It was a duplicate of `detail::DistributionType` with no callers.
- **F5 (`PerformanceDispatcher::SIMDArchitecture`)**: enum and related methods
  `detectSIMDArchitecture` / `createForArchitecture` marked `[[deprecated]]`. Both
  already delegate to `SIMDPolicy::Level`; the local enum is legacy scaffolding.

### Documentation
- `CachedProperty<T>`: explicit `@warning Not thread-safe` Doxygen annotation.
  Use only within `ThreadSafeCacheManager` locks.
- `ThreadSafeCacheManager`: documents the intentional dual-flag pattern
  (`cache_valid_` + `cacheValidAtomic_`) and the v2.0.0 consolidation plan.

### Validation
- 39/39 correctness tests pass on Kaby Lake AVX2+FMA (primary dev machine).
  Multi-machine validation pending PR merge.

---

## [1.5.1] - 2026-06-16

### Fixed
- `#include <pair>` → `#include <utility>` in `statistical_utilities.h` (no standard header `<pair>`)
- `shouldUseSIMDBatch()` now delegates to `SIMDPolicy::shouldUseSIMD()` instead of hardcoded threshold 32
- Removed dead `withCachedParameters` template from `dispatch_utils.h` (no callers; contained an unsafe lock-free window)
- Removed stale commented-out `DistributionCacheAdapter` block from `distribution_base.h`
- Formalized `arch::simd` compatibility aliases in `simd.h` — replaced `using namespace` with explicit declarations; removed "temporary" labels from de-facto permanent API surface
- Added `/utf-8` MSVC compile flag to silence C4566 for Unicode literals in tool sources
- `simd_verification`: `verifyVectorOp` now reports **relative** error for VectorExp and VectorLog
  (`max_rel=`) rather than absolute diff, which was meaningless at output magnitudes like
  `exp(500)~5e+217` (a sub-ULP result appeared as `max_diff=3.0e+197`). Pass/fail logic unchanged.

### Performance
- Dispatch table expanded to all 16 distributions: `kNeon`, `kAvx`, `kAvx2`, and `kAvx512` now
  include calibrated entries for LogNormal, Pareto, Weibull, Rayleigh, VonMises, Binomial, and
  NegativeBinomial. Previously these distributions fell through to `NEVER`. Thresholds derived from
  two Release-mode profiling bundles per architecture captured on `fix/audit-remediation`.

### Tests
- `test_performance_dispatcher`: large-batch strategy assertion is now threshold-aware, so it stays
  valid after table recalibrations; `minimal_latency()` thread-count expectation corrected
  (`std::nullopt`, not `1`)
- `test_von_mises_enhanced`: tolerances relaxed to `1e-10` to match `vector_cos` AVX-512 absolute
  error floor (~6e-11)

### Validation
- 39/39 correctness, 61/61 `simd_verification` on Kaby Lake AVX2+FMA, Mac Mini M1 NEON, Asus TUF A16 AVX-512
- 38/38 correctness, 61/61 `simd_verification` on Ivy Bridge AVX (macOS Catalina; `test_work_stealing_pool` skipped)

### Deprecation
- **v1.5.x are the last releases validated on macOS 10.15 Catalina and Ivy Bridge hardware.**
  v2.0.0 will set the minimum macOS to 13 Ventura.

---

## [1.5.0] - 2026-06-15

### Performance
- **AVX2+FMA native exp/log** (Phase 1, Kaby Lake): `vector_exp_avx2` and `vector_log_avx2`
  replace AVX-delegation stubs with SLEEF-inspired FMA Horner polynomial (< 1 ULP).
  `vector_cos_avx2` replaces AVX delegation with FMA Horner. Kaby Lake primitive speedups:
  VectorExp 3.4x, VectorLog 1.7x, VectorCos 4.9x.
- **High-accuracy `vector_erf`** (Phase 2, all x86 backends): replaced Abramowitz & Stegun
  7.1.26 (~1.5×10⁻⁷ max error) with musl libc four-region rational polynomial (< 1 ULP;
  measured max error ~2.2×10⁻¹⁶). `vector_erf_avx` uses mul+add (−mavx only);
  `vector_erf_avx2` uses `_mm256_fmadd_pd`; `vector_erf_sse2` uses `__m128d`.
  Gaussian CDF SIMD error: 6.97×10⁻⁸ → ~0. Kaby Lake VectorErf: 2.5x.
- **AVX-512 native transcendentals** (Phase 4, Asus TUF A16 Zen 4): `vector_exp_avx512`,
  `vector_log_avx512`, and `vector_erf_avx512` replace AVX 4-wide delegation with native
  `__m512d` 8-wide polynomial implementations. No SVML or MKL dependency.
  - `vector_exp_avx512`: SLEEF range-reduction + 10-term FMA Horner; 2^n scaling via
    `_mm512_cvtpd_epi32` → `_mm512_cvtepi32_epi64` → shift (AVX-512F only, no DQ required).
    Speedup: 1.9x → 5.0x.
  - `vector_log_avx512`: SLEEF xlog_u1 2·atanh series + FMA Horner; exponent extraction
    via `_mm512_srli_epi64` (AVX-512F); `_mm512_cvtepi64_pd` for int64→double (AVX-512DQ,
    present on Zen 4). Speedup: 1.8x → 3.9x.
  - `vector_erf_avx512`: musl four-region rational polynomial + FMA Horner; `__mmask8`
    blends; sign via `_mm512_and/or_pd` (AVX-512DQ); calls `vector_exp_avx512` for erfc.
    Speedup: 0.7x → 1.3x.
  - Asus TUF A16 distribution geomeans: PDF 4.8x, LogPDF 5.1x, CDF 2.2x.
- **NEON native transcendentals** (Phase 3, Mac Mini M1): `vector_exp_neon`
  (SLEEF FMA Horner, < 1 ULP), `vector_log_neon` (SLEEF atanh series, < 1 ULP),
  `vector_erf_neon` (ARM glibc `erf_advsimd` algorithm: 769-entry table of
  `{erf(k/128), 2/sqrt(π)·exp(-(k/128)²)}` + 5-term Taylor correction, ~2.29 ULP).
  `vector_erf_neon` deliberately diverges from the musl rational polynomial used by
  all x86 backends: the table approach eliminates the recursive exp call, yielding
  8.0x vs 0.9x for the pure-polynomial version. Gaussian CDF: 2.2x → 13.9x.
  Key implementation note: derive `shift_u` via `vreinterpretq_u64_f64(shift)` —
  hardcoding `0x4168000000000000` (which is 12582912.0, not bits(2⁴⁵)) causes segfaults.
  All three use `vfmaq_f64` FMA Horner; exp/log also use `vcvtq_s64_f64` for
  direct int64↔double conversion (no store/reload needed on aarch64).
  M1 distribution geomeans: PDF 5.9x, LogPDF 7.3x, CDF 3.1x.
  Primitive ops: VectorExp 2.1x, VectorLog 1.8x, VectorErf 8.0x, VectorCos 3.0x.
  Table generator: `scripts/gen_neon_erf_table.py`. See Issue #33 for a proposed
  cross-architecture experiment (table+Taylor vs SLEEF polynomial on AVX2/AVX-512).

### Tests
- `simd_verification` coverage: added `testVonMisesDistribution()` and
  `testPrimitiveVectorOps()` (VectorExp/Log/Erf/Cos); 54 → 61 tests.
- `simd_verification` reporting: replaced single composite speedup with per-op-type
  geometric means (PDF/LogPDF/CDF) and per-primitive individual rows.
- Erf accuracy regression: 10,000 random inputs in [−4, 4] assert
  `|vector_erf(x) − std::erf(x)| ≤ 1×10⁻¹²`. `TOLERANCE_ERF_APPROX` tightened from
  `~1.5×10⁻⁷` to `1×10⁻¹³`.

### Data
- Asus TUF A16 dispatcher profiling bundle (post-Phase 4):
  `data/profiles/dispatcher/2026-06-14T20-36-11Z_windows-x86_64_v1.5-avx512-transcendentals_sha-14bf1ba/`
- Mac Mini M1 dispatcher profiling bundle (post-Phase 3):
  `data/profiles/dispatcher/2026-06-14T23-29-58Z_darwin-arm64_v1.5-neon-transcendentals_sha-5455778/`
  Notable finding: Gaussian CDF VECTORIZED wins at all batch sizes up to 500k (no
  crossover to PARALLEL), a direct result of the table-based erf achieving 13.9x
  over scalar. Phase 5 NEON threshold recalibration should reflect this.
- `include/core/dispatch_thresholds.h`: `kAvx512` annotated as stale (calibrated pre-Phase 4);
  Phase 5 will rederive from the Phase 4 bundle. Measurement resolution caveat added:
  profiler resolution floors at ~0.1–0.2 µs; crossovers derived from batch sizes < 64 are
  unreliable and should be clamped to ≥ 64 when recalibrating.

### Changed
- **Dispatch threshold recalibration** (Phase 5): all four `ArchTable` entries in
  `include/core/dispatch_thresholds.h` updated from v1.5.0 profiling bundles.
  Notable architectural shifts:
  - NEON: Gaussian CDF threshold 10000 → NEVER (table erf 8.0x makes VECTORIZED
    unbeatable at all tested batch sizes; M1 GCD overhead proportionally high).
  - AVX2+FMA: Gaussian PDF 50000 → 100000; StudentT PDF 100000 → 250000
    (FMA exp widened the SIMD competitive window).
  - AVX-512: Exponential PDF 50000 → NEVER; StudentT PDF/LogPDF → NEVER
    (8-wide native exp eliminated the throughput bottleneck); Gaussian PDF 100000 → 500000.
  - AVX: Gaussian CDF 20000 → 50000 (heavier musl erf per element; SIMD competitive longer).
  < 64 floor rule applied throughout; sub-64 crossovers from GCD-overhead noise clamped.

### Validation
- 39/39 correctness, 61/61 `simd_verification` — Kaby Lake AVX2+FMA:
  PDF 8.0x, LogPDF 9.6x, CDF 3.3x; VectorExp 3.4x, VectorLog 1.7x, VectorErf 2.5x, VectorCos 4.9x.
- 39/39 correctness, 61/61 `simd_verification` — Asus TUF A16 AVX-512:
  PDF 4.8x, LogPDF 5.1x, CDF 2.2x; VectorExp 5.0x, VectorLog 3.9x, VectorErf 1.3x, VectorCos 8.5x.
- 39/39 correctness, 61/61 `simd_verification` — Mac Mini M1 NEON:
  PDF 5.9x, LogPDF 7.3x, CDF 3.1x; VectorExp 2.1x, VectorLog 1.8x, VectorErf 8.0x, VectorCos 3.0x.
- 38/38 correctness (1 skipped), 61/61 `simd_verification` — Ivy Bridge AVX (macOS Catalina):
  PDF 5.6x, LogPDF 6.0x, CDF 2.6x; VectorExp 2.2x, VectorLog 1.3x, VectorErf 1.7x, VectorCos 11.0x.

### Deprecation Notices
- **macOS Catalina (10.15) support is deprecated as of v1.5.0** and will be removed in
  a future v2.0.0 release. v1.5.0 is the last version that will be validated on
  macOS 10.15 / Ivy Bridge hardware. Rationale:
  - macOS 10.15 is end-of-life; the upcoming macOS 27 release will cause Homebrew to
    drop Catalina support entirely, eliminating the toolchain maintenance path.
  - The Catalina-specific CMake guards (`CROSS_PLATFORM` build type, Homebrew LLVM
    fallback detection, `LIBSTATS_HAS_REQUIRES_EXPRESSIONS` gating) add complexity
    that is disproportionate to the remaining user base on hardware this old.
  - This aligns with libhmm, which dropped macOS < 13/Ventura support in v4.0.
  - **Minimum macOS from v2.0.0:** macOS 13 Ventura (Apple Clang 14+).

---

## [1.4.0] - 2026-06-14

### Added
- `vector_cos` — vectorised cosine across all five SIMD backends (AVX, AVX2, SSE2,
  NEON, AVX-512). Two-step range reduction (reduce to [−π, π], then to [−π/2, π/2]
  with sign tracking) followed by a 7-term Horner Taylor polynomial; max error ≈
  1×10⁻¹⁰. AVX-512 uses native 8-wide `_mm512_roundscale_pd` + `_mm512_fmadd_pd`
  (no SVML dependency, unlike `vector_exp`/`vector_log`/`vector_erf`). SSE2 uses
  the magic-number rounding trick (`6755399441055744.0 = 2^52+2^51`) to avoid the
  SSE4.1-only `_mm_round_pd`.

### Changed
- **SIMD dispatch table** (closes #22): replaced 11 repeated 5-tier dispatch chains
  in `simd_dispatch.cpp` with a single `VectorOps::DispatchTable` struct populated
  once at startup by `makeDispatchTable()`. Each public method is now a 2-line size
  check + table call. Adding a new SIMD tier or op requires editing one function.
  Net: −385 lines, +157 lines.
- **VonMises LogPDF/PDF batch** now SIMD-accelerated via `vector_cos`: pipeline is
  `scalar_add(−μ)` → `vector_cos` → `scalar_multiply(κ)` → `scalar_add(−ln Z)` →
  scalar fixup for non-finite inputs. PDF reuses LogPDF then calls `vector_exp`.
- `erf_inv` Moro/Acklam coefficients lifted from `static const` to `static constexpr`;
  shared Acklam d/e coefficients hoisted to file-scope `static constexpr`, eliminating
  copy-pasted duplicate blocks (CCN 15 → 14).

### Fixed
- Domain constant pollution (7 call sites across 4 files): `STRONG_CORRELATION`,
  `CONFIDENCE_99`, and `AD_THRESHOLD_1` from `statistical_constants.h` were borrowed
  as numeric coincidences in algorithmic code. Replaced with purpose-specific constants
  in the appropriate headers (`math_constants.h`, `performance_constants.h`,
  `statistical_constants.h`).
- `FeaturesSingleton` Rule of Five: copy/move constructors and assignment operators
  now explicitly `= delete`; default constructor explicitly `= default`.
- Removed redundant `static` from `g_features_manager` (anonymous namespace already
  provides internal linkage).
- Named the two bare magic literals: `ZERO_DENSITY_LOG_PENALTY = -1e10`
  (`validation.cpp`) and `WORK_STEALING_FALLBACK_THRESHOLD = 10000`
  (`performance_history.cpp`).
- `.clang-tidy`: `FunctionCase: camelCase` → `FunctionCase: camelBack` (`camelCase`
  is not a valid clang-tidy identifier-naming token).

### Validation
- 39/39 correctness tests, 54/54 SIMD verification (Kaby Lake AVX2, 3.35x overall).

---

## [1.3.0] - 2026-06-14

### Added
- `LogNormalDistribution` — log-space Gaussian transform; 6-step SIMD LogPDF/PDF pipeline
  (`vector_log` + element-wise `vector_multiply` + `vector_subtract`), 5-step CDF pipeline
  (`vector_log` → `scalar_add` → `scalar_multiply` → `vector_erf` → two scalars).
  Closed-form MLE: μ̂ = mean(log xᵢ), σ̂ = population std(log xᵢ).
- `ParetoDistribution` — power-law/heavy-tail distribution; the simplest SIMD pipeline in
  the library (3-step LogPDF: `vector_log` + 2 scalars; 6-step CDF with no temp buffer).
  Closed-form MLE: x̂_m = min(xᵢ), α̂ = n / Σlog(xᵢ/x̂_m).
- Both distributions: full 24-section template (PDF/LogPDF/CDF/quantile/sampling/MLE/
  `parallelBatchFit`/SIMD batch/auto-dispatch/explicit-strategy/GTest suite/timing labels).
- `LOG_NORMAL` and `PARETO` added to `DistributionType` enum, `DistributionTraits`,
  `forward_declarations.h`, and `libstats.h` type aliases.
- `WeibullDistribution` — reliability/survival analysis; 8-step SIMD LogPDF/PDF (one
  temp buffer) and 8-step CDF (no temp buffer). MLE: method-of-moments seed →
  Newton–Raphson profile score solver (g'(k) = Var_k[log x] + 1/k² > 0, always
  converges). Sampling via `std::weibull_distribution<double>`.
- `RayleighDistribution` — signal-processing magnitudes; standalone implementation
  (not a Weibull delegation) because the quadratic x² structure gives a simpler
  5-step LogPDF pipeline and a 5-step no-temp CDF, vs. Weibull’s 8-step
  log(x/λ) path. Closed-form MLE: σ̂ = √(Σxᵢ²/(2n)).
- `VonMisesDistribution` — circular/directional data; includes `include/core/bessel.h`
  (modified Bessel functions I₀, I₁, log I₀; two-tier: `std::cyl_bessel_i` when
  available, A&S §9.8 polynomial fallback for AppleClang/macOS). LogPDF =
  κ·cos(x−μ) − logNormaliser_; `logNormaliser_` = log(2π) + log I₀(κ) cached.
  VECTORIZED uses a scalar loop (no vector_cos); PARALLEL is recommended for
  large batches. MLE: atan2(S,C) for μ̂; Mardia–Jupp + Newton–Raphson for κ̂.
  Sampling: Best (1979) rejection sampler.
- `WEIBULL`, `RAYLEIGH`, `VON_MISES` added to `DistributionType` enum,
  `DistributionTraits`, `forward_declarations.h`, and `libstats.h` type aliases.
- CMake: `LIBSTATS_HAS_CXX17_BESSEL` capability check (for `std::cyl_bessel_i`).
- `BinomialDistribution` — discrete distribution for success counts in n independent
  Bernoulli trials. PMF via lgamma log-space; CDF = I_{1−p}(n−k, k+1) via
  `detail::beta_i` (O(1)). MLE: n̂ = max(round(xᵢ)), p̂ = k̄/n̂. Sampling via
  `std::binomial_distribution<int>`. VECTORIZED = cached scalar loop (logNFact_,
  logP_, log1mP_ loop-invariants); PARALLEL for large batches.
- `NegativeBinomialDistribution` — discrete over-dispersion model; supports
  real-valued r (dispersion parameter). PMF via lgamma; CDF = I_p(r, k+1) via
  `detail::beta_i` (O(1)). MLE: method-of-moments seed r̂ = k̄²/(s²−k̄) refined
  by Newton–Raphson on the profile score equation using `detail::digamma` and
  `detail::trigamma` (200-iteration, 1e-11·r convergence). Sampling: Gamma(r,
  (1−p)/p)-Poisson mixture — correctly handles real r, unlike
  `std::negative_binomial_distribution<int>`.
- `detail::trigamma` added to `math_utils.h`/`math_utils.cpp`: A&S §6.4.12
  asymptotic series with recurrence shift x ≥ 6; accuracy < 2×10⁻¹⁴.
- `BINOMIAL`, `NEGATIVE_BINOMIAL` added to `DistributionType` enum,
  `DistributionTraits`, `forward_declarations.h`, and `libstats.h` type aliases.
- 2 new GTest suites: `test_binomial_enhanced`, `test_negative_binomial_enhanced`
  (labelled `timing`); 2 correctness suites: `test_binomial_basic`,
  `test_negative_binomial_basic`. Total correctness tests: 39.

### Validation
- 39/39 correctness tests pass on all four architectures (AVX, AVX2, NEON, AVX-512)
- 54/54 SIMD tests pass on all four architectures (unchanged — Binomial/NegBinom use scalar loops)

---

## [1.2.0] - 2026-06-08

### Added
- `detail::batchFitParallel` template helper in `include/core/parallel_batch_fit.h`;
  replaces six hand-rolled `parallelBatchFit` copies across Gaussian, Exponential,
  Uniform, Poisson, Gamma, and Discrete
- `parallelBatchFit` added to the three previously-missing distributions:
  `ChiSquaredDistribution`, `StudentTDistribution`, and `BetaDistribution`
- 11 legacy assert-based tests migrated to GTest `TEST()` suites, integrated into
  CMake via `create_libstats_gtest()` and registered with CTest

### Changed
- `categorizeBatchSize` replaced: if/else ladder → sorted constexpr array +
  `std::lower_bound`, reducing complexity from O(N) to O(log N)
- Four near-identical `getDispatchThreshold` overloads collapsed into one function
  with per-architecture data tables (issues #20, #21)

### Fixed
- `LogSpaceOps::logSumExp` no longer uses the 1024-entry lookup table; replaced
  with `std::log1p(std::exp(diff))` for full double-precision accuracy (~6e-5
  error eliminated)
- `DiscreteDistribution` parameter validation now rejects equal-bounds intervals
  (`a >= b` fails; previously only `a > b` was rejected)

### Documentation
- Removed obsolete files: `VERSIONING.md` (pre-1.0 development), `docs/test_organization.md`
- `PROJECT_CONCEPT.md` rewritten to reflect shipped v1.2.0 library; all Phase/roadmap
  language removed
- `AGENTS.md`, `README.md`, and all `docs/` files updated: Phase references removed,
  WARP.md → AGENTS.md, v0.x version strings removed, parallelBatchFit availability
  on all 9 distributions documented

### Validation
- 54/54 SIMD tests pass on all four architectures (AVX, AVX2, AVX-512, NEON)
- 23/23 correctness tests + 11/11 GTest-migrated tests pass

## [1.1.9](https://github.com/OldCrow/libstats/compare/v1.1.8...v1.1.9) (2026-06-07)

### 🐛 Bug Fixes

* remove imprecise log-space lookup table; reject discrete equal bounds ([c269c79](https://github.com/OldCrow/libstats/commit/c269c79a12a433db11b735ac6401a8b182d70ed8)), closes [#19](https://github.com/OldCrow/libstats/issues/19) [#19](https://github.com/OldCrow/libstats/issues/19)

### 📚 Documentation

* fix switch_branch workflow default branch ([6823d45](https://github.com/OldCrow/libstats/commit/6823d4546e7bf3c6795b71a18475327c423af81e))
* update AGENTS.md and workflows for v1.1.8 state ([34dbe55](https://github.com/OldCrow/libstats/commit/34dbe555bd5865314b0e0dffc81f7cd9115f2dc1))

### ♻️ Refactoring

* collapse 4x CCN-35 dispatch threshold functions into shared impl ([#21](https://github.com/OldCrow/libstats/issues/21)) ([cea6d48](https://github.com/OldCrow/libstats/commit/cea6d48c7016848568ed29e1f98802bba8ac4c16))
* replace categorizeBatchSize() if/else ladder with table + lower_bound ([#20](https://github.com/OldCrow/libstats/issues/20)) ([596d2fc](https://github.com/OldCrow/libstats/commit/596d2fcbd25baf24f614159a5e75af013f59cc6d))

### ✅ Tests

* **quality:** migrate 11 assert-based tests to GTest ([#19](https://github.com/OldCrow/libstats/issues/19)) ([4dac9df](https://github.com/OldCrow/libstats/commit/4dac9df8266491eeb71769ebbbc9b9f0f96dd12a))

## [1.1.8](https://github.com/OldCrow/libstats/compare/v1.1.7...v1.1.8) (2026-05-07)

### 🐛 Bug Fixes

* remove dead GPU dispatch slot from autoDispatch and all distributions ([cc3c1c3](https://github.com/OldCrow/libstats/commit/cc3c1c3bd89f8c1320e93b45fb1344f0673739ae)), closes [#23](https://github.com/OldCrow/libstats/issues/23) [#23](https://github.com/OldCrow/libstats/issues/23)

### ♻️ Refactoring

* **phase2-3:** correctness and static-analysis cleanup ([7a234df](https://github.com/OldCrow/libstats/commit/7a234df677d02f299e8c86d5d4cc69fd171f5be4))

## [1.1.7](https://github.com/OldCrow/libstats/compare/v1.1.6...v1.1.7) (2026-05-06)

### 🐛 Bug Fixes

* audit and correct eight CMake build system issues ([2135ccf](https://github.com/OldCrow/libstats/commit/2135ccf7138f74957952c94a9210656a05d2f3cb))
* correct AVX-512 detection on MSVC and GCC/Clang ([24c355b](https://github.com/OldCrow/libstats/commit/24c355b2b482719fbc5496090339ca50ed14f42a)), closes [#include](https://github.com/OldCrow/libstats/issues/include)
* correct GTest detection on Windows; add FetchContent fallback ([2ee131c](https://github.com/OldCrow/libstats/commit/2ee131c299059fad5bcdea8f3c99a000175c6da4))
* default to AppleClang on macOS; fix Phase 1 correctness bugs ([d50b0f1](https://github.com/OldCrow/libstats/commit/d50b0f1d7cc70a7a7bac7ce436faab1bd414b806))
* label test_math_comprehensive as timing; fix coverage lcov --ignore-errors ([6791b3d](https://github.com/OldCrow/libstats/commit/6791b3d0c821dc83e1ae0047759a270a0bbc8d3a))
* suppress unused-variable warning in test_simd_policy Release build ([8359ca4](https://github.com/OldCrow/libstats/commit/8359ca404bbf76e4e7708a94e2fd472f3161ddaa))

### 📚 Documentation

* add session-start architecture and build routing to WARP ([bbf78b0](https://github.com/OldCrow/libstats/commit/bbf78b04ae743c830a2821df6c8493e3400b1cdb))

### 👷 CI/CD

* add --ignore-errors mismatch to lcov capture ([c9d9654](https://github.com/OldCrow/libstats/commit/c9d9654d682405c98eea9499c2d1d2d902357f8c))
* exclude timing tests from CI; bump Clang matrix from 14/15 to 16/17 ([f5b798a](https://github.com/OldCrow/libstats/commit/f5b798a401668fdd47002198634343eb9cf9aeac))

# Changelog
## [1.1.6] - 2026-04-26

### Fixed
- Catalina fallback path in `src/exponential.cpp` now uses argument-aware
  wrappers so modern toolchains keep `std::ranges::*` calls while older
  libc++ environments safely use iterator-based `std::all_of`/`std::sort`.
- `run_all_tests` in `CMakeLists.txt` now conditionally depends on
  `test_work_stealing_pool` only when that target is available, matching
  `<concepts>/<ranges>` capability gating.
- `run_tests` in `CMakeLists.txt` now escapes regex pipes correctly so CTest
  filter expressions are not interpreted as shell pipelines.
- `tests/test_performance_dispatcher.cpp` edge-case expectation now follows
  `getParallelThreshold(...)` policy instead of hardcoding parallel execution
  for huge `UNIFORM/PDF` batches.
## [1.1.5] - 2026-04-26

### Changed
- Version and release metadata update only.
- No functional code changes from `1.1.4`; this release aligns downstream
  packaging flow for `pylibstats`.
## [1.1.4] - 2026-04-26

### Fixed
- Removed per-file SIMD target pragmas from SIMD implementation translation
  units (`simd_sse2.cpp`, `simd_avx.cpp`, `simd_avx2.cpp`, `simd_avx512.cpp`,
  `simd_neon.cpp`) and now rely on `SIMDDetection.cmake` per-source compile flags
  as the single source of truth, preventing architecture/compiler pragma drift.
- Fixed GCC SIMD pragma scope symmetry in `cpu_detection.cpp` by guarding
  `#pragma GCC pop_options` with the same x86/x64 constraint used for
  `#pragma GCC push_options`, eliminating unmatched pragma behavior on non-x86
  builds.
- Hardened SIMD dependency normalization in `SIMDDetection.cmake` so
  `AVX-512 -> AVX2 -> AVX` source and definition dependencies are enforced in one
  place, including cross-compilation override flows.
## [1.1.3] - 2026-04-26

### Fixed
- `cpu_detection.cpp` now applies x86-only SIMD target pragmas only on x86/x64,
  preventing ARM/aarch64 compile failures from invalid `no-avx*` target attributes.
- SIMD runtime probe kernels now use unaligned stores (`*_storeu_*`) to avoid
  false negatives or crashes caused by stack alignment assumptions.
- SIMD source/definition consistency now forces AVX when AVX2 is enabled, so
  AVX2 transcendental wrappers always resolve AVX helper symbols.
- Added `LIBSTATS_BUILD_EXAMPLES` with an embedded-build-safe default (`OFF`
  when consumed as a subproject), so FetchContent consumers no longer build
  examples unless explicitly requested.
## [1.1.2] - 2026-04-26

### Fixed
- Windows dynamic tests now copy `stats.dll` next to each dynamic test executable
  during post-build, removing runtime loader failures (`0xc0000135`) when DLL
  search paths are not preconfigured.
- Test executable outputs are now separated by build configuration
  (`tests/Debug`, `tests/Release`, etc.), preventing stale Debug/Release binary
  collisions in Visual Studio multi-config builds.
- CTest test registration now uses `$<TARGET_FILE:...>` so each test resolves to
  the correct per-configuration binary path.
## [1.1.1] - 2026-04-26

### Fixed
- Build-tree include shim generation now copies headers into
  `${build}/include_shim/libstats` instead of creating a symbolic link.
  This fixes Windows environments where symlink traversal can fail with
  untrusted mount point behavior during subdirectory/FetchContent builds.

## [1.1.0] - 2026-04-12

### Added
- `constexpr` dispatch threshold lookup table indexed by `(SIMDLevel, DistributionType,
  OperationType)`, derived from 6912 empirical measurements across four architectures
- Profiling bundles for NEON (M1), AVX (Ivy Bridge), AVX2 (Kaby Lake), AVX-512 (Zen 4)
- Canonical `strategy_profile` tool for forced-strategy profiling across all distributions
- `scripts/capture_dispatcher_profile.sh` and `scripts/summarize_dispatcher_profile.py`
  for reproducible profiling workflows
- `beta_i(x, a, b, log_beta_prefix)` overload to hoist lgamma out of batch loops
- `NU_MAX` upper bound in Student-T MLE to prevent Newton-Raphson divergence

### Changed
- CMake global SIMD flag now follows `SIMDDetection` results: `/arch:AVX512` on MSVC
  when AVX-512 is detected, instead of hardcoded `/arch:AVX2`
- Test validators gain AVX-512 awareness: AMD `__AVX512F__` tier, architecture-aware
  SIMD and parallel thresholds reflecting wide-vector crossover characteristics
- Student-T MLE initial estimate clamped to 100; sample size in MLE test increased
  from 500 to 2000 for cross-stdlib convergence stability

### Removed
- `AdaptiveThresholdCalculator` (`src/parallel_thresholds.cpp`,
  `include/platform/parallel_thresholds.h`)
- `DistributionCharacteristics` (`include/core/distribution_characteristics.h`)
- `selectOptimalStrategy` (replaced by `selectStrategy` with `OperationType`)
- Superseded tools: `learning_analyzer`, `parallel_threshold_benchmark`,
  `performance_dispatcher_tool`, `empirical_characteristics_demo`

### Fixed
- AVX-512/MSVC: `__AVX512F__` now defined in all translation units (was only in
  SIMD kernel source files due to hardcoded `/arch:AVX2`)
- `vector<bool>` data race in `SystemCapabilitiesIntegrationTest.ThreadSafety`
  (bit-packing caused concurrent writes to race on the same byte)
- Threading overhead test bound widened from 100μs to 500μs (Windows scheduler jitter)

### Validation
- 45/45 tests pass on all four architectures (NEON, AVX, AVX2, AVX-512)
- 54/54 SIMD correctness tests pass on all architectures
- pylibstats: 168/168 tests, 85/85 SciPy comparison, 8–44× speedups over SciPy

---

## [1.0.0] - 2026-04-11

### Added
- `ChiSquaredDistribution`, `StudentTDistribution`, and `BetaDistribution`
- `detail::digamma(x)` and `detail::inverse_beta_i(p, a, b)` in `math_utils`
- Direct tests and SIMD verification coverage for all three new distributions
- `CHI_SQUARED` added to `DistributionType` enum, `distribution_characteristics`,
  `dispatch_utils`, and all tool distribution lists

### Improved
- Phase 6A SIMD batch paths for Exponential, Gamma, and Uniform
- Dispatch metadata (`getDistributionSpecificParallelThreshold`) now covers all
  9 distributions with explicit cases; `distributionTypeToString` likewise complete
- Documentation and example surface aligned with the current 9-distribution library
- `distribution_families_demo.cpp` added; per-distribution benchmark files removed
  from the examples build
- Explanatory comments added to Gamma, Beta, and Student's t CDF batch
  implementations documenting why scalar special functions cannot be vectorized

### Validation (all four machines, 54/54 SIMD tests)

| Machine | SIMD | Correctness | simd_verification | Speedup |
|---|---|---|---|---|
| Ivy Bridge (2012 MBP) | AVX | 34/34 ✅ | 54/54 ✅ | 4.10x |
| Kaby Lake (2017 MBP) | AVX2 | 33/33 ✅ | 54/54 ✅ | 3.49x |
| Mac Mini M1 | NEON | 33/33 ✅ | 54/54 ✅ | 2.31x |
| Asus TUF A16 (Windows) | AVX-512/MSVC | 33/33 ✅ | 54/54 ✅ | 1.64x |

---

## Earlier milestones

### Phase 6A — SIMD batch ops for non-Gaussian distributions
Added vectorized `BatchUnsafeImpl` kernels to Exponential (PDF/LogPDF/CDF), Gamma
(PDF/LogPDF), and Uniform (CDF), using the compute+fixup pattern established in
`src/gaussian.cpp`. Speedups on Ivy Bridge AVX: Exponential LogPDF 20.8x,
Exponential PDF/CDF ~10x, Gamma PDF 9.7x, Uniform CDF 25.2x.
Overall `simd_verification` speedup improved from 3.84x to 4.10x.

### Phase 5 — Header optimization and namespace consolidation
Primary namespace changed from `libstats` to `stats`; backward-compatibility alias
`namespace libstats = stats` retained. Header dependency graph cleaned up with
forward-declaration headers and consolidated includes. Compilation overhead reduced.

### Phase 4 — Complete 6-distribution library, SIMD verification
All six core distributions fully implemented with PDF/CDF/quantile/sampling/MLE:
Gaussian, Exponential, Uniform, Poisson, Discrete, Gamma. `simd_verification` tool
validates both correctness and measured speedups. Cross-machine validation completed
on Ivy Bridge (AVX), Kaby Lake (AVX2), M1 (NEON), and Linux CI (AVX2).

### Phase 3 — Performance dispatch infrastructure
`PerformanceDispatcher`, `PerformanceHistory`, and `SystemCapabilities` added.
Architecture-aware parallel thresholds, work-stealing pool, and adaptive strategy
selection via learned performance history.

### Phase 1–2 — Foundation and core infrastructure
Initial library structure: SIMD detection and dispatch (SSE2/AVX/AVX2/NEON),
thread pool, safety utilities, numerical constants, distribution base class, and
fully working `GaussianDistribution` as the reference implementation.
