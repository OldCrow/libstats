# Test correctness audit (PLAN.md, step 6)

Complete for Zen 4, 2027-01-01. PR 1 (#397), PR 2 (#398), the library fixes (#399, #401,
#403), PR 3 (#400) and PR 4 (#402) are merged. K, I and M run the suite at the joint visit. "Seen" means the defect was
planted and the case failed; "read" means the source was read only.

## Baseline at `3a4f74bd` (Zen 4, Release)

| Build | CTest (`-LE "timing\|benchmark"`) | GTest cases run | Skipped |
|---|---|---:|---:|
| clang-cl 23.1.7 | 154 of 154 pass | 1,292 | 16 |
| cl.exe 19.52 | 153 of 153 pass | 1,292 | 16 |

The 16 skips: 9 NEON cases, 6 `QuantileRoundTrip` on discrete classes, and `DistributionIdentities.VonMises`
(open issue 215). The NEON cases run on M; the six discrete skips run on no machine.

## Pilot: 14 defects planted in a scratch copy (clang-cl)

Seven were caught, seven survived. A control run without a defect passes.

| Defect | Cases that fail |
|---|---|
| `logSumExpArray`, 8 or more elements: result + 0.1 | **none** |
| `shapiroWilkTest`: W × 0.9 | **none** |
| `calculate_ad_statistic`: × 1.05 | **none** |
| `PoissonDistribution::reset()` keeps λ | **none** |
| Student-t quantile × 10 for p < 1e-300 | **none** |
| `vector_erf`: 1e-8 relative | **none** |
| sample skewness × 1.05 | **none** |
| `clamp_probability(≤ 0)` returns 0 | 1 |
| Jarque-Bera kurtosis divisor 225 (the old defect) | 2 |
| Jarque-Bera p-value halved | 1 |
| Weibull `sample()` with shape × 1.1 | 1 |
| Cauchy `operator>>` does nothing | 3 |
| Gaussian CDF returns NaN on a short interval | 9 |
| overflow check of `affine_checked` removed | 2 |

The survivors also pass the concurrency and pool tests (stress rounds scaled to 0.1). Limit: the
skewness defect was not confirmed with a separate driver (the other six were).

## Findings so far, by severity

**High: a defect passes the whole suite, or a test reports success on failure.**
1. The seven survivors above (seen).
2. `test_simd_comprehensive.cpp:807-811`: no verdict reaches the exit code. On the clean tree it prints
   `Testing size 100: FAILED` and `PDF batch verification: FAILED` and exits 0 (seen).
3. `test_distribution_identities.cpp:147-170`: the skip entries for 214, 113 and 126 match nothing on the
   clean tree (seen); PLAN.md lists those issues as fixed on the branch. A new failure of any size in
   those regions reports "skipped" (read).
4. `test_distribution_identities.cpp:421-423`: below p = 1e-300 the budget is 1e-300 absolute, so F(Q(p))
   is not checked there (seen: the Student-t defect).

**Medium: the test cannot catch what it names; another test may.**
5. `test_gaussian_cdf_accuracy.cpp:213-236`, `test_lognormal_cdf_accuracy.cpp:213-236`,
   `test_vonmises_cdf_accuracy.cpp:154-167`, `include/basic_test_runner.h:131-160`: NaN compares false,
   so it passes (seen for all three CDF gates). The pilot's Gaussian NaN did not show this: its interval
   holds none of the gate's 159 rows.
6. 27 `test_*_basic.cpp`: most values are printed, not checked. In six (Gaussian, exponential, gamma,
   Poisson, uniform, discrete) sections 1 to 5 check nothing.
7. Cases with no check: `SUCCEED()` in four `*_enhanced` files, `test_numerical_safety.cpp:516-672`,
   `test_platform_optimizations.cpp:166-515` (three cases), `test_dynamic_linking.cpp`,
   `test_benchmark_basic.cpp`, `test_cpu_detection.cpp`, `fixtures.h:477` (calls nothing).
8. Analysis tests check ranges and decisions, not statistics (`test_gaussian_analysis.cpp`,
   `test_poisson_analysis.cpp`, `test_discrete_analysis.cpp`, `test_goodness_of_fit.cpp`).
9. `test_io_fit_fuzz.cpp:301`: a `fit()` that always throws passes. `test_parameter_updates.cpp:92-122`:
   the two race cases pass if the getter loses its lock, except under ThreadSanitizer.
10. `test_simd_dispatch_gates.cpp:149-211`: dropping the DQ or FMA requirement passes on every CPU that has
    both. A real check needs the gate to take its CPU bits as arguments, which is a change in `src/`.
11. Issue 345: the writer starves the reader in `test_concurrency_gates.cpp`.

**Low:** stale tolerances (erf and LogNormal CDF 2e-7, NegativeBinomial log-pmf 1e-3 absolute),
`BetaQuantileAccuracy.BudgetUsage` cannot fail, two unfilled vectors compared in
`test_pareto_enhanced.cpp:148`, `include/benchmarks.h` unused.

## PR 1: gates that let a defect through

Findings 3, 4, 5, 9, 11 and the gate items under Low. The planted defects ran against the old and
the new tests in the same scratch build (clang-cl); without a defect every case passes.

| Defect planted | Case | Old test | New test |
|---|---|---|---|
| Student-t quantile × 10 for p < 1e-300 | `DistributionIdentities.StudentT` | passes | **fails** |
| Beta quantile 1e-9 relative at a shape ratio ≥ 1e5 (was skipped for 113) | `.Beta` | passes | **fails** |
| Binomial quantile + 1 at n ≥ 1e9 (was skipped for 126) | `.Binomial` | passes | **fails** |
| Exponential rejects λ > 1e299 | `.Exponential` | passes | **fails** |
| NegativeBinomial CDF 1e-8 relative at p ≤ 1e-4 | `.NegativeBinomial` | fails | fails |
| von Mises: CDF + 0.05/κ at κ > 1000; quantile = μ for p < 1e-15; density 1e-6 relative | `.VonMises` | fails (all three) | fails |
| NaN in the Gaussian, LogNormal or von Mises CDF | `*CdfGates.MainSweep*` | passes (all three) | **fails** |
| Weibull `fit` always throws | `IoFitFuzz.Weibull` | passes | **fails** |
| `affine_checked`, vector tier: constant off by 2^-50 | `BatchKernels.*` (two cases) | passes | **fails** |
| NegativeBinomial log-pmf + 1e-6 past INT_MAX | `NegativeBinomialScalarBeyondIntMax` | passes; two other cases fail | **fails** |
| Poisson quantile + 500 at λ = 1e6 | `PoissonLargeLambdaQuantile...` | passes | **fails** |
| Poisson `getMedian` takes its lock twice (deadlock) | `PoissonMedianUnderSetLambda` | not run | fails after 60 s |
| Poisson `getLambda` without its lock | `PoissonReadsDuringUpdates`, ThreadSanitizer only | fails | unchanged |

What changed:
- `test_distribution_identities.cpp`: the skip entries for 214, 113 and 126, the 1e-300 budget and the von
  Mises allowances are gone; none was needed. Entry 215 covers only its symptom, F(Q(p)) = 1. A
  factory may reject only the 14 instances in `kRejected`.
- The three CDF gates and `basic_test_runner.h` treat NaN as a failure.
- `test_io_fit_fuzz.cpp`: `fit` must accept an instance's own quantiles where they are finite, distinct and inside
  the support, and every family must have such an instance. The unused known-defect list is gone.
- `test_concurrency_gates.cpp` (345): after every 64 sets the writer waits for a read to finish, and the
  watchdog reports only a count of reads that stands still for 60 s. The starvation itself was seen on
  M and not reproduced here.
- Reference values from mpmath: NegativeBinomial log-pmf to 1e-11 (was 1e-3), Poisson(1e6) quantiles exact.

Open:
- **Library finding (fixed, see "Library fixes"):** the Cauchy CDF and survival function return 0 where the exact value is
  subnormal and (x − x₀)/γ overflows. `Cauchy(0, 1e-6)` at x = −3.1830988618379162e303: 0, exact 1e-310.
  Cause: `src/cauchy.cpp:306` and `:320` use z without the overflow branch the density has (`:274`). The test
  excuses only a 0 at such an x.
  ```cpp
  auto d = stats::CauchyDistribution::create(0.0, 1e-6).unwrap();
  d.getCumulativeProbability(d.getQuantile(1e-310));  // 0
  ```
- `BetaQuantileAccuracy.BudgetUsage` cannot fail: the row tests already enforce the budget and this case
  prints a figure. Proposed for removal; needs the user's approval.

- Not run: macOS. The removed 126 allowance was measured with MSVC in CI and the von Mises one on libc++; the
  cases pass with cl.exe here, and the macOS jobs of #397 passed.

Correctness suites with PR 1 (Zen 4, Release), all without a compiler warning:

| Build | CTest | Skipped cases |
|---|---|---|
| clang-cl 23.1.7 | 154 of 154 pass | as the baseline |
| cl.exe 19.52 | 153 of 153 pass | as the baseline |
| GCC 15.2 (WSL) | 150 of 150 pass | 17: the same 16 and `TextFormat.DoesNotDependOnTheLocale` |
| Clang 23.1.7 (WSL) | 150 of 150 pass | 17: the same |
## PR 2: missing reference values

Findings 1 and 8, the stale erf and LogNormal tolerances, and `reset()` for all 27 classes. 75 defects planted
in the analysis functions, the moments, `logSumExpArray`, erf/erfc and the 27 `reset()` methods, against the
tests that call them:

| Area | Defects | Old tests catch | New tests catch |
|---|---:|---:|---:|
| `stats::analysis`, moments, `logSumExpArray`, `detail::vector_erf` | 45 | 9 | **45** |
| `reset()` does nothing, one class at a time | 27 | 7 | **27** |
| `VectorOps::vector_erf`, `detail::erf`, `detail::erfc`: 1e-14 relative | 3 | not run | **3** |

Without a defect every case passes. The survivors of the pilot (`logSumExpArray`, Shapiro-Wilk, Anderson-Darling,
Poisson `reset()`, `vector_erf`, skewness) are all caught now; PR 1 caught the Student-t quantile.

What changed:
- `test_analysis_reference.cpp` (new, 18 cases) checks every function of `stats::analysis` that returns a statistic,
  a p-value, a decision or an interval, to 1e-12 relative (M-estimators 1e-5, their iteration's step). The values
  come from `scripts/gen_analysis_reference_values.py`: mpmath from the published definition, checked against
  SciPy where it has the same statistic.
- Bootstrap and k-fold results depend on the standard library's shuffle. Their cases use data whose answer
  does not: a two-valued sample, whose mean is binomial, and one fold per element.
- `test_copy_move_cache.cpp`: each class after `reset()` must equal a default-constructed one in every result.
- `vector_erf` against erf and the LogNormal CDF batch: 1e-15 (was 2e-7, for an approximation no longer used).

Library findings (the two medium ones are fixed, see "Library fixes"; line numbers are from before the fix):
- **Medium: p-values lost in the tail.** `likelihoodRatioTest` and `chiSquaredGoodnessOfFit`
  (`goodness_of_fit.h:169`, `:256`) return 1 − F, so a p-value below about 1e-16 comes back as 0 and one near it loses its
  digits. For `kA`, mean 0 against 5.5: 0, exact 2.5e-36. The other tests use the upper tail directly.
- **Medium: Hampel weight.** `gaussian_analysis.cpp:312` halves the third segment, c(3 − r/c)/(2r), so the weight jumps
  from 1/2 to 1/4 at r = 2c. Hampel's function is continuous there: c(3 − r/c)/r. 30 values near 5 and
  one at 7, c = 1.7: location 5.0085, continuous form 5.0183.
- **Low: Shapiro-Wilk comment.** The header and source say χ²(1); exp(−x/2) is the χ²(2) tail.
- **Low: expected counts.** Both chi-squared tests sum expected counts over the data's range only, so the model's mass
  outside it is missing from the statistic (30 counts, λ = 2: 0.865, with the whole tail 0.833).

For the timing part: `PoissonEnhanced.SIMDAndParallelBatchImplementations` failed in 5 of 46 runs with
8 programs at once and passes alone. Its speed-up assertions
(`test_poisson_enhanced.cpp:364`, `:372`) depend on the machine's load; ctest runs that case only under the `timing` label.

Correctness suites with PR 2 (Zen 4, Release), no compiler warning: clang-cl 155 of 155, cl.exe 154 of 154,
GCC 15.2 151 of 151, Clang 23.1.7 151 of 151. macOS: PR 1 passed in CI, PR 2 not run yet.

## Library fixes

Decided by the user on 2026-12-31. Each new case failed on the unfixed library first.

| Defect | Fix | Case that failed |
|---|---|---|
| p-value 1 − F reads 0 | `detail::gamma_q`, the upper tail (`goodness_of_fit.h:170`, `:257`) | `AnalysisReference.LikelihoodRatio` (2.5e-36), `.ChiSquared` (loaded die, 1.1e-103) |
| Hampel weight jumps at 2c | c(3 − r/c)/r (`gaussian_analysis.cpp:312`) | `AnalysisReference.RobustEstimation` (one residual between 2c and 3c) |
| Cauchy tail reads 0 past the overflow of z | γ/(π·abs(x − x₀)), scaled as the density is (`cauchy.cpp`, `cauchy_tail_past_overflow`) | `ContractGates.CauchyTailPastOverflowedZ`; `DistributionIdentities.Cauchy`, whose exception is removed |

Cauchy CDF and survival, old library against new (clang-cl, 480,000 points, 24 instances): bit-identical except at
the two points where z overflows, 0 before and γ/(π·abs(x − x₀)) now.

Correctness suites with the fixes (Zen 4, Release), no compiler warning: clang-cl 155 of 155, cl.exe 154 of 154,
GCC 15.2 151 of 151, Clang 23.1.7 151 of 151. Not run on K, I or M; no timing taken.

## Cancellation fixes

Decided by the user on 2027-01-01, after the audit. 2,311 moments and entropies over parameters from 1e-8 to 1e13, then
the fits and the Anderson-Darling statistic, were compared with mpmath. The density and distribution functions avoid
subtracting nearly equal values; the code around them did not. Errors are relative.

| Value | Error before | Fix |
|---|---|---|
| Anderson-Darling, one point beyond 8.3 sigma above | infinite, p = 0 | survival function for the upper tail |
| Weibull variance, skewness, kurtosis | 2e-1 (kurtosis, shape 1e4); negative variance at 1e13 | series in 1/shape from shape 16 |
| LogNormal skewness, kurtosis | 1 and 1e-1 at sigma 1e-8 | `expm1` |
| Entropy of F, Beta, Student-t, inverse gamma | 5e-2, 4e-3, 2e-3, 3e-4 at 1e13 | `unit_gamma_entropy`, `digamma_step` |
| Negative binomial fit | 1 (98%) at r = 5e8 | score as a sum of small terms |
| Gamma and inverse gamma fit | 3e-4 at shape 1e11 | `log_minus_digamma`; stop on the relative step |
| Beta fit | 1e-7 at ordinary shapes | `digamma_step`; stop on the relative step |
| F fit, likelihood nearly flat in one parameter | 1e-6 at d2 = 1e3; 8e-1 where the limit of 1e6 is the answer | score without cancelling terms; stop when the steps reach rounding noise |
| Von Mises fit | 4e-5 at kappa 1e11 | 1 - R from half-angle sines |

`test_cancellation_accuracy` keeps the comparison; with the old formulas put back, all 18 of its library quantities fail.
Left as they are: the Gumbel fit, 1e-3 from the maximum likelihood estimate because it is a moment fit by design; the
Weibull fit, which throws from shape 1e6, its limit; the Beta fit at shapes near 1e11, 5e-5 off from the rounding of the
data's logarithms. Mode and median, read only: no such subtraction. Not compared: sampling at extreme parameters.
||||||| base

## Analysis functions

The tests above compared `stats::analysis` with values computed from the library's own documented formulas. A wider
check asked other questions: does a test at 5% reject 5% of true hypotheses, does a change of units change the
result, does a NaN show? Errors found, on `17e59432`:

| Function | Before | Now | Test |
|---|---|---|---|
| `shapiroWilkTest` | rejects at most 0.05% of normal samples at 5%; 10% of exponential samples, n = 20 | 4.6% to 5.2%; 84%. W and p agree with SciPy to 1e-12 | `AnalysisRejectionRate.Normality`, `AnalysisReference.Normality` |
| `chiSquaredGoodnessOfFit`, `frequencyTest`, `poisson::chiSquareGoodnessOfFit` | no cell for values beyond the data's range: p = 0.158 for a die that never shows two faces | 0.0095 | `AnalysisReference.ChiSquared`, `AnalysisChiSquaredCells` |
| the same | 11.8% rejected at n = 20, Poisson(1), from a small last cell | 4.3% | `AnalysisRejectionRate.ChiSquared` |
| `excessZerosTest` | 0.25% at rate 1; too few zeros count as excess | 4.2% to 5.8%; one-sided | `AnalysisRejectionRate.ExcessZeros` |
| `andersonDarlingTest`, `validate` | p = 0.0043 at A = 3.857, 9.1e-5 at A = 6 | 0.0102, 9.7e-4, the limiting law to 1e-11 | `AnalysisReference.AndersonDarlingPValue` |
| `kolmogorovSmirnovTest`, `validate` | rejects 3.5% to 4.7%; 0.94 for 0.82 at n = 50 | 4.7% to 5.1%; exact below p = 0.11, within 0.02 above | `AnalysisReference.KolmogorovSmirnovPValue` |
| `robustEstimation` | 2% to 4% off at scale 1e-6, from an absolute stop rule; NaN where half the values are equal | relative stop rule | `AnalysisUnits.Scale`, `AnalysisDegenerate` |
| `confidenceIntervalMean` (variance known), `bayesianEstimation`, `normalApproximationTest` | mean of squares less square of mean: several times too wide at offset 1e9 | squared deviations | `AnalysisUnits.Shift` |
| `jarqueBeraTest`, Welch's test, `sample_moments` | fourth powers underflow or overflow | in units of the largest deviation | `AnalysisUnits.Scale` |
| `twoProportionZTest` | `int` overflow in `n1 + n2` | `double`, and an exact difference | `AnalysisUnits.LargeCounts` |
| `rateStabilityTest` | constant counts are unstable, with p = NaN | stable, p = 1 | `AnalysisDegenerate.ConstantData` |
| Shapiro-Wilk, runs, robust, chi-squared | a NaN gives a normal-looking result | NaN | `AnalysisDegenerate.NaN`, `AnalysisChiSquaredCells` |

With the old formulas back in a scratch copy, all 13 cases of `test_analysis_properties` and the six changed cases of
`test_analysis_reference` fail. Left as they are: `confidenceIntervalMean` uses the normal quantile from n = 30, as
documented, and Kolmogorov-Smirnov and Anderson-Darling assume a distribution given in advance.

## Comparison, sampling and extreme parameters

| Where | Before | Now | Test |
|---|---|---|---|
| `operator==` | within an absolute 1e-8 or 1e-15: `Exponential(1e-9)` equalled `Exponential(5e-9)` | exact | `DistributionApi.EqualityIsExact` |
| `isApproximatelyEqual` | compared mean, variance and support: a Cauchy differed from itself, Student-t 1.2 equalled 1.9 | compares the parameters, relative tolerance | `DistributionApi.ApproximateEquality` |
| Student-t `sample()` below nu = 1 | 2.4% infinite at nu = 0.01 (0.08% is right), 69% at 0.001 (49%) | follows the CDF | `StudentTEnhancedTest.SamplesFollowTheCdfAtSmallNu` |
| `DiscreteDistribution` chi-squared and uniformity tests | dropped NaN and values outside the range: p = 1 with half the data impossible | p = 0; NaN gives NaN | `DiscreteEnhancedTest.ChiSquaredCountsEveryObservation` |
| Beta moments (#369) | variance 0 or NaN from shapes of 1e103; mean 0 at 1e308 | right to 1e-13 | `BetaEnhancedTest.MomentsAtExtremeShapes` |
| Truncated normal moments (#273) | variance 0 on windows below 1e-154 sigma | right to 1e-14 | `TruncatedNormalEnhancedTest.WindowFarNarrowerThanSigma` |

Each test failed on the old code.

## Every class tested for the patterns found in a few

The fixes above each cured one or two classes. These checks ran every class over shapes and scales
from 1e-300 to 1e300: samples against the CDF, moments against mpmath, fits for a maximum of the
likelihood and for independence from the units, and confidence intervals for their coverage.

| Where | Before | Now | Test |
|---|---|---|---|
| `UniformDistribution::uniformityTest` | the "p-value" was 2 min(T, 2 - T), up to 2; never rejected | 5.0 to 5.6% of uniform samples at the 5% level, 6.8% at n = 4 | `UniformEnhancedTest.UniformityTestRejectsAtItsLevel`, `UniformityTestEdges` |
| `ChiSquaredDistribution::fit` | the sample mean, documented as the MLE; variance 6.9 times the MLE's at k = 0.3 | the MLE | `ChiSquaredEnhancedTest.FitMaximizesTheLikelihood` |
| Weibull density, CDF, survival | log x - log(scale), times the shape: 2.5e-10 at shape and scale 1e5 | within 5e-15 | `WeibullEnhancedTest.LargeShapeKeepsItsDigitsAtAnyScale` |
| Pareto density | the same: 6e-11 | within 5e-15 | `ParetoEnhancedTest.LargeShapeDensityKeepsItsDigitsAtAnyScale` |
| Logistic, Erlang, Gumbel, Rayleigh fits | squares left double's range: wrong parameters near 1e-180 and 1e180, or a throw | follow the units | `FitRules.FitsFollowTheUnitsOfTheData`, `ErlangShapeComesFromTheDeviations` |
| Beta, F, negative binomial samples | variance 2.6 times too large at shape 1e17 (Microsoft's `std::gamma_distribution`) | right | `DistributionApi.SamplesAtLargeShapesHaveTheRightSpread` |
| Skewness and kurtosis of rare counts; F skewness at d1 = 1e300 | 0 | right to 1e-14 | `DistributionApi.ShapeMomentsOfRareCounts` |
| Pareto mean and variance | infinite at scale 1e160 with a large alpha | finite | `ParetoEnhancedTest.MomentsStayFiniteWhereTheyAre` |

Each test failed on the old code. Two more guard code with no defect, and failed on a planted one:
`WeibullEnhancedTest.RatioToTheScaleOutsideTheDoubleRange` and `DiscreteEnhancedTest.AllOutcomes`.

Confidence intervals and the other samplers had no new defect. Gaussian mean intervals cover 94.1% at
n = 30, where they switch to z, as documented.

The helpers that no library code calls were checked last. Five root finders and integrators in
`math_utils.h` had no definition. `ConvergenceDetector` took NaN for convergence, and
`normalize_probabilities`, `recover_from_underflow`, `log_weighted_average`, `safe_divide` and
`gamma_cdf` were wrong in some cases. All are removed, with the unused helpers that worked.
`ValidationResult::getWorstPValue` ignored a NaN Anderson-Darling p-value; it is fixed
(`ValidationResult.WorstPValueKeepsANaN`, seen to fail on the old code).

The digits cost time. Per value, on Zen 4 in batches of 1,000: the Weibull log-density 1.5 to 1.9 ns
(2.5 ns from shape 16), its CDF 3.2 to 3.6 ns (4.2 ns), the Pareto log-density 0.8 to 1.7 ns.

## PR 3: tests that cannot fail

Findings 2 and 7, and the three unchecked items under Low. 29 defects planted in what these tests name, against the suite as
it was (121 correctness programs, and `test_benchmark` for its four) and the changed tests:

| Area | Defects | Old tests catch | New tests catch |
|---|---:|---:|---:|
| `VectorOps`: wrong last element, dropped tail, write past the end, 1e-12 in exp, log, pow | 11 | 8 | **11** |
| `safety.h`, `log_space_ops.h`: edge values, precision, long arrays | 8 | 4 | **8** |
| CPU features, SIMD threshold, empty batch, Pareto CDF batch, shared library | 6 | 4 | **6** |
| `benchmark.h`: timer, comparison, test vectors, throughput | 4 | 1 | **4** |

Nothing in the suite caught a wrong `vector_add`, `vector_subtract` or `dot_product`. `test_benchmark` had the label
`benchmark`, so CI never ran it.

Changed:
- `test_vector_ops.cpp` (new) replaces `test_simd_comprehensive.cpp`: 11 operations, every size from 0 to 67 and six larger,
  unaligned, with guards around the output. Arithmetic bit for bit, the rest to 1e-15.
- `test_numerical_safety.cpp`: the precision and stress cases assert. Edge values go through every position of an array long
  enough for the vector path. Two checks that took either of two answers take one.
- `test_dynamic_linking.cpp` checks scalar values, a parallel batch and an exception from the shared library.
- `test_benchmark.cpp`: no case depends on the machine's speed, so the label is gone and CI runs it.
- `test_platform_optimizations.cpp`: the SIMD thresholds must agree; vendor, cache line and the order of the parallel thresholds
  are checked.
- `fixtures.h`, `testEmptyBatchOperations`: calls each batch function with nothing, under every strategy.
- `test_pareto_enhanced.cpp`: the CDF batch is compared; two arrays of zeros were.

Removed, with what covers them now:

| Removed | Why | Covered by |
|---|---|---|
| `test_simd_comprehensive.cpp` | printed FAILED, exited 0 | `test_vector_ops.cpp` |
| `test_cpu_detection.cpp` | printed only | `test_platform_optimizations.cpp`, `test_simd_dispatch_gates.cpp`; `system_inspector` prints the same facts |
| `test_benchmark_basic.cpp` | printed only | `test_benchmark.cpp` |
| `BetaQuantileAccuracy.BudgetUsage` | `EXPECT_GE(x, 0)` of a maximum that starts at 0 | the row tests, which hold each row to its budget |
| Four `AdvancedStatisticalMethods` cases | `SUCCEED()` | `test_analysis_reference.cpp` |
| Three `DistributionBenchmark` cases | results discarded | the distributions' own tests |
| Cache, scaling and thread-loop cases of `test_platform_optimizations.cpp`, `NumericalSafety.Benchmarks` | timed the test's own loops, printed only | nothing to cover |
| `include/benchmarks.h` | unused | |

- **Library finding (fixed here, decided by the user on 2026-12-31):** `LogSpaceOps::logSumExp(NaN, x)` returned x and
  `logSumExpArray` NaN; the old check took either answer. `logMatrixVectorMultiply` and its transposed form dropped a NaN
  too, and `logSumExp(+inf, +inf)` was NaN. All four now agree: a NaN gives NaN, two `+inf` give `+inf`.
  `NumericalSafety.LogSumsAgreeOnSpecialValues` failed on the unfixed library for 8 of its 16 pairs. `safeLog` and
  `precomputeLogMatrix` turned a NaN probability into log-zero; they return NaN now, and still log-zero for zero and
  negative values (`NumericalSafety.LogMatrixSpecialValues`, seen to fail first).

- **Library finding (Low, fixed here, decided by the user on 2026-12-31):** `VectorOps::double_vector_width()` returned a
  tuning constant, 48 on Apple Silicon and 4 on AVX-512, and `min_simd_size()` took it as a floor, so on macOS it said 48
  where the library uses SIMD from 4. CI's macOS jobs failed on the new `PlatformOptimizations.SimdThresholdAlignment`. The
  floor came with `95e4d566`, added to satisfy a test. The width check failed on Zen 4 first (4, not 8).

Correctness suites with PR 3 (Zen 4, Release), no compiler warning: clang-cl 154 of 154, cl.exe 153 of 153,
GCC 15.2 150 of 150, Clang 23.1.7 150 of 150. `test_vector_ops`, `test_numerical_safety` and
`test_platform_optimizations` also pass in builds capped at SSE2 and at AVX. NEON: not run yet.

## PR 4: the basic programs

Finding 6. The 27 `test_*_basic.cpp` printed most of what they computed. One new test, `test_distribution_api.cpp`, holds all
27 distributions to the same checks, and the basic programs are gone.

Each defect below was planted in all 27 distributions at once; the numbers are how many distributions have a test that fails.
"Rest before" is the 27 enhanced programs and ten shared ones, without the new test.

| Defect | Basic | Rest before | Now |
|---|---:|---:|---:|
| A setter does nothing | 2 | 26 | **27** |
| A `trySet` does nothing | 13 | 20 | **27** |
| `==` always true; `!=` always false | 2 | 0 | **27** |
| `sample(rng)` draws from a wrong law | 0 | 2 | **27** |
| `sample(rng, n)` draws from a wrong law | 3 | 19 | **27** |
| Mode off by 1e-9 | 2 | 16 | **27** |
| Median off by 1e-9 | 3 | 11 | **27** |
| Entropy off by 1e-9 | 3 | 12 | **27** (a) |
| Validation accepts NaN and infinity | 15 | 20 | **25** (b) |
| Parameter count; name; discrete flag | 0 | 6 | **27** |
| Cache kept after a setter | 0 | 12 | **21** (c) |
| Cache kept after a `trySet` | not run | not run | **24** (c) |
| PDF, log PDF, CDF off by 1e-9 | 26 to 27 | 27 | **27** |
| Quantile off by 1e-9 | 7 | 27 | **27** |
| Mean, variance off by 1e-9 | 14, 15 | 26 | **26** (d) |
| Skewness off by 1e-9 | 4 | 20 | **26** (d) |
| Excess kurtosis off by 1e-9 | 3 | 17 | **26** (d) |
| One element of a batch off by 1e-7 | 26 to 27 | 27 | **27** |
| `fit` does nothing | 2 | 27 | **27** |
| `reset` does nothing | 6 | 27 | **27** |
| `>>` does nothing | 10 | 27 | **27** |

"Rest before" counts a shared case only when it is named after the distribution, so it can be low; `>>` was read from the
failure messages of `test_text_format`. (a) 26 until the finding below was fixed. (b) Discrete takes integers; the
truncated normal refuses NaN a second time. (c) The others keep no cached value of their own that a result uses. (d) The
Cauchy distribution has no moments. No defect was caught by the basic programs alone.

Changed:
- `test_distribution_api.cpp` (new): name, parameter count, kind; `==` and `!=`; every setter in both forms, with a filled
  cache, against a new object, scalar and batch; refused values leave the object as it was; mode, median, entropy and four
  moments against mpmath; both samplers against the CDF (20,000 draws, fixed seed).
- It also runs against the shared library, for all 27 distributions; the basic programs did for two.

Removed, with what covers them now:

| Removed | Covered by |
|---|---|
| 27 `test_*_basic.cpp`: setters, `==`, sampling, refused parameters, mode, median, entropy | `test_distribution_api.cpp` |
| the same: values, moments, batch against scalar, fit | `test_*_enhanced.cpp`, `test_distribution_identities.cpp`, `test_distribution_api.cpp` |
| the same: copy, move, `reset()` | `test_copy_move_cache.cpp` |
| the same: stream output and input | `test_text_format.cpp` |
| `test_gaussian_basic_dynamic`, `test_exponential_basic_dynamic` | `test_distribution_api_dynamic` |
| `include/basic_test_runner.h`, `BasicTestFormatter` in `fixtures.h` | unused |

- **Library finding (Medium; the user decided on 2027-01-01 to fix it in its own PR):** `getEntropy()` uses the normal approximation ½ log(2πe σ²) for the
  negative binomial at every r (`src/negative_binomial.cpp:712`) and for the binomial above n = 1000
  (`src/binomial.cpp:538`). It can be far off, and negative, which the entropy of a discrete distribution never is. The header
  said "for large r". Fixed on `v3/count-entropy`: a sum, a series or an integral, by size (`src/count_entropy.h`). Over
  370 random parameter sets the worst relative error against mpmath is 8e-13. `EntropyOfCountsAtEveryScale` failed first.
  It also showed that the geometric's entropy took `log(1 - p)` of a rounded 1 - p: 3e-8 off at p = 1e-9, 1 nat below 1e-16.
  Fixed there too, as is the Poisson's above lambda = 20, which kept one correction term and was 1e-4 off at 20.

  | Distribution | `getEntropy()` | By summation |
  |---|---:|---:|
  | Negative binomial (0.5, 0.05) | 4.042 | 3.189 |
  | Negative binomial (1, 0.5) | 1.766 | 1.386, as Geometric(0.5) gives |
  | Negative binomial (5, 0.3) | 3.249 | 3.175 |
  | Negative binomial (5, 0.99) | −0.069 | 0.202 |
  | Negative binomial (100, 0.3) | 4.747 | 4.744 |
  | Binomial (1000, 1e-5) | 0.056 | 0.056 |
  | Binomial (1001, 1e-5) | **−0.883** | 0.056 |
  | Binomial (100000, 1e-5) | 1.419 | 1.305 |

Correctness suites with PR 4 (Zen 4, Release), no compiler warning: clang-cl 127 of 127, cl.exe 126 of 126,
GCC 15.2 123 of 123, Clang 23.1.7 123 of 123: 27 fewer each, for 29 programs removed and 2 added. The new test also
passes in builds capped at SSE2 and at AVX. AppleClang and NEON: not run yet.

## PR 5: the rest

Every case not yet seen to fail. 345 defects were built into one scratch copy, each behind a switch, so that one build serves
all of them; a log of the switches a case reaches limits each defect to the cases it can affect. 40 more defects, in constants,
headers, reference data and compiler flags, needed a build of their own. Without a defect every case passes, except
`test_portable_kernels`, which rejects the switches themselves. All runs had a memory limit, after a defect that made
the pool size 0 filled 87 GB and crashed the machine.

| | Cases |
|---|---:|
| Correctness cases, without the stress test | 1,321 |
| Seen to fail on a switched defect | 1,271 |
| Seen to fail on a defect with its own build, or on a file made for a script check | 43 |
| No defect makes them fail: removed, below | 7 |
| `test_concurrency_stress` (rounds scaled to 0.1): seen to fail | 109 of 109 |

The nine NEON cases do not run on x86. Their checks ran there with the guard lifted, against the x86 kernels, and failed on
the planted defects; that shows the checks work, not that the NEON kernels pass.

**Fixed: cases that could not fail on what they name.** Each was seen to fail after the change.

| Case | Fault | Defect it catches now |
|---|---|---|
| `GaussianEnhancedTest.ParallelBatchPerformanceBenchmark` | compared scalar results with scalar calls | one element of a batch off by 1e-7 |
| the same case for Poisson and Discrete; `verifyBatchCorrectness` in `fixtures.h` | "PMF" and "LogPMF" were unknown names, skipped with a tick | the same; an unknown name fails |
| `QuantileRoundTrip`, 6 discrete distributions | skipped on every machine | quantile off; the case asks for the smallest k with F(k) >= p |
| `NegativeBinomialEnhancedTest.MLERealR` | accepted any r > 0 | `fit` without its Newton steps; `fit` returning r = 50 |
| `CalculateQuantilesMedianUniform` | the middle element of the unsorted data was the median | quantiles without the sort |
| `test_math_comprehensive`, `VectorizedEdgeCases` | no check on the results | erf of NaN, infinity and tiny values |
| `test_parallel_exception_propagation`, `TestExercisesTheChunkedPath` | compared a range with the threshold it came from | the loop runs on the caller's thread |
| `test_performance_initialization`, two cases | results only finite and not negative | any wrong density |
| `test_copy_move_cache`, 27 cases | no check that a move is `noexcept` | a move that may throw does not compile |

Also fixed:
- **`tests/CMakeLists.txt`: tests against an old `stats.dll`.** The copy beside the tests was a step of `test_dynamic_linking`.
  `cl.exe` does not relink that test when the DLL's exports are unchanged, so the copy stayed old. One step now depends on
  the DLL itself. Seen with `cl.exe`: change a source, build, compare the two files; they differed before, and agree now.
- A stray `SUCCEED()` in `test_system_capabilities.cpp`.

**Removed** (approved by the user, 2027-01-01):

| Removed | Why | Covered by |
|---|---|---|
| `Constants.StatisticalMethods`, `.CompileTimeValidation` | no checks | nothing to cover |
| `Constants.TestInfrastructure` | checks constants the tests define for themselves | nothing to cover |
| `ErrorHandling.StressTests`, `.Benchmarks` | print only | nothing to cover |
| `test_copy_move_fix.cpp` | prints only; its compile-time checks covered 19 distributions | `test_copy_move_cache.cpp`: values after each copy and move, and the compile-time checks for all 27 |
| `FrequencyTest.ReturnTupleOrder` | passes with the statistic and the p-value swapped | `AnalysisReference.ChiSquared` fails on that swap |
| `RunsTest.RandomDataDoesNotReject`, `.ReturnTupleOrder` | ranges only; the data of the first does reject | `AnalysisReference.BinomialAndRuns` |
| `GaussianAnalysis.ShapiroWilkReturnsValidStatistic`, `.ShapiroWilkLargerStatisticForNonNormal` | ranges only; the second compares nothing | `AnalysisReference.Normality` |
| `CrossValidation.LOOCV_FiniteResults` | passes when the training data include the held-out point | `AnalysisReference.CrossValidation` fails on that |

The first five rows are the 7 that no defect makes fail. The last three rows fail on gross defects, but not on what their names claim.

Open, not part of this audit:
- Timing labels: nothing to do. An earlier version of this report said that `ErfPerformance`, `GammaPerformance`
  and a Poisson case assert a speed-up without the `timing` label. They have had it since #212
  (`libstats_split_timing_cases` in `tests/CMakeLists.txt`): CI's selection leaves them out, as does `ctest -LE timing`.
  Run directly, without ctest, a program runs its timing cases too.
  Every case that asserts a speed-up is labelled. The unlabelled cases with a time limit guard against a hang or a
  stall, and their limits are far from normal: `GammaQuantileAccuracy.LargeShape` takes 20 ms of its 1 s.
- `test_simd_dispatch_gates.cpp` (finding 10) could not show that a tier needs DQ or FMA on a CPU that has
  both. Done since: the rules in `src/simd_gates.h` take the feature record, and the test puts made-up CPUs
  to them. It failed on each of ten planted defects: each requirement of a gate dropped, and one too many
  in each gate. The AVX-512 gate did not ask for AVX2 and FMA, though cl.exe uses both in its kernels
  (9 FMA and 2 AVX2 instructions; clang-cl 1 AVX2); it does now.
- The Shapiro-Wilk comment says χ²(1); the code uses χ²(2). The chi-squared tests leave out the expected mass outside the
  range of the data.

Correctness suites with PR 5 (Zen 4, Release), no compiler warning: clang-cl 126 of 126, cl.exe 125 of 125, GCC 15.2 122 of 122, Clang 23.1.7 122 of 122.
AppleClang and NEON: not run yet.

## Proposed order and PRs (all into `dev/v3.0.0-corvus-adoption`)

Library defects are most likely to turn up in 1 and 2, so they come first.

1. **Gates that let a defect through.** Findings 3, 4, 5, 9, 11 and the gate items under Low.
2. **Missing reference values.** Findings 1 and 8: statistics against SciPy/mpmath values, `logSumExpArray`,
   moments, erf, `reset()` for all 27 classes.
3. **Tests that cannot fail.** Findings 2 and 7: fix or remove.
4. **Basic into enhanced.** Finding 6: move each check that is not already in `*_enhanced`, then remove the
   27 basic programs. A run against the shared library stays. Done with one shared test; see "PR 4".
5. **The rest.** Plant a defect for every case not yet seen to fail; fix or remove what survives; final
   report, `docs/test_architecture.md`, `PLAN.md`; clang-cl, cl.exe, GCC and Clang.

Each PR lists its planted defects and the cases that caught them. A removal is proposed only with the
defects its checks covered shown to fail elsewhere; the user approves it (PLAN.md, step 6).

Not included: the timing part, and retiring the three older tools (its own branch).

## Inventory: 135 files (programs, benchmarks and helpers), 1,587 cases

Cases count sections in programs without GTest and typed or macro-generated cases, so they exceed the
GTest count. "Proposed" comes from reading and is provisional until the defect is planted. Per-case
tables, each with its named defect: `A-basic.md` to `E-infrastructure.md` in the shared notes folder,
`test-audit/`.

| Test file | Cases | Proposed | Note |
|---|---:|---|---|
| `benchmark_simd_all.cpp` | 12 | KEEP | as a benchmark only (labelled `benchmark`, not a test); or drop its add_test |
| `code_layout_guard.cpp (+ code_layout_probe.cpp, code_layout_pad.cpp)` | 1 | KEEP | (labelled timing) |
| `test_audit_regressions.cpp` | 5 | KEEP |  |
| `test_batch_agreement.cpp` | 6 | KEEP |  |
| `test_batch_kernels.cpp` | 6 | KEEP | (FIX: add affine_checked) |
| `test_batch_math_regressions.cpp` | 11 | FIX |  |
| `test_batch_nan_gates.cpp` | 27 | KEEP |  |
| `test_benchmark.cpp` | 9 | FIX | (keep BenchmarkInfrastructure, remove DistributionBenchmark) |
| `test_benchmark_basic.cpp` | 6 | REMOVE | (test_benchmark.cpp is the GTest suite) |
| `test_bernoulli_basic.cpp` | 8 | MERGE | into test_bernoulli_enhanced.cpp |
| `test_bernoulli_enhanced.cpp` | 19 | KEEP |  |
| `test_bessel.cpp` | 3 | KEEP |  |
| `test_beta_basic.cpp` | 8 | MERGE | into test_beta_enhanced.cpp |
| `test_beta_enhanced.cpp` | 16 | KEEP |  |
| `test_beta_quantile_accuracy.cpp` | 10 | FIX | (BudgetUsage) |
| `test_binomial_basic.cpp` | 8 | MERGE | into test_binomial_enhanced.cpp |
| `test_binomial_enhanced.cpp` | 18 | KEEP |  |
| `test_cauchy_basic.cpp` | 8 | MERGE | into test_cauchy_enhanced.cpp |
| `test_cauchy_enhanced.cpp` | 21 | KEEP |  |
| `test_chi_squared_basic.cpp` | 8 | MERGE | into test_chi_squared_enhanced.cpp |
| `test_chi_squared_enhanced.cpp` | 13 | KEEP |  |
| `test_concurrency_gates.cpp` | 7 | KEEP |  |
| `test_concurrency_stress.cpp` | 109 | KEEP |  |
| `test_constants.cpp` | 15 | FIX |  |
| `test_contract_gates.cpp` | 82 | KEEP |  |
| `test_copy_move_cache.cpp` | 27 | KEEP |  |
| `test_copy_move_fix.cpp` | 5 | MERGE | static_asserts into test_copy_move_cache.cpp, REMOVE the rest |
| `test_corvus_adoption_guards.cpp` | 11 | KEEP |  |
| `test_cpu_detection.cpp` | 9 | REMOVE | (test_simd_dispatch_gates.cpp checks CPUID gates; test_platform_optimizations/test_system_capabilities exist) |
| `test_discrete_analysis.cpp` | 11 | FIX |  |
| `test_discrete_basic.cpp` | 8 | REMOVE | (enhanced covers S6/S8; first move a reset() check if wanted) |
| `test_discrete_enhanced.cpp` | 17 | FIX |  |
| `test_discrete_pmf_accuracy.cpp` | 4 | KEEP |  |
| `test_discrete_quantile_bounds.cpp` | 12 | KEEP | (tighten stale tolerances) |
| `test_dispatch_by_work.cpp` | 6 | KEEP |  |
| `test_distribution_analysis.cpp` | 17 | KEEP | (add reference values) |
| `test_distribution_identities.cpp` | 31 | FIX |  |
| `test_dynamic_linking.cpp` | 1 | FIX | asserts nothing; check values against the shared library |
| `test_erlang_basic.cpp` | 8 | MERGE | into test_erlang_enhanced.cpp |
| `test_erlang_enhanced.cpp` | 18 | KEEP |  |
| `test_error_handling_comprehensive.cpp` | 6 | FIX |  |
| `test_exponential_basic.cpp` | 8 | REMOVE | (enhanced covers S6/S8; first move a reset() check if wanted); CMake also builds it against the shared library (tests/CMakeLists.txt:869-870), so keep test_dynamic_linking or repoint |
| `test_exponential_enhanced.cpp` | 16 | FIX |  |
| `test_fisher_f_basic.cpp` | 8 | MERGE | into test_fisher_f_enhanced.cpp |
| `test_fisher_f_enhanced.cpp` | 25 | KEEP |  |
| `test_fisher_f_fit.cpp` | 5 | KEEP |  |
| `test_fit_reproducible.cpp` | 5 | KEEP |  |
| `test_fit_rules.cpp` | 7 | KEEP |  |
| `test_gamma_basic.cpp` | 8 | REMOVE | (enhanced covers S6/S8; first move a reset() check if wanted) |
| `test_gamma_density_accuracy.cpp` | 2 | KEEP |  |
| `test_gamma_enhanced.cpp` | 20 | FIX |  |
| `test_gamma_quantile_accuracy.cpp` | 8 | KEEP | (move the wall-clock assert) |
| `test_gaussian_analysis.cpp` | 42 | FIX | (add reference values; fix ShapiroWilk cases) |
| `test_gaussian_basic.cpp` | 8 | REMOVE | (enhanced covers S6/S8; first move a reset() check if wanted); CMake also builds it against the shared library (tests/CMakeLists.txt:869-870), so keep test_dynamic_linking or repoint |
| `test_gaussian_cdf_accuracy.cpp` | 4 | FIX | (NaN passes the main sweep) |
| `test_gaussian_enhanced.cpp` | 22 | FIX |  |
| `test_geometric_basic.cpp` | 8 | MERGE | into test_geometric_enhanced.cpp |
| `test_geometric_enhanced.cpp` | 17 | KEEP |  |
| `test_goodness_of_fit.cpp` | 15 | KEEP | (add reference values) |
| `test_grain_sizes.cpp` | 1 | MERGE | into test_constants.cpp |
| `test_gumbel_basic.cpp` | 8 | MERGE | into test_gumbel_enhanced.cpp |
| `test_gumbel_enhanced.cpp` | 20 | KEEP |  |
| `test_half_normal_basic.cpp` | 8 | MERGE | into test_half_normal_enhanced.cpp |
| `test_half_normal_enhanced.cpp` | 17 | KEEP |  |
| `test_header_facts.cpp` | 2 | KEEP |  |
| `test_incomplete_gamma_beta_accuracy.cpp` | 13 | KEEP |  |
| `test_integration_workflow.cpp` | 12 | FIX | (tighten; much repeats other files) |
| `test_inverse_gamma_basic.cpp` | 8 | MERGE | into test_inverse_gamma_enhanced.cpp |
| `test_inverse_gamma_enhanced.cpp` | 21 | KEEP |  |
| `test_io_fit_fuzz.cpp` | 27 | FIX |  |
| `test_laplace_basic.cpp` | 8 | MERGE | into test_laplace_enhanced.cpp |
| `test_laplace_enhanced.cpp` | 19 | KEEP |  |
| `test_log1p_density_batches.cpp` | 3 | KEEP |  |
| `test_log_beta_and_pvalues.cpp` | 4 | KEEP |  |
| `test_log_special_gates.cpp` | 8 | KEEP | (LogNormal case MERGE into test_batch_nan_gates) |
| `test_logistic_basic.cpp` | 8 | MERGE | into test_logistic_enhanced.cpp |
| `test_logistic_enhanced.cpp` | 19 | KEEP |  |
| `test_lognormal_basic.cpp` | 8 | MERGE | into test_lognormal_enhanced.cpp |
| `test_lognormal_cdf_accuracy.cpp` | 3 | FIX | (NaN passes the main sweep) |
| `test_lognormal_enhanced.cpp` | 20 | FIX |  |
| `test_math_comprehensive.cpp` | 14 | FIX |  |
| `test_negative_binomial_basic.cpp` | 8 | MERGE | into test_negative_binomial_enhanced.cpp |
| `test_negative_binomial_enhanced.cpp` | 18 | FIX |  |
| `test_numerical_safety.cpp` | 7 | FIX |  |
| `test_parallel_batch_gates.cpp` | 1 | KEEP |  |
| `test_parallel_exception_propagation.cpp` | 7 | KEEP |  |
| `test_parameter_updates.cpp` | 7 | FIX | (two race cases cannot fail) |
| `test_pareto_basic.cpp` | 8 | MERGE | into test_pareto_enhanced.cpp |
| `test_pareto_enhanced.cpp` | 21 | FIX |  |
| `test_performance_dispatcher.cpp` | 5 | MERGE | into test_dispatch_by_work.cpp |
| `test_performance_initialization.cpp` | 5 | FIX |  |
| `test_platform_optimizations.cpp` | 15 | FIX | (delete the 4-5 print-only cases; keep CpuDetectionAPI) |
| `test_poisson_analysis.cpp` | 13 | KEEP | (add reference values) |
| `test_poisson_basic.cpp` | 8 | REMOVE | (enhanced covers S6/S8; first move a reset() check if wanted) |
| `test_poisson_enhanced.cpp` | 16 | FIX |  |
| `test_pool_idle_wake_guards.cpp` | 2 | KEEP |  |
| `test_pool_nested_concurrent.cpp` | 6 | KEEP |  |
| `test_pool_slow_worker_guard.cpp` | 1 | KEEP |  |
| `test_pool_submit_batch_rollback.cpp` | 1 | KEEP |  |
| `test_pool_unload_windows.cpp (+ pool_unload_plugin.cpp)` | 4 | KEEP |  |
| `test_portable_fma.cpp` | 3 | KEEP | (PortableIsStdFma adds little) |
| `test_probit_accuracy.cpp` | 3 | KEEP |  |
| `test_rayleigh_basic.cpp` | 8 | MERGE | into test_rayleigh_enhanced.cpp |
| `test_rayleigh_enhanced.cpp` | 18 | KEEP |  |
| `test_simd_comprehensive.cpp` | 7 | REMOVE | (move the erf sweep into a GTest with EXPECT if test_batch_kernels does not cover it) |
| `test_simd_dispatch_gates.cpp` | 3 | FIX | (name promises more than hardware lets it see) |
| `test_simd_neon_cos_accuracy.cpp` | 4 | MERGE | into test_trig_ulp_gates (keep symmetry) |
| `test_simd_neon_exp_accuracy.cpp` | 2 | KEEP | (NEON only) |
| `test_simd_neon_log_accuracy.cpp` | 3 | KEEP | (NEON only) |
| `test_simd_policy.cpp` | 7 | FIX | (fold into 3) |
| `test_snapshot_consistency.cpp` | 8 | KEEP |  |
| `test_statistical_utilities.cpp` | 18 | KEEP | (strengthen moments) |
| `test_student_t_basic.cpp` | 8 | MERGE | into test_student_t_enhanced.cpp |
| `test_student_t_enhanced.cpp` | 16 | KEEP |  |
| `test_student_t_tails.cpp` | 6 | KEEP |  |
| `test_submit_failure.cpp` | 3 | KEEP |  |
| `test_support_boundary_gates.cpp` | 8 | KEEP |  |
| `test_survival_tails.cpp` | 12 | KEEP |  |
| `test_system_capabilities.cpp` | 9 | MERGE | (ReasonableSystemValues + PlatformSpecificFeatures kept; drop the rest) |
| `test_tail_and_tie_accuracy.cpp` | 10 | KEEP |  |
| `test_text_format.cpp` | 3 | KEEP |  |
| `test_thread_pool.cpp` | 23 | FIX | (drop the first half's smoke cases; keep the rest) |
| `test_trig_ulp_gates.cpp` | 20 | KEEP |  |
| `test_truncated_normal_basic.cpp` | 8 | MERGE | into test_truncated_normal_enhanced.cpp |
| `test_truncated_normal_enhanced.cpp` | 27 | KEEP |  |
| `test_uniform_basic.cpp` | 8 | REMOVE | (enhanced covers S6/S8; first move a reset() check if wanted) |
| `test_uniform_enhanced.cpp` | 16 | FIX |  |
| `test_vector_expm1.cpp` | 4 | KEEP |  |
| `test_vector_log1p.cpp` | 4 | KEEP |  |
| `test_von_mises_basic.cpp` | 8 | MERGE | into test_von_mises_enhanced.cpp |
| `test_von_mises_enhanced.cpp` | 17 | FIX |  |
| `test_von_mises_tails.cpp` | 4 | KEEP |  |
| `test_vonmises_cdf_accuracy.cpp` | 4 | FIX |  |
| `test_weibull_basic.cpp` | 8 | MERGE | into test_weibull_enhanced.cpp |
| `test_weibull_enhanced.cpp` | 18 | KEEP |  |
