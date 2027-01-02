# libstats — Plan / Status

State only: what is decided, open, or next. Release contents are in
`CHANGELOG.md`, per-version validation in `docs/VALIDATION_HISTORY.md`,
conventions and commands in `AGENTS.md`.

History is in git, not here. This file was pruned on 2026-12-24: the text
before this prune (the fleet legs' status lines, the pool design's
experiments E1–E4 and their runbooks, the step-7 sittings and their
findings in full) is in `git show 0296770d:PLAN.md`. The prune of
2026-11-21 removed the adoption branch's rebuild and CI narrative, the
session logs of 2026-11-16 to 2026-11-21, the v2.5.0 release record and
its runbook: `git show e1a11ec:PLAN.md`. Earlier history (shipped
releases, closed milestones, the 2026-08-21 review, the corvus spike) is
in `git show f508b12:PLAN.md`. Each fixed issue carries a status comment
naming its commits. Labels that code, tools and evidence cite are kept
here, or listed under "Labels cited from elsewhere".

Machines: **Z** Zen 4 (AVX-512, Windows), **K** Kaby Lake (AVX2, macOS),
**I** Ivy Bridge (AVX without FMA, Linux), **M** M1 (NEON, macOS), **C**
Coffee Lake (AVX2, macOS; optional). Each machine checks its own code and
binaries, and this file carries the results between them. Move a binary only where
comparing several on one machine is worth it [DECIDED, user, 2026-12-29]. V and P are forced VECTORIZED and
forced PARALLEL; P ÷ V below 1 means PARALLEL is faster.

## Way ahead to v3.0.0 [DECIDED, user, 2026-12-24]

Finish every change to results, costs or the measuring method, then freeze
`src/`, then recapture once. Where an older entry below disagrees (the hold
of 2026-12-21, "when step 7 ends, take stock"), this section wins. Findings
F1–F17 and S1–S17: `docs/PLACEMENT_SENSITIVITY_AUDIT.md` and
`docs/SIMD_THREADING_AUDIT.md`. Steps 1, 2 and 3 are done: dispatch by work is in dev, and
proposals 2 to 6 of "What the probes decide" are decided. Steps 4.1 to
4.3 and items 1 to 3 of step 4.4 are in dev; the 4.4 check is done on
all five machines. The deferred `src/` fixes are in dev, with the short first block (F9) for the
AVX tier. Steps 4.5 and 4.6 are in dev; the correctness part of the test audit is done on Z. The visit before the freeze is done: all
five machines pass. **`src/` and `include/` are frozen at `8532ae17`** [DECIDED, user, 2027-01-02]. **Next:**
"Accuracy runbook" on K, I and M, at the same time. When all four machines' accuracy has passed: "Sitting runbook" on Z, then on K, I and M
at the same time.

**Every run starts from one launch commit, `9dbb4605`** [DECIDED, user, 2027-01-02]. After it only results are pushed: evidence,
accuracy tables, this file, and each sitting's own costs and work figure. Both runbooks check that first. If the library, a test or a tool must change,
all runs stop, and the user names a new launch commit and what is repeated.

**Accuracy on all four machines first, then timing; never at once** [DECIDED, user, 2027-01-02]. A wrong result means a fix in
`src/`, which voids every timing; a sitting changes which strategy runs, not its results. Z sits first, because the whole sitting has never been run.

**Where each machine stands** (update your own column when you push; steps
3, 4 and 6 are not per machine):

| Step | Z | K | I | M | C (optional) |
|---|---|---|---|---|---|
| 1. Baseline | done | done | done | done | done |
| 2. Probes ("Probe runbook") | done 2026-12-25 | done 2026-12-25 | done 2026-12-26 | done 2026-12-26 | done 2026-12-25 |
| Trial capture and slow-cell check ("Step 7 runbook", 0) | done 2026-12-31 | – | – | – | – |
| 4.4 check ("4.4 check runbook") | done 2026-12-28 | done 2026-12-29 | done 2026-12-29 | done 2026-12-29 | done 2026-12-29 |
| One visit before the freeze ("Joint visit runbook", below) | done 2027-01-02 | done 2027-01-02 | done 2027-01-02 | done 2027-01-02 | done 2027-01-02 |
| L2, L2b ("Accuracy runbook"), from the freeze, any order | done 2027-01-02 | to do | to do | to do | optional |
| 5. Sitting ("Sitting runbook") | after all accuracy | after Z | after Z | after Z | – |

What follows from the probes' rows is decided in "What the probes decide", below.

1. **Baseline [done on all five machines and in CI, 2026-12-24].**
   `main` merged (`0296770d`), corvus pinned at v1.3.0, the one-value
   wrappers replaced by corvus's scalar forms, this file pruned. The pin
   moved no result on any machine: "corvus v1.3.0 is released" and the
   "Sweep runbook" table there. The probes can start.
   `corvus::limit_target` is not used in the library: it is process-wide
   and not thread-safe.
2. **Probes [done on all five machines, 2026-12-26]** (placement
   audit §4), on the machines the audit names [user, 2026-12-24]: P1 and per-element cost across parameters (#353) on
   every machine; P2 on K, then I and M, with Z as the control; P3 on Z,
   with K for contrast; P4 on Z and I; P5 and P7 on Z. C may repeat
   whatever K runs, here and in later steps; its runs are optional and
   nothing waits for them. The programs and the "Probe runbook" (end of
   this file) are ready; all five have run them (rows there), on the
   same `src/`.
   P6 (F7) belongs to #359, v3.1.0.
3. **Settle the dispatch design, before any capture [done, 2026-12-27]:** #353, the fixed
   element gate (#307), and what the bench charges for (F8, F11). The
   performance-measurement audit is done, its bench fixes with it ("After
   the legs", 4). The bench changes it calls for (proposals 2 and 3) are
   [to do], before the freeze.
4. **Library changes, in this order.**
   1. FP contraction off project-wide [done, 2026-12-27, on
      `v3/fp-contract-off`]. Native and portable now agree but for Gaussian
      `fit` (4.6); Beta SCALAR differs only in the sign of a NaN. Costs and
      accuracy: `docs/bench-evidence/2026-12-27-Z-fp-contraction/`.
   2. In-file loops into dispatched kernels (F5, and F3 with it), tested
      as bit-identical against 4.1. InverseGamma's serial passes go into
      its slices here (#321, #178). The kernels settle the edges in the
      same pass, without a branch, in place of the fix-up passes (#361).
      Write them with explicit vectors: GCC 15.2 at `-O3` leaves the plain
      same-pass loop scalar for AVX and AVX2, where clang vectorizes it, so
      relying on the compiler may slow I down (its GCC 13.3 not checked).
      Compare bits with that folder's `bitcheck.cpp`. The
      order, the design and the decisions: "Step 4.2 plan", below.
      Branch around the rare-case constants in `vector_log_avx512`, and check
      the `exp` and SSE2 kernels for the same loads (measurement audit, M1).
   3. SIMD tails and small batches through the vector code (S4; changes
      bits). `vector_expm1` in the Exponential and Rayleigh CDFs. Spelled
      fusions where 4.1 lost speed or accuracy: large-shape Beta (1.15×) and
      Gamma; large-count Poisson (1.3×), Binomial and NegBinomial need their
      own kernel first. Then the density fixes #314, #315 and #317 (change bits).
      Order, evidence and decisions: "Step 4.3 plan", below.
   4. (Read "Z: what F1 is" and "Z: how to read the verdicts", probe
      runbook, first.) Blocks of 1,024 for VECTORIZED (F2), the first block
      short so that the output is aligned (F9), and a block copied through the
      stack when the output lies just past the input (F1), if its test passes:
      proposals 4 to 6. *Changed, 2026-12-28:* one pass for the cheap steps
      first; F2 and F9 only if K or I still needs them; F1 documented, no copy
      ("Step 4.4 plan"). Then every machine runs the "4.4 check runbook".
      F4, F6 and F10 are dropped.
   5. `LIBSTATS_PORTABLE` on by default [done, 2026-12-30, #380]:
      "Step 4.5", below.
   6. Gaussian `fit` (S8, #283), the S10 items and #181, the public
      parallel helpers (#284, #319), the breaking parts of #220, include
      cleanup (#343, #344). Decisions: "Step 4.6", below.
5. **Freeze `src/` [done, 2027-01-02], then one sitting per machine: Z first, then K, I and M at once.** L2,
   L2b, costs, the work figure, the AUTO check, and the #156 regression check. K
   varies the environment size between runs (corvus #120). K's slow-cell test
   ("4.4 check runbook") must have been read first, and the correctness part of the
   test audit (step 6) must be done.
6. **Release:** apply the costs and work figures, then "After the legs", steps 5 and 6.
   **Audit every test first** [DECIDED, user, 2026-12-29]: does it test what it claims, and
   does its result depend only on that? A test that proves nothing is fixed or removed. The case that
   showed it, `test_parallel_backend_selection` (#373, fixed in #374), had two faults: it relied on
   a second thread starting within the 34 ms its work took, and repeated in one process it
   passed 1 time in 50, because a per-thread flag was never reset.
   - *Timing.* **Done on Z** [2027-01-02], report `docs/TEST_TIMING_AUDIT.md`, in #418. With every SIMD kernel disabled no speedup test failed;
     two new tests now do. `test_code_layout` failed half its quiet runs on Windows, from the clock's tick; fixed. K shows at its sitting that the guard
     still fails without the layout options. The five PARALLEL speedup bars that could not detect a serial PARALLEL are removed [DECIDED, user, 2027-01-02], in #419.
   - *Correctness.* For each test, name the defect that should make it fail, then plant that defect
     in a scratch copy and see it fail. Look for: no assertion, or one that cannot fail; expected
     values computed by the code under test; tolerances wide enough to hide the defect; cases that
     skip on every machine; tests that repeat another; state kept between cases or repeats.
     **Done on Z** [2027-01-01], report `docs/TEST_CORRECTNESS_AUDIT.md`. Each of the 1,430 correctness cases was seen to
     fail on a planted defect, except seven that proved nothing. Merged: #397 to #411.
     - Those seven are removed, and five cases that `test_analysis_reference.cpp` covers better [DECIDED, user,
       2027-01-01].
     - K, I and M run the library fixes of the audit (#399, #400, #401 and the entropy PR) at the joint
       visit ("One visit before the freeze"), which runs the suite; no separate rerun [DERIVED].
     - `getEntropy()` of the negative binomial, and of the binomial above n = 1000, was the normal
       approximation, and negative for small variance: fixed in its own PR [DECIDED, user, 2027-01-01],
       on `v3/count-entropy`. The geometric's `log(1 - p)` at small p is fixed with it.
     - The Poisson entropy above lambda = 20 was up to 1e-4 off: fixed in the same PR (#403) [DECIDED,
       user, 2027-01-01].
     - Subtractions of nearly equal values, in the moments, entropies, fits and Anderson-Darling, are
       fixed before the runbook [DECIDED, user, 2027-01-01], in #405. It covers what was left
       of #245 and #246. The rule is in `AGENTS.md`, the test is `test_cancellation_accuracy`. K, I and M
       run it at the joint visit. The Weibull fit still throws from shape 1e6, its documented limit.
     - Three library defects the audit found are fixed in #399 [DECIDED,
       user, 2026-12-31]: p-values of `likelihoodRatioTest` and `chiSquaredGoodnessOfFit` below 1e-16
       read 0; the Hampel weight jumped at 2c; the Cauchy CDF and survival read 0 past the overflow
       of z.
     - The analysis functions are fixed before the runbook [DECIDED, user, 2027-01-01], on
       `v3/analysis-fixes` (#406): rejection rates and p-values of the hypothesis tests, chi-squared cells over
       the whole support, results that changed with the units of the data, NaN. Tests:
       `test_analysis_reference`, `test_analysis_properties`. K, I and M run it at the joint visit.
     - `operator==` compares parameters exactly [DECIDED, user, 2027-01-01], in #407. It
       compared within an absolute 1e-8 or 1e-15, so `Exponential(1e-9)` equalled `Exponential(5e-9)`.
     - `isApproximatelyEqual` compares the parameters with a relative tolerance [DECIDED, user,
       2027-01-01], in #407. It compared mean, variance and support within an absolute one: a Cauchy
       differed from itself and Student-t 1.2 equalled 1.9.
     - Student-t samples at small nu follow the CDF, and Gamma's private `fitMethodOfMoments`, unused since
       v2.0.0, is gone [DECIDED, user, 2027-01-01], in #408. At nu = 0.01, 2.4% of the
       samples were infinite; 0.08% is right.
     - Three more wrong results are fixed in the same PR [DECIDED, user, 2027-01-01]:
       `DiscreteDistribution::chiSquaredGoodnessOfFitTest` and `discreteUniformityTest` left out values
       outside the range and NaN (p = 1 with half the data impossible); Beta's moments at extreme shapes
       (#369); the truncated normal variance on windows below 1e-154 sigma (#273). #138, #243 to #246 and
       #252 were fixed before and are closed.
     - Seven more wrong results, found by testing every class for the patterns fixed in one or two
       [DECIDED, user, 2027-01-01], in #409, before the runbook: the uniformity
       test never rejected; the chi-squared fit was the sample mean; Weibull and Pareto lost digits at
       large shapes; Logistic, Erlang and Gumbel fits depended on the units; Beta, F and negative
       binomial samples spread too widely from shapes near 1e16; skewness and kurtosis of rare counts
       read 0; Pareto's moments overflowed. Weibull and Pareto density kernels changed, so
       their timings on K, I and M must come from this code or later.
     - The `stats::detail` helpers that nothing calls or tests are removed, and
       `ValidationResult::getWorstPValue` keeps a NaN [DECIDED, user, 2027-01-01], in
       #410. Five were declared and never defined; six gave wrong results.
     - The SIMD tier gates are tested for each CPU feature they require [DECIDED, user, 2027-01-01], in
       #411: the rules in `src/simd_gates.h` take the feature record. The AVX-512
       tier now needs AVX2 and FMA too: cl.exe uses both in its kernels.
     - The accuracy bugs set aside for the patch milestone are fixed before the freeze [DECIDED, user,
       2027-01-01], in #412: #215, #269, #277, #318, #334, and Pareto's quantile, which had
       #334's fault. #182, #249 and #253 no longer reproduce; #250 is down to 2 ulp and #263 to 3 ulp,
       and both stay. No batch kernel changed.
     - *Final check on Z* [DERIVED, 2027-01-01], off-grid seeds 213, 777 and 2027, about 34,000 rows: 0
       contract violations. Every CDF, survival and quantile error over 8 eps, and every density
       error over 30, is within twice what rounding the inputs explains, but for two. One Beta survival reference
       of the oracle is wrong. Rayleigh densities lose up to 300 eps where x and sigma are both
       below about 1e-65 (left).
     - `LogSpaceOps::logSumExp` and the matrix forms propagate a NaN, as `logSumExpArray` does; so do
       `safeLog` and `precomputeLogMatrix`, where negatives stay log-zero [DECIDED, user, 2026-12-31];
       in #400.
     - The rest of the NaN-hiding helpers return NaN for NaN [DECIDED, user, 2026-12-31]; merged
       in #401. The KS and AD tests are
       in it: with NaN data the KS test gave statistic 0 and p = 1. The helpers:
       `isLogZero`, the `safety.h` scalar and `vector_` forms of `safe_log`, `safe_exp`, `safe_sqrt`,
       `clamp_probability` and `clamp_log_probability`, and `log_sum_exp`, `clamp_safe` and
       `safe_divide` in `math_utils.h`.
   - *Three older tools* [trial on Z, 2026-12-31]: four defects planted (a Gaussian field read outside its
     lock, a quantile 1e-4 off for p in 0.21 to 0.25, a wrong element past 8,192, a wrong element on a
     helper thread). The suite caught all four. `toctou_validator` missed the first in 17 million
     reads. `parallel_correctness_verification` missed the last two: it never calls the library's batch
     or pool code. `quantile_accuracy` caught the second, as `test_distribution_identities` did.
     All three are retired (#391) [DECIDED, user, 2026-12-31].
   - *Timing.* Look for: a race against a fixed amount of work or a short sleep; assumed core, cache
     or thread counts; timing assertions without the `timing` label. Start from the 45 files in
     `tests/` that use a clock, a sleep or the core count. Wait for the event with a generous
     limit instead. Label a test `timing` only if speed is what it checks: CI never runs it then.
   - *Coverage by class.* Four files say "all 19 distributions" and leave out the eight added since
     (Bernoulli, Erlang, F, Gumbel, HalfNormal, InverseGamma, Logistic, TruncatedNormal):
     `tests/test_batch_nan_gates.cpp`, `tools/toctou_validator.cpp`,
     `tools/parallel_correctness_verification.cpp` and `tools/quantile_accuracy.cpp`
     [DERIVED, 2026-12-30]. **Every class is covered for each property** [DECIDED, user,
     2026-12-30]: extend the test or write one, unless the test is retired for another reason.
     - *Batch NaN*: no other test asserts it (`test_batch_agreement` sends NaN but compares only
       batches with each other), so the gate is extended to all 27, on its own branch.
     - *The three tools* [DECIDED, user, 2026-12-30]: retire one if the defect it was built to find
       became a test when it was fixed. Read so far [DERIVED]; plant the defect to confirm:
       `toctou_validator` (torn cache reads, 10 % tolerance) is covered by `test_concurrency_stress`,
       all 27 bit for bit. `quantile_accuracy` found three defects in June: Gaussian Newton steps
       for p in 0.204 to 0.252, the Gamma(2, 1) lower tail, and Beta(2, 3) below p = 0.06;
       `test_distribution_identities` checks F(Q(p)) = p for all 27, but whether its p values reach
       those three is not checked. `parallel_correctness_verification` calls the scalar methods from its
       own threads and never a batch, so it does not test the library's PARALLEL path, although
       `tools/README.md` says so; `test_batch_agreement` does.
   - *Run* the correctness suite repeated, in random order and on a loaded machine.
   - *Report* as an audit: findings by severity, file and line, and for each test keep, fix, merge or
     remove. The user approves removals.
   - *When* [DECIDED, user, 2026-12-29]: the correctness part before the freeze (step 5), after the
     deferred `src/` fixes, because it may find library defects and a fix in `src/` after the freeze
     voids the sittings. The timing part after the freeze and **before the sittings** [DECIDED, user, 2027-01-02],
     because each sitting runs the timing tests.

Decisions behind it:
- **S4, batch agreement.** Every batch call gives an element the same bits
  whatever its position, the batch's length or the strategy. Only the
  scalar methods, FORCE_SCALAR and (4.3, decision 1) MINIMIZE_LATENCY may
  differ, in the last bits. AUTO stops
  choosing SCALAR for small batches, so those no longer mix parameter
  states.
- **Accuracy after each change of bits [user, 2026-12-24].** On Z, the row
  gate and the off-grid sweep run after 4.1, after 4.3's tails, and after
  4.3's density fixes, so that a worse row points to one change. All four
  machines run both once more after the freeze (step 5).
- **#353.** Bernoulli and Geometric dispatch on their own rows and costs.
  The parameter probe then decides between cost by parameter and a
  documented limit.
- **F2.** Blocking goes into v3.0.0 if P2 confirms it on K. If it does not,
  discuss before going on.
- **AVX2 machine.** K stays the official one through v3.0.0. C (Coffee
  Lake) adds measurements beside it; whether C replaces K is decided after
  the release.
- **Not in v3.0.0:** batch quantiles (#338), the scalar call's lock cost
  (F7, #359) and passing the caller's floating-point state to helpers
  (S9, #360). They are milestone #11, v3.1.0 "Call paths", between the
  patch milestone and New Distributions (now v3.2.0), so that new
  distributions are written once, on the final call paths. #217 (patch
  milestone) comes before #359: it routes every lock through `withCacheSnapshot`.
- **Pulled into v3.0.0 [user, 2026-12-24]:** the 11 later-milestone issues
  that would void a threshold row, change results in code this release
  rewrites, or need a breaking change: #307, #321, #178, #283, #181, #314,
  #315, #317, #284, #319, #220. #307 comes in as the gate only;
  thresholds by pool state stay v3.1.x. Its text still says "Not for
  v3.0.0"; this entry wins. #220: settle the breaking parts here, the rest
  may stay open.
- **v3.0.1 is kept for the first urgent bug [user, 2026-12-24].** The 24
  issues left in the patch milestone ship as whichever v3.0.x they are
  ready for.

### Step 4.5: portable by default [DERIVED, Z, 2026-12-30]

Windows only: the other platforms never had a global flag. Portable against native, both compilers:
- *Bits*: 17,169 batch hashes and 33,600 overflow batches. cl.exe: 0 differ. clang-cl: two differ,
  both Gaussian `fit` (#283, step 4.6). Suites pass: clang-cl 149, cl.exe 148; no compiler warning.
- *Guard*: `test_portable_objects` finds no AVX or later instruction outside `src/simd_avx*.cpp`; the
  same script fails on both native builds.
- *Speed*, a desk run and so indicative, clang-cl: VECTORIZED at 4,096 elements has a median of 1.003× over
  90 rows, 16 over 1.05×. The worst are scalar loops: Student-t CDF 1.22× (ν = 5.5), Bernoulli,
  Poisson and Geometric densities 1.12–1.17×. At 16 elements the median is 1.04×; single calls 1.01×,
  worst 1.28× (Poisson LogPDF, large λ). cl.exe: medians 1.00×, Student-t CDF 1.12×. *Cause*, for
  Student-t: `math_utils.cpp` built with `/arch:AVX` alone, no FMA, regains the speed, so it is the older
  instruction encoding and not `fma_portable`'s call. **Accepted**
  [DECIDED, user, 2026-12-30]; #368 and #370 may win some of it back.
- **Z's build trees keep the old value in their cache.** Before the sitting, configure `build-clangcl` with
  `-DLIBSTATS_PORTABLE=ON` and rebuild, or the capture measures a build
  that nobody gets by default. (The one in `libstats-avx-head` is ON; the one in `libstats-v3.0.0` is OFF.) The costs of the rows above change with it.
- *Kernel files emit no shared inline function* since #394; `test_portable_kernels` guards it.

### Step 4.6: public contracts and helpers [DECIDED, user, 2026-12-30]

Each item gets a two-sided test and, where it breaks, a MIGRATION_GUIDE entry.
Evidence: a probe of all 27 classes, clang-cl release build on Z.

**#220:**

1. *Moments.* Survival and hazard are done. A moment that is infinite returns
   +inf; NaN means undefined. Student-t, InverseGamma and F return NaN for some
   infinite ones today. Binomial and NegativeBinomial return their median, not NaN.
2. *Text.* One format, `<Class>(key=value, key=value)`, ASCII, `max_digits10`, and
   it reads back exactly. Poisson and Discrete change name; `λ` becomes `lambda`.
   The readers still accept the v2 forms, and stop after the `)`: Gaussian, Uniform,
   Discrete, Beta and TruncatedNormal now drop the rest of the line. pylibstats
   uses this text as `repr`.
3. *Sampler stream.* `sample(rng, n)` need not equal n calls of `sample(rng)`; say so,
   change no code. It differs in nine classes: the eight in #220, and Beta.
4. *Fit.* Accept any data for which the estimate is defined; else throw. So
   Exponential and Rayleigh accept 0 (not all zeros), and Poisson needs 1 value, not 5.
   LogNormal, Pareto, Cauchy and VonMises throw on constant data, where they now
   return a made-up scale. F throws when its fit reaches a clamp (data from F(2, 2)
   gave d1 = 0.001).
5. *Atomic getters.* Remove all 39 (23 classes); only tests call them. **Done**, with the
   atomic copies in 25 classes that nothing else read.
6. *`detail` types.* `PerformanceHint` and `DistributionType` move to `stats`;
   `detail` keeps aliases. `PerformanceHint::thread_count`, which does nothing, goes.

**#284:** remove `parallelReduce`, `parallelSum`, `parallelMean`, `parallelVariance`,
`parallelStatOperation` and `safe_reduce` in v3.0.0, with their tests and the demo's use.
No release marked them deprecated, so the migration guide says it. `parallelReduce` also adds
`init` once per chunk (S10): 1,000 ones from 10 gave 1,510. `get_adaptive_grain_size` goes
when #283 stops using it. The other `safe_*` wrappers stay with #319. **Done**, all of it; the
four backend reductions behind `safe_reduce` went too.

**#319** [DECIDED, user, 2026-12-30]: remove every `safe_*` wrapper, with all its backends. No
library code has called one since #283. It takes the unreachable Windows thread-pool and OpenMP
code, and the per-backend exception rule, with it. The exceptions question stays only for
`ParallelUtils`, which already rethrows on the caller.

**Smallest spread `fit` accepts** [DECIDED, user, 2026-12-30]: reject only data with zero spread,
not a standard deviation of 1e-12 or less. Goes with #220 item 4.

**Order:** #283 [in dev, #383], then the unused helpers [in dev, #384]. The rest is seven pull
requests, one worktree each (`libstats-46-<name>`, branch `v3/4.6-<name>`):

| # | Branch | Holds |
|---|---|---|
| 1 | `moments` | #220 item 1 |
| 2 | `fit-rules` | #220 item 4, the smallest spread |
| 3 | `text-format` | #220 item 2 |
| 4 | `thread-safety` | S10: failed `submit`, double CPU detection; #181; S15; S17 |
| 5 | `detail-types` | #220 items 6 and 3 |
| 6 | `safe-wrappers` | #319 |
| 7 | `includes` | #343, #344, S10's header macros; last, it touches what the others edit |

**Done** [2026-12-31]: all seven are in dev, #386 to #389 and #392 to #394, with two branches added on
the way: `v3/4.6-f-fit` #390 (F by maximum likelihood) and `v3/4.6-retire-tools` #391. The
correctness suites of clang-cl, cl.exe, GCC 15 and Clang 23 pass on Z without a warning, and CI is green.
Each new guard fails on the old code, except the double CPU detection fix, which has no test. Closed:
#181, #220, #319, #343, #344. The correctness part of the test audit is done (step 6 of "Way ahead"). **Next: the
joint visit, by its runbook below.**
- *Not run here*: macOS and NEON, and the installed package. CI covers both.
- *Beyond the decisions above* [DECIDED, user, 2026-12-31]: `fit` on equal values also throws in Beta,
  Erlang, Gamma and Gumbel; one unusable dataset makes `parallelBatchFit` throw; `safe-wrappers` drops all
  TBB and OpenMP detection with two CMake options, and also `get_optimal_thread_count`,
  `should_use_parallel` and `should_use_distribution_parallel`, which no library code calls.
- *Cauchy `fit`* [DECIDED, user, 2026-12-31]: throws where one value is half the sample or more; R's VGAM
  documents the same condition for a unique solution.
- *Moments* [DECIDED, user, 2026-12-31]: skewness and kurtosis are NaN where the variance is infinite
  (infinity over infinity), Pareto included, and +inf where only the third or fourth moment diverges.
- *`parallelBatchFit`* [DECIDED, user, 2026-12-31]: fit every dataset that can be fitted, then throw once
  with the number of failures and the first failing index. Goes in `fit-rules` after #387, same file.
- *NegativeBinomial `fit`* [DECIDED, user, 2026-12-31]: with no more variance than its mean, data has no finite `r`; the
  limit is Poisson. The fit returns where the search stopped, and that moves with the sample size:
  605,069 for 20 fives, 3,062,068 for 2,000. It gets a fixed, documented upper limit, as Student-t has.
- *Student-t `fit` on equal values is right*: it has no location or scale, so equal values are ordinary
  data. `nu` = 1e8 is its documented Gaussian limit; twenty 3s give 0.88.
- *F `fit`* [DECIDED, user, 2026-12-31]: throwing at the clamps rejects genuine F samples. Simulated: F(5, 10) 43% at
  n = 20, 5% at 100; F(5, 5) 62% and 58%; F(5, 3) 85% and 99%. The cause is the method of moments, which
  needs d2 > 4. A maximum-likelihood trial fitted F(2, 2), F(5, 3), F(5, 5) and F(5, 10), with estimates at a
  limit in 6% or fewer at n = 20 and none at 100. `fit-rules` drops its F change; the new fit gets its own branch after it.

**#283** [built on Z, 2026-12-30, on `fix/v3.0.0-gaussian-fit`]: `src/sample_moments.h`, two serial
passes over 1,024-element blocks in 8 lanes, for the Gaussian and LogNormal fits.
`test_fit_reproducible` pins the bits; cl.exe and clang-cl on Z and GCC 15 and Clang 23 in WSL
agree, and it fails on the old code. K, I and M run it at the joint visit. Desk times, clang-cl,
Gaussian: 1,000 values 4.2 to 0.35 us, 1,000,000 values 388 to 323 us, 2 values 22 to 46 ns.

### One visit before the freeze [DECIDED, user, 2026-12-30]

Every machine checks steps 4.4, 4.5, 4.6 and the library fixes of the test audit once, by the runbook
below, each in a fresh session that knows only this branch [user, 2027-01-01]. The capture sittings come after it,
because a fault found after the freeze would void them.

**`src/` freezes when Z, K, I and M have passed and the user has read I's head check** [DECIDED, user,
2027-01-02]. A wrong result in ordinary use is fixed first, and the machines then repeat the visit. A smaller
find becomes an issue and does not hold the freeze. C is optional and holds nothing up. **The user may override
this rule, and decides what counts as a smaller find**; a machine's session may recommend, with its reasons.

### After the visit: what it leaves [DERIVED, Z, 2027-01-02]

**The condition for the freeze is met**: Z, K, I and M pass, and the user has read I's head check. All five
tested the same library: `src/`, `include/`, the root `CMakeLists.txt` and the list of expected changes are
identical at their four commits and at `8532ae17`. Since the tree CI passed (`6b440ebb`, in #416)
only a comment in `scripts/sweep_ab.sh`, this file and evidence have changed. No find asks for a library change.

Checked against the raw files: the suites (Z 128, K, I and C 123, M 121, none failed), 0 contract
violations, and I's head figures, recomputed from its CSVs. *Not explained in the evidence*: I has 25 fixed-grid
values clearly worse, the others 17 or 18. All are inside the limit; its rows were not kept.

**Decided** [user, 2027-01-02]:

1. *`src/` and `include/` are frozen at `8532ae17`.* A sitting changes only its tier's costs and work figure in
   `dispatch_thresholds.h`. Any other change there voids the sittings.
2. *No capture of Z capped at AVX2.* Its one reader, the script that derived the crossover rows, is gone.
3. *The capture times SCALAR and VECTORIZED only.* The costs and the speedup table read nothing else.
   `--strategies` brings PARALLEL back. VECTORIZED/PARALLEL ratios for the documents come from the AUTO check, whose largest
   batch is 400,000 elements, not the 2,000,000 of the older tables.
4. *The capture script varies the environment size from run to run* (K, corvus #120). With 3, in one tools PR,
   `v3/capture-tools`.
5. *Each sitting runs the timing-labelled tests and `simd_verification`* after the AUTO check; the
   timing part of the test audit comes before the sittings.
6. *Order.* L2 and L2b on all machines at once, from the freeze. The timed steps: Z first, to prove the
   procedure, then K, I and M at the same time. Their edits meet in `kParallelWorkNs`: on a conflict keep every tier's figure.
7. *The visit counts as L1.* Left: cl.exe on Z.

**What #52, #291 and #353 still need** [DERIVED, 2027-01-02; read against the code and the issues]. None
can close now; all three close with the release.

| Issue | Done | Still to measure | Where |
|---|---|---|---|
| #52 | The CDF and the densities no longer have the two causes the issue names; CDF within 1.1e-16 relative on all four tiers; bits checked at the visit | Binomial's costs on each tier; the SciPy comparison before and after | sitting, step 6; "SciPy comparison", below |
| #291 | `kAvx` is native; the forced-strategy column and the validation-target row are in the documents, from the polling pool | I's costs, work figure and AUTO check; the vector speedup column; the forced-strategy column again, at 400,000 elements | I's sitting, steps 5 to 7 and 11 |
| #353 | Dispatch by work; Bernoulli and Geometric have costs of their own; seven rows have a large-parameter cost (`test_dispatch_by_work`) | The costs are provisional: each tier's from its capture and `params` run, confirmed by its AUTO check | sitting, steps 6 and 7 |

**SciPy comparison (#52)** [OPEN; after the sittings, before the release]. On Z and K, the issue's two machines, quiet:
`benchmarks/scipy_comparison.py --sizes 1000,10000,100000,1000000` of pylibstats, Binomial's PDF and CDF read, three
runs each way in turn. *Before*: pylibstats with libstats v2.5.1. *After*: the same pylibstats with this branch and
its final costs. One Python, NumPy and SciPy for both. Record the ratios on #52 and in
`docs/SIMD_BENCHMARK_RESULTS.md`. A CDF still slower than SciPy does not hold the release: #156's cost is accepted, and the
documents state it. *Not checked*: whether pylibstats builds against this branch; if not, its v3.0.0 port comes first.

### Accuracy runbook [OPEN; Z, K, I and M, in any order; C optional]

**For a session that starts here with no other context.** You measure how accurate the frozen library is on one machine (steps
"L2" and "L2b"), record it and push. You need this section and `AGENTS.md`; nothing else in this file. Stop and ask
the user where it says *stop*. Change nothing under `src/`, `include/`, `tests/` or `tools/`.

The user starts you with, in the machine's libstats checkout:

> You are on machine K. Run `git fetch origin`, `git switch dev/v3.0.0-corvus-adoption` and
> `git pull --rebase`, one at a time. Then read "Accuracy runbook" in PLAN.md for your machine and execute it.

**Keep it apart from the timing.** This run comes first and alone; the "Sitting runbook" comes later, on a quiet machine. A
wrong result here means a fix in `src/`, which voids every timing. A sitting changes only which strategy runs, not its results, so
nothing here is repeated after it. This run needs no quiet machine, and loads it for an hour or more.

`K` stands for your machine's letter, `ISA` for its tier and `DATE` for today's date, as in 2027-01-31: write them out.

| | Z | K | I | M | C (optional) |
|---|---|---|---|---|---|
| `ISA` | `AVX-512` | `AVX2` | `AVX` | `NEON` | `AVX2` |
| Python | `python` | `python3.11` or later, with mpmath | the same | the same | the same |

- **Python:** `PY` in steps 4 and 5 stands for the Python that has mpmath: `python` on Z, else `python3` or, after the visit, perhaps
  `build-venv/bin/python`. `PY -c "import mpmath"` must succeed. If it is missing and the
  user agrees: `python3 -m venv build-venv`, then `build-venv/bin/pip install mpmath`.
- **C:** as K, with three differences. Nothing waits for C, but a result that does not pass is a finding as on any machine.
  - The AVX2 tables in `docs/ACCURACY_CHARACTERIZATION.md` are K's. Add `--no-doc` to the first command of step 4, and in step 7 expect no change to
    that file: C records only its evidence folder and its row.
  - Configure warns that the layout option is ignored (AppleClang 21). That is expected and does not affect results.
  - If there is no checkout: `git clone git@github.com:OldCrow/libstats.git`, then start as the user's message says.
- **K, M and C:** in Claude Code run everything outside the sandbox, which hides the cache sizes and the SSH agent.
- **Z:** the checkout is `C:\Users\gdwol\Development\libstats-avx-head`. Git commands that reach GitHub or commit go in PowerShell, the rest in
  Git Bash. In step 2 put this before each `cmake`, and add `-DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl` to the two that configure:
  `python -c "import sys,subprocess; sys.path.insert(0,'scripts'); import probe_run as p; sys.exit(subprocess.call(sys.argv[1:], env=p.visual_studio_environment()))"`.
  Python on Windows cannot stop a slow reference, so step 4's third command takes hours there, not one.

#### Steps

1. **Check.** `git status --short` lists no changed file, and this names no file, or only `dispatch_thresholds.h`. Anything else: *stop*.
   `9dbb4605` is the launch commit, from which every machine runs.

   ```bash
   git diff --stat 9dbb4605 HEAD -- src include tests tools scripts cmake CMakeLists.txt CMakePresets.json
   ```

2. **Build two sweep programs**: the release v2.5.1, and this branch. About five minutes; no compiler warning is expected.

   ```bash
   mkdir -p ~/Development/runs/libstats/accuracy
   git worktree add --detach ~/Development/runs/libstats/accuracy/old v2.5.1
   cmake -S ~/Development/runs/libstats/accuracy/old -B ~/Development/runs/libstats/accuracy/old/build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
   cmake --build ~/Development/runs/libstats/accuracy/old/build-release --target accuracy_sweep --parallel 4
   cmake -S . -B ~/Development/runs/libstats/accuracy/new-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_DISABLE_FIND_PACKAGE_corvus=ON
   cmake --build ~/Development/runs/libstats/accuracy/new-build --target accuracy_sweep --parallel 4
   ```

3. **Sweep.** Seconds. `replay.csv` is this branch on the release's inputs: two builds otherwise choose neighbouring ones.

   ```bash
   cd ~/Development/runs/libstats/accuracy/old && build-release/tools/accuracy_sweep ../old.csv
   ```

   Back in the checkout:

   ```bash
   ~/Development/runs/libstats/accuracy/new-build/tools/accuracy_sweep ~/Development/runs/libstats/accuracy/fixed.csv
   ~/Development/runs/libstats/accuracy/new-build/tools/accuracy_sweep ~/Development/runs/libstats/accuracy/replay.csv --grid-from ~/Development/runs/libstats/accuracy/old.csv
   ~/Development/runs/libstats/accuracy/new-build/tools/accuracy_sweep ~/Development/runs/libstats/accuracy/offgrid.csv --offgrid
   ```

   The first three files have 26,885 lines, `offgrid.csv` 11,399 on Z. The second line of `fixed.csv` must name your `ISA` and the
   commit `git rev-parse --short HEAD` prints; if not, *stop*.
4. **Score against mpmath.** Start all three at once, in the background: each uses one core. The first two took 14 minutes side by side on
   Z, the third about an hour where the time limit works. The first also rewrites your tier's tables in `docs/ACCURACY_CHARACTERIZATION.md`.

   ```bash
   PY tools/accuracy_vs_mpmath.py ~/Development/runs/libstats/accuracy/fixed.csv --rows-out ~/Development/runs/libstats/accuracy/fixed_rows.csv > ~/Development/runs/libstats/accuracy/fixed.txt 2>&1
   PY tools/accuracy_vs_mpmath.py ~/Development/runs/libstats/accuracy/old.csv --no-doc --refs-out ~/Development/runs/libstats/accuracy/refs.txt --rows-out ~/Development/runs/libstats/accuracy/old_rows.csv > ~/Development/runs/libstats/accuracy/old.txt 2>&1
   PY tools/accuracy_vs_mpmath.py ~/Development/runs/libstats/accuracy/offgrid.csv --no-doc --row-timeout 20 --budget 4 --refs-out ~/Development/runs/libstats/accuracy/offgrid_refs.txt --rows-out ~/Development/runs/libstats/accuracy/offgrid_rows.csv > ~/Development/runs/libstats/accuracy/offgrid.txt 2>&1
   ```

5. **The gate**, once `old_rows.csv` exists; a minute. It compares each result with the same one of the release:

   ```bash
   PY tools/accuracy_vs_mpmath.py ~/Development/runs/libstats/accuracy/replay.csv --no-doc --refs ~/Development/runs/libstats/accuracy/refs.txt --baseline ~/Development/runs/libstats/accuracy/old_rows.csv --rows-out ~/Development/runs/libstats/accuracy/replay_rows.csv > ~/Development/runs/libstats/accuracy/gate.txt 2>&1
   ```

   It exits with 2 when any value got worse, which is normal. Count them by method, with the limits of the visit before the freeze:

   ```bash
   PY - ~/Development/runs/libstats/accuracy <<'EOF' | tee ~/Development/runs/libstats/accuracy/worse.txt
   import collections, sys
   def load(name):
       rows = {}
       for line in open(f"{sys.argv[1]}/{name}"):
           f = line.strip().split(",")
           if line[0] != "#":
               rows[",".join(f[:5])] = [float(v) if v not in ("", "-") else None for v in f[5:7]]
       return rows
   old, new = load("old_rows.csv"), load("replay_rows.csv")
   worse, better = collections.Counter(), collections.Counter()
   for key, scores in new.items():
       method = key.split(",")[1]
       for now, was in zip(scores, old[key]):
           if now is None or was is None:
               continue
           better[method] += was > 4 and was > 2 * now + 2
           if now > 4 and now > 2 * was + 2:
               worse[method] += 1
               if now > (32 if method in ("cdf", "survival") else 4096):
                   print("OVER THE LIMIT", key, "now", now, "was", was)
   for method in better:
       print(f"{method}: {worse[method]} worse, {better[method]} better")
   EOF
   ```

   (On Z save the part between the `EOF` lines as a file and run it with the folder as its argument, if the shell refuses this form.)
6. **Read the results.**

   | Where | Passes when | Otherwise |
   |---|---|---|
   | `fixed.txt`, `offgrid.txt`: `total contract violations` | 0 in `fixed.txt`; 0 in `offgrid.txt` | *stop* |
   | `worse.txt` | no line `OVER THE LIMIT`, but for the exception below; fewer worse than better in total | *stop* |
   | `offgrid.txt`: skipped rows | only NegativeBinomial `survival` (over the time limit or 10 million terms; about 120) and Fisher F `quantile` ("1 - p inexact", 21 on Z) | show the others to the user |
   | `offgrid_rows.csv`: the 20 highest scores | densities at large shape or in a steep tail, in the hundreds | show the user any CDF, survival or quantile over the limits above |

   *The exception:* `logpdf` where the log density itself is almost 0. A relative score means nothing there; look the row up in `replay.csv` and
   pass it if the value is below 1e-9 in size. Two Laplace rows on Z (spread 1e-6, x = ±1.3122e-05) are of this kind: the result is 2e-15.

   *Known off-grid on Z, no finding:* about 50 rows more have no score because the right answer is infinite; the scorer checks those as contracts.
   Fisher F(21490, 9667.3) `cdf` at x = 0.98247 scores 59 (one ulp of x is 45), and LogNormal and Fisher F `quantile` score up to 105 eps at results
   such as 1e-35 or 1e+247. The last line counts values over the budget of 4 as `FAILING`; without a baseline that is normal.

   *Z, for comparison* [2027-01-02]: 284 values worse, 1,435 better. Of the worse, 260 `pdf` (at most 1,002 eps) and 17 `logpdf`; no `cdf`, one `survival`
   (10), six `quantile` (at most 56 eps). Dense small moves in densities are rounding: at shape 10,000 one
   ulp of x moves the density by hundreds of eps.
   *If a result does not pass*, report the row, both scores and the mpmath reference. The fix, and whether one is needed, is the user's decision.
7. **Record**, a failure too (the security key, for the commit and for the push). `git diff --stat` must name only
   `docs/ACCURACY_CHARACTERIZATION.md`, and the diff only your `isa=` block.

   ```bash
   mkdir -p docs/bench-evidence/DATE-K-accuracy
   cp ~/Development/runs/libstats/accuracy/{fixed,old,offgrid,gate,worse}.txt docs/bench-evidence/DATE-K-accuracy/
   ```

   Write its `README.md`: machine, compiler, commit, each result of step 6, the worst rows, what the user decided. Commit that with the
   tables (`git commit -m "accuracy: v3.0.0 on K"`). Then `git pull --rebase`, fill in your row below and your cell of the row
   "L2, L2b" under "Where each machine stands" (`done DATE` or `failed DATE`), commit and push. On a conflict keep every machine's row.
8. **Clean up**, once the push is confirmed. Keep the CSVs if step 6 left a question open.

   ```bash
   git worktree remove --force ~/Development/runs/libstats/accuracy/old
   rm -rf ~/Development/runs/libstats/accuracy
   ```

   Tell the user the result in a few lines.

#### Results (fill in your own row)

| Machine | Date | Commit | Contract violations, fixed / off-grid | Rows worse than v2.5.1 | Off-grid rows skipped | Decided |
|---|---|---|---|---|---|---|
| Z | 2027-01-02 | `9dbb4605` | 0 / 0 | 284 worse, 1,435 better | 60 | passed; evidence `docs/bench-evidence/2027-01-02-Z-accuracy/` |
| K | | | | | | |
| I | | | | | | |
| M | | | | | | |
| C (optional) | | | | | | |

### Sitting runbook [OPEN; Z first, then K, I and M at the same time]

**For a session that starts here with no other context.** You take one machine's timing record: its costs, its work
figure, and the checks on them. You need this section and `AGENTS.md`; nothing else in this file. Stop and ask the user
where it says *stop*. The library is frozen: you change only your tier's costs and your tier's figure in
`include/libstats/core/dispatch_thresholds.h`.

The user starts you with, in the machine's libstats checkout:

> You are on machine K. Run `git fetch origin`, `git switch dev/v3.0.0-corvus-adoption` and
> `git pull --rebase`, one at a time. Then read "Sitting runbook" in PLAN.md for your machine and execute it.

**C takes no sitting.** Its compiler ignores the option against the JCC erratum, so its timings depend on where the linker puts the code, and
the AVX2 costs are K's. If you were started on C, tell the user this and *stop*.

**Before you start, check these; *stop* if one is open.**
- "Where each machine stands", near the top: the row "L2, L2b" says done for Z, K, I and M. Accuracy comes first, on all four, as a run of
  its own: a wrong result means a fix in `src/`, and that voids every timing. Never overlap the two.
- K, I and M: Z's cell of the row "5. Sitting" says done.
- `git diff --stat 9dbb4605 HEAD -- src include tests tools scripts cmake CMakeLists.txt CMakePresets.json` names nothing but
  `dispatch_thresholds.h`, which holds the other machines' new costs. `9dbb4605` is the launch commit, from which every machine runs.

**How it runs.** Three quiet stages, A, B and C. Each needs the machine to itself, for hours, with the Claude app closed. So
you prepare a stage, *hand it to the user*, and they come back when it ends. Between stages you read the results and
commit, with the user there to touch the security key. Each stage waits for the machine to be quiet by itself, so the accuracy
run's leftover load does no harm, but nothing else may run: no build, no other session, no browser.

`K` stands for your machine's letter and `DATE` for today's date, as in 2027-01-31: write both out. `OUT` is
`~/Development/runs/libstats/sitting`. On Z write `python` for `python3`. Run each git command alone.

| | Z | K | I | M |
|---|---|---|---|---|
| Tier in the header | `kAvx512` | `kAvx2` | `kAvx` | `kNeon` |
| Level in `kParallelWorkNs` | `AVX512`, 40000 | `AVX2`, 115000 | the last value, 95000 | `NEON`, 65000 |
| Build folder | `build-clangcl` | `build-release` | `build-release` | `build-release` |
| Configure must say, after `Code layout:` | both options, `/clang:` form | `-mbranches-within-32B-boundaries`, `-falign-loops=64` | the same, the first as `-Wa,` | none applied |
| Extra capture options | – | `--gate load:2.0` | `--gate load:0.30 --expect-governor schedutil` | `--gate cpu:15` |

#### Your machine: make it quiet

Show the user this list and let them do or approve each item; undo it after stage C. All: mains power, other programs closed.
- **Z.** The checkout is `C:\Users\gdwol\Development\libstats-avx-head`. Git and the capture run in PowerShell 7, with
  `$HOME` written for `~`; every other command in Git Bash, also those you hand to the user. Stop the Aura Wallpaper Service (it takes a full core). The screen may lock, but no
  power button: one standby event voids the run, and the scripts then say so.
- **K.** In Claude Code run scripts, builds and git outside the sandbox. `biomesyncd`, `photolibraryd` and
  `mds_stores` burst: start a stage only when the 5-minute load (`uptime`) is below 2 as well.
- **I.** `cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor` must say `schedutil`; if not, the user runs
  `sudo cpupower frequency-set -g schedutil`. The daily `aide` check, `apt-show-versions` and the flatpak updaters burst.
- **M.** The sandbox as on K. Start each stage from Terminal.app. Pause Time Machine and Carbon Copy Cloner, and stop Backblaze
  (`sudo launchctl bootout system/com.backblaze.bzserv`). The list of other noisy programs:
  `docs/bench-evidence/2026-11-24-m1-v300-cost/quiet_run.sh.txt`.

#### Steps

1. **Build and smoke.** No quiet machine is needed. Configure must print the layout options of the table; if it does not, or the compiler
   warns, *stop*.

   K, I, M:

   ```bash
   cmake --preset release -G Ninja -DCMAKE_DISABLE_FIND_PACKAGE_corvus=ON
   cmake --build build-release --parallel 4 --target strategy_profile system_inspector
   scripts/capture_dispatcher_profile.sh --build-dir build-release --runs 1 --warmup 3 --gate cpu:100 --only Uniform
   ```

   Z, in PowerShell 7. The `python -c` part sets up Visual Studio for the command after it:

   ```powershell
   python -c "import sys,subprocess; sys.path.insert(0,'scripts'); import probe_run as p; sys.exit(subprocess.call(sys.argv[1:], env=p.visual_studio_environment()))" cmake --preset windows-clang-cl -DCMAKE_DISABLE_FIND_PACKAGE_corvus=ON
   python -c "import sys,subprocess; sys.path.insert(0,'scripts'); import probe_run as p; sys.exit(subprocess.call(sys.argv[1:], env=p.visual_studio_environment()))" cmake --build build-clangcl --parallel 4 --target strategy_profile system_inspector
   .\scripts\capture_dispatcher_profile.ps1 -BuildDir build-clangcl -Runs 1 -WarmupSec 3 -QuietPct 100 -Only Uniform
   ```

   In the newest folder of `<build folder>/profiles/dispatcher/`: `logs/run.txt` has `exit=0`, and `metadata.json` says
   `spaced-v3`. Smoke the rest, which takes about 15 minutes; each must end in `(smoke: no record)`, its verdict means nothing:

   ```bash
   python3 scripts/dispatch_gap_run.py --machine K --out ~/Development/runs/libstats/sitting/smoke-gap --smoke
   python3 scripts/dispatch_model_run.py --machine K --out ~/Development/runs/libstats/sitting/smoke-auto --smoke
   python3 scripts/timing_tests_run.py --machine K --out ~/Development/runs/libstats/sitting/smoke-timing --smoke
   python3 scripts/cost_check_run.py --machine K --out ~/Development/runs/libstats/sitting/smoke-cost --smoke
   ```

   A script that stops with an error is a tool fault: *stop*, and show the user the smallest fix. It lands by a pull request, and then
   the user names a new launch commit.
2. **Stage A, the capture: hand over.** Give the user both commands for a terminal in the checkout. The first times SCALAR and
   VECTORIZED three times, the second the large-parameter paths. Length: two to four hours [estimate; K's last one
   took 3 h 48 min with more in it].

   K, I, M. `EXTRA` stands for your extra capture options in the table:

   ```bash
   scripts/capture_dispatcher_profile.sh --build-dir build-release EXTRA
   python3 scripts/probe_run.py --machine K --only params --out ~/Development/runs/libstats/sitting/params
   ```

   Z:

   ```powershell
   .\scripts\capture_dispatcher_profile.ps1 -BuildDir build-clangcl
   python scripts/probe_run.py --machine Z --only params --out ~/Development/runs/libstats/sitting/params
   ```

   The first prints `Bundle:` and a folder in `data/profiles/dispatcher/`; the second must end in `RESULT: complete`. After an
   interruption run that command again (`params` with a new `--out`, and then use that folder in step 4).
3. **Read the capture.** `logs/clock_check.txt` in the bundle must say `OK: one clock across the runs`. It must not say
   `FLAGGED`, and no `clock pin` line in `logs/strategy_profile_run<i>.txt` (on Z also in the `.err` file beside it) may count a wait
   that `timed out`. Otherwise *stop*; the user decides about a retake. On K, `logs/run.txt` must name another environment pad for each run.
   Complete the notes in `manifest.txt`: compiler, what was running, anything odd.
4. **Costs.** Keep the evidence first, because the header names the folder the costs came from. `BUNDLE` is the capture's folder, `kAvx2` your tier:

   ```bash
   mkdir -p docs/bench-evidence/DATE-K-sitting/params
   cp -r ~/Development/runs/libstats/sitting/params/results/. docs/bench-evidence/DATE-K-sitting/params/
   python3 scripts/derive_row_costs.py kAvx2 --bundle BUNDLE --params docs/bench-evidence/DATE-K-sitting/params
   ```

   It lists each cost that moves by more than 1.25×. Explain those to the user (most of the present costs are from before the last kernel
   changes). Then run it again with `--write` at the end, and check that `git diff` touches your tier only. Commit, because the
   next scripts refuse a changed tree:

   ```bash
   git add BUNDLE docs/bench-evidence/DATE-K-sitting include/libstats/core/dispatch_thresholds.h
   git commit -m "sitting on K: capture and costs"
   ```

5. **Stage B, the work figure: hand over.** About 100 minutes [estimate]:

   ```bash
   python3 scripts/dispatch_gap_run.py --machine K --out ~/Development/runs/libstats/sitting/gap
   ```

6. **Read the figure** in `gap/results`. The judge picks the figure whose mean slowdown in its worst gap is
   lowest [DECIDED, user, 2027-01-01].
   - The best figure is the lowest or highest tried: stage B again, with `--centre` at it (in µs) and a new `--out`.
   - A `REVISIT` line: *stop*; the user decides before the figure is entered. Copy all the judge's checks into your record, met or not.

   Enter it, in ns, for your level in `kParallelWorkNs`, change the comment above it (date, evidence folder), copy `gap/results`
   to `docs/bench-evidence/DATE-K-sitting/gap`, and commit as in step 4.
7. **Stage C, the checks: hand over.** They run on the final costs and figure. The AUTO
   check alone took 3 h 40 min on Z (2026-12-26); the other two are not timed yet, so Z writes their length in its row.

   ```bash
   python3 scripts/dispatch_model_run.py --machine K --out ~/Development/runs/libstats/sitting/auto
   python3 scripts/timing_tests_run.py --machine K --out ~/Development/runs/libstats/sitting/timing
   python3 scripts/cost_check_run.py --machine K --out ~/Development/runs/libstats/sitting/cost
   ```

8. **Read them.**

   | Result | Passes when | Otherwise |
   |---|---|---|
   | `auto/results/judge.txt` | no cell where AUTO is more than 1.25× slower than the better strategy | show the cells to the user |
   | `timing/results/report.md` | `PASS`: every timing test in every pass, and `simd_verification` | *stop*: a finding, also if it failed in one pass only |
   | `cost/results/report.md` | `PASS`: no judged cell over 1.25× its ratio on record (#156) | *stop*. List the `moved` rows in any case |

   Then run the correctness suite on the new costs, which needs no quiet machine; every test must pass:

   ```bash
   ctest --test-dir ~/Development/runs/libstats/sitting/timing/build -LE "timing|benchmark" --parallel 4 --output-on-failure
   ```

   And read LogNormal PDF's cost in your table: K must stay at 6.10 ns or more and I at 12.21 or more, or the pool wakes another
   number of helpers at 4,096 elements than it was tested with. If not, tell the user.
   - **K only:** the layout guard was changed since it was last shown to fail. Build without the options:

     ```bash
     cmake -S . -B ~/Development/runs/libstats/sitting/layout-off -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_DISABLE_FIND_PACKAGE_corvus=ON -DLIBSTATS_STABLE_CODE_LAYOUT=OFF
     cmake --build ~/Development/runs/libstats/sitting/layout-off --parallel 4
     ```

     Then hand over this command, to be run three times with the app closed. It must fail each time; if it passes, *stop*:

     ```bash
     ctest --test-dir ~/Development/runs/libstats/sitting/layout-off -R '^test_code_layout$' -V
     ```

   - **I only:** `python3 scripts/vector_speedup_table.py BUNDLE` gives the speedup table for `docs/SIMD_BENCHMARK_RESULTS.md`, and the AUTO
     check at 400,000 elements its column of forced strategies (#291).
9. **Record**, a failure too. Copy `auto/results`, `timing/results` and `cost/results` to `auto`, `timing` and `cost` in `docs/bench-evidence/DATE-K-sitting/`,
   and write its `README.md`: machine, compiler, commits, each result, the judge's checks, what the user decided. Then `git pull --rebase`, fill
   in your row below and your cell of the row "5. Sitting" near the top of this file (`done DATE` or `failed DATE`), commit and push. On a
   conflict in `kParallelWorkNs` or a table, keep every machine's value.
10. **Clean up**, once the push is confirmed: undo the quiet list, then

    ```bash
    git worktree remove --force ~/Development/runs/libstats/sitting/cost/main-src
    git worktree remove --force ~/Development/runs/libstats/sitting/smoke-cost/main-src
    rm -rf ~/Development/runs/libstats/sitting
    ```

    Tell the user the result in a few lines.

#### Results (fill in your own row)

| Machine | Date | Costs moved over 1.25× | Work figure, µs | AUTO cells over 1.25× | Timing tests | Cost check | Length of A, B, C |
|---|---|---|---|---|---|---|---|
| Z | | | | | | | |
| K | | | | | | | |
| I | | | | | | | |
| M | | | | | | | |

### Joint visit runbook [done on all five machines, 2027-01-02]

**For a session that starts here with no other context.** You run one machine's checks, record what they
say and push that. You need this section, "Your machine" below, and `AGENTS.md`; nothing else in this
file. To keep the runs independent, do not read the other machines' rows or evidence folders before yours
is written. Stop and ask the user where this section says *stop*. Change nothing under `src/`, `include/`
or `tests/`, and never edit `data/accuracy/expected_moves_v300.txt`, to get past a check.

The user starts you with, in the machine's libstats checkout:

> You are on machine K. Run `git fetch origin`, `git switch dev/v3.0.0-corvus-adoption` and
> `git pull --rebase`, one at a time. Then carry out "Joint visit runbook" in PLAN.md for this machine.

**What is checked.** The library's results changed on purpose in about 20 pull requests since `02acb4ab`.
The list `data/accuracy/expected_moves_v300.txt` names every method allowed to differ. The run shows that this
machine's compiler, maths library and SIMD tier pass the test suite, change nothing else, and
compute the changed results accurately; and that the tools of the later capture sitting work here.

#### Order

**None is needed: the machines are independent, and may run at the same time.** Each compares this branch with
its own build of `02acb4ab`, made by its own compiler at its own SIMD tier. Nothing is compared between tiers
or machines, and no step reads another machine's results. Within one machine the steps do run in order.

What couples them loosely:
- *A tool fix* made on one machine and pushed serves the rest, so K first among the Macs, and alone, saves finding the
  same macOS fault twice. A machine that has passed need not repeat, unless the fix changes what a check
  accepts.
- *I early*, because its head check is the longest and the one most likely to ask for a change in `src/`.
- *Pushes* can meet in this file; step 6 says how to resolve that.
- *C* needs nothing from K, nor K from C; its notes refer to K's only to save words.

**An order applies in two cases.** If the library must change (`src/`, `include/`, its CMake files or the sweep tools), everything done so far is void: the fix is
merged, then Z remakes `expected_moves_v300.txt` and updates `LIST_MADE_AT` in `scripts/freeze_visit.py`, and only then
do all machines repeat, again in any order. Until that is done the script refuses to run. And no capture sitting
("Step 7 runbook") starts on any machine before the freeze, which waits for Z, K, I and M. The sittings then
have an order of their own ("After the visit", 6).

#### Steps, the same on every machine

`K` stands for your machine's letter in every command, and `DATE` for today's date as in 2027-01-31. Write
both out: a shell variable does not survive from one command to the next. On Z write `python` for `python3`.
The work folder is outside the checkout because the scripts refuse one inside it.

1. **Update**, unless you just did (the user must touch the security key). Run each git command alone. If
   `git switch` says another worktree has the branch, work in that worktree. Then read this section again: the
   pull may have changed it.

   ```bash
   git fetch origin
   git switch dev/v3.0.0-corvus-adoption
   git pull --rebase
   ```

2. **Check that the machine is ready.** Seconds; changes nothing.

   ```bash
   python3 scripts/freeze_visit.py --machine K --out ~/Development/runs/libstats/visit --check
   ```

   It prints `K is ready`, or each thing that is missing. "Your machine" says how to install
   mpmath. Ask the user before installing anything. *The library differs* means *stop*.
3. **Run the checks.** No quiet machine is needed, but the network is, and the machine must stay on. It builds the
   library and the tools and runs the suite: 26 minutes on Z while another build ran there, so allow an hour or
   two on the older machines [estimate]. Start it in the background and wait for it to end: it outlasts a
   ten-minute command limit.

   ```bash
   python3 scripts/freeze_visit.py --machine K --out ~/Development/runs/libstats/visit
   ```

   Six checks run one after another; a failed one does not stop the rest. The last line is `RESULT: PASS`
   or `RESULT: FAIL`. After an interruption run the same line again: it reuses the two large builds and keeps the
   earlier attempt under `record/earlier-1`, which is recorded too. A check that failed once and then passed is a finding, not a pass.
4. **Read `~/Development/runs/libstats/visit/record/report.md`**, a table of the six checks.

   | Check | Passes when | If it fails |
   |---|---|---|
   | `results` | no compiler warning, no failed test, and every result that changed is on the list | *stop*. See "If `results` fails" |
   | `score` | against mpmath, no changed result is further off than rounding explains (32 tail-law fractions for a CDF or survival, else 4,096 eps) and worse than the old build there; on the fixed grid more got clearly better than clearly worse; every row was scored, but for a few off-grid | *stop*; `record/too-far-off.txt` names the values |
   | `layout` | configure applied the options this machine should have | *stop*: its timings would depend on link placement |
   | `gap`, `auto`, `capture` | the sitting's three tools build and finish. Their numbers mean nothing, a `VERDICT` or `REVISIT` line included | a tool fault: see below |

   In `bits.txt`, "listed, but did not move here" is a note, not a fault.
   - *If `results` fails*, `record/bits.txt` says why. `FAIL fixed.csv` or `FAIL offgrid.csv`: sweep rows moved
     that are not listed, or hold another NaN (a fault even where the method is listed). "not listed": batch hashes that
     may not move. A failed test: run it alone three times in `~/Development/runs/libstats/visit/bits/new/build-release`
     (`ctest -R '^NAME$' --output-on-failure`) and keep the output.
   - *Report every failure as a failure*, with its lines. Whether it is harmless, or small enough not to hold the
     freeze, is the user's decision. You may recommend, with your reasons; record both in `README.md`. What they may want to know: the list was made on Z, and macOS has another maths library, so
     a fit or a moment can differ there in its last bits; a density, CDF or survival should not.
   - *A tool fault* in `scripts/` or `tools/bench/` is setup, not a finding: most of this has not run on macOS
     since 2026-12-29, and the script itself never. Its logs are in `record/failed`. Make the smallest
     fix, show it to the user, commit it by itself once they agree, and run step 3 again; it then builds
     the new side again at your commit.
5. **Only I: the head check**, under "Your machine".
6. **Record**, a failure too (the key again, for the commit and for each push).

   ```bash
   mkdir -p docs/bench-evidence/DATE-K-visit
   cp -r ~/Development/runs/libstats/visit/record/. docs/bench-evidence/DATE-K-visit/
   ```

   Write `docs/bench-evidence/DATE-K-visit/README.md`: machine, compiler, the commit that `report.md` names, each
   check's result, anything odd, what you recommended and what the user decided. Only then pull, which may bring in other machines'
   results: `git pull --rebase`. Fill in your row of the table below, and your cell of the row "One visit before the
   freeze" under "Where each machine stands" near the top of this file: `done DATE` or `failed DATE`.

   ```bash
   git add docs/bench-evidence/DATE-K-visit PLAN.md
   git commit -m "bench-evidence: the visit before the freeze on K"
   git show --stat HEAD
   git push
   ```

   `git show` must list `report.md` and `README.md`. If the push is refused because another machine pushed
   first, run `git pull --rebase` and push again. On a conflict in this file: in the results table keep every row; the
   row near the top is one line for all machines, so keep one line with everyone's cells. Then
   `git add PLAN.md`, `git rebase --continue` and push.
7. **Clean up**, once the push is confirmed and, after a failure, once the user has decided. Run `rm` only if both
   removals succeeded. All three are this run's own:

   ```bash
   git worktree remove --force ~/Development/runs/libstats/visit/bits/old
   git worktree remove --force ~/Development/runs/libstats/visit/bits/new
   rm -rf ~/Development/runs/libstats/visit
   ```

   Then tell the user the result in a few lines. The freeze is not yours to declare.

#### Your machine

| | Z | K | I | M | C (optional) |
|---|---|---|---|---|---|
| Processor | AMD Zen 4 | i7-7820HQ | i7-3820QM | Apple M1 | i9-9880H |
| System, compiler | Windows 11, clang-cl | macOS 13, AppleClang 15 | Linux, GCC 13 | macOS, AppleClang 21 | macOS, AppleClang 21 |
| SIMD tier | AVX-512 | AVX2 | AVX | NEON | AVX2 |
| Steps | 1–4, 6, 7 | 1–4, 6, 7 | 1–7 | 1–4, 6, 7 | 1–4, 6, 7 |
| Tests, about | 127 | 121 | 123 | 121 | 121 |

**All**: `cmake` 3.25 or later, `ninja`, Python 3.11 or later with mpmath (Xcode's `python3` is 3.9; look
for `python3.11` to `python3.14` and use that name). If mpmath is missing and the
user agrees, in the checkout: `python3 -m venv build-venv` (git ignores it; on Linux it may need the package `python3-venv`),
then `build-venv/bin/pip install mpmath`, and use `build-venv/bin/python` for `python3` in steps 2 and 3. (Z has mpmath.)

**M and C: GoogleTest must be installed**; `--check` does not look for it. `brew list --versions googletest` must name a
version; if not, and the user agrees, `brew install googletest`. Without it the build fetches and compiles
GoogleTest, whose own header warns under AppleClang 21 (`-Wcharacter-conversion`), and `results` fails on any
warning. [DERIVED from CI's macos-latest log, 2027-01-02; not seen on M or C.]

- **Z.** The checkout is `C:\Users\gdwol\Development\libstats-avx-head`. Git commands go in
  PowerShell, because the key does not work from Git Bash; the rest in Git Bash. The script finds Visual Studio, sets up
  clang-cl and uses Git's own bash, so start it from any shell with clang-cl and `pwsh` on `PATH`. Z made the
  list of expected changes, so a pass here says less about the list than the other machines' do; it does test the suite,
  the accuracy and the tools from a clean start.
- **K.** In Claude Code, run the script and every fetch, pull and push outside the sandbox: inside it macOS
  hides the cache sizes, so the script refuses, and the SSH agent cannot be reached. The configure log has below-floor CMake warnings; they are expected.
- **C.** As K, with these differences:
  - It is optional. If there is no checkout: `git clone git@github.com:OldCrow/libstats.git`, then step 1.
  - AppleClang 21 accepts the option against the JCC erratum and ignores it, so configure must *warn*; the
    `layout` check passes on C only with that warning. C therefore gives no timing record, here or later.
  - It has not run the accuracy oracle before, so mpmath is probably missing.
- **M.** The sandbox as on K. No layout options apply on ARM; the check expects that.
- **I.** Steps 1 to 4 as they stand, then the head check:

**I's head check.** Since 2026-12-30 the AVX kernels compute up to three elements singly so that the
rest of the output is aligned (the "head"), from 1,024 elements a pass (`kAlignedHeadMin`). Two things
are open: seven rows that stayed over 1.10× when the output is 8 bytes off a boundary, and whether the 1,024, set
on Z, suits I. This is a timing run, about 100 minutes [estimate], and needs the machine to itself.

1. Smoke it. It must end in `RESULT: complete (smoke: no record)`:

   ```bash
   python3 scripts/step44_run.py --machine I --old 02acb4ab --only align,alignshort --out ~/Development/runs/libstats/visit/head-smoke --smoke
   ```

2. Read the governor: `cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`. If it is not `schedutil`, the user runs
   `sudo cpupower frequency-set -g schedutil`, and sets the old one back afterwards.
3. **Hand over to the user**, because the Claude app must be closed during the run. Give them this
   command for a terminal in the checkout, on mains power with nothing else running, and ask them to come back when it prints
   `RESULT: complete`, by resuming this session or with "continue the Joint visit runbook at I's head
   check, item 4". After an interruption, or `RESULT: incomplete`, start again with a new `--out`
   and use that folder in item 4 too.

   ```bash
   python3 scripts/step44_run.py --machine I --old 02acb4ab --only align,alignshort --out ~/Development/runs/libstats/visit/head
   ```

4. Read it:

   ```bash
   mkdir -p ~/Development/runs/libstats/visit/record/head
   python3 scripts/step44_heads.py ~/Development/runs/libstats/visit/head/results | tee ~/Development/runs/libstats/visit/record/head/heads.txt
   cp ~/Development/runs/libstats/visit/head/results/{*.csv,machine.json,report.md} ~/Development/runs/libstats/visit/record/head/
   ```

   The limits were set before the run. Ignore the F9 verdict in `report.md`: it judges a second head on top of the library's.
   - *No cell over 1.03× of the old build* ("new over old, the worst eight"). If one is, *stop*: the
     user decides, before the freeze. Over it only at 1,024 or 2,048 would mean that 1,024 is too low for I.
   - *The seven rows*: Exponential and HalfNormal LogPDF at 4,096, 16,384 and 102,400, and Uniform PDF at
     4,096, all 8 bytes off. Record old and new. They are accepted as they are, so one still over 1.10× holds nothing up.
   - *256 and 512 elements*: the library makes no head there. `new` is the cost of a misaligned output, `new+head` what
     is left of it with a head made by a second call. If `new+head` is clearly lower, a lower limit
     is a possible gain for a later release; record it.
   - `heads.txt` must not be empty: `tee` hides a failure of the script before it.
   - *Steady*: the last section of `report.md` counts cells that differ by over 10% between passes. More than a tenth of a
     mode: repeat with a new `--out`.

#### Results (fill in your own row)

| Machine | Date | Commit | results | score | layout | gap, auto, capture | Head check |
|---|---|---|---|---|---|---|---|
| Z | 2027-01-02 | `7bd6c334` | pass | pass | pass | pass | – |
| K | 2027-01-02 | `b2b98774` | pass; at `7bd6c334` it failed on a linker warning, fixed in #415 | pass | pass | pass | – |
| I | 2027-01-02 | `7bd6c334` | pass | pass | pass | pass | within its limit, 1.019×; read and accepted by the user |
| M | 2027-01-02 | `cbd3cbc7` | pass | pass | pass | pass | – |
| C | 2027-01-02 | `432bca4f` | pass | pass | pass | pass | – |

*I's head check* [DERIVED, 2027-01-02]: `kAlignedHeadMin` stays at 1,024 for v3.0.0. A lower one is a possible gain
for a later release: on misaligned output a head saves about 6% at 256 elements and 3 to 4% at 512 (medians
of 12 rows; `docs/bench-evidence/2027-01-02-I-visit/`).

#### How the list was made [DERIVED, Z, 2027-01-01]

Not needed for a run. 129 lines: GCC under WSL2 at AVX-512, AVX2 and AVX moves the same 124; clang-cl on
Windows moves those and the truncated normal's median on a symmetric window, now exactly `mu`
(five lines). `x` after a method marks sweep rows whose input moved because it is a quantile: the
batch hashes, whose inputs are fixed, check those methods. Each change planted in a method not listed
fails the comparison. A wrong result *within* a listed method does not: `score` and the suite are there for that.
`score` compares with the old build at the same inputs; where that was just as wrong, only the suite judges.

**Gaps found in the recap of 2026-12-30**, each with its place [DERIVED]:

| Gap | Place |
|---|---|
| #345, a test that starves its reader on a loaded M: no stage | correctness part of the test audit |
| #52 asks for a scipy comparison before and after the adoption | "SciPy comparison (#52)", under "After the visit" |
| #291 asks for an Ivy Bridge column in `docs/SIMD_BENCHMARK_RESULTS.md` | release docs, from I's sitting |
| CHANGELOG has no entry for dispatch by work, batch agreement or the density fixes | release docs |
| Three workflow updates on `main` (#362, #363, #365) were not in dev | merged 2026-12-30; looked again 2027-01-01: `main` has nothing that dev lacks |
| M4, M8, M11, M12 of the measurement audit | done 2027-01-01, in dev (#413) |
| S15 (Cauchy's per-thread buffer is never released) and S17 (stale comments) | 4.6 |
| Eight classes had no NaN batch gate | done, #385: all 27, and PARALLEL on a split batch |
| #307, #323 and #333 are built here but not labelled `fixed-on-branch` | labelled 2027-01-01 |

**Decisions owed:** none. The work-figure rule is decided [user, 2027-01-01]: "Step 7 runbook", 7.

**The crossover table is removed** [DECIDED, user, 2026-12-31], with `LIBSTATS_DISPATCH=table`,
`selectStrategy` and the tools that served only the table: `threshold_validator`, `table_ab_bench` and
its scripts, `derive_threshold_rows.py`, `make_candidate_header.py`, `summarize_dispatcher_profile.py`.
Branch `v3/remove-crossover-table`. Why: on Z's trial capture, from 1,024 elements, the table's choices
averaged 1.200× the better strategy (13.1% of cells over 1.25×, worst 4.59) and the work figure's 1.018×
(1.3%, worst 1.72) [DERIVED: modelled from the forced arms, 2 ms gap, one run]; the recorded run of
2026-12-26 says 1.166 against 1.023. What is lost: a row can no longer be marked "never parallel", as
kNeon's Uniform was. K's, I's and M's figures are provisional, so their AUTO checks are what tests the
choice there. The last tables and all their scripts are at `dda3a0bc`; the shipped tables are
in tag v2.5.1.
`analyze_crossovers.py` stays, as a reading of a capture.
- The capture no longer times PARALLEL [DECIDED, user, 2027-01-02]: "After the visit", 3.

### What the probes decide [DERIVED, 2026-12-26; proposals OPEN, user]

All five runs are valid: same `src/`, self-tests passed, no warning, no
standby. K's and C's unsteady passes are explained by the clock pin.

**Settled by the limits set before the runs:**

| Finding | Result | So |
|---|---|---|
| F2, blocks of 1,024 | K 1.48×, C 1.50×, I 1.61×, M 1.13× (512,000 only), Z 1.20× | into 4.4 |
| F4, F10, scratch position | no slow position on Z or I | dropped |
| F6, slice job's cache line | no gain on Z | dropped |
| #361, same-pass edges | 1.2–10× faster than either other form on Z, K, C | stays in 4.2 |

- *F2's losses are the probe's, not the blocks'.* It pays one public call per
  block, 15–130 ns. Without that [estimate, from the two block sizes] blocks
  win or break even on every machine and size, but for Exponential LogPDF on
  M at 32,768–102,400 (0.94×). A library loop pays no such call.
- *#361 also cures "a row wrong at its own parameters".* Uniform CDF and
  TruncatedNormal densities are dear on the profiler's inputs because a
  branch mispredicts [inferred], and only where the loop has a branch: Z's
  AVX-512 build reads 1.00×, the others 0.19–0.81×. The same-pass form costs the same on
  any input. Check it after 4.2.

**#353: 25–42 of 156 points out of band, but few causes.** Bernoulli and
Geometric, fixed by their own rows [decided]; the rest is mostly code paths.
From shape 20 Gamma, Beta and Poisson densities use Stirling's form
(NegBinomial from r + k = 20, so there the data decide too), and StudentT's
leave the vector path above ν = 31: 1.2–4.9× dearer, and
flat from there on (Gamma at shape 100 and 10,000 cost the same).

**One work figure can replace the crossover table** [DERIVED from the
captures `2026-12-19T04-26` (I), `T19-01` (K), `T19-21` (M), `12-20T11-42` (Z)
and `T16-37` (Z at AVX2); superseded bundles, so indicative]. Rule: go parallel
when count × the row's cost ≥ W. Derived from one run and scored on the other
two, over 81 rows, both with the 1.25× margin:

| Machine | W | slower than the best choice, mean: table / W | cells over 1.25×: table / W |
|---|---|---|---|
| Z, AVX-512 | 50 µs | 2.1% / 0.9% | 2.3% / 0.5% |
| Z, AVX2 | 40–45 µs | 1.6% / 1.3% | 1.7% / 1.2% |
| K | 115 µs | 1.5% / 1.0% | 0.8% / 0.2% |
| I | 90–100 µs | 1.0% / 0.4% | 1.1% / 0.4% |
| M | 65 µs | 2.3% / 0.7% | 2.9% / 0.3% |

- It needs one cost per row and path, which the header holds already for the
  helper count, and one W per machine class. A new distribution then needs
  costs only, which is #353's v3.0.0 constraint.
- It replaces #307's fixed gate: 4,096 elements of Gamma CDF on Z take 426 µs
  serially because the gate is 8,192; from there on PARALLEL is 4.4× faster.
- *Not shown:* the rule below today's gates (4,096; Z 8,192; M 1,536), where
  nothing forks now, and large-parameter costs under it. A prototype on Z
  answers both.

**Proposals for step 3** [DECIDED, user, 2026-12-27]:
1. *Dispatch by work (#353, #307): adopted, with Z at 40 µs* [DECIDED, user,
   2026-12-27]; merged into dev by #364 (`159e79ea`). K's, I's and M's W are
   provisional, from the old captures: step 5 sets every machine's, with 2, 20
   and 60 ms gaps. The crossover table was kept behind `LIBSTATS_DISPATCH=table`
   until it was removed [DECIDED, user, 2026-12-31]. The timing-labelled
   tests have not run on the merged code.
2. *F8: not in the capture, only in the run that sets the work figure.* The
   capture also gives the cost per element that AUTO multiplies by the count.
   Reading the output there raises Gaussian LogPDF's cost 1.5× (Z, P7), so AUTO
   would go parallel earlier, the opposite of what F8 asks. The work-figure run
   times every strategy with the output read. This replaces the consequence
   written in the probe table, which predates dispatch by work.
3. *F11: Gaussian only.* Profile Gaussian(0.7, 1.9), with inputs drawn from it.
   It costs 1.25–1.31× the standard one in LogPDF and up to 1.34× in CDF.
   Uniform, Exponential and LogNormal cost the same at general parameters on
   all four machines, but for Uniform CDF on I.

**Proposals for step 4.4** [DECIDED, user, 2026-12-27]:
4. *F1* is mainly Z's: 27 of 54 library cells over 1.15×, worst 4.2×. K 1.5×
   and C 1.6× in a few cells, I 1.97× at 24 bytes only, M 1.25× in one kernel at
   16,384. No walk is free: backward moves the slow offsets, and a stack block costs a
   bare loop about 2×. So copy a block through the stack only when the output
   lies a short way past the input within a page; every other call pays one
   comparison. The library's own `aligned_allocator` can hand out such pairs
   (audit, F1), so callers do meet it. *Decided: test it in 4.4, on Z first,
   once 4.2 and 4.3 have rewritten the loops.* What the copy costs a real kernel is
   not measured. Adopt it only when all three hold; otherwise document the case
   for callers:
   - at the slow offsets it is faster in the mean over the 32 page spacings;
   - there no spacing stays above 1.15×;
   - every other call loses at most 3%.
5. *F9* reaches ordinary callers: a `std::vector<double>` is only 16-byte
   aligned. Output off a 32-byte boundary: Z 1.32×, K 1.38×, C 1.39×, I 1.75×
   on Gaussian LogPDF; M nothing. The input's alignment costs 3% at most there. With F2's loop, make the first block short
   so that later blocks start aligned; needs 4.3's position-independent bits.
   *Decided: do it, in PARALLEL's slices too.* A batch too small to repay the
   extra call skips it; find that size on Z.
6. *The page-spacing test does not run by itself* [decided]. The "4.4 check
   runbook" times all 32 spacings before and after 4.4. Blocks of 1,024 do not
   remove the effect: at that size Z is still 3.5–4.2× slow, K 1.7×, and C up
   to 4.3× in single passes; I and M are not (`pages`).

### Step 4.2 plan [DECIDED, user, 2026-12-27]

**What there is** (all 27 distributions read, 2026-12-27). About 100 loops:

| Group | Where | In 4.2 |
|---|---|---|
| Whole kernel is a cheap loop | Uniform, Discrete, Cauchy PDF, Beta(1, 1) CDF | move |
| Arithmetic steps, then a pass that fixes the support | Exponential, HalfNormal, TruncatedNormal, Pareto, Rayleigh, LogNormal, Weibull | move; no second pass |
| Same, for ±inf and NaN only | Laplace, Logistic, Gumbel, VonMises | move; no second pass |
| Stirling series | Gamma, Beta, so ChiSquared, Erlang | move the series; far elements stay gathered |
| Serial passes round a delegate | InverseGamma densities | into its slices (#321, #178) |
| A few elements to a scalar function | StudentT, Cauchy LogPDF, Weibull and Gamma at 0, normal left tails | leave, behind one test per block |
| Scalar per element | Binomial, NegBinomial, Poisson, FisherF, most CDFs | leave: nothing to dispatch |

Native against portable shows where it pays (Z, VECTORIZED, 8,192 elements):
Discrete 6.6–8.3×, Uniform 2.7–5.2×, Gamma(150) 2.7–3.0×, Laplace 1.8–2.3×,
TruncatedNormal, Rayleigh and InverseGamma 1.5–2.0×, Beta(120, 80) 1.5×.

**Design.** Each kernel is written once, over a small wrapper of
vector operations (load, store, add, multiply, compare, select), and compiled
in every tier's file.
- *Tried on two kernels* (`docs/bench-evidence/2026-12-27-Z-kernel-prototype/`):
  SSE2, AVX, AVX2 and AVX-512, GCC 15.2 and Clang 23, no masked store, no
  masked constant, no branch per element; 0.11–0.13 ns per element from AVX up
  and 0.22–0.34 for SSE2. NEON not tried.
- *Edge values come in as run-time parameters*, so the compiler cannot turn
  them into masked loads of constants. Otherwise every new kernel repeats M1.
- *The support is settled in an arithmetic step that runs anyway*: the final
  multiply or add selects the edge value. Where `exp` comes last (Pareto,
  Rayleigh, LogNormal and Weibull PDF), one more select settles its result.
  [Changed 2026-12-28: the plan was to give `exp` −∞ there. Its result then
  underflows, which made a batch with a quarter of its inputs out of support
  up to 1.6× slower than 4.1. An out-of-support element now gives `exp` a 0.]
- *Bits stay those of 4.1*, NaN sign aside.

**Order.** One branch from dev after 4.1; a commit per item, each checked with
`bitcheck.cpp` native, capped at AVX2, AVX and SSE2, and portable.
1. M1: branch round the rare constants in `exp` and `log`, AVX-512 and SSE2.
   Guard: no masked load of a constant in those objects.
2. The wrapper, with Uniform: Uniform CDF must time alike on random and sorted
   inputs (#361). Stop here if a tier loses.
3. The arithmetic groups, then Discrete and Cauchy.
4. The Stirling series.
5. InverseGamma.

**Done when** bits match 4.1 on every tier; a portable build is within 1.05× of
a native one on Z; no row is slower than 4.1 by more than 1.05×; CI is green.
K, I and M compare bits and time it in their 4.4 check.

**Decided** [user, 2026-12-27]:
1. *Kernels are written once over the wrapper*, not by hand per tier: by hand
   is about 20 kernels × 5 tiers, each change made to every copy.
2. *Spelled fusions wait for 4.3*, so 4.2 changes no bits. They could win back
   what 4.1 cost Beta and Gamma. Poisson, Binomial and NegBinomial would need
   their own kernel first.
3. *Exponential and Rayleigh CDF take `vector_expm1` in 4.3*, in place of a
   scalar `expm1` for every result under ½: it changes bits.

**State** [2026-12-28]. All five items are written and checked on Z
(`docs/bench-evidence/2026-12-28-Z-batch-kernels/`):
- *Bits* match 4.1 native, portable, and capped at AVX2, AVX and SSE2
  (clang-cl), and with GCC 15.2 under WSL. NEON compiles; it has not run.
- *Speed at 8,192 elements*: no distribution row is slower than 4.1 by more
  than 1.05×. Median 0.91 native, 0.83 portable, 0.96–0.98 capped.
- *Portable against native*: median 1.00×, 33 of 208 rows over 1.05×, at most
  1.29×. All the distribution rows among them but Laplace LogPDF (0.10 against
  0.11 ns) call a scalar function per element, or test each element for one;
  4.2 leaves those alone.
- *InverseGamma densities* gain 3.9–6.0× from the pool at 50,000–500,000
  elements, for 1.0–2.1× before (#321, #178).
- *M1* took clamps and one fix-up instruction in place of the planned branch.
- *Also moved:* the series of `vector_log1p` and `vector_expm1`, which kept
  the portable Pareto and Weibull CDFs 1.4–1.5× behind native.
- *One small loss:* InverseGamma under AUTO at 4 elements costs 1.05–1.15×,
  because it now takes the scalar path there, as every other distribution does.

**Merged** as `079dc1cc` (#367) [2026-12-28]. One late fix: no compiler may
vectorize a kernel's scalar tail, which cost large-shape Gamma at 15 and 31
elements; 4.3 won it back. The costs in `dispatch_thresholds.h` describe the old kernels until step 5.

**The prototype** [DERIVED, 2026-12-27]. AUTO, the gate and the helper count
follow count × cost; seven rows have a second cost for large parameters;
Binomial(1) and NegBinomial(1) take Bernoulli's and Geometric's. The 145
correctness tests pass on Z (clang-cl), and every CI job passes. The
quiet run is valid (`docs/bench-evidence/2026-12-26-Z-dispatch-by-work/`).
Slower than the best path, mean / cells over 1.25×:

| Rule | profiled parameters | other parameters |
|---|---|---|
| table as compiled, with the gate | 16.2% / 12.3% | 31.9% / 26.9% |
| table derived from this run, 1.25× margin, no gate | 1.2% / 0.6% | 4.3% / 6.7% |
| the same, no margin | 0.0% / 0.0% | 1.5% / 2.7% |
| work, W = 50 µs (as run) | 2.0% / 3.3% | 2.1% / 4.0% |
| work, W = 35 µs (rescored) | 0.8% / 0.4% | 0.8% / 0.5% |
| work, W = 30 µs (rescored) | 0.5% / 0.1% | 0.4% / 0.2% |

- *By the rule set before the run, W = 50 µs is not adopted*: a fresh table is
  better on the profiled parameters.
- The cause is the figure. All 62 cells over 1.25× stayed VECTORIZED too long,
  none went PARALLEL too early. 50 µs came from the old captures.
- *That run saw only the cheapest wake.* It left the pool idle for 2 ms. There
  28 to 35 µs pass the rule. The gap test (valid,
  `docs/bench-evidence/2026-12-27-Z-dispatch-gap/`) let it rest about 6 and
  60 ms, and by its rule, set before the run, 28, 30, 35 and 40 µs fail and
  50 and 70 pass. Mean slowdown against the best path:

  | W | idle 2 ms (rescored) | about 6 ms | about 60 ms, busy | about 60 ms, asleep |
  |---|---|---|---|---|
  | 35 µs | 0.8% | 1.8% | 4.5% | 4.0% |
  | 40 µs | 1.4% | 0.6% | 2.1% | 2.0% |
  | 50 µs | 2.0% | 0.8% | 0.9% | 1.0% |

- *The two runs agree once the pool's rest is counted.* In one session the
  first program repeated its result; PARALLEL breaks even at about 30 µs of
  work after 2 ms, 42 after 6, 46 after 20 and 50 after 60.
- *40, 45 and 50 µs compared after true gaps* (valid,
  `docs/bench-evidence/2026-12-27-Z-dispatch-figure/`). By its rule, set before
  the run, 50 µs stays. Mean slowdown, cells of 41–53 µs only, so not
  comparable with the table above:

  | W | 2 ms | 20 ms | 60 ms | 20 ms, asleep |
  |---|---|---|---|---|
  | 40 µs | 0.1% | 3.1% | 6.9% | 5.3% |
  | 45 µs | 10.1% | 1.5% | 3.4% | 2.8% |
  | 50 µs | 21.6% | 1.7% | 1.5% | 2.4% |

- *Which figure* [DECIDED, user, 2026-12-27]: 40 µs, against the rule and for
  a reason found after the run. 50 stayed by default and would fail the rule's
  first test itself. 40 has the mildest worst gap, and it loses where calls are
  rare: 3.5 µs a call, 60 ms apart, against 50's 7.6 µs a call, 2 ms apart.
  Gaps under 2 ms are not timed.
- *The 2 ms gap reaches further than this prototype.* `strategy_profile` and
  the A/B time at 2 ms too, the cheapest wake, on Z at least. So step 5 sets
  each work figure from a run with 2, 20 and 60 ms gaps, in the same sitting
  [DECIDED, user, 2026-12-27].
- *Not measured:* the 25 µs per helper, since each cell ran one helper count.
- CDFs at 512 and 1,024 elements lose up to 1.17× in PARALLEL even at 40–60 µs
  of work: a piece is at least 256 (`kMinPiece`), so few can be shared. No W cures that.
- K's, I's and M's W come from the same old captures, so take each again from
  its step 5 data.
- InverseGamma densities gained at most 1.3× from 11 helpers in this run; 4.2
  moved their serial passes into the slices (#321, #178).

The trial capture on Z and its slow-cell check are done (2026-12-31), as is
K's, in its 4.4 check.

### Step 4.3 plan [DECIDED, user, 2026-12-28]

Unlike 4.2 this changes results. New branch from dev once 4.2 is merged.
Numbers below are from Z (AVX-512), an indicative run, not a quiet one.

**What is wrong now.**
- *An element's bits depend on the batch round it.* 49 of 93 rows (31
  parameter sets × 3 operations) give other bits in batches of 1, 3 or 13 than
  in one of 4,096: up to 81% of the elements (Beta(120.5, 80.5) PDF), at most
  9e-13 relative (Beta LogPDF, near a zero of the log). Two causes: the kernels'
  tails call libm, and so does every batch below the SIMD minimum (8, or 4 on
  SSE2 and NEON).
- *Exponential and Rayleigh CDFs* take 1.9–4.3 ns per element, because they
  call scalar `expm1` below ½. `vector_expm1` takes 1.5 ns at any argument.
- *#315 and #317* reproduce on Z as filed (one instance of each shape tried).
- *#314.* The direct density form loses about min(a, b)·ln(max(a, b)) ε. A
  Stirling form whose remainder is shifted up to z ≥ 20 loses far less.
  Model in Python, exact `log1p(t) − t`, worst error in ε near the mode:

  | Shapes | direct | Stirling, shifted |
  |---|---|---|
  | Gamma 5 / 8 / 12 / 19 | 6 / 13 / 30 / 52 | 0.2 / 0.3 / 0.8 / 0.9 |
  | Beta (5, 5) / (12, 15) / (19, 19) | 6 / 20 / 25 | 2.2 / 2.8 / 1.0 |
  | Beta (2, 1e6) / (5, 1e10) / (19, 1e15) | 19 / 122 / 682 | 5.0 / 4.3 / 3.2 |

**Order.** A commit per item; the row gate and the off-grid sweep where marked.
1. *Tails.* `VectorOps` pads the last n mod W elements into a stack vector,
   repeating an ordinary element, and runs the tier's kernel once more. One
   place in `simd_dispatch.cpp`, not one per kernel. In-place calls stay legal.
2. *Small batches.* The SIMD minimum goes from `VectorOps`, from the
   `use_simd` branches in 11 distribution files, and from AUTO, spans of one
   included. Guard: every row, lengths 1–33 at several offsets, against one
   long batch; it must fail on 4.2's code. **Gate.**
3. *`vector_expm1`* in the two CDFs. Only their rows may move.
4. *#317*: `log r` from `log d1 + log x − log d2` wherever r is below the
   normal range, not only where it is 0.
5. *#315*: Pareto, Weibull, Beta, NegativeBinomial, Gumbel. Follow the
   overflow-guard rule in AGENTS.md. A test per case.
6. *#314, densities*: Gamma, Beta and those built on them. **Gate.**
7. *#314, Student-t CDF* (up to 66 ulp): find the cause first. If it is not a
   local fix, it leaves v3.0.0 and the issue says so.

**Cost of item 2.** A batch of 1–8 then costs one full vector call. By the
8-element time today: against one scalar call 3.9× in the median (+54 ns, at
most +127); against four, +6 ns; against eight, 0.6×.

**Done when** the guard passes on every tier Z can run; no gate row is worse
without a reason written here; from 8 elements up no row is slower by more than
1.05× but those item 6 slows by decision; CI is green. K, I and M repeat it in
their 4.4 check.

**Decided** [user, 2026-12-28]:
1. *`MINIMIZE_LATENCY` keeps its scalar path* at up to 8 elements (4 on SSE2
   and NEON). It joins FORCE_SCALAR as allowed to differ in the last bits; this
   amends S4's decision. Document it in the parallel guide.
2. *The densities switch to Stirling at min(a, b)·ln(max(a, b)) ≥ 16*, shape 8
   for Gamma, in place of 20: at most about 15 ε near the mode. Accepted cost:
   where it newly applies, Gamma PDF goes from about 1.5 to 4.5 ns per element
   and Beta PDF from about 2.5 to 13. Lower was refused because the common small
   shapes would pay too.
3. *No spelled fusions and no discrete kernels in 4.3.* 4.2 made large-shape
   Beta 1.15× faster, about what 4.1 cost it, and large-shape Gamma 1.04×.
   Kernels for Poisson, Binomial and NegativeBinomial, which would win back 1.3×
   at large counts, are v3.1.0 (#368); their costs must then be captured again.

**State** [2026-12-28]. All seven items are written and checked on Z
(`docs/bench-evidence/2026-12-28-Z-batch-agreement/`):
- *Batch agreement holds* on all five tiers of Z, under MSVC and under GCC
  15.2, and in CI on NEON. Merged into dev by #371 (`ce9a9429`).
- *The gate rows that got worse, and why.* Items 1–2: 9 PDF and LogPDF rows,
  all tail elements that libm used to compute and the vector code now does.
  Item 6: far-tail PDFs only, where an ulp of the log is |ln f| ulp of the
  PDF; their log densities improved. Item 7: two survival values at 4 ulp.
- *#314, Student-t CDF*: the cause was local. Tails down to 0.04 were formed as
  ½ − ½·central. The tail's own expansion now starts at |t| = 0.68, from
  ν = 16: 55 to 2.8 ulp on the grid.
- *Restated tests*: `Issue110` asked a scalar call and a short batch for the
  same bits, which decision 1 no longer promises. It now asks short and long
  batches. The dispatch test follows the densities' new switch.
- *Cost of item 6*: Gamma 3.6–4.4 ns per element near the mode, as planned, and
  up to 9 over a wide range; Beta 10–14.
- *Slower than 1.05× from 8 elements up, outside item 6*
  [accepted, user, 2026-12-28; #370 to win it back, patch milestone]:
  Exponential CDF at 1,000 or more, 1.35× on evenly spread inputs but 0.75× on
  its own samples; Student-t CDF at ν = 16–40, up to 1.29×.
- *Found on the way*: Beta's moments at extreme shapes, the variance from
  about 1e103 (#369), fixed in #408.

### Step 4.4 plan [DECIDED, user, 2026-12-28]

**Steps 4.2 and 4.3 removed most of what 4.4 was to cure** [DERIVED, Z,
2026-12-28; scratch prototypes on one pinned core, not a quiet run, so
indicative]. The probes timed loops that made one pass over the output per
operation. Most are one pass now; Gaussian LogPDF, the worst row for F2 and F9
on K, C and I, still makes four.

- *F2, blocks of 1,024.* No gain left on Z: 1.00× in the mean over 73–75 rows
  at each of 4,096, 16,384, 102,400 and 512,000 elements, and 1.00–1.02× slower
  on the AVX2 tier. The original `blocking` probe agrees: Exponential LogPDF
  gained 1.11–1.20× and now loses. K, C, I and M have not been timed since 4.2.
- *F9, output 8 bytes off.* 1.04–1.05× in the mean on Z (AVX-512); over 1.10× in 8 of 64
  rows, worst Gaussian LogPDF at 1.39×. A short first block brings that row to
  1.08–1.11× and helps Laplace, Logistic and Gaussian densities by 6–11%, but
  costs Exponential LogPDF another 1.12–1.16×: 1% in the mean from 4,096
  elements up. Below that it loses in the mean, up to 2.2× at 8–64.
- *Gaussian LogPDF in one pass*, same bits on 4,096 values: 2.4–5.2× faster
  from 256 elements up. Blocks then gain nothing, and an output 8 bytes off
  costs 1.03–1.24× from 1,024 up (at 512,000 up to 1.41×, one run).
- *F1, the copy through the stack: fails its test.* Six kernels, 32 page
  spacings, output 64, 128 and 1,024 bytes past the input. It removes the
  extremes (Laplace LogPDF 4.6× to 1.8×), but at 64 bytes, the slowest offset,
  a spacing above 1.15× remains in 4 of 6 kernels (limit 2). At 128 bytes it is
  no faster in the mean in 4 of 6 (limit 1). Blocks of 256 are worse. Limit 3
  was not tested.

**If blocks are built after all, not in `executeStrategy`:** its VECTORIZED
lambda takes the parameter snapshot, so a loop there would take one per block
and break "one parameter state per batch". The loop needs one kernel per
operation, made after the snapshot and shared by VECTORIZED and PARALLEL: 68
call sites.

**Order, a commit per item:**
1. *One pass for the cheap steps left*, through `src/batch_kernels.inc`, same
   operations in the same order: Gaussian (all three), StudentT densities,
   TruncatedNormal (all three), Logistic LogPDF, LogNormal CDF, Beta densities below shape
   20, then Gumbel, Rayleigh CDF and VonMises if they gain. Only Gaussian
   LogPDF's gain is measured; the others also call `log`, `exp` or `erf`, so
   expect far less. A row that gains nothing keeps its code.
2. *F1 documented* for callers, in the parallel batch guide: which offsets are
   slow, and that half a page apart is clear.
3. *The programs of the "4.4 check runbook"*, plus an arm with a short first
   block, which no probe has.
4. *The check on K, I and M* (C optional), on item 1's commit. It decides the rest:
   - blocks, only if they gain over 1.10× on K or I at 102,400 or 512,000;
   - the short first block, only if on K or I it brings a row from over 1.10×
     to 1.10× or less and costs no row more than 3%.
   Neither: 4.4 is finished. Otherwise build it, and those machines check again.

**Done when:** `batch_bits` shows no changed bit on any tier; 4.3's guards and
the suite pass; no row is over 1.05× slower on Z; the check is read.

**Decided** [user, 2026-12-28]; replaces proposals 4 and 5 of 2026-12-27:
1. Item 1 comes before any block loop.
2. Blocks (F2) and the short first block (F9) are built only if K or I still
   needs them, by the two limits in item 4.
3. F1: no copy through the stack. The case is documented for callers.

**State, 2026-12-28:** items 1 to 3 are done on Z and in dev
(#372, `d4edd9c9`); the suite passes on NEON in CI. Every converted row gained,
Gaussian LogPDF 2.4–4.3× (AVX2 1.7–3.2×); no bit moved on five x86 tiers; suites pass (native,
GCC). Evidence: `docs/bench-evidence/2026-12-28-Z-one-pass/`. Item 3 measures
F9 with its own mode, `align`, in place of `alias`, and the 32 spacings with `spacings`,
in place of `pages`. Next: item 4.
Gaussian LogPDF's dispatch cost is stale until step 5.

### Step 4.4: the deferred `src/` fixes, in order [DERIVED, 2026-12-30]

**Items 1 to 4 are in dev.** Items 1 to 3 together on Z (`1873bd0d` against `02acb4ab`, AVX-512 and capped at
AVX2): 17,169 batch hashes and M's 33,600 overflow batches, 0 differ; 148 of 148 and 147 of 147 tests
pass, 0 warnings.

| | Item | Where | State |
|---|---|---|---|
| 1 | Student-t densities (#375) | C times, then merge | in dev; C confirms it |
| 2 | The ten calls with an infinite range | Z, each row timed first | in dev (#377) |
| 3 | `cmake/CodeLayout.cmake` checks the option's effect | Z | in dev (#376) |
| 4 | The short first block (F9), AVX tier only | built on Z, judged on I | I has run: **accepted** [user, 2026-12-30]; in dev with the one-load fix (#378) |
| 5 | The six Gumbel NaN signs | – | leave [DECIDED, user, 2026-12-30] |
| 6 | One visit: bits on Z, K, I and M, and I's repeated 4.4 check | all | done 2027-01-02, all pass ("After the visit") |

- *Item 3 can be tested on Z.* Clang 23 with `--target=x86_64-apple-macosx13.0` ignores the option
  as on K and C: the object is byte for byte the same. Z's own build obeys it: 897 of
  36,137 jumps on a boundary (2.5%), against 17.8% in `build-layout-off`.
  **Built** [2026-12-30]: configure compiles a probe with and without
  each option and warns if the object is the same. It warns for that macOS target and for an
  option that does nothing (clang-cl, cl.exe); it is silent for clang-cl, cl.exe, GCC and Clang for Linux with
  the real options. Not run on a Mac: C should see the warning, K (AppleClang 15) should not.
- *Item 2* [DERIVED, 2026-12-30]: `shift_scale` skips the range test when the range is infinite, so
  no call site changes. Z, AVX-512 and capped at AVX2: 17,169 batch hashes, 0 differ, suites pass.
  Eleven rows at 64, 1,024 and 16,384 elements, a desk run and so indicative: none loses over
  0.5%; at 1,024 they take 0.96–0.99× of their time on AVX-512 and 0.97–0.99× on AVX2. K, I and M
  compare bits in item 6.
- *Item 4* [DERIVED, Z capped at AVX, clang-cl, 2026-12-30; a desk run, so indicative]. The head goes
  inside each pass, in `forEach` and in `VectorOps`, not round the public call: up to three
  elements, then the output is aligned. No call site changes, and PARALLEL's slices get it too.
  - *Bits*: 17,169 batch hashes, 0 differ; 147 of 147 tests pass. SSE2, AVX2 and AVX-512 compile to the
    same code. `test_batch_agreement` now moves the output of long batches; it fails with a
    head that takes the scalar tail.
  - *From 1,024 elements a pass* (`kAlignedHeadMin`). At 64 a head cost up to 1.30×, at 256 1.08×.
  - *Output off a boundary, against dev*, 12 rows: Gaussian and Laplace LogPDF 0.93–0.94× at 4,096 and
    16,384, Uniform PDF and HalfNormal LogPDF 0.95–0.96×; the most any row loses is 2%, at 1,024.
  - *Not covered*: kernels that run in chunks of 512 (CDFs of Gumbel, Logistic and LogNormal, among
    others) stay under the limit, so nothing changes for them.
  - *I's check* [DERIVED, 2026-12-30]: **the limits are met.** Bits pass, 143 of 143 tests. Misaligned rows
    over 1.10× fall from 37 to 7 of 72; no cell loses more than 1%. The probe's own head cures 28 in the
    same run. The seven are all 8 bytes off: Exponential and HalfNormal LogPDF at every size
    (1.12–1.32×, no gain) and Uniform PDF at 4,096 (1.104×, from 1.28×).
    Evidence: `docs/bench-evidence/2026-12-30-I-f9/`.
  - **Accepted with those seven rows** [DECIDED, user, 2026-12-30].
  - *Is an investigation of the six LogPDF rows due later?* [DERIVED, desk test on I, so indicative] **No: the likely
    cause is found.** Both pass `values` as `y` and as `x`, so the kernel loads it twice, and with the
    output aligned each load is 8 bytes off. A copy of the loops gives the library's costs with two loads and 1.06–1.11×
    with one (`double_load.cpp` in the evidence). Few callers meet it: input and output must
    sit 8 bytes apart modulo 16, which whole `std::vector`s and PARALLEL's slices of them do not.
  - *The small fix instead* [DECIDED, user, 2026-12-30; built on Z the same day]: where `y == x`, `affine` and
    `square_affine` load once. Five calls: Exponential PDF, LogPDF, CDF; HalfNormal PDF, LogPDF.
    - *Bits*: AVX, AVX2 and AVX-512 on Z, 17,169 batch hashes and 33,600 overflow batches, 0 differ. Suites pass at
      AVX (147) and AVX-512 (148). `BatchKernels.OneArrayTwice` compares the new loops with the general
      ones; it fails for a planted mistake in either.
    - *Time on Z*, a desk run and so indicative: HalfNormal LogPDF 0.87–0.94× from 256 elements at AVX and
      0.93–0.95× at AVX2 (little at 102,400 there when misaligned); the other four, and AVX-512, stay within noise. A call pays
      about 1 ns for the test. clang-cl shows no gain for Exponential LogPDF, where I's desk test with GCC gained.
    - *I timed the seven rows again* [2027-01-02]: 1.06–1.13×, from 1.15–1.30×; five stay over 1.10×, accepted beforehand.
  - *Merged with dev on Z, 2026-12-30*: the new kernel of #375 and the new loop of #377 get the head too.
    I timed the head without #375 to #377; item 6 compares bits and repeats I's check on the whole.
- *Item 5: the signs stay* [DECIDED, user, 2026-12-30]. The input and the result are both NaN, and
  IEEE 754 gives a NaN's sign no meaning. Cause, read in the code: until 4.2 a last loop wrote
  `quiet_NaN()` over each NaN; now the arithmetic carries the NaN through, and its sign with it.
- *`scripts/compare_sweeps.py` counts two NaNs as equal* [built, 2026-12-30; no library code]. A sign or
  payload can show that other code now sets the NaN, as in item 5, so it says where:
  - *NaN input*: the NaN was passed on, so this is a note, not a failure: the count per distribution,
    method and column, with the old and new bits.
  - *No NaN in the input*: the library made the NaN and takes another path to it, so it fails.
  - *A number against a NaN*, or any other bit, fails as before.
  - Tested on a real sweep of Z with 13 planted cases: K's six rows pass with two notes, and every case
    that must fail does. The `batch_bits` hashes still ignore a NaN's sign.
- *Z's trial capture* needs Z quiet, so not beside a build here.

#### F9 check on I [run 2026-12-30; result under "Item 4", above]

Does the head built into each pass cure I's misaligned outputs without a loss? About an hour,
an estimate: three passes of two modes took 61 minutes on 2026-12-29, this is five of one. The key is
needed for steps 1 and 5 only.

1. **Prepare** as in the "Probe runbook", step 1: mains power, nothing else running, governor
   `schedutil`. Then, with a clean tree:

   ```bash
   git fetch origin
   git switch fix/v3.0.0-avx-short-head
   git pull --rebase
   git merge-base --is-ancestor 1cc6b59c HEAD && echo ok
   ```

2. **Compare bits and run the suite.** It loads every core, so never beside step 3. It must end
   in `RESULT: PASS`; a moved row or a failed test is a finding: stop.

   ```bash
   scripts/sweep_ab.sh --old 02acb4ab --new HEAD --isa AVX --out ~/libstats-bits-f9
   ```

3. **Time it**: the smoke first (0 warnings, `RESULT: complete (smoke: no record)`), then the run,
   behind the quiet gate. Leave the machine alone until `RESULT: complete`; after an
   interruption, start again with a new `--out`.

   ```bash
   python3 scripts/step44_run.py --machine I --old 02acb4ab --only align --out ~/libstats-f9-smoke --smoke
   python3 scripts/step44_run.py --machine I --old 02acb4ab --only align --passes 5 --out ~/libstats-f9
   ```

4. **Read it.** `results/report.md` compares old and new for aligned outputs only, and its `head` column adds
   the probe's own head to the built-in one. So count from the CSVs, old and new builds alike
   (copying from the raw file, drop the three-space indent, or the `EOF` is not seen):

   ```bash
   cat > ~/f9_compare.py <<'EOF'
   import csv, statistics as st, sys
   from pathlib import Path
   def cells(f):
       return {(r["case"], r["op"], int(r["n"]), int(r["x"])): float(r["ns"])
               for r in csv.DictReader(open(f)) if r["arm"] == "whole"}
   new = [cells(f) for f in sorted(Path(sys.argv[1]).glob("align-new_*.csv"))]
   old = [cells(f) for f in sorted(Path(sys.argv[1]).glob("align-old_*.csv"))]
   loss = {k: st.median(b[k] / a[k] for a, b in zip(old, new)) for k in new[0]}
   for name, t in ("old", old), ("new", new):
       off = [st.median(p[k] / p[(*k[:3], 0)] for p in t) for k in t[0] if k[3]]
       print(f"{name}: {sum(v > 1.10 for v in off)} of {len(off)} misaligned rows over 1.10x, worst {max(off):.2f}")
   print("new over old, the worst (limit 1.03):")
   for k in sorted(loss, key=loss.get, reverse=True)[:8]: print(f"  {loss[k]:.3f}", *k)
   EOF
   python3 ~/f9_compare.py ~/libstats-f9/results | tee ~/libstats-f9/results/f9-compare.txt
   ```

   On the evidence of 2026-12-29 it prints 36 of 72 rows over 1.10×, worst 1.32, for the new build of
   that day; `old` here should come near that. **The limits are those of the "4.4 check runbook"**: rows
   come from over 1.10× to 1.10× or less, and no cell loses more than 3%. The probe's own head cured 26
   of the 36: name the shortfall if this one cures fewer. Steady as there: at most a tenth of the
   cells over 10% apart between passes. The user decides on the result.
5. **Record and push**, on this branch; open no pull request.

   ```bash
   git pull --rebase
   D=docs/bench-evidence/$(date +%F)-I-f9
   mkdir -p $D/logs
   cp ~/libstats-f9/results/{*.csv,machine.json,report.md,f9-compare.txt} $D/
   cp ~/libstats-f9/results/logs/{run,*_[0-9]}.txt $D/logs/
   cp ~/libstats-bits-f9/summary.txt $D/bits.txt
   # now write $D/README.md, and the result under "Item 4", above
   git add $D PLAN.md
   git commit -m "bench-evidence: the short first block on I"
   git push
   ```

*Not answered by this run:* whether the minimum of 1,024 elements, set on Z, is right for I. The probe
started at 4,096. Its mode `alignshort` (256 to 2,048) asks that in the "Joint visit runbook", "I's head check".

### 4.4 check runbook [all five machines have run, 2026-12-29; I repeats it once F9 is built]

One visit per machine, Z first, then K, I and M in any order; C is optional. It
shows what step 4.4 gained, catches a loss before `src/` is frozen, and decides
whether blocks (F2) or a short first block (F9) are built. **It can start: PR 372
is merged into dev (`d4edd9c9`), its CI green.** Until the machines have run, `src/` and
`include/` do not change.

| Machine | Bits (3) | Timing (5), estimate | 4.2 timing (6), estimate |
|---|---|---|---|
| **Z** | done, five tiers | done, 55 min | done in 4.2 |
| **K**, **C** (optional) | `AVX2` | 70 min, slow-cell test included | 20 min |
| **I** | `AVX` | 70 min, slow-cell test included | 20 min |
| **M** | `NEON` | 70 min, slow-cell test included | 20 min |

The times come from the cells' lengths; Z took 55 minutes, builds included,
against an estimate of 45. Smoke-tested on Z (clang-cl) and under WSL2 (GCC 15.2). Nothing has
run on macOS: a small fix to `scripts/step44_*.py` or `tools/bench/probes/` there is
setup, not a finding, by the rules at the top of the "Probe runbook"; so is one to
`scripts/sweep_ab.sh` or `tools/bench/batch_bits.cpp`, which CI does not build.

**In every command below, replace `K` by the machine's letter and `AVX2` by its tier
from the table.** C, if it runs, does all of K's steps. The key is needed for steps 1
and 8 only. A pull between the steps is harmless while `src/` and `include/` stand still,
but not during a run.

1. **Prepare and update the branch** as in the "Probe runbook", steps 1 and 2.
   Check the start point: `git merge-base --is-ancestor e639c2f6 HEAD && echo ok`.
   Steps 3 to 6 fetch corvus and Highway from GitHub, so they need the network.
2. **Do not run step 3 beside step 5 or 6**: step 3 loads every core.
3. **Compare bits** (K, I, M). Needs no quiet machine. Two pairs: step
   4.2, not yet compared on these machines, and step 4.4. The second run includes the correctness suite, with 4.3's guards.
   Together about 15 minutes in Z's WSL2 guest; expect longer on the older machines.

   ```bash
   scripts/sweep_ab.sh --old 1b5d45f8 --new 079dc1cc --isa AVX2 --skip-tests --out ~/libstats-bits-42
   scripts/sweep_ab.sh --old ce9a9429 --new HEAD --isa AVX2 --out ~/libstats-bits-44
   ```

   Each must end in `RESULT: PASS`. A moved row or a failed test is a finding: stop.
   On K the first pair ends in `FAIL`: 6 Gumbel batch PDF and LogPDF rows of a NaN
   changed the NaN's sign, nothing else. Accepted for K, C, I and M [user, 2026-12-29], where
   the same six moved: `docs/bench-evidence/2026-12-29-K-step44/bits-42.txt`.
   After an interruption, run the same line again: it reuses its builds.
   (Step 4.3 changed results on purpose, so no pair may span it.)
4. **Smoke** the timing: two builds, then under a minute. Expect 0 warnings and
   `RESULT: complete (smoke: no record)`. On Z write `python` for `python3`.

   ```bash
   python3 scripts/step44_run.py --machine K --out ~/libstats-step44-smoke --smoke
   ```

5. **Run**, and leave the machine alone until it ends. It builds the library at
   `ce9a9429` and at the checkout, both with the checkout's probe, and times them in
   turns, five passes behind the quiet gate. It ends in `RESULT: complete`. It refuses a
   tree with uncommitted changes, so commit a setup fix first.

   ```bash
   python3 scripts/step44_run.py --machine K --out ~/libstats-step44
   ```

   After an interruption or `RESULT: incomplete`, start again with a new `--out`.
6. **Time step 4.2** (K, I, M), which was timed on Z only: against 4.1, no row
   slower by more than 1.05×. Read the ratios: the report's own line flags 10%.
   This spans 4.3 and 4.4 too; a slower row is traced before it is blamed on one.

   ```bash
   python3 scripts/step44_run.py --machine K --old 1b5d45f8 --only blocking,align --passes 3 --out ~/libstats-step42
   ```

7. **Read `results/report.md`** of each. The limits were set before any run:
   - *New against old*: no cell loses more than 10%.
   - *F2*: blocks are built only if they gain over 1.10× on K or I at 102,400 or
     512,000 elements. The last column is an estimate without the cost of one public
     call per block; a row over the limit in that column only goes to the user.
   - *F9*: the short first block is built only if on K or I it brings a row from over
     1.10× to 1.10× or less and costs no row more than 3%.
   - *F1* has no limit any more: the library does not work around it. The 32 spacings
     are for the record, and for K's owed test ("K: two tests owed").
   - *Slow cells* (all but Z; I and M added by the user, 2026-12-29): if a slow spell
     reaches 250 ms, or a 250 ms cell is *slow throughout*, settle longer cells or a
     better retake rule before step 5. A machine that ran without this test adds it
     with `--only slowcells` and a new `--out`. Z runs it beside its trial capture
     ("Step 7 runbook", 0).
   - *Is the run steady?* As in the "Probe runbook", step 5: more than a tenth of a
     mode's cells unsteady means repeat that mode with `--only` and a new `--out`; in
     step 8 take that mode's files from the repeat. Its modes here are `blocking` (F2),
     `align` (F9), `spacings` (F1) and `slowcells`. An unsteady `spacings` alone needs no
     repeat: name the disturbed pass in the evidence.
8. **Record and push**: the evidence folder, the row below and your column in "Where
   each machine stands". A limit not met is a finding: stop, and the user decides.

   ```bash
   git pull --rebase
   D=docs/bench-evidence/$(date +%F)-K-step44
   mkdir -p $D/logs
   cp ~/libstats-step44/results/{*.csv,machine.json,report.md} $D/
   cp ~/libstats-step44/results/logs/{run,*_[0-9]}.txt $D/logs/
   cp ~/libstats-step42/results/report.md $D/report-step42.md
   cp ~/libstats-bits-42/summary.txt $D/bits-42.txt
   cp ~/libstats-bits-44/summary.txt $D/bits-44.txt
   # now fill in the row and the column in PLAN.md
   git add $D PLAN.md
   git commit -m "bench-evidence: step 4.4 check on K"
   git push
   ```

   Z has no `step42` or `bits` files. Once the push is confirmed, `git worktree remove
   --force` the `old` and `new` folders of both `~/libstats-bits-*`; the rest of the
   work folders can go too. On I, restore the governor if you changed it.

| Machine | Date | Commit | Bits 4.2, 4.4 | New against old: worst | F2: best gain | F9: cured, hurt | 4.2: worst | Slow cells |
|---|---|---|---|---|---|---|---|---|
| Z | 2026-12-28 | `191386bc` | 0 differ (before the merge) | limit met, 1.01× | 1.01×: no | Uniform PDF and HalfNormal LogPDF cured, Exponential and HalfNormal LogPDF hurt: no | – | – |
| K | 2026-12-29 | `3ed57937` | 6 rows differ, NaN sign only, accepted; 0 differ | limit met, 1.01× | 1.07×: no | none to cure, 28 of 72 rows hurt: no | limit met, 1.015× | limit met: longest spell 35 ms, aligned buffers ¶ |
| C | 2026-12-29 | `3ed57937` | 6 rows differ, NaN sign only, accepted; 0 differ | limit met, 1.04× | 1.27× at 512,000 (Pareto LogPDF); 1.04× at 102,400 | none over 1.10×, 31 of 72 hurt: no | **not met**: Student-t LogPDF 1.10× at 1,024, 1.08× at 4,096 | 347 ms: can fill 0.25 s |
| I | 2026-12-29 | `9eb7968c` | the same 6 rows differ, NaN sign only, accepted; 0 differ | limit met, 1.00× | 1.08×: no | **26 of 36 rows cured, none hurt: build it** | limit met, 1.00× | limit met: longest spell 76 ms |
| M | 2026-12-29 | `9eb7968c` | 6 rows differ, NaN sign only, accepted; 0 differ | limit met, 1.01× | 1.04×: no | none over 1.10×, 1 of 72 hurt: no | **not met**: Uniform PDF 1.18× at 16,384 | limit met: longest spell 7 ms |

¶ K's `align` and `blocking` were repeated: unsteady in the run (up to 94% and 22%)
and again in the repeat (73% and 37%), because the clock pin stood down in some
passes. The verdicts are the same in both runs and on the pinned passes alone. In `align`, 2.6% of the cells with
the output 8 or 16 bytes off ran up to 3.7× slow for their whole 0.12 s; none with an
aligned output did. Step 5 aligns its outputs, so it should not be exposed [DERIVED].
Evidence: `docs/bench-evidence/2026-12-29-K-step44/`.

**I's run leaves two points, both decided** [user, 2026-12-29]; evidence:
`docs/bench-evidence/2026-12-29-I-step44/`.
1. *F9, the short first block, meets its limits on I*, in both timing runs: with the output 8
   or 16 bytes off, 36 of 72 rows cost over 1.10× (worst 1.32×); the head brings 26 to
   1.10× or less and slows none by over 3%. By the rule in the "Step 4.4 plan" that is enough
   to build it, but the head slows 28 of 72 rows by over 3% on K, 31 on C, and Exponential
   LogPDF by 1.10–1.13× on Z. **It stayed open until M had run** [DECIDED, user,
   2026-12-29]. M has: no row over 1.10×, so none to cure, and 1 of 72 hurt.
   **Build it for the AVX tier only, with the `src/` fixes; the other tiers keep their
   code** [DECIDED, user, 2026-12-29]. By item 4 of the "Step 4.4 plan", I then checks
   again.
2. *The six Gumbel NaN signs* of the 4.2 pair are those of K and C.
   **Accepted for I too; any fix waits, as there, until all machines have run and `src/` is
   unfrozen** [DECIDED, user, 2026-12-29].

Student-t LogPDF does not show C's loss here: 0.90–0.96× of its 4.1 time.

**Z's page-spacing part is accepted without a repeat** [user, 2026-12-28],
though a third of its control cells were unsteady: one pass did it, the mode has
no limit, and it decides nothing. Look at the passes one by one before repeating
a mode: `docs/bench-evidence/2026-12-28-Z-step44/`.

**C's run leaves four points, all decided** [user, 2026-12-29]; evidence:
`docs/bench-evidence/2026-12-29-C-step44/`.
1. *Student-t LogPDF* breaks step 4.2's limit of 1.05× up to 4,096 elements.
   Traced [DERIVED, 2026-12-29]: step 4.2 costs nothing; `768453fa` and `e639c2f6`
   moved the scalar overflow loop (#159) to a slow address. A cheap test before
   the loop makes the row 0.84–0.86× of its 4.1 time (prototype, bits not checked).
   `student-t-trace.md` there. **Fix it after all machines have run** [DECIDED,
   user, 2026-12-29], the more so if they show the same effect.
   *K's comparison* [DERIVED, 2026-12-29]: neither AppleClang 15 nor LLVM 23 is slow there.
   C's slow shifts are the JCC erratum: 8% on K when a shift puts the loop's jumps on
   32-byte boundaries. The loop takes a quarter of the row even when it is fast. Step
   4.4's `affine` tests an infinite range, which costs 1.5% at 1,024. Without that test
   and with the cheap test before the loop, the row is at 0.79× (prototype, bits not
   checked). `docs/bench-evidence/2026-12-29-K-step44/student-t-trace.md`.
   **LLVM 23 on macOS accepts the layout option against the erratum and ignores it**
   [DERIVED, 2026-12-29]; AppleClang 15, which made K's records, obeys it. So K must
   not change its compiler before its sitting without the test below.
   **AppleClang 21 on C ignores it too** [DERIVED, 2026-12-29]: 15.6% of jumps are on a
   boundary (3,284 of 21,022; `jumps_on_boundary.py` in that folder), and `student_t.cpp`'s
   object is byte for byte the same without the option. So any row on C can depend on
   placement, in all its records made with AppleClang 21; no threshold row comes from C.
   **Fix, with the `src/` fixes, after all machines** [DECIDED, user, 2026-12-29]:
   - The cheap test before the overflow loop in Student-t's densities (LogPDF 0.84–0.86× on
     C; prototype, PDF not timed, bits and suite not run). Cauchy LogPDF calls Student-t's.
   - In the same commit, the densities' last pass without `affine`'s range test, which is
     infinite there [DECIDED, user, 2026-12-29]: about 0.4 cycles per element on K, 2.5–3%
     of the row (LogPDF; prototype, PDF not timed, bits and suite not run).
     **Both built, 2026-12-29** (`1d89fd0b`, branch `fix/v3.0.0-student-t-densities`), checked on M: no bit
     moved, 143 of 143 tests pass; LogPDF takes 0.76× of dev's time and 0.63–0.68× of its 4.1
     time, PDF 0.82×, Cauchy LogPDF 0.82–0.84× (from 1,024 elements; less gain below); a batch with one overflow costs 1–3% more.
     `docs/bench-evidence/2026-12-29-M-student-t/`.
     **Confirmed on C, 2026-12-30** [DERIVED]: LogPDF takes 0.73–0.80× of its 4.1 time (it was
     1.10× at 1,024), no size in any pass over 1.00×; against dev, from 1,024 elements, LogPDF
     0.74–0.79×, PDF 0.78–0.80× and Cauchy LogPDF 0.79×. No bit moved, 143 of 143 tests pass.
     `docs/bench-evidence/2026-12-30-C-student-t/`.
     Z compares equal too. **Owed** [OPEN]: K and I compare bits, because the new kernel runs on
     every tier. That can wait for the other `src/` fixes and take one visit.
   - **Look at the other ten calls that pass `kAnywhere`** [OPEN; user, 2026-12-29], when
     that commit is made: TruncatedNormal, Gumbel and Gaussian (two each), Beta, Logistic,
     LogNormal and VonMises (one each). They test the same infinite range. All ten call
     one kernel, `shift_scale` (`src/batch_kernels.inc`), so one version of it without the
     range test covers them. Student-t's two calls (PDF and LogPDF) use `affine` and need
     their own version of that; no other call passes `affine` an infinite range. Not timed; most
     also call `log`, `exp` or `erf`, so expect little. Time each before changing it: a row
     that gains nothing keeps its code.
   - `cmake/CodeLayout.cmake` checks the option's effect, not only that the compiler takes
     it, and warns when there is none.
   - No build step that pads jumps: it adds nothing to the source fix, and with it 39 of 42
     rows stay within 2% on C; the other three are Student-t's densities and Cauchy LogPDF.
   - Keep the native compiler, above all on macOS, for the ABI; prefer fixes that work with
     AppleClang to a compiler switch.
2. *Steadiness*: `blocking` and `align` are over a tenth, and the clock pin stood
   down in all 47 passes. **Closed without a repeat**: K's was no steadier, and C
   does not decide F2 or F9. All of C's times are unpinned, its F2 gains at
   512,000 included.
3. *Slow cells*: spells of up to 347 ms can fill the capture's 0.25 s cell.
   **Closed: it does not hold up step 5.** C has no sitting there, and K, which has
   one, met the limit. Z runs the same test beside its trial capture ("Step 7
   runbook", 0).
4. *`sweep_ab.sh` fails the 4.2 pair on NaN signs alone*: the same six Gumbel rows
   as on K. **Accepted for C too; any fix waits, like Student-t's, until all machines
   have run and `src/` is unfrozen** [DECIDED, user, 2026-12-29].

**M's run leaves one point, decided** [user, 2026-12-29]; evidence:
`docs/bench-evidence/2026-12-29-M-step44/`. *Uniform PDF* takes 1.18× its 4.1 time,
over step 4.2's limit of 1.05×. Traced [DERIVED, 2026-12-29]: AppleClang 21 turns the
"below or above" of `settle` (`src/batch_kernels.inc`) into "not below and not above",
one more vector operation per two elements: 7 against 6. With the `or` kept, a copy of the loop
runs at 0.86× with the same bits (prototype, not built into the library).
The same `mvn` is in 16 NEON kernels; the others are not timed.
**Fix it with the other `src/` fixes, after all machines have run and `src/` is
unfrozen** [DECIDED, user, 2026-12-29].
**Fixed, 2026-12-29** (`91e91746`, branch `fix/v3.0.0-neon-outside-mask`): the `or` is
kept in all 15 kernels that lost it that way, and `forEach` no longer keeps a second loop
counter. Uniform PDF is at 1.02× of its 4.1 time, no other row over 0.96×; no bit moved,
143 of 143 tests pass. NEON only: the other tiers compile the same code, so their
4.4 records stand. M's own 4.4 times describe the code before the fix.

## v3.0.0 corvus adoption — where it stands [DERIVED, 2026-12-24]

Branch `dev/v3.0.0-corvus-adoption`, built on the v2.5.0 release; `main`
is the v2.5.x line (v2.5.1 released 2026-11-25, tag on `c744eb3`, merged
in here). The project version in `CMakeLists.txt` is still 2.5.1; the bump
to 3.0.0 is a release step.

**In the tree:**
- corvus is the special-function engine, found or fetched
  (`cmake/FindOrFetchCorvus.cmake`), pinned at v1.3.0; what the pin
  means and each machine's sweep: "corvus v1.3.0 is released".
- The pool design: #346 (`9bcafd9`), the WORK_STEALING removal #347
  (`8a20daf`), the 1.25× margin #348 (`f81f69a`), the two dependency
  floors #350 (`b16e7ad`) and #352 (`6d265a1`).
- Branch padding and loop alignment on x86-64 (`7417bc2`,
  `cmake/CodeLayout.cmake`, guard `test_code_layout`).
- The timing method spaced-v2 (`6b5829a`) with its later fixes: one copy
  of the reference loops (`377477c`), fixed buffer placement and the pin's
  stand-down (`63f3d74`), the measuring thread placed on the fastest core
  class (`c06938a`).
- No batch kernel allocates a temporary per call (`3c2a903`, `0384405`).
- The audits' small fixes (`dde8765`, below), the last change to `src/`
  before the corvus v1.3.0 bump, which moves no result.
  The last CI run recorded here is 51646436123, green on `7be7475` (the
  v1.3.0 pin).

**Void or superseded:** every threshold table and row cost in
`dispatch_thresholds.h`, and every bundle and A/B so far. All of them
predate `63f3d74` and `3c2a903`; step 5 of "Way ahead" replaces them.

**Dispatch is settled in v3.0.0, not re-arbitrated later [user,
2026-12-16; a release gate].** What a row and a cost are keyed on, and how
they are measured, derived and verified, must be settled and verified
correct for v3.0.0. Later releases add distributions and their tables;
re-deriving the whole profile across the ISA fleet because of a design
fault is not acceptable, since its cost grows with every distribution and
every ISA. Later releases may make corrections, not redesigns. #353
is the open part (its first half is decided in "Way ahead"): rows and
costs are measured at one parameter point per type, and Bernoulli and
Geometric dispatch today on Binomial's and NegBinomial's rows at 30–230×
their own CDF cost (K, Bernoulli CDF at 4,096: P 2.37× slower than
V, one unquiet pass, so the size is provisional). The other pass-through
rows are ChiSquared, Erlang and InverseGamma PDF/LogPDF (Gamma's row) and
Cauchy LogPDF (StudentT's).

### The audits [DERIVED, Z, 2026-12-20/21]

`docs/PLACEMENT_SENSITIVITY_AUDIT.md` (F1–F17; none timed, probes in its
§4) and `docs/SIMD_THREADING_AUDIT.md` (S1–S17).

- **Fixed in `dde8765`**, guards in `tests/test_audit_regressions.cpp`
  (all fail on `4a2a04d`): S1, S7 and F17 (`vector_pow*` forwards to
  `std::pow`), S2 (`logSumExpArray` propagates NaN at every size), S3
  (nested `parallelFor`, `parallelReduce`, `parallelStatOperation` and
  `parallelBatchFit` run on the calling worker), S6 (one feature
  predicate, `src/simd_gates.h`), S11 (`LIBSTATS_MAX_SIMD_TIER` also caps
  a fetched corvus; a system corvus gets a warning), S13 (pool size capped
  at the process affinity).
- **F3** waits for probe P3: about 30 fixup loops in 15 files, some
  reading `results`, benefit unmeasured.
- **S5 decided [user, 2026-12-21]**: `LIBSTATS_PORTABLE` becomes the
  default only after the in-file loops move into dispatched kernels (F5),
  so that it costs nothing. On Z today it costs VECTORIZED a median 1.28×,
  Uniform 3.0–4.8×, Laplace PDF/LogPDF 1.9/2.6×; SCALAR, the CDFs and the
  corvus-backed rows about nothing. Linux and macOS x86 builds already
  compile those loops for SSE2.
- **FP contraction off project-wide, as in corvus [user, 2026-12-21].**
  Portable against native changes 1,704 of 4,887 output hashes, all but
  136 from contraction. Done in step 4.1.
- **S12**: more than one processor group, and macOS, run unplaced.
- **Report-only, not rechecked**: S8, S9, S10, S14–S17.

**Placement tests** [DERIVED, Z, 2026-12-20]. T1: the output's offset from
the input changes a call's speed (at 64 bytes V and P up to 2.9× slow at
16K–32K elements), not the ranking of strategies. The period is 64 KiB of
physical address, not 4 KiB: "Z: what F1 is", in the probe runbook. T2: the
per-call allocation of a temporary, not where it landed, put Laplace
LogPDF in a mode about 6× slower in 18 of 30 processes; `3c2a903` removed
it (none slow in 30, both tiers; output bit-identical over 4,887 hashes).
T3: the distribution object's placement does not matter.

### Open, not covered by "Way ahead"

- **Placement rule [DECIDED, user, 2026-12-24]**: a bench fixes the
  placement of everything it times, code and data, and never leaves it to
  the linker or the heap. `strategy_profile`, `dispatch_model_bench` and, since
  2026-12-24, `distributions_bench` and `elementary_bench` take their
  buffers from `bench_buffers.h`. The probes and the other benches in
  `tools/bench/` still use heap vectors: move one before relying on its
  numbers for cheap kernels.
- **Whether the spinners now hold Z's clock level** [OPEN] needs a quiet
  sitting: the smokes of `c06938a` ran at 46% background load and the pin
  stood down.
- **Whether the irregular count should gate a run** [OPEN, 2026-12-19]
  (`check_run_clock.py --irregular-max`). K's clean runs read 0.7–1.3%, a
  disturbed smoke 83%. It is reported, not flagged.
- **Z's earlier locked-screen records** [DERIVED, 2026-12-25]: the captures
  of 10-14 and 11-24, the 10-15 rounds and others ran in Modern Standby. At
  equal tiers standby moves the median cell by 2% or less; the recapture
  replaces them. The 2026-11-27 quantile figures have no time stamps (and
  their "v1.2.1" was corvus `main` at `b089e83`): do not quote them. List:
  the measurement audit.
- **Branchy fix-up passes across the batch kernels** are #361 (v3.0.0),
  closed by "Way ahead" 4.2 [user, 2026-12-24]. This replaces the audit of
  2026-12-19 and its "not fixed before the capture".
- **A corvus placement audit** follows the libstats one, from its
  checklist [user, 2026-12-20]. corvus showed no code-placement effect on
  the paths tested (K); its cheap span kernels are untested alone
  (OldCrow/corvus#127, low priority).

## Fleet legs for v3.0.0 [OPEN; user, 2026-11-21]

The first round of legs (L1–L7) ran on all four machines in November
2026. What is still to run is L2 and L2b as below, then one sitting per
machine, Z first and then K, I and M at once ("Way ahead", step 5), by the "Step 7 runbook" under "Pool design —
decided", with the #156 regression check. The visit counts as L1. Each
machine writes only its own tier.

"Changed 2026-11-22", cited by bundle manifests: from `8c55bfc` the
profiler and three bench programs time each cell in its own steady state
(#320), so a bundle captured before it is not comparable cell for cell
with a later one, and rows derived from it are provisional.

### Leg status (edit only your own line)

- **Z**: L1 144/144 at the corvus v1.3.0 bump, 0 warnings, under clang-cl
  23.1.7, the same capped at AVX2, and cl.exe 19.52. AVX-512
  accuracy block from `164cbce`. Two bundles of 2026-12-20
  (`2026-12-20T11-42-15Z`, and `2026-12-20T16-37-12Z` capped at AVX2) are
  evidence only: dirty tree, pin standing down, before the fixes.
- **K**: L2 at `ca031b6`. Bundle `2026-12-19T19-01-46Z_…_sha-7a37440` and
  its A/B are done under spaced-v2; superseded.
- **I**: L2 at `5210c0f`. The capture at `377477c`
  (`2026-12-20T16-27-18Z_…_sha-377477c`) is clean but superseded, in I's
  tree, uncommitted. Its A/B was stopped [user, 2026-12-20]: the pin took
  a bad throughput level (0.837 ns/step against 0.559–0.592). Likely
  cause, untested on I: a spinner on the timed thread's SMT sibling.
  `c06938a` places them apart; **I smokes it first**.
- **M**: L2 at `01de45a`. Bundle `2026-12-19T19-21-10Z_…_sha-7a37440` and
  its A/B are done; superseded.

Each of these L2 sweeps: 26,882 rows, 0 contract violations.

### Rules on every machine

The rules that hold in every session are in AGENTS.md (Testing,
Platform-Specific Notes) and the global rules: signed commits made only
when asked, Release builds for every number, a guard shown to fail
first, the quiet-load thresholds, the Mac sandbox. These are the ones
the legs add:

- **Commit only your own**: your tier's rows in `dispatch_thresholds.h`,
  your `isa=` block, your `allow_<ISA>.csv`, your bundle and evidence
  directories, your status line here. `git pull --rebase` before every
  commit; this file is the one every leg edits.
- **Library code changes only by the user's decision.** A new defect or
  an unexpected oracle row: stop and report with evidence. If the fix
  also applies to `main`, it goes to `main` first on a small branch with
  a PR, then `main` is merged here; adoption-only fixes go straight to
  this branch. A fix that changes results means the other legs re-run L2
  from the new head, so say so in your status line.
- CI: this branch has no push trigger. Dispatch with
  `gh workflow run ci.yml --ref dev/v3.0.0-corvus-adoption` after a
  change to `src/`, tests, tools or the workflow; do not poll.
- **Only a quiet-machine run is a record**; anything measured on a
  machine in use is reported in conversation and written nowhere.
- Z: launch every measured binary yourself, never through ctest, opted
  out of power throttling, with the display held on and Kernel-Power
  506/507 logged over the run; a run with one is not a record [user,
  2026-11-28]. Helpers for all three: `scripts/windows_quiet_run.ps1`;
  why: `docs/VALIDATION_HISTORY.md`, "Zen 4 timing: power throttling".
  The CPU also steps down some 8–15 s into sustained load: set
  `LIBSTATS_BENCH_WARMUP_SECONDS=25` for the benches and precede each
  `strategy_profile` run with a discarded short pass.
- **Every timing bundle records the clock policy it ran under** [user,
  2026-11-25]. Linux: kernel version (`uname -r`) and, from
  `/sys/devices/system/cpu/cpu0/cpufreq/`, `scaling_driver`,
  `scaling_governor` and `energy_performance_preference` where it
  exists, plus `/sys/devices/system/cpu/intel_pstate/status` on Intel.
  macOS: `pmset -g` (power source and low-power mode). Windows: the
  active power plan (`powercfg /getactivescheme`). The driver, not the
  distribution, decides which governors exist: `schedutil` on I is the
  passive `intel_pstate` of a CPU without hardware P-states, and newer
  Intel and AMD CPUs pick their own frequency, so I's Linux readings are
  not assumed to hold for them.

### The steps

**L1 — native correctness.** Fresh Release build (`cmake --preset release
-G Ninja`, or the Windows presets in AGENTS.md); expect no compiler
warnings of libstats' own (K also gets the four expected below-floor CMake
warnings, two per library). Run `system_inspector --quick` and record the
tier. Run `ctest -LE "timing|benchmark"` and record the count: Z has four
Windows-only cases (`test_pool_unload_windows_*`) more than the others.
Record what `test_parallel_backend_selection` selects: GCD on the Macs,
`std::execution` on Windows, and on Linux `std::execution` with TBB or
pthreads without.

**L2 — accuracy sweep and block.** The tree must be clean and at a pushed
commit; the sweep stamps the commit it measured. `accuracy_sweep
sweep.csv` (write it outside the repo), then
`python3 tools/accuracy_vs_mpmath.py sweep.csv` with mpmath installed (ask
the user before installing anything). A full sweep rewrites only its own
`isa=` block; check with `git diff`. Expect 0 contract violations and no
row worse than the same row in that ISA's v2.5.0 block beyond noise.
Keep the sweep CSV and the per-row scores (`--rows-out`) for L2b.

**L2b — row gate and off-grid sweep.** Commands and how to read the
output: `docs/ACCURACY_CHARACTERIZATION.md`, "Row gate" and "Off-grid
sweep". Done on all four in November 2026 (`data/accuracy/allow_<ISA>.csv`).
Gate against v2.5.0 on the same inputs (`--grid-from` its CSV,
`--baseline` its rows), since two builds sweep neighbouring doubles
otherwise. The worse rows then were small-shape densities (#314) and
ill-conditioned rounding changes. Off-grid (seed 213), known: #317,
#318, and 120 NegativeBinomial survival rows over the oracle's time limit.

**L3** (prototype bit-identity), **L6** (the report on #156) and **L7**
(batch-gap check) are done. **L4** (the quiet session: timing tests run
`-j1`, `simd_verification`, the benches, the capture) and **L5**
(threshold rows) are replaced by the "Step 7 runbook". Tier ownership
stands: kAvx512 is Z's (clang-cl), kNeon M's, kAvx2 K's, kAvx I's [user,
2026-11-19: native values from the only silicon whose native tier is
AVX]. kSse2 delegates to kAvx.

### Machine-specific items

**Quiet-run gotchas** [DERIVED from the sittings]:
- **Z**: RAM went from 2 × 8 GB to 2 × 16 GB on 2026-12-30 (DDR5-5600, two channels, before and
  after; now CL40, Kingston KF556S40-16). Do not compare times at 102,400 elements or more across that
  date; two builds timed in one run compare as before.
  Gate CPU below 8%; the Aura Wallpaper Service must be off (it
  takes a full core). Every measured process is opted out of power
  throttling and the display held on: the screen turning off enters Modern
  Standby. Cores 0 and 4 are 1.5× faster than 1, 2, 3 and 5, so an
  unplaced thread reads two speeds. corvus #97: the first rows a process
  times can read 1.5× slow. Reconfiguring `build-clangcl` may not print
  the "Code layout:" line although the flags are applied (cosmetic).
- **K**: gate load 2.0. `biomesyncd`, `photolibraryd` and `mds_stores`
  burst. Background daemons move the core clock between turbo bins below a
  millisecond (`docs/bench-evidence/2026-12-18-k-turbo-bins/`); the pin
  exists for this. Gate the start on the 5-minute load as well: a run
  begun on a disturbed machine pins a wrong level. The throughput check
  (0.5% across a bundle's runs) catches that; only the irregular count
  catches a load that slows vector work and not the references.
- **I**: gate load 0.30, governor `schedutil` (`--expect-governor`), on
  AC. The daily `aide` check, `apt-show-versions` and the flatpak updaters
  burst.
- **M**: gate `cpu:15`, which does not exclude a user at the desk. Start
  from Terminal.app: a relaunch of the Claude app killed its launchd job
  and a Bash launch. Boot out Backblaze's `com.backblaze.bzserv`
  LaunchDaemon, pause CCC and Time Machine, and suspend the listed noise
  processes [user approves each sitting] (the list:
  `docs/bench-evidence/2026-11-24-m1-v300-cost/quiet_run.sh.txt`).
  `mediaanalysisd` broke one capture. A macOS update changes the SDK:
  rebuild clean.
- **Both Macs**: run outside the Claude Code sandbox. macOS stretches
  short sleeps on a locked screen (2 ms reads about 3, 20 ms up to 30).

**ThreadSanitizer on macOS** (K; the recipe `tools/bench/E4_BRIEF_KMI.md`
cites as the "Native-checks runbook", "K adds (1)"), never during a timing
run: `cmake -B build-tsan -DCMAKE_BUILD_TYPE=RelWithDebInfo
-DLIBSTATS_BUILD_TOOLS=OFF -DLIBSTATS_BUILD_EXAMPLES=OFF
"-DCMAKE_CXX_FLAGS=-fsanitize=thread -fno-omit-frame-pointer"
-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=thread
-DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=thread`, build with `--parallel 4`,
then `LIBSTATS_STRESS_SCALE=0.1
TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1:suppressions=$PWD/tests/tsan.supp
ctest --test-dir build-tsan --output-on-failure -LE "timing|benchmark"
--parallel 2`.

**Bit-identity check**: `<build>/tools/accuracy_sweep -
--strategy-identity parallel` prints the calls, `mismatched=0` and a hash,
and exits 0; run it at the default thread count and with
`LIBSTATS_THREAD_COUNT` at two others, and expect one hash. The control,
`--strategy-identity scalar`, exits 2 with mismatches today (S4). Earlier
hashes: the `*-native-checks` and `*-e4` evidence folders.

**WSL2 guest on Z** [reference, 2026-11-30]: distro `Ubuntu-26.04`, repos
under `~/Development`; GCC 15.2, Clang 23, TBB, valgrind, perf (user-space
counters). Run it as `wsl -d Ubuntu-26.04 -- bash -c '…'`, multi-line work
in a script file (`wsl.exe` expands `$variables` first). Build with
`--parallel 4`: a 12-job ThreadSanitizer build exhausted its 7.5 GB and
hung it. Good for Linux code paths, ThreadSanitizer and before/after
comparisons inside the guest. Not for Linux scheduling: Windows sets the
clocks and places the vCPUs. Label its timings "WSL2 guest", never
bare-metal Linux and never threshold data.

### #156 — decided [user, 2026-11-25]

(The evidence cites its earlier name, "#156 — what each machine still
owes".)

1. **The cost is accepted for v3.0.0.** Against `main`, across the four
   machines: batch CDF 0.67–12.4×, scalar CDF 3.5–14.4×, quantile
   2.0–15.6× on the gamma, beta, poisson, student_t and binomial
   families; up to 19× on the all-MSVC build. The batch API is the fast
   path.
2. **No local fast path.** Keeping v2.5.x cores for scalar calls would
   bring back the defects the adoption fixes and make scalar and batch
   disagree.
3. **The gate is a regression guard, not a target.** The absolute
   NEON targets are withdrawn. Each tier's figures on #156 are the
   v3.0.0 baseline; a later change may not worsen a cell by more than
   1.25×.
4. **The release documents state the cost** per route and tier, and
   advise the batch API for bulk work and clang-cl on Windows.
5. **Follow-ups in v3.1.0:** #338 (a batch quantile for the
   corvus-backed inverses) and #339 (corvus scalar code paths; corvus
   v1.3.0's recover no speed, so #339 closes with the wrapper change,
   made 2026-12-24, when this branch reaches `main`).

#156 is labelled `fixed-on-branch` and closes with the release.

**The regression check, in each machine's coming sitting**: measurement A,
the bench against `main`. **A cell fails when its dev ÷ `main` ratio is
more than 1.25× the ratio recorded on #156 [user, 2026-12-24]**; `main` is
the control, and absolute ns are not compared, because the bench's buffers
have moved since the baselines (`bench_buffers.h`, 2026-12-24).
`tools/bench/distributions_bench.cpp` and `elementary_bench.cpp` from this
branch's tip, built with the library's own flags against a Release build
of `main`'s tip and one of this branch (`tools/bench/README.md`). Three
passes, `main` first on passes 1 and 3 and this branch first on pass 2,
quiet, under the leg rules. Record ns per element, median of three, `main`
→ dev with the ratio, for batch CDF, scalar CDF and quantile of gamma,
beta, poisson, student_t and binomial, and what moved elsewhere. Evidence
under `docs/bench-evidence/<date>-<machine>-…/`.
- Baselines (on #156): M `2026-11-24-m1-v300-cost/`; I
  `2026-11-24-ivybridge-v300-bench-scaling-pool/`; K
  `2026-11-22-kabylake-v300-cost/sustained/`; Z
  `2026-11-24-zen4-v300-l4/` (clang-cl) and
  `2026-11-24-zen4-v300-msvc-and-scaling/` (all-MSVC), all under
  `docs/bench-evidence/`.
- `main`'s library code has had only comment and release edits since the
  baselines of M, I and Z. K's (`19d2c35`) predates the Cauchy quantile
  fix (#316), #268 and the cached thread count (`b8c149c`).
- v1.3.0's one-value cost (0.3 to 4.7 ns a call) can fail a cheap scalar
  cell: explain such a cell, do not waive it. Follow the rules for
  measuring under "corvus v1.3.0 is released".
- Known artifact in I's baseline: `erf` at 256 and 4,096 read 1.5× slow
  from 4K aliasing between the bench's two buffers.
- Measurement B (corvus per call against span length) is done on all four
  and is not repeated: at 2 to 8 lanes a scalar entry point would leave
  Beta's scalar CDF and Gamma's quantile 2–9× above `main`.

### After the legs

Steps 1–3 are done or carried by "Way ahead": the dev branch opens its
pull request at the release (step 6), the `PROTOTYPE` tags came out
2026-11-24, and #156 and the pool design are decided.

4. Performance-measurement audit [DONE on Z, 2026-12-25]:
   `docs/PERFORMANCE_MEASUREMENT_AUDIT.md`, findings M1–M12. The standard is
   in the AGENTS.md reading map and binds this repo from here. libstats
   meets rules 1, 5, 6, 7 and 9, and rule 10 in the capture and A/B tools
   (`scripts/check_run_clock.py` flags a run more than 3% off the others'
   clock); rules 2 and 3 partly; rules 4 and 8 not. Sittings already in go
   into the release docs only where they meet the rules, and are taken
   again where they do not. Open:
   - **M1 [DECIDED, user, 2026-12-25]:** `vector_log_avx512` makes ten
     batches 4.6–11× slow while one page of constants is unmapped. A branch
     fixes it, results unchanged. "Way ahead" step 4, with a trim guard shown
     to fail first.
   - **Bench fixes [DONE, 2026-12-25]:** M2, M3, M5, M6, M7, M9, M10; the
     timing method is now **spaced-v3** (`scripts/PROFILING_METHOD.md`). M4,
     M8, M11 and M12 before step 5.
   - **OldCrow/standards [OPEN, user]:** nine gaps and two corrections.
   - **OldCrow/corvus [DONE, 2026-12-25]:** no return to v1.3.0; filed for
     v1.4.0 as OldCrow/corvus#143 (the 64-byte offset effect in the kernels)
     and OldCrow/corvus#144 (`exp` on underflow).
5. Release docs: version 2.5.1 → 3.0.0, `CHANGELOG.md`,
   `docs/VALIDATION_HISTORY.md` (matrix, costs, the threshold tables),
   `MIGRATION_GUIDE.md`, README and AGENTS status lines. Also
   [2026-12-09]: `docs/BUILD_SYSTEM_GUIDE.md` says
   `LIBSTATS_MAX_SIMD_TIER` caps "arithmetic kernels only", but `exp`,
   `log`, `pow`, `sin` and `cos` are libstats kernels and are capped;
   only x86 `erf` and the special functions follow corvus's tier.
   `libstats.h:15` says "Zero external dependencies" (#343).
   - **Docs pass** [DECIDED, user, 2026-12-30], after the items here and
     before the release PR, on the model of corvus v1.3.0 (its
     `docs/RELEASING.md` step 6; commits `660c9ff` to `2addbb9`). Read every
     document against the code and the evidence for stale, inconsistent or
     wrong statements, and trim it.
     - *Scope*: README, AGENTS, PLAN (cut to live state), MIGRATION_GUIDE,
       `docs/`, `docs/UML/` (SVG text and `index.html`), the comments in
       public headers, and the text that examples and tools print. In dated
       audits and `docs/bench-evidence/`, check only file names, identifiers
       and links. Remove a finished audit once its open items are filed.
     - *Removed names*: search every file type, not `*.md` alone, which
       missed the atomic getters in a UML diagram.
     - *After the freeze*, a comment change in `src/` or `include/` must leave
       the library objects unchanged; compare them.
     - Obvious errors met before then are fixed when met.
   - **Regenerate the architecture diagram [OPEN; user, 2026-12-12; do
     not draw it before the release tree is final].**
     `docs/architecture-layers.svg` is replaced in place, so the
     existing embeds stay as they are: README ("header layering", line
     201) and `docs/HEADER_ARCHITECTURE_GUIDE.md` (line 5). Check that
     both captions and the guide's text still match the new figure.
     - *When*: after #343 and #344 (include cleanup) and the
       WORK_STEALING removal have merged, and after any other change to
       the include graph; before step 6's release PR.
     - *Source of truth*: a fresh trace of the header dependencies on
       that tree (the DAG levels, which headers each umbrella pulls in,
       what links corvus). A draft drawn on another machine from the
       2026-12 trace (the user has it; it is not in the repo) is a
       layout reference only. It predates the finished pool and the
       removal. Check each of its claims against the trace and the
       code before reusing it: the corvus version (pin 1.2), 27
       distributions in 7 families (7 derived headers at DAG L7, 20
       base headers at L6), the DAG level numbers, what the default
       and `LIBSTATS_FULL_INTERFACE` modes of `libstats.h` include,
       the thread pool's description (guided pieces, not "64-element
       aligned slices"), and the Threads, TBB, Highway and corvus link
       scopes.
     - *Style*: the same as corvus's `docs/architecture-layers.svg`
       (layer bands, inner component boxes, the bottom row of
       dependencies) and the draft. Title and footer say v3.0.0 as it
       shipped, not "anticipated".
     - *Generator*: a script beside `docs/UML/gen_dispatch.py`, so the
       next change can regenerate the figure rather than hand-edit it.
   - **What the release documents must state** [collected from the
     decisions in this file]:
     - per route and tier, #156's cost; the batch API for bulk work and
       clang-cl on Windows; the per-family quantile accuracy notes #104
       asked for; README still says "Zero Dependencies" (line 98).
     - PARALLEL's costs (E4): the 2 ms table's shortfall for a sparser
       caller (worst P ÷ V 0.88, a smaller gain, never a loss); the first
       wake after a long idle gap (up to about 25% on a cheap row); one or
       two helpers after a gap (forced PARALLEL only); a caller that
       sleeps on Apple silicon (the batch runs on the efficiency cluster,
       and one thread on a performance core can beat it by about 1.3×).
     - migration guide: with no polling pool, after a blocking gap on
       macOS the first milliseconds run about 3× slower, serial code
       included.
     - "default floating-point environment" as a batch contract (gate
       (6)(e)); under another rounding mode the tiers also differ (S9).
     - Windows: after the first PARALLEL batch the library cannot be
       unloaded and its workers live until the process exits; unloading
       and reloading a host plugin is safe. Linux and macOS `dlclose` is
       unchecked. S16 adds exit with a batch in flight.
     - `LIBSTATS_THREAD_COUNT` as a documented interface.
     - AVX2 under Linux is unmeasured ("Pool design — decided").
     - the floor spot-check's result, and the raised floors.
6. Release: PR to `main` closing every issue labelled
   `fixed-on-branch`; CI green; signed tag; GitHub release; close the
   milestone. Then pylibstats and libhmm (Cross-Repo).

## State of the v3.0.0 issues [DERIVED, 2026-11-24]

Milestone #6: 49 open, 3 closed (#312; #266 and #272 as split); the 11
pulled in on 2026-12-24 are under "Way ahead to v3.0.0". Issues stay open
until this branch reaches `main`; `fixed-on-branch` marks the ones that are
fixed and guarded here, each with a status comment.

- **Labelled `fixed-on-branch`** (GitHub's label is the list; on 2027-01-01 it gained
  #182, #215, #249, #269, #277, #307, #318, #323, #333, #334 and #353): #47, #103, #104, #107, #108,
  #110, #113, #126, #136, #138, #141, #156, #179, #213, #214, #221, #247, #248,
  #251, #252, #258, #262, #267, #270, #271, #287, #290, #311, #320. #107
  was labelled by M on 2026-11-24 (one trig table, `7879e9a`). #103, #104
  and #141 were labelled 2026-11-24, once all four ISA blocks were
  regenerated here: 0 contract violations each, and the large-shape
  `gamma`, `erlang` and `inverse_gamma` CDF rows at 1.4–1.8e-16 on every
  tier. #104's contract was settled 2026-09-02 (finite, best-effort); it
  was listed here as a decision owed by mistake. #47 was labelled
  2026-11-24 on K's AppleClang validation, checked against the issue's
  2026-08-20 closing conditions: the two-tier Bessel scheme is gone, the
  von Mises rows read the same on all four tiers, and the entropy guard
  misses on `main`. M made no statement of its own; its NEON block and
  its 135/135 with the guard in it cover it.
- **Wait on the capture (2):** #52 (timings and rows stated per tier;
  done for I) and #291 (kAvx derived; provisional until the capture).
- **Closed as split 2026-11-24 [user]:** #266 (CDF side resolved here;
  the density prefactors are #314) and #272 (Beta and NegativeBinomial
  CDF NaNs cleared here; the density paths are #315).
- **Decided 2026-11-25 [user]:** #156, the cost accepted ("#156 —
  decided" above); labelled `fixed-on-branch` with the others.
- **Left by #104, not blockers [OPEN]:** the 14 off-grid quantile rows
  over 100 ε (small shape, deep tail; present on `main`) are #334 in the
  patch milestone; the per-family quantile accuracy notes #104's acceptance
  asked for are not written (release docs); `truncated_normal` quantile
  on AVX-512 reads max_rel 6.3e+291 at p = 0.5, as in the v2.5.0 block:
  that row is #277 in the patch milestone (the median of a symmetric
  window is −1.4e-16, not 0, on Zen 4).
- **Pool design, merged with #346 (2):** #323 (slice arithmetic) and #333
  (no wake-up on submit; a timer tick on Windows).
- #52, #291, #323, #333 and #353 close with the release. Only #52 and #291 still need work.
- **#345**: `ConcurrencyGates.PoissonMedianUnderSetLambda` could trip its
  60 s watchdog when a loaded machine starved the reader. Not a deadlock;
  fixed in the test and closed 2026-12-31 (#397).
- **Include cleanup, filed 2026-12-09 [user], done 2026-12-31 in #394 (2):** #343
  and #344, each item checked here by removing the include in a scratch
  copy (`c++ -fsyntax-only`, GCC, AVX; tests and tools not compiled).
  - **#343**: `platform/simd.h` and `platform/parallel_execution.h` drop
    `common/platform_common.h` (`simd.h` needs only `<limits>` from it;
    five `src/` files lean on it transitively, and the AVX2, AVX-512 and
    NEON kernels are to be checked on their own tiers); the OS headers
    move to the `.cpp` files that call the OS; `thread_pool.h` and
    `benchmark.h` drop an unused `core/math_utils.h`; `math_utils.cpp`
    and eight foundation and infrastructure files stop including
    `common/distribution_impl_common.h`; three installed std-only
    `common/` headers that nothing includes are deleted (a "Breaking"
    CHANGELOG line). It takes over one bullet each of #218 and #219
    (patch milestone; strike them there when it lands) and touches #222,
    #114 and #42 without closing anything in them; each has a comment.
    Today `libstats.h` in either mode, `log_space_ops.h`,
    `dispatch_utils.h` and `parallel_batch_fit.h` reach the OS headers;
    a distribution header alone does not. On Windows that is
    `<windows.h>` without `NOMINMAX` [not reproduced on Z].
  - **#344**: `libstats_distributions_obj` leaves the corvus link loop
    (`CMakeLists.txt:759-766`); only `math_utils.cpp` and
    `simd_dispatch.cpp` include corvus.
  - **When**: step 4.6 of "Way ahead". Include-only, so the proof is a
    sweep with no row moved on one tier.
  - **Left to the Post-v3 refactor**: directory layout (`core/` and
    `platform/` each hold three layers; `common/` mixes leaf forward
    declarations with umbrellas) and the goodness-of-fit statistics in
    `math_utils.cpp` (#222). An include-layering check in CI (#114's
    last bullet; #222's acceptance names `review/include_graph.py`,
    which does not exist) is what would keep #343 from regressing.

Kept in libstats and not on corvus, by decision: the Student-t tail
kernels (`beta_continued_fraction`, `beta_i_large_a_half`) and
`inverse_t_cdf`'s solver; the density prefactor family
(`log_gamma_prefactor`, `beta_prefactor_constant`, `log1pmx`,
`stirling_remainder`); `inv_survival_normal_log`; the incomplete gamma
below `DBL_MIN` (`gamma_p_from_scaled`); libstats' own `exp`, `log`,
`cos` and `sin` SIMD kernels.

Filed from this work: #314, #315 and #317 (since moved into v3.0.0),
#316 (closed 2026-11-24), #318, #319 and #334. Small and unfiled:
- `SystemCapabilities` reports fixed cache sizes (256 KB L2, 8 MB L3;
  `src/system_capabilities.cpp:35`), where `cpu_detection` reads Z's 1 MB and
  16 MB. AUTO does not use them; the dispatch demo prints them.
- The clang-cl CI leg warns that `ilammy/msvc-dev-cmd` v1.13.0 targets
  Node 20 (the msvc leg no longer runs it). It is that action's latest
  release; harmless today. The fix is a script step calling `vcvars64.bat`
  (standards `WINDOWS-TOOLCHAIN.md`), as a fleet change with libhmm.

## Decided [DERIVED]

For v3.0.0:
- **Scope and order [user, 2026-10-26, 2026-11-19].** v3.0.0 is the
  corvus adoption plus the issues it needs. The accuracy patch
  (milestone #8) ships after it, as a v3.0.x (24 issues since
  2026-12-24, "Way ahead to v3.0.0"); none of its issues close as
  overtaken, since they are real defects. Then v3.1.0 Call paths and
  v3.2.0 New Distributions [user, 2026-12-24], then the Architecture
  Refactor.
- **Per-call cost does not block v3.0.0 [user, 2026-11-18].** It ships on
  corvus for the accuracy, pinned at v1.3.0 [user, 2026-12-21]. corvus's
  scalar forms (#110) turned out not to recover the speed; what is left of
  it is corvus #111, for corvus v1.5.0. Speedups that need no corvus
  change may be scoped into v3.0.0. Measured on Ivy Bridge, corvus's
  worst case in the fleet (two lanes, no FMA): single calls `lgamma(2)`
  18 → 144 ns, `lbeta` 76 → 1,742, `gamma_p` 112 → 1,358, `beta_i`
  342 → 3,531 against v2.5.0.
- **A code, build or CI change on dev** is committed and pushed to it
  directly, without a pull request, then followed by a dispatched CI run
  read before the next step [user, 2026-12-13].
- **Placement [user, 2026-11-19].** A fix that applies to `main` goes to
  `main` first, then `main` is merged into the dev branch. clang-cl work
  stays on the dev branch: clang-cl is needed only because of corvus and
  Highway under MSVC.
- **A fetched corvus builds as Release and uninstrumented** whatever
  libstats' configuration [user, 2026-10-25]. Instrumenting the
  dependency is noise, and corvus at -O0 starves the concurrency tests.
- **CI budgets [user, 2026-10-26; re-measured 2026-11-18; cl.exe leg cut
  from 40 to 30 minutes 2026-12-12].** Coverage 30 minutes with the suite
  whole. cl.exe leg: all four Highway tiers, `test_snapshot_consistency`
  in, `test_concurrency_stress` out (it starves at cl.exe-built corvus
  speed; it runs on every other leg, and natively on Z). If a slow runner
  pushes that leg at its budget, the snapshot test is the first thing to
  take out again.
- **`expm1`/`log1pmx` are not adopted from corvus in v3.0.0** [user,
  2026-11-18]. No accuracy to win (the rows that rest on `expm1` already
  read 1e-16), corvus exports them as spans only (56 and 105 ns for one
  call against glibc's 13), and libstats' uses are mostly scalar. On
  spans `expm1` is level with glibc, so the Exponential and Rayleigh
  batch loops are a v3.1.0 candidate.
- **kAvx takes Ivy Bridge's native values** [user, 2026-11-19], from one
  quiet capture after `src/` settles.
- **Trig and coefficient duplication stays** [user, 2026-11-21; #108,
  #221]: AGENTS.md, "SIMD kernel conventions".
- **Parallel backends for the `safe_*` wrappers** [user, 2026-11-21;
  #319]: GCD on macOS; `std::execution` on Windows and on Linux with
  TBB; the library's own pool on Linux without TBB; OpenMP not selected.
  The selection fixes (#179) are in; the rest is #319, pulled into
  v3.0.0 ("Way ahead" 4.6).
- **Two dependency floors per item [user, 2026-12-12/13]** (cited as
  "step 6"). The *supported* floor follows upstream support: the docs
  state it and CI builds at it, and an issue that reproduces only below it
  may be closed. The *enforced* floor is where configure fails; between
  the two it warns. This keeps K building until it is retired, which is
  not planned. The macOS floor is the releases Apple patches when each
  libstats release ships, so it rises. Intel macOS leaves the supported
  set when Apple stops patching macOS 26; x86-64 stays on Linux and
  Windows. Fleet source: standards `CMAKE-HOUSE-STYLE.md`.

  | Item | Supported | Enforced |
  |---|---|---|
  | macOS | 15 (15, 26, 27 today) | 13, when a deployment target is set |
  | AppleClang | 16 (Xcode 16.0, on `macos-15`) | 15 |
  | MSVC | 19.44 (VS 2022 17.14) | 19.38 |
  | GCC / Clang / clang-cl | 13 / 17 / 17 | 13 / 17 / 17 |
  | CMake | 3.25 (3.28 not taken for v3.0.0) | 3.25 |
  | Python (scripts) | 3.11 | none |
  | Highway | 1.4, stated | via corvus |

Standing:
- **Windows performance build is clang-cl [user, 2026-10-05]**, with
  cl.exe's `/arch:` flags (`/arch:AVX2` = AVX2 + FMA, F16C, BMI1/2,
  LZCNT, MOVBE; `/arch:AVX512` adds AVX-512 F, CD, BW, DQ, VL), so both
  compilers build the same ISA. cl.exe is the correctness build
  (standards WINDOWS-TOOLCHAIN §5); Z's timing and kAvx512 come from
  clang-cl.
- **Why the adoption is a major version [user, 2026-10-04].** The
  installed package gains `find_dependency(corvus CONFIG)`, so under
  `SameMajorVersion` a `find_package(libstats 2.x)` consumer would accept
  it and fail to configure without corvus; it also ends "zero external
  dependencies".
- **Accuracy-for-speed budget [user, 2026-10-04].** Slowdowns of 2×, 5×
  and up to ~10× are acceptable for accuracy fixes; 50–150× is not. 10×
  is a guide, not a hard limit: weigh how hot the function is for
  consumers (a Gaussian pdf matters far more than a von Mises quantile)
  against the effort, and maximise speed at the accuracy kept, within
  reasonable effort. Over-budget rows get a performance pass or a
  theoretical case that the cost is intrinsic (Known Gaps). Per-call
  corvus cost in v3.0.0 is the decided exception above.
- **Vectorized log1p and expm1 [user, 2026-10-04].** A `VectorOps`
  primitive is preferred to an inline composite. `vector_log1p` and
  `vector_expm1` are derived generically from each tier's `vector_log`
  and `vector_exp`; neither serves log1p(x) − x, whose cancellation
  amplifies their few ulp, so `detail::log1pmx_series` (atanh form) does.
  Pointing them at corvus's spans is the v3.1.0 candidate above.
- **Numerical kernel promotion [user, 2026-10-04].** A better method
  found here is fixed here, written to be moved (generated, verified
  constants; regime map; independent oracle; fail-first guards), and
  filed with corvus, which decides by its doctrine; after adoption
  libstats calls corvus and drops its copy. Distribution-specific
  kernels (the von Mises CDF) stay; their reusable machinery moves.
  Fleet rule: OldCrow/standards `NUMERICAL-KERNEL-PROMOTION.md`
  (adopted, `bf493ff`); filed: corvus #44 (the von Mises quadrature
  machinery, and fixed-cost incomplete gamma/beta), corvus #45.
- **Support-boundary rule (#161, #165) [user, 2026-10-03].** pdf/logpdf at
  a support boundary take the limit by shape: at x = 0, +inf for
  shape < 1, the finite density for shape = 1 exactly, 0 / −∞ above. Out
  of support is 0 / −∞ everywhere, Poisson included; no distribution
  returns `MIN_LOG_PROBABILITY`.
- **Special parameters [user, 2026-10-03].** A value path takes the
  shortcut for λ, α, β = 1 (or a standard parameter set) only on exact
  equality. The `isCauchy()` / `isStandard()` style queries keep
  `DEFAULT_TOLERANCE`: they report, and no value path reads them.
  `operator==` is exact since 2027-01-01 [user].
- **Quantile contract (#104) [user, 2026-09-02].** Finite best-effort:
  never NaN for p ∈ (0, 1), ±inf only on true overflow; discrete
  quantiles are min{k : F(k) ≥ p} on the library's own CDF.
- **±inf contract (#103) [user, 2026-09-02].** The mathematical limit
  where one exists, scalar and batch identical; von Mises keeps
  saturation as a documented exception.
- **Clean-room replacement is the remedy for a provenance defect.** An
  isolated child agent authors from a functional spec, with no access to
  the suspect implementation or its upstream. The orchestrator audits
  and integrates, and never authors. Each replacement ships a derivation
  doc and a divergence audit under `docs/` (proven on #67).
- **#172: no code with licence concerns used or derived from [user,
  2026-10-03].** It, and the review fixes after it, are built from
  published mathematics (Stirling's series, A&S 6.5.29) and the library's
  own helpers.
- **Project skills** live once, in `.claude/skills/`; `.agents/skills` is
  a tracked relative symlink. Edit only `.claude/skills/`. On Windows it
  needs Developer Mode plus a repository-local `core.symlinks=true`; Git
  for Windows defaults to false, and a clone records the value it found.
  Z is set (2026-10-03).
- **Archived branches** are signed tags: `archive/spike-corvus-bessel`
  (the only Tier 0 corvus Bessel code) and `archive/dev-v2.5.0-corvus`
  (the first adoption branch, ported onto v2.5.0 as this one).
- **CI and tooling [2026-11-11]** (rules and incidents: CI House Style §1,
  §6, §8).
  - Runner labels: jobs that install a versioned tool (gcc-13, gcc-14,
    clang-17, clang-tidy-17) are pinned to `ubuntu-24.04`, so image and
    tool move in one commit; everything else floats, macOS included
    (#294). What moving that pin needs: Known Gaps, "CI on ubuntu-26.04".
  - The canary runs weekly (Saturday, 03:25–03:40 UTC across the four
    workflows; `docs.yml` gained a schedule). A `canary-report` job opens
    a "Canary failed" issue, or comments on the open one (#295).
    Saturday because macOS runners are least contended then; GitHub starts
    scheduled runs hours late.
  - A change to lint-tool pins only skips the build matrix (`changes` job).
  - Pre-commit is enforced (#296): the `precommit` job runs every hook on
    all files. Before this the config existed and nothing ran it.
  - Project hooks are Python and both can fail: `check_pragma_once.py`
    and `check_no_debug.py` (debug markers; `std::cout` in library code
    outside a DEBUG-gated block). The copyright hook (no file carried a
    header) and the include-order hook (clang-format owns include order)
    were removed. Each hook was shown to fail on a planted case.
  - gersemi replaces cmake-format; clang-format hook is v23.1.5 (#297).
    Formatter output of #296 is `39e8402`, in `.git-blame-ignore-revs`.
  - `docs/bench-evidence/` is excluded from the fixers, clang-format and
    shellcheck: it is captured output, and two files hold lone CRs.
  - `tests/tsan.supp` suppresses the exception-release false positive on
    two frames, one per libstdc++ version (#294, #298).
  - No `actions/cache` in the `precommit` job (zizmor `cache-poisoning`).
  - `reviewdog/action-actionlint` stays at v1.83.0 or newer (#292).

## GitHub Synchronization [DERIVED]
Last reconciled against live GitHub state: 2027-01-02 (milestones and
counts).
- GitHub is the collaborator-facing source for issues and milestones;
  this file is the agent-facing state. When creating, closing, retitling
  or moving an issue or milestone, update this file in the same change.
- Re-check when a task reads or changes the backlog, or after 7 days.

## GitHub Milestones [DERIVED]
Closed: #1 v2.2.0, #5 v2.3.0, #7 v2.3.1, #2 v2.4.0, #9 v2.4.1, #10 v2.5.0
(released 2026-10-16). Milestone numbers do not sort in version order.

- **#6 v3.0.0 — corvus adoption** (36 open, 16 closed; on 2027-01-02 all but #52 and #291 are `fixed-on-branch`): itemized in "State
  of the v3.0.0 issues" above.
- **#8 Accuracy, contracts & kernel hygiene patch** (20 open, 16 closed),
  a v3.0.x:
  - Accuracy: #250, #263; #215, #277, #318 and #334 are fixed in #412, #249 no
    longer reproduces; #273 and #369 are fixed in #408. (#316 closed 2026-11-24, #243 to #246
    2027-01-01.)
  - Oracle and test tooling: #259, #260, #261.
  - Concurrency: #217. (#182 is fixed: `sample` takes one snapshot.)
  - Contracts, API and docs: #253 is documented, #269 fixed in #412. (#268 closed 2026-11-24.)
  - Cleanup and CI: #114, #152, #218, #219, #349.
- **#11 v3.1.0 — Call paths** (4 open; created 2026-12-24): #368 (SIMD kernels for the count densities), #338 (a batch
  quantile for the corvus-backed inverses), #359 (the per-call lock),
  #360 (the caller's floating-point state in pool helpers).
- **#3 v3.2.0 — New Distributions (Extended)** (7 open): #58 GEV, #59
  LogLogistic, #60 Triangular, #61 Wald, #62 Hypergeometric +
  BetaBinomial + Zipf. Settle #62's Zipf CDF design before planning; it
  scopes corvus work. Also #339 (corvus scalar code paths; closes with
  v3.0.0's wrapper change) and #342 (one large
  VECTORIZED LogNormal PDF call 1.6× slower per element than the same
  work in pieces; serial path, cause untested) [user, 2026-12-09].
- **#4 Post-v3 — Architecture Refactor** (8 open): #40, #41, #42, #43,
  #128, #222, #282, #285. #282 (one slice callable per batch site behind
  one scheduling seam) is the first step of #43 and is wanted whatever
  the threading direction [user, 2026-10-26]. #285 is gated on a fleet
  executor concept. #42 is on hold.

## Pool wake-up and batch spacing [DERIVED; found 2026-11-22, Ivy Bridge]

Cited by code, tools and evidence; the design it led to is the next
section. When the pool's workers sleep between spaced batches, PARALLEL
pays for waking them, and under Linux `schedutil` the package also sits at
a low clock. The profiler hid this: `initialize_performance_systems()`
started the work-stealing pool, whose idle workers polled and kept the
cores awake. So the crossover depends on batch spacing (on I, Poisson PDF:
4,096 or below with workers awake, 100,000–200,000 at a 2 ms gap), and
every table before the spaced capture assumed awake workers. The "slow
sizes" once read off #320 and #323 were mostly the low-clock state; the
task-sizing cost of #323 was real but modest. L7, `batch_gap_bench` on all
four machines, measured it (`docs/bench-evidence/*-batch-gap/`).

**Options** [decided, user, 2026-11-25]: (2) remove the polling and set
thresholds for sleeping workers, for v3.0.0; (4) thresholds chosen by pool
state, in v3.1.x with #307. Rejected: (1) keep polling plus a 50 µs spin,
(3) a spin of milliseconds.

### Pool design — decided [user, 2026-11-25; amended to 2026-12-12]

Built, merged with #346. The full record, with every experiment's tables,
is in `git show 0296770d:PLAN.md` under this heading.

**Decisions in force**
- **No idle burn**: workers sleep and are woken on submit (#333). **No
  spin.** Not back-ported to v2.5.x: it removes the clock-holding v2.5
  callers on Linux and macOS get from the polling.
- **Thresholds are set for sleeping workers.** AUTO never picks PARALLEL
  where it is slower than VECTORIZED for a spaced caller; back-to-back
  streams lose speedup below the new thresholds.
- **What "conservative" means** [user, 2026-11-25; kept 2026-12-12, "E4
  across all four"]: the crossover at a 2 ms busy gap, PARALLEL × 1.25 ≤
  VECTORIZED there and at every larger size. The shortfall for a sparser
  caller is stated, not removed: at each machine's 2 ms crossover a 20 ms
  or sleeping caller reads at worst 0.88, a 1.14× gain, never a loss.
- **Measured under the machine's default clock policy** [user,
  2026-11-29]; on I, `schedutil`. One table per tier, not per policy. A
  machine of the same tier under a kinder policy gives up PARALLEL on the
  cheap rows between 4,096–12,500 and 25,000–200,000. The v3.1.x
  pool-state thresholds are the answer to both; per-governor tables are
  not planned.
- **AVX2 under Linux is unmeasured**, accepted as low risk [user,
  2026-11-29]. kAvx2 comes from K under macOS and serves every AVX2 Linux
  machine. Exposed: those under `schedutil` or `ondemand` without
  hardware-managed P-states, Haswell and Broadwell and early Zen [from
  memory, not checked]. A virtual machine does not close this. The release
  notes state the gap.
- **Two thresholds by pool state, or a time-based gate**, is v3.1.x work.
  Only #307's fixed element gate comes into v3.0.0 ("Way ahead").
- **A "keep warm" opt-in** for callers who block between batches is a
  v3.1.x candidate, not a commitment.

**The pool job** (`ParallelUtils::runSliceJob`, `src/thread_pool.cpp`)
- One job per batch with an atomic index. Threads claim guided pieces:
  max(256, remaining ÷ (2 × runners)) elements, in 64-element blocks. The
  caller takes part.
- Pool size: one thread per logical CPU, capped at the process affinity;
  `LIBSTATS_THREAD_COUNT` (1–1024) overrides it.
- **Work floor F = 25 µs on every OS** (`kWakeFloorNs`): a batch wakes
  N ÷ (F ÷ cost[tier][row]) helpers, at most threads − 1; with none the
  caller makes one VECTORIZED call. Windows moved from 10 µs in E4 [user,
  2026-12-10]: 10 µs cost Z 40–60% on the cheapest row after a long gap.
  The cost is the row's, from the table beside the crossovers, not the
  tier's and not calibrated at run time.
- **The wake** (`submitBatch`): one operation under one lock, a
  `notify_one` per copy up to 4 (`kDefaultBatchWakeEachMax`), one
  `notify_all` above. If queueing a copy throws, the batch is rolled back.
- **The join**: the caller joins late (yields until the first helper
  enters, at most 50 µs) only when every helper is woken; otherwise at
  once. A pool thread never waits.
- **Apple silicon**: a caller found on an efficiency core
  (`pthread_cpu_number_np`) wakes every helper and joins at once. No key
  on the time since the last call, anywhere.
- **A piece that throws**: the rest of its own piece is abandoned, the
  other pieces still run, and the exception of the piece that starts
  lowest is rethrown.
- **No worker pinning on any OS** [user, 2026-12-12]: pinning leaves the
  median wake at 30–36 µs on Z and adds a tail to 25 ms.

**Why** (the numbers it rests on)
- One future per range is out: LogNormal PDF at 10,000 on 8 threads cost
  up to 5.68× the even split (K). Under the even split a slow or late
  worker set the call's time; claimed pieces removed that on all four
  (Gamma CDF's last range on I: 2.6–3.0 ms against 8.9–9.1).
- The caller not taking part costs up to 3.0× (I, after 20 ms). Joining
  late removes the one measured cost of taking part (K, back to back on a
  costly row, up to 1.46×).
- A tier-wide cost misjudges rows; a misjudged floor costs 2–11% on a
  cheap row's worst state on macOS and Linux, never correctness.
- No case for per-worker queues, and none to reopen guided against fixed
  pieces [user, 2026-12-08]: no contention on the counter at 12 threads at
  the library's piece sizes.

**Gate (6) [user, 2026-12-12]**, cited by its letters:
- (a) WORK_STEALING removed, the whole path, with a "Breaking" entry (done,
  #347). For a flat batch it was a slower PARALLEL with a weaker contract;
  users with nested or recursive work need their own scheduler.
- (b) No worker pinning.
- (c) `LIBSTATS_THREAD_COUNT` stays, a documented interface.
- (d) The 1.25× margin in the derivation (done, #348).
- (e) v3.0.0 states "default floating-point environment" as a batch
  contract; passing the caller's state to helpers is #360.
- (f) The `FreeLibrary` test (done on Z 2026-12-12: no hang, nothing
  changes).

**Open from the pool work**
- K's stage-2 floor run capped to AVX when K is idle [OPEN, optional]:
  whether the floor belongs to the OS or the tier.
- #342: one LogNormal PDF call over 196,608 elements costs 3.2–3.4 ns per
  element, the same work in pieces 2.0; cause untested. Related: F2, P2.
- VECTORIZED Gamma CDF after a sleep is bimodal per process on M (about
  490 or 815 ns per element, both E-core rates) [OPEN; user, 2026-12-02].
  It decides nothing so far: PARALLEL wins at either level.

**Finished sittings: labels cited from elsewhere.** All done; evidence
under `docs/bench-evidence/`. Nothing here is to be run again.

| Label | Result, evidence |
|---|---|
| the 15,000 dip | #323's task sizing on Z; split by elements since `a85ee31`. `2026-11-28-zen4-pool-split`, `2026-11-29-kabylake-pool-split` |
| E1 across all four: preliminary analysis; E1 decided | guided pieces, one thread per logical CPU, the caller takes part. `2026-12-01-e1-cross`, `*-e1-sched` |
| What E2 needs built; Added from stage 0; M, done 2026-12-02 | sleeping gaps and the one-operation wake; worker QoS changes nothing on M. `*-e2-stage0`, `2026-12-02-m1-qos` |
| Late-join runbook (I, M, Z); Decided: the late join as the base [user, 2026-12-04] | the bounded late join; amended by E2. `*-e2-join`, `2026-12-04-kabylake-e2-recheck` |
| Stage 2, the floor rules; Stage 2 — where it stands and what each machine needs; Across I, K and M — provisional analysis | floors of 10–100 µs compared. `*-e2-stage2` |
| Stage 2 follow-ups | spinning is no replacement for yielding; the E-core key confirmed. `2026-12-07-m1-e2-followup`, `2026-12-07-kabylake-e2-followup`, `2026-12-06-kabylake-e2-joinwait` |
| E2 decided [user, 2026-12-07] | the join, floor, cost table and E-core key above |
| Implementing the decided rule — who and in what order; Native-checks runbook (K and M concurrently, then I) | bit-identical and clean on all. `*-native-checks`. "K adds (1)", the ThreadSanitizer recipe, is under "Machine-specific items" |
| E3. Overhead and large sizes | no regression at large sizes. `2026-12-08-zen4-e3` |
| E4 runbook; E4 on Z; Traced on Z; E4 change | the wake, the Windows floor. `2026-12-09-zen4-e4*`, `2026-12-10-zen4-e4-*` |
| E4 on M; E4 on K; Scope of K's stop across the fleet; E4 on I; E4 across all four | closed [user, 2026-12-12]. `2026-12-10-m1-e4`, `2026-12-11-m1-e4-cell`, `2026-12-10-kabylake-e4`, `2026-12-12-ivybridge-e4` |

**E4's stop conditions**, as amended [user, 2026-12-10 to 2026-12-12] and
encoded in `tools/bench/e4_analyze.py`, for any later change to the pool:
FORCE_PARALLEL against FORCE_VECTORIZED more than 1.25× slower at 25,000
or above; more than 1.10× slower in both rounds back to back or after gaps
up to 2 ms; or, for the long-gap condition, more than 1.25× slower on the
mean. That condition covers gaps of 20 ms or more, any gap in a cell where
the floor wakes only one or two helpers, and any sleep on Apple silicon. A
stop on it alone is followed by one repeat of the full E4; if that passes,
the sitting is done and both are recorded.

### Step 7 runbook: background to the sitting [the steps are in "Sitting runbook", above]

**Do not execute this section.** "Sitting runbook" replaced its steps on 2027-01-02 and wins where they differ. Kept for the
reasons, the evidence and the labels that code and manifests cite.

This is step 7 of the pool design, now step 5 of "Way ahead to v3.0.0":
after `src/` is frozen, Z first, then K, I and M at once. The rules and gotchas
are under "Fleet legs for v3.0.0". Tiers: Z `kAvx512` (clang-cl), K `kAvx2`, I `kAvx`, M `kNeon`.

0. **Before any sitting:**
   - "Way ahead" steps 2, 3 and 4 are done, every machine's 4.4 check is
     read, `src/` is frozen and its CI is green. **Done** [2027-01-02]. Open: `v3/capture-tools` merged, and the timing part of
     the test audit done.
   - **The sitting tools** [decided, user, 2026-12-27; written 2027-01-01, in dev
     (#413), smoked on Z and under WSL2]: Gaussian(0.7, 1.9) in the
     capture, the AUTO check and the work-figure run (proposal 3); the
     work-figure run for any tier, with the output read (proposal 2); a script
     that enters both cost tables. That script gives every cost now in the header
     from its committed data.
   - **Trial capture on Z [run 2026-12-31 at `dd5fbddd`, portable build; agreed, user,
     2026-12-25]**, read before any machine captures. Result:
     - *Retakes of PARALLEL cells mostly fail.* 905 of 2,268 cells were irregular at
       first; two more tries rescued 229 (25%) and left 676 (30% of all). From 4,096
       elements 34.5% stay irregular, against 42–43% in Z's captures of 2026-12-20,
       without retakes. Half of the 676 have a median within 17% of the fastest call,
       three quarters within 22%.
     - *The costs do not use them.* `derive_row_costs.py` reads VECTORIZED cells only: at
       10,000–100,000, 18 of 810 are irregular and none is coarse. PARALLEL cells mattered
       only to the crossover table, since removed.
     - *Length:* 70 min a run, against 54–58 before. The 1,666 PARALLEL retakes take about
       13 of them [estimate, from the mean time per cell].
     - *Clock:* no single-threaded cell off its level. `check_run_clock.py` compares a
       single file with itself, so its "0 of 6804 cells" means nothing for one run.
     - *Coarse:* 269 of 6,804 (125 VECTORIZED, 144 PARALLEL), PARALLEL ones at 2,048
       elements or fewer.
     - *The script rejected the bundle* (exit 3): a power-button event put Z in Modern
       Standby for 0.19 s at 14:04:54. All cells were captured, so the counts above
       stand; the bundle is in no record. More cells were irregular after the event, but the
       distributions differ too, so this does not show a cause.

     **PARALLEL cells are taken once and only flagged [DECIDED, user, 2026-12-31]**, in
     `strategy_profile`. `dispatch_model_bench`, which runs the AUTO check, keeps its retakes: its
     verdict compares PARALLEL medians, and it was not part of the trial. (Corrected
     2026-12-31: this said `table_ab_bench`.) The trial's command:

     ```powershell
     .\scripts\capture_dispatcher_profile.ps1 -BuildDir build-clangcl -Runs 1 -Smoke
     ```

     It is a trial, not a record (`-Smoke` keeps it out of `data\`). Read
     from it: how many PARALLEL cells stay irregular after three tries
     (43–65% had a median over 10% above the minimum before retakes; if most
     still do, the retakes buy nothing: stop and decide first); its length,
     for "Time" below; that the clock check says OK; how many cells are
     `Coarse`.
   - **Slow-cell check on Z [done 2026-12-31, `21ab2c36`]: 0.25 s cells stand.** The
     longest slow spell was 27 ms, against a limit of 250 ms, and none of 791 cells of
     250 ms was *slow throughout*, the kind the retake rule misses; one was slow in
     part. In pass 4 the clock pin stood down, so its clock is not held.
     Evidence: `docs/bench-evidence/2026-12-31-Z-slowcells/`. Command:
     `python scripts/step44_run.py --machine Z --only slowcells --out DIR`; wake the
     display first, as the script refuses to start in Modern Standby.
1. **Sync and build** Release at the frozen head. Configure prints `Code
   layout:` and the options: Z
   `/clang:-mbranches-within-32B-boundaries;/clang:-falign-loops=64`, I
   `-Wa,-mbranches-within-32B-boundaries;-falign-loops=64`, M none
   applied. An x86-64 build with none, or a compiler warning rejecting
   one, is a finding. Build the tests too: step 8 runs them.
2. **Smoke**, before anything is measured; it copies nothing:
   - I, K, M: `scripts/capture_dispatcher_profile.sh --build-dir <dir>
     --runs 1 --warmup 3 --gate cpu:100 --only Uniform`
   - Z: `.\scripts\capture_dispatcher_profile.ps1 -BuildDir build-clangcl
     -Runs 1 -WarmupSec 3 -QuietPct 100 -Only Uniform`

   Read under `<build>/profiles/dispatcher/`: `logs/run.txt` (gate,
   warm-up, `exit=0`, the governor on I, `caffeinated=1` on macOS),
   `logs/noise_run1.txt`, `metadata.json` (`timing_method` must say
   `spaced-v3`), and the pin lines. I has smoked the spinner placement of
   `c06938a` [2027-01-02, in the visit]: 3 spinners on 3 other cores, 0 cells off
   the level, throughput level 0.592 ns/step, where the bad run had 0.837.
3. **L2 and L2b** ("The steps"), if not done since the freeze; they need no quiet machine. L1 is the
   visit; Z also builds with cl.exe and runs the suite there.
4. **Layout check: passed on all four** (K 6 of 6 with the options and 0
   of 6 without; Z 7 of 7; I within 1.004–1.006×; M within 1.008×).
   Repeat it only if the layout options change: `ctest -R
   '^test_code_layout$' -V`, three times each on trees with and without
   `-DLIBSTATS_STABLE_CODE_LAYOUT=OFF`, alternating, behind the gate.
5. **Spaced capture**, three runs:
   - Z: `.\scripts\capture_dispatcher_profile.ps1 -BuildDir build-clangcl`
     (optional `-ClockProbe <exe>`, built from
     `docs/bench-evidence/2026-10-05-zen4-msvc-vs-clangcl/clock_probe.cpp`)
   - K: `scripts/capture_dispatcher_profile.sh --build-dir <dir> --gate
     load:2.0`
   - I: the same with `--gate load:0.30 --expect-governor schedutil`
   - M: the same with `--gate cpu:15`

   It times SCALAR and VECTORIZED. On K, `logs/run.txt` must show another
   environment pad for each run. Read the clock
   check (below), fill in the bundle's `manifest.txt` notes, commit.
6. **Costs.** `python3 scripts/probe_run.py --machine <letter> --only params
   --out <dir>` times the large-parameter paths. Then
   `python3 scripts/derive_row_costs.py kAvx512 --bundle <bundle> --params
   <dir>/results` prints both tables and each cost that moves by more than 1.25×;
   explain those, then repeat it with `--write`. The machine's own tier only.
   Commit before step 7: its scripts refuse a changed tree.
7. **Work figure, then the AUTO check** (these replace the crossover rows and
   their A/B).
   - *Work figure:* `python3 scripts/dispatch_gap_run.py --machine <letter> --out
     <dir>`, about 100 minutes [estimate], times forced VECTORIZED and forced
     PARALLEL at six figures from 0.7 to 1.75 times the tier's present one, after
     2, 20 and 60 ms gaps and 20 ms asleep, the output read in every call. If the
     verdict is at an edge, repeat with `--centre`. Z's 40 µs was the lowest of the
     three figures tried in December, so only this run looks below it. The
     rule [DECIDED, user, 2027-01-01]: the figure whose mean slowdown in its worst gap is
     lowest, which is how Z's 40 µs was chosen; `dispatch_figure_judge.py` applies it.
     Set `kParallelWorkNs`.
   - *Evidence against that rule* [DECIDED, user, 2027-01-01: record it as routinely as
     what supports it; the limits are proposals, set before any sitting]. The judge prints
     the first four on every run, held or not; copy all four into the sitting's record. A
     `REVISIT` line goes to the user before the figure is entered.
     1. The chosen figure is more than 10% slow on average in its worst gap: no one
        figure serves every caller, and AUTO would need the pool's idle time.
     2. Averaged over the gaps, another figure is more than 2 points better: the worst
        gap outvotes the rest.
     3. More than 5% of cells in one gap are over 1.25×: the mean hides them.
     4. One row, measured at three sizes or more, is more than 10% slow over all its
        cells: its cost is wrong, or work does not predict its gain. Look there, not at
        the figure.
     5. Callers' real gaps differ from those timed (2, 20 and 60 ms, 20 ms asleep). In
        December 60 ms set 40 µs's worst case; if such callers are rare, it should not.
     6. CPU time, power or callers that run threads of their own matter: the rule counts
        elapsed time only.

     A different figure on each machine, a verdict at an edge, and rounds that disagree
     say nothing about the rule: the last two ask for another run. On December's data
     (Z, 40 µs, output not read) the first three hold: 6.9%, 0 points, 3.1%. The fourth
     finds Gaussian CDF, 10.9%: its cost, 6.6 ns, came from the old input ramp, and the
     run's own inputs took 3.9 (audit, M2). The capture replaces it.
   - *AUTO check:* `scripts/dispatch_model_run.py --machine <letter> --out <dir>`
     times AUTO against both forced strategies over all rows, and its judge lists each
     cell where AUTO is more than 1.25× slower than the better one: those go to the user.
8. **Timing tests and `simd_verification`**, on the final header, rebuilt: `ctest --test-dir <build> -j1 -L timing`
   and `<build>/tools/simd_verification`, quiet. On Z start each test program by hand, opted out of throttling,
   not through ctest ("Rules on every machine"). Record both counts for `docs/VALIDATION_HISTORY.md`. A
   failure is a finding: stop.
9. **Floor spot-check, no sitting needed**: read the helpers at LogNormal
   PDF 4,096 from the new cost. E4's results stand while K wakes 1 (cost
   at least 6.10 ns) and I wakes 2 (at least 12.21). If a count changes,
   say so; the release documents state the result.
10. **The #156 regression check** ("#156 — decided").
   `distributions_bench` has a row `gauss_under` (results that underflow) and
   prints the reference clock: compare rows only where the steps agree.
11. **Record**: on I, the speedup table of `docs/SIMD_BENCHMARK_RESULTS.md` from
    `scripts/vector_speedup_table.py <bundle>` and the forced-strategy column from the AUTO check at 400,000 elements (#291); your status line ("Leg status") and your column in "Where
    each machine stands"; commit the evidence and push. The next machine
    pulls first.

**Reading the clock check** (`logs/clock_check.txt`, both tools). It must
say `OK: one clock across the runs`. Per run: off the level at most 1%,
throughput level within 0.5% of the lowest run's (both flagged); the
irregular share is printed, not flagged. K's clean figures: capture
0.4–0.7% off, 0.8–1.0% irregular; A/B 0.2–0.5% and 2.1–2.7%. A FLAGGED
run, an irregular share well above K's, or a `timed out` count above 0 is a
finding: stop and report before the A/B. Retaking a run is the user's call.

**spaced-v3** (2026-12-25) is what the recapture uses: spaced-v2 below, with
fresh inputs at every size, Gaussian(0.7, 1.9) and its draws (N(0, 1) until 2027-01-01), PARALLEL cells
flagged by the same test (retaken only in `dispatch_model_bench`), and a finer clock on Windows. Rebuild first: the
capture stops on a stale program. Read the `multi-threaded cells` line of each
run's log, and the rows `analyze_crossovers.py` lists as moving by more than
2× between medians and minima.

**spaced-v2** ("7c"; `scripts/PROFILING_METHOD.md`) [user, 2026-12-18/19]:
a 2 ms gap, fresh inputs each gap up to 16,384 elements (a fixed input is
memorised by the branch predictor), 100 µs of vector work before each call
on AVX machines (the upper lanes power down after about 0.7 ms on K), and
on x86-64 the clock pin (physical cores − 1 spinners: Z 5, I and K 3) with
its level wait. A cell is irregular when its median exceeds its fastest
call by 10% and by 0.2 µs. Evidence: `2026-12-18-k-turbo-bins/`,
`2026-12-19-k-spaced-cell-bimodality/`, `2026-12-20-ivb-spaced-v2-pin/`.

"Which sittings spaced-v2 voids", cited by a manifest: every bundle and A/B
before `6b5829a`. The later ones are void too ("Void or superseded"), and
so are the REFUSE decisions of 2026-12-18 and 2026-12-19. How those were
ruled, as precedent: the A/B's crossover was taken, except for kNeon
Uniform PDF, which kept the table's 500,000 because a 0.24 ns cost recorded
to two decimals cannot decide 300,000.

**Time** under spaced-v2: K's capture 3 h 48 min and A/B 2 h 21 min; M's
2 h 52 min and 2 h 42 min. Z's run was estimated at 46 minutes before
spaced-v2; allow I and Z about 20% over their earlier captures. spaced-v3
took 70 min a run on Z with PARALLEL retakes (trial, 2026-12-31); without them, about 57 [estimate].

**Deriving** (the costs only; the parts on rows and the A/B criterion served
the crossover table, since removed, and stay as a record) [user, 2026-12-16; the "Dry-run derivation",
`docs/bench-evidence/2026-12-16-step7-dry-derivation/`]
- **Rows come from the new data alone**: rule 2 and the four decision sets
  are off, since all of them are back-to-back, polling-pool evidence. That
  is the script's default v3.0.0 mode.
- **Row costs come from the spaced bundles** [user, 2026-12-13], the median
  over 10,000–100,000 [kept, user, 2026-12-16]; `scripts/derive_row_costs.py
  kAvx512 --bundle <bundle>`. SSE2 and no-SIMD take `kAvx`'s. Rows whose cost
  steps inside that window move the helper count by less than one.
- **Criterion**, over the A/B's pooled files: CONFIRM when its crossover
  lies within one bench size of the new value, REFUSE otherwise, and the
  user takes the table value or the A/B's crossover; DISPATCH when AUTO is
  more than 1.10× slower than the strategy its table means. UNTESTED rows
  lie below the fork.

**Why the method is built in** [user, 2026-12-17]: the library guarantees a
consistent cost per element, within noise, with nothing for the user to
call. On K a 16-byte shift in the link moved Cauchy PDF from 1.6 to
2.3–2.5 ns (the JCC erratum); the layout options hold it, and
`test_code_layout` fails above 8%. corvus is built without them.
`docs/bench-evidence/2026-12-17-kabylake-avx-sse-state/`.

**Seen, unexplained** [OPEN]: PARALLEL cells vary by more than 5% between
runs in 95 of 336 (K); Laplace under AVX2 on Z varied most, SCALAR rows
included, before the fixes.

**Done when** the bundles are committed; every work figure is set and every
AUTO check read; and one commit on dev carries the header (costs, work
figures, the provisional notes rewritten), any script change and the
evidence, with CI by dispatch green. L1 on all four and L2 are recorded
here. Then **step 8**: #52, #291, #323 and #333 close with the release.

### Best-practice review of the pool [2026-12-09; closed]

1. **The wake woke every idle worker**: now one `notify_one` per copy up to
   4. A chained wake was measured and ruled out on Z.
2. **A failed allocation in `submitBatch`** left helpers with a dead
   context: fixed (`d7dd569`), guard
   `tests/test_pool_submit_batch_rollback.cpp`.
3. **Floating-point control state** is not passed to helpers: stated as a
   contract, gate (6)(e); #360.
4. **Unloading on Windows**: no hang. A started pool keeps its module
   mapped, with its workers, until the process exits. Linux and macOS
   `dlclose` are unchecked.
5. **Thread count under limits**: the variable stays; the affinity mask is
   read on Windows and Linux (S13); container quotas are v3.1.x, since no
   fleet machine can validate them.

Smaller: the slice job's fields share a cache line (F6, "Way ahead" 4.4);
Gaussian's fit calls `arch::safe_for_each`, a second executor (4.6); a raw
task's exception goes to `std::cerr`, and no batch reaches that path.

### Prototype sitting — runbook [done, 2026-11-28 to 2026-11-30]

Parts A (idle-wake guards), B (ThreadSanitizer on macOS), C (the spaced
measurement) and D (`pool_trace`) ran on all four machines
(`docs/bench-evidence/*-pool-proto/`). They led to E1: late or slow workers
held the even split's last range.

### Step 5, E1 sitting — runbook [done, 2026-12-01]

`sched_probe` on all four (`docs/bench-evidence/*-e1-sched/`,
`2026-12-01-kabylake-e1-followup/`, `2026-12-01-e1-cross/`). The probe's
build lines: `tools/bench/README.md` and `git show 0296770d:PLAN.md`,
this heading.

### Measurements this calls for [done, 2026-11-24, but for item 3]

Items as cited: 1 `scripts/fit_gap_model.py` (K's penalty is a fixed delay
of 60–90 µs, I's is neither a delay nor a factor); 2 `pool_wake_bench`; 3
privileged clock and idle-state samples; 4 the delay predicts other rows'
crossovers on K; 5 a sleeping caller; 6 finer gaps; 7 idle burn (I 24.8, K
10.5, M 5.6–6.6, Z 0.19 CPU-s per 10 s, all from the polling pool, now
gone); 8 eight threads on K (work stealing's gain at large sizes was its
thread count).

Item 3 is **skipped on I** [user, 2026-11-24]. Revisit only if the pool
design leans to a short spin, or if other machines' privileged samples
disagree; then prefer `pool_wake_bench` under `performance` with deep idle
states disabled (`cpupower idle-set -D 10`, restored with `-E`).

### K against I: two mechanisms, one symptom [DERIVED, 2026-11-23]

From the L7 runs, causes inferred: a spaced PARALLEL call pays a fixed
40–110 µs on K at every size, and runs 2.4–2.9× longer on I from 25,000
elements up. So a table for one machine cannot be corrected for the other
by one constant.

### K, measured: start delay, clock, and what the polling buys

[DERIVED, K, 2026-11-23]

`docs/bench-evidence/2026-11-23-kabylake-pool-wake/`. With a busy caller
the last worker starts late (60–75 µs a call) and runs at full speed. With
a caller that sleeps, everything runs about 3× slower for the first
milliseconds, serial code included: no threshold avoids that. The test
proposed for I was "If the slow run goes, it is the governor's policy"; I
ran it (`2026-11-22-ivybridge-pool-wake/`), and under `performance` the
slow run goes, leaving a start delay of 55–65 µs.

Not identified [OPEN]: VECTORIZED costs about 9 µs more per call after an
idle gap of 1 ms or more on K. The control of 2026-11-24 (a 256-bit
operation in the gap) left the step, so it was read as not the AVX unit;
the per-call probe of 2026-12-19 found a step at 500–700 µs that 100 µs of
256-bit work removes, and read it as the AVX upper lanes powering down.

### Labels cited from elsewhere

Kept above under their own names. These are gone from this file, and
resolve in history:

| Label | Where |
|---|---|
| R8; R9; "Table A/B on K and Z"; "At `d1adc95`, per machine"; "Trends" | `git show e1a11ec:PLAN.md` |
| "Next Steps (c)"; the #95 entry | `git show f508b12:PLAN.md` |
| "Decided 2026-09-29" (corvus constant-argument calls) | `git show e1a11ec:PLAN.md`, "Decided" |
| "Issue #33 Experiment" | `git show 2c6a4734^:PLAN.md` |
| the disposition table | `git show 43618cef^:PLAN.md` |
| "v2.5.1 patch release — fleet legs" | `main`'s history, from `c64af197` |
| "#156 — what each machine still owes" | `git show d23d3534:PLAN.md` |

## Design inputs from the threshold captures [OPEN]
From the v2.5.0 captures on three machines (tested 2026-10-06) and the
Ivy Bridge capture of 2026-11-18. Full analysis: `git show e1a11ec:PLAN.md`,
"Trends".
- **Crossovers are per machine; a table serves an architecture.** That,
  not run noise (a median 0–1 grid step), is why tables read off.
- **One threshold per (distribution, operation) cannot serve every
  parameter**: per-element cost varies up to 10× with the parameters, and
  AUTO is late mostly at costly ones.
- **SSE2 crosses sooner than AVX** (K 21 rows sooner, 0 later; Z 15, 1),
  so delegating kSse2 to kAvx is late on a fifth to a quarter of rows.
  No kSse2 table yet.
- **Below 4,096 elements PARALLEL does not fork** (#307), so a candidate
  there is not a crossover.
- **Thresholds follow per-element cost: supported** [DERIVED,
  2026-10-06]. log(crossover) against log(VECTORIZED ns/element) has
  slope −0.5 to −1.03 (−1 predicted; M −1.03, R² 0.85; K AVX −0.97,
  0.70; weakest Z SSE2 −0.51, 0.29), and one constant per machine and
  tier (2^16.8–2^18.2 ns) puts 69% of 648 rows within noise + 1 step,
  against 75% for the hand-tuned tables. K and Z differ by cost, not by
  noise: Z crosses later on 19–27 rows and sooner on 9–11, its
  vectorized cost about half K's, and the crossover ratio follows the
  cost ratio with slope +1.1 (AVX2, AVX; SSE2 +0.36). Exceptions are the
  two parallel-path defects fixed in v2.5.0 (#175, #176). Corvus replaced
  the kernels and invalidated every table. Evaluate a cost model
  (per-element costs × one per-machine overhead, perhaps calibrated at
  startup) against the tables; it ties into the post-v3 Architecture
  Refactor.
- **Don't depend on auto-vectorization.** Beta's large-shape cost was
  6–11× under MSVC and 2.3–2.8× on M until `998d985` wrote the Horner
  out (Known Gaps, MSVC codegen). Promoted kernels use explicit SIMD, or
  must be shown to vectorize on all three compilers: a candidate
  criterion for standards `NUMERICAL-KERNEL-PROMOTION.md`.
- **One capture harness**, after v2.5.0 and written to whatever
  threshold model v3 adopts [user, 2026-10-05]. Each machine needed its
  own quiet rule (K load < 2.0, M ambient CPU, Z the EcoQoS opt-out),
  and throttling cost Z one overnight. It covers warm-up, the quiet
  gate, the throttling opt-out, noise logging and the bundle layout;
  it could be a standards convention shared with corvus and libhmm.
- **Accuracy gate for each corvus swap:** all three ISA blocks now show
  0 contract violations. Proposed acceptance: 0 violations, and no row
  worse than the v2.5.0 block, on every ISA.

## Known Gaps [OPEN]
- **Audit against the fleet performance-measurement standard** [OPEN,
  2026-12-04]: a step of the release path ("After the legs", step 4),
  not a gap to carry past v3.0.0.
- Found by the release PR's documentation review [user, 2026-11-25]
  over 28 documents, and not acted on [OPEN]:
  - `scripts/test-cross-compiler.sh` requests build types (`GCCStrict` and
    the like) that `CMakeLists.txt` no longer defines.
  - `dispatch_thresholds.h` carries runbook identifiers and machine letters
    in comments.
  - `docs/NEON_LOG_DERIVATION.md`: a bound near line 94 that may be a typo
    in the mathematics, and two measured figures for scalar `std::log`
    that differ slightly (2.72 and 2.75 ns). Not changed: it is a
    provenance record.
- **CI on ubuntu-26.04** [2026-11-11]: the jobs that install versioned
  tools are pinned to `ubuntu-24.04` (#294, CI House Style §1). Moving the
  pin needs two things first: lcov 2.4 fails with `inconsistent` under
  `gcov-13` (`tests/test_discrete_quantile_bounds.cpp:57`), and the TSan
  exception-release false positive in
  `test_parallel_exception_propagation` is suppressed on two frames that
  differ between libstdc++ 14 and 15 (`tests/tsan.supp`); it depends on
  timing, so a pass proves little.
- **No CI leg runs the install-contract steps without TBB** since the GCC
  leg gained `libtbb-dev` (#290). Checked once locally; a second install
  leg would cover it at the cost of runner time.
- **`consumer_example_fetchcontent` fetches `main`**, so it cannot
  exercise this branch until it is merged.
- **Concurrency findings of 2026-10-06** are filed as #184–#191 and
  #178–#183; evidence in
  `docs/bench-evidence/2026-10-06-m1-concurrency/summary.txt`. Decided
  then: a FORCE_SCALAR batch locks per element and can mix states; one
  state under every strategy is a v3 design input (AGENTS.md, Batch API
  contracts).
- **Within the accuracy-for-speed budget, left as is**: Student-t CDF and
  quantile at large ν (5–8× against v2.4.1; the continued fraction),
  discrete log-pmfs (0.9–2×), FisherF (2–3×). The cost bench sweeps
  parameter bands at a fixed input range and does not resolve x-regions.
- **MSVC codegen behind clang-cl** [Z, 2026-10-05]: Gamma at large shapes
  1.5–1.6× behind, since MSVC does not contract FMAs; `vector_expm1`'s
  Taylor loop is scalar under MSVC, which the Pareto and Weibull batch
  CDFs use. Evidence:
  `docs/bench-evidence/2026-10-05-zen4-msvc-vs-clangcl/`.
- The `exp_max` clamp sits about 30 ULP below the true overflow
  threshold; in that window the kernels return `exp(exp_max)` where
  `std::exp` is still finite. A deliberate margin.
- von Mises circular variance (#93 residual): forming 1 − A costs about
  2κ × A's ULP error near the κ = 50 cut. Close to intrinsic in double;
  only a double-double complement export from corvus would remove it.

## Cross-Repo Dependencies [OPEN]
- **pylibstats** pins this repo by a `find_package` floor and a
  FetchContent `GIT_TAG` in its `CMakeLists.txt`; its pin-currency canary
  fails when it falls behind. It is at v2.5.1 (pylibstats 0.8.1). v3.0.0
  needs a major-version floor change and brings corvus into the wheels
  (pylibstats #20, #26): the Windows wheel (accept corvus's AVX2 cap
  under cl.exe, or build with clang-cl), the NOTICE and Apache-2.0 text
  for Highway, and Linux aarch64 NEON, which is unvalidated.
- **libhmm** ships the same corvus release (fleet coherence rule, libhmm
  #106) and needs the GoogleTest install fix (libhmm #146, this repo's
  #287). Shared rules and kernels: libhmm #103, #108.
- **corvus**: #110 (scalar entry points) is released in v1.3.0; #111
  (`LgammaDiffDd` cost) moved to corvus v1.5.0;
  #44 (von Mises quadrature machinery, fixed-cost incomplete gamma/beta)
  and #45 (`expm1`, `log1pmx` spans, landed) came from v2.5.0. The
  corvus session is the user's own. What its v1.3.0 asks of
  this repo is the subsection below.
- **standards**: the Node 20 action finding and the capture-harness
  convention (one harness for warm-up, the quiet gate, the throttling
  opt-out and the bundle layout) are candidates for the fleet repo.

### corvus v1.3.0 is released: pinned [done, 2026-12-24]

Released 2026-12-24, signed tag `v1.3.0` on corvus `76dfd0d`. **v3.0.0 pins
v1.3.0, not v1.2.1 [DECIDED, user, 2026-12-21].** Source: corvus's release
notes and `PLAN.md`; only the proof on Z and the sweep table below are
measured in libstats.

**What moves**

- **No result, with flush-to-zero off.** No kernel arithmetic, bound or API
  signature changed. corvus #22, which would have been an accuracy bump, is
  not in this release. A sweep with no row moved is the proof on each tier.
- **Results are now correct with flush-to-zero on.** On Linux, linking with
  `-ffast-math` turns it on. This covers x86, and AArch64 with GCC or Clang.
  It protects corvus's calls only, not libstats' own kernels.
- **A one-value call costs a little more:** 0.3 to 4.7 ns for the
  flush-to-zero check, by corvus's measurements on five machines. Batches are
  unchanged. Allow for it when reading #156's 1.25× guard.
- **The corvus audit is finished** and asks for no breaking change, so the
  hold of 2026-12-21 can lift.

**Proof on Z [DERIVED, 2026-12-24].** The same tree built at v1.2.1 and at
v1.3.0, three ways: clang-cl 23.1.7 (AVX-512), clang-cl capped at AVX2, and
cl.exe 19.52. The fixed sweep (26,882 rows) and the off-grid sweep (seed
213, 11,389 rows) are bit-identical in all three. At v1.3.0: 144/144
correctness tests and 0 warnings on each; `simd_verification` 70 of 70
(AVX-512). corvus came from an export of the tag; CI run 51646436123, all
15 jobs green, is the first build through the pin itself.

### Probe runbook [runs done, 2026-12-26; what follows is decided, 2026-12-27]

"Way ahead", step 2. One command per machine builds
`tools/bench/probes/placement_probe` (Release), checks it, runs the
machine's probes five times behind the quiet gate, and writes a report with
a verdict per probe. **No library code may change until the four machines
have run**: they must measure the same `src/`.

**Start from `57ce6d0a` or later**, with its CI run green (`gh run list
--workflow ci.yml --branch dev/v3.0.0-corvus-adoption --limit 1`). Z ran at
earlier commits: `src/` and `include/` are the same, and what the bench
fixes changed for the probes is under "Z's `params` row stands", below.

**Macs: expect minor corrections [user, 2026-12-24].** The probes were
written on Z and smoke-tested there natively (clang-cl), again after the
bench fixes (2026-12-25), and in its WSL2 guest (GCC 15.2, 2026-12-24; after
the fixes a syntax check only). Nothing has run on macOS or built with
AppleClang, so K, C and M may need small fixes to the probe tooling: a
compiler flag or warning, the `top` or `sysctl` parsing, `caffeinate`, a
path. **Such a fix is part of the setup, not a failed run or a finding.**

- Find them with the smoke (step 3), before the timed run.
- Fix only `scripts/probe_*.py`, `tools/bench/probes/` and the probe block
  of `tools/CMakeLists.txt`; and, only to make them compile,
  `tools/bench/sustained_timing.h` and `profile_inputs.h`, which the probes
  share with the capture. Never touch `src/`, `include/` or the limits in
  `probe_analyze.py`.
- Commit and push the fix by itself before the timed run, which refuses a
  tree with uncommitted changes, and repeat the smoke. The next Mac pulls it.
- If the fix changes what is timed (a loop, a case, a cell's length, the
  gate), stop and ask first: the machines must stay comparable.
- Still findings: a self-test that computes wrong values, a wrong tier, or
  an error or warning in the library's own code.

| Machine | Probes | Gate | Time (estimate) |
|---|---|---|---|
| **K** | P1, P2, P3, #353 | load 2.0 | 70 min |
| **C** (optional) | as K | load 2.0 | 70 min |
| **I** | P1, P2, P4, #353 | load 0.30, governor `schedutil` | 150 min (measured) |
| **M** | P1, P2, #353 | CPU 15% | 41 min (measured) |
| **Z** | P1, P2, P3, P4, P5, P7, #353 | CPU 8% | 160 min (measured, in two runs) |

Z's estimate was 60 minutes, so the other times may be low too.

The machines may run in any order, or at the same time.

1. **Prepare.** The machine to itself, on mains power: no builds, sweeps or
   other sessions. Follow this machine's entry under "Machine-specific
   items", "Quiet-run gotchas", above; C follows K's.
   Needed on `PATH`: `cmake` (3.25 or later), `ninja`, `python3`.
   - **K, C**: a normal terminal, or Claude Code with its sandbox off (the
     script refuses to run where the cache sizes are hidden). Start when the
     5-minute load is below 2.0 too.
   - **M**: Terminal.app, not Claude Code; Backblaze, CCC and Time Machine
     off, as its entry says.
   - **I**: note the governor
     (`cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`). If it is
     not `schedutil`, the user sets it with
     `sudo cpupower frequency-set -g schedutil` and restores it afterwards.
   - **Z**: Git Bash for every command below but the git ones, which go in
     PowerShell; clang-cl on `PATH`; Aura Wallpaper off. The script finds
     Visual Studio, opts the probes out of power throttling, keeps the
     display on and checks for standby.
2. **Update the branch**, in the machine's checkout with a clean tree (needs
   the key). On C, clone `git@github.com:OldCrow/libstats.git` first if
   there is no checkout.

   ```bash
   git fetch origin
   git switch dev/v3.0.0-corvus-adoption
   git pull --rebase
   ```

   Check the start point: `git merge-base --is-ancestor 57ce6d0a HEAD &&
   echo ok`.
3. **Smoke**: the build, then about five minutes on Z, most of it `params`. Use the machine's letter, and
   on Z `python` for `python3`. Expect 0 warnings and
   `RESULT: complete (smoke: no record)`; its numbers mean nothing.

   ```bash
   python3 scripts/probe_run.py --machine K --out ~/libstats-probes-smoke --smoke
   ```

4. **Run.** Leave the machine alone until it ends. The key is not needed.

   ```bash
   python3 scripts/probe_run.py --machine K --out ~/libstats-probes
   ```

   A pass ends in `RESULT: complete`. After an interruption, or
   `RESULT: incomplete`, start again with a new `--out`.
5. **Read `~/libstats-probes/results/report.md`.** Its last section counts
   the cells whose passes differ by more than 10%: if they are more than a
   tenth of a mode (`pages`: of its controls; `alias`: without `buffered`), the machine was not quiet; repeat that mode with
   `--only <mode>` and a new `--out`, and in step 6 take that mode's files
   from the repeat, whose own `report.md` goes in as `report-<mode>.md`.
   Modes: `alias` and `pages` P1, `blocking` P2, `fixup` P3, `scratch` P4, `pool` P5,
   `ownership` P7, `params` #353. A failed self-test, a warning or a
   wrong tier is a finding: stop and report it. Change no library code. (Tooling
   fixes on a Mac: see the top of this runbook.)
   **Look for "clock pin ... stood down" there too.** Such a pass ran unpinned,
   on K at a clock step 6–10% shorter, which by itself can put most of a mode over
   the 10% line. Name those passes in the evidence README, and compare the
   verdicts with the pinned passes alone (K's `report-pinned.md` shows how).
6. **Record and push.** Pull, copy the result without the build logs, fill
   in the machine's row below and its column in "Where each machine stands"
   ("Way ahead"), commit both. In the row, give the report's bold
   verdict and its worst ratio per probe, for example "F2 holds, 1.31×", and
   the commit from `machine.json`. Record what the report says; the user
   decides what follows from it. Replace K by the machine's letter. Run each
   git command alone and check `git log -1`.

   ```bash
   git pull --rebase
   D=docs/bench-evidence/$(date +%F)-K-probes
   mkdir -p $D/logs
   cp ~/libstats-probes/results/{*.csv,machine.json,report.md} $D/
   cp ~/libstats-probes/results/logs/{run,*_[0-9]}.txt $D/logs/
   # now fill in the machine's row and its column in PLAN.md
   git add $D PLAN.md
   git commit -m "bench-evidence: placement probes on K"
   git push
   ```

7. **Clean up**: `~/libstats-probes` and `~/libstats-probes-smoke` can go
   once the push is confirmed.

What each probe decides. The limits were set before any run: an offset or
position is slow above 1.15×, an effect counts above 1.10×, a parameter
point counts above 2× or below half the cost its row charges.

| Probe | Question | If it holds | If it does not |
|---|---|---|---|
| P1 | F1: is an output just past its input, modulo 4 KiB, slow? F9: is an input 16 bytes off a cache line? | F1: 4.4 takes the walk that shows no slow offset. F9: document the cost; the user decides on more | document it; no code |
| P2 | F2: do blocks of 1,024 beat one long call? K decides | blocking in 4.4 | discuss first [user] |
| P3 | F3, #361: what do the separate, guarded and same-pass edges cost? | sets what #361 should gain in 4.2 | #361 still removes the branch; expect no speed |
| P4 | F4, F10: do the caller's buffers collide with a kernel's scratch? | scratch placement in 4.4 | drop F4 and F10 |
| P5 | F6: does the slice job's shared cache line cost PARALLEL time? | `slicejob_layout.patch` in 4.4 | drop F6 |
| P7 | F8: is PARALLEL under-charged when the caller keeps its data? | the bench rewrites inputs; the work-figure run reads outputs (proposal 2) | the bench stays |
| #353 | How far does cost move with parameters? | cost by parameter, or a documented limit (step 3) | rows stay as they are |

| Machine | Date | Commit | P1: F1, F9 | P2: F2 | P3 | P4: F4 | P5: F6 | P7: F8 | #353: points out of band |
|---|---|---|---|---|---|---|---|---|---|
| K | 2026-12-25 | `feb6675b` | `pages`: F1 holds for the library, 1.48×. `alias`: F1 holds, library 1.68×, bare forward loops 1.89×; F9 matters, 1.46× (bare backward loop 1.64×) ‡ | F2 holds, 1.48× (11 cells); no block of 1,024 loses more than 3% | same pass 1.37–9.40× faster than separate, 1.20–9.91× than guarded | – | – | – | 40 |
| C (optional) | 2026-12-25 | `dd5615ea` | `pages`: F1 holds for the library, 1.57×. `alias`: F1 holds, library 1.35×, bare forward loops 1.91×; F9 matters, 1.38× (bare forward loop 1.61×) § | F2 holds, 1.50× (4 cells) §; no block of 1,024 loses more than 2% | same pass 1.29–9.49× faster than separate, 1.22–9.97× than guarded | – | – | – | 42 § |
| I | 2026-12-26 | `dd5615ea` | `pages`: F1 does not show for the library, 1.00×; bare loops 1.28×. `alias`: F1 holds, library 1.97×, bare forward loops 5.34×, both at 24 bytes, which `pages` does not time; F9 matters, 1.76× (bare backward loop 1.80×) | F2 holds, 1.61× (10 cells); no block of 1,024 loses more than 1% | – | does not show | – | – | 40 |
| M | 2026-12-26 | `2bf89708` | `pages`: F1 holds for the library, 1.25×, in one kernel at 16,384 elements only (see below). `alias`: F1 does not show, 1.00×; F9 does not matter, 1.00× (bare buffered loop 1.01×) | F2 holds, 1.13× (1 cell); blocks lose in 1, 0.90× | – | – | – | – | 25 |
| Z | 2026-12-25 | `d3776c62` | `pages` (`d9de371b`): F1 holds for the library, 4.22×. `alias`: bare forward loops 1.19×, library 1.00× (void, see below). F9 matters, 1.34× (bare backward loop 1.76×) † | F2 holds, 1.20× (2 cells); blocks lose in 2, 0.88× | same pass 1.42–2.34× faster than separate, 1.26–2.88× than guarded | does not show | does not show † | holds, 4 of 12 cells † | 29 (`5039bdba`) |

† More than a tenth of the mode's cells were unsteady in the run and again in
its repeat (P1 11%, 7% without the stack block; P5 17%, 22% patched; P7 19%); the verdicts did not
change. Not repeated a third time.

‡ Unsteady in the run and again in its repeat (`alias` 89% and 98%, `pages` 18%
and 88%): the clock pin stood down in some passes, and 4% of the cells ran in a
slow state. F1 holds and F9 matters in both, and on the pinned passes of both
runs together, where the library's worst are `pages` 1.38×, `alias` 1.70× and
F9 1.38×. The library's 1.68× and 1.70× in `alias` are one cell, Uniform CDF at 24
bytes, slow in only some passes; its steady worst is Gaussian LogPDF, 1.34× at
48 and 80 bytes. Not repeated a third time.
Evidence: `docs/bench-evidence/2026-12-25-K-probes/`.

§ Over a tenth of the cells unsteady (`alias` 73%, `blocking` 100%, `params`
97%, `pages` 12%); not repeated. The clock pin stood down in two passes each of
`alias`, `blocking` and `params`; on the pinned passes alone these modes are at
0–1% and the verdicts hold (`alias` bare loops 1.92×; F2 1.46×, 9 cells; there no
block of 1,024 loses more than 4%). `pages` was pinned throughout.
Evidence: `docs/bench-evidence/2026-12-25-C-probes/`.

**K: against Intel's predictions, below** [DERIVED, 2026-12-25; pinned passes]:
- *Hit:* in `alias`, the bare loops and Gaussian LogPDF are slow at the same
  offsets in nearly every pass, and worst with the input 16 bytes off (loops
  1.89× against about 1.6×).
- *Miss:* page spacings are not alike. In `pages` the same offset, 16 or 32
  bytes past, is slow in some passes and not in others from 16,384 elements up
  (Gaussian LogPDF at 32 bytes: 1.00× to 1.56×), so `alias` does not show all
  that `pages` shows. Cause unknown.
- *Hit:* `buffered` runs 1.3–1.7× slow in every pass with the output
  2,096–2,304 bytes past an input 16 bytes off. The report prints 1.00× because
  it compares near offsets only.
- *Hit:* F9 is the output's alignment. With the output on a 32-byte boundary a
  misaligned input costs at most 4% (without the stack block); with it off,
  Gaussian LogPDF costs 38%, Laplace LogPDF 10–14%, Uniform CDF nothing in
  most cells.

**K: two tests owed** [both run on K, 2026-12-29: the row and note ¶ in the "4.4
check runbook"; user, 2026-12-25]. Neither holds up I or M, which
run the probes unchanged; read their reports for both effects first, then
design the tests.
- *Slow cells, before K's sitting (step 5).* 4% of the `alias` and `pages` cells
  took over 2× their best, the fastest call included, so the bench's retake rule
  (median against fastest call) misses them. They appear in cells of 0.12 s and
  not in cells of 0.4 s; the capture's default is 0.25 s, so it may be exposed.
  Test: time one bare loop again and again at 0.12, 0.25 and 0.4 s, with
  timestamps. It answers how long a slow spell lasts and whether it can fill a
  0.25 s cell. If it can, settle longer cells or a better retake rule before the
  sitting.
- *Page spacing, before step 4.4's scratch placement.* The same offset is slow in
  some passes only, most clearly from 16,384 elements up, where the two buffers
  fill or exceed K's 256 KB L2: a cache effect is possible, not tested. Test:
  time all 32 spacings one by one, where `pages` keeps only the slowest, at 1,024
  and 16,384 elements. Run it on M too [user, 2026-12-26], in steps that suit its
  16 KiB pages. If 4.4 works in blocks of 1,024, that size decides. I can
  look for the cause at 1,024 only (Linux shows physical addresses), since it
  does not show the effect from 16,384 up [DERIVED, 2026-12-26]; its answer may
  not carry over to K.

**I: against Intel's predictions, below** [DERIVED, 2026-12-26]. All five modes
steady, no clock pin stood down. Evidence:
`docs/bench-evidence/2026-12-26-I-probes/`.
- *Hit:* the same offsets are slow in every pass. The library has one, 24 bytes.
  glibc aligns `malloc` to 16 bytes, so two separate buffers never sit 24 bytes
  apart; it takes a span that starts at an odd element.
- *Miss:* an input 16 bytes off does not make F1 worse (Gaussian LogPDF 1.97×
  aligned, 1.93× off).
- *Partly:* page spacings are alike from 16,384 elements up. At 1,024 a few cells
  near an alias are slow in one or two passes of five, as on C.
- *Hit, but shifted:* `buffered` runs 1.4–1.5× slow with the input 16 bytes off
  and the output 2,032–2,144 bytes past it, not 2,096–2,304.
- *Hit:* F9 is larger than on K, and it is the output's alignment: Gaussian LogPDF
  1.81× with only the output off, 1.07× with only the input off.
- *Hit:* blocks gain (F2), though K and C share it.
- *For 4.4:* no walk is free here. Backward clears 24 bytes but runs up to 1.36×
  slow with the output just before the input; the stack block shows no slow offset
  in the report but costs the bare AVX loop 2.3× (0.345 against 0.151 ns).
- *K's slow cells are not here* either: 0 of 1,620 in `pages`' controls. K alone
  has them. I does not show K's and C's page-spacing effect at 16,384 elements up,
  so it can look for a cause at 1,024 only; the larger sizes need C or K.

**M: what it shows** [DERIVED, 2026-12-26]. All four modes steady; no reading on
an efficiency core. Evidence: `docs/bench-evidence/2026-12-26-M-probes/`.
- *F1:* only Gaussian LogPDF, only at 16,384 elements, 128–1,024 bytes past the
  input. K and C are also slow at that size, 16–64 bytes past; I is not. Each
  buffer then fills M's 128 KiB L1 data cache, so a cache effect is likelier than
  an address collision [not tested]. At 1,024 elements, the block size of 4.4,
  nothing is slow.
- *F2:* the one gain (Gaussian LogPDF at 512,000) and the one loss (at 102,400)
  hold in every pass. Blocks of 1,024 cost Exponential and Gaussian LogPDF 6–11%
  from 4,096 to 102,400 elements.
- *#353, for step 3:* a row can be wrong at its own parameters. The tables are
  profiled on other inputs than the distribution's own: at the row's parameters,
  own inputs cost Uniform CDF 0.19× (K, C 0.24×, I 0.36×) and TruncatedNormal
  LogPDF 0.45× (K, C about 0.5×, I 0.72×). Cost by parameter alone does not fix
  that. Large-parameter Beta densities cost only 1.2× their row here, 2.1–3.2×
  elsewhere.

**C: run beside I, for the slow cells and the page spacing** [user, 2026-12-25;
this replaces "decide after I and M"]. What it shows [DERIVED]:
- *Slow cells: C does not have K's.* K's fall on all kinds of cells, controls
  included; C has none in `alias` (0 of 4,560) and none in `pages`' controls (0 of
  1,620). So neither the probe nor macOS on Intel in general brings them. K
  itself, its chip, its macOS 13 and what runs on it remain; C cannot tell these
  apart. The test K owes stands.
- *C has slow cells of another kind:* 18 of 540 cell-passes near an alias at 1,024
  elements, up to 7.7×, in one or two passes of five. They fit F1 at a bad page
  spacing, as on Z [not tested]. Run K's owed page-spacing test (all 32 spacings
  one by one) on C too, once it is written [OPEN; user, 2026-12-25]: C lacks K's
  other slow cells, which would blur the answer. No mode needs a rerun before that.
- *Page spacing: the effect repeats.* From 16,384 elements up the same offset is
  slow in some passes and not in others (Gaussian LogPDF, 32 bytes past, input 16
  off: 1.01× to 1.58×).
- *The clock pin* stood down in 6 of 25 passes, against 3 of 25 in K's full run.
  It matters only if C ever runs a capture.

**Z: a stack block needs a place clear of both buffers** [DERIVED,
2026-12-25]. P1's `buffered` walk sometimes ran about 2.1× slow, which its
report does not show. Cause, tested with the probe's own function in four
processes: its block sits half a page from the output, so with the output
2,096–2,304 bytes past the input the block lies just past the *input*, and the
copy-in has F1's pattern (2.2–2.4×, input 16 bytes off; a vector-loop copy
1.6–2.0× at either alignment). The slow input pages repeat every 16. With the
block as far as possible from both buffers modulo 4 KiB, no offset stayed slow
in all runs. So a block in step 4.4 must be placed against both. Rare 1.5×
cells at any offset remain, cause unknown.

**Z: `params` read branchy kernels too cheap; rerun** [DERIVED, 2026-12-25].
The probe cycled 4 input sets and Zen 4's branch predictor learned them. The
rerun with 64 (`5039bdba`, five passes, 1 of 207 cells unsteady) charges 36 of
207 cells over 15% more: Bernoulli CDF 1.28 to 5.28 ns, Exponential CDF 2.52 to
6.53, TruncatedNormal CDF 9.6 to 18.6 (its unsteady row was a predictor at its
limit). Points out of band: 29, not 37. The dispatch tables are little affected:
`strategy_profile` redraws inputs up to 16,384 elements only, so its cells at
20,480 and 25,000 are learned, and the row's median mostly hides them
(measurement audit, M3; fixed since).

**Z's `params` row stands after the bench fixes** [DERIVED, 2026-12-25].
`params` now draws its Gaussian row from N(0, 1), so K, I and M will charge
Gaussian CDF on other inputs than Z did (Z: 6.65 ns on the old ramp). Z timed
N(0, 1) in the same run, 3.64 ns: against it, Gaussian(0.7, 1.9) CDF is 1.34×,
not 0.73×, and no point goes in or out of band.

**Z: why P5 and P7 are unsteady** [DERIVED, 2026-12-25]. Mostly sporadic slow
spells, largest in the unpinned PARALLEL cells: the typical call takes up to 2.3×
longer, the fastest barely moves and the reference clock is normal. Source
unknown (`sustained_timing.h` describes the same episodes). Physical pages add
8–16% at 20,480 elements under WSL2, gone in huge pages, and at most about 3%
natively back to back. [OPEN] In one process of four, some buffer pairs stayed
up to 2× slow through five fixed-order rounds; three random-order processes did
not repeat it. By fastest calls P7 has 3 unsteady cells of 72, not 14, and F8
shows in the same kernels, so a third repeat would add nothing.

**Z: what F1 is** [DERIVED, 2026-12-25]. Zen 4 delays a load behind an earlier
store when **bits 0–15 of their physical addresses** match, or nearly: the
output 64 to about 256 bytes past the input, modulo 64 KiB. Two 4 KiB pages
collide one time in sixteen, by chance; in physically contiguous memory (a 2
MiB huge page) exactly at every 16th page. Predicted, then seen: spacings 16,
32, 48... in 4 of 4 huge-page runs, irregular ones in 3 of 3 with scattered
pages. It hits 1,024 elements as hard as 32,768. Consequences:
- `alias` tries one page spacing per cell and mostly misses it, so its "no
  library kernel" on Z is void as an answer to F1. `pages` (added 2026-12-25)
  times the worst of 32 spacings; run it on every machine.
- A program cannot see physical addresses, so no choice of offset between two
  *pages* avoids it; an offset within the page does (half a page is clear).
- Walking backward moves the slow window to an output just before the input
  (4,032; 13.9× at worst), so 4.4 would have to choose the direction, not
  always reverse.
- Timed on Z, five passes, worst of 32 spacings: Gaussian LogPDF, Laplace
  LogPDF and Uniform CDF run 3.0–4.2× slow at 1,024 elements and 2.1–3.8× at
  16,384 and 32,768, at 64–256 bytes past the input.
- AMD's guide (57647 rev 1.01, §2.12) says linear bits 0–11 decide
  store-to-load forwarding and advises against stores in flight that share
  them. It does not mention bits 12–15; those are our measurement. Its way
  predictor (§2.6.2.3) hashes the linear address, which cannot tell huge pages
  from small ones at the same linear spacing, so it is not the cause.

**K, C and I: what Intel's guides predict** [DERIVED, 2026-12-25, written before
those machines ran]. Sources: Intel's Optimization Reference Manual, volume 1
(248966-051) and volume 2 (356477-051, Sandy and Ivy Bridge). These are
predictions, not limits; a miss is worth a line in the machine's row.
- F1 (vol. 1 §15.8): a load and an earlier store conflict on *linear* bits 5–11,
  so the period is 4 KiB and the physical pages do not matter. Expect every page
  spacing to be slow alike, `alias` to show what `pages` shows, and the same
  offsets slow in every pass. A penalty is about 5 cycles, and more for a load
  that spans two cache lines, which may wait for the store to commit: expect the
  worst ratios 16 bytes off (`shift16`).
- Stack block: the probe's block is then just past the input whenever the output
  is 2,096–2,304 past it, so expect `buffered` slow there in every pass. That is
  the block's place, not a fault of the remedy (see Z above).
- F9 (vol. 1 §15.6.3): align stores before loads, as on Z. A store that splits a
  page costs about 150 cycles in that guide; Skylake cut only the *load* split,
  from 100 cycles to 5 (§2.7.3).
- I only (vol. 2 §2.1.5; vol. 1 §15.7, §3.6.1.3): stores drain at 16 bytes a
  cycle; 32-byte loads that are not 32-byte aligned wait for all earlier store
  addresses; 32-byte loads can lose to 16-byte ones beyond L1; loads can meet
  bank conflicts. Expect a larger F9 than on K, and a possible gain from blocks
  (F2) that K does not share. Haswell and later have no bank conflicts or line
  replacement cost, so K and C should not show these.

**Z: how to read the verdicts** [DERIVED, 2026-12-25; review with the user].
- F9: the output's alignment matters, not the input's (AMD 57647 §2.6.2:
  stores write in 32-byte units; a misaligned one takes two cycles). With the output on a
  32-byte boundary a misaligned input costs 3–8%; with it off, Gaussian
  LogPDF 32%, Laplace 27%, Uniform CDF 5%.
- F2: each block pays 15–70 ns for its call, which hides part of the gain.
  The report's last P2 column estimates the gain without it: Exponential about
  1.3×, Laplace 1.15–1.18×, no real losses, but the control reads 1.09× too.
  Read K's P2 with it; the agreed bound stays the verdict.
- F8, F6: in 6 of P7's 12 cells and 8 of P5's 18, PARALLEL wakes no helper
  (cheap kernel below its work floor) and equals VECTORIZED, so they test
  nothing. F8 shows in 4 of the 6 others and would change one choice at the
  1.25× margin: Gaussian LogPDF at 256,000 (P÷V 0.70 to 0.88).
- #353: of the 29 points, 14 are large parameters and 15 small or special
  ones (Bernoulli, Binomial with n ≤ 5, NegBinomial r = 1, Geometric).
  TruncatedNormal CDF's profiled cost moved 26% between two runs.

Where the programs differ from the audit's sketches [DERIVED]:

- P1 times each near offset beside the one half a page further on, which
  crosses cache lines the same way without aliasing. The sketch's sweep
  would have reported plain misalignment as aliasing.
- P3 adds the same-pass form (#361) and inputs half outside the support.
- P4 moves the caller's buffers through a page in one process, in place of
  60 processes at random addresses.
- P2, P4, P5, P7 and #353 time the library's own public calls.
- GCC 15.2 at `-O3` vectorizes P3's same-pass loop for AVX-512 but leaves
  it scalar for AVX and AVX2, where clang vectorizes it (I's GCC 13.3 not
  checked). It affects no probe run, since P3 runs on clang machines only;
  the consequence is written at step 4.2.

### Sweep runbook: the corvus v1.3.0 baseline [done, 2026-12-24]

Shows on each machine that the pin moved no result: `0296770d` (v1.2.1)
against its child `538ba00f` (v1.3.0), with the machine's own compiler.
**All five machines pass** (table below), so the probes ("Way ahead", step
2), which waited for this [user, 2026-12-24], can start. One
`scripts/sweep_ab.sh` run does all of it: two worktrees, two Release
builds, the correctness suite on the new one, four sweeps, the
comparison. It fetches corvus from GitHub and ignores an installed one.
The machine need not be quiet; do not run it beside a timing run.
Rehearsed in full on Z's WSL2 guest, 2026-12-24 (GCC 15.2, AVX-512): pass,
140/140 tests, 11 minutes with `--jobs 6`; expect longer on the older
machines. The comparison was shown to fail on one changed bit.

| Machine | `--isa` | What to expect |
|---|---|---|
| **K** | `AVX2` | AppleClang 15: below-floor CMake warnings in `logs/*.configure.log`, two for old and four for new (corvus v1.3.0 checks the floors too), not counted by the script |
| **C** | `AVX2` | As K, without the below-floor warnings |
| **I** | `AVX` | GCC 13.3; no FMA, so the slowest run |
| **M** | `NEON` | AppleClang 21 |

1. **Shell.** On the Macs, a normal terminal or Claude Code with its sandbox
   off: the sandbox hides the cache sizes and blocks the SSH agent. The
   script refuses to run when the cache sizes are hidden. Needed on `PATH`:
   `cmake` (3.25 or later), `ninja`, `python3`; nothing else is installed.
2. **Update the branch**, in the machine's libstats checkout with a clean
   tree. The key is needed here and in step 5, not between. On C, clone
   `git@github.com:OldCrow/libstats.git` first if there is no checkout.

   ```bash
   git fetch origin
   git switch dev/v3.0.0-corvus-adoption
   git pull --rebase
   ```

3. **Run**, with the machine's tier from the table:

   ```bash
   scripts/sweep_ab.sh --old 0296770d --new 538ba00f --isa AVX2 --out ~/libstats-sweep-v130
   ```

   It may be started again after an interruption: it reuses its builds.
4. **Read `~/libstats-sweep-v130/summary.txt`.** A pass shows all of these:
   `old: fetched corvus v1.2.1` and `new: fetched corvus v1.3.0`, each with
   0 compiler warnings; `100% tests passed`; `SAME fixed.csv` and
   `SAME offgrid.csv`; `RESULT: PASS`. The number of tests and rows may
   differ a little from Z's.
   **Anything else is a finding: stop, change no code, and report the
   summary and the first moved rows.** Keep the folder.
5. **Record and push.** Pull again, fill in only this machine's row below,
   commit that one file, push. Run each git command alone and check
   `git log -1`. The CSVs are not committed; the hashes stand for them.

   ```bash
   git pull --rebase
   # now fill in the machine's row in PLAN.md
   git commit -m "PLAN: <machine>: corvus v1.3.0 moves no result" -- PLAN.md
   git push
   ```

6. **Clean up**, once the push is confirmed. This deletes the two worktrees
   and their builds; the summary, logs and CSVs stay.

   ```bash
   git worktree remove --force ~/libstats-sweep-v130/old
   git worktree remove --force ~/libstats-sweep-v130/new
   ```

| Machine | Date | Compiler | Tests | Fixed: rows, sha256 | Off-grid: rows, sha256 | Result |
|---|---|---|---|---|---|---|
| Z | 2026-12-24 | clang-cl 23.1.7, AVX-512 | 144/144 | 26,884, `43b81067463e` | 11,398, `f83242f3a26a` | pass |
| Z | 2026-12-24 | clang-cl 23.1.7, capped at AVX2 | 144/144 | 26,884, `1de898c89549` | 11,398, `585a4f2b0037` | pass |
| Z | 2026-12-24 | cl.exe 19.52 | 144/144 | 26,884, `e68673958958` | 11,398, `84d82d190694` | pass |
| K | 2026-12-24 | AppleClang 15.0.0 | 140/140 | 26,884, `0a70f5453fcb` | 11,398, `838807369baf` | pass |
| I | 2026-12-24 | GCC 13.3.0 | 140/140 | 26,884, `9cb9306d736e` | 11,398, `e5a67e94b0a4` | pass |
| M | 2026-12-24 | AppleClang 21.0.0 | 140/140 | 26,884, `bc809742f142` | 11,398, `a304d14471b0` | pass |
| C | 2026-12-24 | AppleClang 21.0.0 | 140/140 | 26,884, `0a70f5453fcb` | 11,398, `838807369baf` | pass |

The row counts here include the sweep's header and comment lines (2 and
9), so they are the 26,882 and 11,389 data rows of the proof on Z. The
hashes identify a sweep; they need not match between machines, because
compilers and math libraries differ in the last bits. K's and C's do
match [DERIVED]: AppleClang 15 on Kaby Lake and AppleClang 21 on Coffee
Lake give the same bits in every row.

**New, and optional: capping a system corvus**

`LIBSTATS_MAX_SIMD_TIER` caps a fetched corvus at build time, but only warns
for a system one (audit S11). `corvus::limit_target(name)` can cap that one
too, at run time.

| `LIBSTATS_MAX_SIMD_TIER` | Pass to `limit_target` |
|---|---|
| `AVX2` | `"AVX2"` |
| `AVX` | `"SSE4"` |
| `SSE2` | `"SSE2"` |

- Call it before any thread uses corvus. The limit applies to the whole
  process, including other code that uses the same Highway library.
- Check the result: `false` means nothing changed, because the tier is
  unknown, not built or not supported by the CPU. On macOS x86-64 there is no
  run-time SSE2 tier.
- Do not call `hwy::SupportedTargets()` directly afterwards: it ends the
  limit.

**Rules for measuring that still hold** (the detail, by route, is in
`git show 52d02ce8:PLAN.md`, "corvus v1.3.0 — what it asks of this repo")

- corvus #120 (gathers on Kaby Lake) and #121 (short spans) are open, for
  corvus v1.4.0 and v1.5.0. #120 is now known to affect Coffee Lake too, and
  to depend on stack position as well as the link, so the same binary can read
  differently.
- corvus #97: on Zen 4 the 1.5× slow readings are the first rows a process
  times, not a kernel. Pin and warm the thread before the first row. The cause
  is still open.

**Compilers:** corvus v1.3.0 enforces the same fleet floors as this branch, so
nothing new is refused.
