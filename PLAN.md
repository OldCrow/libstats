# libstats — Plan / Status

State only: what is decided, open, or next. Release contents are in
`CHANGELOG.md`, per-version validation in `docs/VALIDATION_HISTORY.md`,
conventions and commands in `AGENTS.md`. The history this file used to
carry (shipped releases, closed milestones, the Resolved log, the
2026-08-21 defensive review, travel-era records, the corvus spike) is in
`git show f508b12:PLAN.md`.

## v2.5.1 patch release — fleet legs [DONE 2026-11-25]

**Released 2026-11-25**: PR #336 merged as `c744eb3`, signed tag
`v2.5.1` on that commit, GitHub release published. Both follow-ups
are done: pylibstats 0.8.1 pins v2.5.1 (pylibstats PR #49), and `main` was
merged into the v3.0.0 branch on 2026-12-04 (`7230ed7`).

Validated on I, K, M and Z at code `7069adc` (legs P1–P4: correctness,
`simd_verification`, quiet timing, accuracy sweep): the matrix is
`docs/VALIDATION_HISTORY.md`, "v2.5.1 — validation matrix"; evidence under
`docs/bench-evidence/2026-11-2{3,4}-*-v2.5.1/`. The leg definitions,
per-machine status lines and release-PR steps are in
`git show 121b4dd:PLAN.md`. Nothing here is the v3.0.0 work, which stays
on `dev/v3.0.0-corvus-adoption` with its own legs in that branch's
`PLAN.md`.

Not in this release: the pool wake-up and idle-burn work (held for the
v3.0.0 design), #156 (the M1 throughput regression, gated on corvus), and
every other open issue in the "Accuracy, contracts & kernel hygiene patch"
milestone.

Found by the release PR's documentation review [user, 2026-11-25]
over 28 documents, and not acted on [OPEN]:
- `scripts/test-cross-compiler.sh` requests build types (`GCCStrict` and
  the like) that `CMakeLists.txt` no longer defines.
- `tools/copy_move_stress.cpp` and `tools/CMakeLists.txt` say "19
  distributions"; there are 27.
- `dispatch_thresholds.h` and `scripts/derive_threshold_rows.py` carry
  runbook identifiers and machine letters in comments.
- `docs/NEON_LOG_DERIVATION.md`: a bound near line 94 that may be a typo
  in the mathematics, and two measured figures for scalar `std::log`
  that differ slightly (2.72 and 2.75 ns). Not changed: it is a
  provenance record.

## Status [DERIVED] — entries dated individually
**corvus v1.2.1 (released 2026-11-27) is the v3.0.0 branch's pin**
(`ba1463f` on `dev/v3.0.0-corvus-adoption`) [DECIDED, user]. What it
changes and what the bump carried: that branch's `PLAN.md`; the note
that stood here is in `git show e956ca0:PLAN.md`, Status.

**Fourth fleet machine: Ivy Bridge on Linux — baseline run 2026-11-16.**
MacBook Pro 9,1 (i7-3820QM: AVX, no AVX2, no FMA), Linux Mint 22.3, glibc
2.39, GCC 13.3 and clang 17/18. Source: corvus #101 and corvus `PLAN.md`.
Now in AGENTS.md's fleet table. The 2026-11-11 note here was a source read
from the Zen 4 box; the native run below replaces its first two inferences.
None of this blocks the corvus pin bump.

Measured on the machine [DERIVED] (2026-11-16, `main` `321bb98`, GCC 13.3
and Clang 18.1.3): `docs/VALIDATION_HISTORY.md`, "Post-v2.5.0 — Ivy
Bridge AVX baseline on Linux", and
`docs/bench-evidence/2026-11-16-ivybridge-avx-baseline/`. Its `isa=AVX`
block in `docs/ACCURACY_CHARACTERIZATION.md` is the same-machine reference
for the post-swap sweep here.

Raised by the run, the user's decision [OPEN]:
- Scalar Beta `pdf`/`logpdf` at x = NaN returns NaN with a
  compiler-dependent sign bit. Inside the contract (NaN in, NaN out);
  recorded, not filed.
- #290 reproduces at `321bb98` under both compilers and is open. (#288
  and #289 were fixed in v2.5.1; the AVX trig comment and the unused
  `kBudgetTight` warning in `9452c6d`.)

Still inferred, verify on the Linux machine [OPEN]:
- That the corvus swap reads worst here: 4-lane AVX loops hand off to
  2-lane corvus kernels (corvus dispatches its 128-bit `SSE4` target on
  this CPU; Highway has no AVX1 target) that also pay the Dekker
  `TwoProd` cost. corvus #101 measured corvus `log` 0.56×, `log1p` 0.39×,
  `expm1` 0.50× of glibc and `erf` 3.56× (GCC, one pass, indicative). No
  libstats kernel has been timed on this machine. Bench
  `dev/v3.0.0-corvus-adoption` against `main` here, quiet, and state the
  result on #156; it is a number to report, not a regression to fix,
  under corvus's accuracy contract.
- That mixing libstats' VEX AVX code with corvus's non-VEX SSE4 code
  costs nothing. Sandy/Ivy Bridge charge a state-transition penalty when
  legacy SSE runs with dirty upper YMM halves. GCC and clang emit
  `vzeroupper` at function exit by default, so a clean result is
  expected, not shown. Check the disassembly at a corvus call site or
  count `other_assists.avx_to_sse` with `perf stat`.
- That the dispatch thresholds in `performance_dispatcher.h` suit a
  4-core non-FMA part. Untested; look only if the bench reads oddly.
- The 14 timing tests and the batch speed gates on a quiet machine.

**v2.5.0 released 2026-10-16.** PR #278 (`dev/v2.4.2` → `main`, merge
commit `dda07d1`) closed milestone #10's 75 issues; signed tag `v2.5.0`
on `e24d4ab`; pylibstats 0.8.0 pins it. The release record (branch and
worktree cleanup, archive tags) is in `git show 121b4dd:PLAN.md`, Status.

v2.5.0 validation history [DONE; full text in `git show 121b4dd:PLAN.md`,
Status, and `docs/VALIDATION_HISTORY.md`, "v2.5.0 — validation matrix"].
Labels that evidence and code still cite:
- **Fix-9 round** (2026-10-13, `8d3c9c7`): the GCC 14/16 overflow-guard
  miscompile (#275; AGENTS.md "Overflow-guard rule"), circular kurtosis
  (#276), the manual-GTest link fallback (#274).
- **At `d1adc95`, per machine**: the per-machine R1, R2, R8, R3 and R9
  checklist at the fix-9 head; every machine completed it before the
  release.
- **Fixed on the branch**: the milestone and review fixes; detail in
  `CHANGELOG.md` [2.5.0] and the commit messages.

Not defects, decided [DERIVED]: discrete quantiles near p = 1 that differ
from the oracle by 3 to 5e4 counts (the contract is the smallest k whose
library CDF reaches p; #116, #170); logpdf near its zero crossing (a
relative metric on a near-zero value).

Last release: v2.5.1 (2026-11-25); v2.5.0 (2026-10-16) before it. v3.0.0 (corvus adoption) is in
progress on `dev/v3.0.0-corvus-adoption`, rebuilt on v2.5.0; that
branch's PLAN.md is authoritative for v3.0.0 state. `dev/v2.5.0-corvus`
was deleted from origin on 2026-10-26 and archived as the tag
`archive/dev-v2.5.0-corvus`.

## v2.5.0 release runbook (branch `dev/v2.4.2`) [DONE 2026-10-16]
Every step ran on every machine before the release (Status). The
procedures, the Mac-only gates, the concurrency-check design, the
per-machine notes and the corvus merge notes are in
`git show e956ca0:PLAN.md`; v3.0.0 runs its own legs (that branch's
`PLAN.md`). What stays here is what code, evidence and later sections
cite by label:

- **R1** native correctness; **R2** accuracy sweep and `isa=` block;
  **R3** quiet-machine costs and timing; **R4** Mac-only gates; **R5**
  optional capped-tier leg; **R6** release docs; **R7** release; **R8**
  dispatch-threshold captures; **R9** mechanical concurrency checks.

### R8 — dispatch-threshold captures [DONE 2026-10-15]
Outcome: all four tables re-derived by script (`580b7f7`), then settled
by per-machine table A/B: kNeon `bb9ac0b`, kAvx512 `6c149f1`/`31d3ec3`,
kAvx2 and kAvx `4c3a133`/`af7a088`; shipped in v2.5.0. It closed #144
(2026-10-26). No kSse2 table yet: the SSE2-vs-AVX rows are a v3 input.

**Decided [user, 2026-10-14], from Z's `d1adc95` assessment
(`2026-10-14T02-41-05Z` bundle, `cross_tier_assessment.txt`):**
- **kAvx512 is updated from Z's captures alone**, rows that moved for a
  code reason, with two rules: a candidate at Z's fork threshold (6144 or
  8192) is not a measured crossover — encode 8192 where the table says
  NEVER or a lower value, read as "parallel once it forks"; skip a row
  whose three runs spread more than 2× unless its max still clears the
  table value by more than one grid step. About 30 rows.
- **kAvx2 and kAvx are K's**: Z's capped AVX2/AVX captures (Zen 4 cache
  and clock) confirm the direction of a K move, never supply the value.
  The same two rules apply, with K's fork threshold [user, 2026-10-14]:
  - **Fork threshold 4096 on every K tree.** `get_min_elements_for_parallel()`
    reads the CPU's runtime features, and K's CPU has AVX2 under the AVX
    and SSE2 caps too.
  - **A candidate at 4096 or 6144 is not a measured crossover.** Encode
    4096 ("parallel once it forks") where the table says NEVER or a
    lower value, as Z's rule reads.
  - **The 2× spread rule as for Z.** Skip a row whose three runs spread
    more than 2×, unless its maximum still clears the table value by more
    than one grid step.
  - **Inputs:** K's `2026-10-13T*_sha-d1adc95` bundles, derived by script.
- **No kSse2 table in v2.5.0**: Z's 26 and K's 18 SSE2-vs-AVX rows are
  its evidence, filed as a v3 input with both bundles; delegation to kAvx
  stays.
- The 8 out-of-tier-order rows are spread-list or 256-floor artifacts:
  the clamping rule, not table entries.
- Rows are derived by script from the bundles, not by hand; per-row
  override comments stay unless the comment itself is stale; one R1 per
  machine whose table changed, after.

### R9 — mechanical concurrency checks [DONE 2026-10-16]
**R9 outcome** [DERIVED; per-machine log in `git show 121b4dd:PLAN.md`,
R9; evidence `docs/bench-evidence/2026-10-06-m1-concurrency/`,
`2026-10-07-zen4-concurrency/`, `2026-10-14-m1-concurrency/`,
`2026-10-14-kabylake-r9-tsan/`]:
- Step 2 at `6987317` caught every listed defect but InverseGamma's
  delegate; the run found F1–F8, filed as #184–#191 (Known Gaps) and
  fixed before the release (`5765d68`..`7d9cb0b`, #190/#191, `045acd9`).
- Decided [user, 2026-10-07]: a result explained by an open issue prints
  `[ known ] #N` and does not fail; each issue's fix removes its entry
  (`knownReaderIssue`, `knownProgramIssue`, `knownPairIssue`). Q1: B,
  per-element SCALAR semantics documented; one state under every
  strategy is a v3 design input (AGENTS.md, "Batch API contracts").
- Decided [user, 2026-10-07]: both `parallelForSlices` helpers fold a
  partial final slice into the previous one, so PARALLEL and
  MAXIMIZE_THROUGHPUT return VECTORIZED's bits at every size; the
  differential includes sizes 1024·k + 1 and 1024·k + simdMin − 1 above
  the fork threshold (`045acd9`).
- C7's `WorkStealingCrossWaiting` probe runs only where WORK_STEALING is
  reachable (K); #180's fix removed its known skips.

## Decided [DERIVED]
- **Freeze and the accuracy patch [user, 2026-10-26]** (replaces the
  2026-10-07 freeze policy's "until corvus is integrated" and #8's "ships
  after v3.0.0"). `main`'s code stays frozen until the adoption starts.
  The adoption has started (`dev/v3.0.0-corvus-adoption`). From then on,
  only the #8 issues the adoption needs are worked, on the adoption branch
  and inside v3.0.0. The rest close as "overtaken by corvus adoption".
  Triage of #8 against the branch (2026-10-26):
  - 22 issues touch nothing the branch changes.
  - #262 and #271 are superseded by the swap (re-measure after it).
  - 10 edit the files the branch edits: #152, #179, #214, #217–#219,
    #248, #249, #251, #272.
  - #103, #104 and #114 wait on the post-swap sweep.
  Disposition [user, 2026-10-26]:
  - The 15 coupled issues move to v3.0.0, together with two tooling
    issues, #213 and #258, as verification support for the swap. That is
    17 in total.
  - The other 20 stay on #8 as a patch after v3.0.0. Close none of them
    as overtaken, since they are real defects.
  - If the adoption runs quickly and smoothly, reassess pulling
    accuracy-first issues from #8 forward.
  - #262 and #271 close as "overtaken by corvus adoption" only when the
    post-swap sweep shows the defect gone.
- **Windows performance build is clang-cl [user, 2026-10-05]**, with
  cl.exe's `/arch:` flags (`/arch:AVX2` = AVX2 + FMA, F16C, BMI1/2,
  LZCNT, MOVBE; `/arch:AVX512` adds AVX-512 F, CD, BW, DQ, VL), so both
  compilers build the same ISA. cl.exe is the correctness build
  (standards WINDOWS-TOOLCHAIN §5); Z's R3/R8 and kAvx512 come from
  clang-cl.
- **Release numbering [user, 2026-10-04].** `dev/v2.4.2` ships as
  v2.5.0: no public API change, but consumers see different results
  (0 contract violations, new tail and edge behaviour), a different
  speed profile (slowdowns and re-derived dispatch tables, R8) and a
  new supported compiler (clang-cl, `6245e4e`). Corvus adoption
  (`dev/v2.5.0-corvus`, milestone #6) becomes v3.0.0: the installed
  package gains `find_dependency(corvus 1.0 CONFIG)`, so under
  `SameMajorVersion` a `find_package(libstats 2.x)` consumer would
  accept it and fail to configure without corvus; it also ends
  "zero external dependencies". Branch names stay. Knock-on [user,
  2026-10-04]: New Distributions (#3) becomes v3.1.0, after corvus;
  the Architecture Refactor (#4) becomes "post-v3", v3.x or v4 decided
  later. The accuracy patch (#8) may be overtaken by this release (see
  GitHub Milestones). GitHub milestones retitled 2026-10-04 [user].
- **Accuracy-for-speed budget [user, 2026-10-04].** Slowdowns of 2×, 5×
  and up to ~10× are acceptable for accuracy fixes; 50–150× is not. 10×
  is a guide, not a hard limit: weigh how hot the function is for
  consumers (a Gaussian pdf matters far more than a von Mises quantile)
  against the effort, and maximise speed at the accuracy kept, within
  reasonable effort. Over-budget rows get a performance pass or a
  theoretical case that the cost is intrinsic (Known Gaps, "Over-budget
  slowdowns"). Code on this branch may change again for speed, and R8's
  tables are re-profiled after it.
- **Vectorized log1p [user, 2026-10-04].** A `VectorOps` primitive is
  preferred to an inline composite. Corvus has one (`corvus::log1p`,
  span, correctly rounded) but corvus arrives only in v3.0.0, so v2.5.0
  derives `vector_log1p` once, generically, from each tier's
  `vector_log` (the compensated `log(u) − ((u−1)−z)/u`, `u = 1+z`), and
  v3.0.0 points it at `corvus::log1p`. `vector_expm1` likewise [user,
  2026-10-04] (Taylor below ½, `vector_exp` less 1 above). Neither
  serves log1p(x) − x: its cancellation amplifies their few ulp (1e-12
  at large α), so `detail::log1pmx_series` (atanh form) does. corvus
  exports for `expm1` and `log1pmx` are requested (corvus #45).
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
  equality. The `isCauchy()` / `isStandard()` style queries and
  `operator==` keep `DEFAULT_TOLERANCE`: they report, and no value path
  reads them.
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
- **corvus constant-argument calls [user, 2026-09-29]** (v2.5.0). Fill a
  constant span per block on the stack, inside the existing `vector_*`
  adapters, rather than requesting a corvus broadcast overload. Settle the
  block size, and `vector_beta_i`'s argument order, in the swap.
- **Project skills** live once, in `.claude/skills/`; `.agents/skills` is
  a tracked relative symlink. Edit only `.claude/skills/`. On Windows it
  needs Developer Mode plus a repository-local `core.symlinks=true`; Git
  for Windows defaults to false, and a clone records the value it found.
  Z is set (2026-10-03).
- **`origin/spike/corvus-bessel`** holds the only Tier 0 corvus Bessel
  code (`a1c71d6`). It is not merged; keep it.
- **CI and tooling [2026-11-11]** (rules and incidents: CI House Style §1,
  §6, §8).
  - Runner labels: jobs that install a versioned tool (gcc-13, gcc-14,
    clang-17, clang-tidy-17) are pinned to `ubuntu-24.04`, so image and
    tool move in one commit; everything else floats, macOS included
    (#294). What moving that pin needs: Known Gaps, "CI on ubuntu-26.04".
  - The canary runs weekly (Monday, 03:25–03:40 UTC across the four
    workflows; `docs.yml` gained a schedule). A `canary-report` job opens
    a "Canary failed" issue, or comments on the open one (#295).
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
Last reconciled against live GitHub state: 2026-12-04 (counts below; no
open issue without a milestone; no open PRs).
- GitHub is the source for issues and milestones. The itemized lists
  live in one place, the v3.0.0 branch's `PLAN.md` ("State of the v3.0.0
  issues", "GitHub Milestones"), because that is where issues are filed,
  moved and closed until v3.0.0 ships; two itemized copies drifted apart
  within six weeks. This file carries the release order and the counts.
- Re-check the counts when a task reads the backlog or changes it.

## GitHub Milestones [DERIVED]
Closed: #1 v2.2.0 (5), #5 v2.3.0 (5), #7 v2.3.1 (13), #2 v2.4.0 (6), #9
v2.4.1 (3), #10 v2.5.0 (75, released 2026-10-16). Milestone numbers do
not sort in version order (two title renumberings, 2026-07-21 and
2026-08-16).

Release order [user, 2026-10-04]: v3.0.0 corvus (#6) → the accuracy
patch (#8) as v3.0.1 (re-scoped 2026-10-26; Decided) → v3.1.0 New
Distributions (#3) → Architecture Refactor (#4, post-v3).

Open, 2026-12-04:
- **#6 v3.0.0 — corvus adoption**: 33 open, 3 closed.
- **#8 Accuracy, contracts & kernel hygiene patch**: 33 open, 10 closed.
- **#3 v3.1.0 — New Distributions (Extended)**: 8 open.
- **#4 Post-v3 — Architecture Refactor**: 8 open.

The 2026-10-26 itemization, with the reasons for the 17 issues moved
from #8 to #6, is in `git show e956ca0:PLAN.md`, "GitHub Milestones".
The analysis of the v2.5.0 threshold captures that stood below it
("Trends from the v2.5.0 captures") is in the same commit; its
conclusions for v3 are the v3.0.0 branch's "Design inputs from the
threshold captures".

## Known Gaps [OPEN]
- **Audit against the fleet performance-measurement standard** [OPEN,
  2026-12-04]: [PERFORMANCE-MEASUREMENT.md](https://github.com/OldCrow/standards/blob/main/PERFORMANCE-MEASUREMENT.md)
  binds corvus only. Scheduled as a step of the v3.0.0 release path
  (`dev/v3.0.0-corvus-adoption`, `PLAN.md`, "After the legs", step 4),
  not due for v2.5.x. Until it is done the standard does not bind this
  repo.
- **CI on ubuntu-26.04** [OPEN, 2026-11-11]: the jobs that install versioned
  tools are pinned to `ubuntu-24.04` (#294, CI House Style §1). Moving that
  pin needs two things first, both seen on #293's runs:
  - Coverage: lcov 2.4 fails with `inconsistent` ("mismatched end line" in
    `tests/test_discrete_quantile_bounds.cpp:57`) under `gcov-13`. The
    `path` error from orphan CMakeTmp `.gcda` files is already fixed.
  - TSan: the exception-release false positive in
    `test_parallel_exception_propagation` is suppressed on two frames in
    `tests/tsan.supp`, because the freeing stack differs between
    libstdc++ 14 and 15. It depends on timing (it fired on main in CI run
    419 on ubuntu-24.04, after many clean runs), so a pass proves little;
    re-read the report's frames if it fires again after an image move.
- **R9 findings on M** [DERIVED, 2026-10-06]: F1–F8, filed as #184–#191,
  all fixed before v2.5.0 (R9 outcome; detail in
  `docs/bench-evidence/2026-10-06-m1-concurrency/summary.txt`). Q1
  (decided B, 2026-10-07): FORCE_SCALAR batches lock per element and can
  mix states; one state under every strategy deferred to v3.
- **Lock and parallel-path audit** [DERIVED, 2026-10-06]: fixed at
  `ee11e62` (detail in its message); filed, not fixed for v2.5.0 [user]:
  #178–#183 (#178, #181, #182 still open in #8). The 48 PARALLEL lambdas'
  own `should_use_parallel` gates are now dead (the dispatcher routes
  below a higher threshold); left in place.
- **Over-budget slowdowns** (budget: Decided, "Accuracy-for-speed
  budget"). Resolved 2026-10-04 (`717564f`, `96b157f`, `b5a47df`,
  `b1ffc16`, `97c67bf`, `9ca52db`; per-family figures in
  `git show 121b4dd:PLAN.md`, Known Gaps). Within budget, left:
  Student-t CDF/quantile at large ν (5–8×, the incomplete-beta continued
  fraction; corvus #44's research question), discrete log-pmfs (0.9–2×),
  FisherF (2–3×).
- **MSVC codegen behind clang-cl** [DERIVED, Z, 2026-10-05]. Windows
  performance numbers come from clang-cl [user, 2026-10-05; standards
  WINDOWS-TOOLCHAIN §5]; MSVC is the correctness build. The Beta and
  Gamma Stirling batches were scalar under MSVC (reason 1106, the Horner
  loop in `log1pmx_series`); `998d985` writes it out and MSVC vectorizes
  them, 2.2–3.3× faster, Beta at clang-cl's speed. Left: Gamma at large
  shapes 1.5–1.6× behind clang-cl, since MSVC does not contract FMAs
  (`/fp:contract` is a build-flag change under the freeze, and the
  FP-contraction rule in AGENTS.md); `vector_expm1`'s Taylor loop scalar
  under MSVC (reason 1100, its |x| < ½ select; every select form tried),
  which the Pareto and Weibull batch CDFs use. Evidence:
  `docs/bench-evidence/2026-10-05-zen4-msvc-vs-clangcl/`.
- **Beta pdf/logpdf at large shapes**: resolved in `97c67bf` (Stirling
  form from both shapes 20). corvus #45's span `log1pmx` would carry the
  series.
- The `exp_max` clamp sits ~30 ULP below the true overflow threshold, so
  in that one-double window the kernels return `exp(exp_max)` where
  `std::exp` is still finite. A deliberate margin; left as is.
- von Mises circular variance (#93 residual): forming the complement
  1 − A costs about 2κ × A's ULP error near the κ = 50 cut. That is close
  to intrinsic in double, and corvus does not remove it: its exports
  return doubles. Only a double-double complement export would.
- The past-INT_MAX CDF guard tolerance (2e-4) comes from `beta_i`'s
  lgamma floor. Tighten it when the v2.5.0 incomplete-beta core lands.
- The pinned clang-format is 23.1.5 (#297, 2026-11-11; it formats the
  tree identically to 20.1.8, so no reformat), and CI enforces it:
  the `precommit` job runs every hook on all files. Every hook
  can fail and none repeats another: the warn-only copyright and
  include-order checks are gone (no file carried a copyright header;
  clang-format owns include order), and `no-debug-code` now fails.
  The older drift in `fisher_f.cpp` and `beta.cpp` was cleared in
  `b5a47df`.
## Cross-Repo Dependencies [OPEN]
- **pylibstats** pins this repo by a `find_package` floor and a
  FetchContent `GIT_TAG` in `pylibstats/CMakeLists.txt`, which is the
  only source of the version; its pin-currency canary fails when it falls
  behind. Before a release or an API break, check that pin and coordinate
  the bump. It is at v2.5.1 (pylibstats 0.8.1, PR #49); v3.0.0 (corvus) needs a
  major-version floor change.
- **corvus issues from v2.5.0** [2026-10-04]: #44 (promote the von Mises
  quadrature machinery; fixed-cost incomplete gamma/beta as research),
  #45 (span `expm1`, `log1pmx`). No milestone. The corvus branch's von
  Mises Bessel changes are superseded by `96b157f` (note on that branch).
- **corvus dependency cost to the wheels** [priced 2026-09-17; full
  record: `git show f508b12:PLAN.md`, Cross-Repo]. Open, for the v2.5.0
  swap PR:
  - libstats find-or-fetches a pinned corvus (v1.2.1 on the v3.0.0 branch);
  - install is supported only with a system corvus;
  - corvus stays out of installed headers (move the `bessel.h`
    wrappers into a TU);
  - `find_dependency(corvus)`;
  - THIRD_PARTY_NOTICES (corvus MIT, Highway Apache-2.0);
  - a corvus pin canary.

  For pylibstats v0.8.0 (pylibstats #20): the Windows wheel (raise the
  timeout and accept corvus's AVX2 cap, or clang-cl), NOTICE and
  Apache-2.0 text in the wheel, and pylibstats' missing LICENSE file. For
  the corvus pin bump: Linux aarch64 (GCC) NEON is unvalidated. That bump
  targets corvus v1.2.0, the throughput release; corvus v1.1.0 ships
  correctness fixes only [corvus, user, 2026-10-20; #156 retargeted].
- **libhmm** shares rules and reference kernels: libhmm#103 (`errorf_inv`
  saturation class), libhmm#108 (Codecov port after #152).
