# libstats — Plan / Status

State only: what is decided, open, or next. Release contents are in
`CHANGELOG.md`, per-version validation in `docs/VALIDATION_HISTORY.md`,
conventions and commands in `AGENTS.md`. The history this file used to
carry (shipped releases, closed milestones, the Resolved log, the
2026-08-21 defensive review, travel-era records, the corvus spike) is in
`git show f508b12:PLAN.md`.

## v2.5.1 patch release — fleet legs [DONE 2026-11-25]

**Released 2026-11-25**: PR #336 merged as `c744eb3`, signed tag
`v2.5.1` on that commit, GitHub release published. What is left is step
6 below (`main` into the v3.0.0 branch) and the pylibstats pin [user].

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
- `AGENTS.md`'s maintainer note asks for about 150 lines; the file has
  about 350.

Remaining release step:

6. Merge `main` into `dev/v3.0.0-corvus-adoption`. Then the pylibstats pin
   (Cross-Repo Dependencies below) is the user's call.

## Status [DERIVED] — 2026-11-02
**corvus v1.2.1 released 2026-11-27 — bump owed [OPEN].** Signed tag
`v1.2.1` on corvus `77bd92b`; release notes on corvus's GitHub release.
v3.0.0 pins v1.2.1 [DECIDED, user], not v1.2.0 (released 2026-11-02),
so the next libstats session moves `dev/v3.0.0-corvus-adoption`'s corvus
pin to `v1.2.1` (standards workplan task 2). What v1.2.1 adds to v1.2.0
[source: corvus `PLAN.md` and its release notes; nothing measured here]:
- **No result changes, no bound moves, no API change.** A sweep with no
  row moved against the v1.2.0 pin is the per-tier proof.
- **One value through a span is cheaper.** In v1.2.0 a one-value call
  waited for the call before it. On Zen 4 under Windows corvus reads
  `erfinv` 64.7 -> 29.3 ns, `erf` 32.9 -> 15.7, `exp` 35.8 -> 14.4 per
  call, and `erfcinv` 132.0 -> 29.4. Off Windows the gain is small: Kaby
  Lake AVX2 0.84x to 1.01x, Ivy Bridge SSE4 0.89x to 0.98x, the M1 4 to
  10% less per call.
- **For #156:** the scalar Gaussian and LogNormal quantiles are one
  `erfcinv` call each (72 -> 106 ns on Z at adoption). What v1.2.1 does
  to them is not measured in libstats; measure it after the bump.
- **Known in corvus, left for its v1.3.0:** short spans above the lane
  count (corvus #121), and on Kaby Lake a table kernel's one-value cost
  can differ by 10 to 30 ns between two links of the same code (corvus
  #120), which matters when comparing two libstats builds there.

What the bump from the current pin carries besides, from v1.2.0:
- **Wrapper change:** since corvus v1.1.0, `gamma_p`, `gamma_q`, `beta_p`,
  `beta_q` and their four inverses have scalar overloads, so each name is
  an overload set and the deducing `corvus_scalar` wrapper no longer
  compiles. Call the scalar overloads directly.
- **New exports:** span `expm1` and `log1pmx` (corvus #45, from this
  repo's v2.5.0 work), both correctly rounded.
- **Throughput:** corvus #42 lever 1 (beta and its inverses up to 1.9×
  faster) and #31 (lgamma table band, single reflection log).
- **Gates, libstats' decision (#156):** #42's NEON targets (`gamma_p` ≤ 40,
  `beta_p` ≤ 30 ns/el) are out of reach under corvus's accuracy contract;
  the M1 reads 272 and 823 ns/el. The log speedup gate needs exempting or
  re-baselining: corvus `log` runs 0.44–0.66× of Apple's libm (1.5× UCRT).
- **Same release in libhmm** (fleet coherence rule, libhmm #106).
- **On the swap:** #107 and #108 close, citing corvus #32.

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
- `src/simd_avx.cpp`'s cos/sin comment still reads "UNPROVEN LEG pending
  the ULP gate" and expects about 1.5 ULP. The gate reads 1 ULP here. Retiring the comment is a `src/` edit, so it waits
  for the freeze to lift.
- Clang without an FMA tier warns that `kBudgetTight` is unused
  (`tests/test_trig_ulp_gates.cpp:151`; `kBudgetLoose` beside it already
  carries `[[maybe_unused]]`). Not filed.
- Scalar Beta `pdf`/`logpdf` at x = NaN returns NaN with a
  compiler-dependent sign bit. Inside the contract (NaN in, NaN out);
  recorded, not filed.
- #288, #289 and #290 all reproduce at `321bb98` under both compilers.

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

Last release: v2.5.0 (2026-10-16); v2.4.1 (2026-09-19) before it. v3.0.0 (corvus adoption) is in
progress on `dev/v3.0.0-corvus-adoption`, rebuilt on v2.5.0; that
branch's PLAN.md is authoritative for v3.0.0 state. `dev/v2.5.0-corvus`
was deleted from origin on 2026-10-26 and archived as the tag
`archive/dev-v2.5.0-corvus`.

## v2.5.0 release runbook (branch `dev/v2.4.2`) [DONE 2026-10-16]
Historical record of the v2.5.0 cycle; every step ran on every machine
before the release (Status). Kept for its procedures, which the next
release reuses, and because code and evidence cite R8 and R9. The
per-machine status lines, the branch rules and the cold start are in
`git show 121b4dd:PLAN.md`.

Machines: **Z** = Zen 4 (Windows 11, MSVC, AVX-512), **K** = Kaby Lake
(macOS Ventura, AppleClang, AVX2), **M** = Mac Mini M1 (macOS 27,
AppleClang, NEON).

Process notes from K's runs [2026-10-11/12]: K's sandbox broke after an
OOM restart (intern.c assertion), so builds run unsandboxed; cap agents'
compile jobs at 6 total; agents must never write outside their worktree
(one appended a test to main) and never pkill by pattern (one killed
others' builds).

### R1 — native correctness (K, M)
1. `rm -rf build-release`, then `cmake --preset release -G Ninja`, then
   `cmake --build build-release`. Expect a warning-clean build. This is
   the first clang build of the v2.4.2 code: watch `[[maybe_unused]]`,
   the double-double helpers under FP contraction, and
   `lgamma1p_small`'s table.
2. `./build-release/tools/system_inspector --quick`: AVX2+FMA on K,
   NEON on M.
3. `ctest --test-dir build-release -LE "timing|benchmark" -j8`: expect
   89/89. The target `run_tests_correctness` runs a 79-test subset.

### R2 — accuracy sweep and block (K, M)
1. The tree must be clean, at a pushed commit, and built in R1. The sweep
   stamps `git rev-parse` at run time, so the banner then names the code
   it measured.
2. `cmake --build build-release --target accuracy_sweep`, then
   `./build-release/tools/accuracy_sweep sweep.csv`. Write the CSV
   outside the repo.
3. `python3 tools/accuracy_vs_mpmath.py sweep.csv`, using the Python that
   ran the 2026-09-28 regenerations. If `import mpmath` fails, ask the
   user before installing anything. Only a full sweep rewrites the doc,
   and only its own `isa=` block (AVX2 on K, NEON on M); check with
   `git diff` that nothing outside that block changed.
4. Expected: 0 contract violations (v2.4.1: 32 on each). Large rows that
   are known or decided:
   - the Beta quantile, max_rel ~1e259 at p = 0.001 (#137, v2.5.0);
   - logpdf rows with max_rel ≫ 1 but max_abs ≲ 1e-14 (Laplace,
     Exponential, Logistic, Gumbel, Beta near a zero crossing);
   - discrete quantiles near p = 1 (Geometric, NegativeBinomial,
     Poisson, Binomial);
   - quantile rows with a huge max_abs and a small max_rel.

   Anything else — a contract violation, or a row far worse than the
   same row in the AVX-512 block — is a stop-and-report.
5. Commit (user's approval) as `docs(accuracy): regenerate <ISA> block
   at <sha> — 32 → N`, then push.

### R4 — Mac-only gates (done on K, 2026-10-03; M skips R4)
Done: #162 (POST_BUILD `codesign` on reconfigure) reproduced and fixed in
`8018c5d`; #167's gate `SupportBoundary.CountsBeyondIntRange` shown to
fail first under UBSan (`d8d3388` aborts at `poisson.cpp:1240`, head
clean). The step-by-step UBSan fail-first recipe is in
`git show 121b4dd:PLAN.md`.

### R3 — quiet-machine costs and timing (Z, K, M; last on each)
1. A `v2.4.1` build to compare against.
   - K, M: `git worktree add ../libstats-v2.4.1 v2.4.1` (detached), then
     in it `cmake --preset release -G Ninja -DLIBSTATS_BUILD_TESTS=OFF
     -DLIBSTATS_BUILD_TOOLS=OFF` and `cmake --build build-release
     --target libstats_static`.
   - Z: `../libstats-v2.4.1/build-v242cmp` exists.
2. Build `tools/bench/v242_cost_bench.cpp` against each tree. The
   commands are in its header: clang++ on K and M, cl from vcvars64 on Z.
3. Quiet: `./bench_v241 > v241.csv`, then `./bench_v242 > v242.csv`, back
   to back (about 2 min each on Z). On Z, set
   `LIBSTATS_BENCH_WARMUP_SECONDS=20` first. Then
   `python3 tools/bench/v242_compare.py v241.csv v242.csv > compare.txt`.
4. Quiet: `ctest --test-dir build-release -j1 -L timing` (Z:
   `ctest --test-dir build -C Release -j1 -L timing`). On K and M this is
   the first native run of the steady-state speedup gates from #169 (in
   `d8d3388`), unverified there so far.
5. Keep the two CSVs and `compare.txt` for R6 under
   `docs/bench-evidence/<date>-<machine>-v242-cost/`; commit with the
   user's approval.
6. Report section 3 of `compare.txt` (AUTO-vs-best gaps marked NEW). The
   gaps feed R8; do not re-derive thresholds here. INDICATIVE
   smoke run on a busy Z: von Mises quantile 140–320× slower (3–6 µs
   Newton on the quadrature CDF, was a grid); forced VECTORIZED 8–13×
   slower for Gamma α ≥ 20 and Student-t ν ≥ 1e3 (scalar fall-backs); 22
   NEW gaps, all favouring PARALLEL at n = 1e4–1e5.

### R5 — optional capped-tier leg (Z)
v2.4.0 precedent: a `LIBSTATS_MAX_SIMD_TIER` build, correctness and
sweep. R8 builds the same capped trees on Z; run R5's correctness and
sweep on them before their profiles if wanted.

### R8 — dispatch-threshold captures (Z, M) [DONE 2026-10-15]
Outcome: all four tables re-derived by script (`580b7f7`), then settled
by per-machine table A/B: kNeon `bb9ac0b`, kAvx512 `6c149f1`/`31d3ec3`,
kAvx2 and kAvx `4c3a133`/`af7a088`; shipped in v2.5.0. It closed #144
(2026-10-26). No kSse2 table yet: the SSE2-vs-AVX rows are a v3 input.

Decided [user, 2026-10-03/04]: capture `strategy_profile` for every tier
natively, compare across machines, and only then update
`dispatch_thresholds.h`. No table edits yet. Z: AVX-512, AVX2, AVX,
SSE2. M: NEON. K captured at `d9384f8`. Timing: the speed work landed
2026-10-04 and moved many rows beyond von Mises and Gamma (Student-t
and Beta densities now SIMD at every shape; the Exponential, Rayleigh,
Weibull and Pareto CDFs on `vector_expm1`; the discrete log-pmfs and
every incomplete gamma/beta through the new `log1pmx`; the von Mises
CDF now compute-bound, scalar per element). Capture once, at the final
head, on every machine; K's `d9384f8` bundles are the before-picture.

Why [DERIVED, K bundles `2026-10-04T*`]: the v2.4.2 accuracy fixes
shrank the VECTORIZED advantage over SCALAR, so PARALLEL now wins sooner
on these rows. On AVX2 the V/S time ratio went from 0.07–0.12 to
0.24–0.43 for Student-t pdf/logpdf, Cauchy (which delegates to
StudentT(1)) and the Exponential/Pareto/Weibull/Rayleigh CDFs, and from
0.25 to 0.79 for the von Mises CDF. 12 of 81 kAvx2 crossovers moved since
2026-09-04 (also FisherF ×3 and Poisson logpdf), and 7 of 81 kAvx. A
mechanical re-derive would change 35 kAvx2 rows, but 23 of those measure
the same as in September: they are deliberate overrides with per-row
comments, so keep them unless the comments show them stale. SSE2 differs
from AVX on 18 rows, nearly all crossing sooner, which argues against
`sse2_parallel_threshold()` delegating to kAvx. Noise to handle when
deriving: 12–19 rows per tier spread more than 2× across three runs, and
crossovers at n = 64 are thin-margin resolution artifacts (the bundle
README's clamping rule).

Procedure (each tier):
1. Build Release with tests off; for a capped tier add
   `-DLIBSTATS_MAX_SIMD_TIER=<AVX2|AVX|SSE2>`. Z: one build directory per
   tier beside `build/`, `stats.dll` copied beside the tools. Confirm the
   tier from the configure line ("capped at <tier> ... disabled: ...")
   and `system_inspector --quick`, and record both.
2. Three quiet `strategy_profile --large -o strategy_profile_run<i>.csv`
   runs. Start each only once the machine is quiet (K: 1-min load < 2.0)
   and log the start load. A run takes ~27 min on K. Z: `strategy_profile`
   has no warm-up option, so precede each run with ~20 s of load (a
   discarded short pass) to get past the boost drop (VALIDATION_HISTORY,
   "Zen 4 frequency scaling"), and record that.
3. Bundle as K's `2026-10-04T*` bundles do:
   `data/profiles/dispatcher/<UTC run-1 start>_<platform>_dev-v2.4.2_sha-<sha>/`
   with `metadata.json`, `manifest.txt` (capture notes), the three CSVs,
   `analyze_crossovers.py` (copy from a K bundle; paths are relative),
   `sustained_crossovers.txt` and `logs/*.txt` (`.gitignore` drops
   `*.log`).
4. Compare with `cross_tier_assessment.py` from K's AVX2 bundle: copy
   it, point `NEWD` at your bundles, and for AVX-512 compare against
   kAvx512. Report rows moved against the table and against K's same
   tier, and stop there; commit the bundles with the user's approval.

After Z and M [user's decision]: update only the rows v2.4.2 moved in
each table, decide on a kSse2 table of its own, then R1 again on every
machine whose table changed. Inputs: "Trends from the v2.5.0 captures".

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

The 2026-10-06/07 capture rounds, superseded by the parallel-path fixes
(#175, #176 at `73ecbfe`; the audit at `ee11e62`; #191) and the
`d1adc95` captures above, are in `git show 121b4dd:PLAN.md`, R8.

**Table A/B on K and Z** [M, 2026-10-14; the rows landed in `580b7f7`
(all four tables, derived from each machine's own bundle) and `bb9ac0b`
(eight kNeon rows from M's A/B); the header to test is the current head]. Verify your table the way M
verified kNeon, then one R1:
1. Two trees: the header before the rows, `10a7ff7` (`git worktree add
   --detach ../libstats-oldtable 10a7ff7`), and the current head
   (`bb9ac0b` or later). Build
   Release in both with tests and tools off (`cmake --preset release -G
   Ninja -DLIBSTATS_BUILD_TESTS=OFF -DLIBSTATS_BUILD_TOOLS=OFF`, target
   `libstats_static`). Z: clang-cl, one pair per tier
   (`-DLIBSTATS_MAX_SIMD_TIER=` AVX2, AVX, SSE2 for the capped tiers).
2. Build `tools/bench/table_ab_bench.cpp` from the head tree against each
   (the build line is in its header comment; Z: cl or clang-cl). Run
   old, new, old, new back to back under the same load; Z opts each
   process out of power throttling and warms up first (Rules).
3. `docs/bench-evidence/2026-10-14-m1-threshold-rows/table_ab_analyze.py`
   expects `tab_old_{1,2}.csv` and `tab_new_{1,2}.csv` in its `R`
   directory (edit the path or copy the files). Read: the forced-strategy
   noise floor first; then "REGRESSIONS" (new AUTO slower than old by
   more than 1.25×, where the forced strategies did not slow by the same
   factor), then "remaining gaps" (AUTO more than 1.25× behind its best
   forced strategy, same under both tables = a row the rules kept).
4. Decide per row as M did: a regression caused by the table goes in
   `KEEP_ROW` in `scripts/derive_threshold_rows.py` with the evidence;
   an override the bench shows wrong under both tables goes in
   `DROP_OVERRIDE`; rerun the script (`--out <dir>`), copy
   `dispatch_thresholds.h.proposed` over the header, clang-format, rebuild,
   rerun the bench pair. Keyed by table, so K's and Z's rows live beside
   M's in the same file.
5. R1 (Release, 0 warnings, correctness 132/132) and the gates. Evidence
   under `docs/bench-evidence/2026-10-14-<machine>-threshold-rows/`;
   commit the header, the script and the evidence with the user.
M's A/B on kNeon: `2026-10-14-m1-threshold-rows/AB_RESULTS.md`.

### R9 — mechanical concurrency checks (M writes; M, K, Z run) [DONE 2026-10-16]
Goal [user, 2026-10-06]: catch mechanically, before the v3 refactor
redesigns locking, the defect classes that so far only code review has
found, so later fixes stop triggering unplanned bugfix rounds. Review
finds instances of the classes it looks for; it cannot show absence.
Three 2026-10-06 rounds still found TOCTOUs and lock errors (Known
Gaps); CI has no TSan leg. R9 succeeds when every class below has a
detector shown to fire, or is recorded as a v3 input with no detector.

**Classes and detectors** [DERIVED from `ee11e62`'s message and
#178–#183; the M/K/Z split: "Per-machine"]:

| Class | Instances so far | Detector | Where it can fire |
|---|---|---|---|
| C1 unlocked shared read/write | Uniform copy-assign; pool construction; #183 | TSan | M, K |
| C2 check-then-act across a lock release | Uniform/Discrete bound setters; 5 delegate setters | stress invariant oracle, aligned rounds | M, K, Z |
| C3 recursive or double lock | Poisson `getMedian`; `d == d` | stress watchdog (deadlock) | M (deadlocked at `6987317`), Z; K untested; `d == d` none |
| C4 one call mixing two parameter states | Binomial, NegBinomial, von Mises batches; Beta boundary; #182 | stress one-state oracle | M, K, Z |
| C5 strategy runs the wrong kernel | PARALLEL below the fork threshold | strategy differential (step 1c) | M, K, Z |
| C6 parallel helper semantics | `parallelTransform` repeated chunks; #181 | call-count gates; #181 needs fault injection | gates all; #181 none |
| C7 work-stealing cross-waiting | #180 | `WorkStealingCrossWaiting`: a WORK_STEALING batch beside a blocked pool task | K only after #190; fires on K (12 rows, 28 ops; known #180) |

No detector, so v3 inputs unless one is found: `d == d` (undefined, no
platform shows it), recursive shared locks off Windows, #181's
submit-failure path.

**Per-machine** [user, 2026-10-06: decided, with the strategy
differential (step 1c) kept]. One test source, not three: the defect
classes belong to the code, and machines differ only in which classes
can show. The test prints what it reached
(strategy per batch reader, core counts, lock backend) so coverage is
read off the log, not assumed:
- **M** (M1, 4P+4E, no SMT): the only weakly ordered CPU, so missing
  acquire/release on atomics can show only here; TSan. Until #190's fix
  `SystemCapabilities` read physical = logical / 2, so M took
  WORK_STEALING; with it, MAXIMIZE_THROUGHPUT and AUTO resolve to
  PARALLEL on M, and no public API reaches WORK_STEALING there. The
  recursive shared lock deadlocked here too (C3).
- **K** (Kaby Lake 4C/8T, SMT): the only WORK_STEALING machine after
  #190, so K verifies every WORK_STEALING lambda (#191's rewiring
  included) and runs TSan on them. Runs after K's R8 quiet runs.
- **Z** (Zen 4 6C/12T, Windows): SRWLOCK; Windows resolves
  MAXIMIZE_THROUGHPUT to PARALLEL, so no WORK_STEALING. No TSan (MSVC and
  clang-cl do not support it on Windows). Run the stress test under both
  MSVC and clang-cl. Runs after Z's R8 overnight.
- No machine has Linux; a Linux TSan CI leg is the only check that would
  stay in place (user's decision, CI-HOUSE-STYLE runner budget).

Run every Mac binary outside the Claude Code sandbox (Rules).

1. **Write `tests/test_concurrency_stress.cpp`** (on M), a correctness
   test (no `timing` label, so CI runs it). Default run under ~60 s;
   `LIBSTATS_STRESS_SCALE` (rounds multiplier, default 1) lets the TSan
   runs shrink it and machine runs grow it. Self-contained: copy
   `runWithWatchdog` and `racedRounds` from
   `tests/test_concurrency_gates.cpp`, which does not exist before
   `ee11e62`. Table-driven, one row per distribution (all 27):
   a. **States.** Two valid parameter states A and B, distinct at every
      probe. A writer flips between them through `setParameters` (one
      lock, so A and B are the only states); a second variant flips
      each single-parameter setter, ordered so every intermediate is
      valid, and adds the intermediates to the allowed set.
   b. **Readers.** Scalar pdf, logpdf, CDF at fixed probes;
      `getQuantile`; `getMean`, `getVariance`, `getSkewness`,
      `getKurtosis`, `getMedian`, `getMode`, `getEntropy` (all 27 have
      them); batch pdf/logpdf/CDF under `FORCE_SCALAR`,
      `FORCE_VECTORIZED`, `FORCE_PARALLEL`, `MAXIMIZE_THROUGHPUT` and
      AUTO, at a size above `arch::get_min_elements_for_parallel()`;
      `sample` with a fresh fixed-seed generator per call; copy
      construction, copy assignment, move; `operator==` against fixed
      A and B. Separately, `fit` and stream `operator>>` as writers
      racing the readers: each produces a state C, computed from a fixed
      instance fitted to the same data or reading the same stream, and C
      joins the allowed set.
   c. **Strategy differential** (C5, no race): for each distribution and
      batch operation, every strategy against `FORCE_VECTORIZED` at
      sizes straddling the fork threshold and the SIMD minimum. Open:
      whether sliced PARALLEL is bit-identical to VECTORIZED above the
      threshold (slice edges move SIMD tails); establish it on M first,
      then gate bitwise or record the tolerance.
   d. **Oracle.** Every racing result equals an allowed state's value
      bit for bit, computed from fixed instances by the same call; every
      batch comes entirely from one state.
   e. **Driving.** Both free-running loops and aligned rounds
      (`racedRounds`): loops missed every one-shot race the aligned
      rounds caught (`ee11e62`'s message). Every reader under a
      watchdog, so a deadlock fails instead of hanging.
   f. **Reach.** Print which strategy each batch reader resolved to,
      `logical_cores`/`physical_cores`, and the scale.
2. **Show it fires before trusting it.** Build it in a detached
   worktree at `6987317` (before #175, #176 and the audit fixes),
   registered in that tree's `tests/CMakeLists.txt`. It must fail on the
   Binomial, NegativeBinomial and von Mises batches, the Beta boundary
   batch, the Uniform and Discrete bound setters, and the Bernoulli,
   Geometric, ChiSquared, Erlang and InverseGamma delegates on every
   machine; on Poisson's `getMedian` (deadlock) on Z. `getMedian` not
   deadlocking on M or K is the lock backend, not a harness gap; record
   it either way. Any other miss means the harness needs work. Record
   per machine which it catches; `test_concurrency_gates.cpp`'s header
   says what each defect looked like.
3. **At `ee11e62`, expect it to fail on #182 (FisherF `sample`) and
   nothing else.** #182 is a defect open at the freeze head, so catching
   it there shows the harness fires on current code. Mark #182's row an
   expected failure (GTest skip naming the issue) only after it is seen
   to fail. Any other failure is a new defect: stop and report with the
   evidence (it moves the freeze head).
4. **ThreadSanitizer (M, then K).** A fresh `build-tsan` (Ninja,
   `RelWithDebInfo`, `-DLIBSTATS_BUILD_TOOLS=OFF`, `-fsanitize=thread`
   in `CMAKE_CXX_FLAGS`, `CMAKE_EXE_LINKER_FLAGS` and
   `CMAKE_SHARED_LINKER_FLAGS`, as R4's UBSan build; a fetched corvus
   and Highway take the same flags). Run with a reduced
   `LIBSTATS_STRESS_SCALE`: `test_concurrency_stress`,
   `test_concurrency_gates`, `test_snapshot_consistency`,
   `test_thread_pool`, `test_work_stealing_pool`,
   `test_parallel_execution_integration`,
   `test_parallel_exception_propagation`, then the whole correctness
   ctest (`-LE "timing|benchmark"`, `-j2`). Expect #183's unlocked reads
   in `validateParameters` (the TSan positive control at head). Every
   other report is a finding (file:line, both stacks); triage benign
   ones explicitly, never suppress silently. Fail-first for the two
   `ee11e62` fixes with no deterministic gate, at `73ecbfe`: the stress
   test (copy assignment under a writer) should report Uniform's
   copy-assignment, and `test_work_stealing_pool` the pool's
   construction.
5. **Report** to the user, per machine: what the stress test caught at
   `6987317`, its result at `ee11e62`, the TSan findings, and the class
   table updated with "shown to fire" evidence or "no detector". Commit
   the test and the evidence (`docs/bench-evidence/<date>-<machine>-concurrency/`)
   with the user's approval.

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

### R6 — release docs (after R1–R4 everywhere, R3 everywhere and R8)
Done (R6a `d1adc95`, R6b 2026-10-15/16). The docs sweep, the CI_CD_GUIDE
notes (macOS stress-test variance, the `fma-contraction` leg), the
ACCURACY_CHARACTERIZATION scoring notes (#277's exact-zero reference) and
the per-band speed/accuracy table all landed: `docs/CI_CD_GUIDE.md`,
`docs/ACCURACY_CHARACTERIZATION.md` ("Reading the tables"),
`docs/VALIDATION_HISTORY.md` (v2.5.0 costs by band; x-region timing is a
v3 input there). Full text in `git show 121b4dd:PLAN.md`, R6.

### R7 — release
Done 2026-10-16: PR #278, signed tag `v2.5.0`, milestone #10 closed
(Status).

Corvus merge note [DERIVED]: `math_utils.{h,cpp}`, `student_t.cpp`,
`gamma.cpp`, `poisson.cpp`, `binomial.cpp`, `negative_binomial.cpp`,
`von_mises.cpp`, `exponential.cpp`, `weibull.cpp`, `rayleigh.cpp`,
`tests/CMakeLists.txt` and this file will conflict. Keep this branch's
fixes; corvus's definitions replace `gamma_p_inv` and the incomplete
gamma/beta where the corvus release swaps them in. `von_mises.{h,cpp}`:
take this branch's whole (`96b157f`, fixed-cost quadrature; no Bessel
series left to swap). `beta.cpp`, `simd_dispatch.cpp`, `pareto.cpp`
also changed here since this note was first written. `vector_log1p` and
`vector_expm1` point at corvus once corvus #45 lands.

Fix-9 (`8d3c9c7`) [DERIVED, 2026-10-14] also changes:
- `bessel.h`: the Tier 1 I₀ guard below 1e-8 and the log(2πx) split. If
  corvus replaces the Bessel helpers, its versions need both edges.
- `laplace.cpp` and `inverse_gamma.cpp`: operand-tested overflow guards
  (AGENTS.md, "Overflow-guard rule"). Keep the operand form in any merged
  guard.
- Deleted code: `dispatch_utils.h` (`executeWithStrategy`),
  `distribution_common.h` (the generic `validate*Parameter` helpers) and
  `distribution_meta.h` (`is_delegation_wrapper`). The corvus branch still
  defines all three, but nothing calls them there or in pylibstats,
  libhmm or corvus (checked 2026-10-14). The merge takes the deletions,
  along with the `using` lines in each `src/*.cpp`.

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
Last reconciled against live GitHub state: 2026-10-26 (milestones and
open issues below; no open issue without a milestone; no open PRs).
- GitHub is the collaborator-facing source for issues and milestones;
  this file is the agent-facing state. Keep both in sync: when creating,
  closing, retitling or moving an issue or milestone, update this section
  in the same change set.
- Re-check when the task reads the backlog or changes it, or when more
  than 7 days have passed since the date above.
- Open milestones are itemized here; closed ones are counts only.

## GitHub Milestones [DERIVED]
Closed: #1 v2.2.0 (5), #5 v2.3.0 (5), #7 v2.3.1 (13), #2 v2.4.0 (6), #9
v2.4.1 (3), #10 v2.5.0 (75, released 2026-10-16). Milestone numbers do
not sort in version order (two title renumberings, 2026-07-21 and
2026-08-16).

Release order [user, 2026-10-04]: v3.0.0 corvus (#6) → v3.1.0 New
Distributions (#3) → Architecture Refactor (#4, post-v3). The accuracy
patch (#8) ships after v3.0.0 (re-scoped 2026-10-26; Decided). Retitled 2026-10-04 [user], each
description carrying a dated renumbering note: #10 "v2.5.0 — Correctness
& accuracy", #6 "v3.0.0 — corvus adoption", #3 "v3.1.0 — New
Distributions (Extended)", #4 "Post-v3 — Architecture Refactor"; #8 note
only.

- **#6 v3.0.0 — corvus adoption** (open, 18): #47, #52, #107, #108, #110,
  #113, #126, #136, #138, #141, #156, #220, #221, #247, #252, #266, #267,
  #270. Full swap [user, 2026-09-17]: every `detail::` special function
  corvus covers. #126 and #141 are absorbed, measured against corvus
  v1.0.0. #137 and #173 closed with v2.5.0; #267 is #173's residual.
  #156 gates the release on corvus v1.2.0 throughput. Added since
  2026-10-06: #220 public-contracts design and #221 (retire the
  NR-shaped beta continued fraction and per-tier coefficient copies),
  both from the 2026-10-07 architecture review; #247, #270 (beta), #252
  (von Mises entropy via Bessel), #266 (prefactor and density forms below
  shape 20). Corvus is pinned at v1.0.1. State and design: that branch's
  PLAN.md.
  Moved from #8 on 2026-10-26 [user; Decided, "Freeze and the accuracy
  patch"], 17 issues, each with a reason comment:
  - Same files as the branch: #152, #179, #214, #217, #218, #219, #248,
    #249, #251, #272.
  - Superseded by the swap: #262 and #271. Re-measure them, then close
    as overtaken.
  - Post-swap sweep: #103 (enforced in v2.5.0; re-run its guards), #104
    (v2.5.0's #159 and #160; confirm), #114 (one pass after the swap).
  - Verification support: #213 (off-grid and adversarial sweep), #258
    (per-row budgets, and a row diff against v2.5.0).
  Open now: 35.
- **#8 Accuracy, contracts & kernel hygiene patch** (open, 20; 8 closed):
  a patch after v3.0.0, independent of the adoption. Closed since
  2026-10-06: #180 and #183 (with v2.5.0), #257 and #265 (2026-10-12),
  #144 (2026-10-26; R8 corrected its kAvx512 cell for v2.5.0). #146 and
  #111 closed 2026-10-05.
  - Accuracy: #215, #243, #244, #245, #246, #250, #263, #273, #277.
    #245 may already be fixed (`cd9a2ab`); check it before working it.
    #244's "exact path" premise looks wrong (a Stirling path above
    λ = 20).
  - Oracle and test tooling: #259, #260, #261.
  - Concurrency: #181, #182.
  - API defects and docs: #253 (document), #268, #269.
  - Speed: #178 (InverseGamma's serial passes).
  - Parallel layer, from the 2026-10-26 fleet-structure survey: #283
    (Gaussian `fit()` partition follows the platform grain, so bits
    differ across machines); #284 (deprecate the unused
    thread-count-dependent reduction helpers; remove at the next major).
- **#3 v3.1.0 — New Distributions (Extended)** (open, 5): #58 GEV, #59
  LogLogistic, #60 Triangular, #61 Wald, #62 Hypergeometric +
  BetaBinomial + Zipf. Settle #62's Zipf CDF design (summation or the
  Hurwitz-zeta closed form) before planning; it scopes corvus work.
- **#4 Post-v3 — Architecture Refactor** (open, 8): #40, #41, #42, #43,
  #128, #222, #282, #285. #222 (layering: GoF statistics out of L1
  `math_utils`) came from the 2026-10-07 architecture review. #282 (one slice callable per batch site behind
  one internal scheduling seam) is the first step of #43 and is wanted
  whatever the threading direction [user, 2026-10-26]. #285 (caller-supplied
  executor) is gated on a fleet executor concept. #42 is on hold: the
  direction [OPEN] under discussion moves the pools to an optional fleet
  library and deletes the `safe_*` backends.

## Trends from the v2.5.0 captures [OPEN, 2026-10-05; tested 2026-10-06]
First extracted from K's three tiers, M's NEON and Z's throttled
overnight as markers for analysis [user]; tested on 2026-10-06 against
the three freeze-code datasets (K's AVX2/AVX/SSE2 at `6f86996`, M's NEON
at `2c5230a`, Z's clang-cl AVX-512/AVX2/AVX/SSE2 at `69c7be4`), per
machine and together [DERIVED]. A difference counts only beyond that
row's own three-run spread (grid steps). Three runs in one night are a
lower bound on noise.

For v2.5.0:
- **"Table noise exceeds table precision": rejected as stated.** Run
  noise is a median 0–1 grid step; only 3–11 of 81 rows per set spread
  > 2 steps. Rows differing from their table beyond that noise: K 24
  (AVX2), 9 (AVX), 27 (SSE2); M 22; Z 41, 42, 28, 38. The tables are
  off because crossovers are per machine (below) while a table serves an
  architecture.
- **"AUTO is too reluctant": true only at costly parameters.** On the
  profile's default parameters the tables cross too early as often as
  too late (the cheapest third: early 8–11, late ~2 on most sets). R3's
  AUTO-vs-best gaps favour PARALLEL (K 23/24, M 23/23, Z 28/33), mostly
  at costly parameters (Beta 25 and 1000 shapes, Gamma α ≥ 20, Student-t
  ν ≥ 1e3, large counts: 18/24, 17/23, 19/33). Per-element cost varies
  up to 10× with the parameters, so one threshold per (distribution,
  operation) cannot serve both.
- **Two parallel-path defects** (#175, #176, v2.5.0; predate v2.5.0,
  v2.4.1 has both). (1) The PARALLEL lambdas of `binomial.cpp`,
  `negative_binomial.cpp` and `von_mises.cpp` call the scalar method per
  element, and each call takes `withCacheSnapshot`'s `shared_lock` on
  the object's one mutex: PARALLEL/VECTORIZED at 2M elements 1.5–12×
  slower, worst on the Macs (GCD) and through Bernoulli and Geometric,
  which delegate. (2) The Student-t CDF's PARALLEL lambda is a serial
  loop: exactly 1.00× on every machine. These are the NEVER rows that
  look costly; their table rows wait for the fix (R8). Fixed at
  `73ecbfe`; the audit it prompted found more, fixed at `ee11e62` or
  filed (Known Gaps, GitHub Milestones).
- **kSse2: confirmed, SSE2 crosses sooner.** K 21 sooner / 0 later, Z 15 /
  1, the rest within noise, following SSE2's cost over AVX (median 1.16×
  K, 1.65× Z). Delegating to kAvx is late on a fifth to a quarter of rows.
- **Remaining over-budget rows:** Student-t quantile at ν ≥ 1e3 (K, M
  7–9×; Z 11.6–13.3×) and the von Mises quantile (K, M 5–9×; Z 17–23×,
  Z's ratio from v2.4.1's cheap grid; in absolute terms Z is fastest).
  Ship as documented gaps, or give Student-t the von Mises treatment (a
  fixed-cost method, normal-limited at large ν; a corvus #44 kernel).

For corvus adoption (v3.0.0) and later:
- **Thresholds follow per-element cost: supported** [DERIVED,
  2026-10-06]. log(crossover) against log(VECTORIZED ns/element) has
  slope −0.5 to −1.03 (−1 predicted; M −1.03, R² 0.85; K AVX −0.97,
  0.70; weakest Z SSE2 −0.51, 0.29), and one constant per machine and
  tier (2^16.8–2^18.2 ns) puts 69% of 648 rows within noise + 1 step,
  against 75% for the hand-tuned tables. K and Z differ by cost, not by
  noise: Z crosses later on 19–27 rows and sooner on 9–11, its
  vectorized cost about half K's, and the crossover ratio follows the
  cost ratio with slope +1.1 (AVX2, AVX; SSE2 +0.36). Exceptions are the
  two defects above. Corvus replaces the
  kernels and invalidates every table, so spend little on v2.5.0 table
  precision. Evaluate a cost model (per-element costs × one per-machine
  overhead, perhaps calibrated at startup) against the tables; it ties
  into the post-v3 Architecture Refactor.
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
  2026-12-04]: [PERFORMANCE-MEASUREMENT.md](https://github.com/OldCrow/standards/blob/main/PERFORMANCE-MEASUREMENT.md)
  binds corvus only. Check libstats's benchmarks and timing tools against
  each rule, record where it stands here, then name the standard in the
  AGENTS.md reading map. Until then it does not bind this repo.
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
  the bump. It is at v2.4.1 (pylibstats 0.7.1, PR #22); v2.5.0 is owed
  after R7, and v3.0.0 (corvus) needs a major-version floor change.
- **corvus issues from v2.5.0** [2026-10-04]: #44 (promote the von Mises
  quadrature machinery; fixed-cost incomplete gamma/beta as research),
  #45 (span `expm1`, `log1pmx`). No milestone. The corvus branch's von
  Mises Bessel changes are superseded by `96b157f` (note on that branch).
- **corvus dependency cost to the wheels** [priced 2026-09-17; full
  record: `git show f508b12:PLAN.md`, Cross-Repo]. Open, for the v2.5.0
  swap PR:
  - libstats find-or-fetches corvus pinned at v1.0.1;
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
