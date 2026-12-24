# libstats — Plan / Status

State only: what is decided, open, or next. Release contents are in
`CHANGELOG.md`, per-version validation in `docs/VALIDATION_HISTORY.md`,
conventions and commands in `AGENTS.md`.

History is in git, not here. This file was pruned on 2026-11-21: the
adoption branch's rebuild and CI narrative, the session logs of 2026-11-16
to 2026-11-21, the v2.5.0 release record and its runbook are in
`git show e1a11ec:PLAN.md`. Earlier history (shipped releases, closed
milestones, the 2026-08-21 review, the corvus spike) is in
`git show f508b12:PLAN.md`. Each fixed issue carries a status comment
naming its commits.

## Way ahead to v3.0.0 [DECIDED, user, 2026-12-24]

Finish every change to results, costs or the measuring method, then freeze
`src/`, then recapture once. Where an older entry below disagrees (the hold
of 2026-12-21, "when step 7 ends, take stock"), this section wins. Findings
F1–F17 and S1–S17: `docs/PLACEMENT_SENSITIVITY_AUDIT.md` and
`docs/SIMD_THREADING_AUDIT.md`. Nothing here is started.

1. **Baseline.** Merge `main` (conflicts in `AGENTS.md` and `PLAN.md`
   only). Pin corvus v1.3.0: the steps under "corvus v1.3.0 is released",
   plus `docs/BUILD_SYSTEM_GUIDE.md`, `docs/CI_CD_GUIDE.md` (still says
   v1.2.0) and `tools/bench/README.md`. CI, and Z's sweep with no row
   moved. K, I and M prove the bump at their next sitting, by sweeping the
   commits before and after it. `corvus::limit_target` is not used in the
   library: it is process-wide and not thread-safe. Prune this file.
2. **Probes** (placement audit §4). P2 on K; P1 on every machine; P3, P4,
   P5 and P7 on Z; per-element cost across parameters (#353).
3. **Settle the dispatch design, before any capture:** #353, the fixed
   element gate (#307), what the bench charges for (F8, F11), and the
   performance-measurement audit.
4. **Library changes, in this order.**
   1. FP contraction off project-wide (changes bits). Trace the Beta SCALAR
      path at n >= 257, the one place native and portable still differ.
   2. In-file loops into dispatched kernels (F5, and F3 with it), tested
      as bit-identical against 4.1. InverseGamma's serial passes go into
      its slices here (#321, #178).
   3. SIMD tails and small batches through the vector code (S4; changes
      bits). Then the density fixes #314, #315 and #317 (change bits).
   4. As the probes justify: blocking for VECTORIZED (F2), scratch
      placement (F1, F4, F10), the slice job's cache line (F6).
   5. `LIBSTATS_PORTABLE` on by default.
   6. Gaussian `fit` (S8, #283), the S10 items and #181, the public
      parallel helpers (#284, #319), the breaking parts of #220, include
      cleanup (#343, #344).
5. **Freeze `src/`, then one sitting per machine: Z, K, I, M.** L1, L2,
   capture, A/B, and the #156 regression check. I smokes the spinner
   placement (`c06938a`) first; it has not run there. K varies the
   environment size between runs (corvus #120).
6. **Release:** apply the tables, then "After the legs", steps 5 and 6.

Decisions behind it:
- **S4, batch agreement.** Every batch call gives an element the same bits
  whatever its position, the batch's length or the strategy. Only the
  scalar methods and FORCE_SCALAR may differ, in the last bits. AUTO stops
  choosing SCALAR for small batches, so those no longer mix parameter
  states.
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

## v3.0.0 corvus adoption — where it stands [DERIVED, 2026-12-05]

Branch `dev/v3.0.0-corvus-adoption`, built on the v2.5.0 release. corvus
v1.2.1 is the special-function engine (found or fetched, pinned;
`cmake/FindOrFetchCorvus.cmake`). `main` is the v2.5.x line; **v2.5.1 was
released 2026-11-25** (tag on `c744eb3`) and is merged in here.

- **The legs are run on all four machines.** L1–L4 and L7 are done on I,
  K, M and Z (status lines below); every ISA block is regenerated with 0
  contract violations; L3 is bit-identical on NEON, AVX2 and AVX-512 and
  the `PROTOTYPE` tags are out. The last code change under `src/` is
  `05fdb41` (named one-value corvus wrappers in `math_utils`), followed
  by comment-only edits (`3a8f140`); CI was last read green on
  `66f8377`.
- **What is not settled is the threading, not the numerics**: the pool
  design ("Pool wake-up and batch spacing"; #323, #333) and, behind it,
  the threshold tables (kAvx512 and kAvx2 held, kNeon and kAvx
  provisional). **The design is decided [user, 2026-11-25]** ("Pool
  design — decided"): wake-up on submit, thresholds for sleeping
  workers, work stealing out of AUTO, #323 in the same change, nothing
  back-ported. **The prototype is built [Z, 2026-11-26]:**
  `proto/v3.0.0-pool-wake`, pushed, not merged (first built at `974704a`;
  the branch has moved on since, so read its head from git). **The
  prototype sittings are in on all four machines** (2026-11-28/29;
  "Prototype sitting — runbook" and the status lines). **Step 5 of the
  pool design is under way**: E1 is done and decided (2026-12-01), E2
  stages 0 and 1 are done, and stage 2's late join is done on all four
  and decided as the base [user, 2026-12-04]. The bounded-wait probe
  rule is built and checked on Z (2026-12-05: a yield loop; a timed
  condition-variable wait waits the 15.6 ms tick on Windows), and stage
  2's floor rules and tools are built and checked on Z (2026-12-05).
  Stage 2's floor rules are done on I (`475cddf`), K (`428dddb`) and M
  (`0ccb031`), all 2026-12-06, and Z (`57104cc`, 2026-12-07); the
  follow-ups are done on M and K (2026-12-07).
  **E2 is decided [user, 2026-12-07]** ("E2 decided" under E2's stage-2
  items: late join only on a full wake, the floor per OS and the cost
  per tier from a table, the E-cluster key on Apple silicon). **The rule is in the prototype's library
  [Z, 2026-12-07; `0b8e3a7`, proven on Z, CI green]. The native checks
  are done on K, M and I ("Native-checks runbook"; K 2026-12-07, no stop
  condition; M 2026-12-07, one stop condition as written, accepted as
  the E cluster's size [user, 2026-12-08]; I 2026-12-08, no stop
  condition). E3 is done on Z [2026-12-08, prototype `3c5702e`: no
  regression at large sizes, no contention at the library's piece
  sizes]. E4's step 0 is done on Z [2026-12-09, prototype `f579e3c`:
  the nested and concurrent tests, n = 139, and the run scripts; CI
  green]. E4 on Z is done [2026-12-09, evidence `fa023c5`] with one
  stop condition (LogNormal PDF at 10,000–15,000 after a gap, PARALLEL
  up to 1.70× slower), traced the same day: the caller held in the
  helpers' `notify_all`, and after a long gap the wake itself; a chained
  wake and a late-claim rule were tried and ruled out. The user decided
  the wake, the Windows floor (25 µs) and the long-gap condition
  [2026-12-10]; the change is built and E4 rerun on Z the same day, with
  one stop by 0.07 (LogNormal 15,000 after a 20 ms sleep) that a
  six-round repeat of the cell and a repeat of the full E4 do not
  reproduce (prototype `d7dd569`). E4 on Z is done on the repeat [user,
  2026-12-10; CI green on `4466ec9`]. **E4 on M passes** [user,
  2026-12-11; no longer provisional, since no library change followed]: its one stop (Poisson 100,000 after a 2 ms sleep,
  1.24) did not reproduce in a six-round traced repeat, and on Apple
  silicon every sleeping gap now falls under the long-gap condition
  ("E4 on M"). **E4 on
  K is done** [user, 2026-12-12]: a cell where the floor wakes one or
  two helpers now takes the long-gap condition after any gap, and K's
  LogNormal 4,096 is judged at its measured cost ("E4 on K"). **E4 on
  I is done on the repeat** [2026-12-12]: one stop on LogNormal 4,096
  (two helpers) at 1.254 on the mean, not seen in the repeat (1.23)
  ("E4 on I"). **E4 is closed, the 2 ms table kept** [user, 2026-12-12;
  "E4 across all four"]. **Gate (6) decided** [user, 2026-12-12;
  step 5's entry]. The `FreeLibrary` test on Z passes: no hang, the
  pool's DLL stays loaded ("Best-practice review of the pool", item 4;
  prototype `41afeb6`). **The merge PR is #346** (prototype into dev;
  CI green on `fca929c`, run 49046733727, every job, the `FreeLibrary`
  cases on both Windows legs). #346 merged as `9bcafd9`. **The
  WORK_STEALING removal merged as `8a20daf`** (#347: gate (6)(a) and (b),
  the `thread_pool.h` clean-up; CI green on `d0bb292`, run 49053293422).
  **Gate (6)(d), the 1.25× margin, merged as `f81f69a`** (#348). **Step
  6, the dependency floors, merged as `b16e7ad`** (#350; CI green on
  `793cee8`, run 49062914595). **Step 6 is closed** with #352 (merged as
  `6d265a1`, run 49065986060): the macOS host check moved after
  `project()` (in #350 it warned on every Mac), and the corvus floor is
  1.2.1, the pin [user, 2026-12-13]. The fleet floors are in standards
  (`76bf781`, `CMAKE-HOUSE-STYLE.md` "Compiler minimum-version guards: two
  floors", the single source) and corvus (#125, `9e8950b`; no release: the
  floors ship with corvus's next needed release, so libstats' pin stays
  v1.2.1). corvus now refuses MSVC below 19.38 (was 19.30), for its next
  release notes. K gets two unsupported-floor warnings, one per library,
  and builds. libhmm, pylibhmm, pylibstats and ewcalc have not yet adopted
  the two floors (standards lists them). **Step 7 is under way: 7a (the
  capture scripts) is done on dev. Z's sitting is done [DERIVED, Z,
  2026-12-13]: L1 at `850e05a` (clang-cl 23.1.7, 0 warnings, 143/143;
  cl.exe 143/143, libstats warning-free) and the kAvx512 spaced bundle
  `2026-12-14T00-34-17Z_…_sha-850e05a` (3 runs, every gate passed, no
  standby, cells >= 5 µs spread median 2.3%, p90 14%) and the AVX2-capped
  bundle for K's direction check `2026-12-14T03-38-09Z_…_sha-850e05a`
  (3 runs, every gate passed, no standby, spread median 0.8%, p90
  7.8%; a transient WMI error after run 3 stopped the script's metadata
  step, finished by hand, and the script now retries it). Both are
  committed (`71ea269`). K's sitting is under way [DERIVED, K,
  2026-12-14]: L1 at `b24de37` (AppleClang 15.0.0, Release, Ninja; 0
  compiler warnings, the two expected below-floor CMake warnings; AVX2 +
  FMA; 139/139, Z's 143 less the four Windows-only
  `test_pool_unload_windows_*`; GCD selected). Smoke run of the `.sh`
  passed, its first run on macOS: `caffeinated=1`, gate, warm-up, `run 1
  end exit=0` (Uniform 103 s), `top -l` names real processes,
  `metadata.json` parses, cache sizes non-zero; the real gate
  (`load:2.0 --wait-min 1`) read 2.21/2.02 and aborted with exit 2 as
  designed. K's spaced `kAvx2` bundle
  `2026-12-14T21-01-41Z_…_sha-ca031b6` (3 runs of 3,737 s, every gate
  passed below load 2.0, no run at the 500,000 ceiling; cells >= 5 µs
  spread median 3.9%, p90 11%; three one-minute bursts of biomesyncd or
  NewsToday2, `manifest.txt`). K's L2 at `ca031b6`: 26,882 rows, 0
  contract violations, only the banner and the seven `cauchy` rows move,
  to the "v2.5.1" AVX2 figures. K owes only the floor spot-check, after
  derivation. The `.sh` noise sampler now leaves out `top` itself
  (`6c71f44`, CI green: it led every sample of K's bundle at 13-14%;
  macOS checked by a smoke run on K, Linux only on synthetic `top -b`
  output, so I's smoke run reads `noise_run1.txt` for real process names
  and no `top`). I's sitting is under way [DERIVED, I, 2026-12-15]: L1
  at `3fbe1b0` (GCC 13.3.0, Release, Ninja, clean rebuild; 0 compiler
  warnings, only Highway's own CMP0111 deprecation at configure; AVX, no
  FMA; 139/139; `LIBSTATS_HAS_TBB`, so `std::execution` with TBB). Smoke
  run of the `.sh` passed, its first run on a real Linux build:
  `governor=schedutil`, `/proc/stat` gate `cpu=6.1,7.7`, warm-up, `run 1
  end exit=0` (Uniform 103 s), `noise_run1.txt` names real processes
  (`claude-desktop`, `cinnamon`) with no `top` or profiler, `metadata.json`
  parses, cache sizes non-zero; the real gate (`load:0.30 --wait-min 1`)
  read 2.12/1.79 then 1.23/1.04 and aborted with exit 2 as designed.
  I's spaced `kAvx` bundle `2026-12-15T03-44-20Z_…_sha-d5a5044` (3 runs
  of 4,515 s, every gate passed below load 0.30, no run at the 500,000
  ceiling; cells >= 5 µs spread median 0.7%, p90 7%; bursts of
  apt-show-versions and the flatpak updaters in run 1, `manifest.txt`).
  I's L2 at `5210c0f` (the code of `3fbe1b0`): 26,882 rows, 200
  self-checks, 0 contract violations, 0 oracle fallbacks; row gate
  against `allow_AVX.csv` 0 failing (26,301 scored, 3,039 matched). Only
  the AVX block's banner moves: I's Cauchy L2 was done on 2026-11-29 at
  `1eb88ab`, so its seven `cauchy` rows already read the v2.5.1 AVX
  figures. I owes only the floor spot-check, after derivation. M's
  sitting is under way [DERIVED, M, 2026-12-15]: L1 at `74a176b`
  (AppleClang 21.0.0, Release, Ninja, clean rebuild; 0 compiler
  warnings; NEON; 139/139; GCD, `test_parallel_backend_selection` 3 pass,
  the OpenMP case skips). Smoke run of the `.sh` passed on arm64:
  `caffeinated=1`, gate, warm-up, `run 1 end exit=0` (Uniform 101 s),
  `noise_run1.txt` names real processes, `metadata.json` parses; the
  real gate (`cpu:15 --wait-min 1`) read 14.3/13.2 with the desk in use
  and passed, so `cpu:15` alone does not exclude a user at the machine.
  M's first spaced `kNeon` bundle `2026-12-16T12-29-05Z_…_sha-423b697`
  (superseded, not committed; kept outside the repo in
  `~/Development/libstats-m-2026-12-15/`; macOS updated to 27.3 before it, so `build-release` was
  rebuilt clean on SDK 27.3: 0 warnings, 139/139): 3 runs of 3,335–3,339 s,
  every gate passed, no run at the 500,000 ceiling (largest V→P 200,000,
  Uniform LogPDF); cells >= 5 µs spread median 0.6%, p90 4%. Launched
  under launchd with 19 user processes suspended [user]: an app relaunch
  killed the first launch from a Bash call at 17:19 on 2026-12-15.
  Backblaze was not paused: `bztransmit` at ~83% of a core for 1–9 min at
  about :08 past each hour, so on the same stretch of every run; Laplace,
  Cauchy, Logistic and Gumbel read p90 spread 8–12% against 2–4%
  elsewhere; CCC (76%) and `logd` (95%) bursts besides. **Decided [user,
  2026-12-16]: redo the whole capture** (one bundle, no merge for the
  derivation) with Backblaze's `com.backblaze.bzserv` LaunchDaemon booted
  out and CCC paused for the run. **M's `kNeon` bundle is in [DERIVED, M,
  2026-12-16]:** `2026-12-16T20-24-46Z_…_sha-9aeeb87`, 3 runs of
  3,335–3,336 s, every gate passed, no run at the 500,000 ceiling (largest
  V→P 200,000); spread all 6,804 cells median 0.3%, p90 3%, p99 16% (the
  superseded bundle read 0.5/4/20%); one burst, `softwareupdated` 72% for
  one sample in run 2. M's L2 at `01de45a` (the code of `74a176b`):
  26,882 rows, 0 contract violations, 0 oracle fallbacks; only the
  banner and the seven `cauchy` rows move, to the same figures as the
  AVX and AVX2 blocks (NEON's `pdf` max_rel stays 4.713e-16). M owes
  nothing more for step 7. All four bundles are in. **The dry-run
  derivation is done [K, 2026-12-16], and the user decided: derive
  from the new data alone (B), keep the median cost. The derive script's
  v3.0.0 mode, the spaced `table_ab_bench`, `scripts/table_ab_run.sh`,
  `scripts/table_ab_judge.py` and the candidate header are on dev; the
  floor spot-check needs no sitting. K's A/B ran [2026-12-16]: 25
  CONFIRM, 5 REFUSE, and a finding: the A/B bench's inputs differ from
  the capture's for half the distributions, so it cannot judge those
  rows. Aligning them (committed, 8948922) exposed a second cause: on
  K a kernel's cost depends on where the linker places the library's
  code (up to 1.3×; the JCC erratum), so the capture's costs may not be
  the ones users get. Fixed by build options with a regression guard
  (`cmake/CodeLayout.cmake`, `test_code_layout`, `7417bc2`). Z, K and I
  now re-capture with them, measuring the options' cost on I and Z in
  the same sitting, then run their A/Bs. M checks that it needs no
  layout options (the guard now runs on AArch64), then keeps its bundle
  and runs its A/B: the check passed (1.008×) and stands; the bundle and
  A/B of 2026-12-16/18 are void under spaced-v2 (below). **I's 7b
  sitting is done [DERIVED, I, 2026-12-19]**: layout check passed (with
  the options 1.004-1.006× across offsets, without 1.012-1.014×; options'
  cost 0.991-1.001×); bundle `2026-12-19T04-26-44Z_..._sha-ee154c8` (clock
  OK; the daily `aide` check overlapped seven distributions in run 3, and
  no candidate from them depends on run 3, so it stands: manifest) is
  kAvx's `new=`, and the candidate is rebuilt (`13220b8`). A/B: CONFIRM
  42, REFUSE 3 (decided: all three take the A/B crossover), UNTESTED 1
  (InverseGamma CDF, no dispatch change) [I, user, 2026-12-19]
  (runbook, "I's sitting"). No order is required; K goes first** (runbook "7b"
  and "K's A/B"). All of it is in
  the "Step 7 runbook" under step 7 of "Pool design — decided".
  **spaced-v2 (`6b5829a`, 2026-12-19) voids every sitting timed before
  it** (runbook, "7c"): K's is redone under it and done (`1929533`;
  REFUSE rows decided; floor spot-check holds). I, Z and M capture and
  A/B again: M now, I and Z after K [user, 2026-12-19]; I's layout
  check and options' cost stand. **M's 7c sitting is done [DERIVED, M,
  2026-12-19]**: bundle `2026-12-19T19-21-10Z_..._sha-7a37440` (clock
  OK, irregular 0.7–0.8%) is kNeon's `new=`; A/B CONFIRM 22, REFUSE 9,
  decided [user, 2026-12-19] (runbook, "7c", M). M owes nothing more for
  step 7. **I's 7c sitting is stopped by a finding [DERIVED, I,
  2026-12-20; OPEN, user]**: at `c94a31e` (build 0 warnings, L1 139/139)
  a Uniform capture smoke puts all 168 single-threaded cells off the level
  (`check_run_clock.py`: 100.0%, FLAG; 336 level waits, 617 s; 0 timed
  out). The latency reference is on the level in every cell; the
  throughput reference reads a steady +2.8–3.4% above the level the pin
  takes at start, while the level-wait probes find it on level. The AVX
  warm-up is not the cause (the same with it off). A capture as it stands
  would be FLAGGED and add about 4.6 h of waits a run.
  `docs/bench-evidence/2026-12-20-ivb-spaced-v2-pin/`. No quiet run has
  started. **Cause found, fixes committed in `377477c` [DERIVED, I,
  2026-12-20]**: (1) `refStepNs`/`tputStepNs` were `inline`, so every
  caller (the pin's constructor, `waitForLevel`, each distribution's
  `timeCellSpaced`) had its own copy of the loop, and on Ivy Bridge the
  throughput loop's speed depends on the copy (0.42 against 0.59 ns a
  step); fix: one copy, `noinline` and 64-byte aligned. The Uniform smoke
  then reads 0 of 168 off the level, 109 s. (2) `table_ab_bench` pinned
  AUTO cells of pass-through rows (Bernoulli, ChiSquared, Erlang,
  Geometric, Cauchy LogPDF, InverseGamma PDF/LogPDF) from the row's own
  value while the call ran on the pool by the parent's; fix: one untimed
  call, pinned only if it woke no pool helper. `strategy_profile` times no
  AUTO, so captures were not affected by (2). K's and M's spaced-v2
  bundles: the timed calls never used the reference loops (M runs without
  the pin), and the judge uses no AUTO timing for pass-through rows, so
  both stand unless the user decides otherwise. Z needs both fixes before
  its sitting.
  **Placement rule [DERIVED, Z, 2026-12-20; OPEN, user: adopt]**: a bench
  fixes the placement of everything it times, code and data; it never
  leaves it to the linker or the heap. Three effects of one kind, on
  Intel and AMD alike: the reference loops' code (I 1.4×, Z 1.8× between
  two binaries; fixed in `377477c`), kernel code alignment (K, JCC;
  `cmake/CodeLayout.cmake`), and input/output buffers (4K aliasing: I
  2026-11-24, `erf` 1.5×; Z now). **Z's findings, fixes committed in
  `63f3d74` [DERIVED, Z, 2026-12-20]**: (1) *Buffers.* Two heap
  vectors put the output 32 or 64 bytes past the input modulo 4 KiB,
  per process; at 64, Gaussian LogPDF ran up to 3.4× slow (15 of 17
  processes; 0 of 23 at 32; fixed and arena placements never), at AVX2
  as at AVX-512. Fix: `tools/bench/bench_buffers.h` (one page-aligned
  block, the output half a page past the input's page offset;
  `LIBSTATS_BENCH_OUT_OFFSET` to sweep), used by `strategy_profile`,
  `table_ab_bench` and the layout probe (its reference loop also made
  `noinline`). The layout check, 3 of 3 failing before, passes 7 of 7
  (on and off trees; Z needs no layout options). (2) *Pin.* On Z (Ryzen 7
  7445HS, 6 cores) 5 spinners make the clock flap between two levels
  1.5× apart within a second (parked: steady within 1%); the as-shipped
  smoke spent 870–1,340 s in level waits per run, 13–18 of 18 cells off.
  Fix: `ClockPin` stands down at start when more than 10% of its 200
  held level groups are off the level, and on the first level wait that
  times out (one start check in 12 passed and that run then ran 1.5×
  slow). Z stands down every time; the log says so. (3) `table_ab_bench`
  did not compile on Windows after `377477c` (`near`, a `minwindef.h`
  macro, in `onLevel`; renamed). (4) `scripts/table_ab_run.ps1`, the
  Windows A/B: smoke-tested (`-Table kAvx512 -Smoke`, both builds 0
  warnings, judge and clock check OK). (5) The fscanf deprecation fix in
  `tests/code_layout_guard.cpp`. (6) Z's timing needs the Aura
  Wallpaper Service off (a full core; CPU 14–30% idle with it, 2–7%
  without). (7) Reconfiguring `build-clangcl` does not print the "Code
  layout:" status line, though the flags are applied (cache and
  `build.ninja`); cosmetic, not traced. **OPEN, user: per-call temp buffers in
  the library.** Eleven batch kernels heap-allocate a temporary per
  call (Beta, Cauchy, Gamma, Gumbel, InverseGamma, Laplace, Logistic,
  LogNormal, Rayleigh, Weibull; `log_space_ops`), e.g.
  `src/laplace.cpp:601`; its placement is a per-process draw too. With
  the bench fixed, Laplace LogPDF still reads 4.8 or 27.8 units by
  process (9 of 20; earlier at a fixed bench address too), consistent
  with the temp buffer, not yet proven. A caller would see the same, and
  captures of those families carry it. **Placement tests [DERIVED, Z,
  2026-12-20]** (scratch probe `place_probe`, not in the repository;
  Laplace LogPDF, 8192 elements, cost in reference-loop units per
  element): (T2) the cause is the allocation, not where the temp lands.
  The library's steps with the temp at each of 64 page offsets and no
  allocation cost 4.1–4.2 (AVX-512; one outlier at 8.7), while the
  library call, which allocates, read 5.0 then 35.2 in the same process.
  Timed alone, the same `aligned_allocator` vector costs 0.6 units
  (fast) or 22–28 (slow, about 190 µs a call); every slow library call
  coincided with a slow allocation, and library slow ≈ fast + slow
  allocation. Across 30 processes per tier the library call was slow in
  18 of 30 on each tier; the same steps computed in
  the output span read 3.6 / 6.2 in all 60. (T3) the distribution
  object's placement does not matter: SCALAR read 56–66 at all 64
  object offsets and in all 60 processes; the VECTORIZED slow stretch
  in that sweep is time-ordered (allocation epochs), not offset-ordered.
  (T1) `strategy_profile` on six families at output offset 64 vs 2048,
  3 runs each, alternating, AVX-512: SCALAR is unaffected (0.94–1.05);
  VECTORIZED and PARALLEL slow by the same factor, up to 2.9× at 16K–32K
  elements (Exponential, Gamma, Gaussian, Uniform). The winning strategy
  changed in 98 of 432 rows, 92 of them within 5% at one offset; the
  other 6 are PARALLEL vs VECTORIZED within 10–16%, at sizes where both
  run the same single-thread code. So the output offset changes a
  caller's speed, not the ranking. **Implication [DERIVED; OPEN, user:
  fix and scope]:** the per-call allocation is a library defect: it
  costs on every platform, and on Windows it flips a process into a
  mode about 6× slower for Laplace. The fix is to compute in the
  output span (Laplace needs no temp) or use caller-free scratch, in
  all eleven. Their VECTORIZED and PARALLEL costs drop, so their
  crossovers move and every machine's tables for them need recapture
  after the fix. No CMake or build change is indicated. **Fixed in `3c2a903`
  (cast fix `0384405`) [DERIVED, Z, 2026-12-20; decided, user: fix all
  eleven]:** `src/batch_scratch.h` (new) gives the kernels their scratch
  without the allocator. Laplace works in `results`; Beta, Gamma (PDF,
  LogPDF, CDF), Gumbel, Logistic, LogNormal, Rayleigh, Weibull and
  `logSumExpArray` run in 512-element chunks beside a stack buffer;
  Cauchy and InverseGamma, which hand the whole span to another
  distribution's batch call (chunking would change its dispatch), use a
  per-thread buffer the thread keeps. Verified: both tiers build with no
  warnings; the eleven files pass GCC with the Strict job's flags; L1
  143/143; outputs bit-identical to the old library (4,887 hashes over 15
  configurations × PDF, LogPDF, CDF × 4 strategies × 27 sizes around the
  chunk edges, edge values included, and `logSumExpArray`); Laplace
  LogPDF VECTORIZED now 3.59–4.32 (AVX-512) and 6.10–8.99 (AVX2) in 30
  processes each, none slow (was 18 of 30 per tier).
  **Owed [OPEN]:** every machine's tables for these families predate the
  fix, so all need recapture. CI green on `bbcc98b` (run 50700768804,
  all 15 jobs, macos-15, Strict warnings and ThreadSanitizer included).
  **Placement audits [decided, user, 2026-12-20]:** a read-only audit
  of libstats for the remaining placement, allocator, code-layout and
  Intel-specific hazards runs first (report:
  `docs/PLACEMENT_SENSITIVITY_AUDIT.md`); recaptures wait for its
  findings. corvus gets the same audit only after libstats is sorted,
  reusing the libstats checklist: bench buffer placement first (I's
  2026-11-24 `erf` 4K aliasing was a corvus kernel), then code layout and
  the Intel hazards.
  **I's 7c sitting at `377477c` [DERIVED, I, 2026-12-20]:** the capture
  is clean (bundle `2026-12-20T16-27-18Z_…_sha-377477c`, in I's tree,
  uncommitted with its TABLES_V300 entry and candidate): 0 off the level,
  irregular 0.3–0.4%, 0 timed out, throughput levels within 0.25%, clock
  check OK. It predates `63f3d74` (bench buffers) and `3c2a903` (per-call
  temps), so it is superseded for recapture unless the user decides
  otherwise. **The A/B was stopped [user, 2026-12-20]**: the new pass
  pinned a throughput level of 0.837 ns/step (old pass and capture
  0.559–0.592; latency level normal), so nearly every pinned cell waited
  for a level it never returned to (232 of ~5,545 rows in 3 h 47 min);
  the old pass read 49 of 2530 off (1.9%, over the 1% bound). Likely
  cause, untested: the spinners have no core affinity, so one can share
  the timed thread's SMT sibling, and the pin's level is taken once.
  `63f3d74`'s stand-down on the first timed-out wait would have ended
  the 3 h 47 min of waits but not the bad level; placing the timed thread
  and spinners on distinct physical cores is the proposed fix. **[OPEN,
  user]: I waits for the placement audit and Z's pending work.**
  **Order after the audit [decided, user, 2026-12-20]:** Z's review
  extends `3c2a903` to every source of offset-related effects; Z then
  redoes its sitting, then K, then I, then M, each adding what is unique
  to its ISA (older x86-64 without FMA on I, NEON on M). I's spinner
  fault (above) goes to Z with the review.
  **Z has two core speeds; placement fix [DERIVED, Z, 2026-12-21; fix
  decided, user]:** a standalone probe (scratchpad `smt/smt_probe3.cpp`,
  `refStepNs`/`tputStepNs`, the measuring thread held on each physical
  core in turn) reads ref 1.050 / tput 0.46–0.49 ns/step on cores 0 and 4
  and 1.42–1.59 / 0.63–0.73 on cores 1, 2, 3 and 5, alone or with 5
  spinners. Windows gives cores 0 and 4 scheduling class 1 (efficiency
  class 0 everywhere); a Zen 4 + Zen 4c part would explain it [INFERRED].
  So Z's "clock flapping 1.5x under the spinners" was the unplaced
  measuring thread moving between core classes, not the clock, and every
  Z capture's single-threaded cells mix the two classes (a likely source
  of Z's spread > 1.1 cells [INFERRED]). I's signature (throughput 1.45x
  slow, latency normal) fits a spinner on its SMT sibling instead
  [INFERRED; untested on I]. **Fix (uncommitted):** `sustained_timing.h`
  `placementCpus()` ranks one logical CPU per physical core (Windows:
  scheduling, then efficiency class; Linux: `acpi_cppc/highest_perf`,
  else `cpuinfo_max_freq`; macOS: none, no hard affinity); ClockPin holds
  the measuring thread on the last top-ranked core and each spinner on
  another core during single-threaded cells, restores the caller's
  affinity for multi-threaded cells, and keeps placing the measuring
  thread after a stand-down or with 0 spinners. Logs a `pin placement`
  line. Checked: clang-cl Release 0 warnings; GCC strict flags
  `-fsyntax-only` clean (Windows path; the Linux path compiles only in
  CI); smokes on Z place it on CPU 8 (rank 256) with 5 and 0 spinners.
  Whether the spinners now hold Z's level needs a quiet sitting (the
  smokes ran at 46% background load and stood down at 26–28% off, on the
  fast level 1.050). **Decision owed [OPEN, user]:** tables time
  single-threaded cells on the fastest core class, while production
  threads land on either class and PARALLEL spans both; on Z that is a
  1.5x choice in what a SCALAR or VECTORIZED row means.
  **SIMD and threading review done [DERIVED, 2026-12-21; OPEN, user:
  which fixes]:** `docs/SIMD_THREADING_AUDIT.md` (uncommitted), S1–S17,
  correctness-only probes, no timing. Checked by the coordinator from the
  probe outputs and objects: S3 (nested `ParallelUtils::parallelFor`
  deadlocks: 617 tasks pending, no progress in 15 s; no `src/` code nests
  it), S4 (SCALAR and a span of one agree with each other but not with
  VECTORIZED: e.g. Gaussian PDF 59,776 of 200,003 elements differ, Weibull
  PDF up to 6.4e-15 relative; VECTORIZED equals PARALLEL everywhere;
  **decision owed:** route tails and small spans through the vector body,
  or document that only VECTORIZED and PARALLEL agree), S5 (the global
  `/arch` puts AVX-512 in the floor objects: `simd_fallback` 54 zmm
  instructions, `simd_sse2` 69, `cpu_detection` 8; a Windows binary built
  on Z faults on I; `LIBSTATS_PORTABLE=ON` avoids it), S11
  (`LIBSTATS_MAX_SIMD_TIER` does not cap corvus: the AVX2-capped tree
  runs Highway at `AVX3_ZEN4`, so Z's AVX2-capped bundle timed corvus
  kernels at AVX-512), S13 (pool size ignores process affinity:
  `threads=12` under `start /affinity 3`). Report-only, not rechecked:
  S1 (`vector_pow*` wrong for negative bases on AVX/AVX2/AVX-512/NEON),
  S2 (`logSumExpArray` NaN handling changes at n ≥ 8), S6 (AVX-512 gate
  tests F+DQ, objects need VL/BW), S8 (Gaussian `fit` result changes at a
  size threshold, 47 ulp in the mean), S7, S9, S10, S14–S17. S12 (ClockPin
  placement hazards): (2) no placement after a stand-down was already
  fixed; (3) Linux pool threads inheriting a held affinity is fixed by
  creating the pool before the pin in `strategy_profile`
  (`table_ab_bench` already did); (1) is the core-class decision above;
  (5) more than one processor group and (6) macOS run unplaced.
  **Decisions [user, 2026-12-21]:** (1) tables time single-threaded
  cells on the fastest core class (the placed pin, `c06938a`), recorded
  per bundle. (2) S4 (SCALAR vs VECTORIZED bits) [OPEN, user]: the
  reasoning for documenting it is accepted, but under corvus adoption
  which distributions agree would depend on which kernels each uses,
  which grates; undecided. (3) S5: leaning to portable by default unless
  it costs speed [OPEN, coordinator to measure]. (4) Go-ahead for the
  small fixes S6, S1/S7, S2, S3, S13, S11 and F3 on this branch.
  **Small fixes done (`dde8765`) [DERIVED, Z, 2026-12-21]:** S1/S7
  (every tier's `vector_pow*` forwards to `std::pow`), S2
  (`logSumExpArray` propagates NaN at every size, per the library's NaN
  policy), S3 (nested `parallelFor`/`parallelReduce`/
  `parallelStatOperation`/`parallelBatchFit` run on the calling worker,
  reductions in the same chunks, same bits), S6 (`src/simd_gates.h`:
  AVX-512 needs F+DQ+BW+VL, AVX2 needs FMA, one predicate for dispatch,
  policy and kernel guards), S13 (pool size capped at the process
  affinity), S11 (`cmake/FindOrFetchCorvus.cmake` passes the cap as
  `CORVUS_DISABLED_TARGETS`; the AVX2-capped tree's corvus now reports
  `AVX2`, was `AVX3_ZEN4`; a system corvus gets a warning). New
  `tests/test_audit_regressions.cpp`: 5 guards, all fail on `4a2a04d`
  (3 wrong results, 2 deadlocks stopped by the watchdog), all pass after.
  Checked: clang-cl both tiers 0 warnings; L1 144/144 (AVX-512); the six
  affected suites at AVX2; GCC strict `-fsyntax-only` clean; bitcheck
  4,887 hashes identical to `3c2a903`'s. **F3 deferred** to probe P3: about
  30 fixup loops in 15 files, some reading `results`, benefit unmeasured.
  **S5 measured [DERIVED, Z, 2026-12-21; OPEN, user]:**
  `LIBSTATS_PORTABLE=ON` removes AVX/AVX-512 from the floor objects. Cost on
  Z (3 alternating rounds, 8 families, 4 sizes; run-to-run noise 1.4%
  median): SCALAR 1.02x; VECTORIZED median 1.28x, Uniform 3.0-4.8x,
  Laplace PDF/LogPDF 1.9/2.6x, Exponential/Weibull/Gamma LogPDF 1.4-1.7x,
  CDFs and corvus-backed rows about 1.0x. The cost is the in-file loops
  (F5) losing AVX-512 auto-vectorisation; Linux and macOS x86 builds
  already compile them for SSE2, so their tables carry this today.
  Portable is not bit-neutral: 1,704 of 4,887 hashes change, all but 136
  from FP contraction (clang's default `on`, off in only 3 files); with
  `/clang:-ffp-contract=off` globally the native build differs from
  portable only in Beta SCALAR at n >= 257 (an ISA-dependent path, not
  yet found). Options: portable now and accept the cost; or move the
  in-file loops into dispatched kernels first (what F5 proposes), which
  makes portable free; contraction off project-wide would make native
  and portable (and x86 and ARM scalar code) agree.
  **Decided [user, 2026-12-21]:** (a) S5: `LIBSTATS_PORTABLE` becomes the
  default only after the distribution files' in-file loops move into
  dispatched kernels (F5), so portable costs nothing. (b) FP contraction
  off project-wide, as in corvus. Both change output bits, so both land
  before the recaptures. **On hold [user, 2026-12-21]:** libstats work
  pauses while a corvus audit runs in another session (brief: corvus
  `docs/AUDIT-BRIEF-PLACEMENT-SIMD-THREADING.md`, `00f1ca2`); its breaking
  changes, if any, are folded in here before these changes start.
  **[2026-12-24] That audit is finished and asks for no breaking change, so
  the hold can lift.**
  **libstats audit done [DERIVED, 2026-12-21; OPEN,
  user: which probes, then which fixes]:**
  `docs/PLACEMENT_SENSITIVITY_AUDIT.md` (uncommitted), 17 findings, none
  timed. Checked by the coordinator against code, objects and bundles:
  F2 (VECTORIZED makes whole-span passes, PARALLEL blocks at 1024: K's
  VECTORIZED Gaussian LogPDF rises 0.46→0.91 ns/element from 4096 to
  500K, Exponential 0.71→1.28; M rises less; Z flat; can move V→P
  crossovers on K), F3 (fixup loops compile to masked stores: 13
  distribution objects in the AVX2-capped build, 15 in the AVX-512 build;
  a masked store is microcoded on Zen, so Z's AVX2-capped captures carry
  it), F5 (`/arch` is global on Windows only, `CMakeLists.txt:280-334`;
  Unix sets SIMD flags per file), F6 (`SliceJob` atomics share a line
  with its read-mostly fields, `src/thread_pool.cpp`), F17
  (`vector_pow_avx` re-reads `base` after writing `output`,
  `src/simd_avx.cpp:461-473`; no distribution calls it). The rest are as
  the report states them, unverified. Recaptures stay on hold until the
  probes decide which library changes come first.
- **Dispatch is settled in v3.0.0, not re-arbitrated later [user,
  2026-12-16; a release gate].** Every decision on dispatch and
  crossover profiling (what a row and a cost are keyed on, how they
  are measured, derived and verified) must be settled and verified
  correct for v3.0.0. v3.1.0 and later add distributions: new tables
  for new distributions are expected, but re-deriving the whole profile
  across the ISA fleet because of a design fault is not, since its cost
  grows with every distribution and every ISA. Later releases may make
  corrections, not redesigns. **When step 7 ends, take stock**: if
  anything about dispatch is still uncertain, stop and plan its fix
  before v3.0.0 ships. Open input: #353 (rows and costs are measured
  at one parameter point per type; Bernoulli and Geometric dispatch on
  Binomial's and NegBinomial's rows at 30–230× their own CDF cost). #353
  is a v3.0.0 decision: a fix, or a verified decision that the per-type
  design stands, with its bounds stated.
- **The pool was read against a list of general thread-pool practices
  [I, 2026-12-09]**: no bad choice found, five gaps, each with a place in
  the order of work ("Best-practice review of the pool" under "Pool
  design — decided"). Its two gate items are decided [user, 2026-12-12]:
  the release documents state the default floating-point environment as
  a batch contract, and the `FreeLibrary` test runs on Z before the merge.
- **corvus v1.2.1 is the pin [user, 2026-11-27; K, `ba1463f`]** (released 2026-11-27, tag on corvus `77bd92b`; one value
  through the span API; no result moves). Changed:
  `cmake/FindOrFetchCorvus.cmake` (the fetched tag; the `find_package`
  floor stays 1.2, since v1.2.0 returns the same bits), the two CI steps
  that install corvus to a prefix, and `tools/bench/README.md`.
  **Proof on AVX2 (K, AppleClang 15, at `7c4b809`)**: the same tree built
  at v1.2.0 and at v1.2.1, 0 warnings each; `accuracy_sweep`'s 26,882
  rows are bit-identical between the two; correctness 135/135 and
  `simd_verification` 140 pass at v1.2.1. M owes the same sweep
  comparison, or L1 at the new pin, with its next sitting; Z's is done
  (2026-11-28, byte-identical; Z's status line) and I's (2026-11-29,
  bit-identical; I's status line). Z, quiet
  [DERIVED, 2026-11-27,
  `docs/bench-evidence/2026-11-27-zen4-corvus-v121-quantiles/`; the
  build was corvus `main` at `b089e83`, not the v1.2.1 tag (Z's status
  line)]: this branch built against it reads the scalar Gaussian quantile at 76.3 ns
  and the LogNormal at 85.5, against 105.9 and 116.6 with v1.2.0 and 72
  and 76 in v2.5.1: 6% and 12% over v2.5.1, inside the 1.25× guard of
  #156. von Mises and Student's t gain 5% and 3%; nothing else moves.
  K's cost at the new pin is not measured (corvus reads 0.84× to 1.01×
  of v1.2.0 per one-value call on this machine). What corvus's v1.3.0
  asks of this repo is under "Cross-Repo Dependencies".
- **#156 is decided [user, 2026-11-25]: the cost is accepted** ("#156 —
  decided" below). No decision is owed before the pool design.
- **Then the performance-measurement audit** ("After the legs", step 4),
  **and after it the release documents** (step 5):
  `MIGRATION_GUIDE.md` is still the v1 → v2 guide, `README.md` still
  says "Zero Dependencies", the per-family quantile accuracy notes #104
  asked for are not written, and #156's decision asks for the cost of
  the scalar special-function routes to be stated per route and tier.
- **Project version is 2.5.1** in `CMakeLists.txt` since the merge of the
  v2.5.1 release; the bump to 3.0.0 is a release step.
- **The merge of v2.5.1 (2026-11-25, Z).** It brings the version, the
  2.5.1 CHANGELOG section (placed under this branch's unreleased 3.0.0
  section), the v2.5.1 evidence and the documentation review's edits.
  Kept from this branch where the two sides conflicted: this file, the
  third-party notices, and all four generated accuracy blocks exactly as
  swept here. The accuracy document gains the "v2.5.1" section with a note
  that its blocks are the tag's, not this branch's. Z rebuilt the merged
  tree with clang-cl 22.1.3 and cl.exe 19.52: no compiler warnings of
  libstats' own, correctness 135/135 each.
- **Three accuracy blocks here predate the Cauchy fix; I, K and M owe
  L2 again [user, 2026-11-25: no separate sitting, do it with the next
  one each machine has].** #326 came in with `e4026b3` (2026-11-23). The
  AVX (`98810cf`), AVX2 (`09c7ea0`) and NEON (`cfbb992`) sweeps are from
  2026-11-21, so their seven `cauchy` rows are the pre-fix values;
  AVX-512 (`164cbce`) is after it and owes nothing. The merge did not
  copy `main`'s rows in: a block states what its banner commit measured.
  - **What each of I, K and M does**: L2 as in "The steps", from a head
    at or after the v2.5.1 merge: `accuracy_sweep`, the oracle, its own
    `isa=` block regenerated and committed. No L2b, L3 or timing is asked
    for by this.
  - **When**: in the sitting that follows the pool fix, where L1 is
    already owed on every machine. A threading fix does not by itself
    ask for L2 (the leg rule asks only when results change), so this is
    not covered unless it is written here. If the pool fix slips past
    the release documents, do it before step 5 of "After the legs".
  - **Expect**: 26,882 rows, 0 contract violations, and only the banner
    and the seven `cauchy` rows moving, to the figures in the accuracy
    document's "v2.5.1" section for that ISA (the Cauchy code is
    identical on `main` and here). Any other row moving is a
    stop-and-report.

## Fleet legs for v3.0.0 [OPEN; user, 2026-11-21]

Each machine runs one leg. The legs are independent and may run in
parallel: every machine reads only its own tier's threshold rows, and
nothing a leg needs is still open on another machine.

**Start from** the commit that carries this section, or later. Confirm
with `git log -1` and state the head in the leg's status line. CI state
is in "where it stands" above.

**Order if they are not run at once** [DERIVED]: M1, then Zen 4, then
Kaby Lake. The M1 differs most from what is validated (architecture,
AppleClang and libc++, GCD backend, hardware FMA), so a defect there is
the one most likely to change code the other legs would re-run. Zen 4 is
the longest leg (two compilers, the throttling opt-out). Kaby Lake covers
the least new ground but is the only native AVX2 tier. To clear the PR
gate soonest, run Kaby Lake first.

**What gates on the legs**: the dev-branch PR (one other leg complete);
removing the `PROTOTYPE` comment tags (all three report bit-identity:
**done 2026-11-24**, M, K and Z bit-identical, three tags removed);
#156's gates (all four machines' numbers); the release docs; the pool
design decision (all four machines' L7).

**Changed 2026-11-22, read before your next step** [user]:
- **L7 is new and every machine owes it**, including a machine whose
  L1–L6 are done. It is a 15-minute quiet sitting; see "The steps" and
  "Pool wake-up and batch spacing" below for why.
- **The profiler and three bench programs time differently from
  `8c55bfc`** (#320: each cell runs its own work for 0.15 s, then is
  timed for at least 0.25 s; 28 sizes, 32 with `--large`). A
  `strategy_profile --large` run is at least 0.4 s per cell, and the
  largest cells still take eight calls each whatever they cost, so
  expect one to two hours (an estimate: no machine has run one end to
  end yet; state your run's duration in the bundle manifest), and L4's three runs are an
  afternoon. The CSV has three more columns after the first five
  (`MinTime_us`, `MeanTime_us`, `Blocks`); the analysis scripts read by
  name and need no change. A bundle captured before `8c55bfc` is not
  comparable cell for cell with one captured after.
- **A leg already past L4 keeps what it captured.** Say in your status
  line which commit's profiler produced your bundle. Rows derived from a
  pre-`8c55bfc` bundle are provisional, as kAvx is; whether they are
  re-captured is decided after L7 [OPEN; user]. Do not re-capture on
  your own.
- A leg that has not started L4 pulls first and captures with the new
  profiler.

### Leg status (edit only your own line)

- **I — Ivy Bridge, AVX, Linux, GCC 13.3**: L1 done at `e890dec`
  (135/135). L2 done again 2026-11-21 at `98810cf`: 26,882 rows, 200
  self-checks, 0 contract violations, AVX block regenerated; row gate
  against `allow_AVX.csv` 0 failing. L2b done: `data/accuracy/allow_AVX.csv`; off-grid sweep
  found #316, #317, #318. L3 done at the time (`90d1bef` against
  `b766e45`, sweep row for row). **L4 done 2026-11-21** at `cfbb992`
  (code `e890dec`), quiet, on AC, screen locked: bundle
  `data/profiles/dispatcher/2026-11-21T21-09-06Z_linux-x86_64_…_sha-cfbb992`
  (three `--large` runs, timing tests 14/14, `simd_verification` all
  pass, the dev-against-`main` benches under `bench/`; notes in its
  manifest). K's `78e47eb` came after it and touches only Poisson CDF
  WORK_STEALING cells, so kAvx's derivation is unaffected. **L5 done 2026-11-21**: kAvx re-derived, 27 values across 19 distributions, all earlier; the fork
  zone ends at 4096 on this machine. A loaded `table_ab_bench` A/B held
  26 of the rule's 30 values, moved Exponential CDF to 8192 and kept
  Rayleigh CDF and InverseGamma PDF/LogPDF
  (`docs/bench-evidence/2026-11-21-ivybridge-threshold-rows/`). #291's
  column is in `docs/SIMD_BENCHMARK_RESULTS.md`. **The kAvx table at
  `98810cf` is provisional** [user, 2026-11-21]: a sustained forced
  PARALLEL-against-VECTORIZED run (0.15 s warm-up, 0.25 s timed per cell)
  has PARALLEL cleanly ahead from 25000 but erratic between 4096 and
  10000, so the rows moved into that zone are not confirmed (worst:
  Weibull LogPDF 1.4-1.9x slower at 8192-10000, Beta LogPDF 1.9x at
  10000, Pareto LogPDF 1.2x at 8192). It stays on dev and is re-captured
  once `strategy_profile` warms up each cell (#320). Causes found for the
  odd readings: the A/B's "InverseGamma PDF under AUTO 1.7x slower", the
  bench's lognormal PDF 1.44x, von Mises scalar 1.16x and elementary
  n=1000 0.72x are all the CPU clock recovering after a parallel section
  or a process start (#320, AGENTS.md Testing), none to be quoted on
  #156; InverseGamma PDF/LogPDF do over 90% of their work serially on the
  caller (#321). Also found: `parallelForSlices` on the four-thread pool
  costs ceil(slices/4) slice-times, so 5, 6, 9 and 10 slices are slow
  sizes on every row (#323); Cauchy LogPDF loses under sustained PARALLEL
  at 50k-500k (noted on #321). **L6 done 2026-11-21**: bench stated on #156.
  **2026-11-22**: #320 fixed at `8c55bfc` (profiler and benches time
  each cell in its own steady state). The kAvx bundle is from the
  earlier profiler, so the table stays provisional. The slow sizes and
  erratic readings above were mostly the package's low-clock state, not
  slice arithmetic ("Pool wake-up and batch spacing"). **L7 done 2026-11-22** at `7089876`, quiet
  (`docs/bench-evidence/2026-11-22-ivybridge-batch-gap/`). Crossover at
  gap 0 / 2 ms / 20 ms, plain run: Poisson 25,000 / 50,000 / 50,000,
  Gaussian 25,000 / 200,000 / 200,000. `--init` run: Poisson 4096 and
  Gaussian 25,000 at every gap. So on I the crossover moves with the gap
  when only the thread pool exists, and does not once the work-stealing
  pool is polling; forced PARALLEL at the same gap is up to 3x faster
  after `--init` (Poisson at 10,000: 47–57 against 18–22 ns/element),
  and VECTORIZED about 13% slower.
  **`pool_wake_bench` done 2026-11-23** at `761bb43`, quiet, under
  `schedutil` and again under `performance` (measurements 2, 5, 6, 7, 8
  and the governor test;
  `docs/bench-evidence/2026-11-22-ivybridge-pool-wake/`, README covers
  both). **The slow run on I is the governor's policy**: plain, under
  `schedutil`, pool workers run the integer workload at 40.2 ns per
  element against 13.8 (2.92x, the 3.5-to-1.2 GHz ratio) at every gap
  from 500 µs and, for calls under about 300 µs, back to back as well;
  under `performance` they run at 13.8 everywhere. What is left under
  `performance` is K's start delay: last worker 55–65 µs after the
  submit against 17–20, call 28–49 µs longer. So I = K's delay plus the
  governor's factor, which is why neither model fitted I's L7 data.
  Sleeping caller: under `schedutil` serial work is 3.1x slower too and
  the last worker starts 220 µs late; under `performance` serial is
  unchanged and the call costs 106–140 µs more. With the polling pool
  alive neither gap nor governor matters (last worker 21–30 µs), at 8%
  on serial work and 15% on pool work, and 2.5 cores idle (24.8 CPU-s in
  10 s). Eight plain threads match or beat work stealing at every size
  and are 1.6x faster than four at 204,800 (K's finding 3 holds). Work
  stealing's busy-gap delay sets in between 5 and 10 µs. The bench's
  four-thread local pool was 10–15 µs faster per call than the library's
  thread pool; **traced 2026-11-23** to `hardware_concurrency()` being
  called on every parallel batch (5.4 µs per call on glibc 2.39, about
  10 µs in place), **fixed in #324** and merged here at `f6e748e`. The
  THREAD_POOL figures in these CSVs predate the fix and carry that 10 µs
  (22% of a 4096-element call); K and Z have no figure for the
  lookup; M's is 0.38 µs per call (its line below). `main` also gained #325
  (Exponential `setParameters`, #268) and #326 (Cauchy quantile at
  subnormal p, #316), merged here at `e4026b3`.
  **Quiet sitting 2026-11-24** at `92ec8e1` (135/135), governor
  `schedutil`, 18 items each started at load 0.25–0.29
  (`docs/bench-evidence/2026-11-24-ivybridge-v300-bench-scaling-pool/`).
  **#156 A, re-run with the sustained timer**, `main` → dev, median of
  three: batch CDF gamma 3.36×, beta 6.96×, poisson 5.77×, binomial
  5.28×, student_t 0.67×; scalar CDF 4.0–9.8× on all five; quantile
  2.0–11.4×. Faster on dev: binomial and poisson PDF/LogPDF (0.5×,
  0.8×), batch CDF of gaussian, lognormal and von Mises (0.54–0.64×),
  `erf` (0.35×). **#156 B**: corvus selects SSE4 (2 lanes); a one-element
  call costs a whole vector for `erf` and `exp` and 1.3–1.9 elements at
  the long-span rate for the six costly kernels (K: 2.2–3.5), so a
  scalar entry point would leave gamma scalar CDF, beta scalar CDF and
  gamma quantile 3.7×, 6.3× and 8.7× above `main`. Per element at long
  spans SSE4 costs 2.5–2.8× K's AVX2 for the incomplete functions. Two
  bench artifacts explained in the README: the n = 4 row is the argument
  draw (same on K and Z), and `erf` at 256 and 4096 is 4K aliasing
  between the bench's two buffers (1.5×, this machine only). **Both stated
  on #156, 2026-11-24.** **Pool re-run after #324**: the thread
  pool now matches the local pool of four (34 / 67 / 232 / 842 µs
  against 45 / 77 / 246 / 854 before); plain and back to back, short
  calls are at the full clock (36 µs at 4096 against 111), and from a
  50 µs gap the governor behaviour is as before. Still owed on I: the
  kAvx re-capture, held on the pool design.
  **`turbostat` sampling skipped on I** [user, 2026-11-24]; reasons and
  the conditions for revisiting are under "Pool wake-up and batch
  spacing", measurement 3.
  **Prototype sitting (step 4, parts A, C and D) done 2026-11-29** at
  `06bc3f1` (code `71f527a`, the split), GCC 13.3, corvus v1.2.0
  (evidence on the prototype branch,
  `docs/bench-evidence/2026-11-29-ivybridge-pool-proto/`, `927e98d`).
  L1: 0 warnings, 137/137, AVX. A: the idle guard fails unfixed 5/5
  (4.7–5.2 s of CPU in 2 s idle, dev at `1eb88ab`) and passes fixed 5/5
  (0.04–0.09 ms); the latency guard passes both ways. C, quiet (starts at
  load 0.24–0.28), under `schedutil` and again under `performance`.
  **A stop condition is met under `schedutil` on 4 threads**: LogNormal
  PDF at 25,000 is 1.26× (2 ms) and 1.29× (20 ms) slower under PARALLEL
  than VECTORIZED; 8 threads read 1.19 and 1.16, `performance` 0.54.
  **The 1.25× crossover at a 2 ms gap**, `schedutil`: Poisson PDF 200,000
  (4 threads) and 25,000 (8), LogNormal PDF above 200,000 (4) and 100,000
  (8), Gamma CDF 10,000 (4) and 4,096 (8); at 20 ms the 8-thread rows
  move to 50,000 and 200,000. `performance`: Poisson PDF and Gamma CDF
  4,096, LogNormal PDF 12,500, at either count. Back to back every row
  reads 4,096 under both. So on I the spaced crossover is the governor's:
  VECTORIZED and back-to-back PARALLEL do not move between the two, and
  spaced PARALLEL on the cheap rows takes 1.6–2.8× longer under
  `schedutil` from 10,000 to 50,000. **Thread count**: after a gap under
  `schedutil` 8 beat 4 on every row from 10,000 up (0.32–0.97); back to
  back 4 are level or ahead on the two cheap rows (8 at 0.91–1.16) and
  Gamma CDF favours 8 from 20,000 (0.65–0.78). D, the trace, `schedutil`:
  at 8 threads the eighth worker starts 0.2–0.7 ms late in every spaced
  Gamma CDF call (0.9–3.5 ms at 10 and 20 ms gaps), one value per cell
  where K read two; 7 threads strand no range but are slower than 8 at
  every gap (164 against 139 ns back to back, 254–269 against 160 at
  2 ms); LogNormal PDF at 10,000 after a gap reads 16–29 ns at every
  count from 4 to 8 against 12 for VECTORIZED. Not explained: Gamma CDF,
  8 threads, 20 ms under `schedutil` reads 0.26 of VECTORIZED at 10,000
  and 0.70–0.78 at 12,500–20,000.
  **corvus v1.2.1 proof done 2026-11-29** at `1eb88ab`: the same tree
  built at v1.2.0 and at v1.2.1, 0 warnings each; `accuracy_sweep`'s
  26,882 rows bit-identical between the two; correctness 135/135 and
  `simd_verification` 70 pass at v1.2.1.
  **L2 done again 2026-11-29** at `1eb88ab` (the Cauchy re-run of "Three
  accuracy blocks", done with this sitting, before the pool merge, on the
  user's word): 26,882 rows, 200 self-checks, 0 contract violations, row
  gate against `allow_AVX.csv` 0 failing, AVX block regenerated. Against
  the `98810cf` sweep only the 135 Cauchy lines differ, and the seven
  `cauchy` rows read the accuracy document's v2.5.1 figures for AVX.
  Three `bernoulli` rows also change in the block (cdf law_frac
  4.075e-31 → 0, survival 1.133e-46 → 0) with no change in the library's
  output or in the stored references; the new rows match the AVX2 and
  AVX-512 blocks. Unverified reading: the 2026-11-21 block was scored
  from cached references (about 45 digits) and this one from fresh ones.
  **E1 done 2026-12-01** (step 5's E1 entry; evidence on the prototype
  branch, `docs/bench-evidence/2026-12-01-ivybridge-e1-sched/`, `31f3508`), in a
  fresh worktree `build-ivb-proto/wt` (the step-4 one was gone), Release
  0 warnings, 137/137. **E2 stage 0 done 2026-12-02** (step 5's E2 entry;
  prototype branch, `docs/bench-evidence/2026-12-02-ivybridge-e2-stage0/`,
  `236b420`): I's 3× needs a caller that keeps running between calls.
  **E2 stage 2 done** (the late join 2026-12-04, `e1535dd`; the floor
  rules 2026-12-06, `475cddf`; I's line under "Stage 2 — where it stands
  and what each machine needs"). **Native checks done 2026-12-08**
  (step 5's "Native-checks runbook", I's entry; prototype branch,
  `docs/bench-evidence/2026-12-08-ivybridge-native-checks/`, `433b1f0`):
  no stop condition. **E4 done 2026-12-12 on the repeat** ("E4 on I"
  under the E4 runbook; prototype `cd74f88`). Still owed on I: the kAvx
  re-capture (step 7).
- **M — M1, NEON, macOS 27.2.1, AppleClang 21.0.0**: L1 done 2026-11-21
  at `cfbb992`, again 2026-11-22 at `c6ae2b9` and 2026-11-24 at
  `0f57256` (with #324, #325, #326): Release build
  warning-free, NEON, 135/135, backend GCD
  (`test_parallel_backend_selection` 3 pass, the OpenMP case skips;
  `WorkStealingCrossWaiting` skips here). **L2 done** at `cfbb992`:
  NEON block regenerated, 0 contract violations. **L2b done**:
  `data/accuracy/allow_NEON.csv` (2,971 rows). Row gate against v2.5.0
  on its grid: 874 values better, 126 worse, all small-shape densities
  (#314) except six groups that read the same in `allow_AVX.csv`
  (Student-t cdf and quantile at ν 39.9, Fisher-F survival, LogNormal
  quantile, Cauchy logpdf, Geometric pdf). Off-grid, seed 213: 2
  contract violations, #316 and #317; #318 reproduces; 142 rows skipped
  (120 NegativeBinomial survival, 21 Fisher-F quantile oracle gaps, 1
  Student-t quantile timeout). **L3 done**: `b766e45` and `90d1bef`
  sweeps bit-identical on NEON. **L4 done 2026-11-22** at `cfbb992`,
  screen locked, each item gated on ambient CPU below 15% (20% after
  3 h): bundle
  `data/profiles/dispatcher/2026-11-22T17-20-47Z_darwin-arm64_…_sha-cfbb992`
  (three `--large` runs of 26 min), timing tests 14/14,
  `simd_verification` 0 failed
  (`docs/bench-evidence/2026-11-21-m1-neon-v300-l4/`). **Its profiler
  and benches are `cfbb992`'s, before `8c55bfc`**, and the runs were not
  quiet throughout: `mediaanalysisd` held 1–2 cores in every profile
  run (34 rows spread more than 2×). Dev against `main`, old timer:
  densities level; batch CDF Gamma 2.5×, Poisson 5.0×, Binomial 6.5×,
  Beta 11.7×; scalar CDF up to 14.4× (Beta); quantile up to 12.6×
  (Beta). Superseded by the quiet run of 2026-11-24 below, which is the
  one stated on #156. **L5 done 2026-11-22, provisional**
  (`docs/bench-evidence/2026-11-22-m1-neon-threshold-rows/`): the
  derivation proposed 11 values; `table_ab_bench` (old timer) supported
  one, kNeon Poisson LogPDF 2048 → 10k, applied; seven spread-maximum
  candidates lost the A/B. Found: Bernoulli dispatches on Binomial's
  row, so AUTO Bernoulli CDF runs PARALLEL from 2048 and is 2.8–3.8×
  behind VECTORIZED at 4096 (a dispatch change, not a row; not acted
  on). L7 done 2026-11-23 at `7a1ec20`, two passes, indexing daemons on
  one to three cores in all but one run
  (`docs/bench-evidence/2026-11-22-m1-batch-gap/`): **the crossover does
  not move with the gap**, unlike Ivy Bridge — Poisson 10000 plain and
  4096 with `--init`, Gaussian 100000 in both, at 0, 2 ms and 20 ms
  alike. Forced PARALLEL after `--init` is faster at the same gap only
  where the work per call is small (Poisson 4096 by up to 43%, 10000 by
  9–15%, Gaussian 100000 by 15–26% at 2 ms and 20 ms); at Poisson
  100000 and 200000 it is about 11% slower, and VECTORIZED is 7% slower
  at every size. Without the pool the kNeon Poisson PDF threshold of
  4096 is wrong (PARALLEL 1.18–1.65× behind; 10000 is the crossover).
  `fit_gap_model.py`: where the plain run fits, a start delay of
  5–24 µs (K: 61–89), residuals up to 20% under the load. Not traced;
  **`pool_wake_bench` and idle burn done 2026-11-24** at `03cb724`,
  quiet, with `mediaanalysisd` and `corespotlightd` suspended around
  each run [user] (`docs/bench-evidence/2026-11-24-m1-pool-wake/`;
  measurements 2, 5, 6, 7; 8 not run). Busy caller, thread pool only: no
  cost up to 2 ms, 23–40 µs at 20 ms, work unchanged (K: 60–75 µs from
  500 µs). **Sleeping caller: the clock drops as on K**, serial 3.3×
  slower (15.0 to 49.4 ns), pool calls 2.1–4.0× longer; with the
  polling pool alive it loses nothing. The polling costs 7% on serial
  work, 5–10% on pool calls at 204,800 and 5.6–6.6 CPU-s per 10 s idle
  (I: 24.8). Work stealing matches the thread pool back to back (eight
  workers each) and is slower after any busy gap from 5 µs. So the
  polling pool is not pure cost on M1: it holds the clock for a caller
  that blocks, and an M1 guard that drops it would cost that caller
  3.3×. These runs predate #324, and need no re-run for it: the lookup
  costs 0.38 µs per call here (I: 5.4), and the thread pool reads the
  same after the fix within 2%. **L6 done 2026-11-24** at `92ec8e1`
  against `main` at `c049f23`, quiet (ambient CPU 2.4–3.9% at each
  start, screen locked, fourteen background processes suspended
  [user]), sustained timer, three passes
  (`docs/bench-evidence/2026-11-24-m1-v300-cost/`). #156 A: batch CDF
  Gamma 2.5×, Poisson 5.1×, Binomial 6.6×, Beta 12.4×; scalar CDF 3.5×
  to 14.4× (Beta); quantile 2.3× to 12.5× (Beta); densities and the
  elementary kernels level, discrete pmfs and the Gaussian and
  LogNormal quantiles faster. The old-timer run read the same. None of
  #156's NEON targets is met (Gamma batch CDF 46.9 ns per element,
  Beta 147.3, a scalar CDF call 435–1496 ns). #156 B, corvus at NEON:
  a one-element call costs a whole 2-lane vector for `erf`, `exp`,
  `lgamma` and `beta_p` and half of one for `gamma_p` and
  `gamma_p_inv`; 1.3–2.0 elements at the long-span rate for the costly
  kernels (K 2.2–3.5), so a scalar entry point recovers 1.3–1.6× at
  most and Gamma's scalar CDF, Beta's and Gamma's quantile would stay
  2.2×, 8.7× and 6.7× above `main`. Stated on #156. Pool
  measurement 8, same sitting: eight threads are 1.6× faster than four
  at 204,800 and level at 10,240 and below; work stealing is slower
  than the thread pool at 204,800 and 16–57 µs slower after a 2 ms
  gap. **#107 done 2026-11-24, not committed**: `simd_neon.cpp`
  includes `trig_cleanroom_data.inc` through five aliases, the NEON
  copy and its generator are removed; the NEON object's code and
  constants are byte-identical before and after, the generator
  reproduces the table, 135/135, `simd_verification` 140 pass. The
  three x86 files change in a comment only and were not built here.
  Nothing further owed on M.
  **Session state, 2026-11-24.** v2.5.1's legs on M are reported on
  `main` (#335, merged). Cleaned up: the
  work directory `libstats-m-2026-11-21` and its four worktrees
  (`v2.5.0`, `b766e45`, `90d1bef`, the L5 A/B tree) are removed; every
  result in them is under `docs/bench-evidence/`, the A/B tree's table
  as `2026-11-22-m1-neon-threshold-rows/dispatch_thresholds.h.proposed.txt`.
  The `libstats-main` worktree of `main` went with #335's merge, so
  this checkout is all that remains on this machine. Open: L5's rows
  stay provisional until the pool design (old timer; one value applied); the Bernoulli-on-Binomial's-row
  dispatch finding is not acted on. #107's comment change in the three
  x86 files is covered by CI, dispatched on `66f8377` and green on
  every leg (Linux gcc-14 and clang-17, Windows clang-cl and MSVC,
  macOS); the push itself starts no run on this branch. Method for a quiet
  run here: screen locked, Backblaze paused by the user, the fourteen
  processes listed in `2026-11-24-m1-v300-cost/quiet_run.sh.txt`
  suspended for the run [user approves each sitting], gate at two 10 s
  windows under 8% ambient CPU. Next on M: nothing until the #156
  decision or the pool design asks for a run.
  **Prototype sitting done 2026-11-29** at `06bc3f1` (code `71f527a`, the
  even-range split; evidence on the prototype branch,
  `docs/bench-evidence/2026-11-29-m1-pool-proto/`, `1c706a2`). L1: 0
  warnings, NEON, 137/137. C, quiet (ambient 4.4–6.9% at the four starts,
  nineteen user processes suspended; Time Machine and a Spotlight pass cost
  two abandoned launches): **the 1.25× crossover at 2 ms is Poisson PDF
  12,500 (4 and 8 threads), LogNormal PDF 50,000 (both), Gamma CDF at or
  below 4,096**, K's gates; unlike K, **20 ms costs more than 2 ms here**
  (Poisson 15,000 at 4 and 20,000 at 8; LogNormal at 25,000 reads 1.00 and
  1.14). **8 threads against 4**: 1.2× faster on Gamma CDF at every size and
  gap, faster on Poisson only from 50,000 back to back and after 2 ms, slower
  after 20 ms below 50,000 on every row; LogNormal on 8 is level or slower
  below 50,000 at every gap. D, traced: **no stranded range on M** (every
  8-thread Gamma CDF cell one value, 67.5–69.9 ns at 20,000, 8 workers, at
  every gap). What paces the 8-thread call is the even split on heterogeneous
  cores: the four efficiency-core ranges end at 1,330–1,350 µs against
  800–850 for the performance cores (piece rates 520 and 316 ns per element),
  so the P cores idle for the last 40% of the call; a work-proportional
  split, or more ranges than threads, would read about 50 ns against 68
  (estimate). LogNormal 10,000 after a gap costs more with every added thread
  (2 ms: 5.6 → 7.0 ns from 4 to 8 threads; 20 ms: 5.9–6.5 → 9.4–10.2; back to
  back 4.7–5.0 at every count), the later workers starting 37–71 µs in with
  pieces at half speed. Follow-up, same sitting (`followup/`): round 1's
  three odd cells were one transient (re-run reads round 2's values);
  LogNormal's 15,000 reading is a plateau from 12,500 (3 of 4 workers after a
  2 ms gap), not a dip. No stop condition. Core placement: the probe cannot
  tell P from E; `powermetrics` cluster residency per process is recorded.
  Open on M: nothing until step 5. **E1 done 2026-12-01**
  (step 5's E1 entry; evidence on the prototype branch, `b2d5f29`). **E2
  stage 0 done 2026-12-02** (not owed; step 5's E2 entry): a sleeping
  caller moves the whole batch to the E cluster; QoS and parallel
  workgroups do not change that (same entry). **E2 stage 2 late-join
  control done 2026-12-04** (same entry; evidence on the prototype branch,
  `docs/bench-evidence/2026-12-04-m1-e2-join/`): neutral, every B rule
  level. The late join is decided as the base (2026-12-04). **E2 stage 2,
  the floor rules, done 2026-12-06** (same entry, M's line; evidence on the
  prototype branch, `docs/bench-evidence/2026-12-06-m1-e2-stage2/`): the
  late join's late return is macOS's; after a sleep the whole process is on
  the E cluster and a busy-cost floor under-wakes 8×. **Stage 2
  follow-ups, done 2026-12-07** (same entry, "Stage 2 follow-ups", M's
  line; `docs/bench-evidence/2026-12-07-m1-e2-followup/`): the spin makes
  the bound real but delays the first worker after a busy gap as a joining
  caller does, so it is no replacement on M; the E-cluster key is confirmed
  and `guided/F50rE` fits every state within 1.02–1.13. **Native checks
  of the pool job done 2026-12-07** (step 5's "Native-checks runbook", M's
  entry; `b29c824`). **E4 run 2026-12-10, stopped on one condition**
  (Poisson 100,000 after a 2 ms sleep, P ÷ V 1.25, 1.24; "E4 on M" under
  the E4 runbook; `docs/bench-evidence/2026-12-10-m1-e4/`); the woken-helper
  rerun met every expectation. **The stop did not reproduce** in the
  traced repeat of 2026-12-11 (0.56–0.64 in six rounds;
  `docs/bench-evidence/2026-12-11-m1-e4-cell/`), and the user amended the
  stop condition for sleeping gaps on Apple silicon: **E4 passes** [user,
  2026-12-11; final, since K's decision changed no library code]. Owed on
  M next: nothing for E4.
- **Z — Zen 4, AVX-512, Windows 11, clang-cl 22.1.3 and cl.exe 19.52**:
  **L1 done 2026-11-23** at `164cbce` (code `e4026b3`): 135/135 under
  both, backend `std::execution`; `test_concurrency_stress` passes
  natively under `cl.exe` (195 s). Not warning-free as found: clang-cl
  gave two `getenv` deprecation warnings in
  `tools/bench/sustained_timing.h` (`strategy_profile`, since
  `8c55bfc`), fixed with the leg (`bench_timing::envValue`, 0 warnings
  after); cl.exe's eight are Highway's own (`D9025`). **L2 done**: 26,882 rows, 200 self-checks, 0 contract violations
  under both; AVX-512 block regenerated from the clang-cl sweep. **L2b
  done**: `data/accuracy/allow_AVX-512.csv` (3,025 rows). Row gate
  against v2.5.0 on its grid: 26,301 rows, 707 values better, 74 worse,
  all in the classes K and M reported (#314's small-shape densities;
  Student-t at ν 39.9 and at large ν, Fisher-F survival, LogNormal
  quantile, Geometric pdf), none re-checked at higher precision here.
  Off-grid, seed 213: 11,278 scored, 60 skipped, 1 contract violation
  (#317); #316 is gone. 14 quantile rows at 115–474 ε are real, each
  reference rechecked at 130 digits: small shape with a deep tail
  (Student-t, Fisher-F, InverseGamma, Weibull), 117–620 ulps from the
  correctly rounded value; `main` returns the same bits on 10 of the
  14 and is worse on the other four, so none is the adoption's;
  #104's subject, stated there. **L3 done**:
  `b766e45` and `90d1bef` sweeps bit-identical on AVX-512. **L4 done
  2026-11-24**, quiet throughout (CPU 2–3% at every gate, clock probe
  127 ms, every process opted out of throttling): timing 14/14,
  `simd_verification` 140 pass; bench against `main` (`7069adc`), three
  passes, sustained timer: discrete pmfs 0.48–0.63×, `erf` 0.47×, batch
  CDF Poisson 2.0×, Binomial 3.0×, Beta 5.7×, Gamma 0.85×; scalar CDF
  3.8–13.7×, quantile 2.8–15.6× on the gamma and beta families;
  **Gaussian and LogNormal quantile 1.47× and 1.53× slower, where K
  read 0.82×**: the probit is now `corvus::erfcinv` on a one-element
  span, 106 ns here against 178 on K, and `main`'s scalar probit is
  3× faster here than on K (corvus #110's cost, on `erfcinv`). Three `strategy_profile --large`
  runs with `164cbce`'s profiler (sustained-v1), 81 min each, 3 of 81
  rows spread > 2×: bundle `2026-11-24T07-53-40Z_windows-x86_64_…`.
  **L5 derived and A/B'd; rows held** [user, 2026-11-24: hold every
  kAvx512 value, Erlang LogPDF included; reconsider if another
  machine's capture moves its table materially, since L1 is re-run
  then anyway]: the script
  proposes 34 kAvx512 values, 30 earlier (most 25k → 8192 or 10240);
  quiet ABAB: AUTO rows > 1.25× behind 35 → 15, 22 faster, 3 slower.
  PARALLEL wins at 8192, loses at 10000 and wins again from 25000 on
  most rows, so the 15 rows read as 10240 leave AUTO 1.3–1.6× behind at
  8192; and Cauchy LogPDF regresses 1.29× at 8192 through Student-t's
  row. Only one row has a 2× win below its value (Erlang LogPDF,
  75k, PARALLEL 0.46× at 50000); the gains are all in the 1.3–1.6×
  band. L1 on the proposed header (clang-cl): 135/135.
  `docs/bench-evidence/2026-11-24-zen4-threshold-rows/`. **L6 done
  2026-11-24**: bench stated on #156. **L7 done 2026-11-24**, quiet, same sitting:
  Gaussian's crossover is 50000 at gap 0 and 100000 at 2 ms and 20 ms;
  Poisson's is 10000 (the first size that forks) at every gap; plain and
  `--init` read the same. Forced PARALLEL costs 1.9× more per element at
  2 ms and 2.6× more at 20 ms (Gaussian, 50000); `--init` does not
  remove it; VECTORIZED also slows 1.1–1.2× at 20 ms.
  **`pool_wake_bench`, sleeping caller, idle burn and clocks done
  2026-11-24** at `3662ae7`, quiet
  (`docs/bench-evidence/2026-11-24-zen4-pool-wake/`; measurements 1, 2,
  3, 5, 6, 7, 8). Busy caller, thread pool: a late start only, +4–26 µs
  a call at 2 ms and +24–48 µs at 20 ms, work unchanged (K: 60–75 µs
  from 500 µs); `--init` does not remove it. Workers run 1.5× slower
  per element than the caller at every gap, gap 0 included: four
  logical processors boost to 130–144% of nominal and the other eight
  sit at 99%; nothing is ever parked. Sleeping caller: serial 1.5×
  slower (10.1 to 15.2 ns), the pool call 87–93 µs longer, and the
  polling pool does not help, unlike M. Idle burn 0.19 CPU-s per 10 s
  (I: 24.8). A 12-thread pool is 1.6–1.9× faster than the library's 6
  on the integer workload. **Driven directly,
  the work-stealing pool starts 13–15 ms after the submit for a busy
  caller** (its idle `sleep_for(100 µs)` runs to the 15.6 ms Windows
  timer tick); the batch API does not show it on Z, where forced
  WORK_STEALING reads as PARALLEL; cause confirmed and filed as #333.
  **For #156, 2026-11-24**, quiet
  (`docs/bench-evidence/2026-11-24-zen4-v300-msvc-and-scaling/`): the
  all-MSVC build (corvus at AVX2) against `main`: batch CDF Beta 13.0×
  and Binomial 6.1× (clang-cl 5.7× and 3.0×), scalar CDF up to 18.8×,
  quantile up to 19.4×. `corvus_scaling_bench` with `erfinv` and
  `erfcinv` added: a one-element call costs half a vector to a whole one
  (`erfinv` 130 ns against 15.5 per element at long spans), so a
  dispatch-only scalar entry recovers little; at the per-element rate
  Beta's CDF and Gamma's quantile would still be 2–3× above `main`.
  Stated on #156.
  `fit_gap_model.py` on L7: Poisson a
  factor (1.13 at 2 ms), Gaussian neither. Evidence:
  `docs/bench-evidence/2026-11-24-zen4-v300-l4/`,
  `docs/bench-evidence/2026-11-24-zen4-batch-gap/`. **L1 again
  2026-11-25** at `321ad02` (with #107), fresh builds in a standing
  worktree: 135/135 under clang-cl (0 warnings) and cl.exe (Highway's
  eight). Nothing owed on Z; L5 stays held.
  **corvus v1.2.1 sweep comparison done 2026-11-28** at `e80a546`,
  clang-cl, fresh builds against the v1.2.0 tag (`691db43`) and the
  fetched v1.2.1 (`77bd92b`): 0 warnings each; the two `accuracy_sweep`
  CSVs (26,882 rows) are byte-identical; at v1.2.1 correctness 135/135
  and `simd_verification` 140 pass. **Correction to the 2026-11-27
  quantile entry above**: its "v1.2.1" build took corvus from a local
  checkout of corvus `main` (`b089e83`, `v1.2.0-52`), which does not
  contain the v1.2.1 tag. The v1.2.1 figures there are corvus `main`'s.
  **Prototype sitting (step 4, part C) done 2026-11-28** on
  `proto/v3.0.0-pool-wake` (`974704a` code), clang-cl; L1 0 warnings,
  137/137, AVX-512; all runbook sizes rather than 10,000–25,000 alone.
  Evidence on the prototype branch,
  `docs/bench-evidence/2026-11-28-zen4-pool-proto/`. Better thread
  count: 6 at 10,000 back to back (1.15–1.39× on all three rows),
  level with a gap; 12 from 25,000 up on Poisson PDF and Gamma CDF
  (1.19–1.77×); LogNormal PDF back to back is level or better on 6 up
  to 100,000. The 1.25× crossover at 2 ms: Poisson PDF 10,000 and
  Gamma CDF 10,000 at either count; LogNormal PDF 25,000 at 12, 50,000
  at 6 (PARALLEL 1.7–1.9× slower than VECTORIZED at 10,000). No stop
  condition. **Modern Standby [decided, user, 2026-11-28]**: on Z the
  display turning off after the lock enters S0 Low Power Idle; a first
  attempt ran in it and was suspended for 48 minutes (discarded), and
  the 2026-11-27 run was in it too, unsuspended (this run reproduces it
  within 0.085). Z's rule now holds the display on and checks the log
  ("Rules on every machine"; `docs/VALIDATION_HISTORY.md`; fleet rule in
  standards WINDOWS-TOOLCHAIN §6, standards #7, merged 2026-11-28).
  **Open [user decides]**: whether to audit Z's earlier locked-screen
  records for standby (the System log reaches back only so far), and
  whether to re-measure the 2026-11-27 quantile figures at the v1.2.1
  tag or leave them with the correction above. The prototype worktree
  `libstats-proto-pool-wake` stays on Z for step 5: Release
  `build-clangcl/` at `a85ee31` library code (later commits add a test,
  the `pool_trace` tool and evidence only), 137/137. Z owes nothing in
  this round; parts C and D are done.
  **Session state, 2026-12-05.** The prototype worktree is at `1ce48d9`
  (dev merged at `98c194f`); `build-clangcl/` holds `731e039`
  library code (corvus v1.2.1), 137/137 plus the five
  `ThreadPoolSubmitBatch` tests. **The bounded wait and stage 2's floor
  rules, run script, Z launcher and analysis script are built and
  checked here** (`1c2eaee`, `1ce48d9`; "Stage 2 — where it stands and
  what each machine needs"). **Owed on Z: its own stage-2 run, last,
  after K, I and M** (the Z run line there). **Set up 2026-12-07**
  [DERIVED]: prototype pulled to `e4cf24f` (no library change since
  `731e039`; `build-clangcl/` current, 137/137 plus the five
  `ThreadPoolSubmitBatch` tests), probe built at `e4cf24f` warning-free
  but `getenv` (fixed since, `7adc6c7`), staged with `e2_floor_z.ps1` in
  `C:\Users\gdwol\Development\libstats-quiet-2026-12-07-floor`; launcher
  smoke 140 rows, all bit-identical. **Run done 2026-12-07** (Z's line
  under "Stage 2 — where it stands"; evidence `57104cc`, `1465a86`);
  nothing owed on Z for stage 2. **Owed on Z next: implement E2's
  decided rule in the prototype's library, then E3** ("Implementing the
  decided rule — who and in what order"). The WSL guest holds a Release
  `libstats.a` and the probe at `1c2eaee` (`~/bound-*`), disposable.
- **K — Kaby Lake, AVX2, macOS, AppleClang 15**: L1 done 2026-11-21 at
  the commit that carries this line: Release build warning-free, AVX2
  with FMA, 135/135, backend GCD. L1 found one defect at `cfbb992`:
  Poisson's WORK_STEALING batch CDF called `pool.waitForAll()` (#180's
  fix undone by the port, `30479d9`), which
  `ConcurrencyStress_Poisson.WorkStealingCrossWaiting` fails 10 of 10
  here and skips on every other machine and CI leg. Fixed on this branch;
  **no result changes, so no leg re-runs L2**. The same commit pair
  removes an AppleClang warning in `tools/accuracy_sweep.cpp`. CI green
  on `09c7ea0` (run 44959041879).
  **L2 done** at `09c7ea0`: 26,882 rows, 200 self-checks, 0 contract
  violations; AVX2 block regenerated. **L2b done**:
  `data/accuracy/allow_AVX2.csv` (3,037 rows). Row gate against v2.5.0
  on its grid: 26,301 rows, 912 values better, 102 worse; 83 are
  small-shape densities (#314) and the other 19 are rounding changes
  amplified by ill-conditioned formulas, each reference checked at 80
  digits (detail on #314, including the Student-t log normaliser at
  large ν, 20.7 ulp at ν = 1e18 against 11.4 on v2.5.0). Off-grid, seed
  213: 11,196 scored, 141 skipped, 2 contract violations, both known
  (#316, #317). Fisher-F pdf at 1,295 ε, shapes (21490, 9667),
  **examined 2026-11-24**: `main` returns the same bits; the log density
  is good to 1–15 ε relative and the pdf is its exponential 20 standard
  deviations from the mode (logpdf −416), so the pdf's relative error is
  the log density's absolute error (2.9e-13). Conditioning, not a
  regression or a wrong branch. **L3 done**: `b766e45` and `90d1bef` sweeps bit-identical on
  AVX2. Working files are in `../libstats-kleg/` (local). **L4 done
  2026-11-22** at `255e1fe` (code `ec8cdc9`), quiet (every item started
  below a 1-minute load of 2.0), on AC, screen locked: bundle
  `data/profiles/dispatcher/2026-11-22T00-28-35Z_darwin-x86_64_…_sha-255e1fe`
  (three `--large` runs of 40 min, timing tests 14/14,
  `simd_verification` all pass). **Its profiler is `255e1fe`'s, before
  `8c55bfc`**, so rows derived from it are provisional. Against kAvx2:
  66 ok, 9 DIFF, all on commented rows; the derivation proposes three
  values (Bernoulli CDF 4096→8192, Beta LogPDF 8192→25k, Logistic LogPDF
  25k→8192), not applied, no A/B run. Dev against `main`, same sitting,
  old timer (`docs/bench-evidence/2026-11-22-kabylake-v300-cost/`):
  densities level or faster; batch CDF Gamma 1.7×, Poisson 3.5×, Binomial
  4.8×, Beta 8.2×; scalar CDF up to 17.4× (Beta), quantile up to 16.5×
  (Beta). Re-run 2026-11-23 with the sustained timer (`sustained/` there): the
  ratios hold within 6% (`erf` 0.73× is real here). **L6 done 2026-11-23**: stated
  on #156. L5 held on the pool design. **L7 done 2026-11-23** at `c6ae2b9`,
  quiet (`docs/bench-evidence/2026-11-23-kabylake-batch-gap/`).
  Crossover at gap 0 / 2 ms / 20 ms, plain run: Poisson 4096 / 10,000 /
  25,000, Gaussian 50,000 / 50,000 / 100,000. `--init` run: Poisson 4096
  and Gaussian 50,000 at every gap. So the crossover moves with the gap
  when only the thread pool exists. Forced PARALLEL after `--init` is
  faster only with a gap (up to 2× at 2–20 ms) and 1.3–1.5× slower back
  to back, the opposite of I; VECTORIZED is 9% slower. **AUTO (work
  stealing) against forced PARALLEL, `--init` run**: faster back to back
  (0.52–0.82), slower with any gap below 25,000 for Poisson (1.1–1.9×)
  and at 50,000–100,000 for Gaussian (1.2–1.7×), faster at every gap
  from 25,000 (Poisson). Unlike I: Gaussian VECTORIZED at 4096 doubles
  (2.3 to 4.6 ns/element) at gaps of 2 ms and up in both pool states;
  cause not measured. **2026-11-24 at `164cbce`** (`main` merged, with
  #324), rebuilt warning-free, 135/135: measurements 4 to 8 of "Pool
  wake-up and batch spacing" done on K, quiet (results under each item;
  `docs/bench-evidence/2026-11-24-kabylake-{pool-threads,batch-gap-rows,gap-controls}/`);
  #47's AppleClang validation and the Fisher-F row done (below and
  above). E2 stage 2 and its follow-ups are done (2026-12-06/07).
  **Native checks done 2026-12-07** (step 5's "Native-checks runbook",
  K's entry; `efeebea`). **E4 run 2026-12-10 at `d90f8e6`: stopped**
  (LogNormal PDF at 4,096 and 10,000 after a gap; "E4 on K" under the E4
  runbook; evidence `97e75ae`). **E4 done** [user, 2026-12-12; "E4 on K"]. Owed on K next:
  L5, held on the pool design. v2.5.1's legs on
  K are reported on `main` (#331).

### What every leg produces

| Step | Output | Committed as |
|---|---|---|
| L1 native correctness | warning-free Release build; `system_inspector --quick`; correctness suite count; the backend `test_parallel_backend_selection` reports | status line |
| L2 accuracy sweep and block | this ISA's block in `docs/ACCURACY_CHARACTERIZATION.md`, 0 contract violations | `docs(accuracy): regenerate <ISA> block at <sha>` |
| L2b row gate and off-grid sweep | `data/accuracy/allow_<ISA>.csv`; a list of off-grid findings | the allowlist; findings filed as issues |
| L3 prototype bit-identity | sweep at `90d1bef` identical to sweep at `b766e45` | status line |
| L4 quiet session | timing tests, `simd_verification`, `tools/bench` dev against `main`, three `strategy_profile --large` runs | bundle under `data/profiles/dispatcher/`; bench evidence under `docs/bench-evidence/` |
| L5 threshold rows | this tier's rows in `dispatch_thresholds.h`, settled by `table_ab_bench` | header, script and bundle together |
| L6 report | bench numbers stated on #156; status line updated | — |
| L7 batch-gap check | three `batch_gap_bench` runs (plain, `--init`, `--init --auto`); the crossovers by gap in the status line | `docs/bench-evidence/<date>-<machine>-batch-gap/` |

### Rules on every machine

The rules that hold in every session are in AGENTS.md (Testing,
Platform-Specific Notes) and the global rules: signed commits made only
when asked, Release builds for every number, a guard shown to fail
first, the quiet-load thresholds, the Mac sandbox. These are the ones
the legs add:

- **Commit only your own**: your tier's rows in `dispatch_thresholds.h`,
  your `isa=` block, your `allow_<ISA>.csv`, your bundle and evidence
  directories (L7's included), your status line here. `git pull --rebase` before every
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
-G Ninja`, or the Windows presets in AGENTS.md); expect no warnings. Run
`system_inspector --quick` and record the tier. Run
`ctest -LE "timing|benchmark"`; the count is 135 on Linux and may differ
by platform. Record what `test_parallel_backend_selection` selects: GCD
on the Macs, `std::execution` on Windows, and on Linux `std::execution`
with TBB or pthreads without. On the Macs this is the first native run of
the #179 change.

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
sweep".
1. Row gate against v2.5.0, on the same inputs: build `v2.5.0` beside
   the checkout, sweep it, then sweep this branch with `--grid-from` that
   CSV, and score with `--baseline` the v2.5.0 rows. Two builds sweep
   neighbouring doubles otherwise, and the comparison is not row for row.
   Expected here: about 1,100 values better; the worse ones are densities
   below shape 20 (#314). Anything else worse is a stop-and-report.
2. Write this ISA's allowlist with `--allow-out
   data/accuracy/allow_<ISA>.csv` from the L2 sweep.
3. Off-grid: `accuracy_sweep offgrid.csv --offgrid` (default seed 213),
   then the oracle with `--no-doc --row-timeout 20 --budget 4`. Known on
   AVX: #316 (Cauchy quantile), #317 (Fisher-F at subnormal x), #318
   (TruncatedNormal narrow-window density). Report anything else.
   Known oracle gap: 120 NegativeBinomial survival rows exceed the time
   limit and are not scored.

**L3 — prototype bit-identity.** The batch-CDF span routing and the
integer `lgamma` table (`23f6fb3`, merge `90d1bef`) must not change a
bit. Build `b766e45` and `90d1bef` Release, run each one's
`accuracy_sweep`, and `diff` the two CSVs past the banner lines: expect
no difference. Record the batch timings the bench in L4 gives for the
discrete PMFs and the incomplete gamma and beta CDFs. The `PROTOTYPE`
tags came out on 2026-11-24, once M, Z and K had all reported
bit-identity (comments only: `src/math_utils.cpp`,
`src/negative_binomial.cpp`, `include/libstats/core/math_utils.h`).

**L4 — quiet session**, last on each machine, one sitting:
1. `ctest -j1 -L timing` (Z: launch each binary directly).
2. `tools/simd_verification`.
3. `tools/bench/distributions_bench.cpp` and `elementary_bench.cpp`,
   each built against a `main` build and against this branch with the
   library's own flags, run alternately, three passes. Build lines:
   `tools/bench/README.md`. This is the machine's number for #156.
4. Three `strategy_profile --large -o strategy_profile_run<i>.csv` runs.
5. Bundle as `data/profiles/dispatcher/README.md` describes
   (`metadata.json`, `manifest.txt` with the conditions and the spread,
   the three CSVs, `sustained_crossovers.txt`, logs).

**L5 — threshold rows.** Every table is stale: the adoption changed
kernel costs on every tier, and #311 changed them again on CPUs without
FMA. Derive this tier's rows from the L4 bundle with
`scripts/derive_threshold_rows.py` (recipe in the dispatcher README; its
`TABLES` entry for your tier must point at the new bundle), then settle
them with `tools/bench/table_ab_bench.cpp`, old table against new, run
old, new, old, new. Rules [user, 2026-10-14, still in force]: a candidate
at the machine's fork threshold is not a measured crossover; skip a row
whose three runs spread more than 2× unless its maximum still clears the
table by more than one grid step; per-row override comments stay unless
the comment is stale. Then L1 again. Tier ownership: kAvx512 is Z's
(clang-cl), kNeon is M's, kAvx2 is K's, **kAvx is I's** [user,
2026-11-19: native values from the only silicon whose native tier is
AVX; on I a candidate of 6144 stays 6144 where PARALLEL is behind at
4096]. kSse2 delegates to kAvx.

**L6 — report.** State the bench result on #156 and update your status
line. Do not decide #156's gates; that follows all four machines.

**L7 — batch-gap check** [user, 2026-11-22]. Independent of L1–L6: run
it in the L4 sitting if that is still ahead, otherwise in a short quiet
sitting of its own. It changes no code and decides nothing; it measures
whether this machine's V→P crossover moves when batches stop arriving
back to back, which is what the pool design waits on.
1. Build `tools/bench/batch_gap_bench.cpp` against this branch with the
   library's own flags, as the L4 benches are built
   (`tools/bench/README.md`). One binary; no `main` build needed.
   It has been compiled only with GCC 13 so far (against this branch and
   against `main`), and CI does not build `tools/bench`: if AppleClang,
   clang-cl or cl.exe rejects it, report the error; a portability fix to
   the bench itself is yours to make and commit.
2. On a quiet machine, under the same rules as L4 (Z: throttling
   opt-out, launch the binary yourself, one discarded pass first; Macs:
   outside the sandbox), run three times, each its own process:
   `batch_gap_bench > gap_plain.csv`,
   `batch_gap_bench --init > gap_init.csv`,
   `batch_gap_bench --init --auto > gap_init_auto.csv`.
   Three to five minutes each. Keep the default busy gap; `--sleep` is
   not asked for (Windows cannot sleep for 50 µs).
3. Commit the three CSVs with a README (machine, commit, compiler,
   conditions, load) under
   `docs/bench-evidence/<date>-<machine>-batch-gap/`.
4. In your status line state, for Poisson and for Gaussian, the
   crossover the `#` lines give at gap 0, 2 ms and 20 ms, in the plain
   run and in the `--init` run. That answers the two questions:
   does the crossover move with the gap, and is forced PARALLEL faster
   at the same gap once `--init` has started the work-stealing pool.
   **K also**: at each gap, is the AUTO column (work stealing there)
   faster than forced PARALLEL in the `--init` run.
5. If the numbers look unlike anything described below, say so and stop:
   the bench shows that a gap matters, not why, and a machine may have a
   different cause (M: woken workers on efficiency cores; Z: core
   parking). A per-machine trace is the follow-up, on the user's word.

### Machine-specific items

- **M**: #107 (one trig table; the change is on the NEON side) was done
  here on 2026-11-24, the NEON object byte-identical before and after;
  the three x86 files change in a comment only. #47 needs nothing further from M: K's AppleClang
  validation closed it (2026-11-24), and M's NEON block and its 135/135
  with the entropy guard cover this machine; the "≤ 1.7 ulp" once asked
  here does not hold at every point on either tree (K's item below).
  #156's original numbers are from this
  machine: `gamma_p` 272 and `beta_p` 823 ns per element against targets
  of 40 and 30 that corvus's accuracy contract puts out of reach.
- **Z**: clang-cl is the performance build and supplies kAvx512; cl.exe
  is the correctness build. CI's cl.exe leg excludes
  `test_concurrency_stress` (starvation at cl.exe-built corvus speed);
  say whether it passes natively. A capped-tier leg
  (`LIBSTATS_MAX_SIMD_TIER`) is optional.
  **WSL2 guest on Z [reference, 2026-11-30; set up in another session,
  nothing run on it here]**: distro `Ubuntu-26.04` (WSL 3.0.5), repos
  under `~/Development` (the libstats clone is on `main`; check out the
  branch first). GCC 15.2, Clang/clang-tidy/lld 23.1.7, CMake 4.2.3,
  Ninja, ccache, TBB 2022.3, GTest 1.17, Highway 1.3, valgrind 3.26
  (helgrind, drd), perf 7.0 (user-space counters; `perf sched` needs
  `kernel.perf_event_paranoid=1`), libomp-23. `main` built warning-free
  with GCC, `release` preset, 148/148, SIMD to AVX-512. Run from Windows
  as `wsl -d Ubuntu-26.04 -- bash -c '…'`, multi-line work in a script
  file (`wsl.exe` expands `$variables` first). Signing and SSH go
  through the Windows YubiKey agent. **Build with `--parallel 4`**: the
  guest has about 7.5 GB, and a 12-job ThreadSanitizer build of libstats
  exhausted it and hung the guest (2026-12-02; `wsl --terminate` recovers
  it). **Good for**: Linux code paths
  (futex wait/notify, EEVDF wake and migration), ThreadSanitizer with
  Clang 23, helgrind/drd, before/after comparisons inside the guest.
  **Not for**: Linux scheduling against Zen 4 power stepping. The guest
  has no cpufreq, amd_pstate, EPP, CPPC ranking or cpuidle driver;
  Windows sets clocks and C-states for the whole VM, and Hyper-V places
  the 12 vCPUs on physical cores, so wake latency includes vCPU wake and
  host C-state exit and Linux pinning does not pin a core. Label its
  timings "WSL2 guest", on AC under the same plan, never as bare-metal
  Linux and never as threshold data. That question needs Ubuntu booted
  on Z from external media (`amd_pstate` status, EPP `performance`
  against `balance_power`, `perf sched`, `turbostat`); not planned.
- **K**: the only hyper-threaded macOS machine, so the only one where
  AUTO reached WORK_STEALING (before `6c31612` on this branch). #47's AppleClang validation applies here
  too. **Done on K 2026-11-24** at `164cbce`, 996 points against mpmath:
  pdf and logpdf are bit-identical to `main`'s (v2.5.0's `8672a3a` had
  already taken the density off the Tier 2 normaliser); what the branch
  fixes on AppleClang is `getEntropy()`, 1.5e-11 to 2.1e-5 off on `main`
  for κ from 0.01 to 44 and within 1.2e-14 here. `main`'s values miss
  `DH2_M1_VonMisesEntropy`'s 1e-13 at four of its rows, so the guard
  fails on the unfixed state. "≤ 1.7 ulp" does not hold at every point
  in ulps of the result (pdf 177 at κ = 100, logpdf 9.5 at its zero
  crossing), on both trees alike: conditioning. Stated on #47.
- **I**: after the capture, assemble the bundle, derive kAvx, write the
  table and the documentation column #291 asks for, regenerate the AVX
  block, and state the bench on #156. Unverified here: that mixing
  libstats' VEX code with corvus's non-VEX SSE4 kernels costs nothing on
  this CPU (check `other_assists.avx_to_sse` with `perf stat` if the
  bench reads oddly).

### #156 — decided [user, 2026-11-25]

All four machines measured both items below, and the decision is on the
issue (comment of 2026-11-25):

1. **The cost is accepted for v3.0.0.** Against `main`, across the four
   machines: batch CDF 0.67–12.4×, scalar CDF 3.5–14.4×, quantile
   2.0–15.6× on the gamma, beta, poisson, student_t and binomial
   families; up to 19× on the all-MSVC build. The batch API is the fast
   path.
2. **No local fast path.** Keeping v2.5.x cores for scalar calls would
   bring back the defects the adoption fixes and make scalar and batch
   disagree.
3. **The gate is a regression guard, not a target.** The NEON targets
   named below are withdrawn. Each tier's figures on #156 are the
   v3.0.0 baseline; a later change may not worsen a cell by more than
   1.25×.
4. **The release documents state the cost** per route and tier, and
   advise the batch API for bulk work and clang-cl on Windows.
5. **Follow-ups in v3.1.0:** #338 (a batch quantile for the
   corvus-backed inverses) and #339 (corvus scalar code paths; corvus
   v1.3.0's recover no speed, so #339 closes with the wrapper change).

#156 is labelled `fixed-on-branch` and closes with the release. What
follows is the record of what was asked of each machine.


The gate on #156 was set on M as absolute NEON targets (`gamma_p` ≤ 40
and `beta_p` ≤ 30 ns per element at batch, a single-lane call ≤ 250 ns).
corvus's comment of 2026-10-30 says they cannot be met under its accuracy
contract, so the gate is re-baselined here, and the decision is whether
the measured cost is accepted or some routes keep a local fast path. Two
measurements feed it. Both are quiet runs under the leg rules above.

**A — the bench against `main`.** `tools/bench/distributions_bench.cpp`
and `elementary_bench.cpp` from this branch's tip, built with the
library's own flags against a Release build of `main`'s tip and one of
this branch (`tools/bench/README.md`). Three passes, `main` first on
passes 1 and 3 and this branch first on pass 2. The benches must be
`8c55bfc` or later (the sustained timer, #320). State the result on
#156 as the other machines have: ns per element, median of three,
`main` → dev with the ratio, for batch CDF, scalar CDF and quantile of
gamma, beta, poisson, student_t and binomial, and what moved elsewhere.
Evidence under `docs/bench-evidence/<date>-<machine>-…/`.

**B — corvus per call against span length.**
`tools/bench/corvus_scaling_bench.cpp` at `4db8257` or later (it gained
`erfinv` and `erfcinv` columns), built against this branch's corvus;
three passes. Record the tier it prints on its first line. It tells
whether a one-element call costs a whole vector, which decides what a
scalar entry point could recover. Z reads half a vector to a whole one
at 8 lanes; a 2-lane tier may read differently, which is why M and I
matter here.

| Machine | A — bench against `main` | B — per-call scaling |
|---|---|---|
| **M** (NEON) | **Done 2026-11-24** at `92ec8e1`, quiet, sustained timer (`docs/bench-evidence/2026-11-24-m1-v300-cost/`): batch CDF Gamma 2.5×, Poisson 5.1×, Binomial 6.6×, Beta 12.4×; scalar CDF up to 14.4×, quantile up to 12.5× (both Beta). Stated on #156. | **Done 2026-11-24**, same sitting, tier NEON: a one-element call costs a whole 2-lane vector for `erf`, `exp`, `lgamma` and `beta_p`, half of one for `gamma_p` and `gamma_p_inv`; 1.3–2.0 elements at the long-span rate. A scalar entry point recovers 1.3–1.6× at most. Stated on #156. |
| **I** (AVX) | **Done 2026-11-24** at `92ec8e1`, quiet, sustained timer (`docs/bench-evidence/2026-11-24-ivybridge-v300-bench-scaling-pool/`): batch CDF 3.4–7.0× for gamma, beta, poisson and binomial and 0.67× for student_t; scalar CDF 4.0–9.8×; quantile 2.0–11.4×. Replaces the statement of 2026-11-22. Stated on #156. | **Done 2026-11-24**, same sitting, tier SSE4 (2 lanes): a whole vector per one-element call for `erf` and `exp`; 1.3–1.9 elements at the long-span rate for the costly kernels, against K's 2.2–3.5. At that rate Gamma's scalar CDF, Beta's scalar CDF and Gamma's quantile would still be 3.7×, 6.3× and 8.7× above `main`. Stated on #156. |
| **K** (AVX2) | Done: the sustained re-run of 2026-11-23, stated on #156. | **Done 2026-11-24** at `d23d353`, quiet, tier AVX2 (`docs/bench-evidence/2026-11-24-kabylake-corvus-scaling/`): a one-element call costs a whole 4-lane vector for `erf`, `exp`, `gamma_p` and `beta_p` and 0.5–0.8 of one for the rest; 2.2–3.5 elements at the long-span rate for the costly kernels. At that rate Beta's scalar CDF and Gamma's quantile would still be 6× and 3.7× above `main`. Stated on #156. |
| **Z** (AVX-512) | Done 2026-11-24, clang-cl and all-MSVC, both stated. | Done 2026-11-24, both compilers. |

All of it is in: the decision has what it asked for. B on M and I, the
two 2-lane tiers, reads alike (1.3–2.0 and 1.3–1.9 elements per
one-element call).

### After the legs

1. Open the dev-branch PR once one other leg is complete.
2. Remove the `PROTOTYPE` tags once all three have reported L3. **Done
   2026-11-24** [user].
3. #156: decided 2026-11-25 (the section above).
   The pool design: decided 2026-11-25 ("Pool design — decided"), which
   carries the order of work: prototype, guards, stress and
   ThreadSanitizer, one measurement sitting per machine, then the table
   capture, L1 on every machine, and L2 again on I, K and M, which they
   owe for #326 ("where it stands", "Three accuracy blocks").
4. Performance-measurement audit [OPEN, 2026-12-04]: check the benchmarks
   and timing tools against each rule of
   [PERFORMANCE-MEASUREMENT.md](https://github.com/OldCrow/standards/blob/main/PERFORMANCE-MEASUREMENT.md),
   record here where libstats stands, then name the standard in the
   AGENTS.md reading map; from then it binds this repo. It comes before
   step 3's table capture and before step 5 states any timing: the
   sittings already in go into the release docs only where they meet
   the rules, and are taken again where they do not.
   **Rules 9 and 10 [standards `e55e631`, 2026-12-17]** came from this
   repo's K incident and bind libstats now: `test_code_layout` follows
   both. The capture and A/B tools now follow rule 10 [user,
   2026-12-17: "record clock first"]: every cell carries a
   reference-clock sample (`RefStep_ns`, `ref_step_ns`;
   `tools/bench/sustained_timing.h`), and `scripts/check_run_clock.py`
   flags a run whose median sample differs from the others' by more
   than 3%, a run taken at another clock state (on K, 3.49 against
   3.89 GHz, about 12%). Bundles before this have no such column.
5. Release docs: version 2.5.1 → 3.0.0, `CHANGELOG.md`,
   `docs/VALIDATION_HISTORY.md` (matrix, costs, the threshold tables),
   `MIGRATION_GUIDE.md`, README and AGENTS status lines. Also
   [2026-12-09]: `docs/BUILD_SYSTEM_GUIDE.md` says
   `LIBSTATS_MAX_SIMD_TIER` caps "arithmetic kernels only", but `exp`,
   `log`, `pow`, `sin` and `cos` are libstats kernels and are capped;
   only x86 `erf` and the special functions follow corvus's tier.
   `libstats.h:15` says "Zero external dependencies" (#343).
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
6. Release: PR to `main` closing every issue labelled
   `fixed-on-branch`; CI green; signed tag; GitHub release; close the
   milestone. Then pylibstats and libhmm (Cross-Repo).

## State of the v3.0.0 issues [DERIVED, 2026-11-24]

Milestone #6: 48 open, 3 closed (#312; #266 and #272 as split); the 11
pulled in on 2026-12-24 are under "Way ahead to v3.0.0". Issues stay open until this
branch reaches `main`; `fixed-on-branch` marks the ones that are fixed
and guarded here, each with a status comment.

- **Labelled `fixed-on-branch` (29):** #47, #103, #104, #107, #108,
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
- **Wait on other machines or the pool design (2):** #52 (timings and
  rows stated per tier; done for I) and #291 (kAvx derived; provisional
  until the pool design).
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
- **Pool design, decided 2026-11-25, in progress on `proto/v3.0.0-pool-wake` (2):** #323 (slice
  arithmetic, corrected 2026-11-22) and #333 (no wake-up on submit; a
  timer tick on Windows). Both in v3.0.0.
- **Include cleanup, filed 2026-12-09 [user], not started (2):** #343
  and #344, from an outside read of the dependency graph, each item
  checked here by removing the include in a scratch copy
  (`c++ -fsyntax-only`, GCC, AVX; tests and tools not compiled).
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
  - **When [proposed, user decides]**: with or right after the
    WORK_STEALING removal, which edits the same headers, and before step
    7's capture, whose L1 on every machine covers it. Include-only, so
    the proof is a sweep with no row moved on one tier.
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

Filed from this work into the patch milestone: #314, #315, #316, #317,
#318, #319, #334. Small and unfiled:
- `scripts/analyze_crossovers.py` reports Uniform and NegBinomial as "not
  in table" (a wrapped row; a name mismatch). The derive script reads both.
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
- **No PR for the dev branch** until one other machine has run its leg
  [user, 2026-11-18].
- **Placement [user, 2026-11-19].** A fix that applies to `main` goes to
  `main` first, then `main` is merged into the dev branch. clang-cl work
  stays on the dev branch: clang-cl is needed only because of corvus and
  Highway under MSVC.
- **A fetched corvus builds as Release and uninstrumented** whatever
  libstats' configuration [user, 2026-10-25]. Instrumenting the
  dependency is noise, and corvus at -O0 starves the concurrency tests.
- **CI budgets [user, 2026-10-26; re-measured 2026-11-18].** Coverage 30
  minutes with the suite whole. cl.exe leg 40 minutes, all four Highway
  tiers, `test_snapshot_consistency` in, `test_concurrency_stress` out
  (it starves at cl.exe-built corvus speed; it runs on every other leg).
  If a slow runner pushes that leg at its budget, the snapshot test is
  the first thing to take out again.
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
  v3.0.0 carries only the selection fixes (#179); the rest is #319.
- **#156's gates** were to be decided after every machine had post-bump
  numbers [user, 2026-11-18]; see "#156 — decided".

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
Last reconciled against live GitHub state: 2026-12-24 (milestones and
counts).
- GitHub is the collaborator-facing source for issues and milestones;
  this file is the agent-facing state. When creating, closing, retitling
  or moving an issue or milestone, update this file in the same change.
- Re-check when a task reads or changes the backlog, or after 7 days.

## GitHub Milestones [DERIVED]
Closed: #1 v2.2.0, #5 v2.3.0, #7 v2.3.1, #2 v2.4.0, #9 v2.4.1, #10 v2.5.0
(released 2026-10-16). Milestone numbers do not sort in version order.

- **#6 v3.0.0 — corvus adoption** (48 open, 3 closed): itemized in "State
  of the v3.0.0 issues" above.
- **#8 Accuracy, contracts & kernel hygiene patch** (24 open, 10 closed),
  a v3.0.x:
  - Accuracy: #215, #243, #244, #245, #246, #249, #250, #263, #273, #277,
    #318, #334. #245 may already be fixed (`cd9a2ab`);
    check before working it. #244's "exact path" premise looks wrong.
    (#316 closed 2026-11-24.)
  - Oracle and test tooling: #259, #260, #261.
  - Concurrency: #182, #217.
  - Contracts, API and docs: #253, #269. (#268 closed 2026-11-24.)
  - Cleanup and CI: #114, #152, #218, #219, #349.
- **#11 v3.1.0 — Call paths** (3 open; created 2026-12-24): #338 (a batch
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

## Pool wake-up and batch spacing [OPEN; found 2026-11-22, Ivy Bridge]

Found while fixing the profiler (#320). Every figure here is from one
machine in use and is **indicative**: it says where to look, and L7 is
what measures it. Nothing below is filed or posted yet.

**What was found on I (AVX, Linux `schedutil`, 4 cores / 8 threads).**
- When the thread pool's workers sleep between short parallel sections,
  the whole package settles at its lowest clock (about 1.2 of 3.5 GHz)
  and stays there while the pattern lasts. Forced PARALLEL is then two to
  three times slower, and slower than VECTORIZED, at the sizes where the
  slices divide unevenly over four workers (5120, 6144, 7168, 10000);
  8192 and sizes from 10240 up were unaffected back to back.
- **The profiler never saw it.** The tools call
  `initialize_performance_systems()`, which starts the work-stealing
  pool, and that pool's idle workers poll (ten yields, then a 100 µs
  sleep; `src/work_stealing_pool.cpp`). The polling keeps the cores
  awake. So every table was measured with the cores held awake.
- **The polling has a cost of its own**: an idle initialised process
  burns over two cores, and serial VECTORIZED work beside it runs about
  12% slower. Same code on `main`.
- **Batch spacing decides the crossover.** With the workers awake (back
  to back, or the polling pool alive) PARALLEL wins from 4096 or below
  on Poisson PDF. With 2 ms of serial work between batches and no
  polling pool, it wins only from 100,000–200,000.
- A worker spin of 50 µs before sleeping removes the back-to-back
  slowdown and nothing else: it covers gaps up to about its own length
  (a 3 ms spin covered 2 ms gaps, partly 5 ms, not 20 ms).
- This corrects earlier notes: the "slow sizes" read off #323 and the
  "erratic between 4096 and 10000" readings on #320 and #291 were mostly
  this low-clock state. The ceil(slices / threads) cost of #323 is real
  but modest (Gamma CDF P/V 0.32 at 4 slices, 0.41 at 5, 0.30 at 7).
  Those issues, the kAvx evidence README and the `PROVISIONAL` comment
  still carry the old reading; corrections wait on the user's word.

**Not known.** Whether this is general or a property of this CPU and
governor; whether Zen 4 and Apple Silicon have it, or a different
problem with the same symptom; and whether work stealing's wins on K
(up to 7:1, the reason AUTO selects it there) are the polling keeping
cores awake rather than the stealing. L7 answers the first and third and
shows whether the second needs a trace.

**User's positions** [user, 2026-11-22; the back-port is withdrawn
2026-11-25, "Pool design — decided"]: which spacing is the primary
use cannot be known, it depends on the caller; the idle burn should go
in v2.5.x or v2.6.x if the fix is cheap, and v3.0.0 is the line it must
not cross.

**Options** (decided 2026-11-25, "Pool design — decided" below: 2 for
v3.0.0, 4 in v3.1.x, 1 and 3 rejected):
1. Keep the polling pool, add the short spin: thresholds hold for both
   spacings, back-to-back gains 12–18%, the idle burn stays.
2. Remove the polling and set thresholds for sleeping workers: no burn,
   never slower than VECTORIZED, streams lose their speedup below about
   100,000.
3. A spin of milliseconds: moves the cliff to the spin length, at the
   price of every worker spinning that long after each batch.
4. Two thresholds chosen by pool state: the low one while the workers
   are still spinning, the high one once they sleep. No burn and right
   for both spacings; costs a second threshold per row (or a factor per
   architecture) and a profiler mode for spaced batches. Favoured by the
   analysis if L7 shows the spread on more than one machine.

**Was held on I, never pushed; stash, branch and build removed
2026-12-05**: a branch from `main` with the portable 50 µs
spin, `initialize_performance_systems()` starting the work-stealing pool
only where AUTO selects it, and a guard (an idle initialised process
burns no CPU; fails on unfixed `main`, passes fixed). The second part
must not land alone: without the polling pool an initialised caller
with spaced batches is about 2.5× slower at 10,000. The kAvx re-capture
waits on the design. **Disposition [DERIVED from the decision below]:**
the guard is reused; the spin is dropped; the conditional start is
superseded by the wake-up on submit.

### Pool design — decided [user, 2026-11-25]

From the four L7 results and Z's `pool_wake_bench` run.

**Decided.**
- **The idle burn goes in v3.0.0**: the work-stealing pool gets a real
  wake-up on submit (#333) and its idle workers sleep.
- **Not back-ported to v2.5.x.** The fix is small in code and large in
  effect: it removes the clock-holding that v2.5 callers on Linux and
  macOS get from the polling. This replaces the 2026-11-22 position.
- **Thresholds are set for sleeping workers** (option 2): AUTO never
  picks PARALLEL where it is slower than VECTORIZED for a spaced caller.
  Back-to-back streams lose speedup below the new thresholds.
- **AUTO stops selecting work stealing.** The pool stays available on
  request.
- **Two thresholds by pool state, or a time-based gate** (option 4), is
  v3.1.x work, investigated and decided with #307.
- **No spin** (options 1 and 3).
- **Slice arithmetic (#323) goes in v3.0.0**, in the same change. It
  alters PARALLEL's time at every size between 4 and about 12 slices, so
  it must land before the tables are captured or they are captured twice.
- **A "keep warm" opt-in** for callers who block between batches is a
  v3.1.x candidate, not a commitment. v3.0.0 states the change in the
  migration guide: after a blocking gap on macOS the first milliseconds
  run about 3× slower, serial code included.

**Open, each waiting on a measurement.**
- **Thread count on hyper-threaded machines.** Coupled to retiring work
  stealing: on K its win at large sizes is its eight threads (508–574 µs
  against 847–870 µs for four at 204,800). With the pool at physical
  cores, large batches there get about 1.6× slower. Measure first.
- **What "conservative" means** [user, 2026-11-25: accepted as the
  initial definition, reassessed after the measurements]: crossover
  measured at a 2 ms busy gap, PARALLEL chosen only where it is at least
  1.25× faster than VECTORIZED (the #156 margin).
  **Measured under the clock policy the machine runs by default**
  [user, 2026-11-29]: a caller cannot change the governor, so on I the
  crossovers are `schedutil`'s, not `performance`'s. I's `performance`
  run separates the governor's cost from the wake-up; it is not a
  source for kAvx. The cost of this, accepted with the definition: a
  table is per SIMD tier, not per clock policy, so a machine of the
  same tier under a kinder policy (a server on `performance`, a guest
  whose host sets the clock) gets I's gates and gives up PARALLEL
  between 4,096–12,500 and 25,000–200,000 on the cheap rows. Getting
  that back is the v3.1.x work on thresholds by pool state or time.
- **AVX2 under Linux is unmeasured.** Tables are per SIMD tier; the
  effect follows the operating system and its governor. kAvx2 comes from
  K under macOS and serves every AVX2 Linux machine. A virtual machine
  does not close this: the host sets the clock and schedules the virtual
  CPUs, so the guest's governor is not what gets measured (WSL2 on Z is
  the same). What can: (a) K capped to the AVX tier against I, same
  tier, two operating systems, different CPUs; (b) K or Z booted into
  Linux from external media, Z capped to AVX2. Neither is planned; if
  none is run, the release notes state the gap.
  **Who is exposed** [user, 2026-11-29: low risk, accepted; the kernel
  defaults here are from memory, not checked against its documentation]:
  the AVX2 machines Linux still runs under `schedutil` or `ondemand`,
  that is, those without hardware-managed P-states: Haswell and
  Broadwell (2013–2015) and early AMD Zen (2017–2019). There AUTO may
  pick PARALLEL where I's `schedutil` run says it is slower for a spaced
  caller. Skylake and later hand the clock to the CPU, which reacts
  faster than `schedutil`; also unmeasured.

**Order of work** [steps 1–2 DERIVED, Z, 2026-11-26; the rest OPEN]:
1. **Prototype branch: built.** `proto/v3.0.0-pool-wake`, seven signed
   commits `7f2684a`..`974704a` on `b30929c`, pushed. Not merged; this
   branch is unchanged. On Z: MSVC 19.52 and clang-cl 22.1.3 build
   warning-free, correctness 137/137 on each (135, the guards, the
   override test), stress 109 passed and 27 skipped.
   - `7f2684a` wake-up on submit (#333): idle workers wait on a
     condition variable whose predicate is a pool-wide queued count.
     Also fixes `tryStealWork`, whose sweep could skip a victim.
   - `6c31612` AUTO and MAXIMIZE_THROUGHPUT select PARALLEL everywhere.
   - `a84f933` `initialize_performance_systems()` no longer starts the
     work-stealing pool.
   - `a7d7374` #323: at most one pool task per thread, each a run of
     `ceil(S / T)` whole slices. The kernel is still called once per
     slice, so results cannot move.
   - `d13af0f` `LIBSTATS_THREAD_COUNT` (1–1024) overrides the thread
     pool's size. Read once, at the pool's first use.
   - `9d404ea` `strategy_profile --spaced` (2 ms busy gap between timed
     batches) and `--gap-us N`; the CSV gains a last column `Gap_us`.
   - `974704a` the guards, `tests/test_pool_idle_wake_guards.cpp`.
2. **Guards: written, shown on Z.** `IdleProcessBurnsNoCpu` and
   `SubmitWakesAWorker` (median of 25 trials under 1 ms) fail 8/8 on a
   clang-cl build of `b30929c` and pass on the branch, 25/25 repeats on
   each compiler. Unfixed: wake medians 7–13 ms; fixed: 15–34 µs
   (indicative). **Owed on Linux and macOS:** run both on the unfixed
   head and on the branch. The idle guard should fail unfixed there;
   the latency guard targets the Windows tick and may pass unfixed.
3. **Concurrency validation [OPEN].** **Linux: done by CI.** Run
   45919517500 on `974704a`, green on every job; its ThreadSanitizer
   leg (clang-17) runs the whole correctness suite, which includes the
   stress suite, `test_work_stealing_pool` and the guards. **macOS: owed
   on K** (runbook below).
   **Open points from the prototype [OPEN, user decides]:**
   - Single slow wake-ups on the fixed pool: one trial in 25 read 35 ms
     against a 22 µs median (Z, machine in use). Unverified guess: the
     woken worker is pinned to a busy core. Needs a quiet run.
   - `LIBSTATS_THREAD_COUNT` is read by the shipped library. **Kept,
     documented** [user, 2026-12-12; gate (6)].
   - No batch call reaches WORK_STEALING now: the 27 cross-waiting
     stress tests skip on every machine and the profiler's
     WORK_STEALING column repeats PARALLEL. Keep, force by hint, or
     remove the path.
     **Proposed: remove it in v3.0.0 [Z, 2026-12-01]. Decided: removed
     [user, 2026-12-12; gate (6)].**
     (1) **Nothing planned can make it viable again.** Its purpose was
     load balancing, so a slow or late worker does not hold up a call.
     B does that for a flat batch more cheaply (claims from one counter;
     no per-worker queues or steal sweeps), and E1 showed it removing
     the stranded range (K) and the slow worker (Z, M). Work stealing wins
     on nested or recursive work (tasks that spawn tasks, irregular task
     graphs); the batch API is flat. The one signal that could matter is
     contention on B's counter with many threads and small pieces, and
     the answer to that would be per-worker counters inside B, not
     `WorkStealingPool`; E3 gains the check below. (2) **Remove the
     path, not only its AUTO selection** (gone already, `6c31612`):
     `Strategy::WORK_STEALING`, the work-stealing lambdas of every
     distribution, `WorkStealingPool` with its #333 wake fix and tests,
     and stale comments (`exponential.h` still says large batches use
     WORK_STEALING). `performance_dispatcher.h` (the `Strategy` enum) and
     `work_stealing_pool.h` are installed headers, so it is a breaking
     change: a "Breaking" entry in `CHANGELOG.md` and a line in
     `MIGRATION_GUIDE.md`; v3.0.0 is the release for it. (3) **No hint
     for users.** For a statistics batch WORK_STEALING is a slower
     PARALLEL with a weaker contract (it swallows exceptions, #118).
     Consumers who want work stealing write nested or recursive parallel
     code of their own and need a task scheduler, not libstats. What they
     need from libstats is that a batch called inside their parallel code
     neither deadlocks nor oversubscribes: B with the caller taking part
     gives that (a caller with no free helper does the work itself), to
     be documented as a guarantee and tested (E4 below). (4) **When**: its
     own change after B lands (step 5's merge), not inside E2.
     **Constraint this puts on the caller gate** ("E1 decided"): under
     (b) or (c) a caller sometimes waits, and a caller that is itself a
     pool thread could wait on helpers that never come; whatever gate is
     chosen, a pool thread always joins.
   - The 1.25× margin [user, 2026-12-12; gate (6)(d)] is implemented on
     `dev/v3.0.0-crossover-margin`: `analyze_crossovers.py`'s sustained
     crossover takes `--margin` (default 1.25; PARALLEL × 1.25 ≤
     VECTORIZED), the derive script uses it for every bundle it reads and
     refuses it on a back-to-back new bundle (all four tables' are, so
     step 7's spaced capture comes first); `--margin 1` reproduces the old
     output byte for byte. `threshold_validator` still reads the first
     crossing without the margin [OPEN: align it or leave it].
   - `MIGRATION_GUIDE.md` ("v2.5 → v3.0.0") and `CHANGELOG.md` ("Breaking")
     carry the removal [#347, `8a20daf`].
   - **The 15,000 dip on Z is #323's task sizing [DERIVED, Z,
     2026-11-28; `thread_pool.h` `parallelForSlices` and the 2026-11-28
     quiet data].** S = ⌊N / 1024⌋ slices go out as runs of ⌈S / T⌉,
     so ⌈S / ⌈S / T⌉⌉ tasks run, which can be far fewer than T: at
     15,000 on 12 threads, 14 slices make 7 tasks, five threads idle,
     and the last task carries 2,712 elements. The longest task sets
     the call's time, and its share of N is a sawtooth in N / T: on 12
     threads 0.18 at 10,000 and 15,000, 0.10 at 12,500, 20,000 and from
     25,000 up. Gamma CDF, the row where work dominates, reads 38.9 and
     27.5 ns per element at the two 0.18 sizes and 20–21 at the 0.10
     ones. The same sizing leaves K's 8 threads 5–7 tasks between
     10,000 and 20,000. The sawtooth sits at the crossover sizes step 5
     reads. **Decided [user, 2026-11-28]: split by elements**, written
     on the prototype (`a85ee31`; `include/libstats/platform/slice_ranges.h`):
     min(T, N / 64) ranges of whole 64-element blocks, dealt evenly,
     the partial block in the last; each range calls the kernel in
     pieces of `slice`, the remainder folded into its last piece. No
     call is below 64 elements, and the only sub-vector tail ends at N.
     **Shown on Z** (clang-cl): 0 warnings, 137/137; the new
     work-stealing task-count guard fails on the old header (5, 6 and 9
     slices on 4 workers made 3 tasks, not 4) and passes on the split;
     FORCE_PARALLEL is bit-identical to FORCE_VECTORIZED for pdf,
     logpdf and cdf of every `accuracy_sweep` instance tiled to nine
     sizes from 4,096 to 100,003 (4,779 calls), at 6, 7 and 12
     threads, old and new library alike (the same output hash); the
     same checker with FORCE_SCALAR finds 238 mismatched calls of 531,
     so it can fail. `accuracy_sweep` itself forces VECTORIZED and
     cannot show this. **Z's C at 10,000–25,000 on the split: done
     2026-11-28**, quiet, no standby (prototype branch,
     `docs/bench-evidence/2026-11-28-zen4-pool-split/`). The sawtooth
     is gone at 12 threads (Gamma CDF 20.5–22.2 ns per element at every
     size, against 38.9 and 27.5 at 10,000 and 15,000); the 1.25×
     crossovers at 2 ms do not move. Two costs [OPEN, for step 5]:
     LogNormal PDF back to back at 12 threads reads 1.25× and 1.18×
     slower at 15,000 and 20,000 (crossover 15,000 → 20,000), the old
     sizing's idle threads having helped this 1–2 ns row; and 6 threads
     after a gap read 1.13–1.20× slower on Gamma CDF at 15,000 and
     20,000, where the split wakes a sixth worker. 12 against 6 is now
     smooth in size: Gamma CDF 12 at every size and gap, Poisson level
     back to back and 12 with a gap, LogNormal 6 back to back and 12
     with a gap. VECTORIZED moved up to 10.6% between the two sittings,
     the noise floor of these comparisons. CI on `a85ee31` (run
     46218942545): green but for the strict leg (`-Wdangling-else` in a
     new test, GCC only; fixed in `49c8b30`) and the corvus canary.
     **CI on the prototype head `71f527a` (run 46222528482): every leg
     green, ThreadSanitizer and the strict leg included, but the corvus
     canary**, which fails by design until the merge of step 5 brings
     dev's v1.2.1 pin (the runbook keeps v1.2.0 here). **K's C at
     10,000–25,000 on the split: done 2026-11-29** at `71f527a`, quiet
     (loads 1.75–1.99 at the starts), L1 0 warnings and 137/137
     (prototype branch, `docs/bench-evidence/2026-11-29-kabylake-pool-split/`, `b200c2a`).
     The old sizing left 4 threads 3 tasks at 10,000 and 8 threads 5–7
     tasks from 10,000 to 20,000. Those cells gain most: Gamma CDF 0.67 of
     its old time at 4 threads, 10,000, and 0.65–0.87 at 8 threads back
     to back and after 20 ms. The 1.25× crossovers at 2 ms do not move:
     Poisson PDF 12,500 (4) and 10,000 (8), Gamma CDF 10,000, LogNormal
     PDF above 25,000. No stop condition. Z's fewer-threads cost after a
     gap does not appear at 4 threads. **Two readings, traced 2026-11-29**
     (`trace/` in the same folder, `3a39f54`; a per-piece timeline of the PARALLEL
     path, quiet, two rounds) [DERIVED]: (1) Gamma CDF at 8 threads is not
     a gap effect. Each cell reads 57.6–63.5 or 84–109 ns per element at
     any gap from 0 to 20 ms; in a slow call one range waits about 1 ms in
     the queue until the first worker to finish takes it. 8 workers is
     every logical CPU on K, and with one range per thread nobody else can
     take a stranded range. At 7 threads it never happens (63.6–68.6 ns,
     about 1.05–1.10× slower than a fast 8-thread cell). (2) LogNormal PDF
     at 10,000 is the wake-up cost: after a gap 4–8 threads all read
     10–12 ns, the later workers starting 55–80 µs into calls with 15–20 µs
     of work per range; back to back, 8 threads are 1.08–1.21× slower than
     4–6. **For step 5 [OPEN, user decides]**: a thread count of logical
     CPUs minus one, or more ranges than threads, against the stranded
     range; a minimum range size in work against waking workers that cost
     more than their range.
     **Z's part D, done 2026-11-29** at library code `a85ee31` (head
     `927e98d`), quiet, display held on, no standby, gates 2.1–7.2%
     (prototype branch, `docs/bench-evidence/2026-11-28-zen4-pool-split/trace/`)
     [DERIVED]: (1) **no stranded range at 12 threads** (every logical
     CPU): all 36 Gamma CDF cells at 20,000 and 15,000 run 12 workers,
     one range each, one value per cell (20.8–24.2 and 21.0–26.1 ns per
     element, rising with the gap). K's runs started at a load of
     1.8–2.0, Z's with the CPU 93–98% idle, so K's reading (other
     runnable work strands a range) is consistent with this and not
     tested by it. 11 threads are 1.06–1.14× slower than 12 and showed a
     range waiting 227–293 µs in two round-2 cells. (2) **Gaps up to
     1 ms cost nothing** (workers still awake: last start 26–28 µs);
     from 2–3 ms the last worker starts at 47–105 µs and the call is
     1.04–1.23× longer. (3) **6 threads after a gap: one or two slow
     workers, not late ones**: all start by 42 µs, most end with back to
     back, one or two run about 1.4× longer; this is the 6-thread cost
     on the split (not traced further). (4) **LogNormal 10,000**: ranges
     of 1.5–3 µs of work against a first-worker start of 4–20 µs, so at
     most half the workers run; back to back 12 threads are 1.44×
     slower than 6–7, after 2 ms faster. **For step 5 on Z**: the
     evidence does not support logical CPUs minus one here; it supports
     a minimum work per range several times the wake-up.
     **Owed**: M's sitting, once, on the split, with the trace
     (runbook part D, added 2026-11-29; tools at `06bc3f1`).
     I's is done (2026-11-29, below).
   - `scripts/capture_dispatcher_profile.ps1` says to opt out and hold
     the display on but does neither itself. Make it use
     `scripts/windows_quiet_run.ps1` before step 7's capture on Z, or
     run it from a launcher that does.
   **Z, quiet run [DERIVED, 2026-11-27; clang-cl, prototype at
   `974704a`; evidence on the prototype branch,
   `docs/bench-evidence/2026-11-27-zen4-pool-proto/`, commit
   `0b14ac9`]. This is Z's sitting of step 4, except the sizes between
   10,000 and 25,000.**
   - **6 against 12 threads** (`LIBSTATS_THREAD_COUNT`,
     `batch_gap_bench`, Poisson PDF and Gamma CDF, six sizes, two
     rounds). From 25,000 elements up 12 threads are faster than 6 at
     every gap, by 1.1–1.9×. At 10,000 back to back 6 are faster
     (1.15× on Gamma CDF, 1.39× on Poisson); with a gap the two are
     level. One thread count is not right at every size here.
   - **Sleeping workers cost little on Windows.** PARALLEL was never
     slower than VECTORIZED from 10,000 elements up, at 0, 2 and 20 ms
     gaps. Poisson at 10,000, 6 threads: 0.43, 0.71, 0.80 of
     VECTORIZED. Against the 1.25× margin at a 2 ms gap the cheap row
     qualifies at 10,000 (1.4–1.5× faster); at 20 ms it does not
     (1.16–1.25×). Milder than I under `schedutil`.
   - **Worker pinning adds a tail to the wake-up; it does not change
     the median.** One task submitted to the work-stealing pool after a
     busy gap, 7,200 trials each way: pinned (the default), median
     30–36 µs, worst 25 ms, 74 over 1 ms, 10 over 10 ms; unpinned,
     median 29–36 µs, worst 0.14 ms, none over 1 ms. An earlier
     indicative note here said unpinned was also quicker at the median;
     the quiet run does not show that. **Decided: no pinning** [user,
     2026-12-12; gate (6)]; only `WorkStealingPool` pins, and it goes.
4. **Measurements on the prototype**, one quiet sitting per machine,
   run concurrently: "Prototype sitting — runbook" below has what each
   machine runs, how and what it reports.

5. **Decide** thread count per platform and the definition of
   conservative; merge the prototype to dev; CI.
   **Shape of the decision [DERIVED, M, 2026-11-29, from the four
   sittings; user: keep every factor in view even where no lever is
   built].** This is not only the per-ISA crossover tables. Three
   coupled knobs in the pool, then per-OS levers, and the tables are
   downstream of all of them:
   - **Thread count is a topology rule, not an ISA one.** The right
     count differs by core layout: Z (SMT, 12 logical) wants all 12, 11
     is slower; I (no SMT, 8) wants 8, 7 is slower at every gap; K (HT,
     8 logical) is fastest at 8 but strands one range for about 1 ms
     under other runnable load, and 7 avoids it at 1.05–1.10×; M (4 P +
     4 E) gains only 1.2× from 8 over 4 because the even split lets the
     E cores pace the call. "Logical CPUs" is right on two machines,
     load-fragile on one and leaves the P cores idle for 40% of the
     call on the fourth. The topology is readable at startup (macOS
     `hw.perflevel*`); whether to act on it is the decision.
   - **Range count and range size (the slice-to-thread ratio).** Today
     ranges equal threads. Two costs pull against each other: (a) one
     range per thread cannot absorb imbalance — K's stranded range and
     M's E-core pacing are the same defect in two forms, and more ranges
     than threads, or a work-proportional split, answers both (M's
     estimate: about 50 ns against 68 per element on Gamma CDF); (b)
     waking a worker that costs more than its range — Z's and M's
     LogNormal at 10,000 read worse with every added thread, and a
     minimum work per range answers it, which makes the effective thread
     count size-dependent, what K's and Z's "one count is not right at
     every size" asked for. At small N the floor on range work must win
     over the range count.
   - **The definition of conservative** (decided above: 2 ms gap,
     1.25×, the default clock policy; table per SIMD tier). Two things
     the sittings add are two separate problems that look alike, each
     needing its own analysis before the gates are set:
     (i) **the caller's gap**: on the same machine and policy, K and Z
     read 20 ms as 2 ms, but M and I do not (M: Poisson's gate moves
     from 12,500 to 15,000 and 20,000, LogNormal at 25,000 from 0.85–0.88
     to 1.00–1.14; Gamma CDF does not move). A table keyed to 2 ms does
     not know the caller's spacing, so what must be analyzed is the
     exposure of 2 ms gates to a 20 ms caller on each machine: on M it is
     a margin shortfall (0.77–0.85, still faster), on I under `schedutil`
     a loss. Per-governor tables cannot touch this one; M has no policy
     to switch.
     (ii) **the OS clock policy**: I's stop condition at 25,000 appears
     under `schedutil` only, so a setting the library cannot read on
     every OS decides a win or a loss on the same silicon. Decided above
     (default policy, one table per tier); what remains to analyze is
     whether the gates must be keyed to the worst gap on the machines
     where (i) bites, or 2 ms is kept and the shortfall stated.
     **Decided [user, 2026-12-12, on E4's data]: 2 ms is kept and the
     shortfall stated.** At each machine's 2 ms crossover a 20 ms or
     sleeping caller reads at most 0.88 (a 1.14× gain, never a loss);
     I's `schedutil` loss is gone ("E4 across all four" under E4).
     Both are the same quantity seen from the pool, how cold the workers
     are, which is why the v3.1.x pool-state thresholds answer both and
     a per-policy table answers only (ii).
     **Per-governor tables, or a per-row structure that carries both
     values [user asked, 2026-11-29; assessed, not planned]:** they
     address (ii) only. I's data
     say the governor's shift is not a uniform factor (crossovers move
     from 4,096–12,500 to 25,000–200,000+ by row), so a scalar on the
     thresholds would not fit; full per-policy tables double the capture
     and need governor detection at runtime, which exists on Linux
     (`scaling_governor`) and in a weaker form on Windows (power plan),
     and not on macOS. The 2026-11-29 decision stands: one table per
     tier at the default policy, the cost accepted; the exact answer to
     (i) and (ii) together is the v3.1.x thresholds-by-pool-state work,
     where the pool's own recent history, not the governor, is read.
   - **Per-OS levers outside the tables.** Windows worker pinning
     (decided: none, gate (6)); macOS worker QoS class, which decides the cluster the
     scheduler offers a worker, and so E-core avoidance (new from M's
     sitting, untested); Linux has only the governor, which a caller
     cannot change.
   **Order that follows** [revised 2026-11-30, user: recorded; supersedes
   thread count first]. Scheduling rule with its work floor, then the
   thread count confirmed under it, then what conservative means for the
   gates; merge; then the per-ISA tables fall out of step 7's capture.
   The tables cannot be set first: any change to thread count or ranging
   moves PARALLEL's time at every size between about 4,000 and 50,000.
   The tables are the one mechanical part.
   **Why scheduling first [DERIVED, the four traces].** Every machine
   has a straggler that one range per thread makes every call wait for:
   K a range waiting about 1 ms for a CPU under other load (1.4–1.8×);
   I the eighth worker starting 0.2–3.5 ms late in every spaced call
   (1.1–1.3×); M the E cores running their ranges about 1.6× longer, the
   P cores idle the last 40%; Z one or two slow workers of six after a
   gap (1.13–1.20×) and a waiting range at 11. K's 7-against-8, M's 1.2×
   and I's "7 slower than 8" measure that defect, not the right count.
   With a free worker able to take what a slow one has not started,
   logical CPUs is expected to be right on all four and the topology
   rule to be unneeded [inference, to test in E1]. Separately, on every
   machine an extra worker costs more than its range on cheap rows (Z's
   LogNormal ranges 1.5–3 µs against a 4–20 µs first wake; later
   workers start 37–80 µs in on K, I and M).
   **Approaches [OPEN, user decides after E1]:**
   - **A. More ranges, same mechanism**: about k·T ranges as today's
     futures, sized to a minimum work per range. Smallest change; a
     future and a lock per range, and the caller still only waits.
   - **B. Claimed pieces with the caller taking part** (recommended; the
     OpenMP `dynamic`/`guided`, TBB and Rayon design): one job, an atomic
     index, the caller and up to T−1 woken workers each take the next
     piece; pieces shrink toward the end (guided) so a cold worker
     cannot take a large last piece; the work floor caps how many
     workers are woken. The caller's core is the awake one after a busy
     gap (I's cold cores run pieces 2–3× slower), so a late wake should
     degrade toward VECTORIZED time rather than lose to it, which would
     shrink problems (i) and (ii) above [inference, to test in E4].
     Keeps: `parallelFor` rethrows the first exception in piece order,
     not claim order; the work-stealing pool's `parallelForSlices` takes
     the same rule.
   - **C. Per-OS levers** (macOS worker QoS, Windows pinning) on top of A
     or B; expected to matter less under B, so later.
   - Rejected: a static split in proportion to core speed (needs
     per-core rates; a busy core breaks it).
   **Experiments, in order [OPEN, none started]:**
   - **E1. Scheduling probe, no library change.** Extend
     `tools/bench/pool_trace.cpp` to run, through the global pool's
     public `submit`: the even split; k·T ranges, k = 2, 4, 8 (A);
     claimed pieces with the caller taking part, fixed and guided (B).
     Gamma CDF 15,000 and 20,000, LogNormal and Poisson 10,000; gaps 0,
     2 and 20 ms; logical, logical−1 and `<low>` threads; plus one
     condition with 1–2 spinning threads on every machine, so K's
     stranding is reproducible and Z's quiet gate no longer hides it.
     K first, then I, M, Z. Decides A or B, k or the piece schedule,
     and whether logical CPUs holds everywhere.
     **K, done 2026-12-01** [DERIVED] (prototype branch,
     `docs/bench-evidence/2026-12-01-kabylake-e1-sched/`, `a17a6fb`; probe
     `tools/bench/sched_probe.cpp`, run script `sched_probe_run.sh`;
     quiet, loads 1.74–1.99 at the starts; 576 cells, all bit-identical to
     VECTORIZED). (a) **A is ruled out**: a future per range costs more
     than it saves on cheap rows (LogNormal 10,000 at 8 threads 1.58,
     2.88, 5.68× `even` for k = 2, 4, 8); on Gamma CDF A matches B.
     (b) **B is the best rule on cheap rows** (0.70–0.93 of `even` at every
     thread count and gap) and **cuts K's stranded range without removing
     it**: Gamma CDF at 8 threads, `even` 57–61 ns in half the round-cells
     and 74–94 in the rest, 90th percentile 86–122 throughout; B 58–80,
     90th percentiles mostly 71–91. With two spinners after 20 ms, A and B
     0.71–0.87 of `even`; back to back with two spinners no rule helps.
     (c) **The caller taking part does not pay on K**: 1.02–1.20× `even`
     on Gamma CDF at 7 threads (untraced), 0–13% gain on cheap rows; and
     it does not bound PARALLEL at VECTORIZED after a gap (LogNormal
     10,000: best B 9.2–10.5 ns against `vec` 7.0–7.4), so that inference
     fails on K and the floor and gates still carry it. (d) **Thread
     count**: under B, 7 and 8 read alike on Gamma CDF; nothing on K
     argues against logical CPUs. Open after K: guided or fixed pieces,
     and whether the caller takes part [user decides after I, M, Z].
     **K follow-up, done 2026-12-01** [DERIVED] (prototype branch,
     `docs/bench-evidence/2026-12-01-kabylake-e1-followup/`, `39a964f`;
     quiet, loads 1.65–1.98 at the starts; 480 cells, all bit-identical).
     The probe now gives each thread its own distribution copy: the public
     call's `shared_mutex`, taken once per batch by the library, was
     contended per piece in the first run (LogNormal, 16 pieces per thread:
     9.1 against 5.6 ns, unquiet smoke); A stays ruled out either way.
     (a) **On a quiet machine every B rule removes the slow tail; without
     the caller best**: Gamma CDF 90th percentile 68–91 (mean 70–77) for
     `guidedNC` and `claim16NC` against 87–109 for `even` at 8 threads and
     95–100 at 7. Smaller pieces add nothing on Gamma CDF once the caller is
     out, and fixed small pieces cost on cheap rows (LogNormal `claim16`
     0.85–1.06 of `even`, `guided` and `guidedNC` 0.77–0.89). With two
     spinners no rule is reliably better except after 20 ms (0.68–0.86).
     (b) **The caller taking part costs on K because workers start late
     while it keeps its CPU**: the first worker starts 40–63 µs in (11–15 µs
     when the caller blocks) and 4–5 of 6–7 woken workers get a piece in
     some cells; the caller does 13–22% of the elements. A scheduler
     reading, not traced; I, M and Z test it. The probe's submit loop (one
     `submitVoid` per helper) takes 15–28 µs of a 35–50 µs LogNormal call
     back to back; a real B would wake helpers in one operation.
     (c) **LogNormal 10,000 after a gap is bound by the wake-up and
     hyper-threading on K** (pieces 11–25 ns per element against
     VECTORIZED's 7.1): the floor's case, not the rule's. **Candidate after
     K: `guidedNC`** [OPEN, user decides after I, M, Z]. E1 on I, M and Z
     runs `tools/bench/sched_probe_run.sh` as revised (per-thread copies;
     rules `vec`, `even`, `ranges2`, `claim4`, `claim16`, `claim16NC`,
     `guided`, `guidedNC`; a traced quiet pass at `<high>` and `<high>`−1).
     **Z, done 2026-12-01** [DERIVED] at `39a964f` (library `a85ee31`,
     137/137) (prototype branch, `docs/bench-evidence/2026-12-01-zen4-e1-sched/`;
     quiet, display held on, no standby, gates 1.8–5.5%; 1,152 rows, all
     bit-identical). (a) **B beats `even` on Gamma CDF**: 0.83–1.03 of it
     at 12 and 11 threads (fastest 18.6–18.8 ns against 20.8), 0.67–0.76
     at 6 threads after a gap, where `even` has part D's slow worker.
     (b) **The caller taking part does not delay the workers on Z**:
     first worker start 5.3–5.8 µs back to back, 7.4–8.2 after 2 ms,
     12.5–16.7 after 20 ms, with or without the caller; every worker
     runs; the caller's pieces are the fastest (156–159 ns against
     193–225) and it does 9–13% of the elements. K's late start does not
     occur here. (c) **Cheap rows favour the caller joining**: at 6
     threads `guided` 0.52–0.80 of `even` where `guidedNC` reads
     1.00–1.23; at 12 and 11 LogNormal `guided` 0.73–0.90, `guidedNC`
     0.87–1.13. On LogNormal back to back the workers finish (15 µs)
     before the probe's submit loop does (19–26 µs). (d) **Two spinners
     do not strand a range at 12 threads** (`even` at most 1.1× its quiet
     value); `even` at 6 threads slows to 40 ns back to back and B
     recovers 0.61–0.73. (e) **Thread count**: 12 holds under B
     (`guidedNC` 1.02–1.10× faster than 11). **On Z `guidedNC` holds
     against `even` on Gamma CDF, but `guided` is at least as good
     everywhere and better on cheap rows**; the choice is open across
     K, I, M and Z [user decides].
     **M, done 2026-12-01** [DERIVED] (prototype branch,
     `docs/bench-evidence/2026-12-01-m1-e1-sched/`, `b2d5f29`, run at
     `39a964f`; quiet
     by M's ambient gate, 4.2–7.8% at the twelve starts; 576 cells, all
     bit-identical; 40 min). (a) **Every B rule removes the E-core pacing**:
     Gamma CDF at 8 threads 62–63 ns against `even`'s 69 (0.89–0.92), 90th
     percentile 63–71 against 73–85 for `guidedNC`; at 7 threads 66–67.5
     against 77.4 (0.85–0.88, `claim16`/`claim16NC` best by 1–2%); at 4
     threads every rule 81–85, nothing to balance. Not the ~49 ns a
     work-proportional split predicts: the worker piece rate rises with the
     thread count (330 / 365 / 402 / 465 ns per element at 4 / 5 / 6 / 8) and
     the longest piece runs at 2.5–4× the median rate; `powermetrics` has the
     P cluster at 3.05–3.12 GHz at every count, so not the P cores slowing:
     placement on the E cluster or interruptions, open. (b) **The
     caller's late first worker exists on M too, at a third of K's delay, and
     costs nothing**: first worker 13–30 µs in with the caller against 6–11
     without, every woken worker gets a piece, same call end (`guided` and
     `guidedNC` both 63.2). (c) **The caller taking part pays on M**: level on
     Gamma CDF, 3–8% better on cheap rows at 7–8 threads (`guided` 0.75–0.99
     of `even` against `guidedNC` 0.83–1.02), and at 4 threads after a gap the
     NC rules lose to `even` in both rounds (LogNormal 10,000: `guidedNC`
     7.4–7.6 ns against `guided` 4.3–4.4, `even` 5.6–6.9, `vec` 3.9). (d)
     **Thread count**: logical CPUs holds under B, quiet (62 / 67 / 82 at 8 /
     7 / 4) and under two spinners (B 0.84–0.98 of `even` in every loaded
     Gamma CDF cell, unlike K's bimodal reading; 8 still best); on the cheap
     rows after a gap 4 threads beats 7–8 under every rule, E2's case. (e) A
     (`ranges2`) out, as on K and Z. **`guidedNC` holds on M as level-best on
     Gamma CDF** (within 1% at 8, 2% behind `claim16NC` at 7); M, like Z,
     argues for the caller taking part, K against: `guided` if I agrees, or
     `guided` gated as the next item proposes.
     **I, done 2026-12-01** [DERIVED] (prototype branch,
     `docs/bench-evidence/2026-12-01-ivybridge-e1-sched/`, `31f3508`, run at `b2d5f29`,
     library `71f527a`; `schedutil`, on AC, screen locked, load gate
     0.05–0.29 at every start; 1,152 rows, all bit-identical; 57 min). (a)
     **After a gap only the caller-joining rules help on Gamma CDF**: after
     20 ms `guided`, `claim16` and `claim4` read 0.27–0.39 of `even` at 8, 7
     and 4 threads, `guidedNC` and `claim16NC` 0.80–1.02 (8 threads: `guided`
     154–166 ns per element, `guidedNC` 442–465, `even` 443–572; `vec`
     779–800). Back to back every B rule beats `even` at 8 threads (0.66–0.91),
     the NC rules 3–7% ahead of the caller-joining ones. (b) **The trace: when
     the caller blocks after 20 ms, every worker piece runs about 2.8× slower**
     (2,925–3,077 ns per element against 1,045–1,119 with the caller joining;
     the call ends at 7.9–9.1 ms against 3.0–3.5). The probe's gap is a busy
     loop on the caller, so through the gap the caller's CPU is the one with
     recent utilization; Ivy Bridge runs every core at one frequency, so a
     caller that keeps running holds `schedutil`'s request, and one that
     blocks leaves the package to decayed workers [inference; ratio matches
     the 1.2 GHz floor against turbo; no frequency sampled]. The spinner
     condition is the control: with two busy loops the gap costs no rule
     anything (`even` 253–259 at 0, 2 and 20 ms) and the NC rules match the
     caller-joining ones (0.62–0.78 of `even` at 8 and 7 threads, no bimodal
     cell). (c) **K's late first worker occurs on I in some cells and costs
     at most 3–7%**: Gamma CDF back to back at 8 threads, first worker 31–34
     µs with the caller against 14 without; LogNormal after a gap 55–79
     against 13–16; not in Gamma CDF after 2 ms. Not a macOS effect. (d)
     **Cheap rows**: after a gap `guided` 0.53–0.72 of `even` on Poisson
     (1.3–1.7× faster than `vec`), `guidedNC` 0.79–0.97 (level with `vec`);
     LogNormal 10,000 after a gap loses to `vec` under every rule (best 15.8
     against 12.0–14.9), E2's floor case. (e) **Thread count**: 8 holds under
     B with the caller (1.05–1.16× faster than 7 on `guided` and `claim16`;
     4 threads 1.4–1.6× slower). (f) A (`ranges2`) out, as on K, M and Z.
     **`guidedNC` does not hold on I**: after 20 ms `guided` is 2.5–3.0×
     faster than it on Gamma CDF. Three of four machines argue for the
     caller taking part (I strongly, Z and M on cheap rows); K's cost is
     1.02–1.20×. Caveat for E2 and E4: I's gain needs a caller that was
     running before the call; a caller that sleeps between calls has a cold
     core too [inference, untested].
   - **Caller-joins as a gated choice, not only `guided` or `guidedNC`
     [OPEN, undecided; user, 2026-12-01]. To be weighed with the other
     factors E1–E4 expose, after I's and M's E1.** *Narrowed by "E1
     decided" below (2026-12-01): `guided` with the caller taking part is
     the base; the OS gate and `guidedNC` are out; the gate is decided
     after E2's sleeping gap, among (a), (b) and (c) there. The text that
     follows is the record of how it got there.* What K and Z show so
     far: on costly rows (Gamma CDF) the caller taking part costs
     1.02–1.20× on K (workers start 40–63 µs late) and is level on Z at
     12 threads; on cheap rows it helps on both (K 0–13%; Z `guided`
     0.52–0.90 of `even` where `guidedNC` reads 0.87–1.23). Three ways to
     gate it:
     (1) **by work per call**: the caller joins below a work threshold
     and waits above it. Fits K and Z without naming either; it needs a
     per-call cost estimate, which E2's work floor needs too (per row or
     per tier). (2) **by OS, at compile time** (e.g. the caller waits on
     macOS), as `dispatch_thresholds.h` is per architecture. Holds only if
     K's late start is macOS's doing: K is also the hyper-threaded machine
     and ran at a load near 1.9, while Z ran 12 workers plus the caller on
     12 logical CPUs without it. M (macOS, Apple Silicon) and I (Linux,
     hyper-threaded) separate the causes: M late and I not points to the
     OS; I late too points to hyper-threading or load, and an OS gate
     would be wrong. (3) **at runtime**: the caller waits briefly, then
     joins if no worker has started. Adapts anywhere, but adds a timing
     parameter and a path hard to test deterministically; held in
     reserve. **Cost of any gate**: each branch is a scheduling path that
     needs E4's coverage on all four machines (bit-identity, the
     exception contract, ThreadSanitizer, the guards). Z's reading,
     not a decision: (1) if I and M agree, since it adds one branch keyed
     on a quantity the library computes anyway.
     M's reading, 2026-12-01: the late start exists on macOS Apple Silicon
     too (first worker 13–30 µs in with the caller against 6–11 without, at
     8 and 7 threads, no hyper-threading, load 2–5), at a third of K's delay
     and with every worker running, so the caller costs nothing on Gamma CDF
     and pays on cheap rows; the OS reading gains support, K's cost does not
     follow from it. I decides between the OS and hyper-threading.
     I's reading, 2026-12-01: the late start occurs on I (Linux,
     hyper-threaded) at K's size in some cells (Gamma CDF back to back: 31–34
     µs against 14) and costs at most 3–7% there; so it is not macOS's doing,
     and option (2), an OS gate, is not supported. Neither the OS nor
     hyper-threading alone accounts for it (K and I yes, M small without
     hyper-threading, Z none with SMT). Option (1) does not fit I either: I
     wants the caller on the costly row (Gamma CDF after 20 ms, 2.5–3.0×
     over `guidedNC`), K wants it off there. On I the caller's value is the
     clock it holds under `schedutil`, not its share of the work. I's
     reading, not a decision: `guided` ungated, K's 1.02–1.20× accepted.
   - **E1 across all four: preliminary analysis [DERIVED, preliminary; Z,
     2026-12-01; nothing here is decided].** One script over every
     machine's CSVs and traces (prototype branch,
     `docs/bench-evidence/2026-12-01-e1-cross/`: `e1_cross.py.txt` on K's
     `analyze_e1b` loader, output `e1_cross.md`); every timed row on all
     four is bit-identical to VECTORIZED.
     **Where all four agree**: A is out; B beats `even` on Gamma CDF at
     every gap; a thread per logical CPU holds under B (K 7 ≈ 8; I 8 is
     1.05–1.16× faster than 7; M 8 best; Z 12 is 1.02–1.10× faster than
     11); `guided` is at least as good as `claim16` (better on K's cheap
     rows: LogNormal 0.77–0.83 of `even` against 0.85–1.02 over the three
     gaps, 0.79–0.83 against 0.98–1.02 back to back); a real B
     wakes its helpers in one operation (the probe's submit loop, 15–28 µs,
     is a large share of a cheap call everywhere).
     **The caller question, `guided` / `guidedNC`** at logical threads,
     quiet (below 1: the caller taking part is faster):

     | Machine | Gamma CDF, back to back | after 2 ms | after 20 ms | Cheap rows |
     |---|---|---|---|---|
     | K (macOS, HT) | 1.10–1.24 | 0.81–0.98 | 1.02–1.07 | 0.92–1.01 |
     | I (Linux, HT, `schedutil`) | 1.03–1.06 | 0.87–0.92 | 0.33–0.37 | 0.62–1.04 |
     | M (macOS, no HT) | 1.00 | 1.00 | 1.00 | 0.94–1.03 |
     | Z (Windows, SMT) | 1.00 | 0.97–0.99 | 0.98–1.07 | 0.82–0.96 |

     (i) **The losses are asymmetric**: the caller taking part costs at
     most 1.24× (K back to back); the caller waiting costs up to 3.0× (I
     after 20 ms). On the worst case, `guided` ungated (I's reading).
     (ii) **The late first worker is not macOS's**: K, I and M show it
     (Gamma CDF at logical threads, first worker with the caller: K 40–63
     µs, I 30–69, M 11–30; without it 6–29, except I after 2 ms where it
     is later without, 50–56), Z does not, and it costs only on K. So option (2) of the item above, an OS gate, is not
     supported; option (1), by work alone, is contradicted (K wants the
     caller out of the costly row, I wants it in).
     (iii) **A narrower gate fits all four [candidate, after E2]**: K's loss
     is back to back on the costly row, I's gain after a gap. "The caller
     waits only when the call is costly and follows the previous one
     closely" recovers K's 1.10–1.24×, gains I 3–6% back to back, costs M
     and Z nothing at logical threads, and keeps the caller's gains
     elsewhere. The pool can know
     when it last ran a batch; the cost estimate is E2's. It is a second
     key and a further scheduling path to test in E4.
     (iv) **I's 3× rests on a busy-loop gap**: the caller holds
     `schedutil`'s clock because the probe's gap keeps it running. A caller
     that sleeps between calls has a cold core too [untested]; E2 or E4
     adds a sleeping gap.
     **Other factors**: the work floor is needed and per row: after a gap
     LogNormal 10,000 loses to VECTORIZED under every rule on K, I and M
     (`vec` 0.41–0.60 of `even`, best B 0.77–0.94), while Poisson mostly
     stays ahead, so a per-tier floor alone misjudges one of them. K's
     stranded range is K's alone: with two spinners no rule is reliably
     better on K back to back (`guided` 0.91 of `even` at 15,000, 1.32 at
     20,000); I, M and Z show no stranded tail (on I the spinners remove
     the gap's cost).
     **Where it points, for now**: B with guided pieces; a thread per
     logical CPU; the caller taking part by default, with the gate of
     (iii) held for after E2; then E2 with a per-row floor and a sleeping
     gap [user decides].
   - **E1 decided [user, 2026-12-01]** (from the analysis above).
     **Settled, no live alternative**: B, not A or `even`; a thread per
     logical CPU; the caller never taking part (`guidedNC`, `claim16NC`)
     is out (up to 3.0× slower, I after 20 ms); coarse fixed pieces
     (`claim4`) are out (never best on Z, last to end, 107–124 µs pieces);
     helpers are woken in one operation (a requirement of any rule: the
     probe's one-at-a-time submit loop is 15–28 µs of a cheap call).
     **Chosen: `guided` pieces (divisor 2), not fixed `claim16`.** The
     two are level on Gamma CDF; on cheap rows K favours `guided`
     (LogNormal back to back 0.79–0.83 of `even` against 0.98–1.02), Z
     favours `claim16` on Poisson (0.68–0.78 against 0.79–0.91 at 12
     threads), I and M are close. `guided` has the milder worst case and
     its pieces shrink towards the end of a call, where fixed pieces grow
     with N. E3's cost per claimed piece could reopen it. Divisor 2 is the
     only one run on all four.
     **Chosen as the base: the caller takes part**, built so that a gate
     can be added without reworking the rule. **The gate is decided after
     E2 [OPEN]**, among: (a) the caller always takes part (K pays up to
     1.24× back to back on the costly row; level or a gain elsewhere, up
     to 3× on I); (b) the caller waits when the call is costly and follows
     the previous one closely (recovers K's 1.24×, gains I 3–6%, costs M
     and Z nothing; a second key and a further path for E4); (c) the
     caller waits on costly calls whatever the gap (contradicted now by
     I, which wants the caller on the costly row). **What separates them
     is a sleeping gap**: I's 3× exists because the probe's busy-loop gap
     keeps the caller's clock up under `schedutil`. If a caller that
     sleeps between calls loses it, the caller has no upside on costly
     rows on any machine, K's cost decides, and (c) is the simple correct
     rule. Both (b) and (c) need the per-call cost estimate E2 builds.
   - **E2. The work floor.** Each machine's wake times (the part D
     traces) and each row's VECTORIZED cost per element (part C CSVs);
     floors of 10, 25, 50 and 100 µs on Poisson and LogNormal from 4,096
     to 25,000 at 0, 2 and 20 ms. Decides the floor per architecture and
     whether a per-row cost estimate is needed or a per-tier one will do.
     **Added from E1 [user, 2026-12-01]**: run on `guided` with the caller
     taking part, and add a sleeping gap (the caller blocks between calls,
     rather than busy-looping) on Gamma CDF as well as the cheap rows,
     with the caller taking part and waiting; it decides the caller's gate
     above. The floor is expected per row: after a gap LogNormal 10,000
     loses to VECTORIZED under every rule on K, I and M while Poisson
     mostly stays ahead.
     **What E2 needs built, and in what order [proposed, Z, 2026-12-01;
     stage 1 needs the user's approval, being a library change]:**
     - **Stage 0, the sleeping gap (probe only, small).** `sched_probe`'s
       gap (`gap()`) is a busy loop on the caller; add a mode where the
       caller blocks for the gap. On Windows `sleep_for(2ms)` can last to
       the 15.6 ms timer tick, so Z uses a high-resolution waitable timer;
       every machine records the gap it achieved, not only the one asked
       for. Then a short run, I first, then K: Gamma CDF 15,000 and 20,000,
       `guided` against `guidedNC`, busy against sleeping gaps of 2 and
       20 ms, about 15 minutes a machine. It settles the caller's gate
       ((a), (b) or (c) in "E1 decided") before the costly stages: if I's
       3× goes when the caller sleeps, the gate and the floor share one
       key, cost per call, and E2 simplifies. Z builds it and smoke-tests
       it; I and K run it.
       **Built [Z, 2026-12-01]** on the prototype branch (`e77e56d`): `SCHED_GAP=sleep`
       in `tools/bench/sched_probe.cpp` (the caller blocks for the gap;
       Windows waits on a high-resolution waitable timer, other systems
       use `std::this_thread::sleep_for`) and two CSV columns after
       `BitIdentical`, `GapMode` and `GapAchievedUs` (the median gap
       achieved; K's `analyze_e1b` reads by column name and is
       unaffected); `tools/bench/e2_stage0_run.sh` for Linux and macOS.
       Smoke-tested on Z with clang-cl: sleeping gaps land at 2.06–2.17 ms
       for 2 ms and 20.28–20.35 ms for 20 ms; every row bit-identical; an
       unknown `SCHED_GAP` is refused. The shell script passes `bash -n`
       and `shellcheck`, and has not been run on Linux or macOS yet.
       **Stage-0 runbook (I, K; Z through its launcher)**: update the
       prototype worktree; build `sched_probe.cpp` as for E1 ("Step 5, E1
       sitting — runbook", setup step 2), after the library; smoke test
       with `SMOKE=1` (gap 2 ms only, both modes, no gate): the header
       reads `gap=busy` then `gap=sleep`, every row `BitIdentical=1`, and
       `GapAchievedUs` near 2000. Then, detached, screen locked:
       `PROBE=<probe> LIB=<build>/libstats.a OUT=<evidence dir> T=<logical
       CPUs> MAX_LOAD=<gate> tools/bench/e2_stage0_run.sh`. I: `T=8
       MAX_LOAD=0.30`, under `schedutil` (the governor of I's 3×). K: `T=8
       MAX_LOAD=2.0`. Z: its launcher, `e2s0.ps1` (the E1 launcher's
       pattern, 12 threads; kept with the evidence as `.txt`). Two rounds,
       each: busy then sleeping gaps, Gamma CDF 15,000 and 20,000, rules
       `vec`, `even`, `guided`, `guidedNC`, gaps 0, 2 and 20 ms, each
       followed by a traced pass of `guided` and `guidedNC` at 20,000. About
       10–15 minutes a machine with the gate waits. **Report** under
       `docs/bench-evidence/<date>-<machine>-e2-stage0/` on the prototype
       branch: the CSVs, traces, `run.txt`, `environment.txt`, the script
       as `.txt`, and a README with, per gap mode, `guided`/`guidedNC` on
       Gamma CDF at 0, 2 and 20 ms, `vec` against its busy-gap value, the
       achieved gaps, and from the trace the first worker start and the
       caller's share; then the machine's line here: whether I's 3× after
       20 ms survives the sleeping gap. **Stop and report** on any
       `BitIdentical=0`, a hung probe, a gate that never passes, or a
       median `GapAchievedUs` above 1.5× the gap asked for (the sleep is
       then not the gap under test).
       **Z, done 2026-12-01** [DERIVED] at `e77e56d` (prototype branch,
       `docs/bench-evidence/2026-12-01-zen4-e2-stage0/`; quiet, display
       held on, no standby, gates 1.8–3.7%; 48 cells, all bit-identical;
       sleeping gaps 2.04–2.58 ms for 2 ms and 20.23–20.65 ms for 20 ms,
       inside the 1.5× stop). (a) **The caller's choice stays neutral on
       Z**: `guided`/`guidedNC` 0.97–1.00 with a sleeping gap, 0.93–1.00
       with a busy one. (b) **A sleeping caller loses its head start**:
       after a busy gap its pieces run at 157–158 ns per element against
       the workers' 216–226 (its core has been spinning); after a sleeping
       gap at 234–241 against 231–237, and its share falls from 12–13%
       to 7.7–9.0%. That head start is the mechanism of I's 3×, so Z
       expects I's gain to shrink with a sleeping caller; I's run is the
       test. (c) **Everything slows after a sleep**: VECTORIZED 1.19–1.25×
       (it runs only on the caller's core), PARALLEL 0.99–1.23×; the floor
       of stage 2 needs the sleeping gap too. Workers start at 19–45 µs
       after a 20 ms sleep, against 11–15 after a busy 20 ms.
       **K, done 2026-12-02** [DERIVED] at `e6754f3` (prototype branch,
       `docs/bench-evidence/2026-12-02-kabylake-e2-stage0/`, `c871b95`;
       quiet, loads 1.67–1.97 at the starts; 96 cells, all bit-identical).
       **The 2 ms sleeping gap meets the stop condition**: 13 of 16 cells
       above 1.5× (2.54–3.08 ms; 20 ms 22.3–26.4, inside). macOS stretches
       short sleeps while the user is idle (`sleep_for(2 ms)` 3.18 ms,
       20 ms up to 30, screen locked, with or without `caffeinate -i -m -s
       -d`; `caffeinate -u` brings them to 2.6 and 20.9 but turns the
       display on). So K's 2 ms sleeping cells are a ≈3 ms gap; accepted
       as such, not rerun [user, 2026-12-02]. (a) **After a 20 ms sleep the
       caller's choice is level on K** (`guided` ÷ `guidedNC` 0.97–1.00);
       its cost is back to back only (1.00–1.28, mean 1.12). (b) **K's
       caller has no head start**: its pieces run at the workers' speed
       after a busy gap and a sleeping one, share 12.5–14.4%. (c) **After a
       20 ms sleep the package runs at about half speed**: pieces 773–826
       ns per element against 410–417 after a busy 20 ms; VECTORIZED
       1.48–1.62× slower, PARALLEL 1.83–1.90×, its lead over VECTORIZED
       5.0–5.4× down to 4.2–4.4×. Workers start at 50–59 µs after the sleep
       under either rule. K does not separate gate (b) from (c); I's run
       decides.
       **M, done 2026-12-02** [DERIVED] (not owed; run while I was away;
       prototype branch, `docs/bench-evidence/2026-12-02-m1-e2-stage0/`,
       `b55b830`, probe `70d44fd`; M's ambient gate, 4.0–7.0% at the starts; 144 cells, all
       bit-identical). Adds `SCHED_CPU=1` to the probe (macOS on Apple
       silicon: each piece's CPU via `pthread_cpu_number_np`; CPUs 0–3 E,
       4–7 P, checked by loop timing) and a 4-thread traced pass. **The
       sleeping gaps meet the stop condition**, as K's do: 2 ms reads 3.01
       ms, 20 ms reads 28.4–30.0 (at the 1.5× line); unlocked 2.5 and
       24–25 ms. Accepted as ≈3 and ≈30 ms, not rerun [user, 2026-12-02].
       (a) **After a ≈30 ms sleep macOS runs the whole batch on the E
       cluster**: calls start on an E core 90–100% of the time, 95–100% of
       elements run there, at 4 and 8 threads, under either rule; the P
       cluster sits idle (the unlocked smoke at 24–25 ms reads the same).
       E pieces at 1,334–1,403 ns per element against 836–875 after a busy
       gap and 315 on P. VECTORIZED 1.8–2.0× slower, PARALLEL 5.0–6.2×;
       PARALLEL's lead falls from 4.6× to 1.45–1.7× (K kept 4.2×). (b)
       **The caller's choice is level** after the sleep (`guided` ÷
       `guidedNC` 1.00–1.04) and after a busy gap (1.00). The busy caller's
       head start on M (315 against 497 ns per element at 8 threads) is
       cluster placement: the caller is always a P runner, four workers
       E runners; at 4 threads all are P. (c) **≈3 ms is a mixed state**:
       a quarter of calls start on E, rounds differ by up to 1.7×. M does
       not separate gate (b) from (c). **For stage 2**: M's sleeping floor
       is an E-cluster floor, its busy one a P-cluster floor.
       **M, QoS follow-up, done 2026-12-02** [DERIVED] (prototype branch,
       `docs/bench-evidence/2026-12-02-m1-qos/`, `24d4fd8`, probe `ddabddf`;
       requested by the user before
       any design choice rests on Apple silicon): the probe gains
       `SCHED_WORKER_QOS`, `SCHED_CALLER_QOS` and `SCHED_WORKGROUP=1`
       (`os_workgroup_parallel`). Eight configurations, busy and sleeping
       gaps, Gamma CDF 20,000 and LogNormal 10,000, two rounds; 576 cells,
       all bit-identical; every thread read back the class asked. As
       shipped the caller is `USER_INTERACTIVE` and the pool's workers
       `DEFAULT`. (a) **No lever keeps the batch on P after a sleep**:
       worker QoS `UTILITY` to `USER_INTERACTIVE`, a `DEFAULT` caller, a
       parallel workgroup with or without interactive workers, all 96–100%
       of elements on E after ≈30 ms (`guided` 330–352 ns per element against
       63–64 busy). (b) **None costs anything under a busy gap** (62.2–64.0,
       26–28% on E). So no QoS or workgroup code belongs in the pool on this
       evidence; real-time policies and spinning are untested and not
       proposed. (c) **On a cheap row a ≈3 ms sleep already puts everything on
       E and flips the crossover**: LogNormal 10,000 VECTORIZED 3.9–4.0 busy
       against 32.0–33.6 after a sleep; `guided` 6.7–8.3 busy (VECTORIZED wins
       2×) against 14.8–18.4 after a sleep (PARALLEL wins 2×). On M the time
       since the previous call is a dispatch input in its own right, gate
       (b)'s key; stage 2's floor rules on M need it. (d) Unresolved:
       VECTORIZED Gamma CDF after the ≈30 ms sleep is bimodal per process
       (≈490 or ≈815), not attributable to a configuration in two rounds.
       **I, done 2026-12-02** [DERIVED] (prototype branch,
       `docs/bench-evidence/2026-12-02-ivybridge-e2-stage0/`, `236b420`, run at
       `24d4fd8`, library `71f527a`; `schedutil`, on AC, screen locked, load
       gate 0.23–0.29 at every start; 96 cells, all bit-identical; sleeping
       gaps 2.15–2.17 ms and 20.16–20.18 ms, inside the stop; the script's
       first Linux run, unchanged). The rounds agree to within 1% in most
       cells. (a) **I's 3× does not survive a sleeping caller**: after a busy
       20 ms `guided` ÷ `guidedNC` 0.33–0.39 (E1 reproduced); after a 20 ms
       sleep 0.92–0.96, after a 2 ms sleep 0.89–0.95; back to back 1.03–1.05
       in both modes. A sleeping caller on I reads like K, M and Z. (b) **On
       Ivy Bridge the busy caller lifts the whole package, not only its own
       core**: after a busy 20 ms the caller and every worker run pieces at
       1,097–1,123 ns per element; with the caller waiting the workers run at
       2,954–3,291, and after a sleep everyone runs at 3,249–3,466, caller
       included, for the whole 8–9.5 ms call (one package clock under
       `schedutil`; ratio ≈3.0 fits the 1.2 GHz floor against turbo
       [inference; no frequency sampled]). Z's head start was the caller's
       core alone. (c) After a sleep the caller still finishes the call 6–7%
       sooner (share 12.2%), though the first worker starts later (102–103 µs
       against 75–79). (d) **A 2 ms sleep barely cools I** (VECTORIZED 1.01×
       its busy value; Z 1.19–1.25, K's ≈3 ms 1.21–1.26); **20 ms asleep
       does**: VECTORIZED 1.67–2.07× slower, `guided` 2.6–2.8×, PARALLEL's lead
       4.6–5.0× down to 3.0–3.7×, still wide on the costly row. (e) `even`
       loses to the 2 ms sleep (213–253 against 161–184 busy) where `guided`
       moves 6–8%. **I separates gate (b) from (c), in (b)'s favour, for a
       caller that computes between calls**: (c) makes that caller wait on
       the costly row after a gap and costs it 2.6–3.0× on I; (b) keys on the
       time since the previous call, lets it join, and waits only back to
       back, where K's 1.12–1.28 is. The pool cannot tell a busy caller from
       a sleeping one; (b) is right for both, (c) only for the sleeper. I's
       reading, not a decision. **For stage 2**: I's floor needs the sleeping
       key after 20 ms, not after 2 ms.
       **Stage 0 across all four: analysis [DERIVED; Z, 2026-12-02; the gate
       is not decided].** All four records are complete: 96 rows each, all
       bit-identical. Sleeping gaps achieved: Z 2.04–2.58 and 20.2–20.6 ms;
       I 2.15–2.17 and 20.16–20.18; K 2.54–3.08 and 22.3–26.4; M 3.01 and
       28.4–30.0 (K's and M's accepted as ≈3 and ≈30 ms [user,
       2026-12-02]; macOS stretches short sleeps while the screen is
       locked).
       **Settled by stage 0**: (i) I's 3× needs a caller that keeps
       running: `guided` ÷ `guidedNC` after 20 ms is 0.33–0.39 with a busy
       caller and 0.92–0.96 with a sleeping one; a sleeping caller reads
       alike on all four. (ii) **Gate (c) is out**: it makes a caller that
       computes between calls wait on the costly row after a gap, costing
       it 2.6–3.0× on I, and the pool cannot tell a busy caller from a
       sleeping one. (iii) **The choice is (a) against (b)**: (a) costs K
       1.00–1.28× back to back on the costly row (mean 1.12) and nothing
       elsewhere; (b) recovers that, keeps I's gain for a busy caller, and
       costs at most about 2% (Z back to back). (iv) **The time since the
       previous call is a dispatch input regardless of the gate**: after
       ≈30 ms asleep macOS runs M's whole batch on the E cluster, beyond
       any QoS or workgroup setting tried, and on a cheap row a ≈3 ms sleep
       already flips the crossover (LogNormal 10,000: VECTORIZED ahead 2×
       after a busy gap, PARALLEL ahead 2× after the sleep). Stage 2's floor
       needs that key, so (b)'s main cost, a second key, largely falls
       away. On the data so far (b) leads [Z's reading; user decides].
       **Not resolved by stage 0, and where each is resolved**: (1) **(b)'s
       back-to-back threshold** lies between 0 and 2 ms (K's loss is at 0;
       after a busy 2 ms the caller already helps on K, 0.81–0.98), and the
       data has only 0, 2 and 20 ms. **After stage 1, not before**: part of
       K's loss is the workers' late start while the caller keeps its CPU,
       and part of that start is the probe's one-at-a-time wake (15–28
       µs). Stage 1's one-operation wake may shrink K's loss, possibly to
       where (a) suffices; a threshold measured now would be set against
       the probe's overhead. (2) **"Costly"** needs the per-call cost
       estimate, which stage 2 builds. (3) **M's `vec` bimodality after a
       sleep**: guarded in stage 2, as decided (the open item under stage
       2). All three are folded into stage 2 below.
     - **Stage 1, waking the helpers in one operation (library, on the
       prototype).** `ThreadPool` has only `submit` and `submitVoid`; the
       probe wakes each helper with its own `submitVoid` (a lock, a queue
       push and a notify each), 15–28 µs a call. Floors of 10–25 µs
       measured on top of that would measure the probe, not the rule. A
       batch submit, such as `submitBatch(n, task)` (one lock, one wake
       for all), is what any B rule needs ("E1 decided"). With tests, CI
       (ThreadSanitizer included) and a guard shown to fail on the
       one-at-a-time path.
       **Stage-1 runbook [proposed, Z, 2026-12-02; the user approves the
       library change before code is written]. Who: Z implements (the most
       threads, so the most contention for a combined wake; both Windows
       compilers; native 12-thread stress, which CI's cl.exe leg skips;
       ThreadSanitizer and helgrind at 12 vCPUs in its WSL guest); K adds
       ThreadSanitizer on macOS after CI; I and M owe nothing for stage 1.
       No quiet measurement: stage 1's effect is measured as stage 2's
       first step, on all four.**
       *Where the code is*, on `proto/v3.0.0-pool-wake`: `ThreadPool` in
       `include/libstats/platform/thread_pool.h` and
       `src/thread_pool.cpp`. One `std::queue<Task> tasks_` under
       `queueMutex_`; `submitVoid` locks, refuses after `stop_` (throws
       `std::runtime_error`), pushes one task, unlocks, then
       `condition_.notify_one()`; `workerLoop` waits on `condition_` with
       the predicate `stop_ || !tasks_.empty()`, pops one task, runs it
       outside the lock, reports a thrown exception to `std::cerr`, and
       signals `finished_` when the queue is empty and `activeTasks_` is 0.
       The probe's one-at-a-time wake is `tools/bench/sched_probe.cpp`,
       `runClaim`: `for (h < helpers) pool.submitVoid([job] { ... })`.
       *The design to implement* (open to the implementer's judgement, the
       deviations stated in the commit):
       (1) `void ThreadPool::submitBatch(std::size_t n, const Task& task)`:
       `n` copies of `task` pushed under one lock; all or nothing (after
       `stop_` it throws and queues none); `n == 0` does nothing; then one
       `condition_.notify_all()` when `n > 1`, `notify_one()` when `n == 1`.
       `notify_all` wakes every idle worker, and those beyond `n` find the
       queue empty and wait again; whether that costs more than `n`
       `notify_one` calls at 12 threads is measured in stage 2 with the
       probe switch, not assumed. The tasks run in FIFO order relative to
       other submissions, like `submitVoid`'s.
       (2) **A submit-lock statistic**, as `WorkStealingPool` already
       exposes `getStatistics()`: a relaxed `std::atomic<std::size_t>`
       counting queue-lock acquisitions by `submit`, `submitVoid` and
       `submitBatch`, read by `ThreadPool::getSubmitLockCount()` (or a
       `Statistics` struct). It is the deterministic observable for the
       guard.
       (3) **No change to the library's dispatch** in stage 1:
       `ParallelUtils::parallelForSlices` keeps its futures, so every
       distribution's results and timings are untouched; B's
       implementation is a later step ("E1 decided").
       (4) **The probe switch**: `SCHED_WAKE=loop|batch` in
       `sched_probe.cpp` (default `loop`, E1's wake), `batch` calling
       `pool.submitBatch(helpers, ...)` in `runClaim`; the header line and
       every row report the wake (a `Wake` column after `GapAchievedUs`),
       and an unknown value is refused, as `SCHED_GAP` is.
       *Tests* (`tests/test_thread_pool.cpp`, with the #323 tests):
       (a) **the guard**: `submitBatch(n)` raises the lock count by exactly
       1 for n = 1, 4 and 64, while `n` calls of `submitVoid` raise it by
       `n`; it must be shown to fail against the one-at-a-time path, by
       building it once with `submitBatch` implemented as a `submitVoid`
       loop (expect the counts n, not 1) and reporting that run; (b) every
       task of a batch runs exactly once, n = 1 to 4× the thread count, on
       pools of 1, 2 and the default size; (c) **contiguity**: two threads
       each submit a tagged batch to a one-thread pool held busy by a
       latched task, and after release each batch's tasks run contiguously
       (a single lock gives this; a loop can interleave); (d) after the
       pool stops, `submitBatch` throws and queues nothing; (e) a task that
       throws is reported and does not stop the batch's other tasks or the
       pool; (f) `n == 0` is a no-op. The concurrency stress suite and the
       guards (`test_pool_idle_wake_guards`) must pass unchanged.
       *Z's validation, before CI*: (i) clang-cl, `build-clangcl/`
       (Ninja, Release): 0 warnings, the correctness suite (`ctest -LE
       "timing|benchmark"`) passes with the new tests; (ii) cl.exe (Visual
       Studio x64 Release, `build/`): the same, and
       `test_concurrency_stress` run natively (CI's cl.exe leg excludes
       it); (iii) WSL guest (`Ubuntu-26.04`, Clang 23, a clone at the
       prototype head): `-DCMAKE_BUILD_TYPE=RelWithDebInfo` with
       `-fsanitize=thread` on C++, exe and shared linker flags, then `ctest
       -R "test_thread_pool|test_concurrency_stress|test_work_stealing_pool|test_pool_idle_wake_guards"`
       at 12 vCPUs; helgrind on `test_thread_pool` (expect noise from
       C++ atomics, which helgrind does not model; report what remains);
       (iv) the guard's failing run against the loop; (v) the probe rebuilt
       and smoke-tested with `SCHED_WAKE=batch` and `loop`, every row
       bit-identical; an indicative (unquiet) note of the trace's
       `SubmitUs` under each, kept in conversation, not written as a
       record; (vi) clang-format on the changed files. Then commit (signed)
       and dispatch CI: `gh workflow run ci.yml --ref proto/v3.0.0-pool-wake`
       (the corvus canary fails by design on the prototype; every other leg
       must pass).
       *K's validation, after CI*: ThreadSanitizer on macOS as E1's runbook
       part B (a separate RelWithDebInfo build with `-fsanitize=thread` on
       C++, exe and shared linker flags, `ctest -R
       "test_thread_pool|test_concurrency_stress|test_work_stealing_pool|test_pool_idle_wake_guards"`);
       report pass counts and every `WARNING: ThreadSanitizer` with its
       stack. Not a timing run.
       *Stage 2's first step, on all four, with this*: K's back-to-back
       re-check runs `guided` against `guidedNC` with `SCHED_WAKE=loop` and
       `batch` in the same process sitting, so the wake is compared on one
       machine and build (VECTORIZED alone has varied up to 10.6% between
       sittings); I, M and Z run the same cells as controls (folded into
       the late-join run, which includes them; "Late-join runbook").
       **Stop and report** on: a ThreadSanitizer warning; a guard that
       passes against the loop; any correctness failure; a probe row with
       `BitIdentical=0`.
       **Z, done 2026-12-02** [DERIVED] (prototype `9351aef`):
       `ThreadPool::submitBatch(n, task)` and `getSubmitLockCount()` as
       designed above; five tests, `ThreadPoolSubmitBatch.*`; the probe's
       `SCHED_WAKE=loop|batch` with a `Wake` column. **Deviation**: no
       "throws after stop" test, since the pool sets `stop_` only in its
       destructor and has no public shutdown; the check copies
       `submitVoid`'s. **Checks**: clang-cl and cl.exe, 0 warnings of
       libstats' own, 137/137 each; `test_concurrency_stress` natively
       under cl.exe, passed (its 27 skips are the work-stealing
       cross-waiting tests, skipped everywhere); ThreadSanitizer (Clang 23,
       WSL, 12 vCPUs) on the pool, stress, work-stealing and guard tests,
       5/5 binaries, no warning; helgrind on the new tests, 100 reports, all
       on the test's own `std::atomic<bool>`, none in `submitBatch`, the
       queue lock or the condition variable; **the guard fails against a
       `submitVoid` loop** (lock counts 4 and 64 where 1 is expected) and so
       does the contiguity test (3 switches where 1); probe rows with
       `SCHED_WAKE=batch` bit-identical, an unknown value refused (exit 2);
       clang-format clean. Indicative (unquiet; the machine was building):
       with the caller taking part the trace's `SubmitUs` on LogNormal
       10,000–20,000 falls from 4.5–5.0 to 0.9–1.2 µs, while on Gamma CDF it
       reads 20–24 µs under either wake; these levels do not match Z's E1
       traces and the probe has changed since, so stage 2 reads its own
       traces rather than these. **CI on `9351aef`** (run 47034877164):
       every build and test leg green, ThreadSanitizer, ASan/UBSan, the FMA
       contraction leg and the strict leg included; the corvus canary failed
       by design; pre-commit failed on one file of Z's E1 evidence
       (`analyze_e1b.py.txt`, a copy of K's script that kept its shebang and
       lost the executable bit on Windows, `976088c`), not on stage 1.
       Fixed in `bbb1e20` (mode only, as K's original). **CI on `bbb1e20`**
       (run 47046866346): every leg green, pre-commit included, but the
       corvus canary (by design until step 5's merge).
       **K, done 2026-12-03** [DERIVED] (prototype `bbb1e20`, `build-tsan/`,
       AppleClang 15, RelWithDebInfo, `-fsanitize=thread`, GCD): the
       runbook's five tests pass, **no ThreadSanitizer warning**.
       `test_thread_pool`, its count override, `test_work_stealing_pool` and
       `test_pool_idle_wake_guards` passed first time. In that first run
       `test_concurrency_stress` failed once on its own watchdog ("Gumbel
       writers single setter 0 A/B: no progress in 120 s (deadlock)") after
       665 s, with Gumbel's Readers at 23.6 s against about 6 s elsewhere,
       while a Homebrew source build was compiling in the background (load
       28 at the end). With the build stopped, Gumbel's five tests passed
       3/3 (Readers 7.0–7.4 s, Writers 6.1–6.7 s) and the whole binary
       passed in 407 s (109 passed, 27 skipped as on Z, Gumbel Writers 4.7
       s, no warning). Read as the watchdog's 120 s budget exceeded under
       TSan with the CPU shared, not a deadlock; not shown, since the
       stalled process's stacks were not captured. Stage 1 is done.
     - **Stage 2, the floor rules (probe, medium).** A floor F wakes about
       N × cost per element ÷ F helpers, and none (the caller runs the
       batch alone, as VECTORIZED) when that is zero. Since E2 decides
       whether the cost is per row or per tier, the probe takes both: per
       row from its own `vec` cells, and one constant per tier. The
       matrix: Poisson and LogNormal from 4,096 to 25,000; floors 0, 10,
       25, 50 and 100 µs; busy gaps of 0, 2 and 20 ms and sleeping gaps
       of 2 and 20 ms; Gamma CDF 15,000 and 20,000 under the sleeping gap,
       with the caller taking part and waiting. With it: the run script,
       Z's launcher and an analysis script. Built on stages 0 and 1.
       **Open: `vec` bimodality after a sleep [OPEN; user, 2026-12-02]**.
       On M, VECTORIZED Gamma CDF 20,000 after a ≈30 ms sleep reads ≈490
       or ≈815 ns per element per process, both E-core rates (P: 293); the
       ratio (1.66) fits two E-cluster clock states [unverified].
       LogNormal 10,000 is steady (32.0–33.6). It decides nothing so far:
       PARALLEL (330–352) wins after the sleep at either level. It matters
       to stage 2, whose per-row cost comes from `vec` cells: measured after
       a sleep, that cost can move 1.7× between processes. Not investigated
       on its own; two guards go into stage 2 instead: (1) the CPU tag
       extended to non-B rules (the cluster a `vec` call starts on), and (2)
       the per-row cost taken from busy-gap `vec` cells, with the sleeping
       state a separate key (time since the previous call), not another cost
       sample. Investigate only if stage 2's `vec` cells read bimodal under
       those guards.
       **Added from stage 0 [Z, 2026-12-02]**: (1) **K's back-to-back loss
       re-checked on the stage-1 wake first**: `guided` against `guidedNC`
       on Gamma CDF 15,000 and 20,000 at gap 0 on K (and I, Z, M as the
       control, folded into the late-join run). If the loss is gone, gate (a) is enough and no threshold is
       needed. (2) **Only if it remains, a fine gap sweep** on K, with I as
       the check that nothing is lost there: busy gaps of 0, 50, 100, 250
       and 500 µs and 1 ms, to place (b)'s back-to-back threshold. (3) The
       sleeping key (time since the previous call) is part of the floor on
       every machine: M's sleeping floor is an E-cluster floor; I's needs
       the key after 20 ms, not after 2 ms; K's ≈3 ms and ≈30 ms sleeps are
       the gaps macOS gives a locked screen.
       (4) **Decided [user, 2026-12-04], with the late join as the base**:
       (2) is dropped, and the floor matrix runs `guidedJ` against `guided`
       and `guidedNC` on the
       cheap rows (Poisson and LogNormal PDF, 4,096 to 25,000) under busy and
       sleeping gaps, and on Gamma CDF 15,000 and 20,000 under the sleeping
       gaps, on all four machines: the late join's unmeasured cells
       ("Decided: the late join as the base", risks (2) and (3)). The probe
       rule for the bounded wait (a time limit on `guidedJ`'s wait for its
       first worker) is added before that run, so stage 2 measures the rule
       as it would ship.
       **The bounded wait, and the machine order [user, 2026-12-04; Z's
       proposal].** *Build on Z first*, where the rule's mechanism is at
       risk: Windows cannot wait 50 µs on a condition variable
       (`std::condition_variable::wait_for` under MSVC waits in whole
       milliseconds, on top of the timer tick, up to 15.6 ms; stage 0), so a
       50 µs bound could become 0 (the caller does not wait, and K's
       four-runner state returns) or 1–15.6 ms (an unbounded wait in
       practice); Linux and macOS take µs timeouts. Candidates: a timed
       condition-variable wait (likely too coarse on Windows) and a short
       loop that yields the CPU until the first worker enters or the bound
       passes. The probe logs the wait achieved, as it logs achieved gaps;
       Z checks it natively and in its WSL guest (Linux) before any
       measurement. The bound is a probe parameter (e.g. `SCHED_JOIN_US`,
       default 50, from the measured first-worker starts: 5–10 µs usually,
       15–59 in the slow cases), not a constant, so stage 2 can test its
       sensitivity where the bound takes effect. *Measure in stage 2 in the
       order of where the late join can lose* (where first workers start
       slowly: where the bound takes effect, and where a waiting caller
       loses most on a short cheap-row call): (1) **K**: the slowest starts
       with the caller present (34–51 µs under the batch wake; 50–59 after
       its ≈30 ms sleep, at a 50 µs bound); the test of whether a bounded
       late join, and the mechanism chosen (yielding rather than blocking),
       still removes the four-runner state; cheap rows after a sleep are
       where the late join's idle time costs most. (2) **I**: workers start
       75–103 µs late after a sleep, so the bound takes effect; the busy
       caller's 3× must survive it (its wait was 15–33 µs); cheap rows under
       `schedutil` move the crossover most. (3) **M**: after a sleep the
       whole batch runs on the E cluster and a ≈3 ms sleep already flips a
       cheap row's crossover; the late join's cheap rows after a sleep are
       unmeasured there. (4) **Z**: fast wakes (first worker within about
       6 µs), neutral throughout; least informative. K and I are
       independent and may run at the same time; they come first because
       their results are the ones that could change the design.
       **The bounded wait is built and checked on Z [DERIVED, Z,
       2026-12-05]: the mechanism is the yield loop.** `sched_probe` takes
       `SCHED_JOIN_US=<us>` (the bound; unset means unbounded, not 50 as
       proposed above, so E2's late-join runs still reproduce),
       `SCHED_JOIN_WAIT=cv|yield` (default cv) and `SCHED_JOIN_HOLD=1` (a
       check, not a schedule: helpers are held until the caller's wait
       ends, so the bound fires on every call; refused without a bound).
       `#trace` rows gain JoinWaitUs (median), JoinTimeoutFrac,
       JoinWaitP90Us and JoinWaitMaxUs; the header records the settings.
       Correctness on the prototype build: 137/137 plus the 5
       `ThreadPoolSubmitBatch` tests. Gamma CDF 20,000, `guidedJ`, 12
       threads, every row bit-identical; not quiet runs, so only the waits
       are results. (a) **Without the hold the bound never fires**, on Z
       or in its WSL guest, at 1–50 µs, loop or batch wake, busy or 20 ms
       sleeping gap (JoinTimeoutFrac 0–0.001, wait 0.1–0.7 µs): a worker
       enters during the submit, before the caller waits. (b) **With the
       hold, at bounds 1–1,000 µs**: on Windows `cv` (`wait_for`) waits
       the timer tick whatever the bound (median 15.0–15.4 ms busy,
       10.0 ms after a sleep; max 16.6 ms); in WSL (clang 23) `cv` is
       erratic (busy median 82–130 µs at 1–50 µs bounds, p90 0.7–1.2 ms,
       max 5–7 ms; after a sleep p90 7–8 ms). `yield` tracks the bound on
       both: at bounds of 5 µs and up the median is within 0.8 µs of the
       bound and the p90 within 2.7 µs (Windows) or 1.4 µs (WSL); at a
       1 µs bound the median is 1.2–1.9 µs and the p90 1.9–6.4 µs;
       maxima of 0.1–6.3 ms appear in some busy-gap cells and one WSL
       sleeping cell (preemption). Evidence: Z
       `libstats-quiet-2026-12-05-bound/` (`native-mechanism*.txt`,
       `native-hold.txt`), WSL `libstats-build-logs/2026-12-05-bound-wsl/`
       (local to Z, not in the repo). **Stage 2 runs `guidedJ` with
       `SCHED_JOIN_WAIT=yield`**; the bound's value (50 µs proposed) is
       stage 2's sensitivity question on K and I. The probe change is
       `1c2eaee` on `proto/v3.0.0-pool-wake`, pushed.
       **Stage 2 — where it stands and what each machine needs [DERIVED,
       Z, 2026-12-05].** (a) **Built and checked on Z; the stage-2 head is
       `1ce48d9`** on `proto/v3.0.0-pool-wake`, pushed (2026-12-05).
       `sched_probe` takes the floor as a suffix on a B rule,
       `/F<us>r` (the row's cost) or `/F<us>t` (the tier's), e.g.
       `guidedJ/F25r`: it wakes floor(N × cost ÷ F) helpers, at most T−1
       (T for NC), and with none the caller runs the batch alone, one call
       as `vec`; the guided divisor counts only the runners woken. Both
       costs are measured in each process before its cells, a `vec` call
       of 10,000 back to back, and printed as `# cost` lines; rows gain
       `Floor_us`, `CostSrc`, `CostNs` and `Helpers`. `SCHED_CPU=1` now
       tags `vec` calls too (the cluster a call starts on; M's guard).
       Tools, all in `tools/bench/`: `e2_floor_run.sh` (K, I, M),
       `e2_floor_z.ps1` (Z), `e2_floor_analyze.py <run dir>` (the
       tables). Each run: 28 schedules per cell (`vec`; `guided`,
       `guidedNC` and `guidedJ` at floor 0 and at 10, 25, 50, 100 µs under
       each cost); per round `cheap_busy` (Poisson and LogNormal at the
       five sizes, busy 0, 2, 20 ms), `cheap_sleep` (sleeping 2, 20 ms),
       `gamma_sleep` (Gamma CDF 15,000 and 20,000, sleeping 2, 20 ms), with
       `JOIN_ALT` the same at that bound for `guidedJ` only, then a traced
       pass of `vec`, `guided`, `guidedNC`, `guidedJ` at floor 0 (with
       `SCHED_CPU=1` on Apple silicon); every process `SCHED_WAKE=batch`,
       `SCHED_JOIN_WAIT=yield`, `SCHED_JOIN_US=50`; two rounds, the gap
       modes' order alternating; about 45 minutes a round, 60 with
       `JOIN_ALT`, plus gates. Checks on Z: clang-cl warning-free but the
       existing `getenv` deprecations (fixed 2026-12-07, `7adc6c7`), clang-format clean (the hook's
       23.1.5), shellcheck clean, 137/137 plus the five
       `ThreadPoolSubmitBatch` tests; both scripts' smoke runs (launcher
       natively; the POSIX script under Git Bash with `JOIN_ALT=100`) 140
       and 190 rows, all bit-identical, no gap over 1.5×; the analysis
       script read both. Unquiet, so no timing from them is a result.
       **Run lines** (after the smoke, `SMOKE=1` or `-Smoke`, every row
       `BitIdentical=1`):
       **K**: `PROBE=<probe> LIB=<build>/libstats.a OUT=<evidence dir>
       T=8 MAX_LOAD=2.0 JOIN_ALT=100 tools/bench/e2_floor_run.sh`.
       **I**: the same with `MAX_LOAD=0.30`, under `schedutil`.
       **M**: `T=8`, no `JOIN_ALT`, inside M's ambient-CPU gate wrapper
       with `MAX_LOAD` set high (as for E1 and the late join).
       **Z**: copy `tools/bench/e2_floor_z.ps1` and a `sched_probe.exe`
       built after the library into a fresh directory outside the repo
       (`libstats-quiet-<date>-floor`), then `pwsh -NoProfile -File
       e2_floor_z.ps1` (12 threads; no `-JoinAlt`), screen locked; keep
       the launcher with the evidence as `.txt`. **Every machine**, after
       its run: `python3 tools/bench/e2_floor_analyze.py <evidence dir> >
       <evidence dir>/tables.md`. **Time**: two rounds, about 2 hours on K
       and I (with `JOIN_ALT`) and 1.5 on M and Z, plus the gates. On K
       and M, run the probe and script outside the Claude Code sandbox
       (AGENTS.md, Testing: cache sizes read 0 inside it). (b)
       **Commits**: the prototype branch head is `1ce48d9` (dev merged at
       `98c194f`; no library change since `731e039`). The library under
       `src/` last changed at `731e039` (dev's `math_utils` one-value
       wrappers), so a Release library built before `731e039` is rebuilt;
       `1ce48d9` changes the probe and tools only. Each machine, when its
       turn comes: pull the prototype branch at `1ce48d9` or later,
       rebuild the Release library if older than `731e039` and run
       `ctest -LE "timing|benchmark"` (137/137 plus the five
       `ThreadPoolSubmitBatch` tests), build `sched_probe.cpp` as for E1
       ("Step 5, E1 sitting — runbook", setup step 2; the run script
       refuses a probe older than its library), smoke test, then the
       quiet run detached with the screen locked
       (Z: through its launcher, display held). (c) **Order** (decided;
       "The bounded wait, and the machine order" above): K and I first,
       at the same time if wanted, then M, then Z. (d) **Report** under
       `docs/bench-evidence/<date>-<machine>-e2-stage2/` on the prototype
       branch (`git pull --rebase` first), one line here per machine.
       **Stop and report** on `BitIdentical=0`, a hung probe or a gate
       that never passes. (e) **Z's bounded-wait evidence stays on Z**
       (paths above), summarized here; nothing in it is needed to run
       stage 2.
       **Stage 2's build choices [user, 2026-12-05; asked by Z while
       building]**: (1) the per-tier cost is one constant per process, the
       geometric mean of Poisson's and LogNormal's busy back-to-back `vec`
       cost (so Gamma CDF gets too few helpers under it, the misjudgment E2
       looks for); (2) the sleeping state is an analysis key only: the rule
       always uses the busy cost, the analysis picks the best floor per gap
       mode and gap; (3) cheap-row sizes 4,096, 6,000, 10,000, 15,000 and
       25,000; (4) `SCHED_JOIN_US` 50, and 100 as the sensitivity value on K
       and I (`guidedJ` only).
       **I, done 2026-12-06** [DERIVED] (prototype `1ce48d9`;
       `docs/bench-evidence/2026-12-05-ivybridge-e2-stage2/`, `475cddf`;
       loads 0.02–0.29, `schedutil`, `JOIN_ALT=100`; 4,104 rows
       bit-identical; 20 sleeping cells of one 100 µs file ran with the
       package held awake from outside, excluded). (1) **Floor 0 with the
       row's cost is the rule to beat; under `guidedJ` it is best in every
       state** (geometric mean 1.011–1.077 of each cell's best). Under
       `guided` a F25 row floor gains 1.5–2.5% after a gap and costs 10%
       back to back; no single floor fits both. (2) **The tier's cost is
       the riskier**: Gamma CDF 1.58–1.68× its best at tier F100, within
       1.02 under every row floor. (3) **I's crossover is LogNormal below
       about 75 µs of work after a gap** (4,096 and 6,000: 1.08–1.55× of
       `vec`); back to back every parallel rule wins at every size
       (LogNormal 4,096 0.65 of `vec`). (4) A cheap call after even a 2 ms
       sleep runs 3.2–3.6× slower than busy, so the busy cost understates
       a sleeper's on I too. (5) **The late join costs 0–3% on cheap
       rows**; after a sleep its 50 µs bound fires on 9–24% of calls, and
       100 µs reads the same (0.97–1.06). (6) I's busy-caller gain holds
       on cheap rows: `guided` 0.36–0.57 of `guidedNC` after a busy gap.
       I's reading; the decision waits for K, M and Z.
       **K, done 2026-12-06** [DERIVED] (prototype
       `docs/bench-evidence/2026-12-06-kabylake-e2-stage2/`, run at
       `1ce48d9`; quiet, loads 1.35–1.99; two rounds with `JOIN_ALT=100`;
       4,104 rows, all bit-identical; sleeping gaps ran long on the
       locked screen as before, 2 ms → 3.0–3.2 ms).
       - **Floor**: `guided/F25r`, 25 µs of the row's cost per helper, has
         the lowest worst state on cheap rows: at most 1.133 of each
         cell's best (geometric mean), 1.104 back to back. Floor 0 reaches
         1.257 after a busy gap, where LogNormal 4,096 runs at 2.4× `vec`.
         The row's cost beats the tier's in every state. `guidedNC` is
         last in every state.
       - **The late join's caller returns late on K** (yield; cv the same, below): the
         bound ended 1 traced wait-cell in 108, yet waits ran 72–77 µs after a
         busy 20 ms gap (first worker in at 8.5–10 µs) and 84–112 µs after
         a sleep (first worker at about 48 µs). At floor 0 `guidedJ` is
         level with `guided` (within 0.02). With a floor that wakes one to
         three helpers it loses: up to 1.88 of the best, against
         `guided/F25r`'s 1.35.
       - **Join bound**: 100 µs ÷ 50 µs is 0.97–1.12 per cell, so the bound
         makes no difference.
       - **Gamma CDF after a sleep**: the rules are level (0.98–1.02). Row
         floors never cut helpers (7 or more). The tier's F50t and F100t
         cost 1.45–3.5×.
       - **The overshoot is K's**: on I (Linux, load gate 0.30) the same
         yield loop waits 3.5–9 µs busy, and 40–46 µs after a sleep, with
         the bound firing on 9–23% of calls. On Z the yield loop tracks
         the bound.
       - **K's check of the condition variable, done 2026-12-06**
         [DERIVED] (prototype
         `docs/bench-evidence/2026-12-06-kabylake-e2-joinwait/`, `475cddf`;
         loads 1.66–1.99; three rounds; 1,800 rows, all bit-identical).
         **The condition variable overshoots as much as yield.** After a
         busy 20 ms gap the caller returns at 64–73 µs under either wait
         (first worker in at 9–14 µs); after a sleep, at 72–95 µs. Neither
         bound fires. In timing, cv is level with yield or 0–6% worse, and
         it delays the first worker 1–16 µs.
         **Recommended [K]: keep the yield loop on every platform.** The
         cost on K is the caller's return to a CPU after giving one up,
         not the wait. Whether that is macOS or K's background load (near
         1.8, with 8 threads on 8 CPUs) is not separated; M's traces can
         separate it.
         **[OPEN]**: should the caller join at once when the floor
         wakes few helpers, and late only on a full wake? That is
         unmeasured; on I it should cost nothing (`guidedJ` ÷ `guided`
         0.94–1.07). **Decided 2026-12-06 (user): wait for M's stage 2
         traces of `guidedJ` before deciding.** They show whether the
         late return is macOS's or K's load.
       - Both evidence folders are prototype commit `428dddb`.
       **M, done 2026-12-06** [DERIVED] (prototype
       `docs/bench-evidence/2026-12-06-m1-e2-stage2/`, `0ccb031`, run at
       `428dddb`, library rebuilt there; the portable script unchanged behind
       M's ambient gate as the probe's stand-in, gates 3.3–6.6%, one retry under
       a Backblaze transfer; no `JOIN_ALT`; 3,024 timed and 432 traced rows,
       all bit-identical; sleeping gaps 3.0 and 30 ms on the locked screen,
       as K's). (1) **K's question: the late return is macOS's.** On a quiet
       M the yielding caller returns 28–43 µs after a busy gap (first worker
       in at 7–11), 10–60 µs back to back (in at 4–5), and after a sleep
       64–537 µs on cheap rows and 4.4 ms on Gamma CDF, taking 0–4% of the
       elements; the wait tracks the batch's length (a woken helper takes
       the yielded CPU, and with every core busy the caller runs again only
       when a piece ends), and the 50 µs bound fires in no traced cell
       (`JoinTimeoutFrac` 0; single waits to 10 ms): a thread that has
       yielded cannot time out. In timing it costs little where every helper
       runs (`guidedJ` ÷ `guided` 0.77–1.35 per round-cell, `guidedJ/F50r`
       level with `guided/F50r`), and unlike K it does not lose with one to
       three helpers after a busy gap (`/F25r` 1.067 against 1.119); one
       cell (LogNormal 25,000 after a 20 ms sleep, round 2) read 16.6× when
       half its calls waited about 6 ms for the caller. The caller joining
       at once delays the first worker 10–20 µs after a gap on M too. (2)
       **After a sleep the whole process is on the E cluster** (per-piece
       tag: every `vec` call starts on E, every B piece runs there, 4
       runners at floor 0), so `vec` runs at the E rate, 8–9× the busy cost
       (Poisson 82 against 9.1 ns per element, LogNormal 32 against 3.9),
       and **a floor keyed on the busy cost wakes 8× too few helpers after a
       sleep**: F50 and F100 1.8–2.8× the best there, F10 and floor 0 within
       1.03–1.15. (3) **No single floor on the busy cost fits M**: the busy
       states take F50r (1.04 after a gap, 1.20 back to back), the sleeping
       states F10r or none; `guided/F25r`'s worst state is 1.338 against
       K's 1.133. With the sleeping key scaling the cost, F50r fits every
       state [reading]. The row's cost beats the tier's everywhere but back
       to back (level); the tier misjudges Gamma CDF 1.4–2.8×, as on I and
       K; `guidedNC` is last in every state. (4) **M's crossover**: back to
       back parallel wins from 4,096 (LogNormal 0.89 of `vec`, Poisson
       0.69); after a busy gap LogNormal below 15,000 and Poisson at 4,096
       gain nothing; after a sleep parallel wins at every size (four E cores
       against one). M's reading; the join rule and the floor are the
       user's, with Z's run still to come.
       **Z, done 2026-12-07** [DERIVED] (prototype
       `docs/bench-evidence/2026-12-07-zen4-e2-stage2/`, `57104cc` and
       `1465a86`; run at `e4cf24f` through `e2_floor_z.ps1`, 12 threads,
       gates 1.6–4.6%, no standby; no `JOIN_ALT`; 3,024 timed rows and every
       traced row bit-identical; 2 ms sleeps 2.0–3.2 ms, 20 ms 20.2–21.0).
       (1) **Floor: F10r has the lowest worst state** (1.242 of the best;
       F25r 1.364, floor 0 1.483, F50r 1.627; back to back F10r 1.180
       against floor 0's 1.021). Z's costs are 2–3× below K's (Poisson
       10.4, LogNormal 2.06 ns per element), so F10r here wakes about what
       F25r wakes on K: the best floor in µs differs by machine (K 25, M 50
       busy / 10 asleep, Z 10) [reading]. The row's cost beats the tier's;
       the tier misjudges Gamma CDF 2.1–6.3×; `guidedNC` is last in every
       state (`guided` ÷ `guidedNC` back to back 0.47–0.70 on LogNormal).
       (2) **The yielding caller returns within 1 µs on Windows** (join
       wait p90 ≤ 0.9 µs; the bound fired in 1% of one cell's calls): K's
       and M's late return is macOS's. The caller joining at once does not
       delay the first worker on Z. (3) **The late join still loses with
       one helper** (`e2_join_by_helpers.py` across the four: after a busy
       gap 1.45 on Z, 1.17 I, 1.31 K, 1.08 M; from two helpers up
       0.92–1.07 everywhere), so the loss is not the late return
       [reading: the caller idles until the first worker starts, 8–16 µs
       after a gap on Z]. Z confirms the provisional reading below: join
       at once with one helper, late from two. `guidedJ` at floor 0 back to
       back on LogNormal 4,096 and 6,000 reads 1.7–2.0× `guided`; **the cost
       is the wake, not the join** (traces' `SubmitUs`, read 2026-12-07,
       `3e42948`): `submitBatch` waking 11 helpers takes about 17 µs while
       the batch ends by 6.5–8.5 µs, so the helpers finish before the caller
       leaves it, and `guidedJ` reads as `guidedNC`, which never joins.
       `guided`'s median call there falls in a fast mode (wake 2.7–3.0 µs at
       6,000; `guided` and `guidedJ` both have fast and slow calls). A floor
       removes the case (F10r wakes 0–1 helpers there). [OPEN, only if
       floor 0 is chosen: why an 11-helper `submitBatch` takes 3 µs on one
       call and 17 on another on Windows.] (4)
       After a sleep `vec` runs at about 2× the busy cost (Poisson 19–21
       against 10.4); four LogNormal `vec` cells after a sleep read 1.28–1.46
       between processes. (5) The probe build carried 13 clang-cl `getenv`
       deprecation warnings (no `_CRT_SECURE_NO_WARNINGS`), known at setup;
       **fixed 2026-12-07** (prototype `7adc6c7`: `sched_probe` reads the
       environment through `bench_timing::envValue`; `096dbda`: the same for
       `pool_trace`, and its `strtok` replaced). Every `tools/bench` program
       now compiles under clang-cl `/W4 -Wextra` with no warnings; the
       run's data is unaffected (the warnings changed no generated code).
       **Across I, K and M — provisional analysis [DERIVED, M, 2026-12-06;
       to be confirmed by Z's quiet run before anything is decided; Z confirms
       (1), 2026-12-07, Z's line above].**
       Read from the three stage-2 CSVs (`tools/bench/e2_join_by_helpers.py
       <evidence dirs>`: `guidedJ` ÷ `guided` per round-cell, bucketed by
       the helpers the floor woke). (1) **The late join loses only with one
       helper, on every machine**: geometric mean after a busy gap 1.17 (I),
       1.31 (K), 1.08 (M), and 1.21 on I back to back; with two helpers
       1.04, 1.04, 0.92; with three to seven 0.98–1.06 everywhere. So the
       loss is not macOS's late return: with one helper the caller's wait is
       a large share of a two-way split wherever it runs. Reading: **join at
       once when the floor wakes one helper, late from two up**; the yield
       loop stays and the bound stays as a liveness guarantee (it fires on
       Linux after sleeps, tracks on Windows, cannot fire on macOS). One
       rule for every platform; the "two shapes" question is answered
       without a run. (2) **On Apple silicon the sleeping key is the
       caller's cluster, not the time since the previous call**: a 20 ms
       busy gap and a 20 ms sleep look alike by time and differ 8× in cost
       on M (keyed by time, floor 0 after a busy 20 ms gap reads 1.60 of
       the best against F50r's 1.04); the traces show 0.91–1.00 of calls
       starting on an E core after a sleep and none after a busy gap. The
       probe already reads the core (`pthread_cpu_number_np`, macOS 11+).
       Rule: caller on the E cluster → wake every helper (floor 0 is within
       1.03–1.13 of the best in M's sleeping states), else the busy floor.
       Intel Macs need no sleeping key (F25r best or near-best after K's
       sleeps). (3) **The floor**: the row's cost on all three; about 25 µs
       fits K in every state and M's busy states take 25–50. (4) **The
       residual**: on a full wake the late return costs a few percent on
       both Macs and one M cell shows a 6 ms tail (half a process's calls
       waiting for the caller) — a tail-latency hazard, not throughput.
       **Two experiments follow, on M and K** (set up on M 2026-12-06; the
       runbook is under "Stage 2 follow-ups" below): (a) a bounded spin in
       place of the yield, the one unmeasured candidate and the only fix for
       the tail and for the bound on macOS; (b) the E-cluster key built
       into the probe, confirmatory on M (its cells are predictable from
       measured ones), a control on K.
       **Stage 2 follow-ups (M and K) — runbook [set up on M, 2026-12-06;
       user's choice the same day; prototype `383fe2c`].** *Built*:
       `sched_probe` takes
       `SCHED_JOIN_WAIT=spin` (a bounded loop of pause hints that keeps the
       caller's CPU; `cv` and `yield` unchanged; an unbounded wait is always
       `cv`) and the floor suffix `E` (`/F<us><r|t>E`, e.g. `guided/F50rE`:
       at each call's start the caller reads its CPU and, on an efficiency
       core, wakes every helper as floor 0; on a performance core the floor
       applies; where there are no efficiency cores the key never fires and
       the schedule is its plain twin). Rows gain `EKeyFrac` (the fraction
       of timed calls in which the key fired) as the last column and the
       header `ecpus`; nothing else in the output moves, so
       `e2_floor_analyze.py` and K's awk scripts still read the files.
       Tools, all in `tools/bench/`: `e2_followup_run.sh` (both experiments;
       `PART=both|wait|ekey`), `e2_followup_analyze.py <run dir>` (sections
       0–6: correctness; wait part time ÷ cell best, spin ÷ yield, the tail
       as the largest P90 ÷ median, traces; E-key part time ÷ best with
       each E schedule ÷ its twin and ÷ floor 0 and the mean `EKeyFrac`,
       `#cpu` traces), `e2_join_by_helpers.py <stage-2 dirs>` (the
       cross-machine reading above). *The matrix*, every process
       `SCHED_WAKE=batch SCHED_JOIN_US=50`, two rounds: **wait** — one wait
       per process, `yield` and `spin`, the order alternating per round;
       `vec, guided, guided/F25r, guidedJ, guidedJ/F25r, guidedJ/F50r` on
       Poisson and LogNormal at 4,096–25,000 under busy 0, 2, 20 ms and
       sleeping 2, 20 ms, and `vec, guided, guidedNC, guidedJ` on Gamma CDF
       15,000 and 20,000 back to back (K's four-runner state: does a
       spinning caller delay the workers as a joining one did?) and after
       sleeping gaps (M's 4.4 ms wait); each process followed by a traced
       pass (about 30 minutes a round). **ekey** — `SCHED_JOIN_WAIT=yield`;
       `vec`, `guided` and `guidedJ` at floor 0 and at F25r and F50r, each
       floor plain and with `E`, the cheap rows under the same gaps; traced
       passes of `vec, guided/F50r, guided/F50rE, guidedJ/F50r,
       guidedJ/F50rE` with `SCHED_CPU=1` on Apple silicon (about 20 minutes
       a round). *What decides what*: (a) under `spin`, does the bound fire
       where `yield` never did (section 4: `JoinTimeoutFrac` above 0 after
       sleeps, median wait at or under 50 µs), does the first worker start
       as early as under `yield` (a spinning caller that delays its workers
       as `guided` did on K, 34–51 µs, loses the late join's reason), and
       does the tail go (section 3) — if spin keeps the first worker's start
       and the bound is real, spin replaces yield; otherwise yield stays and
       the one-helper rule carries the loss; (b) on M the E schedules should
       read as floor 0 after a sleep (÷F0 about 1.0, key 0.9–1.0) and as
       their twins after a busy gap (÷twin about 1.0, key 0); on K ÷twin
       about 1.0 everywhere and key 0 — the key confirmed as Apple silicon's
       sleeping key, or not. *Run lines*: **K**: pull the prototype branch
       at `383fe2c` or later; the library is unchanged since
       `731e039`, so K's stage-2 Release build serves; rebuild
       `sched_probe.cpp` after it (the probe changed), smoke `SMOKE=1`
       (every row `BitIdentical=1`, the header `join_wait=spin` in the spin
       files and `ecpus=0`), then detached, screen locked, outside the
       sandbox: `PROBE=<probe> LIB=<build>/libstats.a OUT=<evidence dir>
       T=8 MAX_LOAD=2.0 tools/bench/e2_followup_run.sh`; about 1 h 40 min
       plus gates. **M**: `m_followup_launch.sh` in M's work directory
       (`PART=both`, through M's ambient gate as the probe's stand-in,
       screen locked); about 2 h with gates. **Report** under
       `docs/bench-evidence/<date>-<machine>-e2-followup/` on the prototype
       branch (`git pull --rebase` first) with `tables.md` from the analysis
       script, one line here per machine. **Stop and report** on
       `BitIdentical=0`, a hung probe or a gate that never passes. Z is not
       needed for either experiment; Z's stage 2 is the other open run.
       *Checked on M (2026-12-06, unquiet, so no timing is a result)*: probe
       rebuilt against the stage-2 Release library, hooks clean; `SMOKE=1`
       of both parts, 200 timed and 102 traced rows, all bit-identical, no
       gap over 1.5×; the spin files' header reads `join_wait=spin`,
       `ecpus=4`; after the 2 ms sleep the E schedules fired on 0.99–1.00 of
       calls and ran 3.8–4.0 E-core runners against their twins' 1.8, after
       the busy gap on none; the analysis script read every section.
       **M, done 2026-12-07** [DERIVED] (prototype
       `docs/bench-evidence/2026-12-07-m1-e2-followup/`, `2405547`, run at
       `383fe2c` through M's gate wrapper; 40 gates at 3.20–7.79%, none retried; 2,396
       timed and 1,092 traced rows, all bit-identical; sleeping gaps 3.0 and
       27–30 ms on the locked screen). (a) **The spin does what it was built
       for and is not a replacement on M.** Under `spin` the caller is back
       within the bound (median wait 0.3–24 µs against 21–40 busy and
       159–193 after a sleep under `yield`; the bound fires on 0.1–2.3% of
       calls where `yield` fired on none) and the parks go (2 of 212 traced
       `guidedJ` cells with a single wait over 2 ms against 22, the largest
       19.4 ms). But a caller that keeps its CPU delays its first worker
       after a busy gap exactly as a joining caller does (19–30 µs against
       7–10 under `yield` and 19–27 under `guided`; Gamma CDF back to back
       13.7 against 5.2): on M the yield's gain is the running core it hands
       to the first helper, not the claim it defers. In timing `guidedJ`
       under `spin` ÷ `yield` is 1.125 and 1.204 after busy 2 and 20 ms
       (worst 2.15, LogNormal 4,096–6,000 after 20 ms), 1.03–1.04 back to
       back, level after sleeps and on Gamma CDF (0.96–1.06, the process
       spread 0.99–1.06). Open for K: whether a spinning caller brings back
       the four-runner state, which M cannot show. (b) **The E-cluster key
       is confirmed**: after a sleep it fires on 98–100% of calls and the `E`
       schedules read as floor 0 (÷ floor 0 0.99–1.005; ÷ their twins
       0.61–0.67 at F50, 0.83–0.86 at F25; 3.8–4.0 E-core runners against
       1.9), after a busy gap and back to back it never fires (0.00–0.02)
       and they read as their twins (0.996–1.013). `guided/F50rE` is within
       1.02–1.03 of the best after every gap and 1.13 back to back: worst
       state 1.132 against 1.338 for stage 2's `guided/F25r`; `guidedJ/F50rE`
       the same within 0.02. M's reading; K's run and the user decide.
       **K, done 2026-12-07** [DERIVED] (prototype
       `docs/bench-evidence/2026-12-07-kabylake-e2-followup/`, `e4cf24f`;
       run at `383fe2c` on the stage-2 library, probe rebuilt;
       loads 1.39–1.99; two rounds; 2,396 timed and 1,396 traced rows, all
       bit-identical; `ecpus=0`). (a) **Spin makes the bound real but
       loses the first worker's early start**: under spin the bound ends
       23–65% of `guidedJ`'s waits after a gap (yield: none), and the
       longest wait after a sleep falls from 0.5–2.8 ms to 62–232 µs. But
       the first worker starts at 61 µs after a busy 20 ms gap (yield 9.4,
       `guided` 61.5) and 76–89 µs after a sleep (yield 46–49), because
       the spinning caller holds a CPU the woken helper needs. On Gamma CDF
       back to back K's four-runner state returns (5.0 runners against
       7.8; `guidedJ` 1.315 of the best against yield's 1.000). On cheap
       rows with a full wake spin ÷ yield is 1.01–1.02. With one to three
       helpers after a busy gap it is 0.90–0.93, still behind
       `guided/F25r`. The P90 ÷ median tail does not shrink. By the
       runbook's test, **yield stays on K**; spin's one gain, the one-helper
       case, is what the one-helper rule covers. (b) **The E key is
       inert on K**: `EKeyFrac` 0 in every cell, each E schedule ÷ its twin
       0.97–1.01 per state.
       **E2 across all four — the decision options [DERIVED, Z,
       2026-12-07; nothing here is decided].** One script over the four
       stage-2 directories (`e2_cross.py`, on Z, uncommitted): each cell's
       time ÷ the best schedule in that cell, geometric mean per state
       (back to back, busy 2 and 20 ms, sleeping 2 and 20 ms), and the
       worst state per machine. Composite rules are picked cell by cell
       from measured schedules, not run as such; E4 measures the rule
       that ships. Caveat: the cell best includes process modes (K's Gamma
       CDF after a sleep reads 67 or 116 ns under the same rule), so
       compare rules on the same cells, not the absolute values.
       Worst state on cheap rows (Poisson, LogNormal 4,096–25,000):

       | Rule | I | K | M | Z |
       |---|---|---|---|---|
       | `guided`, floor 0 | 1.074 | 1.264 | 1.604 | 1.538 |
       | `guidedJ`, floor 0 | 1.080 | 1.262 | 1.642 | 1.560 |
       | `guided/F10r` | 1.076 | 1.255 | 1.528 | 1.283 |
       | `guided/F25r` | 1.105 | 1.140 | 1.364 | 1.365 |
       | `guidedJ/F25r` | 1.147 | 1.176 | 1.435 | 1.393 |
       | J1/F25r (at once with 1 helper) | 1.098 | 1.169 | 1.423 | 1.372 |
       | JF/F25r (late only on a full wake) | 1.101 | 1.135 | 1.388 | 1.365 |
       | R/F25 (JF + M's E key, at once) | 1.101 | 1.135 | 1.185 | 1.365 |
       | R/F10 | 1.080 | 1.265 | 1.526 | 1.302 |
       | `guided/F25t` (tier's cost) | 1.102 | 1.223 | 1.367 | 1.510 |
       | `guidedNC` | 2.420 | 1.284 | 1.583 | 1.541 |

       Gamma CDF after a sleep: every rule with the row's cost within
       1.00–1.04 on I and Z and 1.02–1.13 on M; K's 1.30–1.34 is its
       bimodal process mode, the same for every rule; the tier's cost
       2.15–2.22 on Z. Back to back on Gamma CDF (follow-ups, yield):
       `guided` ÷ `guidedJ` 1.32–1.48 on K, 0.99–1.00 on M.
       *Settled by the data* (no live alternative): the row's cost, not
       the tier's; `guidedNC` stays out; the yield loop, not `cv` or
       `spin`, and the 50 µs bound (100 µs reads the same); on Apple
       silicon the caller's cluster is the sleeping key; no time-since-
       last-call key anywhere (I's and Z's sleeping states are within
       1.08 and 1.30 of the best without one, K's key is inert).
       *Decision 1, the join*: (a) late join always (decided base,
       2026-12-04): at F25r its worst state is 2–5% above joining at
       once (`guidedJ/F25r` against `guided/F25r`), and carries macOS's tail (one M
       cell 16.6×, single waits to 19 ms); (b) J1, at once with one
       helper and late from two (the provisional reading); (c) **JF, late
       only when the floor wakes every helper, at once otherwise**:
       keeps K's costly back-to-back case (the only measured gain of the
       late join, 1.32–1.48) and joining at once's 2–5% where a floor
       trims the wake; equal to or better than J1 on every machine
       (K 1.135 against 1.169, M 1.388 against 1.423). **Recommended
       [Z]: (c), and with the E key firing the caller joins at once**
       (M after a sleep: `guided` floor 0 1.07–1.16 against `guidedJ`'s
       1.18–1.27 with the tail); the bound and "a pool thread never
       waits" stay.
       *Decision 2, the floor's value*: (a) one value, 25 µs of the row's
       cost, everywhere: worst states 1.101 I, 1.135 K, 1.185 M (with the
       E key), 1.365 Z; (b) **a per-tier table value, as the crossovers
       are**: 25 µs on kAvx2 and kNeon, 10 on kAvx512 (Z's worst 1.302),
       10 or 25 on kAvx (1.080 against 1.101). R at those values is within
       2% of the best rule in the table on I, K and Z (Z: `guided/F10r`
       1.283); M's follow-up measured `guided/F50rE` at 1.132 in its own
       matrix. **Recommended [Z]: (b)**,
       initial values as above and captured in step 7 with the
       crossovers; it adds a column, not a mechanism.
       **Per tier or per OS? [DERIVED, Z, 2026-12-07; user asked].** The
       helpers woken are N × cost ÷ F: the cost per element is the tier's
       (ISA and core), the floor F in µs is the price of waking a helper,
       which belongs to the OS scheduler and topology. Four machines
       cannot separate the keys (each OS but macOS has one machine, each
       tier one), but two readings point at the OS for F: K and M, two
       tiers on one OS, share 25 µs once M has the E key; and Z's 10 µs
       is not a faster wake (first worker after a gap 7–16 µs on Z,
       8.5–10 on K) but a cheaper element: Z at F10 and K at F25 wake one
       helper per about 1,000 Poisson and 4,000–5,000 LogNormal elements
       (busy costs: Poisson 10.4 against 22, LogNormal 2.06 against 6.0
       ns). So F per OS: macOS 25, Windows 10, Linux 10 or 25 (I is flat
       between them); and per row the cost per tier, the table of
       decision 3 holding F[OS] ÷ cost[tier][row]. A Linux AVX-512 server
       then takes Linux's F with AVX-512's costs, not Z's Windows F. M's
       busy states prefer F50 (1.04 against F25's 1.12–1.19), which no key
       explains. A cheap discriminator, not planned: K's stage 2 again
       under `LIBSTATS_MAX_SIMD_TIER` capped to AVX (same OS, higher
       costs): a best F that stays at 25 µs is an OS key, one that moves
       with the cost is a tier or element key.
       *Decision 3, where the row's cost comes from*: the probe measures
       it per process; the library cannot. (a) **a per-tier minimum of
       elements per helper per row (F ÷ cost), a table beside the
       crossovers**, captured in step 7: deterministic, no new path;
       (b) a calibration call at first use: adapts to the machine, but
       adds a timing path E4 cannot test deterministically. **Recommended
       [Z]: (a)**.
       *Decision 4, the sleeping key on Apple silicon*: build it (the
       caller's core read at each call, `pthread_cpu_number_np`, macOS
       11+; on an E core every helper wakes and the caller joins at once)
       or leave M's sleeping states at 1.21–1.36 of the best under F25r
       (1.56–1.83 under F50r). **Recommended [Z]: build it**; inert where there are no
       E cores.
       *Not decided by E2, still open for step 5*: E3 (the cost per claim
       and large sizes; contention at 12 threads on Z), E4 on the rule as
       built, the WORK_STEALING removal proposal, Windows worker pinning,
       `LIBSTATS_THREAD_COUNT` kept or removed, the 1.25× margin in
       `derive_threshold_rows.py`. Z's [OPEN] on Windows `submitBatch`
       variance is moot unless kAvx512's floor is 0.
       **E2 decided [user, 2026-12-07]** (from the options above; it
       amends "Decided: the late join as the base", 2026-12-04, in its
       join rule only). Kept from E1 and the late join: B with guided
       pieces (divisor 2), a thread per logical CPU, helpers woken in one
       operation (`submitBatch`), `guidedNC` out, the row's cost (not the
       tier's), the yield loop with a 50 µs bound, a pool thread never
       waits. **(1) The join**: the caller joins late (waits, yielding,
       until the first helper enters or the bound passes) only when the
       floor wakes every helper; otherwise it joins at once; and when the
       E-cluster key fires it wakes every helper and joins at once. **(2)
       The floor's value is keyed by OS, the cost by tier**: F = 25 µs on
       macOS, 10 µs on Windows, 25 µs on Linux (I reads 1.080 at 10
       against 1.101 at 25; 25 wakes fewer helpers on the unmeasured Linux
       machines). [Superseded for Windows, user, 2026-12-10: 25 µs, since
       10 costs Z 40–60% on the cheapest row after a long gap; "E4 on Z"
       under the E4 runbook. F is now 25 µs everywhere.] The helpers woken are N ÷ (F[OS] ÷ cost[tier][row]),
       capped at T−1. **(3) The cost source**: a per-tier table of each
       row's cost per element (or the elements per helper it implies),
       beside the crossovers in `dispatch_thresholds.h`, captured in step
       7; no calibration at run time. **(4) The sleeping key on Apple
       silicon**: built, from the caller's core read at each call
       (`pthread_cpu_number_np`); inert where there are no efficiency
       cores; no time-since-last-call key anywhere.
       *Why the K tier-capped check is not run first* [user agreed]:
       whichever key is right, the code is the same (one table read at run
       time) and only the values change; a misjudged floor costs 2–11% on
       a worst state of the cheap rows (Z at 25: 1.365 against 1.302; K
       at 10: 1.265 against 1.135), never correctness, and Gamma CDF wakes
       every helper under any floor; one machine would not settle it for
       Windows or Linux. **Optional [OPEN]**: K's stage 2 under
       `LIBSTATS_MAX_SIMD_TIER` capped to AVX when K is otherwise idle (a
       best F that stays at 25 µs is an OS key). **Step 7 adds a floor
       spot-check** in each machine's capture sitting. #307 (thresholds by
       pool state, v3.1.x) is where a floor measured on the machine
       replaces the table values.
       **Implementing the decided rule — who and in what order [user,
       2026-12-07; proposed by Z].** *Implementer: Z*, on
       `proto/v3.0.0-pool-wake`: it built the bounded wait, stages 0 and 1
       and the floor tools, holds the prototype worktree and both Windows
       builds (clang-cl for timing, cl.exe for correctness), and Windows
       is where the wait was the risk. The E key compiles behind
       `__APPLE__` and arm64 (CI builds it on macOS); only M can show it
       firing. A fresh session on Z, design-heavy work on the top model.
       *Order*: (1) **Implement in the library** (not the probe): in
       `ParallelUtils`, one job per batch with an atomic piece index and
       guided pieces (divisor 2), helpers woken with `submitBatch`, the
       caller taking part; the join (late only on a full wake, the yield
       wait bounded at 50 µs; at once otherwise and under the E key); a
       pool thread never waits; the first exception rethrown in piece
       order; the floor F[OS] (macOS 25 µs, Windows 10, Linux 25; Windows
       25 since E4, user 2026-12-10) and a
       per-tier table of each row's cost per element. **Provisional
       costs** come from each tier's v3.0.0 dispatcher bundle
       (`data/profiles/dispatcher/<stamp>/strategy_profile_run*.csv`,
       VECTORIZED median ÷ batch size at the large sizes, back to back, as
       the floor's busy cost; Z `164cbce`, K `255e1fe`, M and I `cfbb992`)
       and are replaced in step 7. (2) **Correctness on Z**: 137/137 under
       both compilers; FORCE_PARALLEL bit-identical to VECTORIZED (Z's
       checker); the idle-wake guards; a new guard, shown to fail on the
       even split, that a slow worker no longer sets the call's time;
       then CI (Linux ThreadSanitizer, the strict leg, macOS). (3)
       **Native checks**, K and M concurrently, then I: M, the E key fires
       after a sleep and not after a busy gap; K, ThreadSanitizer on
       macOS; I, correctness under `schedutil`. (4) **E3 on Z**: the cost
       per claimed piece at 64 elements, contention on the counter at 12
       threads, no regression from 50,000 to 200,000. (5) **E4 on all
       four**: the exception-order contract; concurrent batches from
       several user threads; nested calls from a pool worker and from a
       user's own parallel loop (no deadlock, a pool thread always joins);
       an abbreviated part C plus part D; Z adds the woken-helper count to
       `sched_probe` first (M's native-checks entry, "Asked of Z"). (6) **The user's decisions
       before the merge**: WORK_STEALING removal (proposed as its own
       change after B lands), Windows worker pinning,
       `LIBSTATS_THREAD_COUNT` kept or removed, the 1.25× margin in
       `derive_threshold_rows.py`. **Gate (6) decided [user, 2026-12-12]**:
       (a) **WORK_STEALING is removed** in v3.0.0, the whole path
       (`Strategy::WORK_STEALING`, every distribution's work-stealing
       lambdas, `WorkStealingPool` and its tests, stale comments), as its
       own change after the merge, with the `thread_pool.h` clean-up
       under "Smaller items"; a "Breaking" entry in `CHANGELOG.md` and a
       line in `MIGRATION_GUIDE.md`; no hint for users. (b) **No worker
       pinning on any OS**: only `src/work_stealing_pool.cpp` pins
       (`SetThreadAffinityMask`, `pthread_setaffinity_np`); the new
       `ThreadPool` does not, and (a) removes the rest. Z's data: pinning
       leaves the median wake at 30–36 µs and adds a tail to 25 ms.
       (c) **`LIBSTATS_THREAD_COUNT` stays**, a documented interface: the
       only remedy under an affinity mask or a container quota until the
       library reads them (the pool review's gap 5). (d) **The 1.25×
       margin goes into `scripts/derive_threshold_rows.py`** (or the
       `analyze_crossovers.py` crossover it uses, today the smallest size
       where PARALLEL < VECTORIZED at it and every larger size): the
       smallest size where PARALLEL × 1.25 ≤ VECTORIZED at it and every
       larger size, on profiles taken with `--spaced` (2 ms). On dev after
       the merge, before step 7's capture. (e) **v3.0.0 states "default
       floating-point environment"** as a batch contract in the release
       documents (the fifth stated cost); passing the caller's MXCSR or
       FPCR state to the helpers is a v3.1.x candidate. (f) **The
       `FreeLibrary` test runs on Z before the merge**: if it hangs, a
       public shutdown goes into v3.0.0; if not, the result is stated.
       Order: (f) before the merge; after it, (a) with (b), then (d)
       before step 7; (c) and (e) are release-document text.
       (7) **Merge the prototype into dev**
       by PR; then step 6 (dependency floors), step 7 (the capture:
       crossovers, the cost tables, the floor spot-check, L1 everywhere),
       the release docs.
       **Design of (1), decided [user, 2026-12-07; Z's session, in
       progress, nothing committed yet].** *The job*: `parallelForSlices`
       stays the batch entry; its template wrapper type-erases the kernel
       and calls a non-template job runner in `src/thread_pool.cpp` (the
       probe's `Job`: shared with late helpers, guided claims of
       max(256, remaining ÷ (2 × runners)) in 64-element blocks, each
       piece through `forEachSliceOfRange`). `parallelFor`,
       `parallelReduce` and `parallelStatOperation` keep their futures.
       *The row reaches the pool as an explicit argument* [user; not a
       thread-local scope]: each of the 66 PARALLEL call sites passes its
       row's elements per helper, F[OS] ÷ cost[tier][row], looked up in
       `dispatch_thresholds.h` (the floor constant and one cost table per
       tier, ns per element); a call without a row has no floor and wakes
       every helper. No helper: one kernel call over [0, N). *Full wake*
       means helpers woken = T−1; only then, and with the E key not
       fired, the caller waits. *The default thread count becomes the
       logical CPUs now* [user], `LIBSTATS_THREAD_COUNT` staying as the
       override until its own decision. *A pool thread* is a worker of
       any `ThreadPool`, flagged by a `thread_local` set in `workerLoop`;
       other threads' waits are bounded at 50 µs. *After a throw the
       other pieces keep running* [user; not cancelled], as #118 has it:
       the thrower skips the rest of its piece, the caller waits for
       every element, and the exception of the lowest-starting piece that
       threw is rethrown (the lowest throwing element's, whatever the
       piece boundaries). *The slow-worker guard*: the first helper to
       enter the kernel busy-waits per element; exact check, its elements
       ≤ N ÷ (2 × runners) plus a block (the even split gives N ÷ T);
       measured check, the call under 0.75 of its even-share time.
       *Provisional costs*: VECTORIZED median ÷ size, median over the
       three runs and the sizes 10,000–100,000 of each tier's bundle;
       SSE2 and no-SIMD take kAvx's.
       **(1) and (2) on Z, done 2026-12-07 [DERIVED; prototype `0bd8651`,
       then `0b8e3a7` for two pre-commit findings; pushed; CI green].** As designed above, with two refinements: the
       guard's exact bound is 3/4 of an even share (the first claim is
       at most half a share; the rest allows a later, smaller claim on a
       loaded machine), and the E key is read on every call, row or not.
       New: `scripts/derive_row_costs.py` (the cost tables from a
       bundle; step 7 reruns it), `tests/test_pool_slow_worker_guard.cpp`,
       and `accuracy_sweep - --strategy-identity parallel|scalar` (Z's
       FORCE_PARALLEL checker was never committed and is not on Z; this
       rebuilds it: each instance's pdf, logpdf and cdf grid tiled to
       nine sizes from 4,096 to 100,003, compared with FORCE_VECTORIZED
       bit for bit; exit 2 on a mismatch, a hash of the output).
       `sched_probe`'s `even` rule now runs the library's job (no even
       split is left to call). **Shown on Z** (clang-cl 22 and cl.exe
       19.52, Release): 0 warnings each; correctness 138/138 each (the
       137 and the new guard; the idle-wake guards among them);
       FORCE_PARALLEL bit-identical to FORCE_VECTORIZED in 4,779 calls
       at 12 (the default now), 6 and 7 threads, one hash, where
       FORCE_SCALAR mismatches 2,142 calls; the slow-worker guard
       compiled against `3e42948`'s headers (the even split) fails both
       checks under both compilers (the slow thread ran 16,384 of
       196,608 elements, every call 160 ms) and passes on the job (at
       most 8,192 elements, 45–80 ms). Two tests that asserted the even
       split are rewritten for claimed pieces (call shape and cover; the
       #118 order with the higher piece throwing first in time), one is
       added (a floor above the batch is one call on the caller), and
       the thread-count tests expect the logical CPUs. **Not done
       here**: no timing (none asked); the E key has only compiled
       nowhere yet (CI's macOS leg builds it; M shows it firing).
       `docs/` and `AGENTS.md` now describe the job, the floor and the
       logical-CPU default (Z, 2026-12-07, with the `lib` probe rule;
       "Native-checks runbook" below); `CHANGELOG.md` and
       `MIGRATION_GUIDE.md` wait for the release documents. **CI on the prototype head `0b8e3a7`: green**
       (run 47959912096, 2026-12-07; every leg, with Linux
       ThreadSanitizer, ASan/UBSan, the strict leg, macOS AppleClang, the
       first build of the E key, and the corvus canary, which passes now
       that the branch has dev's pin). The run on `0bd8651` (47957969651)
       failed only in Pre-commit (`derive_row_costs.py` not executable;
       a blank line ending the stage-2 `tables.md`) and was cancelled
       by the second dispatch. (3), the native checks by the runbook
       below, is done on K, M and I. **Next**: (4) E3 on Z.
       **Native-checks runbook (K and M concurrently, then I) [Z,
       2026-12-07].** No timing is a result here; nothing needs a locked
       screen or a quiet gate, only that no other build or session runs
       during the guard and the probe. On the Macs run every binary
       outside the Claude Code sandbox. *The E-key probe is written (on
       Z) and M only builds and runs it*: `sched_probe`'s new `lib` rule
       calls `ParallelUtils::parallelForSlices` with the row's
       `detail::elementsPerHelper`, as a distribution does, reads the
       caller's cluster at each call's start and counts the threads that
       ran a kernel call; a `#lib` line per cell reports
       `ElementsPerHelper`, `FloorHelpers`, and for calls that started on
       a performance and on an efficiency core the count, the median and
       the largest number of runners, with `OverOnP` the performance-core
       calls that had more runners than the floor's helpers plus one.
       Built warning-free under clang-cl and run on Z (`ecpus=0`: every
       call a P call, `OverOnP=0`, runners at most the floor's helpers
       plus one, all bit-identical). **The `lib` rule and the `docs/` and
       `AGENTS.md` updates are prototype `3e96f77`, pushed** (it
       changes no library or test source, so CI's run on
       `0b8e3a7` stands and none was dispatched).
       *Every machine (K, M, I), in this order*: (a) Session start as
       `AGENTS.md` has it; in the prototype worktree `git fetch origin`,
       `git pull --rebase` to `3e96f77` or later; `system_inspector
       --quick` after the build, the tier as expected (K AVX2, M NEON, I
       AVX). (b) Release build of the whole tree in the machine's
       existing Release directory, the log kept: `cmake --build <build>
       --parallel 2>&1 | tee build.log`; `thread_pool.h` and
       `dispatch_thresholds.h` changed, so nearly everything recompiles.
       **0 warnings** (`grep -c "warning:" build.log`). (c) `ctest
       --test-dir <build> --output-on-failure -LE "timing|benchmark" -j
       <half the logical CPUs>`: **138/138** (the 137 and
       `test_pool_slow_worker_guard`; the thread-count tests now expect
       the logical CPUs, 8 on all three). (d) The identity check, at
       three thread counts: `<build>/tools/accuracy_sweep -
       --strategy-identity parallel`, then the same with
       `LIBSTATS_THREAD_COUNT=4` and `=7` in the environment. Each
       prints one line, `isa=… threads=… calls=4779 mismatched=0
       hash=…`, and exits 0; the hash is the same at the three counts
       and differs between ISAs (Z: `8b24693940573814` under clang-cl).
       Then the control, `… --strategy-identity scalar`: it must exit 2
       with `mismatched` above 0 (Z: 2,142), or the check compares
       nothing. (e) The slow-worker guard five times: `ctest --test-dir
       <build> -R test_pool_slow_worker_guard --repeat until-fail:5
       --output-on-failure`. (f) The probe, built after the library as
       E1's setup step 2 has it ("Step 5, E1 runbook", Setup; M: no x86
       definitions, `-L/opt/homebrew/lib`; K and I: their tier
       definitions), `-Wall -Wextra`, 0 warnings. Then, with
       `LIBSTATS_THREAD_COUNT` unset: `for m in busy sleep; do
       SCHED_GAP=$m <probe> Poisson,LogNormal 10000,15000 2000,20000
       vec,lib; done > lib_rule.txt`, about 40 s; twice more into
       `lib_rule2.txt` and `lib_rule3.txt`. Every data row
       `BitIdentical=1`; the header `T=8` and `ecpus=4` on M, `ecpus=0`
       on K and I. On K and I this is the control: every `#lib` line
       `CallsOnE=0` and `OverOnP=0`.
       *M adds, the E key (the reason M runs)*: from the `#lib` lines of
       the three files. NEON's floor: Poisson 2,545 elements per helper
       (3 helpers at 10,000, 5 at 15,000), LogNormal 5,980 (1 and 2);
       report the values printed. **Expected**: (1) after a *sleeping*
       gap the key fires: `EKeyFrac` (= `CallsOnE` ÷ calls) 0.9–1.0 in
       every `lib` cell (M's follow-up read 0.99–1.00 on the probe's own
       key), and the median `RunnersOnE` is above `FloorHelpers` + 1
       (every helper was woken; up to 8), clearest on LogNormal 10,000,
       where the floor alone gives 2; (2) after a *busy* gap it does
       not: `EKeyFrac` 0 or near it, the median `RunnersOnP` at most
       `FloorHelpers` + 1; (3) in every cell `OverOnP` is 0 or a handful
       (the probe's read of the cluster and the library's are two reads;
       a caller that changes cluster between them is counted on the
       wrong side). The timings in these files are not a result. If the
       sleeping cells start on P (`EKeyFrac` low) the key had no chance
       to fire, which is a finding about placement on that day, not a
       defect: repeat once with the screen locked, as M's follow-up ran,
       and report both.
       *K adds*: (1) **ThreadSanitizer on macOS**, before or after the
       steps above, not during the guard: `cmake -B build-tsan
       -DCMAKE_BUILD_TYPE=RelWithDebInfo -DLIBSTATS_BUILD_TOOLS=OFF
       -DLIBSTATS_BUILD_EXAMPLES=OFF "-DCMAKE_CXX_FLAGS=-fsanitize=thread
       -fno-omit-frame-pointer" -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=thread
       -DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=thread`, `cmake --build
       build-tsan --parallel 4`, then the whole correctness set, as CI's
       Linux leg runs it (every distribution's PARALLEL path now goes
       through the job, so five tests no longer cover the change):
       `LIBSTATS_STRESS_SCALE=0.1
       TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1:suppressions=$PWD/tests/tsan.supp
       ctest --test-dir build-tsan --output-on-failure -LE
       "timing|benchmark" --parallel 2`. Report the pass count and every
       `WARNING: ThreadSanitizer` with its stack. If only the
       slow-worker guard's *timed* check fails under the instrumented
       build, report it and its numbers; its element check must hold.
       (2) **The guard fails on the even split on macOS** (the platform
       where a late worker was first seen; `AGENTS.md`, "Testing"; Z
       showed it on Windows): a scratch worktree at `3e42948`
       (`git worktree add ../libstats-guard-unfixed 3e42948`), copy
       `tests/test_pool_slow_worker_guard.cpp` into its `tests/`, append
       to its `tests/CMakeLists.txt` the line
       `create_libstats_gtest(test_pool_slow_worker_guard
       test_pool_slow_worker_guard.cpp)`, Release configure, `cmake
       --build <dir> --target test_pool_slow_worker_guard`, run the
       binary. **Expect both checks to fail** (on Z the slow thread ran
       its whole even share, 16,384 of 196,608 elements at 12 threads,
       and every call took 160 ms). A guard that passes there is a
       stop-and-report. Remove the worktree; nothing from it is
       committed.
       *I adds*: confirm the governor before and after
       (`cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`
       reads `schedutil`), GCC or Clang as I's Release build uses, and
       run step (e) ten times (`until-fail:10`): the guard's timed
       check under a ramping clock is what I adds; report each failure
       with its two numbers.
       *Report*: the evidence on the prototype branch under
       `docs/bench-evidence/<date>-<machine>-native-checks/`
       (`build.log`'s warning count, the ctest summary, the identity
       lines, `lib_rule*.txt`, K's ThreadSanitizer summary and the
       unfixed guard's output), `git pull --rebase` first, committed
       with the user present; then one entry here under this runbook:
       done, head, compiler, warnings, `n/138`, the identity lines
       (calls, mismatched, hash, the scalar control's count), the
       guard's runs, and M's `#lib` table or K's two additions.
       **Stop and report** (no fix to library code without the user's
       decision, since the other machines then rerun): a warning; a
       failing test; `mismatched` above 0 or a hash that differs
       between thread counts; a scalar control that exits 0; a
       ThreadSanitizer warning; a hung test or probe (a caller waiting
       on a helper that never comes); `BitIdentical=0`; on M, `OverOnP`
       beyond a handful, or `RunnersOnE` no higher than the floor
       allows where `EKeyFrac` is high (the key read but did not wake);
       on K, the guard passing on the even split.
       **K, native checks done 2026-12-07** [DERIVED] (prototype `3e96f77`,
       AppleClang 15.0.0, corvus v1.2.1; evidence on the prototype branch,
       `docs/bench-evidence/2026-12-07-kabylake-native-checks/`, `efeebea`).
       No stop condition. AVX2; Release build 0 warnings; **138/138**.
       Identity: `calls=4779 mismatched=0 hash=adb0bb765d3e93d` at 8 (the
       default), 4 and 7 threads, exit 0 each; the scalar control
       `mismatched=1935`, exit 2. The slow-worker guard passes 5/5 (8,192 of
       131,072 elements on the slow thread, 80.2 ms a call). Probe 0
       warnings; the `lib` rule's three passes have 96 rows, all
       `BitIdentical=1`, `T=8`, `ecpus=0`; every `#lib` line `CallsOnE=0`,
       `OverOnP=0`, runners at most the floor's helpers plus one (LogNormal
       3 at 10,000 and 5 at 15,000; Poisson 8, its floor capped at 7
       helpers). **K's two additions**: ThreadSanitizer on macOS, the whole
       correctness set, 138/138 and no `WARNING: ThreadSanitizer` (the
       guard's timed check held instrumented); the guard on the even split
       (`3e42948`) **fails both checks** (the slow thread ran its whole
       share, 16,384 of 65,536 at 4 threads, every call 160.4 ms against a
       120 ms bound).
       **M, native checks done 2026-12-07** [DERIVED] (prototype `efeebea`,
       library as `3e96f77`, AppleClang 21.0.0, corvus v1.2.1; evidence on
       the prototype branch, `docs/bench-evidence/2026-12-07-m1-native-checks/`, `b29c824`).
       **One stop condition is met as written, on Poisson; the reading
       below is accepted [user, 2026-12-08]: the E cluster's size, not the
       key.** NEON; Release build 0 warnings; **138/138**.
       Identity: `calls=4779 mismatched=0 hash=4f4cfc92e89b7c79` at 8 (the
       default), 4 and 7 threads, exit 0 each; the scalar control
       `mismatched=1701`, exit 2. The slow-worker guard passes 5/5 (8,192
       of 131,072 elements on the slow thread, 80.2–80.6 ms a call). Probe 0
       warnings; three `lib` passes, 96 rows, plus one pass with the screen
       locked, 32 rows, all `BitIdentical=1`, `T=8`, `ecpus=4`; `OverOnP=0`
       in all 64 `#lib` lines. NEON's floor: Poisson 3 helpers at 10,000
       and 5 at 15,000, LogNormal 1 and 2. **The key fires after a sleep**:
       `EKeyFrac` 0.91–1.00 in every sleeping cell (1.00 in all eight
       locked ones). On LogNormal 3–4 threads run where the floor allows 2
       or 3. **But at most 4 threads ever run after a sleep**, so on Poisson,
       where the floor already allows 4 and 6, runners are no higher than
       the floor allows: the runbook's stop condition as written. Reading
       [DERIVED, not proven by these counters, which count runners, not
       woken helpers]: after a sleep the process is on the 4-core E
       cluster and the P cores do not come up within the call. Calls that
       started on E after a *busy* gap, with P awake, ran up to 6 and 7
       threads, so the key wakes every helper. **After a busy gap** the key
       stays near 0 when locked (`EKeyFrac` ≤ 0.05) and in main pass 1, but
       in passes 2 and 3, run while the load still fell from the test step
       (13 → 9), up to 0.31 of a busy cell's calls started on E. The key
       fired on those as designed; this is caller placement.
       **Asked of Z, with E4's preparation [user, 2026-12-08]: a
       woken-helper count in `sched_probe`'s `#lib` line**, beside the
       threads that ran a piece (e.g. `WokenOnP`/`WokenOnE`, median and
       largest), so M can show whether the key wakes all 7 helpers after
       a sleep or only enough to fill the 4 E cores. Larger sizes cannot
       settle it: the floor gives a call about one helper per 25 µs of
       work, so any call long enough for the P cores to come up already
       has all 7 from the floor (NEON, 100,000 elements: Poisson 39,
       LogNormal 16, capped at 7). M reruns the sleep cells with the
       count in its E4 sitting; nothing else on M waits for it.
       **Done on Z, 2026-12-08 [prototype `3c5702e`, pushed; CI
       green].** The pool counts the
       tasks it queues (`ThreadPool::getSubmittedTaskCount`, beside
       `getSubmitLockCount`; one relaxed add under the queue lock), and
       the `lib` rule reads the difference across each call: the `#lib`
       line gains `WokenOnP`, `MaxWokenOnP`, `WokenOnE`, `MinWokenOnE`
       and `MaxWokenOnE`. Under the key every E call must read T−1 (7 on
       M), so **M's check is `MinWokenOnE=7` in the sleeping cells**,
       where the floor alone gives 1–5. Two tests: the count itself, and
       `parallelForSlices` waking exactly the floor's helpers (none
       above the batch, count ÷ elements per helper below, all with no
       floor; on Apple silicon the floor's count or all). On Z: 0
       warnings and 138/138 under clang-cl and cl.exe; `WokenOnP` reads
       the floor's helpers in every cell (Poisson 8 and 11, LogNormal 2
       and 3), `OverOnP=0`. M's rerun line is the runbook's step (f)
       with `SCHED_GAP=sleep` only.
       **I, native checks done 2026-12-08** [DERIVED] (prototype `6732e4e`,
       library as `3e96f77`, GCC 13.3.0, corvus v1.2.1, governor
       `schedutil` before and after; evidence on the prototype branch,
       `docs/bench-evidence/2026-12-08-ivybridge-native-checks/`, `433b1f0`).
       No stop condition. AVX; Release build 0 warnings; **138/138**.
       Identity: `calls=4779 mismatched=0 hash=2bbe58c1e650ecc5` at 8 (the
       default), 4 and 7 threads, exit 0 each; the scalar control
       `mismatched=1926`, exit 2. **The slow-worker guard under the ramping
       clock**: `until-fail:10` passes 10/10, and ten more runs of the
       binary pass, 50 trials: the slow thread ran 8,192 of 131,072
       elements in 49 and 7,680 in one (bound 12,288), each call 80.2 ms
       and one 75.2 ms (bound 120 ms). Probe 0 warnings; the `lib` rule's
       three passes have 96 rows, all `BitIdentical` 1, `T=8`, `ecpus=0`;
       every `#lib` line `CallsOnE=0`, `OverOnP=0`, runners at most the
       floor's helpers plus one (kAvx: Poisson 657 elements per helper and
       LogNormal 1,811; LogNormal 10,000 has 5 helpers and at most 6
       runners, the other three cells are capped at 7 and reach 8). The
       guard was not run on the even split here (K and Z showed it; not
       asked of I). **The native checks are complete on K, M and I; next
       is (4), E3 on Z.**
       **(1) on K, done 2026-12-04** [DERIVED] (prototype `bbb1e20`,
       library rebuilt with `submitBatch`; `docs/bench-evidence/2026-12-04-kabylake-e2-recheck/`,
       `b4ac05b`; quiet, loads 1.56–1.99; four rounds, the wake order
       alternating; 96 rows, all bit-identical). **The loss remains, and the
       batch wake makes it larger**: `guided` ÷ `guidedNC` at gap 0 is
       1.01–1.33 under the loop (means 1.10, 1.19) and 1.33–1.47 under the
       batch in three of four rounds (the fourth a slow process throughout).
       In that state `guided` reads 85.6–87.5 ns every time and `guidedNC`
       59.2–64.7. Trace: with the batch wake and the caller working, **only
       four threads run** (the caller and three workers, 323–333 ns per
       element, one per core; the caller does 24.6–24.7%), the first worker
       starts at 45–48 µs and the other four only as the work runs out;
       without the caller all eight start within 7–8 µs. The loop spreads
       the wakes (7.6–25.9 µs) and 5–8 threads run. Reading, not traced:
       after one `notify_all` from a running caller, macOS fills the idle
       physical cores and leaves the hyperthread siblings idle. So **gate
       (a) is not enough on K**, and (2) applies, under the batch wake.
       Before (2), an implementation choice may remove the cause [OPEN,
       user]: the caller wakes the batch and blocks until the first worker
       claims a piece, or joins only once its helpers have started.
       **The late join on K, done 2026-12-04** [DERIVED] (prototype,
       `docs/bench-evidence/2026-12-04-kabylake-e2-join/`, `c9687ce`; probe
       rule `guidedJ`: the caller wakes its helpers, blocks on the job's
       condition variable until the first enters, then claims; quiet, loads
       1.78–1.99; four rounds, both wakes; 128 rows, all bit-identical).
       **`guidedJ` removes K's back-to-back cost**: ÷ `guidedNC` 0.94–1.07
       in every round-cell under either wake, against `guided`'s 1.06–1.18
       (loop) and 1.17–1.46 (batch; 1.34–1.46 in 7 of 8). Trace: the first
       worker starts at 8.3–10.1 µs under the batch wake (`guidedNC`
       8.4–10.9, `guided` 34–51), 7–8 runners, the caller 12.2–13.0% of the
       elements at the workers' speed. On K the caller's share buys nothing,
       so `guidedJ` matches `guidedNC` rather than beating it; where a busy
       caller has a head start (I) it keeps that share. **The decision this
       feeds [OPEN, user after I]**: if I keeps its gain under `guidedJ`,
       the caller always takes part with the late join, and the fine gap
       sweep (2) and its threshold are not needed.
       **I, done 2026-12-04** [DERIVED] (prototype branch,
       `docs/bench-evidence/2026-12-03-ivybridge-e2-join/`, `e1535dd`, run at
       `c9687ce`; `schedutil`, load gate 0.04–0.28 at every start; 240 timed
       and 144 traced rows, all bit-identical). **`guidedJ` keeps `guided`'s
       gain over `guidedNC` after both busy gaps**: 0.32–0.41 after 20 ms and
       0.86–0.93 after 2 ms, under either wake (`guidedJ` ÷ `guided`
       0.94–1.02, and 0.89–0.90 in `guidedJ`'s favour at 15,000 after 20 ms
       under the batch wake). Back to back under the batch wake every B rule
       is level (`guidedJ` and `guided` 0.99–1.00 of `guidedNC`); under the
       loop 1.02–1.06, the probe's submit loop's cost, not the join's. Trace:
       K's four-runner state does not occur on I (8 runners under every rule
       and wake but `guidedNC` after 2 ms, 7); after a busy 20 ms `guidedJ`'s
       caller and workers run pieces at 1,041–1,122 ns per element against
       `guidedNC`'s 2,638–3,269, the caller's wait for its first helper
       (15–33 µs under the batch wake) too short to lose the clock it holds.
       **The condition above holds on I**: the caller can always take part
       with the late join and the fine gap sweep is not needed [I's reading;
       user decides, M and Z as controls].
       **M, done 2026-12-04** [DERIVED] (prototype branch,
       `docs/bench-evidence/2026-12-04-m1-e2-join/`, `ffbc620`, run at
       `e1535dd`; M's ambient
       gate passed at 5.0–7.9% for all 16 items, one retry under a Time
       Machine backup; 160 timed and 48 traced rows, all bit-identical).
       **Neutral control**: every B rule level under either wake, `guided` ÷
       `guidedNC` 0.99–1.03 and `guidedJ` ÷ `guidedNC` 0.99–1.04 (0.99–1.02
       outside the one cell beside the backup); K's four-runner state does
       not occur (8 runners under every rule), the first worker starts at
       5–6 µs under `guidedJ` and the batch wake against `guided`'s 13; the
       caller's 18% share is a swap of which thread holds a P core (caller
       pieces 313–319 ns, workers 464 → 495–501 when it takes part), and its
       5–9 µs wait does not move it to the E cluster. The wake does not move
       the medians (submit 3.3–4.0 µs batch against 4.6–6.1 loop). Adds no
       evidence for a threshold; Z is the last control.
       **Z, done 2026-12-04** [DERIVED] (prototype branch,
       `docs/bench-evidence/2026-12-04-zen4-e2-join/`, run at `ffbc620`,
       library with `submitBatch`, 137/137 that afternoon; 12 threads, gap 0,
       through Z's launcher `e2join.ps1.txt`; gates 2.3–5.9%, no standby; 80
       timed and 48 traced rows, all bit-identical). **Neutral control, as
       M**: `guided` ÷ `guidedNC` 0.97–1.03 and `guidedJ` ÷ `guidedNC`
       0.96–1.01 in every round-cell under either wake; `guidedJ` ÷ `guided`
       0.97–1.01; the wake does not move the medians. Trace: K's four-runner
       state does not occur (12 runners under every rule and wake, `guidedNC`
       once 11); the first worker starts within 5.6 µs (7.0 once) with the
       caller joining at once, late or not at all; the caller does 9.3–10.4%
       of the elements. Not traced: on Gamma CDF the trace's submit figure
       reads 16.6–21.0 µs under both wakes, so on that row it does not
       measure the wake. With K and I, the four are consistent with the
       caller always taking part through the late join and no back-to-back
       threshold [Z's reading; user decides].
       **Decided: the late join as the base [user, 2026-12-04; proposed by
       Z the same day].** The caller always takes part through the late join;
       the wait for the first worker is bounded; a pool thread never waits;
       the fine gap sweep is dropped; `guidedJ` joins stage 2's floor matrix
       ((4) under the stage-2 items). *The case* (Gamma CDF, the costly row): `guidedJ` ÷
       `guidedNC` is 0.94–1.07 on K (where `guided` read 1.06–1.46: the only
       measured cost of the caller taking part, gone under either wake);
       0.32–0.41 after a busy 20 ms and 0.86–0.93 after 2 ms on I, level
       back to back under the batch wake (`guidedJ` ÷ `guided` 0.94–1.02:
       the busy caller's gain kept); 0.99–1.04 on M (its 5–9 µs wait does not
       move it to the E cluster); 0.96–1.01 on Z. So one rule replaces gate
       (b): the caller always takes part, through the late join; no second
       key and no back-to-back threshold for the caller (the floor still
       keys on the time since the previous call, for M), one scheduling path
       fewer for E4, and the cause of K's four-runner state removed (the
       workers start before the caller takes a CPU).
       *Dropping the fine gap sweep*: low risk. It existed only to place
       gate (b)'s threshold. Unmeasured under `guidedJ` are K's busy gaps
       between 0 and 2 ms; both ends are fine (level at 0; the caller
       already helped at 2 ms in E1); a dip between, where idle states
       change, is possible but nothing points to one.
       *Residual risks, and how each is met*: (1) **Liveness of the wait
       (the largest)**: the probe's caller waits on a condition variable
       until a worker enters, unbounded. A batch called from a pool thread
       with every worker busy (each perhaps waiting the same way) would
       deadlock, and a pool saturated by other callers' batches would stall
       the caller instead of letting it work. **Design rules**: the wait is
       bounded (the first worker or a time limit, whichever comes first;
       measured first starts are 5–10 µs, and 15–59 µs in the slow cases:
       K's batch wake 34–51 under `guided`, I after a busy 20 ms 15–33, K
       after a sleep 50–59; about 50 µs is the indicated order), and **a
       pool thread never waits** (it joins at once: "a pool thread always
       joins", the WORK_STEALING item). A design requirement, not a
       measurement: E4's nested-call and concurrent-batch tests must show
       both. (2) **Cheap and middle rows are unmeasured under `guidedJ`**
       (only Gamma CDF 15,000 and 20,000 were run). There the caller taking
       part at once helped most (Z LogNormal, `guided` 0.52–0.80 of `even`
       at 6 threads), because the work ended before the helpers woke; under
       the late join the caller idles for the first worker's 1–10 µs on a
       call of 10–20 µs. The floor sends the smallest calls to VECTORIZED;
       the rows between the floor and the costly row are the gap. (3)
       **Sleeping gaps are unmeasured under `guidedJ`** (stage 0 ran
       `guided` and `guidedNC`; I's late join used busy gaps). After a sleep
       every rule was level and the bounded wait caps any loss: low risk.
       *Both (2) and (3) are measured in stage 2* (the addition under the
       floor rules), which replaces the fine gap sweep as the check.
       **Late-join runbook (I, M, Z)**: update the prototype worktree (`c9687ce`
       or later, with `guidedJ` and `tools/bench/e2_join_run.sh`); rebuild the
       Release library (it now has `submitBatch`; I and M built before
       `9351aef`) and run its correctness suite (`ctest -LE
       "timing|benchmark"`, 137/137 plus the five `ThreadPoolSubmitBatch`
       tests inside `test_thread_pool`); build `sched_probe.cpp` after it
       as for E1; smoke test `SMOKE=1` (every row `BitIdentical=1`, the header
       naming the wake). Then detached, screen locked:
       `PROBE=<probe> LIB=<build>/libstats.a OUT=<evidence dir> T=<logical
       CPUs> MAX_LOAD=<gate> G=<gaps> tools/bench/e2_join_run.sh`. **I**:
       `T=8 MAX_LOAD=0.30 G=0,2000,20000` under `schedutil` (I's 3× is after
       a busy 20 ms); the question is whether `guidedJ` keeps `guided`'s gain
       over `guidedNC` there. **M**: `T=8`, gap 0, M's ambient-CPU gate
       through a wrapper (E1 runbook). **Z**: 12 threads, gap 0, through a
       launcher written from `e2s0.ps1`'s pattern (each process direct,
       opted out of throttling, display held, the 8% CPU gate, Kernel-Power
       506/507 logged; `SCHED_WAKE` and `LIBSTATS_THREAD_COUNT` set per
       process; the rules, rounds and wake order of `e2_join_run.sh`), kept
       with the evidence as `.txt`. Four rounds, the wake order alternating; about 25 minutes at
       gap 0, about an hour at three gaps. **Report** under
       `docs/bench-evidence/<date>-<machine>-e2-join/` in K's layout: per
       size, gap and wake, `guided` and `guidedJ` ÷ `guidedNC`, and from the
       trace the first worker start, runners and the caller's share (K's
       tables were computed inline; no analysis script is shipped). `git
       pull --rebase` before pushing to the prototype branch; then one line
       here under K's late-join entry: done, head, evidence path, and for I
       whether `guidedJ` keeps `guided`'s gain over `guidedNC` after the
       busy 2 and 20 ms gaps. **Stop
       and report** on `BitIdentical=0`, a hung probe (the caller's wait for
       a helper that never comes) or a gate that never passes.
     **Machine order**: results are independent, so the order does not
     change them. It matters twice: I's sleeping-gap run answers the gate
     question (I's 3× is all that keeps (c) out), and the first machine to
     run new tools finds their defects (Z's launcher caught one in E1).
     Hence stage 0 on I then K; for stage 2's full matrix, K and I first
     (the largest effects), then M and Z.
   - **E3. Overhead and large sizes.** Cost per claimed piece at the
     64-element minimum (sets k's ceiling); no regression from 50,000 to
     200,000. **Added [proposed, Z, 2026-12-01]**: how the cost per claim
     scales with the thread count, on Z (12 threads, the fleet's
     highest): contention on B's one counter is the only signal that
     could argue for per-worker queues (the WORK_STEALING item under the
     prototype's open points).
     **Design and tools [Z, 2026-12-08; built and smoke-tested, the
     quiet run not yet made].** All in `sched_probe`, no second build:
     `ranges1` is the even split (one pool task per thread, the caller
     waiting), and the probe's claim rules use the job's mechanism (one
     atomic on the shared index and one on the done count per piece).
     The library never claims below 256 elements, so fixed pieces of 64
     are the worst case, not what ships. *Claim cost*: LogNormal and
     Poisson PDF at 196,608 elements (64 × 3,072, so every piece size
     divides it at every thread count), busy gaps 0 and 2 ms, at 1, 2,
     4, 6, 8 and 12 threads: `vec`, fixed pieces of 64, 256, 1,024 and
     4,096, `guided`, `libq`. At one thread a claim rule is the caller
     alone, a claim without contention; (ns per element at 64 − at
     4,096) × 64 is what a piece adds, and its growth with the threads
     is the contention on the counter. *Large sizes*: Gamma CDF,
     LogNormal and Poisson at 50,000, 100,000 and 200,000, busy 0 and
     2 ms and sleeping 2 ms, at 12 and 6 threads: `vec`, `ranges1`,
     `guided`, `guidedJ`, `even` (the library's job, no floor), `libq`
     (the library's job as a distribution calls it; `lib` without its
     counters). "No regression" is each rule ÷ `ranges1` in the same
     process, at most 1.05. Tools: `tools/bench/e3_z.ps1` (three
     rounds, the thread counts' order alternating, the stage-2
     launcher's gate, throttling opt-out and standby log; about 15
     minutes a round) and `e3_analyze.py <run dir>`. Smoke run on Z
     (unquiet, not a result): 46 rows, all bit-identical, the analysis
     read them.
     **E3 done on Z, 2026-12-08** [DERIVED] (prototype `3c5702e`, CI run
     48208833764 green; quiet, screen locked, 20:56–21:58, 30 processes
     all exit 0, every gate at 7% or less, no standby event; evidence on
     the prototype branch, `docs/bench-evidence/2026-12-08-zen4-e3/`,
     `87d0f75`). 1,476 rows, all bit-identical. **Large sizes: no
     regression.** In all 54 cells the library's job takes 0.60–0.99 of
     the even split by the median of three rounds, at most 1.018 in its
     worst round (Poisson 50,000, busy 2 ms, 12 threads); no cell of any
     rule is above 1.05. **Claim cost: contention shows only below the
     library's piece sizes.** Poisson (a 64-element piece is 0.8 µs): a
     piece adds 21 ns at one thread and nothing measurable at 4–12
     threads. LogNormal (0.13 µs a piece): 78 ns at one thread, and at
     12 threads fixed pieces of 64 take 2.4× `guided`'s time, of 256
     1.24×, of 1,024 (`claim16`'s size there) 1.10×; the row is also
     memory-bound at this size. `guided` is the fastest rule or within
     2% of it in every cell at 4 threads and more, and `libq` equals
     it. **So E3 gives no case for per-worker queues and does not
     reopen `guided` against fixed pieces [decided, user, 2026-12-08:
     both closed].**
     Not explained: two-thread cells are bimodal (Poisson, gap 0: 6.3
     or 7.7 ns for every rule), so the per-piece figure is unusable at
     2 threads; Z ships with 12 [decided, user, 2026-12-08: left
     unexplained, not pursued]. **Found outside the pool [OPEN, #342;
     user, 2026-12-08: after the merge, does not block E4]**: one
     LogNormal PDF call over 196,608 elements costs 3.2–3.4 ns per
     element, the same work claimed in pieces of 1,024–4,096 by one
     thread 2.0 (`vec` alone: 2.11 at 50,000, 2.19 at 100,000, 3.30 at
     200,000; Poisson shows none). The library makes one call when it
     has no helper. Cause untested [inference: a multi-pass kernel
     leaving the cache]; whether the VECTORIZED path should slice large
     calls is a separate question from the pool job.
   - **E4. On the prototype, after the rule is chosen.** FORCE_PARALLEL
     bit-identical to VECTORIZED (Z's checker); exception-order contract
     tests; ThreadSanitizer on K; the idle-wake guards; a new guard,
     shown to fail on the even split, that a slow or late worker no
     longer sets the call's time. Then an abbreviated part C plus part D
     on all four (I under `schedutil` for the 25,000 stop condition, M at
     20 ms for the margin shortfall). Decides whether one table per tier
     at 2 ms still needs the (i)/(ii) analysis. **Added [proposed, Z,
     2026-12-01], replacing what the work-stealing cross-waiting tests
     (C7, #180) covered**: concurrent batches on the shared pool, from
     several user threads, each waiting only on its own pieces and
     bit-identical; and nested calls, a batch called from inside a pool
     worker and from inside a user's own parallel loop, under each caller
     policy, showing no deadlock and that a pool thread always joins.
     **E4 runbook [Z, 2026-12-08; its choices accepted by the user,
     2026-12-08 (sleeping gaps added, seven sizes, the default thread
     count only, the 1.10× stop condition); step 0 done on Z
     (2026-12-09, below); run on all four, 2026-12-10 to 12-12, below].** Two halves: correctness, which
     needs no quiet machine, and one quiet measurement of the rule as it
     ships. There is one caller policy now (E2 decided), so "under each
     caller policy" above reduces to: the caller is a user thread, or a
     pool worker.
     *Step 0, Z's preparation (code on the prototype, by PR rules: CI
     before any machine pulls).* (1) **A new test file,
     `tests/test_pool_nested_concurrent.cpp`**, correctness label, every
     test under a ctest `TIMEOUT` so a deadlock fails instead of
     hanging: (i) *concurrent batches*: several user threads each run
     FORCE_PARALLEL batches on the shared pool, on their own
     distribution and on one shared object; every output bit-identical
     to FORCE_VECTORIZED; (ii) *a caller waits only on its own pieces*:
     while one thread's job runs a deliberately slow kernel
     (`parallelForSlices`), another thread's batch returns in bounded
     time; (iii) *nested from a pool worker*: every worker of the global
     pool at once runs a task that calls a FORCE_PARALLEL batch (a
     saturated pool): all return, bit-identical; (iv) *a pool thread
     never waits*: `parallelForSlices` called from a worker while every
     other worker is held on a latch finishes with the caller having
     run every element; (v) *nested from a user's own parallel loop*:
     the batch called from the body of `ParallelUtils::parallelFor` and
     from a loop of `std::thread`s; (vi) *the exception contract under
     concurrency*: a throwing batch among concurrent ones reaches its
     own caller only, lowest piece first, and the others' outputs are
     intact. **Shown to fail unfixed** (`AGENTS.md`, "Testing"): (iii)
     or (iv) compiled against `3e42948`'s headers, where the caller
     waits on futures, must time out on Z; if it does not, say so and
     why. Then 0 warnings and n/n under clang-cl and cl.exe, CI on the
     head (Linux ThreadSanitizer among the legs). (2) **The measurement
     tools**: `tools/bench/e4_run.sh` (Linux, macOS) and `e4_z.ps1`
     running the matrix below behind each machine's gate as
     `e2_floor_run.sh` and `e3_z.ps1` do (`MAX_LOAD`, `DELAY` 180 s,
     `SMOKE=1`, the probe-older-than-library stop), and
     `e4_analyze.py <run dir>` printing the two tables under *Report*.
     `batch_gap_bench` and `pool_trace` need no change: both build
     warning-free under clang-cl against `3c5702e` and run (Z, smoke,
     unquiet; `pool_trace` calls the job without a floor). (3) Z writes
     the new test count and the head to pull into this runbook, then
     runs the runbook itself.
     **Step 0 done on Z [2026-12-09; prototype `f579e3c`]: n = 139; pull
     `f579e3c` or later.** The new file holds tests (i)–(vi) in that
     order, each under a 60 s watchdog (ctest `TIMEOUT` 300 behind it),
     serial; (ii) sizes its slow job at max(3 s, 20× the batches alone)
     and passes if B returns within half of it while A still runs.
     Shown to fail unfixed (built against `3e42948`, Z, clang-cl):
     (iii), (iv) and (v) deadlock and the watchdog ends the process; (ii)
     fails (B 2.9 s of A's 3 s job, 7 ms alone); (i) and (vi) pass on
     both sides, as they pin behaviour, not a defect. 0 warnings and
     139/139 under clang-cl and cl.exe; the new file 20/20 under each;
     CI green on `f579e3c` (run 48430667557; ThreadSanitizer 139/139, no
     warning). The library's arithmetic paths are unchanged, so step (e)
     expects each machine's native-checks hash. Tools: `e4_z.ps1` builds
     both benches with the flags of a library TU from `build-clangcl`'s
     `build.ninja` (0 warnings) before its gate; `e4_run.sh` takes
     `GAP=`, `TRACE=`, `LIB=`, `OUT=`, `MAX_LOAD=` and stops if either
     binary is older than `LIB`; `e4_analyze.py <run dir> --machine
     K|M|I|Z` prints tables A and B, the even-split baselines taken from
     the four sittings above (traces: K's and Z's from their
     `-pool-split/trace/`, I's and M's from `-pool-proto/trace/`, at the
     high thread count), and the stop conditions, exiting 3 on one. Z's
     smoke run (`-Smoke`, unquiet): five processes, exit 0, no standby
     event; no stop condition.
     *Correctness, every machine (K, M, I, Z), in this order.* (a)
     Session start as `AGENTS.md` has it; in the prototype worktree
     `git fetch origin`, `git pull --rebase` to step 0's head or later;
     `system_inspector --quick` after the build. (b) Release build of
     the whole tree, the log kept, **0 warnings**. (c) `ctest --test-dir
     <build> --output-on-failure -LE "timing|benchmark" -j <half the
     logical CPUs>`: **n/n**, n from step 0. (d) The new file 20 times:
     `ctest --test-dir <build> -R test_pool_nested_concurrent --repeat
     until-fail:20 --output-on-failure`; a timeout is a failure and a
     stop. (e) The identity check as the native-checks runbook's step
     (d): `accuracy_sweep - --strategy-identity parallel` at the default
     count, 4 and 7 threads (Z: 6 and 7): `mismatched=0`, one hash, the
     machine's own from its native checks (K `adb0bb765d3e93d`, M
     `4f4cfc92e89b7c79`, I `2bbe58c1e650ecc5`, Z `8b24693940573814`)
     unless step 0 says the library's arithmetic paths changed; the
     scalar control exits 2. (f) The guards: `ctest --test-dir <build>
     -R "test_pool_idle_wake_guards|test_pool_slow_worker_guard"
     --repeat until-fail:5 --output-on-failure` (I: `until-fail:10`).
     *K adds*: ThreadSanitizer on macOS, the whole correctness set, as
     the native-checks runbook's "K adds (1)" has it, and then the new
     file alone five more times in that build
     (`-R test_pool_nested_concurrent --repeat until-fail:5`). Not
     during the quiet part.
     *M adds*: the woken-helper rerun ("Asked of Z" under M's
     native-checks entry): the probe built at step 0's head, then the
     native-checks runbook's step (f) with `SCHED_GAP=sleep` only,
     three passes. **Expected**: in every sleeping `lib` cell
     `EKeyFrac` 0.9–1.0 and `MinWokenOnE=7`; `WokenOnP`, where a call
     started on P, equals `FloorHelpers`. `MinWokenOnE` below 7 is a
     stop: the key read E and did not wake every helper.
     *The quiet measurement, every machine, last in the sitting*, under
     each machine's leg rules (screen locked, nothing else running; I
     load below 0.30 and `schedutil`, confirmed before and after; K
     below 2.0; M its ambient-CPU gate; Z `windows_quiet_run.ps1`, the
     8% gate, no standby event). `LIBSTATS_THREAD_COUNT` unset: the
     default, logical CPUs, is what ships. Both binaries built after
     the library with its flags, as the probe is. Two rounds; each
     line one process behind the gate, the second round in reverse
     order:

         D=Poisson,LogNormal,GammaCDF
         S=4096,10000,15000,25000,50000,100000,200000
         batch_gap_bench --dist $D --sizes $S --gaps 0,2000,20000        > r<k>_gap_busy.csv
         batch_gap_bench --sleep --dist $D --sizes $S --gaps 2000,20000   > r<k>_gap_sleep.csv
         pool_trace GammaCDF 20000 0,2000,20000                           > r<k>_trace_gamma20000.csv
         pool_trace GammaCDF 15000 0,2000,20000                           > r<k>_trace_gamma15000.csv
         pool_trace LogNormal 10000 0,2000,20000                          > r<k>_trace_lognormal10000.csv

     The first two are the abbreviated part C: FORCE_PARALLEL against
     FORCE_VECTORIZED through the public batch, so the floor, the join
     and (on M) the E key all act; the sleeping gaps are new since the
     prototype sitting. The traces are the abbreviated part D, at the
     cells where each machine's straggler was seen (K's stranded range,
     I's late eighth worker, M's E-core pacing, Z's slow worker of
     six). About 15 minutes a round plus gates [estimate from Z's
     smoke run; not timed].
     *What it decides.* (1) **Whether PARALLEL can still lose to
     VECTORIZED**: with the floor a forced PARALLEL call too small for
     a helper is one call on the caller, so P ÷ V should be near 1.00
     below the crossover, not above it. (2) **The (i)/(ii) question**
     (step 5, "The definition of conservative"): whether the 1.25×
     crossover at 2 ms still moves at 20 ms and after a sleep, on M
     (the margin shortfall) and on I under `schedutil` (the 25,000
     stop condition, LogNormal 1.19× slower on 8 threads under the
     even split). If it no longer moves, one table per tier at 2 ms
     stands without that analysis. (3) **The straggler**: the call no
     longer paced by the slowest worker.
     *Report.* Evidence on the prototype branch under
     `docs/bench-evidence/<date>-<machine>-e4/`: the build's warning
     count, the ctest summaries, the identity lines, K's
     ThreadSanitizer summary, M's `lib_rule*.txt`, the CSVs, the run
     log with the gate reading at each start, the clock policy, the
     scripts as `.txt`, and a README with two tables from
     `e4_analyze.py`: (A) per row, gap mode and gap, P ÷ V at each size
     (mean of the two rounds), the smallest size from which PARALLEL is
     at least 1.25× faster at every larger size, and beside it the
     same crossover from the machine's even-split sitting at its high
     thread count (`2026-11-28-kabylake-pool-proto`,
     `2026-11-29-ivybridge-pool-proto` under `schedutil`,
     `2026-11-29-m1-pool-proto`, `2026-11-28-zen4-pool-proto`); (B) per
     trace cell the median ns per element, workers, the last start and
     the last end, beside the earlier trace's. `git pull --rebase`
     first, committed with the user present; then one entry here: done,
     head, compiler, warnings, n/n, the 20 repeats, the identity lines,
     the guards, K's or M's addition, the worst P ÷ V and where, and
     the crossovers at 2 ms, 20 ms and after a sleep.
     **Stop and report** (no fix to library code without the user's
     decision, since the other machines then rerun): a warning; a
     failing or timed-out test; `mismatched` above 0, a hash that
     differs between thread counts or from the machine's native-checks
     hash; a scalar control that exits 0; a ThreadSanitizer warning; on
     M, `MinWokenOnE` below 7; FORCE_PARALLEL more than 1.25× slower
     than FORCE_VECTORIZED at 25,000 or above (the prototype sitting's
     condition), or at any size more than 1.10× slower in both rounds
     back to back and after gaps up to 2 ms (the floor's purpose), or
     more than 1.25× slower on the mean after gaps of 20 ms or more
     [amended, user, 2026-12-10: the first wake after a long idle gap
     costs a cheap row up to about 25%, no wake or floor removes it on
     Z, and the release documents state it; `e4_analyze.py` encodes
     it]. **On Apple silicon (M) every sleeping gap falls under the
     long-gap condition** [amended, user, 2026-12-11: after a sleep the
     batch runs on the efficiency cluster while a lone VECTORIZED thread
     often starts on a performance core, so P ÷ V after a sleep varies
     between rounds and sittings and no library change removes it; "E4
     on M"; `e4_analyze.py --machine M` encodes it; K, I and Z keep the
     rule above]. A crossover that still moves with the gap is a result, not a
     stop. **A stop on the long-gap condition alone** (no other
     condition holds) is followed by one repeat of the full E4 on the
     same library and conditions; if the repeat meets every condition,
     the sitting is done on the repeat and both are recorded, the stop
     as a result [user, 2026-12-10; Z's long-gap cell moved 1.05–1.47
     between sittings]. Any other stop stays a stop.
     *Order*: Z first (step 0 and the runbook, which tests the tools),
     then K, M and I concurrently; none needs another's result.
     **E4 on Z [2026-12-09; prototype `f579e3c`, evidence `fa023c5`,
     `docs/bench-evidence/2026-12-09-zen4-e4/`]: one stop condition, as
     written; superseded by the E4 change below.** clang-cl Release,
     12 threads (the default). Correctness: 0 compiler warnings on a
     clean build, 139/139, the new file 20/20, identity `mismatched=0`
     and hash `8b24693940573814` at 12, 6 and 7 threads (the scalar
     control exits 2, 2,142), guards 5/5. Quiet run 20:06–20:23, screen
     locked, ten processes exit 0, every gate at 7.2% or less, no
     standby event. **The stop**: FORCE_PARALLEL LogNormal PDF more than
     1.10× slower than VECTORIZED in both rounds at 10,000 after any gap
     (P ÷ V, mean of the rounds: busy 2 ms 1.36, busy 20 ms 1.70, the
     worst; sleep 2 ms 1.51, sleep 20 ms 1.47) and at 15,000 after a
     busy 20 ms gap (1.31); back to back 0.82 at 10,000. Gamma CDF and
     Poisson meet none: at or below 1.00 from 10,000, 0.94–1.03 at
     4,096. Nothing above 1.25× at 25,000 or more. **Crossovers (1.25×)**:
     LogNormal 15,000 back to back, 25,000 at 2 ms, 50,000 at 20 ms, and
     25,000 and 50,000 after a 2 and a 20 ms sleep; Gamma CDF and Poisson
     10,000 throughout. At busy gaps these equal the even split's
     (`2026-11-28-zen4-pool-proto`), so for LogNormal the crossover still
     moves with the gap and the (i)/(ii) question stands on Z.
     **Straggler**: Gamma CDF 15,000 and 20,000 end 6–13% earlier than
     the even split's trace in five of six cells (2% later at 15,000,
     20 ms). *Inference, untested*: the floor gives LogNormal 4,761
     elements per helper (10 µs over the AVX-512 table's 2.1 ns), two
     helpers at 10,000 and three at 15,000 for a call of about 21 µs on
     the caller alone; after a gap they start late, each claims a piece,
     and the call waits for them, since the floor is priced on a
     back-to-back cost.
     **Traced on Z [2026-12-09; user: trace before deciding]: two costs,
     not late helpers alone.** (1) `sched_probe` (`e4_trace_z.ps1`,
     evidence `d433686`, `2026-12-09-zen4-e4-trace/`): its copy of the
     rule (`guided/F10r`) reproduces `lib` in every cell. With 2–3 helpers
     `submitBatch` calls `notify_all`, waking all 11 idle workers, and the
     caller reaches its first claim 13.7 µs into the call back to back,
     18.5 after a busy 2 ms gap, 26.2 after 20 ms, 82.5 after a 20 ms
     sleep; the call ends 1–3 µs later. A 25 µs floor (no helper at
     10,000) removes the loss there after busy gaps (0.94–1.01) but leaves
     15,000 at busy 20 ms at 1.11–1.18. (2) The wake compared
     [user, 2026-12-09] (`-Wakes batch,loop`, evidence
     `dd7cd50`, `2026-12-09-zen4-e4-wake/`): one `notify_one` per helper cuts the
     caller's wake 3–5× (LogNormal 10,000: 13.8 → 2.8 µs back to back,
     27.2 → 6.6 busy 20 ms, 84.8 → 23.4 sleep 20 ms). `guided/F10r` ÷
     `vec`, batch → loop, LogNormal 10,000: back to back 0.82 → 0.66–0.69,
     busy 2 ms 1.32–1.35 → 1.01, busy 20 ms 1.57–1.64 → 1.43, sleep
     20 ms 1.65–1.94 → 1.21–1.49; 15,000 busy 20 ms unchanged (1.18–1.24).
     Poisson, 10–11 helpers: loop costs a little back to back (10,000:
     0.32 → 0.36–0.37; 15,000: 0.28 → 0.32), nothing consistent after 20 ms.
     *Inference, untested*: the wake is one cost, which `notify_one` per
     helper removes for a few helpers; the other, after a long gap, is a
     late helper's claimed piece on a core just out of idle, which no wake
     removes and only fewer helpers would. **Open [user decides]**: the
     wake (`notify_one` per helper below some helper count, `notify_all`
     above), the Windows floor (10 or 25 µs), and whether the 1.10×
     condition stands after long gaps for the cheapest row, where neither
     change nor both meet it at 15,000 after 20 ms (the (i)/(ii)
     question).
     (3) Wake, floor and late claim crossed [user, 2026-12-09; probe
     `7b7c951`, evidence `afcb806`, `2026-12-09-zen4-e4-chain/`]: pairs batch,
     loop, chain (Ivy's gap 1), and loop and chain with a late claim at
     100% of a floor; floors 10 and 25 µs; LogNormal, Poisson, Gamma CDF.
     [DERIVED] **The chain is out**: its wakes run in series, so a wide
     wake loses (Poisson 10,000 busy 2 ms 0.47 → 0.68, Gamma CDF 10,000
     busy 20 ms 0.24 → 0.34). **The late claim is out**: no consistent
     effect at 10 µs; at 25 µs it costs LogNormal 15,000 back to back
     0.62 → 1.01–1.05. **`loop` beats `batch` for 2–3 helpers**
     (LogNormal 10,000 busy 2 ms 1.32 → 0.99) **and loses a little for
     10–11** (Poisson 10,000 busy 2 ms 0.47 → 0.52); the cut-off between
     3 and 10 is unmeasured. After a busy 20 ms gap at 10,000 under
     `loop` the caller does every element and the call still ends at
     36 µs against `vec`'s 26–28: the loss there is the wake, not a late
     helper's piece, which corrects (2)'s inference. No wake and floor
     meets 1.10× everywhere: at 25 µs with `loop`, LogNormal 15,000 (one
     helper, one `notify_one` under every pair) reads 1.18 and 1.26
     after a 20 ms sleep. **Not taken overnight** [the user allowed the
     library change and an E4 rerun if the result was definitive]: the
     floor and the 1.10× condition are still the user's, and an E4
     rerun with the best pair stops again on that cell. Open [user
     decides]: (a) the wake, `loop` below a cut-off and `batch` above,
     the cut-off measured (helpers 4–9: Poisson at 4,000–9,000 elements)
     or set at a stated count; (b) the Windows floor, where 25 µs removes
     the loss at 10,000 (1.00–1.13) and costs Poisson part of its gain
     (15,000 busy 2 ms 0.36 → 0.45); (c) the 1.10× condition after a
     20 ms gap for a one-helper batch.
     **Decided [user, 2026-12-10]**: (a) `submitBatch` wakes with a
     `notify_one` per copy up to a cut-off and one `notify_all` above,
     the cut-off from a helper-count sweep; (b) the Windows floor is
     25 µs, and the floor comment states that 10 µs costs Z 40–60%
     after a long gap (the old "2-11%" held for macOS and Linux only);
     (c) the 1.10× condition stands back to back and after gaps up to
     2 ms, and after gaps of 20 ms or more the condition is 1.25× on the
     mean; the release documents state the first wake's cost after a
     long idle gap (up to about 25% on a cheap row). The pool review's
     gap 2 (`bad_alloc`) goes in the same change.
     **The sweep [2026-12-10; evidence
     `docs/bench-evidence/2026-12-10-zen4-e4-sweep/`, `d7dd569`]**:
     Poisson 2,000–11,000 (2–11 helpers at 10 µs), `notify_all` against
     a `notify_one` per copy under one lock and the probe's loop; gaps
     busy 0, 2, 20 ms and sleep 2, 20 ms; two rounds, quiet. [DERIVED]
     **The cut-off is 4**: at 2–4 helpers 14 of 15 cells read lower with
     `notify_one` on the mean (the 15th, 2 helpers after a 2 ms sleep,
     has one round at 1.49 inside the cell's spread), and it removes
     `notify_all`'s worst cells (2 helpers after a 20 ms sleep 2.58,
     2.48 → 0.86, 1.75); at 5 it is mixed; from 6 it loses with no gap
     in both rounds (6: 0.42, 0.40 against 0.36, 0.37).
     **E4 change [prototype `d7dd569`, 2026-12-10]**: `submitBatch`
     wakes as decided with `kDefaultBatchWakeEachMax = 4`
     (`ThreadPool::setBatchWakeEachMax` for benchmarks; `sched_probe`'s
     `SCHED_WAKE_EACH_MAX`); a push that throws pops the copies already
     queued, under the lock, then rethrows, so no copy runs (stronger
     than the review's "set `next` to `count`"; the queue is now a
     `std::deque`); `kWakeFloorNs` is 25 µs on every platform;
     `e4_analyze.py` encodes the amended condition. New test
     `test_pool_submit_batch_rollback` [result: fails on the unfixed
     `submitBatch` on Z with clang-cl, copies of a batch that threw ran
     or stayed queued at k = 3–8; passes fixed, 20/20]: it replaces
     `operator new` to throw at the k-th allocation and is skipped under
     sanitizers. An end-to-end variant through `parallelForSlices` was
     dropped: the warm global queue never allocates during the pushes,
     so it passed unfixed.
     **E4 rerun on Z [2026-12-10; evidence
     `docs/bench-evidence/2026-12-10-zen4-e4-rerun/`, `d7dd569`]: one
     stop under the amended condition, a result after the repeat below.** Both compilers 0 warnings (incremental), 140/140 under
     cl.exe, 156/156 every label under clang-cl, the new and nested
     tests 20/20, identity `mismatched=0` and hash `8b24693940573814` at
     12, 6 and 7 threads (scalar control exits 2), guards 5/5. Quiet run
     11:05–11:23, every gate 7.9% or less. **The stop**: LogNormal PDF
     15,000 after a 20 ms sleep, P ÷ V 1.32 on the mean (1.47, 1.19)
     against 1.25; E4 read 1.05 there, with three helpers at 10 µs where
     25 µs gives one. Everything else meets it; LogNormal 10,000 after
     busy 2 / 20 ms and sleep 2 / 20 ms 1.36 / 1.70 / 1.51 / 1.47 →
     1.00 / 0.95 / 1.01 / 1.02, 15,000 busy 20 ms 1.31 → 1.12. The floor
     costs larger sizes part of their gain (LogNormal 50,000 back to
     back 0.25 → 0.36, Poisson 10,000 busy 2 ms 0.43 → 0.63). **The
     cell repeated** (same library and gate, LogNormal only, six
     rounds): 15,000 after a 20 ms sleep 0.57–1.06, mean 0.90; nothing
     above 1.15 at 10,000–25,000 after either 20 ms gap. The clock probe
     read 625–655 ms there against 689–815 in the full run. [Inference,
     untested] the full run's cell ran in a slower clock state or after
     other rows in the same process; a one-helper batch is the most
     sensitive to either. **The full E4 repeated [user, 2026-12-10;
     `.../2026-12-10-zen4-e4-rerun/repeat/`]: no stop condition.**
     18:03–18:21, same library, gates 5.9% or less. Worst P ÷ V 1.18,
     LogNormal 10,000 after a 20 ms sleep (1.21, 1.15); the rerun's
     stop cell reads 1.11, 1.06. [DERIVED] the cheapest row after a long
     gap moves between about 1.0 and 1.5 from sitting to sitting on Z,
     the first-wake cost the release documents state. Then open, decided below: whether E4 on Z is done on the repeat. **CI on `d7dd569` [run 48675681389,
     2026-12-10]: red on the new test only.** ThreadSanitizer,
     ASan/UBSan, FMA contraction, coverage and the five platform builds
     pass. Strict warnings (GCC `-Werror`) fails on
     `tests/test_pool_submit_batch_rollback.cpp:138`, `if (!threw)
     EXPECT_EQ(...)` without braces (`-Wdangling-else`; gtest's macro
     is an if/else), and pre-commit's clang-format would reformat that
     file. Fix [not made; user decides]: braces there, clang-format the
     file, rerun CI. **Fixed and green [user, 2026-12-10; prototype
     `4466ec9`, test-only: braces and clang-format]**: CI run
     48688523031 passes every job (ThreadSanitizer, ASan/UBSan, strict
     warnings, pre-commit, five platform builds); clean rebuilds on Z
     exit 0, clang-cl 0 warnings, cl.exe 0 compiler warnings (eight
     D9025 command-line notices, all in Highway's own projects); the
     test 5/5 under each.
     **E4 on Z is done [decided, user, 2026-12-10] on the repeat**
     (`2026-12-10-zen4-e4-rerun/repeat/`), with the rerun's stop
     recorded beside it. `4466ec9` differs from the measured library
     only in that test. K, M and I run E4 on `4466ec9`; their brief,
     with this runbook's changes since 2026-12-08 and the commands, is
     the prototype's `tools/bench/E4_BRIEF_KMI.md` [2026-12-10].
     **E4 on M [2026-12-10; prototype `d90f8e6` (`4466ec9` plus the
     brief), evidence `cc18503`, `docs/bench-evidence/2026-12-10-m1-e4/`]: one stop
     condition as then written; passes under the amended condition [user,
     2026-12-11; below; final, no library change followed].** AppleClang 21.0.0,
     Release, 8 threads (the default). Correctness: 0 warnings on a clean
     build (224 compile steps); 139/140 on the first pass,
     `test_thread_pool`'s `ParallelForSlicesFloorAboveTheBatchIsOneCallOnTheCaller`
     failing, 5/5 alone (below); nested and rollback tests 20/20 each;
     identity `mismatched=0`, hash `4f4cfc92e89b7c79` at 8, 4 and 7
     threads (scalar control exits 2, 1,701); guards 5/5. M's addition:
     in every sleeping `lib` cell `EKeyFrac` 0.95–1.00, `MinWokenOnE=7`,
     `WokenOnP` equal to the floor's helpers; all rows bit-identical.
     Quiet run 03:12–03:30 UTC, screen locked, ten processes exit 0,
     every gate at 4.5% or less. **The stop**: Poisson PDF at 100,000
     after a 2 ms sleep, P ÷ V 1.25 and 1.24 (more than 1.10 in both
     rounds after gaps up to 2 ms); the repeat rule does not apply.
     Raw: VECTORIZED 13.6–14.0 ns per element against PARALLEL
     17.0–17.3; at 25,000 and 50,000 V reads 82 and 47 and P 22–23.
     [Reading, untraced; corrected by the trace below] after a sleep the
     caller starts on the E cluster; a lone VECTORIZED thread is moved to a P core within a
     long call, while the batch, with every helper woken (the floor and
     the key both give 7 at 100,000), runs at the E cluster's rate until
     200,000 (1.02). No wake or floor rule acts on the cell; earlier M
     sittings measured sleeping gaps only at 15,000–20,000. Otherwise:
     worst P ÷ V after busy gaps 1.08 (LogNormal 10,000, 20 ms); nothing
     above 1.25 at 25,000 or more on the mean. Crossovers (Gamma CDF,
     LogNormal, Poisson): busy 2 ms 4,096, 50,000, 10,000; busy 20 ms
     4,096, 50,000, 10,000 (even split at 8 threads: 4,096, 50,000,
     12,500 and 4,096, 50,000, 20,000); 2 ms sleep 10,000, 4,096, none;
     20 ms sleep 4,096, 10,000, 4,096. On M the busy crossover no longer
     moves between 2 and 20 ms. Traces: Gamma CDF 7–11% faster per
     element, the call ending 71–129 µs sooner, the last piece starting
     87–132 µs before the end: the slowest worker no longer sets the
     call's time. **Findings for the user [OPEN]**: (1) the stop; (2) the
     floor test above asserts one call on the caller, but on Apple
     silicon the E-cluster key ignores the floor when the caller is on
     an efficiency core (`src/thread_pool.cpp:379–382`), so the test
     fails when its thread starts on E (here under `ctest -j 4`, load
     21–51); a test that does not allow for the key, not a pool defect
     [reading]; (3) in the unquiet smoke pass the evening before,
     `ConcurrencyGates.PoissonMedianUnderSetLambda` tripped its 60 s
     watchdog (a writer that never pauses against 200,000 `getMedian`
     reads; 3/3 alone in about 4 s; reader starvation under load
     [inference, untested]); it did not recur in the run. The user chose
     before the run that failures confined to (2) and (3) are rerun
     alone and recorded, not stopped on.
     **Decided on the findings [user, 2026-12-11]**: (1) before deciding
     the stop, a repeat-and-trace run of the cell on M: six rounds of
     the sleeping gaps (2 and 20 ms) on the three rows at 25,000–200,000,
     a busy 2 ms control, and two `sched_probe` passes with `SCHED_CPU=1`
     (`guided` with `SCHED_WAKE=batch` standing in for `lib`'s placement,
     since `lib` cells print no `#cpu` line), to test the reading that a
     lone VECTORIZED thread moves to a P core within the call while the
     batch stays on E. Run 2026-12-11 (below).
     (2) **The floor test is fixed [prototype `73557b1`, test only]**: it
     counts the helpers woken and checks the floor's one call where none
     is woken, the key's split (covered once, Apple silicon only) where
     all are. Shown on M: under `taskpolicy -b` (efficiency cores) the old
     test fails 5/5 and the new passes 10/10; both pass at the default
     policy; the file 24/24 either way; strict flags clean under
     AppleClang. CI run 48787743910 green on `73557b1`, all 15 jobs
     (Strict `-Werror`, ThreadSanitizer and ASan/UBSan included). No machine
     reruns anything for it. (3) **Not a deadlock: the reader starves
     [filed #345, v3.0.0]**: no path holds the lock across another
     acquisition; a probe of the test's loops with a read counter, the
     reader at background QoS against a writer that never pauses and
     8 busy processes, took 104.5 s for 200,000 reads (progress in 103 of
     104 seconds, mean 1,923 reads/s, every median right); 2–4 s without
     load or at the default QoS. Fix proposed there, test only.
     **Repeat and trace on M [2026-12-11; prototype `73557b1`, evidence
     `d2400cd`, `docs/bench-evidence/2026-12-11-m1-e4-cell/`]: the stop
     does not reproduce.** Screen locked, ten processes exit 0, every
     gate at 2.5–5.1%. The stop cell reads 0.64, 0.59, 0.60, 0.58, 0.56,
     0.58: PARALLEL 16.2 ns per element (E4 17.0–17.3), VECTORIZED 27.8
     (E4 13.6–14.0). One other reading above 1.10: Poisson 150,000 after
     a 2 ms sleep, 1.27 in round 1, 0.63–0.75 in the other five. Worst
     mean of any cell 0.81; the busy 2 ms control matches E4 (worst
     0.99). The trace: after any sleep the batch starts on E in 87–100%
     of calls and runs every Poisson element on the E cluster (about 22
     ns per element). After a 2 ms sleep VECTORIZED **starts on a P
     core** in 88–97% of calls at 100,000 and 200,000, and only 3–8%
     move mid-call; its rate follows that core's clock (25.5 ns per
     element against 9.2 after a busy gap). After a 20 ms sleep it starts
     on E in 79–100% of calls and 34–77% move to P mid-call. `guided`
     matched `lib` to within 1% (8% in one cell). Reading: a P core near
     full clock beats four E cores, which gave E4's 1.24 and this run's
     1.27; whether it happens varies between rounds and sittings, and
     the library cannot know whether one thread would get a P core. The
     mid-call move explains the 20 ms sleeps, not the 2 ms stop.
     **Decided [user, 2026-12-11]**: on Apple silicon every sleeping gap
     falls under the long-gap condition (the runbook's stop conditions;
     prototype `d2400cd` amends `e4_analyze.py` and the brief, which now
     pass E4's 2026-12-10 run on M, mean 1.245, and still give K's four
     stops). **E4 on M passes**, provisionally until K's decision; that decision
     (2026-12-12) changed no library code, so the pass is final. The
     release documents are to state the cost [OPEN]: after the caller sleeps on Apple
     silicon a PARALLEL batch runs on the efficiency cluster, and one
     thread that gets a performance core can beat it by about 1.3×.
     **E4 on K [2026-12-10; prototype `d90f8e6`, evidence `97e75ae`,
     `docs/bench-evidence/2026-12-10-kabylake-e4/`]:
     stopped on the quiet measurement, done under the condition decided
     2026-12-12 (below); correctness clean.** Apple clang 15.0.0, Release, 0 warnings; 140/140;
     the nested and rollback tests 20/20 each; identity `mismatched=0`,
     `adb0bb765d3e93d` at 8, 4 and 7 threads, the scalar control exit 2
     (1,935); the guards 5/5 each; ThreadSanitizer 140/140 and the
     nested test 5/5, no warning. Quiet run 22:05–22:22, display off,
     gates 1.64–1.96, ten processes exit 0. **Stops, all LogNormal PDF
     (P ÷ V per round)**: 4,096 busy 2 ms 1.42, 1.42; 4,096 sleep 2 ms
     1.45, 1.46; 10,000 busy 2 ms 1.15, 1.20; 4,096 busy 20 ms 1.67 on
     the mean (the worst P ÷ V). Three are not the long-gap condition,
     so no repeat was run. Every Gamma CDF and Poisson cell and
     LogNormal from 15,000 meet the conditions; worst at 25,000 or
     above 0.72. Crossovers at back to back / busy 2 ms / busy 20 ms /
     sleep 2 ms / sleep 20 ms: Gamma CDF 4,096 at each; Poisson 4,096 /
     10,000 / 10,000 / 4,096 / 4,096; LogNormal 10,000 / 25,000 /
     25,000 / 10,000 / 10,000 (even split 10,000 / 50,000 / 50,000).
     [Inference, not traced]: `kAvx2Cost` gives LogNormal PDF 7.19 ns,
     so the floor wakes one helper at 4,096 and two at 10,000; K
     measures 5.86 ns back to back, which makes 4,096 24 µs of work,
     under the floor. Z's cost (2.1 ns) wakes none at either size, so
     Z's E4 did not run this cell. Tested 2026-12-11: the row-cost A/B
     below. Two `STOP:` lines in K's script log
     ("not 140/140") are the script's error: it matched ctest's older
     summary wording.
     **Row-cost A/B on K [2026-12-11; prototype `a89d2cb`,
     `docs/bench-evidence/2026-12-10-kabylake-e4/rowcost-ab/`]: the
     inference holds for 4,096 only.** The measured library (7.19 ns)
     against a scratch build at `d90f8e6` with that one constant at
     5.86, four passes each, display off, gates 1.27–1.98. At 5.86 no
     helper is woken at 4,096 and P ÷ V reads 1.00–1.02 in every state
     (one pass 1.09), against 1.39–1.68 after busy gaps and 1.03–1.46
     after sleeps at 7.19; back to back the one helper's 6–21% is given
     up. 10,000 (two helpers under both) is unchanged: 0.98–1.21 at
     busy 2 ms, 0.98–1.37 at 20 ms, above 1.10 in three passes of four.
     6,000 (one helper under both, not an E4 size) reads 1.12–1.30 at
     busy 2 ms in every pass and 1.07–1.37 at 20 ms, the cell K's E2
     stage 2 named as the 25 µs floor's worst. So three of K's four
     stops go with the release capture's costs; the one- and two-helper
     cost after a busy gap stays. [OPEN, user]: accept it and amend the
     condition for cells where the floor wakes one or two helpers, or
     change the rule (all four machines rerun).
     **Scope of K's stop across the fleet [DERIVED, Z, 2026-12-12; user
     asked before I runs].** The loss is a batch the floor gives one or
     two helpers, after a gap; it is not macOS's, and not Intel macOS's
     alone. LogNormal PDF, helpers at the table's cost (25 µs ÷ cost):
     K (7.19 ns) 1 at 4,096, 2 at 10,000; I (13.8) 2 at 4,096; M (4.18)
     1 at 10,000; Z (2.1) 1 at 15,000. After a busy gap: K 1.15–1.67
     (4,096 and 10,000; 6,000 1.12–1.30 in the A/B); I's E2 stage 2
     read LogNormal 4,096–6,000 1.08–1.55× of `vec` after a gap under
     every parallel rule (Linux, before the hybrid wake); Z 0.81–1.06
     at 2 ms and 1.12–1.16 at 20 ms (15,000, two sittings); M at most
     1.08. One kind of cell, a size that varies by machine (Intel
     largest, Z milder, M least). [Inference, untraced] the loss scales
     with how long a helper woken after a gap takes to do useful work,
     against a 25 µs share. **E2 chose this trade knowingly**: no single
     floor fits back to back and after a gap (I and K, stage 2), and
     F25's worst cheap-row states were 1.10 I, 1.14 K, 1.19 M, 1.37 Z.
     E4's 1.10× bound at gaps up to 2 ms is stricter than that rule can
     meet on Intel, so I's E4 is expected to stop on LogNormal 4,096
     the same way [prediction]. K's 4,096 stop is mostly the
     provisional cost (the A/B: 1.00–1.02 at K's measured 5.86 ns),
     which step 7's capture replaces on every tier. **Recommendation
     [Z]**: decide this before I runs, on the data already in hand; I's
     E4 would confirm the prediction but not change the choice. (a)
     Amend the condition: where the floor wakes one or two helpers,
     after any gap the bound is 1.25× on the mean, and K's 4,096 is
     judged at its measured cost (the A/B), not the provisional table;
     the release documents state the one- and two-helper cost. No
     library change, no rerun; I runs E4 once. (b) Change the rule
     (first helper only from two floors of work, or a higher floor):
     removes the loss and gives up the back-to-back gain (I LogNormal
     4,096 0.65 of `vec`; K 6–21%); untested on I, K and Z; every
     machine reruns. (c) A per-tier floor (E2's option 2b): only kAvx
     and kAvx2 change, so only K reruns and I runs once, but I's own
     E2 data favours a lower floor there, not a higher one.
     **Decided [user, 2026-12-12]: (a).** On every machine a cell where
     the floor wakes one or two helpers falls under the long-gap
     condition (1.25× on the mean) after any gap, busy or sleeping;
     back to back keeps 1.10× in both rounds. The release documents
     state the one- and two-helper cost after a gap [OPEN, with the
     other release-document items]. `e4_analyze.py` (prototype `4583501`) computes each cell's helpers as `runSliceJob` does from
     the tier's table cost. Re-read: K stops only on LogNormal 4,096
     (1.42 busy 2 ms, 1.46 sleep 2 ms, 1.67 busy 20 ms), which the
     decision judges at K's measured cost: the row-cost A/B wakes no
     helper there and reads 1.00–1.02. **E4 on K is done** on that
     basis. M passes (worst 1.24); Z's repeat passes (worst 1.18). No
     library change, so no machine reruns; I runs E4 once.
     **E4 on I [2026-12-12; prototype `4583501`, evidence `cd74f88`,
     `docs/bench-evidence/2026-12-12-ivybridge-e4/`]: done on the
     repeat.** GCC 13.3, Release, 8 threads (the default), `schedutil`
     before and after each run. Correctness: 0 warnings (library and
     both benches), 140/140, the nested and rollback tests 20/20 each,
     identity `mismatched=0` and `2bbe58c1e650ecc5` at 8, 4 and 7
     threads (scalar control exit 2, 1,926), the guards 10/10. The
     driver's one `STOP:` line ("not 140/140") is its own error: ctest
     4.4 prints `100% tests passed out of 140`, as K's script found.
     Quiet runs, screen locked, gates 0.02–0.29, ten processes exit 0
     in each: **the first run (21:40–22:03 UTC) stopped once**,
     LogNormal PDF at 4,096 after a busy 2 ms gap, P ÷ V 1.22 and 1.29,
     1.254 on the mean (the floor wakes two helpers on kAvx, so 1.25× on
     the mean applies). Only the long-gap condition held, so the full E4
     was repeated (22:03–22:28 UTC): **no stop**, worst 1.23 at the same
     cell (1.21, 1.24). That cell reads 1.00–1.29 per round after every
     gap in both runs and 0.63–0.68 back to back; the condition before
     2026-12-12 would have stopped at busy and sleep 2 ms, as
     predicted. No other cell above 1.0; at 25,000 or above the worst is
     0.44. Crossovers (Gamma CDF, LogNormal, Poisson), the same in both
     runs: back to back 4,096 each; busy 2 ms 4,096, 10,000, 4,096; busy
     20 ms 4,096, 15,000, 4,096; after a 2 or 20 ms sleep 4,096, 10,000,
     4,096 (even split at 8 threads: busy 2 ms 4,096, 100,000, 25,000;
     busy 20 ms 4,096, 200,000, 50,000). So on I under `schedutil` the
     crossover moves with the gap by one size on LogNormal only, and the
     even split's 25,000 stop (LogNormal 1.19×) is gone (0.40–0.44).
     Traces: every cell uses all 8 workers; Gamma CDF after a 20 ms gap
     ends at 2.6–3.0 ms against 8.9–9.1, LogNormal 10,000 after a gap
     runs at 9.6–10.2 ns per element against 19–21: the late eighth
     worker no longer sets the call's time. **E4 is done on all four.**
     **E4 across all four — closing assessment [DERIVED, Z, 2026-12-12;
     every run re-read with `e4_analyze.py` at `4583501`].** One library
     throughout: no `src/` or `include/` change since `d7dd569`; the two
     test files changed since (`4466ec9`, `73557b1`) pass on every
     machine and in CI. *Correctness*: clean on all four (0 warnings,
     140/140, nested and rollback 20/20, each machine's native-checks
     identity hash at three thread counts, guards, ThreadSanitizer on
     macOS and in CI). *What E4 asked*: (1) **PARALLEL can still lose to
     VECTORIZED in three kinds of cell, all the cost of waking, none
     correctness**: a batch the floor gives one or two helpers, after a
     gap (K LogNormal 4,096 at the provisional cost; I LogNormal 4,096
     at 1.21–1.29 per round, steady at the limit; Z LogNormal 15,000 at
     20 ms 1.12–1.16; M at most 1.08); the first wake after a long idle
     gap (up to about 25% on a cheap row, decided 2026-12-10); and on Apple silicon a sleeping
     caller's batch on the E cluster (M Poisson 100,000, 1.24 once). The
     one- and two-helper cells all lie below their tier's PARALLEL
     threshold in today's tables (LogNormal PDF: kAvx2 25,000, kAvx
     6,144, kAvx512 25,000, kNeon 25,000), so only FORCE_PARALLEL reaches
     them; the one such cell under a threshold, M's Poisson 4,096 (one
     helper), reads 1.01–1.03 after busy gaps. Step 7's capture sets
     thresholds where PARALLEL wins by 1.25× at 2 ms, so it keeps them
     out by construction. M's sleep cell (100,000) is above its
     threshold and is reachable. (2) **The (i)/(ii) question is
     answered**: at each machine's 2 ms crossover (1.25×), P ÷ V after a
     busy 20 ms gap or a 2 or 20 ms sleep is at most 0.88 (Z LogNormal
     25,000 busy 20 ms; M Gamma CDF 4,096 after a 2 ms sleep); every
     other row and machine 0.20–0.80. A 2 ms table is never a loss for a
     sparser caller, at worst a smaller gain (1.14× for the 1.25× asked).
     I's even-split stop under `schedutil` (LogNormal 25,000, 1.19×) is
     gone (0.40–0.44), so the clock-policy half needs nothing more. (3)
     **The straggler is gone on all four** (Gamma CDF's last range ends at
     874–1,225 µs against 971–1,528 on K and 2.6–3.0 ms against 8.9–9.1
     on I; Z and M in their own E4 entries). *Crossovers* still move with the gap on
     LogNormal (K 10,000 → 25,000, I 10,000 → 15,000, Z 15,000 → 50,000),
     not on Poisson or Gamma CDF, and not on M after busy gaps.
     **E4 closed, the 2 ms table kept [user, 2026-12-12]**: (A) E4 closed on these
     results (Z and I on their repeats, K under the one- and two-helper
     condition with its A/B, M under the Apple-silicon sleep condition);
     (B) the (i)/(ii) question: keep the 2 ms table and state the
     shortfall (worst 0.88 after a sparser gap) [chosen], or key
     the gates to the worst gap (fewer PARALLEL sizes on LogNormal).
     **Carried, not E4 decisions**: step 7 must replace the provisional
     cost tables (K's pass rests on its measured cost), and its floor
     spot-check re-reads K's and I's LogNormal 4,096 at the captured
     costs; the release documents state four costs: the 2 ms table's shortfall for a sparser caller (worst 0.88), the first wake
     after a long idle gap, one or two helpers after a gap (forced
     PARALLEL), and a sleeping caller on Apple silicon; #345 (reader
     starvation). Next after E4: gate (6) and the pool review's two gate
     decisions (the floating-point contract, the `FreeLibrary` test on
     Z).
   Gates, then merge, only after E4. **E1 is done on all four and decided
   (2026-12-01; "E1 decided" above). E2 stage 0 is done on all four
   (2026-12-02; "Stage 0 across all four" under E2): gate (c) is out, (a)
   against (b) is left to stage 2. E2 stage 1, the one-operation wake
   (`submitBatch`), is done (Z `9351aef`, CI green on `bbb1e20`, K's
   macOS ThreadSanitizer 2026-12-03). E2 stage 2 has begun on K: the
   back-to-back re-check (2026-12-04) found the caller's cost larger under
   the batch wake, and the late join (`guidedJ`, `c9687ce`) removes it on
   K. **Next concrete step: the late join on I, M and Z** ("Late-join
   runbook" under E2's stage 2 items; independent; I first, since I's
   result decides whether the caller always takes part with the late join
   and the fine gap sweep is dropped). **I is done (2026-12-04)**: `guidedJ`
   keeps I's gain after a busy gap, so on K and I the caller can always take
   part with the late join [user decides]. **M is done (2026-12-04)**, a
   neutral control (every B rule level); **Z is done (2026-12-04)**, a
   neutral control as M. The late join is complete on all four, and
   **the late join is the base (decided, user, 2026-12-04**; "Decided: the
   late join as the base" under Z's late-join entry: a bounded wait, a pool
   thread never waiting, the fine gap sweep dropped, `guidedJ` in stage 2's
   floor matrix). **The bounded wait is built and checked on Z (2026-12-05,
   `1c2eaee`: a yield loop), and stage 2's floor rules and tools are
   built and checked on Z (2026-12-05, `1ce48d9`). Stage 2 is done on I,
   K, M (2026-12-05/06) and Z (2026-12-07); the two follow-ups, the
   bounded spin and the E-cluster key, are done on M and K (2026-12-07:
   the spin is no replacement on M, the key is confirmed).** **E2 is
   decided (user, 2026-12-07; "E2 decided" under the stage-2 items)**:
   late join only on a full wake, at once otherwise and under the E key;
   the floor per OS (macOS 25 µs, Windows 10, Linux 25) and each row's
   cost per tier from a table; the E-cluster key on Apple silicon; yield
   with a 50 µs bound (Windows' floor moved to 25 µs in E4, user,
   2026-12-10). **The rule is in the prototype's library (Z,
   2026-12-07, `0b8e3a7`; 138/138 under both Windows compilers, CI
   green). The native checks are done on K, M (2026-12-07) and I
   (2026-12-08) ("Native-checks runbook" under "Implementing the decided
   rule — who and in what order"). E3 is done on Z (2026-12-08; no
   regression at large sizes, no contention at the library's piece
   sizes; "E3 done on Z" under E3). E4's step 0 is done on Z
   (2026-12-09, `f579e3c`, n = 139, CI green; "Step 0 done on Z" under
   the E4 runbook). E4 on Z is done (2026-12-09) with one stop
   condition: LogNormal PDF at 10,000–15,000 after a gap, PARALLEL up to
   1.70× slower ("E4 on Z" under the E4 runbook). Traced on Z the same
   day: the caller is held in `submitBatch`'s `notify_all`, and a late
   helper's piece holds the call after a long gap; one `notify_one` per
   helper removes the first ("Traced on Z" there). A crossed run that
   night ruled out a chained wake and a late-claim rule, and found the
   loss after a long gap is the wake itself. The wake (a `notify_one`
   per copy up to 4), the Windows floor (25 µs) and the long-gap
   condition are decided (user, 2026-12-10), built, and E4 rerun on Z:
   one stop by 0.07 that a six-round repeat of the cell and a repeat
   of the full E4 do not reproduce ("E4 rerun on Z" under the E4
   runbook). E4 on Z is done on the repeat (user, 2026-12-10; CI green on
   `4466ec9`). E4 on M passes under the condition
   amended for sleeping gaps on Apple silicon (user, 2026-12-11; "E4 on
   M" under the E4 runbook). E4 on K is done (user, 2026-12-12) under
   the condition for cells with one or two helpers after a gap, its
   LogNormal 4,096 judged at the measured cost ("E4 on K"). E4 on I is
   done on the repeat (2026-12-12; "E4 on I"). Gate (6) decided (user,
   2026-12-12). No library change since
   `4466ec9`. E4 is closed, the 2 ms table kept (user, 2026-12-12). Next
   concrete step: the user merges #346 (CI green on `fca929c`, run
   49046733727; the `FreeLibrary` test passes on Z and on both Windows
   CI legs)**.
6. **Dependency floors and minimum versions for the major release**
   [OPEN; user, 2026-11-28]. After the merge in step 5 and before the
   capture, so that step 7's L1 runs on the build contract that ships.
   Each item is decided by the user, then changed where it is enforced
   and stated where it is documented; every change is a "Breaking" entry
   in `CHANGELOG.md` and a line in `MIGRATION_GUIDE.md`. Nothing is
   decided before then; the review is done in detail, item by item, at
   this step [user, 2026-11-28]. Each item is sorted into one of three:
   - **going obsolete upstream**: a version whose own support ends
     within the release's life (Python 3.11 is the example; its effect
     on pylibstats' wheels and users is part of the case);
   - **worth a bump for what it brings**: a newer floor that buys a
     feature the build or code would use (CMake 3.28 is the candidate;
     what it would be used for is to be named, not assumed; the one use
     found so far is `FetchContent_Declare(... EXCLUDE_FROM_ALL)`, new in
     3.28, named in #287 and libhmm #146 as the way to keep a fetched
     dependency's install rules out of the install set; #287 is fixed
     here without it, by `INSTALL_GTEST` and `BUILD_GMOCK` OFF, so 3.28
     would simplify that and could apply to the fetched corvus and
     Highway as well; nothing else in the fleet's issues or the
     standards repo names 3.28, whose house style sets 3.25 for all six
     repos, so a change is a fleet change);
   - **following the ecosystem**: floors that move because the platforms
     and toolchains around them have (OS minimums; macOS 13 is thought
     still safe).
   For each: the current floor, the proposed one, the reason in one of
   the three, who it breaks, and where it is enforced and documented.
   - **corvus**: fetched pin is v1.2.1 (`ba1463f`, done). Open: the
     `find_package` floor (`cmake/FindOrFetchCorvus.cmake`) and the
     installed config's `find_dependency`, both 1.2 today; raising them
     to 1.2.1 refuses a system v1.2.0, which returns the same bits.
     libhmm ships the same corvus release (fleet coherence rule).
   - **Highway**: whatever corvus requires (CI installs 1.4.0); state it,
     since a system corvus brings a system Highway.
   - **CMake**: 3.25 (`CMakeLists.txt`, `CMakePresets.json` schema 6).
   - **Compilers and OS**: GCC 13, Clang 17, AppleClang 15, MSVC 19.38,
     clang-cl from Clang 17; macOS 13 (`docs/BUILD_SYSTEM_GUIDE.md`,
     `README.md`; enforced in `CMakeLists.txt`, whose messages still say
     "libstats v2.x requires"). Where a floor is enforced, CI must build
     at it.
   - **Python**, for the repo's scripts and the mpmath oracle: unstated
     (CI uses 3.12; `scripts/setup-pre-commit.sh` says 3.7+). pylibstats'
     own floor (the 3.11 drop) is decided there, with its v3.0.0 pin.
   Not breaking, and needing no entry: the `one_value` wrappers
   (`05fdb41`, internal to `src/math_utils.cpp`) and the v1.2.0 → v1.2.1
   patch (results and API unchanged). The breaking dependency change of
   v3.0.0 is corvus and Highway becoming required at all.
   **Prepared for the review [DERIVED, Z, 2026-12-12; read from the
   tree at `38a78b9`; upstream dates checked 2026-12-12 against the
   sources named; nothing decided].** Per item: the floor, where it
   is enforced, where documented, and what CI builds.
   - *corvus*: `find_package(corvus 1.2 CONFIG)`
     (`cmake/FindOrFetchCorvus.cmake:19`) and
     `find_dependency(corvus 1.2 CONFIG)`
     (`cmake/libstats-config.cmake.in:7`); fetched tag v1.2.1
     (`FindOrFetchCorvus.cmake:33`). CI installs v1.2.1 for the
     system-corvus leg.
   - *Highway*: no check of its own here; corvus asks for
     `find_package(hwy 1.4 CONFIG)` and fetches 1.4.0
     (corvus `cmake/FindOrFetchHighway.cmake`). CI installs 1.4.0.
     Stated nowhere in libstats' docs.
   - *CMake*: 3.25 (`CMakeLists.txt:1`; `CMakePresets.json` schema 6,
     `cmakeMinimumRequired` 3.25; README badge and line 317;
     `BUILD_SYSTEM_GUIDE.md:56`). corvus also sets 3.25 (for
     FetchContent's `SYSTEM`). No CI job runs at 3.25: the runners carry
     newer CMake. Who 3.28 would break: Debian 12 ships 3.25.1 in main
     (3.31.6 in bookworm-backports); Ubuntu 24.04 ships 3.28.3
     (packages.debian.org, packages.ubuntu.com).
   - *Compilers* (`CMakeLists.txt:103-116`, messages still say "libstats
     v2.x requires"; README:316; `BUILD_SYSTEM_GUIDE.md:11-14`):
     GCC 13 (built in CI only by the coverage job and the two AVX-512
     workflows; the main matrix and the strict leg use GCC 14 and
     ubuntu-latest's default), Clang 17 (built: ci.yml matrix, TSan, FMA),
     AppleClang 15 (not built, and no GitHub-hosted image can build it:
     `macos-latest` is `macos-26`, default Xcode 26.6; `macos-15` has
     Xcode 16.0-16.4 and 26.x; `macos-14`, the last with Xcode 15, was
     retired 2026-11-02 per the projects that migrated off it;
     runner-images READMEs and issues),
     MSVC 19.38 (not built: `windows-latest` carries VS 2026, MSVC 14.52;
     corvus asks only 19.30; 19.38 is VS 2022 17.8, whose LTSC servicing
     ended 2025-07-08, Microsoft lifecycle and release-history pages), clang-cl Clang 17 (documented only, not
     enforced; CI uses the VS-bundled clang-cl). By the rule above
     ("where a floor is enforced, CI must build at it"), AppleClang 15
     and MSVC 19.38 have no leg.
   - *macOS*: `LIBSTATS_MIN_MACOS_DEPLOYMENT_TARGET` 13.0, checked only
     when `CMAKE_OSX_DEPLOYMENT_TARGET` is set (`CMakeLists.txt:62-86`);
     README:318, `BUILD_SYSTEM_GUIDE.md:11`. No CI job sets it. macOS 13's
     last security update was 13.7.8 on 2025-08-20 (Apple's security
     releases page); GitHub retired the `macos-13` image on 2025-12-04
     (github.blog changelog, 2025-09-19). macOS 27 shipped 2026-09-14 and runs
     on Apple silicon only, so 26 is the last macOS for Intel Macs; Sonoma's
     last security update was 14.8.9 on 2026-08-06 (Apple's security
     releases page). Apple now patches 15, 26 and 27. GitHub's
     `macos-15-intel` image is due to end in August 2027.
   - *Python*: unstated in the docs; `scripts/setup-pre-commit.sh`
     checks only that `python3` exists; CI uses 3.12. The scripts use
     f-strings and `importlib` only (stdlib). Python 3.10 reached end of
     life on 2026-10-01; 3.11 is security-only until 2027-10, within
     v3.0.0's life (devguide.python.org/versions, python.org/downloads).
   - *Threads, TBB*: `find_dependency(Threads)`, TBB optional
     (`libstats-config.cmake.in:6-9`); no version floor.
   **Decided: two floors per item [user, 2026-12-12].** The *supported
   floor* follows upstream support as checked above. It is what the
   docs state and what CI builds at. An issue that reproduces only below
   it may be closed without further justification. The *enforced floor*
   is where configure fails (`FATAL_ERROR`). Between the two, configure
   warns that the build is unsupported and goes on. This keeps K (2017
   MacBook Pro: Ventura is its last macOS, Apple's Ventura compatibility
   list; AppleClang 15) building v3.0.0 below the supported floor until
   it is retired. Retiring K is not planned. *macOS rule* [user,
   2026-12-12]: the supported floor is the macOS releases Apple patches
   when each libstats release ships (Apple's three latest, as Homebrew
   uses), so it rises with Apple's releases and each release states its
   own. Intel macOS leaves the supported set when Apple stops patching
   macOS 26; x86-64 stays supported on Linux and Windows.
   | Item | Supported | Enforced | Reason (bucket) |
   |---|---|---|---|
   | macOS | 15 | 13 (when a deployment target is set) | the releases Apple patches when a libstats release ships: 15, 26, 27 today (obsolete upstream) |
   | AppleClang | 16 (Xcode 16.0, on `macos-15`) | 15 | oldest Xcode on a hosted image; runs on macOS 15 (Xcode 16 needs 14.5, Apple's Xcode 16 release notes) |
   | MSVC | 19.44 (VS 2022 17.14) | 19.38 | 17.14 is serviced to 2032-01; 17.12 LTSC ended 2026-07, 17.8 in 2025-07 (Microsoft's compiler-versions and servicing pages) |
   | GCC / Clang / clang-cl | 13 / 17 / 17 | 13 / 17 / 17 | unchanged; nothing argues against them |
   | CMake | 3.25 | 3.25 | Debian 12 ships 3.25.1; fleet house style; 3.28 not taken for v3.0.0 |
   | Python (scripts) | 3.11 | none | 3.10 is end of life (obsolete upstream) |
   | Highway | 1.4 | via corvus | stated, since a system corvus brings a system Highway |
   The corvus `find_package` floor is 1.2.1, the pin [user, 2026-12-13;
   #352, with the canary comparing full versions]. [DERIVED] Xcode 16.0 on `macos-15` reports "Apple clang
   version 16.0.0 (clang-1600.0.26.3)", and VS 2022 17.14 on
   `windows-2022` reports MSVC 19.44.35230 (CI run 49060895245,
   2026-12-13, the floor legs' compiler checks).
   *Work it implies* (one PR, before step 7) [done: #350, merged as
   `b16e7ad` on 2026-12-13: all of the list below, plus CI changes made
   while `ci.yml` was open: pull requests into `dev/**` run the workflow,
   the cl.exe leg's timeout drops from 40 to 30 minutes (11 at the v1.2.1
   pin), the floor legs assert their compiler, the report-only lint job is removed (an enforced
   cppcheck is #349, patch milestone), and `ilammy/msvc-dev-cmd` runs on the
   clang-cl leg only [user, 2026-12-12]]:
   - `CMakeLists.txt`: a supported-floor `WARNING` beside each
     `FATAL_ERROR`, for the compilers and the macOS deployment target.
     The messages say v3.0.0, not "v2.x".
   - README and `docs/BUILD_SYSTEM_GUIDE.md`: a table with both floors
     and the rule above.
   - CI builds at the supported floors:
     - a `macos-15` leg with Xcode 16.0 selected;
     - an MSVC leg on VS 2022 17.14 (`windows-2022`), since
       `windows-latest` carries VS 2026;
     - the scripts' self-tests run under Python 3.11.
   - `CHANGELOG.md` "Breaking" and `MIGRATION_GUIDE.md` lines for the
     raised supported floors (macOS 15, AppleClang 16, MSVC 19.44,
     Python 3.11).
7. **Capture**: every table again in the spaced mode (all existing
   tables were measured with the polling alive), then L1 on every
   machine and L2 on I, K and M ("Three accuracy blocks").
   **Step 7 runbook [DERIVED, 2026-12-13; 7a checked on Z and in WSL,
   no sitting run yet].** Landing: from step 7, dev is the working
   branch; commit and push to it directly, no PR [user, 2026-12-13;
   AGENTS.md "Landing changes"]. A push to dev starts no CI run, so a
   code, build or CI change is followed by
   `gh workflow run ci.yml --ref dev/v3.0.0-corvus-adoption`, read
   before the next step.
   *7a: the capture scripts [done on dev, 2026-12-13].* Every table since
   v2.4.0 came from a direct capture (one bundle,
   `strategy_profile_run{1,2,3}.csv`) run by a per-sitting launcher kept
   as evidence (Z: `docs/bench-evidence/2026-11-24-zen4-v300-l4/quiet.ps1.txt`;
   I: the 2026-11-21 bundle's `logs/quiet_run.sh.txt`). The tracked
   `capture_dispatcher_profile` scripts were the June harness (one
   directory per run, a layout `derive_threshold_rows.py` cannot read)
   and passed no gap. **Decided [user, 2026-12-13]: the tracked scripts
   become the direct-capture launcher.** `scripts/capture_dispatcher_profile.sh`
   (Linux, macOS) and `.ps1` (Windows) now write one bundle of
   `strategy_profile_run{N}.csv` under `<build>/profiles/dispatcher/`,
   pass `--gap-us 2000` by default, and before each run wait for a quiet
   gate (two consecutive samples; abort with exit 2 after 60 min) and
   run a 25 s discarded warm-up. They log the busiest other processes
   once a minute, refuse a dirty tree or a non-Release build, and copy
   the bundle to `data/profiles/dispatcher/` only when every run passed;
   `--only` (`-Only`) runs a plumbing check and never copies. The `.ps1`
   opts each run out of power throttling, holds the display awake
   (`windows_quiet_run.ps1`), aborts on a standby event inside a run,
   takes `-BuildDir` and an optional `-ClockProbe`. The `.sh` re-runs
   itself under `caffeinate -d -i -s` on macOS and takes
   `--expect-governor` on Linux. Also decided [user, 2026-12-13]:
   `threshold_validator` is left as it is (a header note: first crossing,
   no margin; step 7 derives with `derive_threshold_rows.py`), and **row
   costs come from the spaced bundles**; `derive_row_costs.py` prints
   each bundle's gap. Checked: the `.ps1` end to end on Z (`-Only
   Uniform`, two runs; the bundle reads in `analyze_crossovers.py` with
   gap 2000, and in `derive_row_costs.py`); the `.sh` end to end in WSL
   Ubuntu with a stub profiler (gate, warm-up, two runs, noise sampling,
   valid `metadata.json`, the gate abort). **Not run: the `.sh` on
   macOS (`caffeinate`, `top -l` parsing, `sysctl vm.loadavg`) or on a
   real Linux build** (`/proc/stat` gate, `top -b` parsing, governor);
   so step 2 of every sitting below starts with a smoke run.
   *Who captures what* (one table per machine, as in the R8 capture):
   Z → `kAvx512` (clang-cl Release, `build-clangcl`; cl.exe only for
   correctness), K → `kAvx2`, I → `kAvx`, M → `kNeon`. Z also captures
   the direction-check bundle for K's rows: a Release clang-cl build
   with `-DLIBSTATS_MAX_SIMD_TIER=AVX2` (as `2026-10-14T03-05-23Z_…`;
   tests and examples off), captured spaced with the same script (the
   bundle's `simd_tier_capped` reads AVX2).
   *Timing* [DERIVED, Z, 2026-12-13]: one distribution spaced takes
   102 s on Z, so a full run is about 46 minutes and three runs about
   2.3 hours plus gates and warm-ups. Slower machines take longer (K's
   back-to-back runs were 40 min, M's 26, I's 70).
   *Each machine's sitting, in order*:
   1. **Sync and build.** `git pull --rebase` on dev; rebuild Release
      (Z: `cmake --build build-clangcl` from a vcvars64 shell). The
      scripts warn when `strategy_profile` is older than the last commit
      to the sources it is built from (`src/`, `include/`, `cmake/`, the
      CMake files, `tools/strategy_profile.cpp`, `sustained_timing.h`).
   2. **Smoke run, before anything is measured** (all four; required on
      I, K and M, where the `.sh` has never run):
      - I, K, M: `scripts/capture_dispatcher_profile.sh --build-dir <dir>
        --runs 1 --warmup 3 --gate cpu:100 --only Uniform`
      - Z: `.\scripts\capture_dispatcher_profile.ps1 -BuildDir
        build-clangcl -Runs 1 -WarmupSec 3 -QuietPct 100 -Only Uniform`
      It takes a few minutes and copies nothing. Read its bundle under
      `<build>/profiles/dispatcher/`: `logs/run.txt` shows the gate, the
      warm-up and `run 1 end exit=0`; `logs/noise_run1.txt` names real
      processes with CPU figures (the `top` parsing); `metadata.json`
      parses (`python3 -m json.tool`); on macOS `run.txt` says
      `caffeinated=1`; on I it shows the governor. Then try the real gate
      once (`--gate load:0.30` etc., `--wait-min 1`) to see it read a
      sane value. Fix any script fault on dev before step 4.
   3. **L1** on the head that will be captured ("The steps"). Expect 0
      warnings and every test passing (143 at `850e05a`; 140 at E4).
   4. **Spaced capture**, three runs, the machine's gate:
      - I: `scripts/capture_dispatcher_profile.sh --build-dir <dir>
        --gate load:0.30 --expect-governor schedutil`
      - K: `... --gate load:2.0` (screen may lock; `caffeinate` holds it)
      - M: `... --gate cpu:15` (pause Time Machine; mediaanalysisd broke
        the 2026-11-22 capture's quiet)
      - Z: `.\scripts\capture_dispatcher_profile.ps1 -BuildDir
        build-clangcl` (CPU below 8%; add `-ClockProbe <exe>` built from
        `docs/bench-evidence/2026-10-05-zen4-msvc-vs-clangcl/clock_probe.cpp`),
        then the AVX2-capped build the same way for K's direction check.
      `--large` only if a run reports the 500,000 ceiling. Complete the
      copied bundle's `manifest.txt` capture notes (machine, compiler,
      dependencies, quiet record from `noise_run*.txt`, run-to-run
      spread), commit the bundle and push.
   5. **L2**, I, K and M only ("Three accuracy blocks": 26,882 rows, 0
      violations, only the banner and seven `cauchy` rows move).
   6. **Floor spot-check**, K and I, after the new costs are in the
      header: LogNormal 4,096 under the E4 gaps,
      `batch_gap_bench --dist LogNormal --sizes 4096 --gaps 0,2000,20000`
      and `--sleep --gaps 2000,20000`, read with `e4_analyze.py`
      [ILLUSTRATIVE command: the E4 runbook's `e4_run.sh` lines, one
      row]. It asks whether those cells stay inside E4's stated costs at
      the captured costs.
   *7b: re-capture Z, K and I with the code-layout options, before any
   further A/B [user, 2026-12-17: "if the best solution is to just rerun
   all machines, that's fine"].* From `7417bc2` libstats' x86-64 code is
   built with branch padding and 64-byte loop alignment
   (`cmake/CodeLayout.cmake`, `docs/BUILD_SYSTEM_GUIDE.md` "Code
   layout"), so the December bundles of Z, K and I, and Z's AVX2-capped
   one, measured code that no longer ships. Their rows and costs come
   from new bundles. **M keeps its bundle if its layout check passes**:
   the options do not apply on ARM, and nothing else in the library or
   the profiler has changed since `9aeeb87` (the profiler's input
   generators moved to `tools/bench/profile_inputs.h` unchanged; at -O2
   Weibull's differ in the last bits). The JCC erratum is Intel's, but
   an ARM core can have its own alignment effects, so M measures rather
   than assumes (rule 9 of Standards' `PERFORMANCE-MEASUREMENT.md`):
   `test_code_layout` now builds on AArch64 too. **L2 stands on every
   machine**: the options add padding and alignment, not different
   arithmetic.
   *Order [DERIVED, K, 2026-12-17]: none required.* No machine's step
   reads another's result: kAvx2's `confirm=` (Z's capped bundle) only
   adds a "Z direction differs" note to the derivation report and
   changes no row, and each A/B judges its own table. The four sittings
   can run in any order or at once; only the final derivation commit
   waits for all four. K goes first, being ready.
   *M's sitting*: sync and build Release; the layout check as step 2
   below, on that one tree only (there is nothing to turn off), three
   runs behind `--gate cpu:15`'s conditions. **A pass means M's bundle
   stands; then its A/B. A failure is a finding: stop.** The response
   would be a loop-alignment option on AArch64 and a re-capture.
   **M's layout check passed [DERIVED, M, 2026-12-17]: M's bundle
   stands.** At `67111fe` (AppleClang 21.0.0, `build-release` rebuilt
   clean; configure: "Code layout: not a single x86-64 target (arm64);
   none applied"; L1 0 warnings, 139/139, GCD), the four probes place
   the library 16, 32 and 48 bytes apart (`nm`), and three gated runs
   (gates 14.1/10.1, then quiet) passed with every kernel within 1.008×
   (an ungated run: 1.010×). So no layout option is needed on M1. M's
   A/B smoke passed (both trees 0 warnings, clock check OK). The first
   A/B run died at 22:40 on 2026-12-17, 10 min in, when the Claude app
   relaunched for an update and took its launchd job with it.
   **[Void under spaced-v2 (7c): this A/B, its bundle and the five
   decisions below; kept as the spaced-v1 record.]**
   **M's A/B, done 2026-12-18 08:58–11:29 at `6e1fc7c`
   (`docs/bench-evidence/2026-12-16-step7-table-ab/M/`)**, started from
   Terminal.app: four runs, 2209–2213 s each, gates 14.1, 6.3, 5.5,
   7.9 (no waits), exit 0, 0 warnings, clock check "OK: one clock
   across the runs" (1.5564 ns per step in all four). Noise bursts
   ≥ 20% are single samples only (`installd` 2, `media-indexer`,
   `logd`, `diskarbitrationd`, `launchd`, `runningboardd`); peak load
   8.15. Judge: CONFIRM 23, REFUSE 5. **The REFUSE rows are decided
   [user, 2026-12-18]** (P/V = forced PARALLEL over VECTORIZED, both
   files; the margin is 0.80):
   - Exponential CDF 25000→12288, A/B 20480 (5/6 pairs): **20480**.
     P/V < 1 from 8192 up, but 0.93/0.93 at 16384 and 0.73/0.89 at
     12288; the rule's crossover is 20480.
   - FisherF LogPDF 2048→5120, A/B 3072 (6/6): **3072**. 0.80/0.80 at
     3072, 0.69/0.70 at 4096; 5120 would leave that win unused.
   - Laplace CDF 6144→20480, A/B 12288 (10/14): **12288**. 0.69/0.71
     at 12288, 0.70/0.86 at 16384; the disagreements are below 12288.
   - Rayleigh CDF 25000→12288, A/B 10000 (5/6): **10000**. Every size
     from 10000 passes in both files (0.72–0.78).
   - Uniform PDF NEVER→500000, A/B 300000 (2/2): **500000** (the
     table). VECTORIZED is a flat 0.24 ns/element, recorded to two
     decimals, so 300000's 0.79 is within that rounding of the margin;
     400000 and 500000 pass clearly. About 15 µs per call is at stake.
   Each x86-64 sitting, in order:
   1. **Sync and build** Release at the head, as step 1 above. Configure
      prints `Code layout:` and the options (Z clang-cl
      `/clang:-mbranches-within-32B-boundaries;/clang:-falign-loops=64`,
      I GCC `-Wa,-mbranches-within-32B-boundaries;-falign-loops=64`); a
      line saying none applied, or a compiler warning that rejects one,
      is a finding. Also a tree without them, guard targets only:
      `cmake -S . -B build-layout-off -DCMAKE_BUILD_TYPE=Release
      -DLIBSTATS_STABLE_CODE_LAYOUT=OFF` (Z: clang-cl and Ninja, as
      `build-clangcl`), then `cmake --build build-layout-off --target
      test_code_layout code_layout_probe_pad0 code_layout_probe_pad16
      code_layout_probe_pad32 code_layout_probe_pad48`.
   2. **Layout check**, behind the machine's gate, a few minutes: run
      `ctest --test-dir <tree> -R '^test_code_layout$' -V` six times,
      alternating the tree without the options and the tree with them
      (off, on, off, on, off, on), and keep the table each prints
      (kernel cost per offset in reference-loop units, and max/min).
      **With the options it must pass; a failure is a finding: stop.**
      Without them it records whether placement moves cost on this CPU
      (K: Cauchy PDF 1.30×, Exponential LogPDF 1.11×). The options' cost
      on this CPU is each kernel's value with them against its median
      over the four offsets without them: the open question of whether
      the options cost anything where there is no erratum (I, Z), and
      what Standards' build rule waits on. On Z the guard has been
      built (CI, clang-cl) but never run: run it once ungated first, and
      then opted out of power throttling as for the capture. K's check
      is done (2026-12-17: without the options 6 of 6 runs failed, with
      them 6 of 6 passed, largest 1.03×).
   3. **L1** at the head (step 3 above).
   4. **Spaced capture** (step 4 above; on Z the AVX2-capped build as
      well). The script ends with `clock check` in `logs/run.txt`
      (detail in `logs/clock_check.txt`). **A FLAGGED run is a finding:
      stop and report**; retaking it is the user's call. Commit the
      bundle and push.
   5. **Candidate**: point the machine's entry in `TABLES_V300`
      (`scripts/derive_threshold_rows.py`) at the new bundle (`new=`;
      Z's capped bundle is kAvx2's `confirm=`) and run
      `scripts/make_candidate_header.py`, which rebuilds the candidate
      from `TABLES` (rows from the derivation, costs from
      `derive_row_costs.py`; checked byte for byte against the
      2026-12-16 candidate). `--check` says whether a candidate is
      current. Commit both; a conflict between machines in the
      candidate is resolved by rerunning the script.
   6. **A/B** ("Per machine, one quiet sitting" below) against that
      candidate; its log ends with `clock check`, read as in step 4. On
      K that is the rerun with the aligned inputs.
   *7c: spaced-v2 [user, 2026-12-19; from `6b5829a`].* Both tools time
   spaced cells with fresh inputs each gap, 100 µs of AVX work at the end
   of each gap (x86-64 with AVX; Ivy Bridge included), and, on x86-64,
   the clock pin (physical cores − 1 spinners: Z 5, I and K 3; on Z the pin stands
   down, status entry 2026-12-20) with the
   level wait and the 0.2 µs regularity floor (`scripts/PROFILING_METHOD.md`,
   "spaced-v2"). Nothing to configure: the defaults are the method.
   Every bundle and A/B timed before it is void (status entry,
   2026-12-19, "Which sittings spaced-v2 voids").
   - **Read in every capture and A/B** (`logs/clock_check.txt`, written
     by both capture scripts and `table_ab_run.sh`): `OK: one clock
     across the runs`; per run, off the level ≤ 1% (flagged above) and
     the throughput level within 0.5% of the lowest run's (flagged
     above); the irregular share is printed, not flagged. Each run's log
     (`logs/strategy_profile_run<i>.txt`, the A/B's `logs/<run>.err`)
     shows `Timing method: spaced-v2`, `spaced gap: 2000 us; vector
     warm-up 100 us; fresh inputs up to n = 16384` (`vector warm-up 0 us` on M)
     and a `clock pin (end)` line with `waits for the level`. **K's
     clean figures** (2026-12-19): capture 0.4–0.7% off level, 0.8–1.0%
     irregular; A/B 0.2–0.5% and 2.1–2.7%; no wait timed out. **The pin,
     warm-up and level wait are verified on K only: on I and Z a flag,
     an irregular share well above K's, or a `timed out` count above 0
     is a finding: stop and report before the A/B.**
   - **I** (`kAvx`): steps 1, 3, 4, 5 and 6 of the x86-64 sitting above.
     The layout check and the options' cost stand (layout, not timing),
     as does L2. After step 5, read the floor spot-check from the new
     kAvx LogNormal PDF cost ("The floor spot-check needs no sitting"
     below): 2 helpers at 4,096 while the cost is at least 12.21 ns.
     The REFUSE decisions of `99c19a7` fall; the new A/B's go to the
     user. **Capture done, A/B stopped [I, 2026-12-20; OPEN, user]**: the
     A/B's new pass pinned a bad throughput level (status entry,
     2026-12-20). Next: after the placement audit and Z's pending work.
   - **Z** (`kAvx512`, and the AVX2-capped bundle as kAvx2's
     `confirm=`): the whole x86-64 sitting above, steps 1–6 (Z has run
     none of 7b). **Captured 2026-12-20 as evidence only [Z; OPEN,
     user]**: both bundles on a dirty tree (the fixes, since committed in `63f3d74`, in the
     status entry; `logs/fixes.patch` in each bundle), pin standing
     down; not for `TABLES_V300` until the fixes are committed and the
     temp-buffer question is settled. Result [DERIVED, Z]: bundles
     `2026-12-20T11-42-15Z` (kAvx512) and `2026-12-20T16-37-12Z`
     (AVX2-capped); clock check OK in both, the pin stood down in 6 of
     6 runs (25–100% held samples off), 0 cells off the level, 3.3–4.3%
     irregular. Run-to-run spread over cells ≥ 5 µs: median about
     1.01–1.04 per family; >1.1 in 689 of 5676 (kAvx512) and 638 of
     5788 (AVX2); >1.5 in 22 and 14. Laplace AVX2 is the outlier
     (median 1.099, 101 of 203 cells >1.1, 81 of them in run 1,
     SCALAR rows included), so Laplace's process mode is not the
     library temp buffer alone. The rest scatter across runs and sit
     mostly in PARALLEL and large-batch rows. No candidate, no A/B yet; the
     Windows A/B is `scripts/table_ab_run.ps1`. For the A/B (manual, below), keep the layout
     `check_run_clock.py` reads: the four CSVs as `tab_old_1.csv`,
     `tab_new_1.csv`, … and each run's stderr as `logs/old_1.err`,
     `logs/new_1.err`, …; then `python scripts/check_run_clock.py
     tab_*.csv > clock_check.txt` beside the judge.
   - **M** (`kNeon`): the capture (step 4, `--gate cpu:15`), candidate
     and A/B; its layout check stands. M gets fresh inputs only (no
     warm-up, no pin), so its log's pin line reads `clock pin (end):
     off`.
     **Done [DERIVED, M, 2026-12-19]**, one unattended sitting from
     Terminal.app (`quiet_7c.sh --then-ab`: capture, bundle clock check,
     candidate rebuilt, A/B on it with `--allow-dirty`), at `7a37440`,
     build-release 0 warnings, L1 139/139. *Capture* 14:21–17:13, bundle
     `data/profiles/dispatcher/2026-12-19T19-21-10Z_darwin-arm64_dev-v3.0.0-corvus-adoption_sha-7a37440`:
     three runs, 3,376–3,388 s each; logs show `spaced-v2`, `vector
     warm-up 0 us; fresh inputs up to n = 16384`, `clock pin (end):
     off`; clock check OK (one clock, 0 off level), irregular 0.7–0.8%
     (K's clean 0.8–1.0%); spread p90 3%, p99 13%. One burst in run 3
     (mds, Books, fileproviderd, two samples): manifest. *Candidate*
     rebuilt with it as kNeon's `new=`; after K's `1929533` merged in,
     `make_candidate_header.py --check` matches and the kNeon rows and
     costs are byte-identical to those the A/B ran. *A/B* 17:13–19:55
     (`docs/bench-evidence/2026-12-16-step7-table-ab/M/`): four runs,
     2,380–2,393 s, gates 4.5–7.1% (no waits), exit 0, clock check OK,
     0 off level, irregular 2.3–2.6% (K's A/B 2.1–2.7%). Judge: CONFIRM
     22, REFUSE 9. **The REFUSE rows are decided [user, 2026-12-19]:
     M's proposal for each, in brackets** (P/V both files, margin 0.80;
     seven take the A/B crossover, Uniform PDF keeps the table's 500000,
     HalfNormal LogPDF's crossover is its old 200000):
     - Cauchy LogPDF 50000→300000, A/B 75000 [75000]: 0.69/0.74 at
       75k, ≤ 0.75 above; pass-through to StudentT.
     - Exponential CDF 25000→10000, A/B 20480 [20480]: 0.82/0.82 at
       16384, as on 2026-12-18; every size from 8192 below 1.
     - Geometric LogPDF 2048→6144, A/B 4096 [4096]: 0.67/0.67 at 4096,
       ≤ 0.62 above; pass-through to NegBinomial.
     - HalfNormal LogPDF 200000→100000, A/B 200000 [200000, no
       change]: 0.80/0.82 at 100k, 0.87/0.74 at 150k, 0.55/0.53 at 200k.
     - Laplace CDF 6144→10000, A/B 12288 [12288]: 0.79–0.81 at
       10000–10240, 0.70 at 12288.
     - Poisson LogPDF 10000→20480, A/B 12288 [12288]: 0.77/0.77 at
       12288, 0.64 at 16384, 0.83/0.75 at 20480.
     - Uniform PDF NEVER→500000, A/B 300000 [500000]: 0.79 at 300k is
       within the two-decimal rounding of a 0.24 ns cost (as
       2026-12-18); 0.69–0.73 at 400–500k.
     - Uniform LogPDF 500000→NEVER, A/B 300000 [300000]: the table's
       NEVER is refuted (0.71 at 400k, 0.75 at 500k, both files).
     - Uniform CDF 25000→16384, A/B 32768 [32768]: PARALLEL is slower
       at 25000 in both files (1.12/1.11), so 16384 would lose there.
   - *Time under spaced-v2* (K, 2026-12-19): capture 3 h 48 min (three
     runs, level waits and gates included; 3 h 10 min on 2026-12-17),
     A/B 2 h 21 min (unchanged). Allow I's and Z's captures about 20%
     more than their last ones.
   **I's sitting [DERIVED, I, 2026-12-19]**: build and L1 at `aed19ab`;
   layout check, capture and candidate as the status entry above
   (bundle `2026-12-19T04-26-44Z_..._sha-ee154c8`, committed `13220b8`).
   **I's A/B, done 2026-12-19 08:56–12:01 at `13220b8`
   (`docs/bench-evidence/2026-12-16-step7-table-ab/I/`)**: both trees 0
   warnings, four runs of 2,562–2,564 s, each gate passed below 0.30
   after 1.5–4 min, exit 0, clock check "OK: one clock across the runs"
   (every file within 1.9% of 1.40967 ns per step). One noise burst
   ≥ 10%: `apt-show-versions` 85% (one sample, old_2, 10:59). Judge, 46
   changed rows: CONFIRM 42, REFUSE 3, UNTESTED 1; no DISPATCH flag.
   UNTESTED is InverseGamma CDF 2048→4096, below the fork: no dispatch
   change. Below 4096 forced PARALLEL does not fork and times as
   VECTORIZED (P/V 1.00 at 2048 and 3072 in all four files, AUTO the
   same under both tables); from 4096 it forks and wins at P/V
   0.19–0.27 (about 750 ns an element). **The REFUSE rows are decided
   [user, 2026-12-19]: all three take the A/B crossover** (P/V =
   forced PARALLEL over VECTORIZED, the new build's two files; the margin
   is 0.80):
   - Beta LogPDF 4096→6144, A/B 8192 (4/4): **8192**. 1.49/1.50 at 6144,
     0.83/0.82 at 7168, 0.78/0.80 at 8192, 0.71 and lower from 10000.
   - ChiSquared PDF 4096→10000, A/B 12288 (10/10): **12288**. PASS->GAMMA, so AUTO
     follows Gamma PDF's 10000, CONFIRM: 0.83/0.84 at 8192, 0.81/0.83
     at 10000, 0.81/0.81 at 10240, 0.70/0.69 at 12288.
   - Weibull LogPDF 4096→7168, A/B 10240 (6/6): **10240**. 1.03/1.06 at 7168,
     0.77/0.83 at 8192, 0.81/0.82 at 10000, 0.78/0.77 at 10240.
   *Time*: K about 3 h 20 min for the capture (62 min a run in
   December) and 2 h 15 min for the A/B; I and Z as step 4 and the A/B
   estimates below. The capture and the A/B can run in one sitting with
   step 5 between them, the A/B passing `--allow-dirty` for the two
   tracked files step 5 changes; its log records the dirty count.
   *Deriving, on Z or any machine, once all four bundles are in*:
   - **Dry-run derivation [DERIVED, K, 2026-12-16; dev `f5fce24`;
     `docs/bench-evidence/2026-12-16-step7-dry-derivation/`; nothing
     applied, tracked script unchanged].** `TABLES` as this step says
     (`new=` the spaced bundle, `prev=` the current `new=`, kAvx2's
     `confirm=` Z's `2026-12-14T03-38-09Z_…`), margin 1.25, three
     variants: **A** the script as it stands, 95 values change; **B**
     the new data alone (rule 2 off, BENCH_CROSSOVER, TAKE_CANDIDATE,
     KEEP_ROW and DROP_OVERRIDE empty), 119 change (Z 18, K 31, I 42,
     M 28); **C** as B at margin 1, 149 change.
     - **Every `prev` is back to back and, but for Z's `164cbce`, before
       #320; every entry in the four decision sets is October–November
       evidence: margin 1, back to back, the polling pool.** Under A, 52
       rows differ from B only because of those: rule 2 keeps 36 table
       values far from three agreeing spaced runs (kAvx2 InverseGamma
       LogPDF 25k against 400k/400k/400k; Exponential LogPDF 25k
       against 150k×3), BENCH_CROSSOVER forces 7, KEEP_ROW 5,
       TAKE_CANDIDATE 4.
     - **Direction**: 103 of B's 119 changes move later (median ×2.0–2.4
       per table); the margin alone accounts for 38 (C keeps them).
       AUTO stays VECTORIZED longer on every tier.
     - **NEVER**: InverseGamma PDF goes to NEVER on Z, K and M and 500k on
       I, InverseGamma LogPDF to 250k–500k on all four: one finding on
       every tier, and I's 2026-11-21 A/B (the serial fixup loop bounds
       the gain) agrees. Uniform LogPDF on Z and Gaussian LogPDF on K go
       to NEVER on the maximum of a > 2× spread (one NEVER run); kNeon
       Uniform PDF comes in from NEVER at 500k×3.
     - **Z direction** differs on three kAvx2 changes (Cauchy PDF,
       Pareto LogPDF, VonMises LogPDF: K later, capped Z same); K is the
       native machine.
     - **Decided [user, 2026-12-16]: derive from B.** The script's
       v3.0.0 mode (the default) reads the spaced bundles with rule 2 and
       the four decision sets off; `--legacy` keeps the pre-v3.0.0
       configuration, and `--legacy --margin 1` reproduces the earlier
       output byte for byte (checked). The A/B set is B's 119 changed
       rows; the 205 others keep their table value.
   - **`table_ab_bench` could not settle these rows; fixed on dev
     [K, 2026-12-16].** It timed back to back only, and 78 of the 119
     proposals fell between its 10 sizes. It now takes `--gap-us N` (the
     profiler's spaced timing, median call), the profiler's 28-size grid
     (`--large` to 2M) and `--only`. `scripts/table_ab_run.sh` (Linux,
     macOS) builds an old tree (this checkout) and a candidate tree (a
     detached worktree at `build-ab/candidate-src` with the candidate
     header), builds the bench against each, and runs old, new, old, new
     at `--gap-us 2000` behind the capture script's quiet gate, warm-up
     and noise log, for the cases with changed rows only; then
     `scripts/table_ab_judge.py` rules on each row.
   - **Criterion [DERIVED, K, 2026-12-16; the user's "margin 1.25
     equivalent"]**: forced PARALLEL and VECTORIZED pooled over the four
     files; the A/B's crossover is the derivation's own rule on that data
     (from the fork up, PARALLEL × 1.25 ≤ VECTORIZED there and at every
     larger size). **CONFIRM** when it lies within one bench size of the
     new value, **REFUSE** otherwise, with the A/B crossover printed. Per
     row it also gives the per-file agreement at the affected sizes and
     AUTO under the new table against the strategy it means (DISPATCH
     above 1.10×). A REFUSE row takes the table value or the A/B
     crossover, by the user.
   - **Candidate header**:
     `docs/bench-evidence/2026-12-16-step7-table-ab/dispatch_thresholds.h.candidate`:
     the v3.0.0 mode's 119 values and the spaced row costs (median,
     [user, 2026-12-16]). Its README says how to rebuild it.
   - **The floor spot-check needs no sitting [DERIVED, K, 2026-12-16]**:
     at LogNormal PDF 4,096 the candidate costs wake the same helpers as
     the current header on K (1, cost 7.19 → 6.79) and on I (2, 13.8 →
     12.5), so the library runs that cell exactly as in E4 and E4's
     results stand. I's 7b bundle gives 12.4: still 2 helpers
     (25,000 / 12.4 = 2,016 elements a helper), 1.6% above the 12.21
     at which it drops to 1 [DERIVED, I, 2026-12-19]. K's spaced-v2 7b
     bundle gives 6.82: still 1 helper (3,665 elements a helper), 11.8%
     above the 6.10 at which it drops to none [DERIVED, K, 2026-12-19].
     I's spaced-v2 re-capture is to be read the same way. The release
     documents say so. Where the costs do move a helper count: K Poisson
     PDF 4,096 (4 → 3; K's 7b cost 24.2 keeps it), M LogNormal PDF
     25,000 (4 → 3), Z Poisson PDF 10,000 and 25,000 (3 → 4, 8 → 11).
   - **Per machine, one quiet sitting, in any order**: each tier reads
     only its own table and costs, Z's bundle already holds the kAvx2
     direction check, and pass-through rows stay on their own tier, so
     the four can run at the same time. On I, K and M:
     1. `git pull --rebase` on dev (clean tree).
     2. **Smoke**: `scripts/table_ab_run.sh --table <T> --smoke`. It
        builds both trees (so the real run's builds are no-ops), runs
        one case once, and judges it. Read `logs/run.txt` (both builds
        exit 0, the bench lines, `exit=0`) and `judge.txt`.
     3. **Run**, the machine's gate: K `--table kAvx2 --gate load:2.0`;
        I `--table kAvx --gate load:0.30 --expect-governor schedutil`;
        M `--table kNeon --gate cpu:15` (Backblaze's LaunchDaemon booted
        out and CCC paused, as for M's capture).
     4. Copy `build-ab/runs/<id>/` to
        `docs/bench-evidence/2026-12-16-step7-table-ab/<machine>/`,
        commit and push; the REFUSE rows go to the user.
     **Z** [ILLUSTRATIVE; the .sh does not run on Windows]: a detached
     worktree of the head with the candidate header copied in;
     `libstats_static` Release with clang-cl (Ninja) in both trees; the
     bench built against each (`stats_static.lib`, `corvus.lib`,
     `hwy.lib`, as `tools/bench/README.md` "Windows"); run `--gap-us 2000
     --only <the cases of kAvx512's changed rows>` old, new, old, new,
     each opted out of power throttling, display held on, CPU below 8%;
     then `python scripts/table_ab_judge.py --rows rows_kAvx512.txt
     tab_old_1.csv tab_new_1.csv tab_old_2.csv tab_new_2.csv`.
     **Smoke on K [DERIVED, K, 2026-12-16; dirty tree, before the
     commit]**: both trees built with 0 warnings, gate, warm-up and noise
     log as in the capture, one case (Bernoulli) 103 s a run, judge
     ran. **Seen again, not new: Bernoulli dispatches on Binomial's row**
     (L5 on M, 2026-11-22: "a dispatch change, not a row; not acted
     on"; the header has said "pure pass-through" since 2026-10-14). The
     smoke measures its size on kAvx2, spaced: Binomial's row (4096) and
     cost (CDF 785 ns/element, profiled at n = 20) send a Bernoulli CDF
     batch PARALLEL at 4,096, where forced PARALLEL is 2.37× slower than
     VECTORIZED (Bernoulli's own CDF cost is 8.71 ns/element; PARALLEL
     first wins at 16,384–20,480); LogPDF 1.13× at 4,096. One ungated
     smoke pass at load 3–5: the size is provisional. A Bernoulli row
     changes nothing in either binary, so the old A/B could not see it;
     the judge labels such rows `PASS->NAME` (Bernoulli → Binomial;
     Erlang, InverseGamma PDF/LogPDF → Gamma) and gives them no DISPATCH
     flag (also Geometric → NegBinomial, ChiSquared → Gamma, Cauchy
     LogPDF → StudentT, from the code). The design question, including
     parameter-dependent cost in general, is #353, a v3.0.0 decision
     ("Dispatch is settled in v3.0.0" in the status block).
     **K's A/B, done 2026-12-16 21:45–23:57 at `a73f31f`
     (`docs/bench-evidence/2026-12-16-step7-table-ab/K/`)**: four runs,
     1796 s each, every gate passed (waits under 5 min), exit 0, 0
     warnings; noise bursts ≥ 20% only from `biomesyncd` (3 samples,
     ~90%), `photolibraryd`, `corespotlightd`, `mds_stores`,
     `photoanalysisd`, `UserEventAgent` (1 each). Judge: CONFIRM 25,
     REFUSE 5, UNTESTED 1 (InverseGamma CDF 2048→4096, below the fork:
     no dispatch change). **Finding [DERIVED, K, 2026-12-16; OPEN,
     user]: `table_ab_bench` is not the capture's workload for half
     the distributions.** Parameters match, but inputs differ: the
     profiler draws from each distribution (Exponential exp(1), Poisson
     Poisson(3), LogNormal, Gamma, StudentT, ChiSquared, Weibull,
     Rayleigh, Pareto by inverse CDF, Binomial, NegBinomial, Geometric,
     Erlang; Gaussian a sorted linspace), the bench a uniform range.
     Input values change per-element cost (Exponential CDF VECTORIZED
     12 ns in the capture, 5.9 in the A/B), so the A/B cannot confirm
     or refuse those rows; it is the same parameter-dependence as #353,
     on inputs. The five REFUSE rows, read against the capture's own
     runs:
     - Gaussian LogPDF 100k→NEVER, A/B 200k: same inputs in effect
       (P/V agree within 0.05 at every size); the capture's runs read
       200k/200k/NEVER, the third broken by one 400k cell. 200k is
       supported by both.
     - Uniform LogPDF 200k→300k, A/B NEVER: same inputs; PARALLEL wins
       at 300k (0.60) and 400k (0.64), loses at 500k (0.85) in the A/B
       only (capture 0.36–0.56). 300k is supported; the A/B's NEVER is
       one noisy cell.
     - LogNormal CDF 4096→10k, A/B 12288: inputs differ (capture
       lognormal draws, A/B uniform 0.05–8); both say later than 4096.
     - Exponential CDF 25k→12288, A/B 25k: inputs differ, 2× cost
       difference; not decidable by this A/B.
     - **Cauchy PDF 75k→150k, A/B 75k: unexplained.** Same inputs
       (uniform ±10) and parameters, yet VECTORIZED costs 1.6 ns in the
       capture and 2.1 in the A/B, and the A/B's P/V is not monotonic
       (0.78 at 8192, 1.21 at 16384, 0.66 at 75k).
     Decided [user, 2026-12-17]: align the inputs and rerun K. Done
     (`8948922`): `tools/bench/profile_inputs.h` holds the
     profiler's 27 generators, moved unchanged (bit-identical at -O0;
     at -O2 only Weibull differs, in the last bits, from `pow`
     inlining); `strategy_profile` and `table_ab_bench` both call it,
     the bench per size with the profiler's seed and loop order. The
     judge now takes PARALLEL from the new binary only: forced PARALLEL
     sizes its helpers from the header's row cost, so it is not the same
     code in the two binaries.
     **Finding, blocking the rerun [DERIVED, K, 2026-12-17; OPEN, user]:
     on K, a kernel's cost depends on where the linker places the
     library's code** (`docs/bench-evidence/2026-12-17-kabylake-avx-sse-state/`,
     whose first diagnosis, the AVX upper-register state, is retracted:
     XINUSE read clean before every timed call, and a `vzeroupper` left a
     slow binary slow). Cauchy PDF VECTORIZED runs at 1.6 or 2.3–2.5 ns
     per element as a 16-byte shift in the link moves its loop; across 12
     distributions × 3 ops, 13 of 72 cases move more than 10% with the
     shift. Kaby Lake has the JCC erratum (no jump may cross or end on a
     32-byte boundary in the uop cache). `-mbranches-within-32B-boundaries`
     with `-falign-loops=64` held Cauchy at 1.64–1.73 at every offset and
     cut the 13 to 6. So the capture and the A/B each measured one
     placement, and a user's program gets another.
     - [user, 2026-12-17] Decided: the library guarantees consistent
       per-element cost within noise, built into the code, with no call
       a user must make. The decision named a `vzeroupper` at dispatch
       entry (Option A); that does not address this cause, and was not
       implemented.
     - [user, 2026-12-17] Adopted: `cmake/CodeLayout.cmake`
       (`LIBSTATS_STABLE_CODE_LAYOUT`, default ON) gives libstats' seven
       object libraries both options on x86-64; corvus and Highway are
       not built with them (below). Guard `test_code_layout` (label
       `timing`) links one probe at four offsets and fails above 8%: on
       K it failed 6 of 6 runs with the options off (Cauchy PDF 1.30×)
       and passed 6 of 6 with them on (largest 1.03×). With them, Cauchy
       PDF costs 3% more than its best unpadded placement and 21% less
       than its worst. `docs/BUILD_SYSTEM_GUIDE.md`, "Code layout".
     - Decided [user, 2026-12-17]: Z, K and I re-capture with the
       options, and the options' cost on I and Z is measured in the same
       sitting ("7b" above).
     - K's 7b sitting ran [2026-12-17/18, `67111fe`, screen locked]:
       capture `2026-12-18T01-15-57Z…67111fe` (3 × 62 min), clock check
       OK (run medians within 0.04%), candidate regenerated (11 kAvx2
       rows and most costs move; Cauchy PDF 150k→75k), A/B
       `build-ab/runs/2026-12-18T04-26-14Z_kAvx2…`: 32 changed rows, 25
       CONFIRM, 6 REFUSE (Gaussian LogPDF, Gaussian CDF, HalfNormal CDF,
       InverseGamma PDF, LogNormal CDF, Uniform LogPDF), 1 UNTESTED.
       Nothing committed.
     - [OPEN, finding, 2026-12-18] **K's clock switches state cell by
       cell.** The per-cell reference shows two states, 1.295 and 1.44
       ns a step (about 3.86 and 3.47 GHz). PARALLEL cells sit low
       (77%, expected: all-core turbo). Single-thread cells sit low 25 to
       35% of the time, independently from cell to cell and run to run
       (counts low in 0/1/2/3 of 3 runs match a 30% coin: 784/1040/376/68
       against 778/1000/429/61), with weak carry-over from the previous
       cell (27% → 30–40%). A cell in the low state times 5–6% slower
       (median). The run-level check cannot see it; about a fifth of the
       capture's single-thread cell medians come from the low state.
       Cause not known (another core waking to the 4-core turbo bin, or
       a power-limit cycle). Decision needed before Z and I re-capture
       and before K's result is accepted: whether the tools normalise
       each cell by its clock, retake low-state cells, or accept 5%
       noise under the 1.25 margin.
       Decided [user, 2026-12-18]: find the cause first. A finer look
       at the same data shows four discrete single-thread levels, not
       two: 3.9 GHz (about 70%), 3.7 (20%), 3.6 (8%) and 3.5 (3%);
       PARALLEL cells sit at 3.5/3.4. Steps of 100 MHz ending at the
       all-core level fit turbo bins set by the active-core count. The
       library's pool workers block on a condition variable and do not
       spin.
       [DERIVED, K, 2026-12-18] Cause found
       (`docs/bench-evidence/2026-12-18-k-turbo-bins/`): the turbo limit for the number of
       active cores, 3.9/3.7/3.6/3.5 GHz for 1/2/3/4 cores. Background
       daemons wake other cores about 1,000 times a second, in bursts
       (the low share per 100 ms runs from 1% to 99%). The state flickers
       below a millisecond, so correcting each cell by its reading cannot
       track it.
       Decided [user, 2026-12-18]: pin with spinners. Built, uncommitted:
       `ClockPin` (RAII) in `tools/bench/sustained_timing.h` holds every
       other physical core busy during single-threaded cells (default on
       x86-64, off elsewhere; `LIBSTATS_BENCH_PIN_SPINNERS`), parks the
       spinners for multi-threaded cells, and retakes a pinned cell when
       its latency or throughput reference is more than 1.5% off its
       pinned level (3 tries). A throughput reference (`tputStepNs`, four
       independent chains) is new: a busy SMT sibling slows it 1.4×, and
       the latency chain not at all. CSVs gain `TputStep_ns` /
       `tput_step_ns`. table_ab_bench pins AUTO cells that the binary's
       dispatcher keeps on one thread. check_run_clock.py reads the pin
       line and flags more than 1% of cells off the level.
       [DERIVED, K, 2026-12-18] Verified on 4 distributions × 28 sizes,
       spaced, pairs of runs: pinned cells hold 1.4404–1.4414 ns; the
       median run-to-run change of single-thread cells falls from 0.87%
       (unpinned) to 0.19–0.25%, and the number of cells that change by
       more than 5% falls from 152 to 75–81 of 672.
       [OPEN, finding, 2026-12-18] **The remaining tail is a second
       source, not the clock.** Per-call dumps (Cauchy PDF 512, Uniform
       PDF 200k, vectorized): in spaced timing, 15–20% of calls run
       1.3–3× slow, in episodes of up to 30–48 consecutive calls (about
       60–100 ms). Back to back, only 1–5% do. The same holds with 0, 1 or 3
       spinners, so the pin does not cause it. Slow calls go with an
       elevated throughput reference (40–60% of them, against 0–1% of
       fast calls), so something shares the measuring core; what, and
       why the 2 ms gap makes it common, is unknown. In 2–4 of 23
       cell-sized windows (125 calls) the median call is over 10% slow,
       which is the tail. The cell-median throughput check misses it
       (retakes 31 of 1,344 cells; tail unchanged). Candidate remedies,
       the user's call: retake a cell whose median/min ratio is high
       (fast cells have p75 1.07); a longer timed window; a statistic
       robust to a minority slow mode; or SMT off (Instruments on macOS,
       `smt/control` on Linux, BIOS on Z).
       Decided [user, 2026-12-18]: retake on median/min. Built,
       uncommitted: `ClockPin::time` also retakes a single-threaded cell
       whose median call exceeds 1.10× its fastest (3 tries, pin on or
       off; keeps the most regular on-level try), logs the irregular
       count, and check_run_clock.py flags more than 2% irregular.
       [DERIVED, K, 2026-12-18] Two pinned runs (`pinv3`): cells that
       change by more than 5% fall from 75 to 36 of 672; p99 from 50.7%
       to 10.4%, max from 100% to 35%. Parallel cells are unchanged
       (70 of 336). Each run took 8 min with 182–202 retakes.
       [OPEN, finding, 2026-12-18] **58–62 cells stay irregular, and
       they are a cell property, not episodes.** All are VECTORIZED (one
       SCALAR), sizes 64–32,768, mostly Gaussian and LogNormal; 44 are
       irregular in both runs with the same ratio (Gaussian PDF 1024:
       1.83 and 1.96, median 6.7 µs against min 3.7 µs). Their medians
       repeat, so only 1 of the 44 is in the tail. The 2% flag
       therefore fires on every run (8.6%, 9.2%) and the three tries
       spent on these cells buy nothing.
       [DERIVED, K, 2026-12-19] **Cause: two effects of the 2 ms gap,
       neither noise.** Per-call probe, pinned, FORCE_VECTORIZED,
       profiler inputs (`docs/bench-evidence/2026-12-19-k-spaced-cell-bimodality/`):
       (1) *AVX upper-lane power gating.* Gaussian PDF 1024 runs 2.6 µs
       back to back and with gaps up to 300 µs, 2.9 µs at 500 µs, and
       6.8 µs from 700 µs up (90% of calls slow); LogNormal PDF 512 and
       Cauchy LogPDF 1024 alike (3.5 → 8.9, 5.8 → 13.9 µs). The step
       between 500 and 700 µs matches Skylake-family's ~0.7 ms idle
       timeout for the upper 128 bits; 100 µs of 256-bit FMA work just
       before each call brings the median to 3.0–3.4 µs, touching the
       data does not. (2) *Branch-predictor memorisation.* Uniform CDF's
       vectorized path ends in a branchy clamp pass (`src/uniform.cpp`,
       `getCumulativeProbabilityBatchUnsafeImpl`), and its inputs are
       random on [−0.5, 1.5]. Back to back, the predictor partly learns
       the one fixed input (median 8.0 µs, min 5.4); after a 2 ms gap it
       has forgotten it (median 22.9 µs, about one mispredict per
       element). The same values sorted: 5.3 µs back to back, 6.0 µs
       spaced; AVX warm-up does nothing. So a cell's minimum is the warm
       or memorised state and its median the cold one: median/min
       measures the effect, not noise, and cannot serve as a noise test
       for these cells. Open, the user's call: which state the dispatch
       tables model (cold AVX after an idle gap, or warm); inputs that
       defeat memorisation (fresh or rotated buffers per call), which
       also affects back-to-back cells and SCALAR; whether to make the
       Uniform clamp pass branch-free (a library change); and what
       replaces the irregular flag.
       Decided [user, 2026-12-19]: (1) spaced cells measure a warm
       vector unit: the last ~100 µs of each gap runs 256-bit work on the
       calling thread (untimed). The power-up is not the library's to
       charge (the caller's next 256-bit code pays it whatever dispatch
       picks), real serial work usually holds the lanes up, the cold
       state is unstable, and it is Skylake-family specific. Known bias:
       PARALLEL workers still wake with cold lanes. (2) Fresh inputs
       each gap, from the same generator, up to a size limit (larger
       batches exceed what the predictor can learn); the A/B bench the
       same. (3) The Uniform clamp pass is not fixed before the capture;
       an issue to audit branchy fix-up passes across batch kernels.
       (4) The irregular count is reported, not flagged, until a pinned
       pair with (1) and (2) shows what threshold, if any, fits.
       Built, uncommitted (`spaced-v2`): `timeCellSpaced` takes a
       `between` hook and ends each gap with `vectorWarm`
       (`LIBSTATS_BENCH_VECTOR_WARM_US`, default 100; AVX hosts only);
       both tools redraw inputs up to `LIBSTATS_BENCH_REFILL_MAX` (16,384)
       from a second seed stream; `check_run_clock.py` flags irregular
       cells only with `--irregular-max`.
       [DERIVED, K, 2026-12-19] Pinned pair (`pinv4`). Gaussian,
       LogNormal and Cauchy: irregular cells fall from 46, 39 and 11
       (v1 pair) to 7, 7 and 5; their single-thread tail over 5% is
       unchanged (5, 13, 5 of 168). Uniform is not judged: run 1 began
       on a disturbed machine (gate passed at 1-min load 1.70, 5-min
       3.27), its VECTORIZED cells to 7,168 ran up to 2.5× slow while
       both references stayed within the 1.5% pin tolerance, because
       run 1's pinned levels were measured in the same disturbance
       (throughput level 0.3911 against run 2's 0.3865, +1.2%; latency
       +0.15%). Run 2 alone: 15 irregular (2.2%), 12 of them at 64–128
       elements (calls of 0.15–2 µs). PARALLEL's tail (99 against 70 of
       336) falls mostly in Uniform and Gaussian, run 1's first minutes.
       [OPEN, 2026-12-19] A run whose pinned levels are measured on a
       disturbed machine passes every check. Proposed: check_run_clock
       compares the throughput level across a bundle's runs with a
       0.5% tolerance (K's clean runs agree to 0.1%), then a clean pair.
       Decided [user, 2026-12-19]: add the check and rerun. Built,
       uncommitted: `--tput-tol` (0.005) against the bundle's lowest
       throughput level; it flags `pinv4` run 1 (+1.20%) and passes
       `pinv3` (+0.00%) and `pinv2` (+0.06%).
       [DERIVED, K, 2026-12-19] Pinned pair `pinv5`, gated on 1- and
       5-minute load below 2.0: levels agree (latency 0.0%, throughput
       +0.06%). Irregular cells 25 and 28 (3.7%, 4.2%; v1: 58, 62), all
       VECTORIZED or SCALAR calls at 64–3,072 elements; with an
       absolute floor (median − min over 0.2 µs as well as over 10%)
       9 and 19 (v1: 52, 58). The single-thread tail over 5% is 56 (v1:
       36), but a disturbance of about a minute in run 2 (LogNormal
       256–3,072; throughput reference 0.48–0.53 against 0.387) gives
       about 20 of LogNormal's 22, and 7 cells per run stayed off the
       level after 3 tries (1.0%, at the limit). The machine was not
       quiet: the 15-minute load held 2.3–3.9 all morning with no
       process visibly busy. Three back-to-back tries cannot outlast a
       disturbance of a minute.
       Decided [user, 2026-12-19]: add both and rerun. (a) An
       off-level try waits, spinners held, until three polls in a row
       (0.5 s apart, each the median of 5 samples, at most 60 s) find
       both references on level; the log's pin line counts waits,
       seconds and timeouts. (b) A cell is irregular only when its
       median exceeds its fastest call by 10% and by 0.2 µs (the floor
       is an unverified assumption: below it the spread is clock-read
       overhead and cache state, not an episode). Built; pinned pair
       pinv6 running.
       [DERIVED, K, 2026-12-19] Smoke: an 8 s 8-thread load mid-run
       cost one wait of 8.5 s and left no cell off level. A
       table_ab_bench Uniform run started at load 2.8 ran 131 of 168
       non-parallel cells 1.15–5.5× slow (median 1.89×, up to 500k
       elements) while its references stayed on level (1 cell off):
       123 of 148 pinned cells irregular, 44 waits, 159 s. Rerun quiet,
       the same binary matched the old one (median ratio 0.96, 0 of 168
       beyond 1.15×; 0 irregular, 4 waits, 6.5 s). So the disturbance
       slows vector and memory work without moving the scalar
       references, and only the irregular count detects it.
       [DERIVED, K, 2026-12-19] pinv6 (pinned pair, waits and floor;
       both starts at 1-min load 0.85, 15-min 2.6–2.75). Irregular 9
       and 5 (1.3%, 0.7%; pinv5 25 and 28, pinv3 58 and 62). Waits 29
       (57 s) and 10 (45 s), none timed out, about a minute on an
       8-minute run. Single-thread cells changing over 5%: 34 (p99
       11.2%, max 27%), against pinv5's 56 (30.5%, 79%) and pinv3's 36
       (10.4%, 35%). Those 34 cells have both references on level and
       are mostly VECTORIZED calls under 4 µs (Gaussian 10): no
       reference explains them. check_run_clock flags run 1: 7 cells
       off level (1.04%, limit 1%), all VECTORIZED LogNormal and Cauchy
       at 400k–500k with the throughput reference +3.3–3.8% and the
       latency reference on level, yet timed within 2% of run 2: the
       reference was disturbed, the cells were not. Throughput levels
       agree (+0.06%). PARALLEL: 95 of 336 cells over 5%, still open.
       Decided [user, 2026-12-19]: adopt spaced-v2 with the pin, the
       level wait and the 0.2 µs floor as K's capture method. Next: redo
       K's capture and A/B with it (the 2026-12-18 overnight bundle, its
       candidate and A/B run stay uncommitted and are superseded), then
       Z and I per runbook 7b.
       [DERIVED, K, 2026-12-19] Which sittings spaced-v2 voids. Every
       bundle and A/B timed before `6b5829a` used spaced-v1: fixed
       inputs (the branch predictor memorises them: Uniform CDF 1024 on
       K read 3.6 µs against 6.3 with fresh inputs), no vector warm-up,
       and no clock pin. Fresh inputs apply on every ISA, so:
       (1) I: redo the bundle (`13220b8`, captured at `ee154c8`) and its
       A/B (`fe8922d`; the
       three REFUSE decisions of `99c19a7` fall with it). The layout
       check and the options' cost stand (layout, not timing method),
       and so does the floor spot-check (`batch_gap_bench`, its own
       timing).
       (2) Z: capture and A/B as runbook 7b already requires; the
       AVX2-capped `confirm=` bundle too, if it is to stay in kAvx2's
       report.
       (3) M: redo the bundle and its A/B (`362e09c`, decisions
       `aed19ab`). The layout check (1.008×) stands. M gets fresh
       inputs only: no AVX warm-up (not x86) and no pin (default 0
       off x86-64).
       (4) K: capture and A/B here.
       Check each sitting's logs for "Timing method: spaced-v2" and a
       "clock pin (end)" line with "waits for the level", and run
       `check_run_clock.py --bundle` on the bundle. The pin, the AVX
       warm-up and the level wait are verified on K only: on Z (Zen 4,
       5 spinners by default; the pin stands down there) and I (Ivy Bridge, AVX1) a flag or an
       irregular share well above K's 0.7–1.3% is a finding to report
       before the A/B. table_ab_run.sh's clock check
       (`clock_check.txt`) reads the pin lines too.
       Decided [user, 2026-12-19]: M's sitting runs now, in parallel
       with K's; I and Z wait for K's sitting to finish clean (a K
       finding may change the pin, warm-up or level-wait code they run).
       [DERIVED, K, 2026-12-19] K's spaced-v2 sitting ran clean at
       `7a37440` (14:01–20:10). Bundle
       `2026-12-19T19-01-46Z_..._sha-7a37440`: clock check OK; per run
       19–33 cells off level (0.4–0.7%), 35–46 irregular (0.8–1.0%),
       throughput levels within 0.19%. It is kAvx2's `new=` and the
       candidate is rebuilt (both in the tree, uncommitted). A/B
       (`build-ab/runs/2026-12-19T22-49-52Z_kAvx2_..._sha-7a37440`):
       clock OK, 0.2–0.5% off level, 2.1–2.7% irregular, 52–67 waits
       per pass (98–151 s), none timed out. Judge: CONFIRM 21, REFUSE
       3, UNTESTED 1 (InverseGamma CDF 2048→4096, below the fork), no
       DISPATCH flag. REFUSE rows (P/V = forced PARALLEL over
       VECTORIZED, the new build's two files; the margin is 0.80):
       - InverseGamma PDF 25000→400000, A/B NEVER (17/18). PASS->GAMMA:
         dispatch follows Gamma PDF's row, so the value sets nothing.
         0.80/0.80 at 200000, 0.75/0.79 at 400000, 0.77/0.84 at 500000.
       - InverseGamma LogPDF 25000→400000, A/B 150000 (15/18).
         PASS->GAMMA. 0.78/0.81 at 150000, 0.80/0.76 at 200000, both
         files pass from 250000 (0.69–0.77).
       - Uniform LogPDF 200000→NEVER, A/B 400000 (8/10). 0.68/0.93 at
         300000, 0.58/0.57 at 400000, 0.56/0.59 at 500000: PARALLEL
         saves about 40% at 400000 and 500000, which NEVER gives up.
       **K's REFUSE rows are decided [user, 2026-12-19]: all three take
       the A/B crossover**: InverseGamma PDF **NEVER**, InverseGamma
       LogPDF **150000**, Uniform LogPDF **400000**. Applied at the final
       derivation, as I's and M's are. The run is copied to
       `docs/bench-evidence/2026-12-16-step7-table-ab/K/`, replacing the
       2026-12-16 run (spaced-v1, before the layout options).
       [OPEN, 2026-12-19] Whether the irregular count should gate a run
       (check_run_clock --irregular-max): clean runs now sit at 0.7–1.3%,
       and the disturbed smoke run read 83%.
     - [DERIVED, K, 2026-12-17] The six residuals are not layout. With
       the options, the four padded binaries place every library symbol
       at the same address (pads 16–48 have byte-identical code), yet
       differ by 10–12%: whole runs shift together, compute-bound CDFs
       included. Two environmental causes, measured with a reference
       loop around each call (`layout/probe3*`): the core clock (3.49–3.89
       GHz; Beta CDF holds 2,610–2,670 cycles per element while its ns
       move), and a second thread on the same core (all 8 logical CPUs
       busy: 1.18× Beta CDF, 1.37× Uniform PDF, 1.87× Cauchy PDF). One
       round slowed Cauchy and Uniform in cycles with the clock normal;
       it fits a sibling thread doing vector work but is not proven,
       since macOS cannot pin threads. Neither is in the library's
       control; both bear on how captures and A/Bs are taken.
     - [DERIVED, K, 2026-12-17] corvus is not placement-sensitive on
       the paths tested: Beta, StudentT, Poisson and Gamma CDF, in cycles
       per element, move at most 0.6% across the four offsets with
       neither library padded, and with only corvus padded. Cauchy PDF,
       the control (a libstats kernel), moves 1.30× whenever libstats is
       unpadded and 1.004× when it is padded (`layout/probe4*`). With the
       options, StudentT CDF takes 1.6% more cycles; Beta, Poisson and
       Gamma move under 0.5%. No corvus change or pin bump follows from
       this; corvus's cheap span kernels were not tested on their own
       (OldCrow/corvus#127, low priority).
     **Time per sitting [DERIVED from the bench on K: 102 s per case per
     run, spaced, all three ops; heavier rows and slower machines more]**:
     cases × 102 s × 4 runs, plus about 15 min of gates and warm-ups. Z
     15 cases ≈ 1 h 55 min; K 17 ≈ 2 h 10 min; M 20 ≈ 2 h 30 min; I 21 ≈
     2 h 40 min, nearer 3 h 10 min at I's 1.2× capture time.
   - `scripts/derive_row_costs.py kAvx512=<bundle> ...` replaces the
     four `RowCostTable` definitions and the `PROVISIONAL` note at
     `dispatch_thresholds.h` ~874. SSE2 and no-SIMD keep taking
     `kAvx`'s. **Spaced costs run higher than the back-to-back ones they
     replace [DERIVED, Z, 2026-12-13, unquiet, indicative;
     `docs/bench-evidence/2026-12-13-zen4-spaced-cost-ab/`]**: one build
     measured both ways reads, over 10,000–100,000, 1.78–1.95× for
     Uniform PDF and LogPDF, 1.07–1.19× for LogNormal and Uniform CDF,
     1.02× for Poisson CDF (Poisson PDF 1.53, noisy). Back to back is
     unchanged since 2026-11-24 (Uniform PDF 0.136 against 0.135), so the
     library did not move; the rise is what a call costs after 2 ms of
     other work, largest for the cheapest rows, as the prototype's
     `batch_gap_bench` showed (1.00–1.11 at 2 ms for heavier rows). A
     higher cost wakes more helpers for the same N; the K and I floor
     spot-check reads whether that holds. The 7a smoke's 0.359 was
     unquiet as well.
     **Read against the four spaced bundles [DERIVED, K, 2026-12-16;
     `derive_row_costs.py` at 10,000–100,000, printed, not applied]:**
     against the header's costs, the median ratio is kAvx512 1.01 (Uniform
     PDF 1.56, LogPDF 1.71, as Z's A/B), but kAvx2 0.91, kAvx 0.88 and
     kNeon 0.93, with almost no row above 1.10 (LogNormal 0.87–0.94 on K
     and I). Not like with like: K's, I's and M's header costs come from
     bundles before #320 (`255e1fe`, `cfbb992`), Z's from one after it
     (`164cbce`), so the profiler change and the gap are confounded off
     Z. On K and I a lower cost wakes fewer helpers for the same N, the
     opposite of the direction the spot-check was written to test.
     **The cost statistic is fragile on stepped rows**: six kAvx512 rows
     (Bernoulli CDF 4.0× from 10k to 100k; Cauchy, Exponential, Laplace
     and Rayleigh CDF 2.3–2.7×; Bernoulli LogPDF) and two kNeon rows
     (Uniform CDF 3.3×, Beta LogPDF) step inside the window, and the
     median lands on the step. Z's Cauchy CDF reads 4.55 → 9.03 and
     Laplace CDF 3.13 → 5.34 with both ends unchanged (Cauchy 4.5 ns at
     10k and 12.8–13.1 ns at 100k in both bundles): the step moved from
     25k–32k back to back to 12k–16k spaced, cause not known. kNeon
     Uniform CDF 4.47 → 3.44 is the same effect. **It does not matter
     for the floor [DERIVED, K, 2026-12-16]**: at each stepped row's
     proposed threshold, the helpers the median gives and those a median
     over [threshold, helper saturation] gives differ by under one on
     seven rows and by 0.9 on Z's Bernoulli CDF (1.8 against 2.7). The
     confounding invalidates no measurement: all five December bundles
     share code, profiler, gap and gates. **Decided [user, 2026-12-16]:
     keep the median.**
   - One commit on dev, once every machine's A/B is in and the REFUSE
     rows are decided: the header (the candidate's rows as the A/B
     settled them, its costs, and the stale PROVISIONAL notes above the
     kNeon and kAvx2 tables rewritten), any script change and the A/B
     evidence; then the CI run by `workflow_dispatch`, green, and
     `derive_threshold_rows.py --legacy --margin 1` must still reproduce
     the pre-v3.0.0 tables (the self-test).
   *Done*: four spaced bundles (Z's, K's and I's, and Z's AVX2-capped
   one, at or after `7417bc2`; M's of 2026-12-16) committed; the
   header carries the derived rows and measured costs, with no
   `PROVISIONAL` row cost; L1 on four machines and L2 on three recorded
   here; the spot-check result stated for the release documents. Then
   step 8 and "After the legs" step 4 (the measurement audit) and step 5
   (release docs).
8. #52, #291, #323 and #333 close with the release.

### Best-practice review of the pool — gaps and when [I, 2026-12-09; scheduling user, 2026-12-09]

The prototype (`8f459a0`) read against a general list of thread-pool
practices for C++20 across operating systems and ISAs [user's list]. Read
only: nothing built or run. No choice made so far is shown to be a bad
one; the practices declined (work stealing, a worker spin, QoS, a count of
performance cores only) were each declined on fleet measurements. Five
gaps, none of which interrupts E4. Two rules place them: a library change
before K, M and I run E4 saves them a rerun, and a change to the PARALLEL
hot path lands before step 7's capture.

1. **The wake wakes every idle worker** [DERIVED]: `submitBatch` calls
   `notify_all` for two or more helpers (`src/thread_pool.cpp`, "One wake
   for the batch"). The practice is to wake as many workers as there is
   work. **When: now; it is E4** ("Traced on Z" under the E4 runbook, and
   the open decision there). A candidate that entry does not name
   [OPEN, unmeasured]: a chained wake, where the caller wakes one helper
   and each helper wakes the next before it starts work, so the caller
   pays for one wake at any helper count. [Measured and ruled out on Z,
   2026-12-09; the wake is now a `notify_one` per copy up to 4 copies
   and one `notify_all` above, 2026-12-10, "E4 change" under the E4
   runbook.]
2. **A failed allocation in `submitBatch` can leave helpers with a dead
   context** [DERIVED from the code; reproduced and fixed on Z,
   2026-12-10, see "E4 change" under the E4 runbook]: the push loop can
   throw `bad_alloc` after queueing some copies, against its "all or
   nothing" comment; `runSliceJob` unwinds, and the queued helpers later
   call the kernel through the caller's dangling context. Out of memory
   only. Fix: on a throw, set the job's `next` to `count`, then rethrow.
   **When: in the change that fixes the wake**, which touches both
   functions and which Z reruns for anyway.
3. **Floating-point control state** [DERIVED from the code; OPEN, user
   decides at step 5's gates]: nothing reads or sets MXCSR or FPCR. The
   caller now runs pieces of its own batch, so a caller with a
   non-default rounding mode or flush-to-zero computes its pieces under
   one state and the workers theirs under another; which thread claims
   which piece is a race, so for that caller the result can differ run to
   run and PARALLEL need not equal VECTORIZED. Callers in the default
   state are unaffected. How each operating system sets a new thread's
   state is from memory, not checked. **Decided [user, 2026-12-12; gate
   (6)], as recommended [I]: v3.0.0 states
   "default floating-point environment" as a batch contract in the
   release documents; passing the caller's state to the helpers is a
   v3.1.x candidate** (code per MXCSR, FPCR and MSVC, a test per tier,
   and it sits on every helper's start, so it would precede a capture).
4. **Shutdown and unloading** [DERIVED from the code; untested]: the
   global pool is a function-local static whose destructor joins its
   threads, there is no public shutdown, and the build has a shared
   target. On Windows a host that unloads `stats.dll` with `FreeLibrary`
   runs that join under the loader lock. **When: one test on Z before
   the merge** [user, 2026-12-12; gate (6)] (load the DLL, run a PARALLEL batch, `FreeLibrary`, with a
   timeout). If it hangs, a public shutdown goes in v3.0.0, the breaking
   release; if not, the result is stated and nothing changes.
   **Run on Z [DERIVED, Z, 2026-12-12; prototype `41afeb6`, the test
   `tests/test_pool_unload_windows.cpp` and
   `tests/pool_unload_plugin.cpp`, four ctest cases]: no hang, and
   nothing changes.** A host loads a plugin DLL, the plugin runs a
   FORCE_PARALLEL Gaussian PDF batch of 200,000 (equal to FORCE_SCALAR),
   the host calls `FreeLibrary` on a second thread with a 20 s timeout,
   three cycles per process; the plugin linked to `stats.dll` and to the
   static library, each with a no-batch control. Release, clang-cl and
   cl.exe, 20/20 repeats each. `FreeLibrary` returns in 0.15–0.6 ms
   every time. **The pool's destructor never runs at `FreeLibrary`**: a
   thread started by `std::thread` (`_beginthreadex`) holds a reference
   on the module of its thread procedure, so once a batch has started
   the pool, the module that holds it stays mapped (`stats.dll` when
   linked shared, the plugin itself when linked static) with its 12
   workers, until the process exits; the loader-lock join cannot
   happen. Without a batch both DLLs unload. A reload reuses the same
   pool (16 threads in the process before and after every cycle) and
   its batches stay correct; the process exits cleanly. What the release
   documents state: on Windows, after the first PARALLEL batch the
   library cannot be unloaded and its worker threads live until the
   process exits; unloading and reloading a host plugin is safe. Not
   checked: Linux and macOS `dlclose`, where a thread holds no such
   reference [from memory, not checked], so the static's destructor may
   run at unload there.
5. **Thread count under an affinity mask or a container quota**
   [DERIVED from the code]: `computeOptimalThreadCount` is
   `std::thread::hardware_concurrency()`, so a process limited to 2 CPUs
   on a 64-CPU host starts 64 threads and a large batch wakes 63
   helpers. No fleet machine is limited, so E4 and the capture are not
   affected; nor has any machine above 12 threads been measured (the
   wake, contention on the claim counter). **Recommended [I], in three
   parts; (a) decided [user, 2026-12-12; gate (6)]**: (a) v3.0.0 keeps `LIBSTATS_THREAD_COUNT` as a documented
   interface, which closes that open point under "Order of work", step
   3; (b) the Linux affinity mask is read in a change of its own after
   the merge, with a guard run under `taskset` on I; (c) container
   quotas are v3.1.x, since no fleet machine can validate them.

**Smaller items.**
- **Done with the work-stealing removal** [#347, `8a20daf`]:
  `thread_pool.h` lost the unused `tasksAvailable_` and `allTasksComplete_`,
  its class comment describes the pool as it is, and workers are named
  `libstats-wN` (Windows, Linux, macOS). The #333 idle-wake guards now
  guard the global `ThreadPool`.
- v3.1.x, with one line in v3.0.0's documentation that they must not be
  nested inside pool tasks: `parallelFor`, `parallelReduce` and
  `parallelStatOperation` block on futures. No library code calls them;
  they are public. Also `gaussian.cpp`'s fit, which calls
  `arch::safe_for_each`, a second executor beside the pool.
- Not scheduled: `SliceJob`'s `next`, `done` and read-only fields share a
  cache line. E3 found no contention at 12 threads; revisit only if a
  machine with many more threads shows it.
- The worker loop writes a raw task's exception to `std::cerr`. No batch
  reaches it (the job catches its own); noted, no change proposed.

### Prototype sitting — runbook [user, 2026-11-28; the legs run concurrently]

What each machine runs on `proto/v3.0.0-pool-wake` for step 4 above. The
four sittings are independent: none needs another's result, and each
commits only its own evidence directory.

**What it decides.** The thread count per platform (4 or 8 on K and I,
6 or 12 on Z, 4 or 8 on M), and the size of the spaced crossovers that
the conservative thresholds are set from (crossover at a 2 ms busy gap,
PARALLEL chosen only where it is at least 1.25× faster than VECTORIZED).

**Setup, every machine.**
1. A worktree of the prototype with its own Release build directory; do
   not reuse a dev build:
   `git fetch origin && git worktree add <dir> proto/v3.0.0-pool-wake`
   (a local branch tracking it, so the evidence can be pushed), then
   `cmake --preset release -G Ninja` (Z: clang-cl as for L1) and build.
   The prototype's library is at `71f527a` code (the even-range split of
   `a85ee31`, which Z's and K's split sittings ran); it predates dev's
   corvus v1.2.1 pin and the `one_value` wrappers, which do not touch
   threading. Do not merge dev into it.
2. L1 on that build: 0 warnings, the correctness suite **137/137** (135,
   the two guards' binary, and `test_thread_pool_count_override`),
   `system_inspector --quick` showing the machine's own tier.
3. Clock policy into the evidence ("Rules on every machine"): Linux the
   `cpufreq` driver and governor and `intel_pstate/status`; macOS
   `pmset -g`; Windows `powercfg /getactivescheme`.

**A. The guards, unfixed and fixed** (I and K; Z did Windows).
- Fixed: `ctest --test-dir <proto build> -R test_pool_idle_wake_guards
  --output-on-failure`, five times. Expect pass every time.
- Unfixed: a scratch worktree of `origin/dev/v3.0.0-corvus-adoption`
  (no pool change), with the guard added and nothing else:
  `git show origin/proto/v3.0.0-pool-wake:tests/test_pool_idle_wake_guards.cpp
  > tests/test_pool_idle_wake_guards.cpp`, and in `tests/CMakeLists.txt`
  after the `test_work_stealing_pool` line:
  `create_libstats_gtest(test_pool_idle_wake_guards test_pool_idle_wake_guards.cpp)`.
  Release build, run the binary five times. **Expect**
  `IdleProcessBurnsNoCpu` to fail both its checks; `SubmitWakesAWorker`
  may pass (the latency bound targets the Windows tick). A guard that
  passes unfixed on the platform it targets is a stop-and-report. Remove
  the scratch worktree afterwards; nothing from it is committed.

**B. ThreadSanitizer on macOS** (K only; Linux is CI's, step 3). A
separate build directory of the prototype, `-DCMAKE_BUILD_TYPE=RelWithDebInfo
-DCMAKE_CXX_FLAGS=-fsanitize=thread -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=thread
-DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=thread`, then `ctest -R
"test_concurrency_stress|test_work_stealing_pool|test_thread_pool|test_pool_idle_wake_guards"`.
Report pass counts and every `WARNING: ThreadSanitizer` with its stack.
Not a timing run; do it before the quiet part, not during it.

**C. The quiet measurement**, last in the sitting, under the leg rules
(quiet gate, screen locked, nothing else running; Z: throttling opt-out,
direct launch, display held on and no Kernel-Power 506/507 in the run). The bench is the prototype's
`tools/bench/batch_gap_bench.cpp`, built with the library's own flags
against the prototype's `libstats.a` (`tools/bench/README.md`). Set
`LIBSTATS_THREAD_COUNT` in the environment before each process starts
(it is read once). Each line below is one process; run the list twice
(rounds 1 and 2), the order within a round as written.

    D=Poisson,LogNormal,GammaCDF
    S=4096,10000,12500,15000,20000,25000,50000,100000,200000
    G=0,2000,20000
    LIBSTATS_THREAD_COUNT=<low>  batch_gap_bench --dist $D --sizes $S --gaps $G > r<k>_gap_t<low>.csv
    LIBSTATS_THREAD_COUNT=<high> batch_gap_bench --dist $D --sizes $S --gaps $G > r<k>_gap_t<high>.csv

The three rows are a cheap kernel (Poisson PDF, about 1–9 ns per
element), a middle one (LogNormal PDF) and a costly one (Gamma CDF,
about 300 ns). About 8 minutes a process on K; four processes.

| Machine | `<low>` / `<high>` | Differences |
|---|---|---|
| **K** (AVX2, macOS, 4C/8T) | 4 / 8 | A, B and C. Run first. |
| **I** (AVX, Linux, 4C/8T) | 4 / 8 | A and C. C twice: under `schedutil`, then under `performance` (the user switches the governor and restores `schedutil`); name the files `r<k>_gap_t<n>_<governor>.csv`. Quiet gate as I's: load below 0.30. |
| **M** (NEON, macOS, 4P+4E) | 4 / 8 | C only. Record which cores the workers ran on if `powermetrics` is available [user approves]; otherwise say it was not recorded. |
| **Z** (AVX-512, Windows, 6C/12T) | 6 / 12 | C only, with `S=10000,12500,15000,20000,25000` (Z's 2026-11-27 run has the rest). |

**D. The trace** [user, 2026-11-29] (I, M and Z; K's is
`docs/bench-evidence/2026-11-29-kabylake-pool-split/trace/`). After C,
under the same quiet rules; about 10 minutes a round on K. It records which
worker ran each range and when, to show per machine (1) whether a range is
left waiting for a CPU when the pool has a thread per logical CPU, and (2)
how late workers start after a gap: the inputs to step 5's range count and
minimum work per range. Build `tools/bench/pool_trace.cpp` as
`batch_gap_bench`, against the same `libstats.a`. Linux and macOS:
`PROBE=<binary> LIB=<build>/libstats.a OUT=<evidence dir>/trace T_LOW=<low>
T_HIGH=<high> MAX_LOAD=<gate> tools/bench/pool_trace_run.sh`, launched
detached. `<high>` is the logical CPU count (8 on I and M, 12 on Z), so
the matrix is Gamma CDF at 20,000 and 15,000 on `<high>` threads at nine
gaps from 0 to 20 ms, Gamma CDF 20,000 on `<low>` and `<high>`−1 threads
at 0, 2 and 20 ms, and LogNormal PDF 10,000 on every count from `<low>`
to `<high>` at 0, 2 and 20 ms; two rounds. Z: the same matrix through
`scripts/windows_quiet_run.ps1`. I: under `schedutil` only. M: P and E
cores are not told apart by the probe; say so. Report in
`<evidence dir>/trace/README.md`, the layout of K's: per cell the median
ns per element, workers used, most pieces on one worker and the last start
and end, and whether the `<high>` cells read two values.

**Report.** Evidence under `docs/bench-evidence/<date>-<machine>-pool-proto/`
on the prototype branch: the CSVs, the run log with the gate reading at
each start, the clock policy, `system_inspector --quick`, the scripts as
`.txt`, and a README with, per row, thread count and gap, PARALLEL as a
fraction of VECTORIZED at each size (mean of the two rounds; the layout
of Z's `2026-11-27-zen4-pool-proto/README.md`), and the smallest size
from which PARALLEL is at least 1.25× faster at every larger size.
`git pull --rebase` before pushing to the prototype branch. Then the
machine's status line on this branch gets one entry: done, head, the
evidence path and the two findings (better thread count by size; the
1.25× crossover at 2 ms per row).

**K, done 2026-11-28** at `0b14ac9` (evidence on the prototype branch,
`docs/bench-evidence/2026-11-28-kabylake-pool-proto/`, `c849147`).
L1: 0 warnings, 137/137. A: the idle guard fails unfixed 5/5 (3.0 s of
CPU in 2 s idle) and passes fixed 5/5 (0.04–0.10 ms); the latency guard
passes both ways, as expected off Windows. B: ThreadSanitizer, 5/5
pass, no report. C, quiet: the 1.25× crossover at a 2 ms gap is
Poisson PDF 12,500 (4 threads) and 10,000 (8), LogNormal PDF 50,000,
Gamma CDF at or below 4,096 (back to back: 4,096, 10,000, 4,096); 20 ms
reads as 2 ms. 8 threads beat 4 from 50,000 up on every row and gap
(0.61–0.94 of the time) and are level or slower on LogNormal between
10,000 and 25,000. No stop condition met.

**Z, done 2026-11-28** at `0b14ac9` (evidence on the prototype branch,
`docs/bench-evidence/2026-11-28-zen4-pool-proto/`, `a0207c0`). L1: 0
warnings, 137/137, AVX-512. C only, quiet, display held on, no Modern
Standby event in the run; all runbook sizes rather than 10,000–25,000
alone, because the 2026-11-27 run has no LogNormal row. The 1.25×
crossover at a 2 ms gap is Poisson PDF and Gamma CDF 10,000 (6 and 12
threads), LogNormal PDF 50,000 (6) and 25,000 (12); at 20 ms LogNormal
moves to 100,000 (6) and 50,000 (12). 6 threads beat 12 at 10,000 back
to back (1.15–1.39×); 12 beat 6 from 25,000 up on Poisson PDF and Gamma
CDF (1.19–1.77×); LogNormal back to back is level or better on 6 up to
100,000. At 15,000, 12 threads are level with 6 on every row (not
traced). No stop condition met.

**I, done 2026-11-29** at `06bc3f1` (evidence on the prototype branch,
`docs/bench-evidence/2026-11-29-ivybridge-pool-proto/`, `927e98d`). L1:
0 warnings, 137/137, AVX. A: the idle guard fails unfixed 5/5 (4.7–5.2 s
of CPU in 2 s idle) and passes fixed 5/5; the latency guard passes both
ways. C, quiet, under `schedutil` and under `performance`; D under
`schedutil`. **A stop condition is met under `schedutil` on 4 threads**:
LogNormal PDF at 25,000 is 1.26× (2 ms) and 1.29× (20 ms) slower under
PARALLEL (8 threads 1.19 and 1.16; `performance` 0.54). The 1.25×
crossover at a 2 ms gap under `schedutil` is Poisson PDF 200,000 (4
threads) and 25,000 (8), LogNormal PDF above 200,000 (4) and 100,000
(8), Gamma CDF 10,000 (4) and 4,096 (8); under `performance` 4,096,
12,500 and 4,096 at either count. After a gap 8 threads beat 4 on every
row from 10,000 up. The trace: the eighth worker starts 0.2–0.7 ms late
in every spaced Gamma CDF call, and 7 threads are slower than 8 at
every gap. Detail in I's status line.

**M, done 2026-11-29** at `06bc3f1` (code `71f527a`; evidence on the
prototype branch, `docs/bench-evidence/2026-11-29-m1-pool-proto/`,
`1c706a2`). L1: 0 warnings, 137/137, NEON. C and D only, quiet, nineteen
user processes suspended around each item, ambient 3.8–7.7% at every start;
`powermetrics` cluster residency recorded per process (the probe cannot tell
P from E). C: the 1.25× crossover at a 2 ms gap is Poisson PDF 12,500 (4 and
8 threads), LogNormal PDF 50,000, Gamma CDF at or below 4,096, as on K;
20 ms costs more than 2 ms (Poisson 15,000 and 20,000). 8 threads beat 4 by
1.2× on Gamma CDF everywhere, on Poisson from 50,000 back to back and after
2 ms, and lose after 20 ms below 50,000 on every row. D: no stranded range
and no two-valued cell; the 8-thread Gamma CDF call is paced by the four
efficiency-core ranges (1.65× the P-core range time), the P cores idle for
its last 40%; LogNormal 10,000 after a gap costs more with each added
thread. Round-1 transients re-checked clean, the LogNormal 15,000 reading
traced to a plateau from 12,500. No stop condition met.

**Stop and report** on: a guard that passes unfixed where it should fail,
or fails fixed; any ThreadSanitizer report; a correctness failure on the
prototype; PARALLEL more than 1.25× slower than VECTORIZED at 25,000 or
above.

### Step 5, E1 sitting — runbook [I, M, Z; written 2026-12-01 from K's two runs]

What I, M and Z run on `proto/v3.0.0-pool-wake` for step 5's E1. The three
sittings are independent; each commits only its own evidence directory. K's
records, whose layout to follow: `docs/bench-evidence/2026-12-01-kabylake-e1-sched/`
and `.../2026-12-01-kabylake-e1-followup/`.

**What it decides** [user, after all three]: guided or fixed pieces, whether
the caller takes part, and whether a thread per logical CPU holds under B. K's
candidate is `guidedNC`; the question per machine is whether its scheduler
starts woken workers late while the caller keeps its CPU (K: 40–63 µs against
11–15 µs when the caller blocks).

**Setup.**
1. Update the prototype worktree from step 4's sitting: `git fetch origin &&
   git pull --rebase` to `39a964f` or later. The library is unchanged since
   `06bc3f1` (I and M need no rebuild); Z's build was already at the even
   split (`a85ee31`, rebuilt 2026-11-28; `ninja` had no work on
   2026-12-01), and its correctness suite was rerun (137/137).
2. Build `tools/bench/sched_probe.cpp` as `batch_gap_bench` (`tools/bench/README.md`),
   against the same `libstats.a` and the fetched corvus, with the library's
   tier definitions. K's line, from the worktree root:
   `c++ -O3 -DNDEBUG -std=c++20 -Wall -Wextra -DLIBSTATS_HAS_AVX2=1 -DLIBSTATS_HAS_AVX=1
   -DLIBSTATS_HAS_SSE2=1 -Iinclude -Iinclude/libstats -Ibuild-release/generated
   -isystem build-release/_deps/corvus-src/include tools/bench/sched_probe.cpp
   build-release/libstats.a build-release/_deps/corvus-build/libcorvus.a -L<hwy lib dir>
   -lhwy -lhwy_contrib -lpthread -o <scratch>/sched_probe`.
   I: `-DLIBSTATS_HAS_AVX=1 -DLIBSTATS_HAS_SSE2=1`, g++ or clang++. M: no x86
   definitions (NEON is detected from the compiler), `-L/opt/homebrew/lib`.
   Z: the flags of part C's step 3 in "Windows (Zen 4)" of that README
   (`/arch:AVX512`, the four `/DLIBSTATS_HAS_*=1`, `NOMINMAX`), linking
   `stats_static.lib`, `corvus.lib`, `hwy.lib`, `hwy_contrib.lib`; the probe
   is standard C++ only but has not been built under clang-cl yet. Build it
   after the library: the run script stops if the probe is older.
3. Smoke test: `SMOKE=1` with the variables below (one short pass, no
   gate). Check the header line reads `T=<n> shared_dist=0` and every row
   prints `BitIdentical=1`.
4. Clock policy into the evidence, as in step 4 (the script records Linux's
   and macOS's itself; Z: `powercfg /getactivescheme`).

**The run.** `tools/bench/sched_probe_run.sh` (Linux, macOS), launched
detached, screen locked:
`PROBE=<probe> LIB=<build>/libstats.a OUT=<evidence dir> T_LOW=<low> T_HIGH=<high>
MAX_LOAD=<gate> tools/bench/sched_probe_run.sh`.
Two rounds, each: quiet at `<high>`, `<high>`−1 and `<low>` threads; a
traced quiet pass (`SCHED_TRACE=1`, five B rules) at `<high>` and
`<high>`−1; then the three counts again with `SPIN` (default 2) busy loops
running, the gate checked before they start. Rules `vec`, `even`,
`ranges2`, `claim4`, `claim16`, `claim16NC`, `guided`, `guidedNC`; Gamma CDF
15,000 and 20,000, LogNormal and Poisson PDF 10,000; gaps 0, 2 and 20 ms.
About an hour on K.

| Machine | `<low>` / `<high>` | Gate and differences |
|---|---|---|
| **I** (AVX, Linux, 4C/8T) | 4 / 8 | `MAX_LOAD=0.30`. Under `schedutil` only. |
| **M** (NEON, macOS, 4P+4E) | 4 / 8 | The 1-minute load idles at 4–10 on M, so the script's load gate cannot pass: run its matrix through a wrapper with M's step-4 gate (ambient CPU below 8% in two 10 s windows, the noise processes suspended; `docs/bench-evidence/2026-11-29-m1-pool-proto/trace_run.sh.txt` is the pattern), or set `MAX_LOAD` above the idle load and record the ambient CPU at each start. `powermetrics` cluster residency if the user starts it; the probe cannot tell P from E cores, so the trace's runner numbers do not say which cluster ran a piece. |
| **Z** (AVX-512, Windows, 6C/12T) | 6 / 12 | The same matrix in a PowerShell launcher through `scripts/windows_quiet_run.ps1` (dev): each process direct and opted out of throttling, the display held, the 8% CPU gate, Kernel-Power 506/507 logged. Pattern: `docs/bench-evidence/2026-11-28-zen4-pool-split/trace/quiet.ps1.txt` (prototype branch). Spinners: two `Start-Process` busy loops (e.g. `powershell -c "while(1){}"`), stopped after each round's loaded half. Environment variables `LIBSTATS_THREAD_COUNT` and `SCHED_TRACE` set per process. |

**Report.** Evidence under `docs/bench-evidence/<date>-<machine>-e1-sched/`
on the prototype branch: the CSVs and trace files, `run.txt` with the gate
reading at each start, `environment.txt`, the scripts as `.txt`, and a README
in the layout of K's follow-up: (1) Gamma CDF quiet per thread count and rule,
median and 90th-percentile ranges and means, and how many cells exceed
`even`'s typical tail; (2) the trace: first and last worker start, runners
used, the caller's share, caller-joins against NC; (3) cheap rows as a
fraction of `even`; (4) the spinner condition; (5) "For step 5". K's
`analyze_e1b.py.txt` reads the CSVs and trace files of this matrix (rules not run print `-`).
`git pull --rebase` before pushing. Then the machine's line in step 5's E1
entry above gets one entry: done, head, evidence path, and whether
`guidedNC` holds as the candidate there.

**Stop and report** on: any `BitIdentical=0`; a probe that hangs (a
lost completion count); a gate that never passes.

### K against I: two mechanisms, one symptom [DERIVED from the two L7 runs, K, 2026-11-23]

Read from the committed L7 CSVs (`docs/bench-evidence/2026-11-22-ivybridge-batch-gap/`,
`2026-11-23-kabylake-batch-gap/`), as extra time per forced-PARALLEL call
against the same cell back to back. Two distributions on each machine, no
frequency or idle-state data: the timing shapes are measured, **the causes
are inferred**.

| | K (macOS, AVX2) | I (Linux `schedutil`, AVX) |
|---|---|---|
| Plain run, workers asleep | a fixed 40–110 µs per call at every size (Poisson at 20 ms: 86 µs at 4096, 92 at 50,000, 41 at 200,000) | proportional: 2.4–2.9× at every size from 25,000 (Poisson at 20 ms: 1.0 ms at 50,000, 3.7 ms at 200,000) |
| Onset | between 50 and 500 µs | at 50 µs |
| Back to back, plain | no slow sizes | slow sizes (10,000: 50.6 ns/element against 18.4 after `--init`) |
| Polling pool alive, back to back | PARALLEL 1.3–1.5× slower, VECTORIZED 9% slower | PARALLEL up to 3× faster, VECTORIZED 13% slower |
| Polling pool alive, spaced | gap has no effect | gap has no effect |

- **K's penalty reads as a start delay**: the workers begin late and then
  run at full speed. A fixed cost W moves the crossover to about
  W / (VECTORIZED − PARALLEL ns per element): Poisson saves about 14 ns,
  giving about 6,400 (measured 10,000–25,000); Gaussian about 1.1 ns,
  giving about 80,000 (measured 100,000).
- **I's penalty fits neither model** [corrected 2026-11-23 by the fit
  below; this first read "a slow run"]. The loss grows with the batch,
  which a fixed W cannot give, but a single factor leaves 18–78%
  residual and the two-parameter fit 15–46%. I's back-to-back baseline
  has slow sizes of its own (10,000), so the comparison cell is not
  clean there. What I's mechanism is stays open until item 2 runs on I.
- **Work stealing on K has K's start delay from the shortest gap.** AUTO
  costs 55–110 µs more per call from 50 µs on. The idle loop is ten
  yields, then `sleep_for(MAX_NEWTON_ITERATIONS)` microseconds, that is
  100 (`src/work_stealing_pool.cpp:247`; the constant is a Newton
  iteration cap used as a duration). So an idle worker answers within a
  sleep quantum, not at once, and the pool burns CPU without being
  responsive. Its back-to-back win over a thread pool with no polling
  beside it is 7–30% from 10,000 elements (Poisson 10.3 against 11.1
  ns/element at 10,000, 6.9 against 8.3 at 50,000; Gaussian 1.02 against
  1.47 at 50,000). The 7:1 in the profile bundles was measured with the
  polling pool alive.
- **VECTORIZED on K pays about 10 µs per call after a gap of 2 ms or
  more**, Gaussian only (4096: 2.3 to 4.6 ns/element), in both pool
  states. Candidate, unverified: the CPU powers down the upper half of
  its 256-bit unit after about a millisecond without AVX use.
- The thread pool wakes its workers with one `notify_one` per task
  (`src/thread_pool.cpp:75`), so the caller pays the wake-ups in series.
  Not measured whether that is part of W.

**What it suggests for the options above** [K's reading; undecided]:
- A second table per ISA tier is the wrong axis. The effect follows the
  OS and its power management as far as two machines can show: kAvx2
  serves K under macOS and any AVX2 machine under Linux or Windows.
- On K a spaced threshold is derivable from the back-to-back profile and
  one machine constant W, with no second capture. On I that does not
  hold as measured; it needs a factor. Option 4 would then carry a
  per-platform (W, factor) pair, measured once or at
  `initialize_performance_systems()`, instead of a second threshold per
  row.
- Option 1 (50 µs spin) does nothing on K: K has no back-to-back loss
  and its penalty starts beyond 50 µs.
- Option 2 (no polling) costs K about 0.1 ms per spaced call and gains
  9% serial and 30–50% back-to-back PARALLEL; it costs I 2.7× on spaced
  parallel work.
- K's AUTO → WORK_STEALING rule holds only for back-to-back batches.

### Measurements this calls for [OPEN; proposed by K 2026-11-23, partly run, user decides]

The L7 bench gives time per call. It cannot separate a late start from a
slow run, and neither machine recorded clocks or idle states. In order of
value for the pool design:

1. **Fit the two models to the L7 CSVs** — **done 2026-11-23**,
   `scripts/fit_gap_model.py` (t_gap = W + k · t_0 per distribution and
   gap; relative RMS residual over the six sizes). **K, plain, forced
   PARALLEL: a delay.** W = 61–69 µs (Gaussian) and 68–89 µs (Poisson)
   at 2 and 20 ms, residual 2–10%, against 25–30% for a factor; the
   two-parameter fit gives k = 0.97–1.07. At 500 µs W is 34 µs
   (Poisson). With `--init`: no effect (W under 12 µs). K's AUTO on
   Poisson: W = 58–70 µs with k = 0.86–0.93 from 50 µs on. **I, plain:
   neither** (above). M's and Z's L7 CSVs go through the same script.
2. **Start delay and run speed per worker, unprivileged, every OS.** A
   bench that drives the library's own pool through
   `detail::ParallelUtils::parallelFor` with a callable that records its
   entry time against the caller's submit time, runs a fixed
   integer loop, and records its exit time. Entry − submit is the wake
   latency per worker; the loop's time against its back-to-back time is
   the clock ratio (the TSC and `steady_clock` do not slow with the core).
   Same gaps and pool states as `batch_gap_bench`. This tests the
   start-delay and slow-run readings directly and gives W and k without a
   kernel in the way. It also shows whether the serial `notify_one` calls
   stagger the workers. **Written 2026-11-23**:
   `tools/bench/pool_wake_bench.cpp` (plain, `--init`, `--init --ws`;
   `--gaps`, `--sizes`, `--sleep`; compiled with AppleClang 15 only so
   far). **No quiet run yet.** A two-size smoke run on K with the machine
   in use, indicative only: at a 2 ms gap the thread pool's call costs
   60–66 µs more, the last worker starts 39–56 µs later, and the work
   time per element is unchanged (×1.00); the caller's serial work is
   unchanged too. That is the start-delay reading. **Quiet runs on K
   done 2026-11-23** at `6d95852`, six processes
   (`docs/bench-evidence/2026-11-23-kabylake-pool-wake/`, with items 5
   and 6 below); findings under "K, measured". **Since run on I**
   (2026-11-23, `docs/bench-evidence/2026-11-22-ivybridge-pool-wake/`),
   **M and Z** (2026-11-24, `…/2026-11-24-m1-pool-wake/`,
   `…/2026-11-24-zen4-pool-wake/`); owed on no machine.
3. **Clocks and idle states, privileged, once per machine, to name the
   cause.** While `batch_gap_bench` runs one plain cell at a 20 ms gap and
   one back to back: K and M `sudo powermetrics --samplers cpu_power -i
   100` (per-core frequency and C-state residency; on M also which
   cluster the workers land on); I `turbostat --interval 0.1` (Bzy_MHz,
   C-state residency) or `scaling_cur_freq`; Z the Processor Information
   counters (% Processor Performance, parking status). The user runs
   these: they need root, and the sampler itself loads the machine, so
   the result names a cause and is not a timing record.
   **Skipped on I** [user, 2026-11-24]. The governor switch already
   shows the clock is the slow run's cause, by experiment where
   `turbostat` would only confirm it. For the 55–65 µs start delay left
   under `performance`, residency averaged over 0.1 s does not separate
   idle-state exit from scheduler wake-up latency. And the design
   options (keep workers awake, accept the delay in the thresholds, more
   threads) are chosen on the measured sizes, which are in hand, not on
   the cause's name. **Revisit if** (a) the pool design leans to a short
   spin before sleeping, since a spin sized against idle-state entry
   differs from one sized against a scheduler wake-up, or (b) the other
   machines' privileged samples disagree and a third reading would
   settle it. **If revisited, prefer the direct test**: `pool_wake_bench`
   under `performance` with deep idle states disabled (`sudo cpupower
   idle-set -D 10`, restored with `-E`; the user runs it, and `cpupower`
   is not confirmed installed on I). A last-worker start falling from
   about 60 µs to about 20 names idle-state exit; no change names the
   scheduler.
4. **Whether W predicts other rows.** `batch_gap_bench` on rows that span
   the per-element saving: a cheap kernel (Exponential or Uniform PDF,
   under 1 ns), a middle one (LogNormal PDF) and a costly one (Gamma
   CDF). Needs a `--dist` option on the bench. If W / saving predicts all
   three crossovers on K, the derivable-threshold claim stands there.
   **Done on K 2026-11-24** (`--dist`, `--gaps`, `--sizes` added;
   `docs/bench-evidence/2026-11-24-kabylake-batch-gap-rows/`): **it
   does.** A gap of 2 ms or more costs forced PARALLEL mostly 56–82 µs
   on Exponential and LogNormal PDF, as on Poisson and Gaussian.
   Exponential at 50,000 saves 65 µs back to back and ties with the gap
   (ratio 0.97–0.98); LogNormal's crossover moves from 10,000 to 25,000,
   where the saving first exceeds the delay (81 against 66–68 µs); Gamma
   CDF saves 830 µs at 4096 and does not move. Forced PARALLEL below
   4096 elements times as VECTORIZED, so the row's predicted crossover
   near 400 cannot be tested. With `--init` no crossover moves.
5. **A sleeping caller.** The gap is busy serial work; a caller blocked
   on I/O lets its own core idle too. `batch_gap_bench --sleep` at 2 ms
   and 20 ms (Windows cannot sleep 50 µs). **K, 2026-11-24** (same
   directory): VECTORIZED loses the clock too, 3.7–3.8× on the two
   cheap rows at 4096 and 2.4–2.9× at 200,000, so the crossovers land
   where the busy gap put them.
6. **Finer gaps at the two onsets on K**: 5–40 µs for work stealing
   (ten yields, then the 100 µs sleep) and 0.5–2 ms for the VECTORIZED
   step, with a control that keeps a 256-bit operation in the gap loop;
   if the step vanishes, it is the AVX unit. Needs a `--gaps` option.
   **K, 2026-11-24** (`--wide-gap`, `--fma-gap`;
   `docs/bench-evidence/2026-11-24-kabylake-gap-controls/`): **it does
   not vanish, so it is not the AVX unit.** The step is 9 µs at 4096 and
   10,000 elements on Gaussian and Exponential PDF, absent up to a
   500 µs gap and complete from 1 ms; a 256-bit add or FMA in the gap
   leaves it. Ungated: `main`'s library has it; it is 3.5–4.2 µs at 1024
   elements and 1.5 µs or less on Uniform PDF; loops outside the library
   pay 1.2 µs or less. Forced PARALLEL's delay has the same 0.5–1 ms
   onset. Not identified; a counter would show it (item 3). The other
   half: `sleep_for(100 µs)` on eight threads takes 121–123 µs at the
   median whether the main thread spins or sleeps, so **timer coalescing
   does not explain** work stealing's late start after a busy gap only.
7. **Idle burn per machine**: user plus system CPU time of a process that
   calls `initialize_performance_systems()` and sleeps 10 s
   (`getrusage`). All four machines have a figure: I 24.8 CPU-s over
   two and a half cores; **M, 2026-11-24**: 5.6–6.6 (2.1 user, 3.5–4.5
   system), 0.00 with no pool started
   (`docs/bench-evidence/2026-11-24-m1-pool-wake/`); **Z, 2026-11-24**:
   0.19 (`docs/bench-evidence/2026-11-24-zen4-pool-wake/`).
   **K, 2026-11-24**: 10.5 CPU-s in 10 s, one core (5.5 user, 5.0
   system); 0.00 with only the thread pool
   (`docs/bench-evidence/2026-11-24-kabylake-pool-threads/`).

8. **The thread pool at eight threads on K** [added 2026-11-23]: the
   two pools differ in thread count there (finding 3 below), so every
   WORK_STEALING-against-PARALLEL figure compares four threads with
   eight. `pool_wake_bench` with a `ThreadPool` of
   `hardware_concurrency()` threads would separate stealing from thread
   count. **Prepared 2026-11-23**: `pool_wake_bench --local-pool 4,8`
   (a pool owned by the bench, driven by a copy of the library's slice
   submission; the 4-thread row checks the copy). **Done on K
   2026-11-24** at `164cbce` (with #324), quiet
   (`docs/bench-evidence/2026-11-24-kabylake-pool-threads/`). The copy
   is faithful (within about 5% of the library's pool in every cell);
   #324 is not separable here (2–4 µs at the small sizes). At 204,800
   elements work stealing's gain is the thread count: eight plain
   threads 499–518 µs, work stealing 508–574, four threads 847–870.
   Below that eight threads are level with four or slower, and back to
   back work stealing beats them (36 / 59 / 161 µs against 45 / 81 /
   225 at 4096 / 10,240 / 51,200): that part is its spinning workers,
   which start within 6–26 µs. With any busy gap from 50 µs work
   stealing loses to both plain pools at 4096 and 10,240 and wins at
   51,200. After a sleeping caller eight threads stay at the low clock
   through a 1.2 ms call (38–39 ns per element against 25 on four).

Items 1, 2 and 7 are cheap and decide the most: the fixed-cost and
proportional readings, and what the polling costs. Item 3 is the only
one that needs the user at the keyboard.

### K, measured: start delay, clock, and what the polling buys [DERIVED, K, 2026-11-23]

`pool_wake_bench`, quiet, integer workload of 14 ns per element
(`docs/bench-evidence/2026-11-23-kabylake-pool-wake/`). Times are read
from the workload; no frequency or idle-state counter was sampled.

1. **Busy caller, thread pool only: a late start and nothing else.** At
   a 20 ms gap the call costs 60–75 µs more than back to back at every
   size from 4096 to 204,800, the last worker starts 30–60 µs later
   (76–85 µs after the submit against 16–54), and the work per element
   is unchanged (×1.00), as is the caller's serial work. This confirms
   the fit's W on K with no kernel involved.
2. **Sleeping caller, thread pool only: the clock drops, serial work
   included.** After a 2 ms or 20 ms sleep, serial work runs 3.0× slower
   at 4096 and 10,240 (12.6 to 37.8 ns per element), recovering inside
   longer calls (20–25 ns at 204,800). Pool workers run 2.6× slower, the
   last starts 126–141 µs after the submit, and the call is 5× longer at
   4096, 2.1× at 204,800. **So K shows a slow run as well, when the
   whole process idles**; `batch_gap_bench`'s default busy gap hides it.
   The pool's advantage over serial at the same gap falls from 2.0× to
   1.4× at 10,240 and is lost at 4096.
3. **The two pools run different thread counts on K**: `ThreadPool`
   takes physical cores under hyper-threading (four,
   `src/thread_pool.cpp:131`); the work-stealing pool ran eight workers
   from 51,200 elements and finished 204,800 in 535 µs against 858
   (1.6×). Its win at large sizes is thread count. At 4096–10,240 both
   use four and it wins on the start (first worker 1.3 µs after the
   submit against 11).
4. **Work stealing's start delay after a busy gap sets in between 10 and
   20 µs** (call at 4096: 36.9, 39.0, 42.9, 58.7, 59.5, 75.1 µs at gaps
   of 0, 5, 10, 20, 40, 100 µs; 121 µs at 50 µs).
5. **What the polling pool buys on K is the clock.** With it alive, a
   sleeping caller loses nothing: serial 14.05 to 14.3 ns, thread pool
   48.6 to 54–58 µs at 4096, work stealing 36.8 to 37.5–38.9 µs with no
   start delay. Its price back to back: thread pool 27% slower at 4096,
   21% at 10,240, 9% at 51,200, 3% at 204,800; serial integer work 3%.
6. **The busy-gap delay (4) is the idle loop** [reasoned 2026-11-23, not
   traced]: an idle worker yields ten times, then calls
   `sleep_for(100 µs)`, and a submit does not interrupt that sleep
   (`src/work_stealing_pool.cpp:247`). That gives the onset at 10–20 µs
   (the ten yields), the worst case at a 50 µs gap (every worker went to
   sleep together after the last batch, so the first starts 80 µs
   late), and the milder 17–41 µs at longer gaps (the eight sleep phases
   have drifted apart). **Not explained: why a sleeping caller sees no
   delay** (first worker 2 µs after the submit). Candidate: timer
   coalescing. The caller's sleep and the workers' sleeps are all timer
   wake-ups, macOS groups nearby deadlines, and workers woken with the
   caller are in their yield window when the submit arrives. Test: the
   spread of first-worker start times per call, or a caller that blocks
   on something other than a timer.
7. Serial integer work shows no step at a 2 ms busy gap, where Gaussian
   VECTORIZED gained 10 µs per call; consistent with the AVX-unit
   candidate, which stays unverified.

**Ruled out as causes: the pipeline and the caches** [user's question,
2026-11-23]. A pipeline flush or a reorder-buffer refill costs tens of
cycles, about 10 ns; the delays here are 50–140 µs and the slow run
lasts milliseconds. `pool_wake_bench`'s workload touches no memory and
uses no SIMD and shows the full effect, and the gap loop evicts nothing.
Reorder depth, vector width and L2 associativity (8-way on I, 4-way on
K) change the steady cost per element (Poisson VECTORIZED 34 ns on I,
23 on K), which moves a back-to-back crossover; they cannot give a fixed
delay or a 3× slowdown. **The differences between K and I at the right
timescale are in power management**: K's hardware-controlled frequency
selection reacts in about a millisecond, I's is the OS governor's
(50–100 ms to recover, #320), which alone could be why a busy caller
holds K's workers at speed and not I's; the idle states and their exit
latencies (tens to over a hundred microseconds, the size of K's start
delay) differ by generation; whether I powers down its 256-bit unit as
K is suspected to is not known. All of it is confounded with the OS
(scheduler, governor, timers): two machines cannot separate silicon
from system. **One test does** [proposed]: `pool_wake_bench` on I, plain
and `--sleep`, under the `performance` governor against `schedutil`. If
the slow run goes, it is the governor's policy.

**For the design** [K's reading; undecided]:
- The caller's state between batches matters as much as the pool's. K
  has two regimes: caller busy (a delay of 60–75 µs, derivable
  thresholds) and process idle (a delay of about 130 µs plus 2.6–3×
  on everything for the first milliseconds). The second is not a pool
  defect: serial and VECTORIZED code pay it too, and no threshold
  avoids it.
- Dropping the polling (option 2) therefore costs K more than the first
  reading said: a caller that blocks between batches loses 3× on small
  serial batches as well. Keeping it costs every back-to-back caller
  3–27%.
- K's AUTO → WORK_STEALING rule compares eight threads with four. Whether
  stealing or thread count earns the selection is item 8.
- I's "neither" fit may be these two regimes mixed: on I a busy caller
  does not hold the workers' clock up as it does on K. `pool_wake_bench`
  on I, plain and `--sleep`, would show it.

### Z: on Windows the idle sleep is a timer tick, and the batch API never uses the pool [DERIVED, Z, 2026-11-24]

From Z's quiet `pool_wake_bench` runs
(`docs/bench-evidence/2026-11-24-zen4-pool-wake/`) and the code. Filed
as #333.

- **`WorkStealingPool::submit()` wakes no worker.** An idle worker finds a
  task when its loop comes round: ten yields, then `sleep_for(100 µs)`. On
  Windows that sleep runs to the next timer tick (15.6 ms by default), so
  a call into the idle pool starts 13–15 ms late at every gap from 0 to
  2 ms (the thread pool: 5–9 µs). Raising the process's timer resolution
  to 1 ms brings the start under 1 ms (checked with the machine in use;
  figures on #333). The polling loop on Windows is therefore not
  polling in the sense I, K and M measured.
- **So the polling pool buys nothing on Z and costs nothing.** Idle burn
  0.19 CPU-s per 10 s (I 24.8, M 5.6–6.6); it does not hold the clock for
  the thread pool's workers or for a sleeping caller.
- **No batch call reaches this pool on Windows.** The dispatcher returns
  PARALLEL in its `_WIN32` branch (`c9e640a`, 2026-04-12, on profiling
  that read "PARALLEL wins 3.3:1" there), and `PerformanceHint` cannot
  force work stealing. The exposure is code that drives the pool directly.
  Whether that 3.3:1 was this same delay was not established.
- **The profiler's WORK_STEALING column is PARALLEL wherever the
  dispatcher does not choose work stealing.** `strategy_profile` maps the
  column to the `MAXIMIZE_THROUGHPUT` hint (`a3bddbf`, 2026-06-21). That
  resolves to work stealing only on hyper-threaded macOS, so the column
  measures work stealing on K alone; on Z, I and M it repeats PARALLEL (Z:
  29.8 against 29.7 µs, Gaussian PDF at 50000). No PARALLEL-against-
  WORK_STEALING comparison in those three machines' bundles is one.
- **For the design:** a wake-up on submit (condition variable or
  semaphore) removes the tick on Windows and the 100 µs on the others, and
  ends the idle burn on I and M in the same change. A per-platform guard
  on the polling pool is not enough on its own.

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
  the kernels and invalidated every table, hence L5. Evaluate a cost model (per-element costs × one per-machine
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
  2026-12-04]: a step of the release path ("After the legs", step 4),
  not a gap to carry past v3.0.0.
- Found by the release PR's documentation review [user, 2026-11-25]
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

### corvus v1.3.0 is released: bump the pin [OPEN]

Released 2026-12-24, signed tag `v1.3.0` on corvus `76dfd0d`. **v3.0.0 pins
v1.3.0, not v1.2.1 [DECIDED, user, 2026-12-21].** Source: corvus's release
notes and `PLAN.md`; nothing here is measured in libstats.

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

**To do for the bump**

1. Move 1.2.1 to 1.3.0 in `cmake/FindOrFetchCorvus.cmake` (the floor,
   `GIT_TAG`, the status message and the comments),
   `cmake/libstats-config.cmake.in`, and the two CI steps that install corvus
   to a prefix.
2. Turn the twelve `one_value` wrappers in `src/math_utils.cpp` into calls to
   the scalar forms, such as `corvus::erf(x)`. The bits are the same as a span
   of one, and so is the speed: this is tidier code, not a speedup (#339).
3. Run the sweep on each tier and record that no row moved.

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
