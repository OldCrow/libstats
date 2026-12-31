# SIMD and threading audit — libstats

Status: complete, read-only audit. Nothing here is fixed. Branch
`dev/v3.0.0-corvus-adoption`, working tree at HEAD `9504dc85` plus the
uncommitted `tools/bench/sustained_timing.h` (the ClockPin placement work
another session was editing while this audit ran), machine Z (Zen 4,
Windows, clang-cl 23.1.7), 2026-12-20/21.

It complements `docs/PLACEMENT_SENSITIVITY_AUDIT.md` (F1–F17), which is
cited, not repeated.

How to read it. **CONFIRMED** means read in the source, read in the
disassembly of the existing Release objects (`build-clangcl`,
`build-clangcl-avx2`), or shown by a correctness probe linked against
those libraries. **INFERRED** means reasoned from the code and not run.
**This audit timed nothing and rebuilt neither tree.** No library test
suite was run; the probes are listed in §6.

## 1. Summary

The pool's batch path (`runSliceJob`) is sound: no lost wake-up, no
lifetime hole, no deadlock when nested, and PARALLEL is bit-identical to
VECTORIZED (probe, 21 row × size cells on two tiers, 0 differing
elements). Runtime dispatch is consistent between the kernel table and
`SIMDPolicy`, and CPU detection tests OS state correctly (XCR0 0x6 and
0xE6).

The defects are around that core:

- **Correctness, reachable by a library user today:** the `vector_pow*`
  kernels are wrong on four tiers (S1); `logSumExpArray` turns a NaN into
  a finite wrong number above 7 elements (S2); the older
  `ParallelUtils::parallelFor` / `parallelReduce` /
  `parallelStatOperation` and `parallelBatchFit` deadlock when nested
  (S3, shown); SCALAR and a span of one do not agree with VECTORIZED in
  8–46% of elements (S4, shown); `GaussianDistribution::fit` changes its
  result at a size threshold and with build flags (S8, shown).
- **Build:** a default Windows build cannot run below the build host's
  tier, and fails with an illegal instruction rather than a message,
  because the fallback, SSE2 and CPU-detection TUs themselves contain
  AVX/AVX-512 (S5). The AVX-512 gate tests F+DQ; the object needs VL and
  BW too (S6).
- **Tables:** the tier cap does not reach corvus, so Z's AVX2-capped
  bundle ran corvus at AVX-512 (S11). The proposed ClockPin placement has
  six design hazards, one of which biases V→P crossovers on a machine
  with unequal cores (S12). The pool ignores process affinity, CPU
  quotas and processor groups (S13, shown for affinity).

**Do captured tables need to change?** S11 affects the erf and
special-function rows of any capped capture. S12 affects any capture
taken with the placed pin. S4, S5 and S13 do not invalidate a table
captured on its own machine at full tier. Nothing here invalidates a
table more than F1–F5 already do; the recapture already owed covers them
if S11 and S12 are settled first.

## 2. Fix checklist, most severe first

Correctness:

- [ ] **S1** `vector_pow*`: NaN for negative bases, missing special cases, tiers disagree
- [ ] **S2** `logSumExpArray`: NaN gives −4606 on the SIMD path, is skipped on the scalar path
- [ ] **S3** Nested `parallelFor` / `parallelReduce` / `parallelStatOperation` / `parallelBatchFit` deadlock
- [x] **S4** SCALAR and span-of-one differ from VECTORIZED (kernel tails and small-n fallback are libm). Fixed for batches in step 4.3; scalar methods, `FORCE_SCALAR` and `MINIMIZE_LATENCY` may still differ in the last bits, by decision
- [x] **S5** Default Windows build: illegal instruction below the build tier, no diagnostic. Fixed in step 4.5: `LIBSTATS_PORTABLE` is the default, guarded by `test_portable_objects`, and `test_portable_kernels` for inline functions the kernel files share with other objects (#343)
- [ ] **S6** AVX-512 gate is F+DQ; the object needs VL+BW. Direct-call guards test less than dispatch does
- [ ] **S7** `vector_pow_elementwise_avx` re-reads `base` after the store (in-place wrong)
- [x] **S8** `GaussianDistribution::fit`: result depends on size threshold, build flags and CPU vendor; its parallel path almost never forks. Fixed in step 4.6: one serial algorithm over fixed blocks, guarded by `test_fit_reproducible`
- [ ] **S9** Rounding mode: x86 trig and SSE2 `exp` depend on MXCSR; helpers do not inherit the caller's FP state
- [x] **S10** Smaller correctness items. Fixed: dangling references on a failed submit, feature-cache double init, `dot_product` tail contraction, header ODR (guarded by `test_header_facts`); `parallelReduce` is removed

Table-biasing:

- [ ] **S11** `LIBSTATS_MAX_SIMD_TIER` does not cap corvus
- [ ] **S12** ClockPin placement: design hazards
- [ ] **S13** Pool size ignores process affinity, CPU quota and processor groups

Speed and hygiene:

- [ ] **S14** Kernel-body performance hazards
- [x] **S15** `ThreadScratch` keeps the largest buffer for the thread's life
- [ ] **S16** Process exit with a batch in flight (Windows DLL)
- [x] **S17** Stale comments and one stale public doc comment

## 3. Findings

Fields: **Where**, **Mechanism**, **Affects**, **Evidence**, **Change**
(library / build / bench), **Tables** (does it invalidate captured
tables), **Probe**.

Kernel-layer findings S1, S2, S4 (kernel part), S6, S7, S9, S14 and S17
come from a line-by-line read of the six kernel files with two probes;
the full text, tables and probe output are in the scratch directory
named in §6 (`kernels/FINDINGS.md`, K1–K12).

### S1. `vector_pow*` kernels are wrong on AVX, AVX2, AVX-512 and NEON

- **Where.** `src/simd_avx.cpp:443-576`, `src/simd_avx2.cpp:403-419`,
  `src/simd_avx512.cpp:369-392`, `src/simd_neon.cpp:521-531`.
- **Mechanism.** They compute `exp(y·log x)`. A negative base returns NaN
  (`pow(-2, 2)`); the body is up to 1319 ulp from its own `std::pow`
  tail; `pow(2, 1024)` is finite. The AVX-512 and NEON `vector_pow` have
  no special cases: `pow(0,0)`, `pow(inf,0)`, `pow(NaN,0)`, `pow(1,inf)`
  return NaN. SSE2 and the fallback call `std::pow` and are right, so
  tiers disagree, and so do n < 8 (fallback) and n ≥ 8 on one machine.
- **Affects.** Nothing in `src/` or `include/` calls them. They are
  public (`VectorOps::vector_pow`, `vector_pow_elementwise`) and tests and
  benchmarks call them.
- **Evidence.** CONFIRMED by probe on the four x86 tiers; NEON INFERRED
  from reading.
- **Change.** Library: route to `std::pow` per lane for x ≤ 0 and the
  special cases, or remove the entry points before v3.0.0 (the breaking
  release) if no distribution needs them.
- **Tables.** No.
- **Probe.**
  ```cpp
  double x[8] = {-2, 0, 1, 2, INFINITY, NAN, 0.5, 3}, r[8];
  stats::arch::simd::VectorOps::vector_pow(x, 2.0, r, 8);   // r[0] is NaN, want 4
  stats::arch::simd::VectorOps::vector_pow(x, 0.0, r, 8);   // AVX-512: NaN lanes, want all 1
  ```

### S2. `logSumExpArray` handles NaN differently by size

- **Where.** `src/log_space_ops.cpp:49-70` (size gate), `:142-164` (SIMD
  path), `:166-190` (scalar path); `include/libstats/core/safety.h:302-305`.
- **Mechanism.** The scalar path skips non-finite elements (the class
  treats NaN as log-zero). The SIMD path does not: the sum becomes NaN and
  `safe_log(NaN)` returns `MIN_LOG_PROBABILITY`, so the result is
  `MIN_LOG_PROBABILITY + max`, finite and wrong.
- **Affects.** Every tier with SIMD, n ≥ the SIMD minimum (8 or 4).
- **Evidence.** CONFIRMED by probe: all elements −1.0 with one NaN in the
  middle gives 0.0986 at n = 4 and −4606 at n = 8 and n = 1024.
- **Change.** Library: filter non-finite elements before the SIMD pass,
  or propagate NaN on both paths; decide which and test both sizes.
- **Tables.** No.
- **Probe.**
  ```cpp
  std::vector<double> v(8, -1.0); v[2] = NAN;
  double a = stats::LogSpaceOps::logSumExpArray(v.data(), 4);  // 0.0986: NaN skipped
  double b = stats::LogSpaceOps::logSumExpArray(v.data(), 8);  // -4606
  ```

### S3. The future-based `ParallelUtils` calls deadlock when nested

- **Where.** `include/libstats/platform/thread_pool.h:403-430`
  (`parallelForUngated`), `:498-540` (`parallelReduce`, and through it
  `parallelSum`, `parallelMean`, `parallelVariance`), `:680-722`
  (`parallelStatOperation`); `include/libstats/core/parallel_batch_fit.h:72-125`.
- **Mechanism.** Each submits chunks with `pool.submit` and blocks on the
  futures. The caller does not run chunks itself. Called from a pool
  worker, the worker blocks on tasks that only other workers can run;
  once every worker is blocked that way, nothing runs. `runSliceJob`
  (every PARALLEL batch) does not have this fault: its caller claims
  pieces, so it always finishes.
- **Affects.** All platforms. In-library today: `parallelBatchFit` run
  from inside a `parallelFor` body or from another `parallelBatchFit`
  fit. User code: any nested use of the calls above. No `src/` file
  nests them now (checked by grep), so this is an API trap, not a live
  hang in the distributions.
- **Evidence.** CONFIRMED by probe on Z (12 workers): an outer
  `parallelFor` whose body calls an inner `parallelFor` stops with 617
  tasks queued and no progress over 15 s.
- **Change.** Library. Either run these on the slice job (caller
  participates), or have them run serially when
  `ThreadPool::onWorkerThread()` is true, as `runSliceJob` already
  consults it. The second is three lines per call.
- **Tables.** No.
- **Probe.**
  ```cpp
  // Hangs. Guard with a watchdog thread that calls TerminateProcess/_exit after 15 s.
  using stats::ParallelUtils;
  ParallelUtils::parallelFor(0, 64 * 12 * 4096, [&](std::size_t i) {
      if (i % 4096 == 0)
          ParallelUtils::parallelFor(0, 1 << 20, [](std::size_t) {}, 4096);
  }, 4096);
  ```

### S4. SCALAR and a span of one do not agree with VECTORIZED

- **Where.** `include/libstats/core/dispatch_utils.h:103-107` (count == 1
  calls the scalar method), `:198-206` (SCALAR); kernel tails, e.g.
  `src/simd_avx512.cpp:261,365,494,547`, `src/simd_avx2.cpp:284,399,523,577`,
  `src/simd_avx.cpp:282,437,718,770`, `src/simd_sse2.cpp:264,373,524,579`,
  `src/simd_neon.cpp:383,516,628,755,864`; `src/simd_dispatch.cpp:215-332`
  (n below the SIMD minimum goes to the libm fallback).
- **Mechanism.** Vector bodies evaluate the tier's polynomial; tails, the
  small-n fallback and every scalar method call libm. No tail is padded
  through the vector code. So the same x gives different bits (a) at
  index 0 of a span of one against inside a vector, (b) in the last
  n mod W elements against the rest of one call, (c) under FORCE_SCALAR
  or AUTO below 8 elements against FORCE_VECTORIZED.
- **Affects.** Every tier, every family whose batch kernel uses a
  transcendental step.
- **Evidence.** CONFIRMED by probe at the distribution layer, AVX-512 and
  AVX2 builds, same counts on both. Elements whose bits differ between
  FORCE_SCALAR and FORCE_VECTORIZED, of 200,003:

  | row | differing | largest relative difference |
  |---|---|---|
  | Gaussian PDF | 59,776 | 2.0e-15 |
  | Gaussian LogPDF | 44,149 | 2.6e-16 |
  | Gaussian CDF | 30,000 | 6.8e-16 |
  | Exponential PDF | 16,493 | 3.4e-16 |
  | Gamma LogPDF | 18,682 | 4.4e-16 |
  | Weibull PDF | 91,600 | 6.4e-15 |
  | LogNormal LogPDF | 75,041 | 7.4e-16 |

  SCALAR equalled span-of-one in every element; VECTORIZED equalled
  PARALLEL in every element. At the kernel layer the difference is 1 ulp
  on 2–31% of inputs (K4); Weibull and Gaussian PDF reach about 28 and 9
  ulp because the paths also differ in how they compose steps.
- **Change.** Library, a decision for the user. If "a span of one and a
  vector agree" is a requirement, the tail must go through the vector
  body (copy the tail into a padded stack vector and run one more
  iteration), the small-n fallback must do the same, and SCALAR and the
  scalar methods must call the batch kernel on one element. If it is
  not, state in the release documents that agreement holds between
  VECTORIZED and PARALLEL only.
- **Tables.** No. Padding the tail changes tail cost by at most one
  vector per call.
- **Probe.** `thr/probe_thr.cpp` (§6); the core is
  ```cpp
  d.getProbability(x, s, FORCE_SCALAR); d.getProbability(x, v, FORCE_VECTORIZED);
  for (i...) d.getProbability(std::span(&x[i], 1), std::span(&one[i], 1));
  // count memcmp differences between s, v and one
  ```

### S5. A default Windows build cannot run below the build host's tier, and says nothing

- **Where.** `CMakeLists.txt:277-316` (global `/arch:` unless
  `LIBSTATS_PORTABLE`); `cmake/SIMDApplication.cmake:36-45`.
- **Mechanism.** F5 reported that distribution TUs run at the build's
  ISA. The consequence for dispatch is new: the TUs that are supposed to
  be the safe floor are not. In `build-clangcl` (AVX-512 host):

  | object | instructions | VEX/EVEX | zmm |
  |---|---|---|---|
  | `simd_fallback.cpp.obj` | 1085 | 229 | 54 |
  | `simd_sse2.cpp.obj` | 2145 | 726 | 69 |
  | `cpu_detection.cpp.obj` | 3608 | 148 | 8 |
  | `simd_dispatch.cpp.obj` | 3014 | 226 | 57 |
  | `thread_pool.cpp.obj` | 3477 | 78 | 8 |

  `build-clangcl-avx2` has the same shape with ymm and FMA and no zmm. So
  a binary built on Z faults on I (AVX, no AVX2) before or during CPU
  detection, and a `LIBSTATS_MAX_SIMD_TIER=AVX2` build made on Z faults on
  any pre-Haswell CPU. `simd_avx.cpp.obj` is clean AVX1 in both trees
  (its per-file `/arch:AVX` comes last), and `simd_avx2.cpp.obj` has no
  AVX-512.
- **Affects.** Windows, cl.exe and clang-cl, default configuration.
  `LIBSTATS_PORTABLE=ON` is the documented remedy. Unix builds give the
  non-tier TUs no `-m` flag (F5), so they are not affected.
- **Evidence.** CONFIRMED by disassembly. The fault on an older CPU is
  INFERRED (no such machine was used).
- **Change.** Build. Options: make `LIBSTATS_PORTABLE` the default and
  the global flag the opt-in; or keep the default and add a startup
  check compiled without the flag that prints the required tier and
  aborts. One side effect to keep in mind for benches: in `build-clangcl`
  the "SSE2" and "fallback" add/subtract/multiply kernels are
  auto-vectorised at 512 bits, so a tier A/B of those ops in that tree
  compares 512-bit code with itself.
- **Tables.** No (a table is captured on the machine it describes).
- **Probe.** Run `build-clangcl\tools\system_inspector.exe --quick`,
  copied from Z, on I under Windows or in a VM with AVX-512 masked.
  Expect exit code 0xC000001D.

### S6. The AVX-512 gate is F+DQ; the compiled kernels also need VL and BW

- **Where.** `src/simd_dispatch.cpp:145`, `src/simd_policy.cpp:39`
  (gate: `supports_avx512() && supports_avx512dq()`);
  `src/simd_avx512.cpp:321,466,480,517,529` (DQ intrinsics); the object
  `simd_avx512.cpp.obj` (14 EVEX instructions on registers 16–31 at
  128/256 bits and `vptestnmd ymm`: VL; `kmovd` ×2: BW). The kernels' own
  entry guards test `supports_avx512()` only (F), and
  `src/simd_avx2.cpp:18,191,289,475,529` test AVX2 only though the code
  uses FMA.
- **Mechanism.** The compiler is free to use every subset `/arch:AVX512`
  (or `-mavx512f -mavx512dq …`) enables; the dispatcher tests two of
  them. A CPU with F and DQ but not VL or BW does not exist in the
  Skylake-X line and later, and Knights Landing lacks DQ, so today's
  hardware is safe by coincidence. The direct-call guards matter only to
  callers that bypass dispatch; the header documents those functions as
  callable.
- **Affects.** AVX-512 tier; hypothetical hardware or VMs that mask
  CPUID subsets (a hypervisor can hide BW/VL).
- **Evidence.** Source and disassembly CONFIRMED; a fault INFERRED.
- **Change.** Library, small: gate on F, DQ, VL and BW (the subsets the
  build enables), in both `makeDispatchTable` and `SIMDState::initialize`,
  and make each kernel's own guard the same predicate as the dispatcher.
- **Tables.** No.
- **Probe.** `llvm-objdump -d simd_avx512.cpp.obj | findstr /r "[xy]mm1[6-9] [xy]mm2 [xy]mm3[01] kmovd"`.

### S7. `vector_pow_elementwise_avx` re-reads `base` after the store

- **Where.** `src/simd_avx.cpp:541-551`; reached from the AVX2 and
  AVX-512 tiers by delegation (`src/simd_avx2.cpp:418`,
  `src/simd_avx512.cpp:391`).
- **Mechanism.** A sibling of F17 in another function. Called in place,
  the fixup tests the overwritten value: `(1e200, −2)` returns inf, not 0.
- **Evidence.** CONFIRMED by probe. **Change.** Library; falls away if S1
  removes or rewrites the pow kernels. **Tables.** No.
- **Probe.**
  ```cpp
  double b[8]; std::fill(b, b + 8, 1e200); double e[8]; std::fill(e, e + 8, -2.0);
  VectorOps::vector_pow_elementwise(b, e, b, 8);   // b[i] is inf, want 0
  ```

### S8. `GaussianDistribution::fit` changes its result at a size threshold and with the build

- **Where.** `src/gaussian.cpp:466-530`;
  `include/libstats/platform/parallel_execution.h:160-199`
  (`get_adaptive_grain_size`), `:247-260`, `:1123-1145` (`safe_for_each`).
- **Mechanism.** Three separate things.
  1. At or above `get_min_elements_for_distribution_parallel()` the fit
     computes Welford per chunk and merges with Chan's formula; below it,
     one Welford pass. The two round differently.
  2. The chunk size is `get_adaptive_grain_size(2, n)`, a header-inline
     function that doubles the grain under
     `defined(__x86_64__) && (defined(__AVX2__) || defined(__AVX512F__))`
     and starts from a CPU-vendor constant. cl.exe does not define
     `__x86_64__`; a consumer TU without `/arch:AVX2` sees another body
     (an ODR violation as well). So the fitted parameters depend on
     compiler, flags and CPU vendor.
  3. The "parallel" pass is `safe_for_each` over the *chunk index* list,
     which goes parallel only when the number of chunks reaches the
     same element threshold. For realistic n it runs serially, so the
     chunked path buys a different rounding and no threads.
- **Affects.** All platforms; Gaussian only (the only `src/` user of
  `parallel_execution.h`).
- **Evidence.** (1) CONFIRMED by probe, N(1e6, 1) data: n = 1000 matches
  serial Welford bit for bit; n = 100,000 differs by 47 ulp in the mean
  and about 1.2e-11 relative in σ; n = 1,000,000 likewise. (2) and (3)
  INFERRED from the code.
- **Change.** Library: one algorithm for every n (pairwise or
  Neumaier-compensated sums over fixed 1024-element blocks give a result
  independent of threads and build), run on the slice job if it is to be
  parallel at all; move the grain choice out of the header.
- **Tables.** No.
- **Probe.** `thr/probe_thr.cpp`, the `fit` block: fit the same data at
  n = 1000, 1e5, 1e6 and compare `getMean()` bits with a serial Welford
  loop. Build once with cl.exe and once with clang-cl to show (2).

### S9. Rounding mode and FP state

- **Where.** `src/simd_sse2.cpp:434`, `src/simd_avx.cpp:604`,
  `src/simd_avx2.cpp:436`, `src/simd_avx512.cpp:410` (`cvtpd_epi32` in
  trig reduction); `src/simd_sse2.cpp:211` (magic-number rounding in
  `exp`); `src/thread_pool.cpp:172-206` (workers start with the default
  FP state).
- **Mechanism.** Under FE_DOWNWARD, FE_UPWARD or FE_TOWARDZERO the x86
  trig kernels are off by up to 2.4e-11 absolute and SSE2 `exp` by up to
  4400 ulp; NEON trig and the other `exp` tiers round explicitly and are
  immune. Separately, helpers do not inherit the caller's MXCSR/FPCR, so
  under a non-default rounding mode or FTZ/DAZ a PARALLEL batch mixes two
  FP states, and which elements get which depends on which thread claimed
  the piece: not reproducible run to run.
- **Evidence.** Kernel part CONFIRMED by probe. Helper state CONFIRMED by
  reading; PLAN.md already decides it ("default floating-point
  environment" as a v3.0.0 batch contract, passing state to helpers a
  v3.1 candidate). Cited so the kernel part is covered by the same
  statement.
- **Change.** Documentation for v3.0.0 (extend the contract sentence to
  VECTORIZED: tiers differ under non-default rounding). Library later.
- **Tables.** No.

### S10. Smaller correctness items

- **A failed `submit` leaves tasks holding dangling references.**
  `thread_pool.h:421`, `:523`, `:708`: chunks capture `&task`, `&reduce`,
  `&operation`. If a later `submit` throws (`bad_alloc`, or a stopped
  pool), the function unwinds while earlier chunks still run. Futures
  from `packaged_task` do not block in their destructor. `submitBatch`
  handles the same case correctly (all-or-nothing). INFERRED; rare.
  Library: wait for the submitted futures in a catch block.
- **`parallelReduce` folds `init` once per chunk and once more at the
  end** (`thread_pool.h:498-540`), so a non-identity `init` gives a
  different answer from the serial branch, and the chunk size is
  `range / (threads × 4)`, so a floating-point sum depends on the thread
  count and on `LIBSTATS_THREAD_COUNT`. CONFIRMED by reading. No `src/`
  caller. Library: document or fix the block size. **Removed in v3.0.0**
  (#284).
- **`dot_product` tails are FMA-contracted in some TUs and not others.**
  Tail is `vfmadd231sd` in the SSE2 and fallback objects, not in the AVX
  object: n = 3 gives `…d01` against `…d00`. CONFIRMED (disassembly and
  probe, K9). Library: fixed in v3.0.0, contraction is off
  project-wide.
- **`FeaturesSingleton::get` can detect twice.**
  `src/cpu_detection.cpp:83-109`: a thread that read `ptr == nullptr`
  before the winner stored it can then win the `initializing` flag (the
  winner has cleared it) and detect again; the first `Features` leaks.
  References already returned stay valid, so there is no dangling
  pointer. CONFIRMED by reading; benign. Library: `std::call_once`, as
  `SIMDState` uses, or re-check `ptr` after winning the flag.
- **Public headers branch on macros a consumer does not receive.**
  `include/libstats/platform/simd.h:58-109,136-210,256,474`
  (`SIMD_ALIGNMENT`, `double_vector_width()`, `aligned_allocator`, the
  `VectorOps` class body depend on `LIBSTATS_HAS_*`, which the library
  defines privately; the `_MSC_VER` branch derives them from the
  consumer's `/arch:`), and `parallel_execution.h:169-175,215-234`
  (above). INFERRED ODR violations; harmless today because every aligned
  load in the kernels targets an `alignas` stack buffer. Library: move
  these facts into `libstats_config.h`, the rule AGENTS.md already
  states.

### S11. `LIBSTATS_MAX_SIMD_TIER` does not cap corvus

- **Where.** `cmake/SIMDDetection.cmake:196-270` (the cap removes
  libstats tier TUs only); `src/simd_dispatch.cpp:29-36,101`
  (`vector_erf` is corvus on every x86 tier; the comment says the cap
  does not reach it); `src/math_utils.cpp` (31 `corvus::` calls),
  `src/gamma.cpp`, `src/inverse_gamma.cpp`, `src/negative_binomial.cpp`.
  In `build-clangcl-avx2/build.ninja` the corvus TUs have no `/arch:`
  flag at all: they are baseline plus Highway's own runtime dispatch.
- **Mechanism.** A capped build runs libstats' kernels at the capped
  tier and corvus at the CPU's best tier. On Z the AVX2-capped build
  therefore ran `erf` and the special functions at AVX-512 (Highway
  AVX3_ZEN4). PLAN.md uses Z's AVX2-capped bundle
  (`2026-12-14T03-38-09Z_…_sha-850e05a`) as K's direction check and as
  kAvx2's `confirm=`; for Gaussian CDF and every row whose cost is in
  corvus, that bundle is not an AVX2 measurement.
- **Affects.** Every capped build on a machine above the cap; the
  capped-tier ULP validation as well (AGENTS.md: "accuracy claims hold
  only for tiers validated on native silicon" — a capped build does not
  exercise corvus's lower tiers).
- **Evidence.** CONFIRMED. Build flags and source comment as above;
  `corvus.lib` in the capped tree contains every Highway target
  (`llvm-nm`: `N_SSE2` … `N_AVX3_ZEN4`, `N_AVX10_2`); and a probe linked
  against the capped tree prints
  `libstats level=AVX2  hwy supported=0x6000000000005bc0 best=AVX3_ZEN4`.
- **Change.** Library or build: when the cap is set, call
  `hwy::DisableTargets(...)` for the targets above it at first use
  (`initialize_performance_systems` and the dispatch-table constructor),
  or ask corvus for a cap entry point. Then say in `TABLES_V300` which
  bundles predate it.
- **Tables.** Yes for capped captures: the erf-backed and
  corvus-backed rows of Z's AVX2-capped bundle. Full-tier captures are
  unaffected.
- **Probe.** `thr/probe_hwy.cpp` (§6), linked against the capped tree:
  ```cpp
  corvus::erf(std::span<const double>{x, 8}, std::span<double>{r, 8});
  const int64_t s = hwy::SupportedTargets();
  std::printf("libstats level=%s  hwy best=%s\n",
              stats::arch::simd::SIMDPolicy::getLevelString().c_str(), hwy::TargetName(s & -s));
  ```

### S12. ClockPin placement: design hazards

Known and not repeated: the committed `ClockPin` neither places its
spinners nor holds the timed thread, which read 1.51× slow on Z and
1.45× (throughput only) on I. The working tree now places both
(`tools/bench/sustained_timing.h:444-560` `placementCpus`,
`pinThisThread`; `:680-695` `hold`; `:855-866` `pinCaller`,
`unpinCaller`; line numbers move while that work continues). The design
is right in outline: hold only while spinners run, restore for
multi-threaded cells, only from the owning thread. Hazards, most
important first:

1. **Fastest-core bias (table-biasing).** The timed thread goes on the
   last core of the highest rank, and the tree's own comment says Z's
   two rank-1 cores run the reference loops 1.4–1.5× faster than the
   other four. SCALAR and VECTORIZED cells are then timed on the fastest
   core, while a PARALLEL cell runs unplaced with helpers on every core,
   and a real caller lands on any core. VECTORIZED is under-costed
   against PARALLEL by up to the class ratio, so V→P crossovers sit too
   high. INFERRED; the ratio is the other session's reading, not
   checked here. Options: time single-threaded cells once per core class
   and record both; or pin to a median-rank core; or state that the
   table describes a caller on a preferred core.
2. **The pin is tied to live spinners.** `hold()` returns at once when
   `!active()`, and `standDown()` clears the threads, so after a
   stand-down (Z stood down on every run before placement) the caller is
   never held. On a machine with unequal cores that is the case that
   most needs holding. CONFIRMED by reading. Decide whether the caller
   hold should survive a stand-down.
3. **Linux: threads inherit the creator's affinity.** A thread created
   while the caller is held is confined to the timed CPU for its life.
   The pool is created lazily (`src/thread_pool.cpp:270-273`) and sized
   once (`:258-266`). `table_ab_bench` calls
   `initialize_performance_systems()` before it makes the pin
   (`tools/bench/table_ab_bench.cpp:240,243`); `strategy_profile` does
   not call it at all (CONFIRMED by grep), and is safe today only
   because its first pool use is a PARALLEL cell, which runs after the
   release. Any future single-threaded cell that touches the pool, or a
   reordering, silently yields a pool of workers on one CPU. Windows
   does not inherit thread affinity. Bench: call
   `initialize_performance_systems()` before constructing the pin in
   every tool, and have `pinCaller` assert the pool exists.
4. **Library state first computed under the hold.**
   `SystemCapabilities::current()` (`src/system_capabilities.cpp:26-32`)
   and CPU topology (`src/cpu_detection.cpp:344-353`) call
   `std::thread::hardware_concurrency()` on first use, which is a
   held SCALAR cell in `strategy_profile`. On glibc 2.34 that call
   counts the calling thread's affinity mask (1 while held); on 2.35 and
   later, libc++ and the MSVC STL it does not (Windows CONFIRMED in
   S13's probe; glibc INFERRED). Same remedy as item 3.
5. **Processor groups.** `placementCpus` returns nothing when there is
   more than one group, so on a machine with more than 64 logical
   processors the pin runs unplaced, with the fault the placement
   exists to remove. The report line says so. Acceptable for the
   fleet; state it as a limit.
6. **macOS has no hard affinity.** `thread_policy_set` affinity tags
   are hints and are refused on Apple silicon. The pin runs unplaced on
   K and M. On M the QoS class is the only lever (a user-interactive
   thread stays on performance cores); `callerOnEfficiencyCore()` in the
   library already treats that case. K keeps its 15–20% slow episodes;
   nothing in the placement work addresses K.

Also checked: `table_ab_bench` decides whether an AUTO cell is
single-threaded from the pool's submitted-task counter
(`tools/bench/table_ab_bench.cpp:111-125`), so an AUTO cell that goes
PARALLEL is not held beside busy spinners. Cauchy and InverseGamma
forward the caller's hint to their delegates (`src/cauchy.cpp:622`,
`src/inverse_gamma.cpp:705`), so a FORCE_VECTORIZED cell stays on one
thread.

- **Change.** Bench. **Tables.** Item 1 biases any capture taken with
  the placed pin on a machine with unequal cores; items 2–6 cost
  validity checks, not table values.
- **Probe (item 1).** Hold the thread on each physical core in turn and
  read the reference loop; a spread above the pin's 1.5% tolerance means
  the choice of core is part of the measurement.
  ```cpp
  // per_core_ref.cpp — include tools/bench/sustained_timing.h; Release; quiet machine.
  int main() {
      for (const auto& c : bench_timing::placementCpus()) {
          bench_timing::SavedAffinity saved;
          bench_timing::pinThisThread(c.cpu, &saved);
          bench_timing::busyGap(200000.0);
          std::vector<double> r, t;
          for (int i = 0; i < 2000; ++i) { r.push_back(bench_timing::refStepNs()); t.push_back(bench_timing::tputStepNs()); }
          std::printf("cpu %u rank %ld  ref %.3f  tput %.3f ns/step\n", c.cpu, c.rank,
                      bench_timing::medianOf(r), bench_timing::medianOf(t));
          bench_timing::restoreThisThread(saved);
      }
  }
  ```
- **Probe (items 3–4, Linux, on I).**
  ```cpp
  cpu_set_t one; CPU_ZERO(&one); CPU_SET(2, &one);
  pthread_setaffinity_np(pthread_self(), sizeof(one), &one);       // as pinCaller does
  std::printf("hw=%u threads=%zu\n", std::thread::hardware_concurrency(),
              stats::ThreadPool::getOptimalThreadCount());
  auto& pool = stats::ParallelUtils::getGlobalThreadPool();         // created while held
  // then run a FORCE_PARALLEL batch and read /proc/self/task/*/status Cpus_allowed_list:
  // every libstats-w* thread shows "2".
  ```

### S13. The pool's size ignores process affinity, CPU quota and processor groups

- **Where.** `src/thread_pool.cpp:242-266`
  (`std::thread::hardware_concurrency()`, read once).
- **Mechanism.** The count is the machine's logical CPUs, not the CPUs
  the process may use. Under `start /affinity`, `taskset` with libc++,
  a container CPU quota (`cpu.max`) or a job-object rate limit, the pool
  has more runnable threads than CPUs; `kJoinBound`'s yield loop and
  every helper wake then contend. With more than 64 logical processors
  on Windows 10 or Server 2019 the threads stay in one group while the
  count covers all groups (INFERRED). `LIBSTATS_THREAD_COUNT` is the
  only remedy and is read once.
- **Affects.** All platforms; containers and affinity-restricted runs.
  Bench: a capture started under an affinity mask measures an
  oversubscribed pool.
- **Evidence.** CONFIRMED on Z: `start /affinity 3 probe_thr.exe` prints
  `threads=12 hw=12`. Quotas and groups INFERRED.
- **Change.** Library: count the process's CPUs
  (`GetProcessAffinityMask` popcount within one group; `sched_getaffinity`
  on Linux; the cgroup `cpu.max` quota where present). Bench: record the
  process affinity in the bundle metadata and refuse a restricted one.
- **Tables.** Only a capture taken under a restricted mask.
- **Probe.** `cmd /c "start /affinity 3 /wait /b probe_thr.exe"`; first
  line.

### S14. Kernel-body performance hazards (not measured)

- AVX and AVX2 `log` convert the exponent through memory with four
  scalar conversions (`src/simd_avx.cpp:360-372`,
  `src/simd_avx2.cpp:344-353`); SSE2 already does it in registers.
- AVX `pow` calls the 4-element `log` and `exp` kernels once per vector;
  AVX-512 `pow_elementwise` drops to 4-wide non-FMA AVX; AVX-512 and NEON
  `vector_pow` make three passes over the output.
- Every kernel re-checks `supports_*()` on entry (one atomic load and a
  branch; small, and redundant after dispatch).
- CONFIRMED by reading. Library. **Tables.** `log` on kAvx and kAvx2 rows
  if changed. Probe: `elementary_bench` on `log` before and after, on K
  and I.

### S15. `ThreadScratch` keeps the largest buffer for the thread's life

- **Where.** `src/batch_scratch.h:46-82`; users `src/cauchy.cpp:617`,
  `src/inverse_gamma.cpp:693`.
- **Mechanism.** The per-thread vector grows to the largest count seen
  and is never released: one Cauchy LogPDF call on 100 million elements
  leaves 800 MB with that thread until it exits. Adds to F10 (placement)
  a retention cost. CONFIRMED by reading. Library: cap the retained size
  (free above a few MiB on destruction) or chunk the delegate call with
  the dispatch decision taken once on the full count.
- **Tables.** No.

### S16. Process exit with a batch in flight (Windows DLL)

- **Where.** `src/thread_pool.cpp:84-97`, `:270-273`.
- **Mechanism.** With `stats.dll`, the pool's destructor runs at process
  exit after Windows has ended the other threads. A worker ended while
  it held `queueMutex_` (inside the pop, a few instructions) leaves the
  lock held, and `~ThreadPool` then waits on it for ever. Idle workers
  wait on the condition variable with the lock released, so this needs
  `exit()` called while a batch runs. INFERRED; rare. The `FreeLibrary`
  case is closed: PLAN.md's 2026-12-12 test showed the module stays
  mapped while its threads live.
- **Change.** None recommended beyond a sentence in the release
  documents; a public shutdown would close it.
- **Tables.** No.

### S17. Stale comments

`include/libstats/platform/simd.h:640-643` (public `vector_cos` doc
still describes the retired Taylor kernel and a 1e-10 error);
`src/simd_sse2.cpp:414-417`; `src/simd_avx2.cpp:186-188`;
`src/simd_avx512.cpp:35,154-162`.
`avx512_exp_data.inc` and `neon_log_data.inc` are used only by `tools/`.
CONFIRMED by reading.

## 4. Checked and found clean

- **PARALLEL equals VECTORIZED bit for bit.** Seven rows × three sizes
  (4096, 70,006, 200,003) × two tiers: 0 differing elements (probe).
  The slice design guarantees it: pieces start on multiples of 64, a
  remainder is folded into the last call, and no call falls below the
  SIMD minimum (`include/libstats/platform/slice_ranges.h`,
  `src/thread_pool.cpp:332-347`, `src/batch_scratch.h:24-39`).
- **`runSliceJob`** (`src/thread_pool.cpp:308-425`): the completion
  notify takes the job mutex, so the waiter cannot miss it; a helper
  that wakes late finds every element claimed and touches only `next`;
  the job is kept alive by the tasks' `shared_ptr`; an exception is
  recorded before its piece counts as done; `submitBatch` is
  all-or-nothing. Nested use from a worker cannot deadlock, because the
  caller can claim every piece itself, and it skips the late join there.
- **`test_pool_unload_windows` "disabled".** Only the auto-registered
  bare test name is disabled (`tests/CMakeLists.txt:338`), because the
  executable needs arguments; the four real cases
  (`_shared`, `_static`, each with `_control`) are registered and run.
- **CPU detection** (`src/cpu_detection.cpp:440-530`): AVX needs OSXSAVE
  and XCR0 bits 1–2; AVX-512 needs XCR0 0xE6; AVX2, FMA and the AVX-512
  subsets are read only under those. A hypervisor or OS that hides the
  state disables the tier. (macOS enables AVX-512 state on first use, so
  an Intel Mac with AVX-512 reads as AVX2: slower, not wrong. INFERRED;
  no such machine.)
- **Dispatch-table initialisation**: a function-local static
  (`src/simd_dispatch.cpp:165-168`), thread-safe by the language rule.
  `SIMDState` uses `call_once`; `refreshCache` re-runs detection with
  atomic stores and cannot tear.
- **Cap consistency inside libstats**: `makeDispatchTable`,
  `get_active_simd_level`, `SIMDState::initialize` and
  `detectBestLevel` apply the same `#ifdef` and feature gates, so the
  threshold table and the kernels always agree. (`best_simd_level()` and
  `optimal_double_width()` in `cpu_detection.cpp` are cap-unaware; they
  feed only reporting and alignment hints.)
- **Static destruction order**: the pool (function-local static, built
  during `main`) is destroyed, and its workers joined, before the
  feature cache (namespace-scope static), so no worker reads freed
  features.
- **Two-object locking**: copy and move assignment and `operator==` take
  both `cache_mutex_` with `std::lock` (all 27 distribution source files
  use the idiom). InverseGamma holds its own lock across the delegate batch;
  helpers take only the delegate's lock, in the setters' order.
- **Kernels** (K-audit): no read or write past the end for n = 0…41 on
  every x86 tier under a guard page; in-place `exp`, `log`, `cos`, `sin`
  and the arithmetic ops match out-of-place; special values match libm
  in class and within 4 ulp; `exp` and `log` constants are identical
  across the four x86 files; SSE2 = AVX and AVX2 = AVX-512 bit for bit
  on 65,536 points each; no `size_t` underflow in loop bounds;
  `simd_avx.cpp.obj` contains no FMA, AVX2 integer or 512-bit
  instruction in either tree.

## 5. Not checked

- No timing; no run of the repository's test suites; neither build tree
  rebuilt; no `build-audit2` tree was needed.
- NEON at run time, and every K, I and M object: no ARM host and no
  objects here. NEON findings are from reading.
- GCC, AppleClang and cl.exe objects (`build-msvc` was not inspected).
- Execution on a pre-AVX, AVX-only or F-only CPU (S5, S6 faults are
  inferred from instructions).
- The GCD, Windows thread-pool, OpenMP and pthreads backends of
  `parallel_execution.h` beyond `safe_for_each`'s gate and the pthreads
  `for_each`; the `safe_*` wrappers have one `src/` caller (S8).
- ThreadSanitizer: CI runs it (PLAN.md, run 50700768804); not rerun.
- Concurrent setter against batch reader races inside individual
  distributions (`atomicParamsValid_` fast paths): the lock structure
  was read in Gaussian only.
- The discrete distributions' batch loops, the samplers and RNG state.
- corvus and Highway internals, except corvus's compile flags (S11).
- `tools/bench` programs other than `sustained_timing.h`,
  `table_ab_bench.cpp` (pin classification only) and
  `strategy_profile.cpp` (pin and init order only).
- The final form of the ClockPin placement code: it changed during the
  audit; S12 describes the design as read at about 21:40 local.

## 6. What was built and run

All under
`C:\Users\gdwol\AppData\Local\Temp\claude\s\107887156809\scratchpad\audit2\`.
Correctness only; nothing was timed.

- `thr\probe_thr.cpp` → `probe_thr.exe` (links `build-clangcl`) and
  `probe_thr_avx2.exe` (links `build-clangcl-avx2`), clang-cl `/O2`.
  Outputs `out_avx512.txt`, `out_avx2.txt` (S4, S8, §4),
  `out_nested.txt` (S3; run as `probe_thr.exe nested`),
  `out_affinity3.txt` (S13).
- `thr\probe_hwy.cpp` → `probe_hwy_avx2.exe` (links `build-clangcl-avx2`),
  output `out_hwy.txt` (S11).
- `kernels\probe.cpp`, `kernels\probe2.cpp` → `probe_out.txt`,
  `probe2_out.txt`: tier kernels called by mangled name; bit identity,
  in-place, special values, pow, guard pages, `logSumExp`, rounding
  modes (S1, S2, S4, S7, S9, S10).
- `kernels\isa.py`: an `llvm-objdump` instruction classifier, run over
  the SIMD objects of both trees (S5, S6). The counts for
  `cpu_detection`, `simd_dispatch` and `thread_pool` in S5 come from a
  plain `llvm-objdump -d` and `grep`.
- `kernels\FINDINGS.md`: the kernel audit in full (K1–K12).
