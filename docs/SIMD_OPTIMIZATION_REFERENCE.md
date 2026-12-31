# SIMD Optimization Reference

This document records SIMD design decisions for libstats v2.x.

## Current status

Resolved work from v1.4.0 through v2.5.0:

- `vector_cos` across SSE2, AVX, AVX2, NEON, and AVX-512
- AVX2+FMA native `vector_exp`, `vector_log`, and `vector_cos`
- high-accuracy x86 `vector_erf` based on musl-style rational polynomial regions
- NEON native `vector_exp`, `vector_log`, and table-based `vector_erf`
- AVX-512 native `vector_exp`, `vector_log`, `vector_erf`, and `vector_cos`
- dispatch costs measured per architecture, distribution and operation
- v2.4.0: all four threshold tables (kAvx512/kAvx2/kAvx/kNeon) re-measured
  with sustained crossovers after the parallelForSlices fork repair (#143);
  kAvx measured for the first time via a `LIBSTATS_MAX_SIMD_TIER=AVX`
  capped build
- v2.5.0: `vector_log1p` and `vector_expm1` (`src/simd_dispatch.cpp`), built
  on the dispatched `vector_log`/`vector_exp`, so every tier has them; kept
  only where they win (Gamma, Beta, Pareto, Weibull batch paths). von Mises
  batch PDF/LogPDF use `vector_sin`. clang-cl builds the Windows performance
  path with cl.exe's `/arch:` flags; see "MSVC vectorization limits" below.
- v2.5.0 dispatch: below ParallelUtils' fork threshold PARALLEL runs the
  batch (VECTORIZED) kernel, not a serial scalar loop (ee11e62), and
  `parallelForSlices` folds a partial last slice into the one before it, so
  every strategy returns VECTORIZED's bits (045acd9, #191). On 2026-10-14
  `scripts/derive_threshold_rows.py` re-derived all four tables from the
  three-run `strategy_profile --large` bundles at code head d1adc95 (`data/profiles/dispatcher/`); a
  back-to-back A/B with `tools/bench/table_ab_bench.cpp` then settled the kNeon,
  kAvx512, kAvx2 and kAvx rows (580b7f7, bb9ac0b, 6c149f1, 4c3a133). Evidence and numbers:
  `SIMD_BENCHMARK_RESULTS.md` §v2.5.0.
- v3.0.0 dispatch: `kAvx` re-derived on 2026-11-21 from a native capture on
  the Ivy Bridge machine (AVX, no FMA), replacing the capped Kaby Lake
  build's values: 27 values, all earlier. On that machine PARALLEL is still
  behind VECTORIZED at the 4096 fork value on 37 of 81 rows, so a measured
  6144 is encoded as 6144 (#291). `SIMD_BENCHMARK_RESULTS.md` §v3.0.0.
- v3.0.0 pool: a PARALLEL batch is one job with claimed pieces and a work
  floor (`PARALLEL_BATCH_PROCESSING_GUIDE.md`, "How a PARALLEL batch runs").
  The floor reads a per-tier table of each row's VECTORIZED cost per element
  (`kNeonCost`, `kAvxCost`, `kAvx2Cost`, `kAvx512Cost` in
  `dispatch_thresholds.h`; SSE2 and no-SIMD builds read `kAvxCost`). The
  costs are provisional, taken from the dispatcher bundles captured before
  the pool change: the release capture replaces them.
- v3.0.0 dispatch by work: `AUTO` compares count × cost per element with
  `kParallelWorkNs` (#307, #353; `PARALLEL_BATCH_PROCESSING_GUIDE.md`,
  "Strategy selection"). The crossover tables the entries above describe,
  and the tools that derived them, are gone; the shipped ones are in tag
  v2.5.1.

Which `simd_*.cpp` files compile for each tier, and how
`LIBSTATS_MAX_SIMD_TIER` caps them, is in `cmake/SIMDDetection.cmake`
(`apply_simd_tier_cap`).

## Active SIMD tiers

| Tier | Typical machines | Notes |
|---|---|---|
| SSE2/AVX/AVX2+FMA | Intel Haswell/Kaby Lake and newer | primary x86 macOS baseline |
| NEON | Apple Silicon | M1 validation path |
| AVX-512 | AMD Zen 4 / supported Intel | Windows validation path |

## Kernel design decisions

- **No alignment requirement on caller data.** Every load and store of a
  caller buffer is unaligned (`loadu`/`storeu`); aligned operations are used
  only on internal `alignas` locals.
- **Native-tier validation.** `LIBSTATS_MAX_SIMD_TIER` caps the highest
  compiled x86 tier so a lower tier can run natively on capable hardware
  ("CMake options" in `BUILD_SYSTEM_GUIDE.md`). The first-ever native SSE2
  run exposed #74, which had stayed invisible under Rosetta for years.
- **Gather against polynomial is settled** (#33, `SIMD_BENCHMARK_RESULTS.md`):
  x86 hardware gather costs too much to beat a polynomial; on NEON a table
  lookup is nearly free. Table kernels are a NEON technique here, not an x86
  one.

## Detecting dispatch miscalibration from outside

`scripts/PROFILING_METHOD.md` is the calibration procedure. A throughput sweep over a dense size grid, for example through a language binding, is a faster signal. The crossover tables this section used to tune are gone (tag v2.5.1 has them, and this section's worked examples); what the sweeps taught still applies to dispatch by work.

### A trough where AUTO goes parallel

If a row's cost is too high, or the tier's work figure too low, AUTO goes parallel before the wake is paid for, and throughput drops at exactly that size and recovers as the batch grows. Compare `AUTO` with `FORCE_VECTORIZED` at the trough:

- **AUTO slower:** a dispatch effect. Measure the row's cost again first; the figure serves every row of the tier.
- **Both slow:** a cache boundary, which no dispatch choice removes. The input and output together leave L1 at about 4,096 doubles on the M1 (64 KB) and L2 at about 50,000 on Zen 4.

A trough also moves with the cost or the figure; a cache boundary stays where it is.

### The secretly-serial parallel path signature (v2.4.0)

If forced-PARALLEL timings match VECTORIZED at every batch size, to less than the noise, the parallel path never forked, and nothing measured on it says anything about PARALLEL. The v2.4.0 instance (#143): 18 sliced batch sites passed slice COUNTS (~N/1024) to element-denominated `parallelFor` gates, so PARALLEL ran serial below ~8.4M elements. Check for this FIRST when profiling. `dispatch_model_bench` prints the helpers each cell woke, which shows it directly.

### Memory-bound kernels

A kernel can vectorise well and still lose under a real fork, because it waits for memory and more threads add no bandwidth. Dispatch by work does not see this: a cost per element says how long the work takes, not whether it divides. In v2.4.0 Beta PDF/LogPDF and the von Mises batch CDF were such kernels; rewriting them removed the full-array sweeps behind it. The AUTO check (`scripts/dispatch_model_run.py`) finds such a row: AUTO loses to VECTORIZED at every size above the figure.

---

## Cache hierarchy effects on batch throughput

AVX-512's higher per-element throughput means the working set grows faster than on AVX2 machines. The L2→L3 and L3→DRAM transitions are therefore more visible in fine-grained throughput sweeps.

Zen4 (Ryzen 7 7445HS) cache topology:
- L2: ~1MB per core (effective user-data capacity ~800KB)
- L3: 16MB shared
- DRAM: DDR5

Observed thresholds in the v2.0.2 benchmark sweep (two-array footprint = input + output):

| Transition | Two-array size | Approx N (doubles) | Typical throughput drop |
|---|---|---|---|
| L2 → L3 | ~800KB | ~50k | 30–60% for compute-bound distributions |
| L3 → DRAM | ~16MB | ~1M | 30–70% for compute-bound distributions |

The L2 boundary is architecture-specific and must not be assumed to hold on AVX2 (Kaby Lake) or NEON (M1). Throughput comparisons across architectures should be made at sizes that fit in each machine's L2 to avoid confounding compute throughput with memory bandwidth.

---

## Cross-architecture accuracy differences

### Bessel functions and the special-function engine

Since v3.0.0 every special function — the Bessel I₀/I₁ pair behind von Mises,
erf and its inverses, lgamma/lbeta, digamma/trigamma, the incomplete
gamma/beta functions and their inverses — is a corvus kernel (max 1 ULP on
every SIMD tier, corvus `docs/ACCURACY.md`). corvus dispatches on its own
CPUID, so these no longer differ between compilers or between libstats' SIMD
tiers. The two-tier `std::cyl_bessel_i` / A&S arrangement of
`include/libstats/core/bessel.h` and `LIBSTATS_HAS_CXX17_BESSEL` are gone; the
helpers that header declares are defined in `src/math_utils.cpp` over corvus.
`vector_erf` is corvus on x86; `vector_exp`, `vector_log`, `vector_cos` and
`vector_sin` stay libstats' own tier kernels (the corvus routing of the
elementary family was tried on the adoption branch and reverted for
throughput, see `CHANGELOG.md`).

### Implication for VonMises accuracy

Up to v2.4.1, VonMises PDF and LogPDF accuracy differed between MSVC and
AppleClang builds because the normalisation constant `log(2π·I₀(κ))` came from
different Bessel tiers (~1 ULP on Tier 1, ~2×10⁻⁹–3×10⁻⁹ on Tier 2 at the
time).

From v2.5.0 the density no longer depends on the tier. Scalar and batch
PDF/LogPDF evaluate log f = −2κ·sin²(t/2) − log(2π·I₀(κ)·e^−κ), t = x − μ,
without the κ·cos t − log I₀(κ) cancellation. The scaled normaliser
I₀(κ)·e^−κ comes from a trapezoid rule on its periodic integral up to κ = 1000
and from the Hankel series above (`src/von_mises.cpp`, `updateCacheUnsafe`).
The batch kernel is `shift_scale(−μ, ½)`, `vector_sin`, then
`square_affine(−2κ, −log scaled normaliser)`. The Bessel helpers in `bessel.h` still
serve the circular moments. Per-ISA figures are in the generated blocks of
`docs/ACCURACY_CHARACTERIZATION.md`; the AVX-512, AVX2 and NEON blocks give
identical von Mises rows (pdf max_rel 1.724e-12, logpdf 7.312e-15).

The `vector_cos`/`vector_sin` implementations are the clean-room quadrant-reduction kernel of #95 on every tier (shared `trig_cleanroom_data.inc`, max 1 ULP), so AVX2 and AVX-512 remain algorithmically identical.

### Scipy version independence

All other distributions (Gaussian, Exponential, Laplace, Gamma, etc.) produce bit-identical or near-identical accuracy results across Zen4 and Kaby Lake with the same scipy version. The earlier VonMises difference was not a scipy artefact: upgrading scipy 1.17.1 to 1.18.0 on Zen4 left its accuracy unchanged.

---

## Known structural performance ceilings

These distributions have throughput limitations that are inherent to their algorithms, not to dispatch thresholds or SIMD kernel quality:

### VonMises CDF

The CDF has no closed form. Historically a scalar integration loop (~200–900k elem/s vs scipy's ~30–50M/s Cephes quadrature — the numbers in the tables above date from that era). v2.3.0 (#51) shipped a cached Bessel-series CDF for κ ≤ 1000 with a wrapped-normal fallback above, whose batch path was memory-bound (#111).

From v2.5.0 (96b157f, closing #111) the CDF is a quadrature in w = κ(1 − cos θ): a short Gauss–Legendre rule for the central mass within ¼ of the median, and beyond it the tail mass by a Watson-lemma series or Gauss–Legendre (`src/von_mises.cpp`). It is exact to κ = 1e20; above that it takes the normal limit Φ(2√κ·sin(t/2)). The Bessel series and the wrapped-normal fallback are gone. The batch CDF evaluates per element on one snapshot, at a fixed cost per element: one central-mass rule (6–12 `exp`) or one tail evaluation. Its 2026-10-14 dispatch rows are 2048 (`kNeon`), 4096 (`kAvx`, `kAvx2`) and 8192 (`kAvx512`).

### Cauchy CDF

Only Cauchy LogPDF (and sampling) delegate to StudentT(ν=1); the PDF is its own kernel, and the CDF has been the closed-form arctan since #48 (v2.3.0) — one `std::atan` per element, ~2 ULP. The sub-unity scipy ratios in the tables above predate that change; #109 (closed 2026-09-04) retired the matching stale dispatch rows with measured values.

### Binomial CDF and PDF

Binomial PMF evaluates `detail::binomial_log_pmf` per element in a scalar loop, without the n·log n cancellation of the lgamma form (#172). There is no SIMD log-gamma primitive (`vector_lgamma` is deferred). Binomial CDF is the regularised incomplete beta, `detail::beta_i_pair` (`src/binomial.cpp`), as in scipy. Both paths are scalar per element; the ~5–16M elements/second ceiling measured for the older PMF-summation CDF (#52) predates both changes.

---

## Batch kernels

A distribution's own arithmetic (scale, square, add a constant, settle the
support) runs in the kernels of `src/batch_kernels.h`. Each is written once, in
`src/batch_kernels.inc`, over a small vector wrapper, and every tier's file
includes that source; `batchKernels()` returns the table of the tier that
`VectorOps` uses. A plain loop in a distribution's file would be compiled for the
baseline only: in a portable build Discrete was 8× slower than native that way.

The header states the rules for a kernel. Three have a cost behind them:

- **Settle the support in the same pass, by a select.** A second pass that
  patches results branches per element (#361): in a portable build Uniform CDF
  took 1.4× longer on random inputs than on sorted ones. It now takes the same.
- **Edge values are run-time parameters.** A constant in a select becomes a
  masked load, about 12× slow while its page is unmapped (M1 in
  `PERFORMANCE_MEASUREMENT_AUDIT.md`). `test_no_masked_constants` checks the
  AVX-512 object.
- **An out-of-support element must not give `exp` −∞.** The result underflows,
  and a batch with a quarter of such elements ran up to 1.6× slower. Give `exp`
  a 0 there and settle its result.

`gamma_finish` and `add_reciprocal_correction` need a fused multiply-add, so
they are null on SSE2, AVX and the fallback, and the caller runs its scalar form.
`test_batch_kernels` compares every kernel with the scalar table, at every count
and position. Evidence: `docs/bench-evidence/2026-12-28-Z-batch-kernels/`.

## MSVC vectorization limits

Evidence: `docs/bench-evidence/2026-10-05-zen4-msvc-vs-clangcl/README.md`
(Zen 4, MSVC 19.51 against clang-cl 22.1.3). The Windows benchmark and threshold
captures (`kAvx512`) come from clang-cl; cl.exe is the
correctness build.

- **No loop around an inner loop.** cl.exe does not vectorize a loop whose
  body contains another loop (C5002, reason 1106). `log1pmx_series`' Horner
  loop over a coefficient array kept the Beta and Gamma Stirling batch
  densities scalar under MSVC, 2.9–4.0× slower per element than clang-cl at
  n = 1e4, until 998d985
  wrote the Horner out (`include/libstats/core/math_utils.h`). Clang unrolls
  the inner loop and vectorizes either form.
- **No select it cannot blend.** `vector_expm1`'s |x| < ½ select gives reason
  1100 in every form tried, which kept the Pareto and Weibull batch CDFs scalar
  under MSVC. Since 2026-12-28 it is a batch kernel, written with intrinsics.
- **No FMA contraction.** MSVC emits no FMAs from `a*b + c`. Since v3.0.0
  neither does any other compiler here: contraction is off project-wide
  (`AGENTS.md`, "FP-contraction rule").

To check a loop, build the TU with `/Qvec-report:2` and read the C5001
(vectorized) and C5002 (not vectorized, with reason) lines; the reason codes
are in Microsoft's "Vectorizer and parallelizer messages" page.

---

## Deferred work

### SVE

Deferred. No validation hardware in the project ecosystem.

### SSE4.1 tier

Deferred. The v2.x macOS x86 baseline effectively has SSE4.1, but Linux x86 CI still benefits from a simple SSE2 fallback. The SSE2 magic-number workaround is adequate, and a dedicated SSE4.1 tier adds maintenance cost for small benefit.

## Validation tools

```bash
./build/tools/system_inspector --quick
./build/tools/simd_verification
```

`simd_verification` reports correctness and per-operation geometric mean speedups. Do not compare raw timing numbers across architectures.

## References

- SLEEF: vector exp/log/cos approximation inspiration
- musl libc: high-accuracy erf rational approximation inspiration
- Agner Fog optimisation manuals: SIMD and instruction-level performance guidance
