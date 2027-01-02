# SIMD Benchmark Results

This document records SIMD benchmark results for libstats. Treat older sections as historical baselines, not current release targets.

## v2.x validation targets

Current release validation targets:

| Machine class | SIMD | Validation goal |
|---|---|---|
| Intel Kaby Lake | AVX2+FMA | correctness + `simd_verification` |
| Intel Kaby Lake (capped build) | AVX via `LIBSTATS_MAX_SIMD_TIER=AVX` | correctness + threshold profiling |
| Intel Ivy Bridge | AVX, native (no AVX2, no FMA) | correctness + `simd_verification` + `kAvx` threshold profiling |
| Apple Silicon M1 | NEON | correctness + `simd_verification` |
| AMD Zen 4 | AVX-512 | correctness + `simd_verification` |

Record new release measurements here after each real-machine validation pass.

## v3.0.0 `kAvx` on native AVX silicon (2026-11-21, #291)

Ivy Bridge i7-3820QM (4C/8T; AVX, no AVX2, no FMA), Linux, GCC 13.3, at the
corvus-adoption head (code `e890dec`). Every earlier AVX figure in this
document is from a Kaby Lake build capped with `LIBSTATS_MAX_SIMD_TIER=AVX`,
which runs AVX code on an AVX2-era core. Source bundle:
`data/profiles/dispatcher/2026-11-21T21-09-06Z_linux-x86_64_…_sha-cfbb992/`
(quiet; three `strategy_profile --large` runs, `simd_verification` 70 of 70).

**Dispatch table.** `kAvx` re-derived from that bundle: 27 values across 19
distributions, every one earlier than the capped build's (most LogPDF rows 25k–50k →
6144–8192). PARALLEL is behind VECTORIZED at the 4096 fork value on 37 of 81
rows, so a measured 6144 is encoded as 6144. A loaded
`tools/bench/table_ab_bench.cpp` A/B held 26 of the rule's 30 values, moved
Exponential CDF to 8192 and kept Rayleigh CDF and InverseGamma PDF/LogPDF.
Evidence and the per-row numbers:
`docs/bench-evidence/2026-11-21-ivybridge-threshold-rows/README.md`.

**Forced-strategy parallel speedup over VECTORIZED at N = 2M**, the method
of the v2.4.0 table below (ratio VECTORIZED/PARALLEL, range over the three
runs). The capped column is repeated from that table and is v2.4.0 code, so
the two columns differ in code as well as silicon:

| Distribution / Op | Ivy Bridge AVX (native, v3.0.0) | Kaby Lake AVX (capped, v2.4.0) |
|---|---|---|
| Gamma PDF | 4.0–5.0× | 4.9–5.2× |
| Gamma LogPDF | 3.6–5.4× | 4.7–6.3× |
| LogNormal CDF | 3.6× | 4.1–4.2× |
| FisherF CDF | 3.8–3.9× | 3.4–3.9× |
| InverseGamma CDF | 3.8–3.9× | 3.1–3.4× |
| TruncatedNormal CDF | 3.9–4.1× | 4.0–4.1× |
| Gumbel PDF | 3.7–4.3× | 2.4–2.6× |
| Logistic PDF | 3.9–4.9× | 1.7–1.8× |
| HalfNormal CDF | 3.2–3.9× | 1.9–2.1× |
| Beta PDF | 3.7–4.7× | **0.82–0.89×** |
| Beta LogPDF | 4.0–5.0× | **0.70×** |

Beta PDF/LogPDF no longer lose under a fork, as on every tier since
v2.5.0. InverseGamma PDF and LogPDF are the exception on this
machine, 1.27× and 1.31×: a serial fixup loop after the Gamma delegate
bounds them.

**Vector speedup over the scalar loop** at 4,096 elements on one thread, from
the capture of 2026-12-19 (`ee154c8`, three spaced runs;
`scripts/vector_speedup_table.py`). The scalar loop calls the one-value function
for each element, so the ratio includes what those calls cost. The largest ratio
of the three runs is within 1.02× of the smallest at the median row, 1.33× at the
worst. This replaces a table from `simd_verification`, whose ratios do not repeat.
I's step 7 capture replaces it in turn: the kernels have changed since.

| Distribution | PDF | LogPDF | CDF |
|---|---|---|---|
| Uniform | 20.8× | 20.0× | 5.5× |
| Gaussian | 5.2× | 11.2× | 2.2× |
| Exponential | 5.2× | 7.8× | 2.8× |
| Discrete | 3.8× | 3.9× | 6.5× |
| Poisson | 1.6× | 1.8× | 1.6× |
| Gamma | 3.4× | 3.3× | 1.4× |
| StudentT | 3.6× | 3.5× | 8.5× |
| Beta | 2.9× | 3.0× | 1.6× |
| ChiSquared | 3.4× | 3.3× | 1.5× |
| LogNormal | 3.6× | 4.4× | 2.6× |
| Pareto | 3.8× | 4.1× | 2.8× |
| Weibull | 3.4× | 3.4× | 3.1× |
| Rayleigh | 3.2× | 3.2× | 2.2× |
| VonMises | 4.1× | 4.6× | 1.1× |
| Binomial | 1.1× | 1.1× | 2.0× |
| NegBinomial | 1.3× | 1.2× | 2.0× |
| Geometric | 1.3× | 1.3× | 2.1× |
| Laplace | 3.2× | 5.6× | 2.2× |
| Cauchy | 6.1× | 3.7× | 1.9× |
| Logistic | 3.5× | 3.3× | 3.2× |
| Gumbel | 3.6× | 3.8× | 3.7× |
| HalfNormal | 4.5× | 7.4× | 4.1× |
| TruncatedNormal | 3.0× | 3.9× | 1.4× |
| Bernoulli | 1.6× | 1.9× | 3.9× |
| Erlang | 3.4× | 3.3× | 1.5× |
| FisherF | 1.3× | 1.4× | 1.7× |
| InverseGamma | 1.3× | 1.4× | 1.5× |

## v2.5.0 dispatch table re-derivation (2026-10-14/15)

`scripts/derive_threshold_rows.py` re-derived every row of `kNeon`, `kAvx`,
`kAvx2` and `kAvx512` from three-run `strategy_profile --large`
bundles at code head d1adc95 (`data/profiles/dispatcher/`: Kaby Lake
`2026-10-13T*_darwin-x86_64_*`, Zen 4 `2026-10-14T0*_windows-x86_64_*`, M1
`2026-10-14T04-39-37Z_darwin-arm64_*`). `tools/bench/table_ab_bench.cpp`
then timed AUTO against forced VECTORIZED and PARALLEL for all 27
distributions at ten sizes, old table against new, ABAB (M1 under load, Zen 4 mostly quiet). AUTO rows more than 1.25× behind their best forced strategy:

| Table | Machine | Before → after | Commits | Evidence |
|---|---|---|---|---|
| `kNeon` | M1 | 202 → 24 (580b7f7); 13 → 9 after eight one-step rows (bb9ac0b) | 580b7f7, bb9ac0b | `docs/bench-evidence/2026-10-14-m1-threshold-rows/AB_RESULTS.md` |
| `kAvx512` | Zen 4 | 208 → 5 (five rounds) | 6c149f1 | `docs/bench-evidence/2026-10-15-zen4-threshold-rows/README.md` |
| `kAvx2`, `kAvx` | Kaby Lake (AVX2; capped AVX and SSE2 trees) | 158 → 2, 146 → 2, 173 → 17 (three rounds; 15 values on 13 rows) | 4c3a133 | `docs/bench-evidence/2026-10-15-kabylake-threshold-rows/README.md` |

Zen 4's capped builds had checked `kAvx2` and `kAvx` for direction first
(196 → 46 and 164 → 31; the Zen 4 README). Kaby Lake's AUTO goes
multi-threaded through WORK_STEALING, which beats PARALLEL below the
profiled crossover; the rows stay PARALLEL-optimal because the tables serve
Linux and Windows too (see the Kaby Lake README). Two code changes
underlie the rows:
PARALLEL below the fork threshold runs the VECTORIZED kernel (ee11e62; the Zen 4
captures at that code are in `docs/bench-evidence/2026-10-06-zen4-clangcl-ee11e62-r8/`),
and every strategy returns VECTORIZED's bits (045acd9, #191).

## v2.4.0 dispatch recalibration measurements (2026-09-03/04)

Forced-strategy parallel speedup over VECTORIZED at N = 2M
(median-of-timings ratio VECTORIZED/PARALLEL from `strategy_profile
--large`, three quiet runs per tier; ranges span the three runs), taken
during the post-parallelForSlices-repair recalibration (#143 and the
machine legs). Values below 1.0 mean a real fork LOSES — those rows were
encoded NEVER. Source bundles under `data/profiles/dispatcher/`
(2026-09-04T02-36-22Z Kaby Lake, T04-22-28Z M1, T23-51-14Z capped AVX);
Zen 4 figures are from the PR #143 record (no bundle checked in).

| Distribution / Op | Zen 4 AVX-512 | Kaby Lake AVX2 | Kaby Lake AVX (capped) | M1 NEON |
|---|---|---|---|---|
| Gamma PDF | 7.5× | 5.3–5.4× | 4.9–5.2× | 4.9–5.5× |
| Gamma LogPDF | 8.4× | 5.9–6.0× | 4.7–6.3× | 4.4–5.6× |
| LogNormal CDF | 6.5× | 3.3–4.2× | 4.1–4.2× | 4.7–5.2× |
| FisherF CDF | 6.3× | 3.6–3.7× | 3.4–3.9× | 5.3–5.4× |
| InverseGamma CDF | 6.4× | 2.7–3.0× | 3.1–3.4× | 5.4–5.5× |
| TruncatedNormal CDF | — | 3.1–3.6× | 4.0–4.1× | 4.3–4.5× |
| Gumbel PDF | — | 1.9–2.0× | 2.4–2.6× | 2.6–2.9× |
| Logistic PDF | — | 1.5× | 1.7–1.8× | 2.2–2.4× |
| HalfNormal CDF | — | 1.3–1.6× | 1.9–2.1× | **0.84×** |
| Beta PDF | **0.80–0.87×** | **0.73×** | **0.82–0.89×** | **0.79×** |
| Beta LogPDF | **0.80–0.87×** | **0.65×** | **0.70×** | **0.76–0.92×** |

Two findings these numbers carry:

- **Beta PDF/LogPDF loses under a real fork on every measured tier** —
  memory-bound kernels do not amortise the fork; encoded NEVER
  everywhere (von Mises CDF is the same class, #111/#144).
- **HalfNormal CDF inverts by kernel economics, not defect**: NEON's
  `vector_erf` (~2.2 ns/elem) is too fast for 8 cores to beat; the ~5×
  slower x86 `vector_erf` leaves parallel a 1.3–2.1× win. Mechanism
  recorded at the kNeon table row; cross-repo follow-up corvus#37.

Superseded 2026-10-14: no table encodes these rows NEVER now. Beta
PDF/LogPDF are 8192/10000 (`kNeon`), 4096/25000 (`kAvx`), 4096/8192
(`kAvx2`), 8192/8192 (`kAvx512`); von Mises CDF, now a fixed-cost
quadrature (96b157f), is 2048/4096/4096/8192; HalfNormal CDF on `kNeon` is
75000.

## v2.0.2 scipy comparison benchmark

Cross-library throughput and accuracy comparison run via `pylibstats/benchmarks/scipy_comparison.py` (pylibstats v0.3.2, scipy 1.18.0, numpy 2.4.4). Results capture the state after the v2.0.2 threshold recalibration.

### Machines

| Machine | CPU | SIMD | OS | Python |
|---|---|---|---|---|
| Asus TUF A16 | AMD Ryzen 7 7445HS (Zen 4) | AVX-512 | Windows 11 | 3.12.10 |
| MacBook Pro 14,1 (2017) | Intel Core i7-7820HQ (Kaby Lake) | AVX2+FMA | macOS Ventura | 3.14.6 |

### Peak throughput highlights (pylibstats absolute, at optimal batch size)

| Distribution / Op | Zen4 AVX-512 | Kaby Lake AVX2+FMA | Zen4 peak N |
|---|---|---|---|
| Exponential log_PDF | 2.2G/s | 490M/s | 30k |
| Uniform log_PDF | 1.5G/s | 1.1G/s | 20–30k |
| Gaussian log_PDF | 2.1G/s | 760M/s | 25k |
| Exponential PDF | 993M/s | 303M/s | 30k |
| Uniform PDF | 1.5G/s | 966M/s | 20–30k |

All peak measurements were taken at sizes below the L2→L3 boundary (~50k elements on Zen4; see `SIMD_OPTIMIZATION_REFERENCE.md §Cache hierarchy effects`).

### Throughput ratios vs scipy (selected, at N=100k)

Speedup ratios vary with N. N=100k is representative for sustained throughput above the L3 cache fill threshold on both machines.

| Distribution | Op | Zen4 | Kaby Lake |
|---|---|---|---|
| Exponential | log_PDF | 29× | 11× |
| Gaussian | log_PDF | 6× | 22× |
| Gamma | log_PDF | 18× | 9× |
| VonMises | log_PDF | 25× | 24× |
| StudentT | PDF | 35× | 23× |
| Uniform | PDF | 19× | 25× |
| Cauchy | CDF | 0.2× | 1.1× |
| VonMises | CDF | 0.1× | 0.1× |
| Binomial | CDF | 0.9× | 0.4× |

Sub-unity ratios (<1×) indicate distributions with structural algorithm limitations; see `SIMD_OPTIMIZATION_REFERENCE.md §Known structural performance ceilings`.

### Accuracy vs scipy (max relative error, N=50k uniform grid)

All values are bit-identical between Zen4 and Kaby Lake **except VonMises PDF/LogPDF**, which differed with the Bessel function Tier 1/Tier 2 selection (the difference ended in v2.5.0):

| Distribution | pdf | log_pdf | cdf |
|---|---|---|---|
| Gaussian | 1.0×10⁻¹⁵ | 4.4×10⁻¹⁶ | 9.7×10⁻¹⁵ |
| Exponential | 2.2×10⁻¹⁶ | 0 | 1.5×10⁻¹⁴ |
| Laplace | 0 | 1.4×10⁻¹³ | 0 |
| Uniform | 0 | 0 | 2.2×10⁻¹⁶ |
| StudentT | 1.5×10⁻¹⁵ | 5.4×10⁻¹⁶ | 2.7×10⁻⁹ |
| Gamma | 2.0×10⁻¹⁵ | 3.3×10⁻¹⁶ | 1.8×10⁻⁹ |
| LogNormal | 7.3×10⁻¹⁵ | 2.7×10⁻¹⁵ | 2.6×10⁻⁷ |
| VonMises (Zen4/MSVC) | 8.4×10⁻¹⁶ | 4.9×10⁻¹¹ | 4.6×10⁻⁶ |
| VonMises (Kaby Lake/AppleClang) | 2.3×10⁻⁹ | 3.3×10⁻⁹ | 4.6×10⁻⁶ |

The StudentT/Gamma CDF errors (~10⁻⁹) and LogNormal CDF error (~10⁻⁷) are consistent between machines and reflect approximation limits in the regularised incomplete-beta and erfc paths, not SIMD errors. See issues #49 and related.

### Benchmark command

```bash
# From the pylibstats repository root:
python benchmarks/scipy_comparison.py --sizes 1000,10000,100000,1000000

# Fine-grained sweep to detect dispatch threshold issues (issue #50 methodology):
python benchmarks/scipy_comparison.py --sizes 1000,5000,10000,20000,30000,40000,50000,60000,70000,80000,90000,100000
```

---

## NEON threshold recalibration sweep

Sweep run via `pylibstats/benchmarks/scipy_comparison.py` (pylibstats v0.3.2, scipy 1.17.1, numpy 2.4.4) to identify and resolve `kNeon` dispatch threshold floor artefacts.

### Machine

| Machine | CPU | SIMD | OS | Python |
|---|---|---|---|---|
| Mac Mini M1 | Apple M1 | NEON | macOS | 3.14.6 |

### Key finding: L1 cache boundary at N ≈ 5k

M1 L1 data cache is 64KB per performance core. Two-array footprint (input + output doubles) exceeds L1 at N ≈ 4096 elements, producing a systematic throughput trough at N ≈ 5k across all operations regardless of threshold. Operations then at `kNeon` threshold=64 (profiler floor) had parallel always active, so their N=5k troughs were entirely cache-driven; no table holds a value below 2048 since 2026-10-14. See `SIMD_OPTIMIZATION_REFERENCE.md §L1 data cache boundary on NEON/M1`.

### Threshold corrections

Three operations showed genuine dispatch troughs with minimum at N=10k (above the L1 boundary):

| Distribution / Op | Old kNeon | New kNeon | Evidence |
|---|---|---|---|
| Laplace PDF | 6144 (floor artefact) | 35000 | Trough at N=10k (268M/s vs 330M/s VECTORIZED); parallel entry first exceeds VECTORIZED at N=35k (+20%) |
| Rayleigh PDF | 10000 | 20000 | Trough at N=10k (179M/s vs 214M/s VECTORIZED); recovery at N=15k; 20k conservative safe zone |
| LogNormal PDF | 10000 | 25000 | Trough extends N=10k–15k (180M/s vs 207M/s VECTORIZED); recovery at N=20k; 25k conservative safe zone |

### Benchmark commands

```bash
# From the pylibstats repository root:
# Standard sweep to identify candidates:
python benchmarks/scipy_comparison.py --sizes 1000,5000,10000,20000,30000,40000,50000,60000,70000,80000,90000,100000

# Focused 5k-resolution sweep for trough pinpointing and threshold verification:
python benchmarks/scipy_comparison.py --sizes 1000,5000,10000,15000,20000,25000,30000,35000,40000,45000,50000
```

---

## v1.5.x historical summary

v1.5.0 introduced native transcendentals on AVX2, NEON, and AVX-512 and changed `simd_verification` to report per-operation-type geometric means rather than one composite number.

Representative v1.5.x results:

| SIMD | PDF geomean | LogPDF geomean | CDF geomean |
|---|---:|---:|---:|
| AVX2+FMA | 8.0x | 9.6x | 3.3x |
| NEON | 5.9x | 7.3x | 3.1x |
| AVX-512 | 4.8x | 5.1x | 2.2x |

Primitive speedups from the v1.5.x validation cycle:

| SIMD | VectorExp | VectorLog | VectorErf | VectorCos |
|---|---:|---:|---:|---:|
| AVX2+FMA | 3.4x | 1.7x | 2.5x | 4.9x |
| NEON | 2.1x | 1.8x | 8.0x | 3.0x |
| AVX-512 | 5.0x | 3.9x | 1.3x | 8.5x |

## Issue #33 — gather-vs-polynomial exp/log experiment

Evaluates whether a table-lookup + short-polynomial transcendental using
hardware gather can beat the current SLEEF-derived polynomial
`vector_exp`/`vector_log`. Tool: `tools/gather_throughput_probe.cpp` (opt-in,
`LIBSTATS_BUILD_SIMD_DEV_TOOLS=ON`).

### Kaby Lake AVX2 result (2026-07-18): null result, closed

Machine: Intel Core i7-7820HQ (Kaby Lake), AVX2+FMA. Measured
`_mm256_i32gather_pd` throughput (ns per 4-wide op) against an FMA-only
baseline under three cache regimes:

| Regime | ns/op | vs FMA baseline |
|---|---:|---:|
| FMA-only baseline | 0.33 | 1x |
| Warm (table resident in L1) | 2.30 | 7.0x |
| Interleave (realistic cache pressure, the gate) | 2.81 | 8.6x |
| Cold (clflush before every gather) | 458.9 | 1406x (flush-only: 306 ns) |

Even the best case (warm) costs ~7x a single FMA -- more than the ~7
polynomial terms a 3-term table replacement would save relative to the
current 10-term `vector_exp_avx2`. This is a floor, not a ceiling: index
computation, range reduction, and edge-case handling in a real kernel only
add cost on top of the isolated gather. AVX2 gather-based exp/log does not
beat the current polynomial on this hardware. No further AVX2 work planned;
production kernels unchanged.

### AVX-512 Zen 4 (Asus TUF A16) result (2026-07-18): kill-gate clears for exp

Machine: AMD Ryzen 7 7445HS (Zen 4), AVX-512. Measured `_mm512_i64gather_pd`
(8-wide) throughput against an FMA-only baseline under the same three cache
regimes, alongside the AVX2 (4-wide) path re-measured on this same box for
direct comparison:

| Regime | AVX2 ns/op | AVX2 vs FMA | AVX-512 ns/op | AVX-512 vs FMA |
|---|---:|---:|---:|---:|
| FMA-only baseline | 0.709 | 1x | 0.404 | 1x |
| Warm (table resident in L1) | 0.699 | 0.99x | 0.493 | 1.22x |
| Interleave (realistic cache pressure, the gate) | 1.027 | 1.45x | 0.688 | 1.70x |
| Cold (clflush before every gather) | 248.3 | 350x | 268.3 | 664x (flush-only: 86.7 ns) |

Contrast with the closed Kaby Lake result (AVX2 interleave 8.6x the FMA
baseline): even the AVX2 path on this Zen 4 machine costs only 1.45x, and
native AVX-512 gather costs 1.70x. This confirms AMD's Zen 4 gather unit is
substantially cheaper than Intel's Skylake-derived one, not just
architecturally different.

Gate math (the FMA baseline measures a 3-term Horner chain, ≈2 FMAs, so
treat it as one "3-term-poly unit"): `vector_exp_avx512` is 10-term: a
3-term table replacement saves 7 terms ≈ 2.33 units, comfortably above the
1.70-unit gather cost -- **the kill-gate clears for exp**, the opposite
outcome from Kaby Lake. `vector_log_avx512` is 7-term: a 5-term ARM-glibc-
style replacement saves only 2 terms ≈ 0.67 units, below the 1.70-unit
gather cost on this simple term-count model -- log does not clear on the
same model alone, though real range-reduction savings (not captured by a
term count) could shift this and are not measured here. As with Kaby Lake,
this is a floor, not a ceiling: a real kernel adds index computation, range
reduction, and edge-case handling on top of the isolated gather.

### AVX-512 Zen 4 (Asus TUF A16) Stage 3 result (2026-07-19): null result

The Stage 1-2 kill-gate cleared exp on the cost of a *single* gather, but the
single-gather ARM `exp_advsimd` variant is only ~1.9 ULP and fails libstats'
accuracy floor. Reaching < 1 ULP requires ARM's `tail` correction -- a *second*
gathered value per element. The Stage 3 kernel is a faithful two-gather port of
ARM optimized-routines' scalar `exp` (MIT source, N=128 tail-corrected table,
order-5 polynomial), built as an opt-in dev-tool kernel only; production
`vector_exp_avx512` is untouched.

Accuracy vs a 1018-point mpmath correctly-rounded reference (per issue #46):

| Kernel | core (abs x ≤ 700) max | mean | IEEE edges (±inf/NaN/over/underflow) |
|---|---:|---:|---|
| table-gather exp (experimental) | 1 ULP | 0.001 ULP | correct |
| current polynomial exp | 1 ULP | — | clamps beyond ±708 |

Accuracy gate **PASS** -- the table kernel matches the current kernel's 1 ULP
and is additionally correct at the edges the current kernel clamps.

Throughput (ns per element, AMD Ryzen 7 7445HS, lower is better):

| Regime | current poly | table-gather | speedup |
|---|---:|---:|---:|
| hot (8K elems, cache-resident) | 2.04 | 1.95 | +4.3% |
| stream (256K elems, ~L3, realistic) | 0.55 | 0.99 | −44.5% |

Performance gate **FAIL** (needed ≥20% at the realistic regime). Two 8-wide
gathers cost more than the current 10-term SLEEF polynomial, which touches no
memory; and the current kernel is already memory-bandwidth-bound (~0.55
ns/elem) when streaming, so the extra gather traffic only makes the table
kernel slower.

**Verdict: null result.** The accurate (< 1 ULP) table-exp does not beat the
current polynomial on Zen 4 -- tied at best when cache-resident, ~1.8× slower
under realistic memory pressure. The exp table port is abandoned; production
kernels are unchanged. Methodological note: the Stage 1-2 throughput probe was
necessary but not sufficient -- it modeled a single-gather variant that cannot
meet the accuracy floor, so only the full < 1 ULP kernel could settle the
question. With this, the entire x86 half of Issue #33 Q2 is closed null (AVX2
and AVX-512).

### NEON (Mac Mini M1) Q1 result (2026-07-19): exp productionized

Following the Q1 prototype win (exp <1 ULP, ~+20% stream / ~+21% hot),
`vector_exp_neon` (`src/simd_neon.cpp`) was productionized: the 10-term SLEEF
polynomial body was replaced with the validated 2x-unrolled, tail-corrected
N=128 table + order-5 polynomial kernel (software `vld1q` gather -- NEON has
no hardware gather instruction). `vector_log_neon` was left unchanged at the time (perf-null, per the
productionize-exp-only decision); it has since been replaced by the
clean-room table-anchored kernel (`docs/NEON_LOG_DERIVATION.md`), which
supersedes that null.

Accuracy vs the arch-neutral 1018-point mpmath correctly-rounded reference
(`src/exp_ulp_vectors.inc`, used by the regression test `tests/test_simd_neon_exp_accuracy.cpp`):

| Kernel | core (abs x ≤ 700) max | mean | IEEE edges |
|---|---:|---:|---|
| table-gather exp (production) | ≤1 ULP | <0.01 ULP | correct (±inf/NaN/±0) |

Throughput (`./build/tools/simd_verification`, Release, Mac Mini M1):

| Metric | Old (SLEEF poly, v1.5.x baseline) | New (table+Taylor, production) |
|---|---:|---:|
| VectorExp speedup vs scalar | 2.1x | 2.5-2.6x |

Full-suite correctness: **47/47** (`ctest -LE "timing|benchmark"`, 46 existing
+ the new `test_simd_neon_exp_accuracy`). Distribution suite geomeans healthy
(PDF 6.8x, LogPDF 8.2x, CDF 3.1x). The 5 exp-heavy timing-labelled enhanced
tests (Gamma, LogNormal, Pareto, Weibull, Rayleigh) all pass.

**Finding -- in-place aliasing bug caught by `ctest`:** the ported kernel's
edge-fixup logic initially re-read the input array *after* the SIMD store
into the output, matching the prototype (which was only ever benchmarked
out-of-place). `LogSpaceOps::logSumExpArrayFallback`
(`src/log_space_ops.cpp:141-161`) legitimately calls `vector_exp` in-place
(`a == result`); for `-inf` input this caused the store to overwrite the
input with an internally-computed `NaN` before the fixup check read it back,
so `fabs(NaN) >= 704` (an unordered compare) never fired and the wrong `NaN`
was kept instead of the correct `exp(-inf) = 0`. This broke
`NumericalSafety.LogSpaceOperations`. Fix: compute the edge-fixup mask from
the already-loaded input register *before* the store, not from a post-store
re-read of the array. General lesson for NEON/SIMD kernel authors in this
codebase: never re-read the input array after the corresponding store when
in-place calls (`a == result`) are possible -- decide fixups only from
already-loaded registers.

Issue #33 is closed: x86 Q2 null, NEON Q1 exp win.

## Running benchmarks

Use Release builds for performance numbers:

```bash
cmake -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --parallel
./build-release/tools/simd_verification
```

Record CPU model, OS, compiler, build type, and relevant SIMD capability output from `system_inspector --quick` with any result set.
