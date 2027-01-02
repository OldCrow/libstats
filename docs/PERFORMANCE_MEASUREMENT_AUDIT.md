# Performance measurement audit

How libstats' benches, timing tools and capture scripts stand against
[PERFORMANCE-MEASUREMENT.md](https://github.com/OldCrow/standards/blob/main/PERFORMANCE-MEASUREMENT.md)
in OldCrow/standards, and what that standard misses. Audited 2026-12-25 at
`1c43de94` (v3.0.0 development, on v2.5.1) on Z: Ryzen 7 7445HS, Windows 11,
clang-cl 23.1.7, Release. Nothing in `src/`, `include/`, `tools/` or `scripts/`
changed.

- **Tests:** build clean, 144 of 144 correctness tests pass on Z (one more is
  disabled). The `timing` and `benchmark` tests were not run.
- **Timings:** display held on, no standby during the main run, measured
  process opted out of power throttling. Z was idle but not gated, so the
  figures are **indicative**. Programs and output:
  `docs/bench-evidence/2026-12-25-Z-measurement-audit/` ("the evidence").
- Labels F and S: `PLACEMENT_SENSITIVITY_AUDIT.md`, `SIMD_THREADING_AUDIT.md`.
  Findings here are M1–M12.

## Summary

1. **One library defect (M1).** Under AVX-512, ten density and CDF batches run
   4.6–11× slow for as long as one page of constants is unmapped. This is the
   fault the standard's rule 8 describes, in libstats' own `log` kernel.
2. **The capture's inputs are not what a caller has (M2, M3).** Gaussian CDF is
   costed on a sorted ramp, and inputs above 16,384 elements repeat.
3. **The published SIMD speedups do not repeat (M4).** Between ten runs, 33 of
   69 rows moved by more than 1.5×.
4. **The table capture itself is mostly sound.** The clock is recorded, buffers
   are placed, and single-threaded cells are retaken. PARALLEL cells get less
   care than the cells they are compared with (M5).

## Rule by rule

| Rule | Standing | Where |
|---|---|---|
| 1 Shipped library, consumer-shaped program | Met: every bench links the library | – |
| 2 Two build trees, shown to differ | Partly: the A/B builds two trees and logs the header's hash, not that the programs differ | M9 |
| 3 The caller's shape | Partly: tables are batch-only, which is what they serve; "speedup" compares a batch with one-value calls and does not say so | M4 |
| 4 Cold as well as warm | **Not met**: nothing measures it | M1 |
| 5 Reproduce through rule 1 | Met since v3.0.0: findings are timed through the public API | – |
| 6 Demonstrated or inferred | Met in the audits and `PLAN.md` | – |
| 7 No aggregate by value on a per-value path | Met: one-value calls go to corvus's scalar functions (`src/math_utils.cpp:381-941`). Spans are passed per batch | – |
| 8 Rare-path constants behind a branch | **Not met** | M1 |
| 9 Survives a change of code placement | Met: `test_code_layout`, 7 of 7 on Z | – |
| 10 Machine separate from code | Met by the capture and the A/B; not by the other benches | M5, M8 |

## Findings, most severe first

### M1. AVX-512 `log` loads rare constants on every vector [library; demonstrated]

- **Where.** `src/simd_avx512.cpp:358-360`: `_mm512_mask_blend_pd` of -inf,
  +inf and NaN. clang-cl compiles two of them to masked loads from memory
  (`vbroadcastsd mem, zmm7 {k}`). The mask is almost always empty, so the load
  never maps its page and takes a slow path. `vector_exp_avx512` has one more
  (`:256`). `vector_exp_sse2` and `vector_log_sse2` have three between them.
- **Effect.** After the process's pages are trimmed, about +19.4 ns per
  element (155 ns per vector), and it does not recover:

  | Batch, 256 values | Warm, ns/element | After a trim | Ratio |
  |---|---|---|---|
  | Pareto PDF | 1.89 | 21.28 | 11.2 |
  | Erlang, ChiSquared PDF | 2.16, 2.15 | 21.57, 21.54 | 10.0 |
  | Gamma, LogNormal PDF | 2.19, 2.21 | 21.56, 21.59 | 9.9, 9.8 |
  | Rayleigh PDF | 2.24 | 21.66 | 9.6 |
  | StudentT LogPDF, PDF | 2.33, 3.06 | 21.71, 22.41 | 9.3, 7.3 |
  | Weibull, Pareto CDF | 4.27, 5.45 | 24.02, 25.00 | 5.6, 4.6 |

- **Demonstrated.** Reading one byte of the page that holds -inf and NaN
  restores full speed in all ten (`page.csv`). The other 71 batches do not slow.
- **Who meets it.** It depends on the link. This program holds all 27
  distributions. Ten one-distribution programs were fast, fresh and trimmed,
  because there the constants share a page the program reads. No batch was slow
  in a fresh process here. So no recorded figure is known to be wrong, but any
  relink can expose it. **It did, 2026-12-27:** Gaussian PDF took 10.4 ns for
  0.90 in a fresh process, through `exp`
  (`docs/bench-evidence/2026-12-27-Z-fp-contraction/`).
- **Fixed 2026-12-28**, with no result changed, and without the branch proposed
  below. AVX-512 `exp` clamps its input, so the ordinary path gives the edge
  values; `log` settles all four with one `vfixupimmpd`. SSE2 `log` keeps its
  blends behind a branch. `exp` in a fresh process: 10.4 → 0.59 ns. The
  distributions' own masked loads went with their loops: `src/batch_kernels.h`
  takes edge values as parameters. `test_no_masked_constants` fails on the old
  object with the three loads above.
- **A compiler can bring it back.** In CI, clang-17 made eight such loads from
  constants that clang-cl 22 and GCC 15 keep in registers: two in `log`'s
  subnormal scaling, the rest in steps that most batches use. clang-23 makes
  three with `-mtune=znver4`, none by default. AVX-512 constants that only some
  lanes need now pass through `held` (`src/simd_avx512.cpp`), which keeps them
  in a register; every constant of the batch kernels does.
  The eighth sat in a vector loop that clang had made of a kernel's scalar tail.
  A tail is shorter than a vector, so that loop never ran; the kernels now hide
  the tail's index, and no compiler vectorizes it.
- **Fix as first proposed.** Test once whether any lane
  is special and skip the block, as corvus v1.2.1 does. Do the same in `exp`
  and the SSE2 kernels. Then look at the distributions' own masked loads of
  -inf (Exponential, Uniform, HalfNormal, TruncatedNormal, Discrete, Gumbel,
  Logistic), which stayed fast here.

  ```cpp
  const __mmask8 rare = is_zero | is_inf | is_negative | is_nan;
  if (rare) [[unlikely]] { /* the four blends */ }
  ```

- **Repro.** Link against the static library; `n = 256`:

  ```cpp
  double before = steady([&] { d.getProbability(x, y, forceVectorized); });
  EmptyWorkingSet(GetCurrentProcess());   // <psapi.h>
  double after = steady([&] { d.getProbability(x, y, forceVectorized); });
  // Gamma(2, 1): 2.19, then 21.56 ns per element
  ```

- **Guard.** The same loop over all 81 batches, failing above 1.5×. Show it
  failing on today's kernel first.

### M2. Gaussian is costed on a sorted ramp [bench; demonstrated]

- **Where.** `tools/bench/profile_inputs.h:33-40`: always the same -4 to 4
  ramp, so redrawing inputs changes nothing. The A/B bench shares it and
  cannot reveal it.
- **Effect.** Gaussian CDF at 20,480 elements: ramp 6.55, the ramp shuffled
  10.93, N(0,1) 3.67 ns per element. The table holds 6.59
  (`dispatch_thresholds.h`, `kAvx512Cost`). PDF and LogPDF do not move.
- **Cause.** The scalar tail pass (`src/gaussian.cpp:1105`) takes 32% of the
  ramp and 8% of N(0,1) (F11), and the ramp's order lets its branch be learned.
- **Fix.** Draw from N(0,1), as the other distributions draw from their own.

### M3. Inputs above 16,384 elements are never redrawn [bench; demonstrated on Z]

- **Where.** `tools/strategy_profile.cpp:324-326`,
  `tools/bench/sustained_timing.h:307-308`. Row costs use 10,000–100,000
  (`scripts/derive_row_costs.py:63-64`), so six of ten sizes repeat one input.
- **Effect.** Zen 4's branch predictor learns them. At 20,480 elements, 13 of
  81 batches cost over 10% more with fresh inputs, in every round: Bernoulli
  CDF 4.2×, Cauchy CDF 2.8×, Exponential CDF 2.6×, Rayleigh CDF 2.4×, Laplace
  CDF 2.3×. At 65,536 it is 3 of 81, at most 1.13×.
- **On the tables: small on Z.** The median over the window hides the two
  learned sizes (20,480 and 25,000): branchy rows move by 5% or less. Uniform
  PDF and LogPDF move about 1.5×, cause not tested. On I, eight rows move by
  more than 1.15× (LogNormal LogPDF 1.58×), also untested. The *crossovers*
  between 16K and 32K are more exposed: V looks up to 4× too cheap there.
- **Fix.** Redraw or rotate inputs at every size (F8 asks the same).

### M4. `simd_verification` publishes ratios that do not repeat [bench, docs; demonstrated]

- **Where.** `tools/simd_verification.cpp:419-443`: five calls at 1,024
  elements, as little as about 1 µs in all, against a 100 ns clock tick; heap buffers, one
  input. The "scalar" side is one-value calls.
- **Effect.** Ten runs of one program: the largest over the smallest ratio is
  1.50 at the median row, above 1.25 in 54 of 69 rows, above 1.5 in 33, above
  2 in 10. Gamma LogPDF read 6.2× to 38.6×.
- **Published** in `docs/SIMD_BENCHMARK_RESULTS.md:61-79`; `README.md:287`
  calls the tool "speedup verification".
- **Fix.** Keep it for correctness. Take speedups from the profiler's
  SCALAR ÷ VECTORIZED cells and replace the published table.

### M5. PARALLEL cells get less care than the cells they are judged against [bench; demonstrated]

- **Where.** `tools/strategy_profile.cpp:335`: SCALAR and VECTORIZED cells are
  held on a core and retaken up to three times; PARALLEL cells are timed once
  and never flagged.
- **Effect.** From 4,096 elements, the median is more than 10% above the
  minimum in 43–65% of PARALLEL cells and 0–5% of VECTORIZED ones, on all four
  machines in the captures of 2026-12-19 and -20. Crossovers taken from medians
  and from minima differ by more than 2× in 1 of 81 rows on I, 11 on K, 23 on M
  and 15 on Z. Which is right is not known.
- **Fix.** Retake and flag PARALLEL cells by the same test. Derive rows both
  ways and list the rows that move by more than 2×. *Changed 2026-12-31:*
  `strategy_profile` flags them but no longer retakes them; two more tries
  rescued 229 of 905 irregular cells in Z's trial capture.

### M6. Small batches are timed in clock ticks [bench; demonstrated]

A spaced cell times one call. Windows' clock steps by 100 ns, M1's by about
42 ns. On Z 70% of VECTORIZED cells at 64 elements read under 1 µs, so ten
steps or fewer, and one reads 0.0. Thresholds below about 1,024 elements for
cheap kernels rest on this. **Fix:** time several gapped calls per sample, or
read the CPU's cycle counter, and flag a cell under 20 ticks.

### M7. Bundles carry a wrong label [scripts; read]

`scripts/capture_dispatcher_profile.ps1:265` and `.sh:281` always write
`timing_method: sustained-v1`, though captures are spaced-v2. The stale-binary
check (`.ps1:99`, `.sh:147`) omits `tools/bench/bench_buffers.h` and
`profile_inputs.h`, and only warns. **Fix:** have the program report its own
method; check both files; stop, not warn.

### M8. The smaller benches lack placement, clock or resolution [bench; read]

- `v242_cost_bench`, `corvus_scaling_bench`, `batch_gap_bench`: heap buffers,
  fixed inputs, no reference clock.
- `distributions_bench`, `elementary_bench`: placed buffers, but the reference
  clock is dropped.
- `table_ab_bench.cpp:143`, `v242_cost_bench.cpp:91`: two decimals of ns, 5% of
  Gaussian LogPDF's 0.22 ns.
- `system_inspector --performance` (`:417,428`): whole microseconds.
  `parallel_correctness_verification`: one call each.
- **Fix.** Bring a bench up to `sustained_timing.h` and `bench_buffers.h`
  before citing it. Label the last two as demonstrations.

### M9. The A/B does not show that its two programs differ [scripts; read]

`scripts/table_ab_run.ps1:149-151` logs the candidate header's hash and diff
size. **Fix:** log both programs' hashes and stop if they match.

The fix's own test found a second fault: `Copy-Item` kept the candidate header's
date, so a candidate older than the last build was not compiled in, and "new"
kept the previous candidate's table. Fixed; no committed A/B came from the
Windows script.

### M10. Core class: a smaller bias than S12 feared, on Z [demonstrated]

Z's two preferred cores run every kernel tried 1.34–1.44× faster than the other
four, and VECTORIZED is timed on one of them. An unheld caller also ran there
in 1,998 of 2,000 samples, so on a quiet Z that is what a caller gets.
**Fix:** record the core class in the bundle; no change of method.

### M11. Underflow is slower, not denormal-bound [demonstrated]

AMD's and Intel's guides warn of slow subnormal arithmetic. In five densities,
subnormal results cost 1.1–1.35× a normal one, and results of exactly zero cost
the same. So there is no subnormal penalty, but no bench times this range.

### M12. `PROFILING_METHOD.md` presents superseded steps as current [docs; read]

The V→P reading, the three-run rule and the warm-pool text predate the spaced
capture. **Fix:** rewrite it at the recapture.

## Z's older records and standby

The standby log reaches back to 2026-10-12. Recorded runs that lay in Modern
Standby for nearly all of their length:

- the 2026-10-14 bundles and the 10-15 threshold rounds: **the shipped
  v2.5.x AVX-512 rows**;
- the 2026-11-24 bundle (today's `kAvx512Cost`), its rows, batch-gap and
  pool-wake records, and the MSVC and scaling run;
- E4's sweep and first rerun (12-10; the repeat was clean), and the captures
  `2026-12-14T03` (AVX2) and `2026-12-20T11` (AVX-512).

The runs of 12-01 to 12-09 and the 12-25 probes were clean. The folders
without time stamps, the 2026-11-27 quantiles among them, cannot be placed.

**How much it matters: little, on the evidence there is.** At equal tiers, a
capture in standby against a clean one reads 0.98–1.01× at the median for every
strategy; the slowest tenth of cells is 1.14–1.17× up for V and P under AVX-512.
The code differed between the captures, so this is not a clean experiment. The
recapture replaces all of these rows. Do not quote the 11-27 quantile figures;
measure again if a release document needs them.

## What the standard misses

From the CPU guides (AMD 57647, Intel 248966) and the Z probes. Proposed for
OldCrow/standards:

| Gap | Evidence | Proposed rule |
|---|---|---|
| Rule 9 covers where code sits, not data | Output 64–256 bytes past the input: up to 4.2× (F1); 32-byte alignment 1.34× (F9) | Fix and state the buffers' alignment and the output's offset from the input; also time the worst offset |
| Nothing about inputs | M2, M3; Z's `params` probe: 36 of 207 cells over 15% too cheap | Draw inputs as a caller would, more than the branch predictor can learn, in no order; state the distribution |
| Nothing about parameters | 29 of 207 points cost over 2× or under half the tabled cost (#353) | Give a cost for one parameter set as that, or show the range |
| Nothing about special results | M11; corvus `exp` 4.8× slower when results underflow | Time underflow, overflow and out-of-support inputs as their own row |
| Nothing about the clock's step | M4, M6 | A timed interval spans at least 100 clock steps |
| Nothing about equal treatment | M5 | Both sides of a comparison get the same retakes, placement and statistic |
| Rule 10 covers a moving clock, not the machine's state | Standby above; core classes, M10 | Record core class, power state and standby events |
| Rule 10's reference loop is scalar | Intel: heavy vector code may take a lower clock, granted within 500 µs and held about 2 ms. *Not seen here; inferred* | On such CPUs, use a vector reference loop too |
| Rule 4 suggests a fresh process may be enough | M1 shows only after a trim, and only in a program that links much of the library | Trim, and in a program that links most of the library |

It also needs two corrections: libstats' table tools do follow rule 10 since
2026-12-17, and Zen 4 shows no code-placement effect with the layout options on.

## corvus

Its 18 one-argument batch kernels at v1.3.0, on Z (`corvus.csv`):

- **Sound:** no slowdown after a trim (at most 1.02×), no gain from repeated
  inputs (0.95–1.01×).
- **Same offset effect as libstats:** output 64 bytes past the input costs
  `exp` 2.6×, `sin` and `cos` 2.5×, `erf`, `erfc`, `log` and `expm1` 1.8–1.9×,
  the rest 1.06–1.6×. OldCrow/corvus#133 controls this in the benches; no issue
  covers the kernels.
- **`exp` runs 1.27 ns normally and 6.2 ns when results underflow**, to
  subnormal or to zero alike.

So corvus v1.3.0 needs no return visit: no result is wrong, and v1.4.0
"Measurement and placement" already covers the subject. Two items to add there:
the offset effect in the kernels, decided once libstats has chosen a remedy for
F1 and F2, and `exp`'s underflow path. The kernels with parameters
(`gamma_p`, `beta_p` and their inverses) were not tested alone.

## Fix checklist

Before the recapture ("Way ahead", steps 3 and 4):

- [x] M1: no kernel loads a constant under a mask; the guard reads the object file
  (`test_no_masked_constants`), not a trimmed process
- [x] M2: draw Gaussian inputs from N(0,1)
- [x] M3: fresh inputs at every size (F8's charging is still a step 3 decision)
- [x] M5: retake and flag PARALLEL cells; compare rows from medians and minima
- [x] M6: lift small cells clear of the clock tick (the CPU's counter on Windows;
  a mean for cells under 20 clock steps)
- [x] M7: correct method label; stale-binary check covers every source, and stops
- [x] M9: A/B logs a fingerprint of each program's dispatch choices, stops if equal
- [x] M10: core class in the bundle (`core_placement` in `metadata.json`)

Before the release documents:

- [x] M4: the published speedup table comes from the capture (`scripts/vector_speedup_table.py`); `simd_verification` calls its ratios rough
- [x] M8: `distributions_bench` and `elementary_bench`, the two the release cites, print the reference clock and three decimals; `system_inspector --performance` calls itself a demonstration. The others are not cited
- [x] M11: `distributions_bench` has the row `gauss_under`
- [x] M12: `PROFILING_METHOD.md` rewritten

Elsewhere:

- [ ] OldCrow/standards: the rules and corrections above
- [x] OldCrow/corvus: two items for v1.4.0 (OldCrow/corvus#143, OldCrow/corvus#144)
