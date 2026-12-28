# Batch kernels per tier, Zen 4 (2026-12-28)

"Way ahead", step 4.2. Clang-cl, Release, five builds: native (AVX-512), portable, and native capped at
AVX2, AVX and SSE2. *Before* is step 4.1 (`7d01199f`, the merged #366).

**Bits.** `tools/bench/batch_bits.cpp` is the tidied form of the two checkers used here. Those printed
20,259 hashes per build: every distribution, S, V and P, twelve sizes, edges at random places, extreme
parameters. None differ from *before* in any of the five builds. Under GCC 15.2 (WSL2, Release)
`batch_bits` gives the same 17,169 hashes before and after. All NaNs count as one value.

**Speed** (`speed_before_after.csv`: ns per element, VECTORIZED, 8,192 elements; `/out` rows have a
quarter of the inputs out of support; medians of three alternating passes, screen locked, no standby).

| Build | median after/before | rows over 1.05× |
|---|---|---|
| native | 0.91 | none |
| portable | 0.83 | `k_exp_over` 1.13× |
| AVX2 | 0.97 | none |
| AVX | 0.98 | none |
| SSE2 | 0.96 | `k_log_neg` 1.06× |

Both rows over the limit time a kernel alone on inputs no density gives it: `exp` where every result
overflows, and `log` with negative inputs mixed in.

Portable against native: median 1.00×, was 1.08×; 33 of 208 rows over 1.05×, was 126. The largest is
Bernoulli LogPDF, 1.29×, which calls scalar functions per element. The others do too, or test each
element for one, except Laplace LogPDF (0.10 against 0.11 ns) and `k_exp_over`.

**InverseGamma** (`inverse_gamma_speed.csv`, `inverse_gamma_speed.cpp`). PARALLEL against VECTORIZED at
50,000 to 500,000 elements: 3.9–6.0×, was 1.0–2.1×. Every strategy is faster from 16 elements up, VECTORIZED
0.71–0.94×. At 4 elements VECTORIZED is 0.95–1.08× and AUTO 1.05–1.15×: AUTO takes the scalar path there, where it used to pass the hint on.

**Two designs that lost.**
- `exp` of −∞ for elements out of support: the result underflows. Mixed batches ran up to 1.6× slower
  than before, HalfNormal's CDF (through `erf(0)`) 1.7–2.1×.
- A copy of the Gamma delegate per InverseGamma batch cost about 100 ns a call, 3.2× at 4 elements.

**Guards.** `test_no_masked_constants` fails on the *before* object, naming three loads, and passes
now. `test_batch_kernels` passes in all five builds, under MSVC and under GCC. `mutations.sh` breaks the
AVX-512 wrapper or a kernel in five ways; the test fails on each and passes on the control.

**Not run here:** NEON (it compiles, and has fused operations only in the two kernels that spell them),
AppleClang, and GCC 13.3. The timings of `speed.cpp` are for one thread and warm data.
