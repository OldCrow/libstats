# FP contraction off project-wide, Zen 4 (2026-12-27)

"Way ahead", step 4.1. Clang-cl, AVX-512, Release. *Before* is `3809e31d`, where three files had
contraction off; *after* adds `-ffp-contract=off` to every target.

**Bits.** 2,128 of 3,808 output hashes change (`bits_before_after.txt`); 1,529 of the 26,883 fixed-grid
rows do. Afterwards a portable and a native build agree in all but 2 hashes, both Gaussian `fit` (S8,
#283; `bits_native_portable.txt`).

**Beta SCALAR.** 351,713 inputs over 289 shape pairs, special values included (`betaprobe.cpp`): the
builds differ only in the sign of the NaN returned for a NaN input, in the density and log-density.
IEEE 754 leaves that sign open. This is probably what the 2026-12-20 check saw at n >= 257; its
inputs were not kept. `bitcheck.cpp` here counts all NaNs as one value.

**Accuracy**, references mpmath. No new contract violation; the one off-grid is #317, in both builds.

- Fixed grid, same inputs (`rows_fixed_grid.txt`): 0 violations. Of the scalar values that moved, 1,147
  are worse and 638 better; by the row gate's rule 209 are worse and 145 better. The changes sit in
  densities whose exponent amplifies the last bits.
- Off-grid (seed 213): the quantiles moved, so the two sweeps have different inputs and compare only as
  populations. Scalar rows over budget 9.6% before and 10.3% after, 99th percentile 209 and 329 ε.
- So the change costs a little accuracy there: a fusion saves one rounding. The rows need a spelled
  fusion if it is wanted back.

**Speed** (`speed_before_after.txt`; three alternating passes, noise 0.2%, no standby). The median row
is unchanged. VECTORIZED loses most in Poisson(400) densities, 1.25–1.32×; Binomial, NegBinomial and
Beta(120.5, 80.5) densities 1.12–1.17×; Student-t(300), Gamma(150) and Von Mises CDFs 1.05–1.08×.
Portable against native is 1.07× in the median and 8.2× at worst (`speed_native_portable.txt`).

**Gaussian PDF, 12× slow in one program: cause found.** `speed.cpp`'s first VECTORIZED row takes
10.4–11.2 ns per element in the native program, before and after alike, and 0.90 in others. It is M1 of
`docs/PERFORMANCE_MEASUREMENT_AUDIT.md`, in `vector_exp_avx512`: `+inf` is a masked load from memory on
every vector, and it is slow for as long as its page is unmapped. `page_touch.py` starts the program
suspended, reads one byte of each `.rdata` page from outside and lets it run: 0.90 ns, same file, same
addresses. In both copies tried, the first run without that read took 10.4 and 10.5 ns, and every run
after the first read was fast, presumably because the page then stays in memory. So a **fresh process**
can be slow, which the audit had not seen.

**Guard.** `AuditRegressions.UnspelledMultiplyAddIsNotFused` fails without the setting under clang-cl
(AVX-512), and under GCC 15.2 and Clang 23 with `-mfma` (WSL2); it passes with it. Under GCC the test's
own check fails, the library's does not. The correctness suite passes on both systems.
