# One result per element, and the density fixes, Zen 4 (2026-12-28)

"Way ahead", step 4.3. Clang-cl, Release. *Before* is step 4.2 (`079dc1cc`). An indicative run: one
core, nothing else running, but not a quiet run. The items are those of "Step 4.3 plan" in `PLAN.md`.

**Bits.** `test_batch_agreement` takes every distribution at lengths 1 to 33 and several offsets
against one long batch. It fails on *before* and passes in all five builds (native AVX-512, portable,
and capped at AVX2, AVX and SSE2), under MSVC and under GCC 15.2 (WSL2).

**Accuracy.** Rows of the fixed and the off-grid sweep that moved, scored against mpmath. *Worse*
means over 4 ulp and over twice the old error plus 2; *better* is the reverse. No row broke its contract.

| Items | grid | path | moved | worse | better |
|---|---|---|---|---|---|
| 1–2, tails and small batches | fixed / off-grid | batch | 69 / 23 | 6 / 3 | 2 / 1 |
| 3–5, `expm1`, #317, #315 | fixed / off-grid | batch | 18 / 17 | 0 / 0 | 0 / 7 |
| 6, densities (#314) | fixed / off-grid | scalar | 138 / 67 | 9 / 6 | 54 / 19 |
| | | batch | 142 / 67 | 9 / 4 | 55 / 25 |
| 7, Student-t (#314) | fixed / off-grid | scalar | 174 / 4 | 2 / 0 | 53 / 0 |
| | | batch | 65 / 1 | 0 / 0 | 25 / 0 |

`gate_worse.csv` lists the worse rows. Why they are worse:
- *Items 1–2*: each was an element in a batch's tail, computed by libm. It now has the vector code's
  error, which the elements before the tail always had.
- *Item 6*: all are PDFs far from the mode. A PDF is the `exp` of the log density, so an error of 1 ulp
  in a log of −700 is 700 ulp in the PDF. Their log densities are within 5 ulp, and are better than before.
- *Item 7*: two survival values, 0.5 and 0.2 ulp before, 4.4 and 4.1 now.

Largest gains: Fisher-F logpdf 234 to 4.9 ulp, InverseGamma logpdf 43 to 1.9, Student-t CDF 55 to 2.8.

**Speed** (`speed.csv`, `speed.cpp`: AUTO, ns per call, best of 60 timings in five alternating passes).
The geometric mean of after / before over 34 parameter sets × 3 operations:

| Elements | 1 | 2 | 4 | 8 | 15 | 16 | 31 | 64 | 1,000 |
|---|---|---|---|---|---|---|---|---|---|
| Ratio | 2.29 | 1.21 | 0.80 | 0.95 | 0.95 | 0.96 | 0.98 | 1.01 | 1.08 |

A batch of 1 costs one vector call. From 8 elements up, over 1.05× in more than one run:
- *Item 6's densities*, by decision. At 1,000 elements, ns per element: Gamma(19.5) LogPDF 1.2 to 7.9
  over a range of 5–28, 3.6 near the mode; Beta(19, 60) PDF 3.8 to 10.6; Beta(3, 1e6) PDF 3.8 to 13.7;
  InverseGamma(12) PDF 11.5 to 18.8; Fisher-F(20, 30) PDF 30 to 62.
- *Exponential CDF from about 1,000 elements*, 1.8 to 2.45 ns per element, on inputs drawn evenly from 0
  to 6. The cost no longer depends on the data: on the distribution's own samples it is 0.75×.
- *Student-t CDF at ν = 16 to 40*: up to 1.29× at |t| below 1.2 and 1.12× above 3 (a separate timing of
  the function). From ν = 60 it is 0.62–0.98×.

Single cells of other rows read 1.1–1.3× in one run and 1.0 in the next: the core's clock steps down.

**A design that lost.** Gamma's elements far from the mode through a vector `log` and a kernel of their
own: no faster by more than 0.6 ns, and 20 more rows worse, so they keep `std::log`. Beta's do use
one, where it saves up to 40%.
