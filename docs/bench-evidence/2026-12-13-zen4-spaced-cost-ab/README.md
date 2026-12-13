# Spaced against back-to-back VECTORIZED cost, Z, 2026-12-13

Why: the step 7a smoke bundle read Uniform PDF at 0.359 ns/element spaced, against
0.135 back to back in the 2026-11-24 L4 bundle (`164cbce`, before the pool merge).
That compared two builds and two load states. This compares one build both ways.

What: `build-clangcl/tools/strategy_profile` (clang-cl Release, dev at `6e32682`;
library code as merged in #346–#352), `--only Uniform,LogNormal,Poisson`, four
runs in one sitting alternating `--gap-us 0` and `--gap-us 2000` (run1 0, run2
2000, run3 0, run4 2000). NOT quiet: an interactive session ran throughout, no
gate, no throttling opt-out. Indicative only.

VECTORIZED ns/element, median over both runs and the sizes 10,000–100,000 (the
window `scripts/derive_row_costs.py` uses):

| Row | back to back | spaced 2 ms | ratio |
|---|---|---|---|
| LogNormal CDF | 4.134 | 4.611 | 1.12 |
| LogNormal LogPDF | 1.422 | 1.687 | 1.19 |
| LogNormal PDF | 2.129 | 2.282 | 1.07 |
| Poisson CDF | 126.674 | 129.592 | 1.02 |
| Poisson LogPDF | 6.060 | 6.405 | 1.06 |
| Poisson PDF | 8.512 | 13.000 | 1.53 |
| Uniform CDF | 0.358 | 0.428 | 1.19 |
| Uniform LogPDF | 0.131 | 0.256 | 1.95 |
| Uniform PDF | 0.136 | 0.241 | 1.78 |

Reading:
- Back to back is unchanged since 2026-11-24 (Uniform PDF 0.136 against 0.135):
  nothing in the library moved the cost.
- The rise is the spaced measurement. It is largest for the cheapest rows, a few
  µs more per call whatever the work, and small for the expensive ones: Poisson
  CDF 1.02, as the prototype's `batch_gap_bench` showed for Gamma CDF, LogNormal
  PDF and Poisson PDF at a 2 ms gap (1.00–1.11, `2026-11-2[78]-zen4-pool-proto`).
  The cause is not measured: a call after 2 ms of other work starts with colder
  caches, prefetchers and predictors, and is timed alone, not in a block.
- Small sizes read in clock ticks: spaced times one call at a time, and the
  Windows `steady_clock` ticks every 100 ns, so 64 elements read 3.125 ns/element
  (two ticks) for Uniform. The cost window starts at 10,000, where a call is at
  least 1 µs.
- The smoke's 0.359 was also an unquiet machine (gate disabled); this sitting
  reads 0.241.
