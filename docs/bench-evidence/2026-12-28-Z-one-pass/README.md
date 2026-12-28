# Step 4.4, item 1: the cheap steps in one pass (Z, 2026-12-28)

Zen 4 (Ryzen, Windows, clang-cl 22), one pinned core, the desktop in use: **not
a quiet run**, so indicative. Before: `d1ff83f7`. After: item 1 of PLAN.md,
"Step 4.4 plan".

**Bits.** `batch_bits` gives the same 17,169 hashes before and after on the
AVX-512, AVX2, AVX, SSE2 and portable builds. NEON not run here.

**Speed.** `speed.cpp`, linked with each library and run in turns, four runs
each; `speed.csv` holds the fastest. FORCE_VECTORIZED. After / before, AVX-512:

| Row | n = 1 | 64 | 1,024 | 102,400 |
|---|---|---|---|---|
| Gaussian LogPDF | 0.27 | 0.30 | 0.26 | 0.41 |
| Gaussian PDF | 0.60 | 0.74 | 0.85 | 0.86 |
| Beta LogPDF (small shapes) | 0.57 | 0.73 | 0.88 | 0.88 |
| Rayleigh CDF | 0.77 | 0.86 | 0.95 | 0.89 |
| Logistic LogPDF | 0.76 | 0.85 | 0.92 | 0.91 |
| StudentT LogPDF | 0.53 | 0.75 | 0.93 | 0.96 |
| Gumbel CDF | 0.87 | 0.90 | 0.96 | 0.96 |
| VonMises LogPDF | 0.73 | 0.89 | 0.99 | 0.95 |

The Gaussian, LogNormal and TruncatedNormal CDFs gain only on short batches.
Rows whose code did not change: 0.998 in the mean (AVX2 1.000). The few above
1.05 there vanished when timed from another program, except Laplace LogPDF at
102,400 on AVX2 (1.16): its machine code is the same, and the old library reads
the slow value in most runs too.

**F1, a copy through the stack** (`stack_copy.cpp`, `stack_copy.txt`): time over
the fastest page spacing, mean / worst of 32. Not adopted: limits 1 and 2 of the
plan fail.
