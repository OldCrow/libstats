# Step 4.4 check, C (AVX2)

Old ce9a9429, new 3ed57937; 5 passes, 2026-12-29 08:12 to 2026-12-29 10:00. Blocks and the short first block are decided on K and I.

## F2: blocks of 1,024 against one call

Above 1, blocks are faster. The last column removes the cost of a public call per block, which the library's own loop would not pay (an estimate from the two block sizes).

| Row | whole, ns | gain | gain without the calls |
|---|---|---|---|
| Exponential LogPDF at 102,400 | 0.336 | 0.89 (0.86–0.94) | 1.00 (0.96–1.10) |
| Exponential LogPDF at 512,000 | 0.445 | 0.93 (0.88–0.97) | 1.06 (0.91–1.10) |
| Gaussian CDF at 102,400 | 10.176 | 0.99 (0.90–1.04) | 1.00 (0.80–1.06) |
| Gaussian CDF at 512,000 | 13.642 | 1.20 (1.09–1.23) | 1.22 (1.05–1.26) |
| Gaussian LogPDF at 102,400 | 0.290 | 0.88 (0.87–0.91) | 1.02 (1.00–1.06) |
| Gaussian LogPDF at 512,000 | 0.450 | 0.95 (0.87–0.96) | 0.96 (0.91–1.06) |
| Gaussian PDF at 102,400 | 2.147 | 1.02 (0.98–1.07) | 1.03 (0.98–1.16) |
| Gaussian PDF at 512,000 | 3.184 | 1.09 (1.06–1.34) | 1.14 (1.03–1.37) |
| HalfNormal PDF at 102,400 | 2.334 | 1.03 (0.97–1.04) | 1.07 (0.96–1.10) |
| HalfNormal PDF at 512,000 | 3.285 | 1.15 (0.98–1.23) | 1.21 (0.79–1.30) |
| Laplace LogPDF at 102,400 | 0.282 | 0.88 (0.85–0.93) | 1.01 (0.95–1.06) |
| Laplace LogPDF at 512,000 | 0.440 | 0.92 (0.90–0.93) | 0.97 (0.92–0.97) |
| LogNormal LogPDF at 102,400 | 2.635 | 1.00 (0.96–1.08) | 1.03 (0.93–1.40) |
| LogNormal LogPDF at 512,000 | 2.873 | 1.02 (0.99–1.03) | 1.04 (0.99–1.42) |
| Pareto LogPDF at 102,400 | 2.621 | 1.01 (0.97–1.07) | 1.04 (0.94–1.11) |
| Pareto LogPDF at 512,000 | 3.559 | 1.27 (1.24–1.31) | 1.33 (1.25–1.35) |
| StudentT LogPDF at 102,400 | 3.809 | 1.01 (0.99–1.04) | 1.03 (1.01–1.09) |
| StudentT LogPDF at 512,000 | 5.515 | 1.06 (1.02–1.21) | 1.05 (1.01–1.46) |
| Uniform CDF at 102,400 | 0.460 | 0.91 (0.90–0.93) | 1.00 (0.94–1.01) |
| Uniform CDF at 512,000 | 0.573 | 0.92 (0.77–1.02) | 0.92 (0.64–1.07) |

**Over the limit of 1.10: Gaussian CDF at 512,000, HalfNormal PDF at 512,000, Pareto LogPDF at 512,000.** This machine does not decide it.

Over it in the estimate only, so for the user to weigh: Gaussian PDF at 512,000.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 1.04 (0.96–1.06) | 1.14 (1.10–1.22) | 1.11 (1.06–1.19) |
| Exponential LogPDF at 4,096, 16 bytes off | 1.02 (1.01–1.07) | 1.15 (1.14–1.15) | 1.12 (1.08–1.14) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.01 (0.91–1.06) | 1.12 (1.00–1.21) | 1.11 (1.10–1.14) |
| Exponential LogPDF at 16,384, 16 bytes off | 1.00 (0.89–1.04) | 1.13 (0.98–1.24) | 1.11 (1.08–1.25) |
| Exponential LogPDF at 102,400, 8 bytes off | 1.03 (0.97–1.08) | 1.07 (1.02–1.14) | 1.05 (1.03–1.05) |
| Exponential LogPDF at 102,400, 16 bytes off | 1.03 (0.97–1.08) | 1.06 (1.01–1.14) | 1.04 (1.03–1.07) |
| Exponential PDF at 4,096, 8 bytes off | 1.03 (1.01–1.11) | 1.02 (0.99–1.03) | 0.99 (0.92–1.01) |
| Exponential PDF at 4,096, 16 bytes off | 1.06 (1.04–1.10) | 1.02 (1.00–1.04) | 0.96 (0.92–0.99) |
| Exponential PDF at 16,384, 8 bytes off | 1.05 (1.04–1.07) | 1.05 (1.03–1.05) | 0.99 (0.98–1.01) |
| Exponential PDF at 16,384, 16 bytes off | 1.05 (1.04–1.07) | 1.05 (1.03–1.10) | 1.00 (0.98–1.04) |
| Exponential PDF at 102,400, 8 bytes off | 1.01 (1.00–1.03) | 0.99 (0.96–1.05) | 0.97 (0.97–1.02) |
| Exponential PDF at 102,400, 16 bytes off | 0.99 (0.98–1.05) | 0.97 (0.95–1.06) | 0.98 (0.96–1.01) |
| Gaussian CDF at 4,096, 8 bytes off | 1.00 (0.96–1.02) | 1.00 (0.95–1.02) | 1.00 (0.99–1.00) |
| Gaussian CDF at 4,096, 16 bytes off | 0.99 (0.94–1.10) | 1.02 (0.96–1.07) | 1.01 (0.97–1.04) |
| Gaussian CDF at 16,384, 8 bytes off | 1.01 (0.98–1.02) | 1.02 (0.98–1.03) | 1.00 (1.00–1.02) |
| Gaussian CDF at 16,384, 16 bytes off | 1.02 (0.99–1.03) | 1.00 (0.98–1.02) | 0.98 (0.98–1.01) |
| Gaussian CDF at 102,400, 8 bytes off | 1.01 (1.01–1.05) | 1.00 (0.99–1.00) | 0.98 (0.95–0.99) |
| Gaussian CDF at 102,400, 16 bytes off | 1.02 (1.00–1.06) | 1.02 (0.99–1.03) | 0.99 (0.96–1.03) |
| Gaussian LogPDF at 4,096, 8 bytes off | 0.99 (0.98–1.05) | 1.11 (1.06–1.12) | 1.09 (1.07–1.11) |
| Gaussian LogPDF at 4,096, 16 bytes off | 0.99 (0.96–1.02) | 1.13 (1.09–1.18) | 1.15 (1.10–1.16) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.05 (1.01–1.07) | 1.10 (1.08–1.13) | 1.05 (1.02–1.06) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.02 (0.99–1.04) | 1.11 (1.08–1.15) | 1.11 (1.05–1.12) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.02 (0.96–1.09) | 1.05 (1.02–1.14) | 1.04 (0.99–1.09) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.04 (1.01–1.06) | 1.06 (1.02–1.08) | 1.04 (0.96–1.07) |
| Gaussian PDF at 4,096, 8 bytes off | 1.08 (1.05–1.09) | 1.03 (0.98–1.07) | 0.96 (0.92–0.99) |
| Gaussian PDF at 4,096, 16 bytes off | 1.09 (1.03–1.16) | 1.05 (0.98–1.05) | 0.94 (0.90–0.97) |
| Gaussian PDF at 16,384, 8 bytes off | 1.07 (1.03–1.09) | 1.01 (0.99–1.05) | 0.96 (0.93–0.96) |
| Gaussian PDF at 16,384, 16 bytes off | 1.06 (1.04–1.09) | 1.02 (1.01–1.04) | 0.96 (0.95–0.98) |
| Gaussian PDF at 102,400, 8 bytes off | 1.04 (0.97–1.09) | 1.02 (0.91–1.04) | 0.97 (0.94–0.98) |
| Gaussian PDF at 102,400, 16 bytes off | 1.04 (0.95–1.08) | 1.00 (0.94–1.02) | 0.97 (0.91–0.99) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.01 (0.92–1.05) | 1.30 (1.08–1.33) | 1.25 (1.17–1.29) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.02 (0.96–1.05) | 1.15 (1.10–1.19) | 1.15 (1.09–1.17) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 0.98 (0.89–1.06) | 1.12 (1.01–1.14) | 1.13 (1.08–1.14) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.02 (0.86–1.08) | 1.13 (0.96–1.22) | 1.13 (1.06–1.15) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.02 (0.95–1.02) | 1.08 (1.02–1.10) | 1.06 (1.05–1.08) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 0.99 (0.92–1.03) | 1.03 (1.02–1.11) | 1.07 (1.00–1.12) |
| Laplace LogPDF at 4,096, 8 bytes off | 1.03 (0.97–1.17) | 1.11 (1.05–1.15) | 1.08 (0.98–1.13) |
| Laplace LogPDF at 4,096, 16 bytes off | 1.02 (0.99–1.07) | 1.13 (1.06–1.18) | 1.09 (1.08–1.16) |
| Laplace LogPDF at 16,384, 8 bytes off | 1.06 (0.95–1.20) | 1.10 (0.94–1.25) | 1.04 (0.99–1.04) |
| Laplace LogPDF at 16,384, 16 bytes off | 1.01 (0.90–1.05) | 1.08 (0.97–1.11) | 1.08 (1.02–1.09) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.04 (0.99–1.06) | 1.08 (1.01–1.13) | 1.02 (0.96–1.14) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.07 (1.00–1.12) | 1.11 (1.04–1.14) | 1.02 (0.94–1.11) |
| LogNormal LogPDF at 4,096, 8 bytes off | 0.99 (0.96–1.04) | 1.03 (0.99–1.06) | 1.03 (1.01–1.05) |
| LogNormal LogPDF at 4,096, 16 bytes off | 0.99 (0.98–1.04) | 1.03 (0.99–1.10) | 1.00 (0.99–1.06) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.02 (0.99–1.04) | 1.01 (0.99–1.02) | 0.99 (0.97–1.02) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.00 (0.98–1.01) | 1.04 (1.00–1.05) | 1.04 (0.99–1.07) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.01 (0.96–1.04) | 1.00 (1.00–1.03) | 1.02 (0.97–1.05) |
| LogNormal LogPDF at 102,400, 16 bytes off | 0.98 (0.94–1.03) | 1.02 (0.95–1.05) | 1.02 (1.02–1.04) |
| Logistic LogPDF at 4,096, 8 bytes off | 1.02 (0.99–1.04) | 1.00 (0.99–1.02) | 0.99 (0.98–1.00) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.01 (0.97–1.04) | 0.99 (0.95–1.01) | 0.98 (0.97–1.01) |
| Logistic LogPDF at 16,384, 8 bytes off | 1.01 (0.99–1.03) | 0.99 (0.96–1.03) | 0.98 (0.96–1.01) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.01 (0.98–1.07) | 1.02 (0.98–1.04) | 0.99 (0.92–1.05) |
| Logistic LogPDF at 102,400, 8 bytes off | 1.02 (1.01–1.03) | 0.99 (0.97–1.35) | 0.98 (0.97–1.31) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.02 (0.99–1.32) | 1.00 (0.97–1.23) | 0.98 (0.93–1.01) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.00 (0.98–1.03) | 1.01 (0.97–1.06) | 1.01 (0.96–1.06) |
| StudentT LogPDF at 4,096, 16 bytes off | 1.03 (0.99–1.08) | 1.01 (0.98–1.06) | 0.97 (0.93–1.03) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.02 (0.95–1.09) | 0.99 (0.98–1.06) | 0.97 (0.95–1.03) |
| StudentT LogPDF at 16,384, 16 bytes off | 1.02 (0.96–1.07) | 1.01 (0.97–1.06) | 0.99 (0.97–1.00) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.02 (0.99–1.04) | 1.00 (0.99–1.04) | 0.99 (0.96–1.01) |
| StudentT LogPDF at 102,400, 16 bytes off | 1.02 (1.00–1.05) | 1.01 (0.98–1.02) | 0.98 (0.97–0.99) |
| Uniform CDF at 4,096, 8 bytes off | 1.00 (0.94–1.02) | 1.02 (0.96–1.06) | 1.02 (1.01–1.05) |
| Uniform CDF at 4,096, 16 bytes off | 1.02 (0.97–1.08) | 1.07 (1.01–1.07) | 1.03 (0.99–1.10) |
| Uniform CDF at 16,384, 8 bytes off | 1.00 (0.97–1.05) | 1.01 (0.99–1.07) | 1.02 (1.00–1.03) |
| Uniform CDF at 16,384, 16 bytes off | 1.00 (0.95–1.03) | 1.01 (0.98–1.05) | 1.01 (1.00–1.04) |
| Uniform CDF at 102,400, 8 bytes off | 1.02 (0.97–1.08) | 1.02 (1.01–1.03) | 1.01 (0.95–1.04) |
| Uniform CDF at 102,400, 16 bytes off | 1.00 (0.97–1.02) | 1.04 (1.03–1.05) | 1.03 (1.01–1.06) |
| Uniform PDF at 4,096, 8 bytes off | 1.02 (0.96–1.07) | 1.16 (1.09–1.22) | 1.14 (1.13–1.14) |
| Uniform PDF at 4,096, 16 bytes off | 1.02 (0.95–1.05) | 1.17 (1.09–1.21) | 1.15 (1.13–1.15) |
| Uniform PDF at 16,384, 8 bytes off | 1.01 (0.97–1.04) | 1.13 (1.10–1.15) | 1.14 (1.06–1.14) |
| Uniform PDF at 16,384, 16 bytes off | 1.03 (0.98–1.06) | 1.13 (1.10–1.18) | 1.10 (1.07–1.13) |
| Uniform PDF at 102,400, 8 bytes off | 1.00 (1.00–1.01) | 1.08 (1.06–1.10) | 1.08 (1.05–1.10) |
| Uniform PDF at 102,400, 16 bytes off | 0.99 (0.98–1.02) | 1.07 (1.04–1.09) | 1.07 (1.06–1.09) |

Over 1.10 when off: 0 of 72 (0.0%). Brought to it or below by the head: none. Slower by over 3% with it: Exponential LogPDF at 4,096, 8 bytes off, Exponential LogPDF at 4,096, 16 bytes off, Exponential LogPDF at 16,384, 8 bytes off, Exponential LogPDF at 16,384, 16 bytes off, Exponential LogPDF at 102,400, 8 bytes off, Exponential LogPDF at 102,400, 16 bytes off, Gaussian LogPDF at 4,096, 8 bytes off, Gaussian LogPDF at 4,096, 16 bytes off, Gaussian LogPDF at 16,384, 8 bytes off, Gaussian LogPDF at 16,384, 16 bytes off, Gaussian LogPDF at 102,400, 8 bytes off, Gaussian LogPDF at 102,400, 16 bytes off, HalfNormal LogPDF at 4,096, 8 bytes off, HalfNormal LogPDF at 4,096, 16 bytes off, HalfNormal LogPDF at 16,384, 8 bytes off, HalfNormal LogPDF at 16,384, 16 bytes off, HalfNormal LogPDF at 102,400, 8 bytes off, HalfNormal LogPDF at 102,400, 16 bytes off, Laplace LogPDF at 4,096, 8 bytes off, Laplace LogPDF at 4,096, 16 bytes off, Laplace LogPDF at 16,384, 8 bytes off, Laplace LogPDF at 16,384, 16 bytes off, LogNormal LogPDF at 4,096, 8 bytes off, LogNormal LogPDF at 16,384, 16 bytes off, Uniform CDF at 102,400, 16 bytes off, Uniform PDF at 4,096, 8 bytes off, Uniform PDF at 4,096, 16 bytes off, Uniform PDF at 16,384, 8 bytes off, Uniform PDF at 16,384, 16 bytes off, Uniform PDF at 102,400, 8 bytes off, Uniform PDF at 102,400, 16 bytes off.

**The short first block does not meet its limits**: no reason to build it here.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 1,024 | 0.278 | 0.278 | 1.03 (0.98–1.05) |
| Exponential LogPDF at 4,096 | 0.274 | 0.271 | 1.00 (0.98–1.07) |
| Exponential LogPDF at 32,768 | 0.335 | 0.329 | 0.98 (0.96–1.05) |
| Exponential LogPDF at 102,400 | 0.334 | 0.336 | 1.00 (0.99–1.03) |
| Exponential LogPDF at 512,000 | 0.428 | 0.445 | 1.04 (1.02–1.04) |
| Gaussian CDF at 1,024 | 8.548 | 8.822 | 1.02 (1.01–1.09) |
| Gaussian CDF at 4,096 | 9.036 | 9.441 | 1.04 (1.00–1.12) |
| Gaussian CDF at 32,768 | 9.664 | 9.723 | 1.01 (0.95–1.01) |
| Gaussian CDF at 102,400 | 10.046 | 10.176 | 1.01 (0.97–1.07) |
| Gaussian CDF at 512,000 | 15.710 | 13.642 | 0.86 (0.84–0.97) |
| Gaussian LogPDF at 1,024 | 0.325 | 0.219 | 0.69 (0.67–0.70) |
| Gaussian LogPDF at 4,096 | 0.422 | 0.202 | 0.48 (0.46–0.51) |
| Gaussian LogPDF at 32,768 | 0.633 | 0.292 | 0.47 (0.45–0.49) |
| Gaussian LogPDF at 102,400 | 0.827 | 0.290 | 0.35 (0.33–0.37) |
| Gaussian LogPDF at 512,000 | 1.320 | 0.450 | 0.34 (0.33–0.36) |
| Gaussian PDF at 1,024 | 1.983 | 1.956 | 0.98 (0.97–1.01) |
| Gaussian PDF at 4,096 | 2.117 | 1.932 | 0.93 (0.89–0.95) |
| Gaussian PDF at 32,768 | 2.341 | 2.053 | 0.88 (0.88–0.89) |
| Gaussian PDF at 102,400 | 2.476 | 2.147 | 0.87 (0.85–0.90) |
| Gaussian PDF at 512,000 | 4.170 | 3.184 | 0.77 (0.72–0.89) |
| HalfNormal PDF at 1,024 | 2.172 | 2.222 | 1.02 (1.00–1.05) |
| HalfNormal PDF at 4,096 | 2.181 | 2.197 | 1.00 (0.98–1.03) |
| HalfNormal PDF at 32,768 | 2.339 | 2.351 | 1.01 (0.99–1.06) |
| HalfNormal PDF at 102,400 | 2.352 | 2.334 | 0.99 (0.97–1.01) |
| HalfNormal PDF at 512,000 | 3.239 | 3.285 | 1.00 (0.88–1.10) |
| Laplace LogPDF at 1,024 | 0.218 | 0.222 | 1.02 (0.99–1.07) |
| Laplace LogPDF at 4,096 | 0.197 | 0.197 | 1.00 (0.96–1.05) |
| Laplace LogPDF at 32,768 | 0.287 | 0.293 | 1.02 (0.98–1.05) |
| Laplace LogPDF at 102,400 | 0.297 | 0.282 | 0.99 (0.94–1.01) |
| Laplace LogPDF at 512,000 | 0.442 | 0.440 | 0.98 (0.96–1.12) |
| LogNormal LogPDF at 1,024 | 2.603 | 2.605 | 1.00 (0.98–1.02) |
| LogNormal LogPDF at 4,096 | 2.618 | 2.621 | 1.01 (0.98–1.04) |
| LogNormal LogPDF at 32,768 | 2.630 | 2.634 | 1.00 (1.00–1.02) |
| LogNormal LogPDF at 102,400 | 2.648 | 2.635 | 0.99 (0.98–1.06) |
| LogNormal LogPDF at 512,000 | 2.879 | 2.873 | 0.99 (0.96–1.03) |
| Pareto LogPDF at 1,024 | 2.555 | 2.551 | 1.00 (0.98–1.01) |
| Pareto LogPDF at 4,096 | 2.594 | 2.578 | 1.00 (0.18–1.03) |
| Pareto LogPDF at 32,768 | 2.645 | 2.665 | 0.99 (0.97–1.01) |
| Pareto LogPDF at 102,400 | 2.682 | 2.621 | 0.98 (0.97–1.02) |
| Pareto LogPDF at 512,000 | 3.591 | 3.559 | 0.99 (0.97–1.02) |
| StudentT LogPDF at 1,024 | 3.453 | 3.631 | 1.04 (1.03–1.09) |
| StudentT LogPDF at 4,096 | 3.528 | 3.637 | 1.04 (1.01–1.05) |
| StudentT LogPDF at 32,768 | 3.745 | 3.815 | 1.02 (1.00–1.04) |
| StudentT LogPDF at 102,400 | 4.056 | 3.809 | 0.93 (0.93–0.96) |
| StudentT LogPDF at 512,000 | 6.841 | 5.515 | 0.81 (0.75–0.86) |
| Uniform CDF at 1,024 | 0.480 | 0.480 | 1.00 (0.98–1.04) |
| Uniform CDF at 4,096 | 0.457 | 0.456 | 1.00 (0.98–1.02) |
| Uniform CDF at 32,768 | 0.449 | 0.460 | 1.02 (1.00–5.51) |
| Uniform CDF at 102,400 | 0.450 | 0.460 | 1.00 (0.95–1.04) |
| Uniform CDF at 512,000 | 0.585 | 0.573 | 0.99 (0.89–1.01) |
| Exponential LogPDF at 16,384 | 0.276 | 0.270 | 1.00 (0.97–1.12) |
| Exponential PDF at 16,384 | 2.300 | 2.207 | 0.96 (0.18–1.01) |
| Gaussian CDF at 16,384 | 9.494 | 9.620 | 1.00 (1.00–1.06) |
| Gaussian LogPDF at 16,384 | 0.461 | 0.200 | 0.43 (0.41–0.45) |
| Gaussian PDF at 16,384 | 2.115 | 1.968 | 0.93 (0.90–0.94) |
| HalfNormal LogPDF at 16,384 | 0.290 | 0.287 | 1.00 (0.98–1.12) |
| Laplace LogPDF at 16,384 | 0.199 | 0.197 | 1.00 (0.90–1.13) |
| LogNormal LogPDF at 16,384 | 2.640 | 2.672 | 1.01 (0.99–1.04) |
| Logistic LogPDF at 16,384 | 4.572 | 4.532 | 1.01 (0.95–1.02) |
| StudentT LogPDF at 16,384 | 3.658 | 3.737 | 1.02 (0.98–1.11) |
| Uniform CDF at 16,384 | 0.451 | 0.461 | 1.02 (0.95–1.06) |
| Uniform PDF at 16,384 | 0.290 | 0.292 | 1.01 (0.87–1.03) |

**Loses more than 10%: none.**

## F1: each of 32 page spacings

Slow: over 1.15 times the median spacing of its pass. *Steady* spacings are slow in most passes, *stray* ones in fewer.

| Library | Row | bytes past | worst | steady | stray |
|---|---|---|---|---|---|
| old | Gaussian LogPDF at 1,024 | 32 | 1.18 | 0 | 5 |
| old | Gaussian LogPDF at 1,024 | 64 | 1.16 | 0 | 3 |
| old | Gaussian LogPDF at 1,024 | 96 | 1.17 | 1 | 1 |
| old | Gaussian LogPDF at 1,024 | 128 | 1.32 | 1 | 4 |
| old | Gaussian LogPDF at 1,024 | 2112 | 1.14 | 0 | 3 |
| old | Gaussian LogPDF at 16,384 | 32 | 1.20 | 0 | 17 |
| old | Gaussian LogPDF at 16,384 | 64 | 1.21 | 0 | 6 |
| old | Gaussian LogPDF at 16,384 | 96 | 1.22 | 0 | 15 |
| old | Gaussian LogPDF at 16,384 | 128 | 1.20 | 0 | 8 |
| old | Gaussian LogPDF at 16,384 | 2112 | 1.21 | 0 | 14 |
| old | Laplace LogPDF at 1,024 | 32 | 5.25 | 0 | 11 |
| old | Laplace LogPDF at 1,024 | 64 | 1.18 | 0 | 4 |
| old | Laplace LogPDF at 1,024 | 96 | 1.18 | 0 | 4 |
| old | Laplace LogPDF at 1,024 | 128 | 1.11 | 0 | 1 |
| old | Laplace LogPDF at 1,024 | 2112 | 1.03 | 0 | 2 |
| old | Laplace LogPDF at 16,384 | 32 | 1.79 | 1 | 8 |
| old | Laplace LogPDF at 16,384 | 64 | 1.32 | 1 | 1 |
| old | Laplace LogPDF at 16,384 | 96 | 1.20 | 1 | 2 |
| old | Laplace LogPDF at 16,384 | 128 | 1.16 | 1 | 1 |
| old | Laplace LogPDF at 16,384 | 2112 | 1.16 | 0 | 3 |
| old | Uniform CDF at 1,024 | 32 | 1.34 | 0 | 4 |
| old | Uniform CDF at 1,024 | 64 | 1.08 | 0 | 2 |
| old | Uniform CDF at 1,024 | 96 | 1.28 | 0 | 11 |
| old | Uniform CDF at 1,024 | 128 | 1.11 | 0 | 6 |
| old | Uniform CDF at 1,024 | 2112 | 1.21 | 0 | 6 |
| old | Uniform CDF at 16,384 | 32 | 1.43 | 1 | 1 |
| old | Uniform CDF at 16,384 | 64 | 1.15 | 1 | 0 |
| old | Uniform CDF at 16,384 | 96 | 1.06 | 0 | 1 |
| old | Uniform CDF at 16,384 | 128 | 1.05 | 0 | 0 |
| old | Uniform CDF at 16,384 | 2112 | 1.04 | 0 | 4 |
| new | Gaussian LogPDF at 1,024 | 32 | 1.11 | 0 | 6 |
| new | Gaussian LogPDF at 1,024 | 64 | 1.12 | 0 | 2 |
| new | Gaussian LogPDF at 1,024 | 96 | 1.14 | 0 | 2 |
| new | Gaussian LogPDF at 1,024 | 128 | 1.07 | 0 | 1 |
| new | Gaussian LogPDF at 1,024 | 2112 | 1.07 | 0 | 0 |
| new | Gaussian LogPDF at 16,384 | 32 | 1.19 | 0 | 6 |
| new | Gaussian LogPDF at 16,384 | 64 | 1.06 | 0 | 2 |
| new | Gaussian LogPDF at 16,384 | 96 | 1.16 | 0 | 2 |
| new | Gaussian LogPDF at 16,384 | 128 | 1.04 | 0 | 1 |
| new | Gaussian LogPDF at 16,384 | 2112 | 1.14 | 0 | 8 |
| new | Laplace LogPDF at 1,024 | 32 | 1.09 | 0 | 10 |
| new | Laplace LogPDF at 1,024 | 64 | 1.17 | 0 | 6 |
| new | Laplace LogPDF at 1,024 | 96 | 1.15 | 0 | 5 |
| new | Laplace LogPDF at 1,024 | 128 | 1.03 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 2112 | 1.03 | 0 | 0 |
| new | Laplace LogPDF at 16,384 | 32 | 2.64 | 1 | 5 |
| new | Laplace LogPDF at 16,384 | 64 | 1.65 | 1 | 2 |
| new | Laplace LogPDF at 16,384 | 96 | 1.40 | 1 | 9 |
| new | Laplace LogPDF at 16,384 | 128 | 1.28 | 1 | 7 |
| new | Laplace LogPDF at 16,384 | 2112 | 1.15 | 0 | 3 |
| new | Uniform CDF at 1,024 | 32 | 1.08 | 0 | 1 |
| new | Uniform CDF at 1,024 | 64 | 1.15 | 0 | 4 |
| new | Uniform CDF at 1,024 | 96 | 1.17 | 0 | 3 |
| new | Uniform CDF at 1,024 | 128 | 1.13 | 0 | 1 |
| new | Uniform CDF at 1,024 | 2112 | 1.06 | 0 | 1 |
| new | Uniform CDF at 16,384 | 32 | 1.42 | 1 | 0 |
| new | Uniform CDF at 16,384 | 64 | 1.23 | 1 | 6 |
| new | Uniform CDF at 16,384 | 96 | 1.17 | 1 | 14 |
| new | Uniform CDF at 16,384 | 128 | 1.06 | 0 | 0 |
| new | Uniform CDF at 16,384 | 2112 | 1.06 | 0 | 4 |

The library does not work around F1 (decided 2026-12-28), so this is for the record.

## Slow cells

Slow: over 1.5 times the median. First a bare loop without a break, in blocks of about 1 ms; a spell is a run of slow blocks.

| Pass | blocks | spells | slow, ms | longest, ms |
|---|---|---|---|---|
| 1 | 220836 | 8117 | 6196 | 45 |
| 2 | 27710 | 321 | 1527 | 347 |
| 3 | 26836 | 215 | 1224 | 346 |
| 4 | 27569 | 226 | 872 | 14 |
| 5 | 54034 | 974 | 2329 | 342 |

| Cell | buffers | cells | slow | slow throughout |
|---|---|---|---|---|
| 120 ms | fixed | 1250 | 9 | 4 |
| 120 ms | fresh | 1250 | 4 | 4 |
| 250 ms | fixed | 600 | 1 | 1 |
| 250 ms | fresh | 600 | 1 | 0 |
| 400 ms | fixed | 375 | 0 | 0 |
| 400 ms | fresh | 375 | 0 | 0 |

**The longest spell is 347 ms.** A slow spell can fill the capture's 0.25 s cell: settle longer cells or a better retake rule before step 5.

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 5 | 19 of 180 (10.6%) |
| align-old | 180 | 5 | 22 of 180 (12.2%) |
| blocking-new | 140 | 5 | 21 of 140 (15.0%) |
| blocking-old | 140 | 5 | 15 of 140 (10.7%) |
| spacings-new (half a page off) | 192 | 5 | 54 of 192 (28.1%) |
| spacings-old (half a page off) | 192 | 5 | 85 of 192 (44.3%) |

- `align-new_1`: clock pin (start): stood down, 46% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_1`: clock pin (end): stood down, 46% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_2`: clock pin (start): stood down, 40% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_2`: clock pin (end): stood down, 40% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_3`: clock pin (start): stood down, 41% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_3`: clock pin (end): stood down, 41% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_4`: clock pin (start): stood down, 36% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_4`: clock pin (end): stood down, 36% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_5`: clock pin (start): stood down, 41% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_5`: clock pin (end): stood down, 41% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_1`: clock pin (start): stood down, 64% of held level samples off the level (1.26807 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_1`: clock pin (end): stood down, 64% of held level samples off the level (1.26807 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_2`: clock pin (start): stood down, 44% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_2`: clock pin (end): stood down, 44% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_3`: clock pin (start): stood down, 39% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_3`: clock pin (end): stood down, 39% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_4`: clock pin (start): stood down, 40% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_4`: clock pin (end): stood down, 40% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_5`: clock pin (start): stood down, 98% of held level samples off the level (1.35986 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_5`: clock pin (end): stood down, 98% of held level samples off the level (1.35986 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_1`: clock pin (start): stood down, 40% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_1`: clock pin (end): stood down, 40% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_2`: clock pin (start): stood down, 94% of held level samples off the level (1.29077 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_2`: clock pin (end): stood down, 94% of held level samples off the level (1.29077 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_3`: clock pin (start): stood down, 48% of held level samples off the level (1.26343 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_3`: clock pin (end): stood down, 48% of held level samples off the level (1.26343 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_4`: clock pin (start): stood down, 42% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_4`: clock pin (end): stood down, 42% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_5`: clock pin (start): stood down, 40% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_5`: clock pin (end): stood down, 40% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_1`: clock pin (start): stood down, 36% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_1`: clock pin (end): stood down, 36% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_2`: clock pin (start): stood down, 92% of held level samples off the level (1.27368 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_2`: clock pin (end): stood down, 92% of held level samples off the level (1.27368 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_3`: clock pin (start): stood down, 42% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_3`: clock pin (end): stood down, 42% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_4`: clock pin (start): stood down, 40% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_4`: clock pin (end): stood down, 40% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_5`: clock pin (start): stood down, 47% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_5`: clock pin (end): stood down, 47% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `slowcells-new_1`: clock pin (start): stood down, 46% of held level samples off the level (1.26318 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `slowcells-new_1`: clock pin (end): stood down, 46% of held level samples off the level (1.26318 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `slowcells-new_2`: clock pin (start): stood down, 46% of held level samples off the level (1.26782 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `slowcells-new_2`: clock pin (end): stood down, 46% of held level samples off the level (1.26782 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `slowcells-new_3`: clock pin (start): stood down, 46% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `slowcells-new_3`: clock pin (end): stood down, 46% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `slowcells-new_4`: clock pin (start): stood down, 46% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `slowcells-new_4`: clock pin (end): stood down, 46% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `slowcells-new_5`: clock pin (start): stood down, 58% of held level samples off the level (1.26685 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `slowcells-new_5`: clock pin (end): stood down, 58% of held level samples off the level (1.26685 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-new_1`: clock pin (start): stood down, 42% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-new_1`: clock pin (end): stood down, 42% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-new_2`: clock pin (start): stood down, 40% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-new_2`: clock pin (end): stood down, 40% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-new_3`: clock pin (start): stood down, 44% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-new_3`: clock pin (end): stood down, 44% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-new_4`: clock pin (start): stood down, 45% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-new_4`: clock pin (end): stood down, 45% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-new_5`: clock pin (start): stood down, 42% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-new_5`: clock pin (end): stood down, 42% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-old_1`: clock pin (start): stood down, 48% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-old_1`: clock pin (end): stood down, 48% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-old_2`: clock pin (start): stood down, 86% of held level samples off the level (1.26660 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-old_2`: clock pin (end): stood down, 86% of held level samples off the level (1.26660 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-old_3`: clock pin (start): stood down, 45% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-old_3`: clock pin (end): stood down, 45% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-old_4`: clock pin (start): stood down, 38% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-old_4`: clock pin (end): stood down, 38% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-old_5`: clock pin (start): stood down, 93% of held level samples off the level (1.26733 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-old_5`: clock pin (end): stood down, 93% of held level samples off the level (1.26733 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
