# Step 4.4 check, C (AVX2)

Old 1b5d45f8, new 3ed57937; 3 passes, 2026-12-29 10:00 to 2026-12-29 10:44. Blocks and the short first block are decided on K and I.

## F2: blocks of 1,024 against one call

Above 1, blocks are faster. The last column removes the cost of a public call per block, which the library's own loop would not pay (an estimate from the two block sizes).

| Row | whole, ns | gain | gain without the calls |
|---|---|---|---|
| Exponential LogPDF at 102,400 | 0.331 | 0.88 (0.86–0.92) | 1.00 (0.94–1.10) |
| Exponential LogPDF at 512,000 | 0.452 | 0.94 (0.90–3.85) | 1.00 (0.88–5.06) |
| Gaussian CDF at 102,400 | 9.783 | 0.98 (0.96–1.00) | 0.99 (0.95–1.02) |
| Gaussian CDF at 512,000 | 13.722 | 1.18 (1.16–1.21) | 1.22 (1.14–1.23) |
| Gaussian LogPDF at 102,400 | 0.293 | 0.89 (0.84–0.94) | 1.01 (0.93–1.06) |
| Gaussian LogPDF at 512,000 | 0.469 | 0.94 (0.89–1.02) | 0.99 (0.84–1.07) |
| Gaussian PDF at 102,400 | 2.138 | 1.03 (1.02–1.05) | 1.07 (1.04–1.29) |
| Gaussian PDF at 512,000 | 3.253 | 1.10 (1.05–1.16) | 1.18 (1.00–1.18) |
| HalfNormal PDF at 102,400 | 2.370 | 1.04 (1.02–1.05) | 1.04 (1.02–1.08) |
| HalfNormal PDF at 512,000 | 3.296 | 1.08 (1.06–1.18) | 1.00 (1.00–1.15) |
| Laplace LogPDF at 102,400 | 0.296 | 0.91 (0.87–0.92) | 1.06 (0.92–1.07) |
| Laplace LogPDF at 512,000 | 0.465 | 0.98 (0.93–0.99) | 1.00 (0.91–1.04) |
| LogNormal LogPDF at 102,400 | 2.627 | 0.99 (0.96–1.00) | 1.00 (0.94–1.01) |
| LogNormal LogPDF at 512,000 | 2.908 | 1.01 (0.98–1.05) | 1.17 (1.04–1.46) |
| Pareto LogPDF at 102,400 | 2.627 | 1.04 (1.02–1.04) | 1.08 (1.06–1.09) |
| Pareto LogPDF at 512,000 | 3.605 | 1.27 (1.26–1.30) | 1.32 (1.27–1.61) |
| StudentT LogPDF at 102,400 | 3.822 | 0.99 (0.96–1.01) | 0.96 (0.93–1.04) |
| StudentT LogPDF at 512,000 | 5.434 | 1.03 (1.00–1.10) | 1.02 (1.00–1.08) |
| Uniform CDF at 102,400 | 0.449 | 0.91 (0.90–0.91) | 0.96 (0.95–1.02) |
| Uniform CDF at 512,000 | 0.590 | 0.92 (0.88–0.95) | 1.00 (0.90–1.21) |

**Over the limit of 1.10: Gaussian CDF at 512,000, Gaussian PDF at 512,000, Pareto LogPDF at 512,000.** This machine does not decide it.

Over it in the estimate only, so for the user to weigh: LogNormal LogPDF at 512,000.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 0.96 (0.95–1.00) | 1.08 (1.04–1.09) | 1.14 (1.04–1.14) |
| Exponential LogPDF at 4,096, 16 bytes off | 0.95 (0.94–0.97) | 1.09 (1.07–1.13) | 1.14 (1.14–1.17) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.02 (1.00–1.05) | 1.12 (1.11–1.15) | 1.09 (1.08–1.11) |
| Exponential LogPDF at 16,384, 16 bytes off | 1.02 (1.02–1.05) | 1.11 (1.10–1.15) | 1.09 (1.08–1.09) |
| Exponential LogPDF at 102,400, 8 bytes off | 0.98 (0.97–1.02) | 1.05 (1.02–1.05) | 1.05 (1.03–1.09) |
| Exponential LogPDF at 102,400, 16 bytes off | 1.02 (0.97–1.02) | 1.07 (1.06–1.08) | 1.06 (1.05–1.09) |
| Exponential PDF at 4,096, 8 bytes off | 1.05 (1.01–1.05) | 1.03 (0.99–1.06) | 0.98 (0.98–1.00) |
| Exponential PDF at 4,096, 16 bytes off | 1.04 (1.04–1.10) | 1.03 (1.01–1.07) | 0.98 (0.97–0.99) |
| Exponential PDF at 16,384, 8 bytes off | 1.05 (1.04–1.06) | 1.03 (1.01–1.09) | 0.97 (0.96–1.05) |
| Exponential PDF at 16,384, 16 bytes off | 1.06 (1.04–1.08) | 1.01 (1.00–1.06) | 0.97 (0.95–0.98) |
| Exponential PDF at 102,400, 8 bytes off | 1.05 (1.02–1.06) | 1.02 (1.01–1.05) | 0.99 (0.95–1.00) |
| Exponential PDF at 102,400, 16 bytes off | 1.06 (1.03–1.15) | 1.02 (1.01–1.04) | 0.97 (0.90–0.98) |
| Gaussian CDF at 4,096, 8 bytes off | 0.99 (0.93–1.02) | 0.99 (0.92–1.02) | 0.99 (0.99–1.00) |
| Gaussian CDF at 4,096, 16 bytes off | 1.00 (0.92–1.01) | 1.02 (0.91–1.02) | 1.01 (0.99–1.02) |
| Gaussian CDF at 16,384, 8 bytes off | 1.02 (1.01–1.03) | 1.02 (1.01–1.02) | 1.00 (0.98–1.02) |
| Gaussian CDF at 16,384, 16 bytes off | 1.02 (1.01–1.02) | 1.03 (1.02–1.04) | 1.00 (1.00–1.02) |
| Gaussian CDF at 102,400, 8 bytes off | 1.00 (0.94–1.01) | 0.99 (0.94–1.00) | 1.00 (0.98–1.00) |
| Gaussian CDF at 102,400, 16 bytes off | 1.00 (0.93–1.01) | 0.98 (0.94–1.01) | 1.00 (0.98–1.02) |
| Gaussian LogPDF at 4,096, 8 bytes off | 1.03 (0.91–1.05) | 1.06 (0.97–1.13) | 1.06 (1.01–1.09) |
| Gaussian LogPDF at 4,096, 16 bytes off | 1.01 (0.91–1.05) | 1.10 (0.99–1.11) | 1.08 (1.06–1.10) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.05 (1.03–1.06) | 1.11 (1.08–1.15) | 1.06 (1.02–1.11) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.04 (1.02–1.08) | 1.10 (1.09–1.11) | 1.06 (1.01–1.08) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.01 (0.95–1.12) | 1.07 (0.97–1.08) | 1.02 (0.96–1.06) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.04 (0.98–1.04) | 1.04 (0.97–1.08) | 1.00 (0.99–1.04) |
| Gaussian PDF at 4,096, 8 bytes off | 1.06 (1.03–1.06) | 1.02 (0.99–1.03) | 0.96 (0.96–0.96) |
| Gaussian PDF at 4,096, 16 bytes off | 1.08 (1.06–1.12) | 1.02 (1.01–1.02) | 0.94 (0.90–0.96) |
| Gaussian PDF at 16,384, 8 bytes off | 1.06 (1.06–1.07) | 1.06 (1.02–1.10) | 1.00 (0.96–1.03) |
| Gaussian PDF at 16,384, 16 bytes off | 1.06 (1.06–1.06) | 1.01 (1.01–1.01) | 0.96 (0.96–0.96) |
| Gaussian PDF at 102,400, 8 bytes off | 1.04 (1.04–1.06) | 1.00 (0.99–1.01) | 0.96 (0.95–0.96) |
| Gaussian PDF at 102,400, 16 bytes off | 1.04 (1.03–1.11) | 1.05 (0.98–1.05) | 0.95 (0.94–1.02) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.04 (1.01–1.04) | 1.17 (1.16–1.20) | 1.15 (1.12–1.15) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.01 (0.98–1.05) | 1.16 (1.11–1.17) | 1.13 (1.10–1.17) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 0.98 (0.98–1.02) | 1.14 (1.09–1.17) | 1.15 (1.11–1.16) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.02 (0.98–1.05) | 1.13 (1.12–1.14) | 1.11 (1.07–1.15) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.01 (0.97–1.09) | 1.09 (1.08–1.13) | 1.07 (1.04–1.10) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 1.01 (0.99–1.02) | 1.06 (1.05–1.07) | 1.05 (1.04–1.06) |
| Laplace LogPDF at 4,096, 8 bytes off | 0.97 (0.86–1.07) | 1.10 (0.98–1.16) | 1.14 (1.09–1.14) |
| Laplace LogPDF at 4,096, 16 bytes off | 0.95 (0.89–1.01) | 1.09 (0.97–1.15) | 1.14 (1.09–1.14) |
| Laplace LogPDF at 16,384, 8 bytes off | 1.06 (1.02–1.06) | 1.10 (1.08–1.11) | 1.04 (1.04–1.05) |
| Laplace LogPDF at 16,384, 16 bytes off | 1.07 (1.06–1.08) | 1.11 (1.09–1.14) | 1.04 (1.03–1.06) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.05 (0.97–1.07) | 1.07 (0.98–1.07) | 1.01 (1.00–1.02) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.03 (0.93–1.03) | 1.04 (0.98–1.07) | 1.04 (1.02–1.05) |
| LogNormal LogPDF at 4,096, 8 bytes off | 1.01 (0.97–1.02) | 1.06 (1.04–1.09) | 1.07 (1.03–1.09) |
| LogNormal LogPDF at 4,096, 16 bytes off | 1.03 (0.99–1.06) | 1.04 (1.01–1.08) | 1.03 (0.98–1.04) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.01 (1.00–1.03) | 1.03 (1.02–1.05) | 1.02 (1.00–1.03) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.02 (1.00–1.04) | 1.01 (1.01–1.05) | 1.00 (0.99–1.01) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.04 (1.04–1.14) | 1.04 (1.01–1.05) | 0.98 (0.92–1.01) |
| LogNormal LogPDF at 102,400, 16 bytes off | 1.01 (1.00–1.04) | 1.02 (1.02–1.05) | 1.02 (1.01–1.02) |
| Logistic LogPDF at 4,096, 8 bytes off | 0.99 (0.96–1.02) | 0.99 (0.99–1.04) | 1.02 (1.00–1.02) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.01 (0.97–1.04) | 0.99 (0.94–1.03) | 0.98 (0.97–0.99) |
| Logistic LogPDF at 16,384, 8 bytes off | 1.03 (1.02–1.08) | 1.00 (0.98–1.01) | 0.96 (0.93–0.98) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.02 (1.02–1.03) | 1.01 (0.96–1.01) | 0.98 (0.94–0.99) |
| Logistic LogPDF at 102,400, 8 bytes off | 1.01 (1.01–1.02) | 1.01 (1.00–1.04) | 1.00 (0.98–1.03) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.02 (1.00–1.05) | 1.01 (1.01–1.03) | 0.99 (0.97–1.03) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.02 (1.01–1.04) | 1.02 (1.01–1.03) | 0.99 (0.99–1.01) |
| StudentT LogPDF at 4,096, 16 bytes off | 1.03 (1.03–1.04) | 1.02 (1.00–1.03) | 0.99 (0.97–0.99) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.04 (1.04–1.06) | 1.01 (0.96–1.03) | 0.97 (0.92–0.97) |
| StudentT LogPDF at 16,384, 16 bytes off | 1.02 (1.02–1.06) | 1.01 (1.01–1.05) | 0.98 (0.96–1.03) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.01 (1.01–1.03) | 1.00 (0.99–1.00) | 0.97 (0.97–0.98) |
| StudentT LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.01) | 1.02 (1.00–1.04) | 1.01 (1.00–1.03) |
| Uniform CDF at 4,096, 8 bytes off | 1.00 (0.98–1.03) | 1.02 (1.01–1.09) | 1.05 (1.01–1.05) |
| Uniform CDF at 4,096, 16 bytes off | 1.01 (1.00–1.08) | 1.03 (1.03–1.04) | 1.03 (0.95–1.03) |
| Uniform CDF at 16,384, 8 bytes off | 0.98 (0.98–0.99) | 0.96 (0.94–1.00) | 0.98 (0.97–1.01) |
| Uniform CDF at 16,384, 16 bytes off | 0.96 (0.94–1.00) | 0.95 (0.95–1.02) | 1.01 (0.99–1.02) |
| Uniform CDF at 102,400, 8 bytes off | 1.00 (1.00–1.02) | 1.01 (0.99–1.03) | 1.00 (0.96–1.03) |
| Uniform CDF at 102,400, 16 bytes off | 0.97 (0.96–0.99) | 1.00 (0.97–1.03) | 1.03 (1.01–1.04) |
| Uniform PDF at 4,096, 8 bytes off | 1.00 (0.96–1.07) | 1.16 (1.06–1.18) | 1.10 (1.08–1.18) |
| Uniform PDF at 4,096, 16 bytes off | 1.03 (0.92–1.07) | 1.18 (1.08–1.21) | 1.15 (1.13–1.17) |
| Uniform PDF at 16,384, 8 bytes off | 1.02 (0.99–1.05) | 1.12 (1.11–1.15) | 1.09 (1.09–1.13) |
| Uniform PDF at 16,384, 16 bytes off | 1.00 (1.00–1.02) | 1.17 (1.15–1.18) | 1.14 (1.14–1.18) |
| Uniform PDF at 102,400, 8 bytes off | 1.02 (1.01–1.05) | 1.17 (1.11–1.18) | 1.11 (1.09–1.17) |
| Uniform PDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.11 (1.11–1.13) | 1.11 (1.11–1.13) |

Over 1.10 when off: 0 of 72 (0.0%). Brought to it or below by the head: none. Slower by over 3% with it: Exponential LogPDF at 4,096, 8 bytes off, Exponential LogPDF at 4,096, 16 bytes off, Exponential LogPDF at 16,384, 8 bytes off, Exponential LogPDF at 16,384, 16 bytes off, Exponential LogPDF at 102,400, 8 bytes off, Exponential LogPDF at 102,400, 16 bytes off, Gaussian LogPDF at 4,096, 8 bytes off, Gaussian LogPDF at 4,096, 16 bytes off, Gaussian LogPDF at 16,384, 8 bytes off, Gaussian LogPDF at 16,384, 16 bytes off, HalfNormal LogPDF at 4,096, 8 bytes off, HalfNormal LogPDF at 4,096, 16 bytes off, HalfNormal LogPDF at 16,384, 8 bytes off, HalfNormal LogPDF at 16,384, 16 bytes off, HalfNormal LogPDF at 102,400, 8 bytes off, HalfNormal LogPDF at 102,400, 16 bytes off, Laplace LogPDF at 4,096, 8 bytes off, Laplace LogPDF at 4,096, 16 bytes off, Laplace LogPDF at 16,384, 8 bytes off, Laplace LogPDF at 16,384, 16 bytes off, Laplace LogPDF at 102,400, 16 bytes off, LogNormal LogPDF at 4,096, 8 bytes off, Uniform CDF at 4,096, 8 bytes off, Uniform PDF at 4,096, 8 bytes off, Uniform PDF at 4,096, 16 bytes off, Uniform PDF at 16,384, 8 bytes off, Uniform PDF at 16,384, 16 bytes off, Uniform PDF at 102,400, 8 bytes off, Uniform PDF at 102,400, 16 bytes off.

**The short first block does not meet its limits**: no reason to build it here.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 1,024 | 0.577 | 0.281 | 0.49 (0.48–0.52) |
| Exponential LogPDF at 4,096 | 0.643 | 0.272 | 0.42 (0.40–0.44) |
| Exponential LogPDF at 32,768 | 0.797 | 0.325 | 0.41 (0.40–0.43) |
| Exponential LogPDF at 102,400 | 0.864 | 0.331 | 0.39 (0.38–0.39) |
| Exponential LogPDF at 512,000 | 1.346 | 0.452 | 0.34 (0.33–1.40) |
| Gaussian CDF at 1,024 | 8.782 | 8.780 | 1.00 (0.91–1.02) |
| Gaussian CDF at 4,096 | 9.276 | 9.231 | 1.00 (0.99–1.00) |
| Gaussian CDF at 32,768 | 9.646 | 9.716 | 1.01 (0.98–1.03) |
| Gaussian CDF at 102,400 | 9.890 | 9.783 | 1.00 (0.98–1.00) |
| Gaussian CDF at 512,000 | 16.037 | 13.722 | 0.86 (0.85–0.86) |
| Gaussian LogPDF at 1,024 | 0.349 | 0.221 | 0.63 (0.61–0.68) |
| Gaussian LogPDF at 4,096 | 0.422 | 0.202 | 0.47 (0.47–0.48) |
| Gaussian LogPDF at 32,768 | 0.642 | 0.300 | 0.46 (0.45–0.47) |
| Gaussian LogPDF at 102,400 | 0.799 | 0.293 | 0.37 (0.36–0.37) |
| Gaussian LogPDF at 512,000 | 1.357 | 0.469 | 0.34 (0.32–0.36) |
| Gaussian PDF at 1,024 | 1.999 | 1.957 | 0.99 (0.97–0.99) |
| Gaussian PDF at 4,096 | 2.102 | 1.925 | 0.92 (0.91–0.95) |
| Gaussian PDF at 32,768 | 2.286 | 2.051 | 0.90 (0.89–0.94) |
| Gaussian PDF at 102,400 | 2.478 | 2.138 | 0.87 (0.80–0.87) |
| Gaussian PDF at 512,000 | 4.165 | 3.253 | 0.77 (0.76–0.79) |
| HalfNormal PDF at 1,024 | 2.324 | 2.156 | 0.93 (0.92–0.94) |
| HalfNormal PDF at 4,096 | 2.417 | 2.223 | 0.93 (0.91–0.94) |
| HalfNormal PDF at 32,768 | 2.555 | 2.382 | 0.93 (0.91–0.94) |
| HalfNormal PDF at 102,400 | 2.674 | 2.370 | 0.90 (0.87–0.91) |
| HalfNormal PDF at 512,000 | 4.442 | 3.296 | 0.76 (0.74–0.76) |
| Laplace LogPDF at 1,024 | 0.993 | 0.219 | 0.22 (0.21–0.22) |
| Laplace LogPDF at 4,096 | 1.067 | 0.206 | 0.19 (0.19–0.21) |
| Laplace LogPDF at 32,768 | 1.276 | 0.287 | 0.23 (0.22–0.24) |
| Laplace LogPDF at 102,400 | 1.446 | 0.296 | 0.20 (0.20–0.21) |
| Laplace LogPDF at 512,000 | 2.387 | 0.465 | 0.20 (0.19–0.20) |
| LogNormal LogPDF at 1,024 | 3.130 | 2.616 | 0.84 (0.83–0.85) |
| LogNormal LogPDF at 4,096 | 3.273 | 2.667 | 0.81 (0.79–0.85) |
| LogNormal LogPDF at 32,768 | 3.244 | 2.637 | 0.82 (0.80–0.83) |
| LogNormal LogPDF at 102,400 | 3.321 | 2.627 | 0.79 (0.76–0.80) |
| LogNormal LogPDF at 512,000 | 3.770 | 2.908 | 0.78 (0.77–0.79) |
| Pareto LogPDF at 1,024 | 2.840 | 2.554 | 0.90 (0.89–0.95) |
| Pareto LogPDF at 4,096 | 2.856 | 2.602 | 0.91 (0.88–0.91) |
| Pareto LogPDF at 32,768 | 2.942 | 2.615 | 0.88 (0.88–0.90) |
| Pareto LogPDF at 102,400 | 3.015 | 2.627 | 0.87 (0.85–0.90) |
| Pareto LogPDF at 512,000 | 4.407 | 3.605 | 0.81 (0.80–0.84) |
| StudentT LogPDF at 1,024 | 3.358 | 3.647 | 1.10 (1.07–1.11) |
| StudentT LogPDF at 4,096 | 3.411 | 3.691 | 1.08 (1.07–1.09) |
| StudentT LogPDF at 32,768 | 3.662 | 3.849 | 1.05 (1.05–1.05) |
| StudentT LogPDF at 102,400 | 3.880 | 3.822 | 0.99 (0.97–0.99) |
| StudentT LogPDF at 512,000 | 6.567 | 5.434 | 0.83 (0.80–0.87) |
| Uniform CDF at 1,024 | 1.084 | 0.482 | 0.45 (0.44–0.46) |
| Uniform CDF at 4,096 | 1.061 | 0.456 | 0.42 (0.42–0.43) |
| Uniform CDF at 32,768 | 1.075 | 0.449 | 0.41 (0.41–0.42) |
| Uniform CDF at 102,400 | 1.115 | 0.449 | 0.41 (0.40–0.42) |
| Uniform CDF at 512,000 | 1.400 | 0.590 | 0.42 (0.42–0.43) |
| Exponential LogPDF at 16,384 | 0.629 | 0.265 | 0.43 (0.40–0.44) |
| Exponential PDF at 16,384 | 2.365 | 2.221 | 0.94 (0.94–0.96) |
| Gaussian CDF at 16,384 | 9.383 | 9.544 | 1.01 (1.01–1.02) |
| Gaussian LogPDF at 16,384 | 0.459 | 0.188 | 0.42 (0.41–0.43) |
| Gaussian PDF at 16,384 | 2.109 | 1.949 | 0.92 (0.92–0.93) |
| HalfNormal LogPDF at 16,384 | 0.767 | 0.286 | 0.37 (0.37–0.38) |
| Laplace LogPDF at 16,384 | 1.139 | 0.186 | 0.17 (0.16–0.17) |
| LogNormal LogPDF at 16,384 | 3.222 | 2.622 | 0.84 (0.77–0.84) |
| Logistic LogPDF at 16,384 | 5.239 | 4.443 | 0.84 (0.84–0.89) |
| StudentT LogPDF at 16,384 | 3.585 | 3.726 | 1.05 (1.00–1.07) |
| Uniform CDF at 16,384 | 1.072 | 0.472 | 0.42 (0.08–0.44) |
| Uniform PDF at 16,384 | 0.371 | 0.279 | 0.75 (0.75–0.79) |

**Loses more than 10%: none.**

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 3 | 15 of 180 (8.3%) |
| align-old | 180 | 3 | 8 of 180 (4.4%) |
| blocking-new | 140 | 3 | 10 of 140 (7.1%) |
| blocking-old | 140 | 3 | 5 of 140 (3.6%) |

- `align-new_1`: clock pin (start): stood down, 45% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_1`: clock pin (end): stood down, 45% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_2`: clock pin (start): stood down, 90% of held level samples off the level (1.29004 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_2`: clock pin (end): stood down, 90% of held level samples off the level (1.29004 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_3`: clock pin (start): stood down, 46% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_3`: clock pin (end): stood down, 46% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_1`: clock pin (start): stood down, 46% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_1`: clock pin (end): stood down, 46% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_2`: clock pin (start): stood down, 39% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_2`: clock pin (end): stood down, 39% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_3`: clock pin (start): stood down, 42% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_3`: clock pin (end): stood down, 42% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_1`: clock pin (start): stood down, 98% of held level samples off the level (1.29419 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_1`: clock pin (end): stood down, 98% of held level samples off the level (1.29419 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_2`: clock pin (start): stood down, 48% of held level samples off the level (1.26538 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_2`: clock pin (end): stood down, 48% of held level samples off the level (1.26538 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_3`: clock pin (start): stood down, 46% of held level samples off the level (1.26416 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_3`: clock pin (end): stood down, 46% of held level samples off the level (1.26416 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_1`: clock pin (start): stood down, 55% of held level samples off the level (1.26855 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_1`: clock pin (end): stood down, 55% of held level samples off the level (1.26855 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_2`: clock pin (start): stood down, 44% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_2`: clock pin (end): stood down, 44% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_3`: clock pin (start): stood down, 40% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_3`: clock pin (end): stood down, 40% of held level samples off the level (1.26270 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
