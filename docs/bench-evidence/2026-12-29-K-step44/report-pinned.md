# Step 4.4 check, K (AVX2)

Old ce9a9429, new 3ed57937; 5 passes, 2026-12-29 10:50 to 2026-12-29 12:00. Blocks and the short first block are decided on K and I.

## F2: blocks of 1,024 against one call

Above 1, blocks are faster. The last column removes the cost of a public call per block, which the library's own loop would not pay (an estimate from the two block sizes).

| Row | whole, ns | gain | gain without the calls |
|---|---|---|---|
| Exponential LogPDF at 102,400 | 0.385 | 0.89 (0.88–0.91) | 1.00 (0.97–1.04) |
| Exponential LogPDF at 512,000 | 0.500 | 0.91 (0.91–0.92) | 1.00 (0.98–1.02) |
| Gaussian CDF at 102,400 | 13.236 | 0.99 (0.99–0.99) | 1.00 (0.99–1.00) |
| Gaussian CDF at 512,000 | 13.639 | 1.00 (0.99–1.01) | 1.01 (1.00–1.02) |
| Gaussian LogPDF at 102,400 | 0.341 | 0.90 (0.87–0.91) | 1.03 (0.96–1.03) |
| Gaussian LogPDF at 512,000 | 0.474 | 0.93 (0.92–0.97) | 1.01 (0.99–1.09) |
| Gaussian PDF at 102,400 | 2.701 | 1.03 (1.03–1.04) | 1.07 (1.06–1.07) |
| Gaussian PDF at 512,000 | 2.822 | 1.03 (1.00–1.03) | 1.06 (1.00–1.11) |
| HalfNormal PDF at 102,400 | 2.932 | 1.01 (1.01–1.02) | 1.04 (1.04–1.05) |
| HalfNormal PDF at 512,000 | 3.204 | 1.06 (1.05–1.07) | 1.09 (1.08–1.12) |
| Laplace LogPDF at 102,400 | 0.341 | 0.90 (0.85–0.92) | 0.99 (0.88–1.05) |
| Laplace LogPDF at 512,000 | 0.467 | 0.93 (0.92–0.95) | 1.01 (0.97–1.02) |
| LogNormal LogPDF at 102,400 | 3.477 | 1.00 (1.00–1.00) | 1.02 (1.02–1.02) |
| LogNormal LogPDF at 512,000 | 3.531 | 1.00 (1.00–1.00) | 1.02 (1.02–1.03) |
| Pareto LogPDF at 102,400 | 3.436 | 1.01 (1.01–1.01) | 1.03 (1.03–1.07) |
| Pareto LogPDF at 512,000 | 3.671 | 1.06 (1.05–1.10) | 1.09 (1.07–1.13) |
| StudentT LogPDF at 102,400 | 4.731 | 1.01 (1.01–1.01) | 1.03 (1.03–1.03) |
| StudentT LogPDF at 512,000 | 5.134 | 1.06 (1.06–1.08) | 1.08 (1.07–1.15) |
| Uniform CDF at 102,400 | 0.576 | 0.92 (0.92–0.93) | 1.00 (1.00–1.00) |
| Uniform CDF at 512,000 | 0.635 | 0.93 (0.92–0.93) | 1.00 (0.99–1.01) |

**No row gains over 1.10.** Blocks are not needed here.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 1.02 (1.01–1.02) | 1.17 (1.17–1.18) | 1.15 (1.15–1.16) |
| Exponential LogPDF at 4,096, 16 bytes off | 1.02 (1.02–1.11) | 1.19 (1.19–1.20) | 1.17 (1.07–1.18) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.02 (1.02–2.98) | 1.15 (1.14–1.16) | 1.13 (0.39–1.13) |
| Exponential LogPDF at 16,384, 16 bytes off | 1.03 (1.02–1.03) | 1.17 (1.16–1.17) | 1.13 (1.12–1.14) |
| Exponential LogPDF at 102,400, 8 bytes off | 1.01 (0.99–1.02) | 1.08 (1.07–1.10) | 1.08 (1.07–1.08) |
| Exponential LogPDF at 102,400, 16 bytes off | 1.01 (0.99–2.41) | 1.09 (1.08–1.11) | 1.09 (0.45–1.10) |
| Exponential PDF at 4,096, 8 bytes off | 1.04 (1.04–1.53) | 1.04 (1.04–1.04) | 1.00 (0.68–1.00) |
| Exponential PDF at 4,096, 16 bytes off | 1.04 (1.04–1.04) | 1.04 (1.04–1.04) | 1.00 (1.00–1.00) |
| Exponential PDF at 16,384, 8 bytes off | 1.04 (1.04–1.05) | 1.04 (1.03–1.04) | 0.99 (0.99–0.99) |
| Exponential PDF at 16,384, 16 bytes off | 1.05 (1.04–1.05) | 1.04 (1.03–1.04) | 0.99 (0.99–0.99) |
| Exponential PDF at 102,400, 8 bytes off | 1.04 (1.04–1.05) | 1.02 (1.02–1.03) | 0.98 (0.98–0.98) |
| Exponential PDF at 102,400, 16 bytes off | 1.04 (1.03–1.04) | 1.02 (1.02–1.02) | 0.98 (0.98–0.99) |
| Gaussian CDF at 4,096, 8 bytes off | 1.01 (1.00–1.04) | 1.01 (1.01–1.01) | 1.00 (0.97–1.01) |
| Gaussian CDF at 4,096, 16 bytes off | 1.00 (1.00–1.17) | 1.01 (1.01–1.01) | 1.01 (0.87–1.01) |
| Gaussian CDF at 16,384, 8 bytes off | 1.01 (1.00–1.16) | 1.01 (1.01–1.01) | 1.00 (0.87–1.00) |
| Gaussian CDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.01 (1.01–1.01) | 1.01 (1.00–1.01) |
| Gaussian CDF at 102,400, 8 bytes off | 1.01 (1.00–1.14) | 1.00 (1.00–1.01) | 1.00 (0.88–1.00) |
| Gaussian CDF at 102,400, 16 bytes off | 1.00 (1.00–1.03) | 1.00 (1.00–1.01) | 1.00 (0.98–1.01) |
| Gaussian LogPDF at 4,096, 8 bytes off | 1.02 (1.00–1.02) | 1.14 (1.12–1.15) | 1.12 (1.11–1.13) |
| Gaussian LogPDF at 4,096, 16 bytes off | 1.03 (1.01–1.04) | 1.14 (1.12–1.15) | 1.11 (1.10–1.12) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.03 (1.01–1.03) | 1.10 (1.09–1.11) | 1.08 (1.06–1.09) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.04 (1.01–1.79) | 1.12 (1.09–1.14) | 1.08 (0.63–1.08) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.03 (1.01–1.03) | 1.05 (1.02–1.07) | 1.02 (1.00–1.05) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.03 (1.00–1.03) | 1.05 (1.02–1.07) | 1.02 (1.02–1.05) |
| Gaussian PDF at 4,096, 8 bytes off | 1.06 (1.03–1.06) | 1.03 (1.02–1.03) | 0.97 (0.97–0.99) |
| Gaussian PDF at 4,096, 16 bytes off | 1.06 (1.06–1.06) | 1.02 (1.02–1.03) | 0.97 (0.97–0.97) |
| Gaussian PDF at 16,384, 8 bytes off | 1.05 (1.05–1.06) | 1.02 (1.01–1.02) | 0.96 (0.96–0.96) |
| Gaussian PDF at 16,384, 16 bytes off | 1.06 (1.06–1.64) | 1.02 (1.02–1.02) | 0.96 (0.62–0.96) |
| Gaussian PDF at 102,400, 8 bytes off | 1.04 (1.04–1.04) | 1.01 (1.01–1.01) | 0.97 (0.97–0.97) |
| Gaussian PDF at 102,400, 16 bytes off | 1.04 (1.03–1.04) | 1.01 (1.00–1.01) | 0.97 (0.97–0.97) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.02 (1.01–2.81) | 1.19 (1.19–1.19) | 1.17 (0.42–1.17) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.02 (1.02–1.02) | 1.19 (1.19–1.19) | 1.17 (1.17–1.17) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 1.02 (1.01–2.82) | 1.16 (1.16–1.17) | 1.14 (0.41–1.14) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.03 (1.01–1.03) | 1.17 (1.16–1.18) | 1.15 (1.13–1.15) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.00 (0.99–1.01) | 1.10 (1.09–1.12) | 1.10 (1.10–1.11) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 1.02 (0.99–1.03) | 1.11 (1.09–1.11) | 1.09 (1.08–1.10) |
| Laplace LogPDF at 4,096, 8 bytes off | 1.03 (0.99–1.04) | 1.13 (1.09–1.13) | 1.09 (1.09–1.10) |
| Laplace LogPDF at 4,096, 16 bytes off | 1.02 (0.99–1.03) | 1.12 (1.10–1.14) | 1.10 (1.09–1.11) |
| Laplace LogPDF at 16,384, 8 bytes off | 1.03 (1.02–1.03) | 1.07 (1.06–1.08) | 1.05 (1.03–1.06) |
| Laplace LogPDF at 16,384, 16 bytes off | 1.04 (1.02–1.09) | 1.10 (1.07–1.13) | 1.06 (1.04–1.06) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.03 (1.01–2.53) | 1.04 (1.04–1.07) | 1.03 (0.41–1.04) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.01 (1.01–1.03) | 1.04 (1.02–1.07) | 1.03 (1.01–1.04) |
| LogNormal LogPDF at 4,096, 8 bytes off | 1.01 (1.01–1.01) | 1.03 (1.03–1.03) | 1.02 (1.02–1.03) |
| LogNormal LogPDF at 4,096, 16 bytes off | 1.01 (1.01–1.01) | 1.03 (1.03–1.03) | 1.02 (1.02–1.02) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.01 (1.01–1.01) | 1.03 (1.02–1.03) | 1.02 (1.02–1.02) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.01 (1.01–1.01) | 1.02 (1.02–1.03) | 1.02 (1.02–1.02) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.01 (1.01–1.28) | 1.02 (1.02–1.02) | 1.01 (0.80–1.02) |
| LogNormal LogPDF at 102,400, 16 bytes off | 1.01 (1.01–1.01) | 1.02 (1.02–1.02) | 1.02 (1.01–1.02) |
| Logistic LogPDF at 4,096, 8 bytes off | 1.03 (1.02–1.03) | 1.01 (1.01–1.01) | 0.98 (0.98–0.98) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.03 (1.02–1.03) | 1.01 (1.01–1.01) | 0.98 (0.98–0.99) |
| Logistic LogPDF at 16,384, 8 bytes off | 1.03 (1.02–1.35) | 1.00 (1.00–1.00) | 0.97 (0.74–0.98) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.03 (1.02–1.35) | 1.00 (0.99–1.00) | 0.96 (0.74–0.98) |
| Logistic LogPDF at 102,400, 8 bytes off | 1.03 (1.02–1.03) | 1.00 (1.00–1.01) | 0.97 (0.97–0.98) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.03 (1.02–1.03) | 1.00 (0.99–1.01) | 0.97 (0.97–0.98) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.02 (1.02–1.37) | 1.02 (1.02–1.02) | 1.00 (0.75–1.00) |
| StudentT LogPDF at 4,096, 16 bytes off | 1.02 (1.02–1.36) | 1.02 (1.02–1.02) | 1.00 (0.75–1.00) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.02 (1.02–1.37) | 1.01 (1.01–1.02) | 0.99 (0.74–0.99) |
| StudentT LogPDF at 16,384, 16 bytes off | 1.02 (1.02–1.03) | 1.01 (1.01–1.02) | 0.99 (0.99–0.99) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.02 (1.02–1.32) | 1.01 (1.01–1.01) | 0.99 (0.77–0.99) |
| StudentT LogPDF at 102,400, 16 bytes off | 1.02 (1.02–1.02) | 1.01 (1.01–1.01) | 0.99 (0.98–0.99) |
| Uniform CDF at 4,096, 8 bytes off | 1.00 (1.00–1.56) | 1.02 (1.02–1.02) | 1.02 (0.66–1.02) |
| Uniform CDF at 4,096, 16 bytes off | 1.00 (1.00–1.01) | 1.02 (1.02–1.02) | 1.02 (1.01–1.02) |
| Uniform CDF at 16,384, 8 bytes off | 1.00 (1.00–1.01) | 1.01 (1.00–1.01) | 1.01 (0.99–1.01) |
| Uniform CDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.01 (1.00–1.01) | 1.01 (1.01–1.01) |
| Uniform CDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.01) | 1.00 (1.00–1.01) |
| Uniform CDF at 102,400, 16 bytes off | 1.00 (1.00–1.05) | 1.00 (1.00–1.00) | 1.00 (0.95–1.00) |
| Uniform PDF at 4,096, 8 bytes off | 1.01 (1.01–1.01) | 1.21 (1.21–1.21) | 1.20 (1.19–1.20) |
| Uniform PDF at 4,096, 16 bytes off | 1.01 (1.01–1.01) | 1.21 (1.21–1.22) | 1.20 (1.20–1.20) |
| Uniform PDF at 16,384, 8 bytes off | 1.01 (1.01–1.01) | 1.19 (1.18–1.19) | 1.18 (1.17–1.18) |
| Uniform PDF at 16,384, 16 bytes off | 1.02 (1.02–2.73) | 1.20 (1.18–1.20) | 1.18 (0.44–1.18) |
| Uniform PDF at 102,400, 8 bytes off | 1.01 (0.99–1.02) | 1.13 (1.12–1.14) | 1.13 (1.10–1.13) |
| Uniform PDF at 102,400, 16 bytes off | 1.00 (0.99–1.01) | 1.13 (1.12–1.14) | 1.13 (1.13–1.14) |

Over 1.10 when off: 0 of 72 (0.0%). Brought to it or below by the head: none. Slower by over 3% with it: Exponential LogPDF at 4,096, 8 bytes off, Exponential LogPDF at 4,096, 16 bytes off, Exponential LogPDF at 16,384, 8 bytes off, Exponential LogPDF at 16,384, 16 bytes off, Exponential LogPDF at 102,400, 8 bytes off, Exponential LogPDF at 102,400, 16 bytes off, Gaussian LogPDF at 4,096, 8 bytes off, Gaussian LogPDF at 4,096, 16 bytes off, Gaussian LogPDF at 16,384, 8 bytes off, Gaussian LogPDF at 16,384, 16 bytes off, HalfNormal LogPDF at 4,096, 8 bytes off, HalfNormal LogPDF at 4,096, 16 bytes off, HalfNormal LogPDF at 16,384, 8 bytes off, HalfNormal LogPDF at 16,384, 16 bytes off, HalfNormal LogPDF at 102,400, 8 bytes off, HalfNormal LogPDF at 102,400, 16 bytes off, Laplace LogPDF at 4,096, 8 bytes off, Laplace LogPDF at 4,096, 16 bytes off, Laplace LogPDF at 16,384, 8 bytes off, Laplace LogPDF at 16,384, 16 bytes off, Laplace LogPDF at 102,400, 8 bytes off, Laplace LogPDF at 102,400, 16 bytes off, Uniform PDF at 4,096, 8 bytes off, Uniform PDF at 4,096, 16 bytes off, Uniform PDF at 16,384, 8 bytes off, Uniform PDF at 16,384, 16 bytes off, Uniform PDF at 102,400, 8 bytes off, Uniform PDF at 102,400, 16 bytes off.

**The short first block does not meet its limits**: no reason to build it here.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 1,024 | 0.343 | 0.342 | 1.00 (0.97–1.00) |
| Exponential LogPDF at 4,096 | 0.329 | 0.326 | 0.99 (0.98–1.12) |
| Exponential LogPDF at 32,768 | 0.393 | 0.390 | 0.99 (0.99–1.03) |
| Exponential LogPDF at 102,400 | 0.388 | 0.385 | 0.99 (0.99–1.02) |
| Exponential LogPDF at 512,000 | 0.506 | 0.500 | 0.98 (0.93–1.04) |
| Gaussian CDF at 1,024 | 12.011 | 12.155 | 1.01 (1.01–1.02) |
| Gaussian CDF at 4,096 | 12.563 | 12.595 | 1.00 (0.99–1.01) |
| Gaussian CDF at 32,768 | 13.303 | 13.247 | 1.00 (0.99–1.00) |
| Gaussian CDF at 102,400 | 13.493 | 13.236 | 0.98 (0.98–0.98) |
| Gaussian CDF at 512,000 | 13.783 | 13.639 | 0.99 (0.94–1.00) |
| Gaussian LogPDF at 1,024 | 0.405 | 0.269 | 0.66 (0.66–0.67) |
| Gaussian LogPDF at 4,096 | 0.517 | 0.240 | 0.46 (0.45–0.48) |
| Gaussian LogPDF at 32,768 | 0.777 | 0.346 | 0.44 (0.43–0.45) |
| Gaussian LogPDF at 102,400 | 0.978 | 0.341 | 0.35 (0.34–0.35) |
| Gaussian LogPDF at 512,000 | 1.109 | 0.474 | 0.42 (0.40–0.45) |
| Gaussian PDF at 1,024 | 2.549 | 2.495 | 0.98 (0.98–0.98) |
| Gaussian PDF at 4,096 | 2.651 | 2.462 | 0.93 (0.92–0.94) |
| Gaussian PDF at 32,768 | 2.900 | 2.605 | 0.90 (0.88–0.90) |
| Gaussian PDF at 102,400 | 3.124 | 2.701 | 0.86 (0.86–0.87) |
| Gaussian PDF at 512,000 | 3.270 | 2.822 | 0.86 (0.83–0.87) |
| HalfNormal PDF at 1,024 | 2.789 | 2.788 | 1.00 (1.00–1.00) |
| HalfNormal PDF at 4,096 | 2.797 | 2.796 | 1.00 (0.99–1.00) |
| HalfNormal PDF at 32,768 | 2.942 | 2.939 | 1.00 (0.99–1.00) |
| HalfNormal PDF at 102,400 | 2.943 | 2.932 | 1.00 (0.99–1.00) |
| HalfNormal PDF at 512,000 | 3.216 | 3.204 | 0.99 (0.98–1.00) |
| Laplace LogPDF at 1,024 | 0.267 | 0.267 | 1.00 (0.98–1.00) |
| Laplace LogPDF at 4,096 | 0.235 | 0.235 | 1.00 (0.97–1.02) |
| Laplace LogPDF at 32,768 | 0.344 | 0.344 | 1.00 (0.97–1.00) |
| Laplace LogPDF at 102,400 | 0.339 | 0.341 | 1.00 (0.98–1.02) |
| Laplace LogPDF at 512,000 | 0.469 | 0.467 | 0.98 (0.94–1.07) |
| LogNormal LogPDF at 1,024 | 3.457 | 3.459 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 4,096 | 3.468 | 3.469 | 1.00 (0.99–1.00) |
| LogNormal LogPDF at 32,768 | 3.477 | 3.476 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 102,400 | 3.476 | 3.477 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 512,000 | 3.528 | 3.531 | 1.00 (1.00–1.00) |
| Pareto LogPDF at 1,024 | 3.390 | 3.390 | 1.00 (1.00–1.00) |
| Pareto LogPDF at 4,096 | 3.374 | 3.374 | 1.00 (0.99–1.00) |
| Pareto LogPDF at 32,768 | 3.438 | 3.441 | 1.00 (1.00–1.15) |
| Pareto LogPDF at 102,400 | 3.434 | 3.436 | 1.00 (1.00–1.01) |
| Pareto LogPDF at 512,000 | 3.660 | 3.671 | 1.01 (0.99–1.06) |
| StudentT LogPDF at 1,024 | 4.543 | 4.555 | 1.00 (1.00–1.02) |
| StudentT LogPDF at 4,096 | 4.596 | 4.551 | 0.99 (0.99–0.99) |
| StudentT LogPDF at 32,768 | 4.897 | 4.709 | 0.96 (0.96–0.96) |
| StudentT LogPDF at 102,400 | 5.220 | 4.731 | 0.91 (0.86–0.91) |
| StudentT LogPDF at 512,000 | 5.518 | 5.134 | 0.93 (0.92–0.95) |
| Uniform CDF at 1,024 | 0.614 | 0.613 | 1.00 (1.00–1.00) |
| Uniform CDF at 4,096 | 0.585 | 0.585 | 1.00 (1.00–1.00) |
| Uniform CDF at 32,768 | 0.578 | 0.578 | 1.00 (1.00–1.00) |
| Uniform CDF at 102,400 | 0.576 | 0.576 | 1.00 (1.00–1.00) |
| Uniform CDF at 512,000 | 0.634 | 0.635 | 1.00 (0.97–1.02) |
| Exponential LogPDF at 16,384 | 0.324 | 0.319 | 0.98 (0.98–1.03) |
| Exponential PDF at 16,384 | 2.777 | 2.780 | 1.00 (1.00–1.01) |
| Gaussian CDF at 16,384 | 12.031 | 12.184 | 1.01 (1.01–1.01) |
| Gaussian LogPDF at 16,384 | 0.563 | 0.238 | 0.42 (0.42–0.46) |
| Gaussian PDF at 16,384 | 2.686 | 2.486 | 0.93 (0.92–0.93) |
| HalfNormal LogPDF at 16,384 | 0.332 | 0.335 | 1.01 (1.00–1.04) |
| Laplace LogPDF at 16,384 | 0.230 | 0.233 | 1.01 (1.00–1.10) |
| LogNormal LogPDF at 16,384 | 3.461 | 3.460 | 1.00 (1.00–1.00) |
| Logistic LogPDF at 16,384 | 5.856 | 5.790 | 0.99 (0.99–0.99) |
| StudentT LogPDF at 16,384 | 4.710 | 4.540 | 0.96 (0.96–0.97) |
| Uniform CDF at 16,384 | 0.579 | 0.580 | 1.00 (1.00–1.00) |
| Uniform PDF at 16,384 | 0.348 | 0.348 | 1.00 (1.00–1.03) |

**Loses more than 10%: none.**

## F1: each of 32 page spacings

Slow: over 1.15 times the median spacing of its pass. *Steady* spacings are slow in most passes, *stray* ones in fewer.

| Library | Row | bytes past | worst | steady | stray |
|---|---|---|---|---|---|
| old | Gaussian LogPDF at 1,024 | 32 | 2.65 | 1 | 0 |
| old | Gaussian LogPDF at 1,024 | 64 | 1.78 | 1 | 0 |
| old | Gaussian LogPDF at 1,024 | 96 | 1.49 | 1 | 0 |
| old | Gaussian LogPDF at 1,024 | 128 | 1.34 | 1 | 0 |
| old | Gaussian LogPDF at 1,024 | 2112 | 1.00 | 0 | 0 |
| old | Gaussian LogPDF at 16,384 | 32 | 1.21 | 1 | 0 |
| old | Gaussian LogPDF at 16,384 | 64 | 1.09 | 0 | 1 |
| old | Gaussian LogPDF at 16,384 | 96 | 1.05 | 0 | 1 |
| old | Gaussian LogPDF at 16,384 | 128 | 1.04 | 0 | 0 |
| old | Gaussian LogPDF at 16,384 | 2112 | 1.01 | 0 | 0 |
| old | Laplace LogPDF at 1,024 | 32 | 4.43 | 1 | 0 |
| old | Laplace LogPDF at 1,024 | 64 | 2.53 | 1 | 0 |
| old | Laplace LogPDF at 1,024 | 96 | 1.88 | 1 | 0 |
| old | Laplace LogPDF at 1,024 | 128 | 1.56 | 1 | 0 |
| old | Laplace LogPDF at 1,024 | 2112 | 1.00 | 0 | 0 |
| old | Laplace LogPDF at 16,384 | 32 | 1.69 | 1 | 0 |
| old | Laplace LogPDF at 16,384 | 64 | 1.30 | 1 | 0 |
| old | Laplace LogPDF at 16,384 | 96 | 1.18 | 1 | 0 |
| old | Laplace LogPDF at 16,384 | 128 | 1.11 | 0 | 1 |
| old | Laplace LogPDF at 16,384 | 2112 | 1.01 | 0 | 0 |
| old | Uniform CDF at 1,024 | 32 | 2.76 | 1 | 0 |
| old | Uniform CDF at 1,024 | 64 | 1.66 | 1 | 0 |
| old | Uniform CDF at 1,024 | 96 | 1.28 | 1 | 0 |
| old | Uniform CDF at 1,024 | 128 | 1.10 | 0 | 2 |
| old | Uniform CDF at 1,024 | 2112 | 1.01 | 0 | 0 |
| old | Uniform CDF at 16,384 | 32 | 1.34 | 1 | 0 |
| old | Uniform CDF at 16,384 | 64 | 1.13 | 0 | 1 |
| old | Uniform CDF at 16,384 | 96 | 1.09 | 0 | 1 |
| old | Uniform CDF at 16,384 | 128 | 1.02 | 0 | 0 |
| old | Uniform CDF at 16,384 | 2112 | 1.00 | 0 | 0 |
| new | Gaussian LogPDF at 1,024 | 32 | 1.01 | 0 | 0 |
| new | Gaussian LogPDF at 1,024 | 64 | 1.01 | 0 | 0 |
| new | Gaussian LogPDF at 1,024 | 96 | 1.01 | 0 | 0 |
| new | Gaussian LogPDF at 1,024 | 128 | 1.01 | 0 | 0 |
| new | Gaussian LogPDF at 1,024 | 2112 | 1.01 | 0 | 0 |
| new | Gaussian LogPDF at 16,384 | 32 | 1.76 | 1 | 1 |
| new | Gaussian LogPDF at 16,384 | 64 | 1.34 | 1 | 0 |
| new | Gaussian LogPDF at 16,384 | 96 | 1.20 | 1 | 0 |
| new | Gaussian LogPDF at 16,384 | 128 | 1.13 | 0 | 1 |
| new | Gaussian LogPDF at 16,384 | 2112 | 1.01 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 32 | 1.00 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 64 | 1.00 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 96 | 1.00 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 128 | 1.00 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 2112 | 1.00 | 0 | 0 |
| new | Laplace LogPDF at 16,384 | 32 | 1.70 | 1 | 1 |
| new | Laplace LogPDF at 16,384 | 64 | 1.32 | 1 | 0 |
| new | Laplace LogPDF at 16,384 | 96 | 1.19 | 1 | 0 |
| new | Laplace LogPDF at 16,384 | 128 | 1.12 | 0 | 2 |
| new | Laplace LogPDF at 16,384 | 2112 | 1.02 | 0 | 0 |
| new | Uniform CDF at 1,024 | 32 | 1.00 | 0 | 0 |
| new | Uniform CDF at 1,024 | 64 | 1.00 | 0 | 0 |
| new | Uniform CDF at 1,024 | 96 | 1.01 | 0 | 0 |
| new | Uniform CDF at 1,024 | 128 | 1.00 | 0 | 0 |
| new | Uniform CDF at 1,024 | 2112 | 1.00 | 0 | 0 |
| new | Uniform CDF at 16,384 | 32 | 1.35 | 1 | 0 |
| new | Uniform CDF at 16,384 | 64 | 1.13 | 0 | 1 |
| new | Uniform CDF at 16,384 | 96 | 1.06 | 0 | 1 |
| new | Uniform CDF at 16,384 | 128 | 1.02 | 0 | 0 |
| new | Uniform CDF at 16,384 | 2112 | 1.00 | 0 | 0 |

The library does not work around F1 (decided 2026-12-28), so this is for the record.

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 5 | 25 of 180 (13.9%) |
| align-old | 180 | 6 | 14 of 180 (7.8%) |
| blocking-new | 140 | 10 | 6 of 140 (4.3%) |
| blocking-old | 140 | 8 | 1 of 140 (0.7%) |
| spacings-new (half a page off) | 192 | 3 | 0 of 192 (0.0%) |
| spacings-old (half a page off) | 192 | 3 | 0 of 192 (0.0%) |
