# Step 4.4 check, K (AVX2)

Old ce9a9429, new 3ed57937; 5 passes, 2026-12-29 07:48 to 2026-12-29 09:59. Blocks and the short first block are decided on K and I.

## F2: blocks of 1,024 against one call

Above 1, blocks are faster. The last column removes the cost of a public call per block, which the library's own loop would not pay (an estimate from the two block sizes).

| Row | whole, ns | gain | gain without the calls |
|---|---|---|---|
| Exponential LogPDF at 102,400 | 0.385 | 0.89 (0.88–0.89) | 0.99 (0.97–1.02) |
| Exponential LogPDF at 512,000 | 0.497 | 0.92 (0.91–0.92) | 1.00 (0.99–1.02) |
| Gaussian CDF at 102,400 | 13.231 | 0.99 (0.99–0.99) | 1.00 (1.00–1.00) |
| Gaussian CDF at 512,000 | 13.628 | 1.00 (0.99–1.01) | 1.01 (1.00–1.02) |
| Gaussian LogPDF at 102,400 | 0.337 | 0.88 (0.87–0.91) | 0.97 (0.96–1.03) |
| Gaussian LogPDF at 512,000 | 0.465 | 0.93 (0.92–0.97) | 1.00 (1.00–1.09) |
| Gaussian PDF at 102,400 | 2.700 | 1.03 (1.03–1.04) | 1.07 (1.06–1.07) |
| Gaussian PDF at 512,000 | 2.814 | 1.03 (1.02–1.03) | 1.06 (1.04–1.11) |
| HalfNormal PDF at 102,400 | 2.932 | 1.01 (1.01–1.02) | 1.04 (1.04–1.05) |
| HalfNormal PDF at 512,000 | 3.203 | 1.06 (1.05–1.07) | 1.09 (1.08–1.09) |
| Laplace LogPDF at 102,400 | 0.342 | 0.90 (0.88–0.92) | 0.99 (0.98–1.05) |
| Laplace LogPDF at 512,000 | 0.457 | 0.93 (0.92–0.94) | 1.01 (1.01–1.02) |
| LogNormal LogPDF at 102,400 | 3.478 | 1.00 (1.00–1.00) | 1.02 (1.02–1.02) |
| LogNormal LogPDF at 512,000 | 3.531 | 1.00 (1.00–1.00) | 1.03 (1.02–1.03) |
| Pareto LogPDF at 102,400 | 3.436 | 1.01 (1.01–1.01) | 1.03 (1.03–1.07) |
| Pareto LogPDF at 512,000 | 3.658 | 1.06 (1.05–1.10) | 1.08 (1.07–1.13) |
| StudentT LogPDF at 102,400 | 4.735 | 1.01 (1.01–1.01) | 1.03 (1.03–1.03) |
| StudentT LogPDF at 512,000 | 5.114 | 1.06 (1.06–1.06) | 1.08 (1.07–1.10) |
| Uniform CDF at 102,400 | 0.576 | 0.92 (0.92–0.93) | 1.00 (1.00–1.00) |
| Uniform CDF at 512,000 | 0.632 | 0.93 (0.92–0.93) | 1.00 (0.99–1.01) |

**No row gains over 1.10.** Blocks are not needed here.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 1.02 (1.01–1.08) | 1.18 (1.04–1.24) | 1.15 (1.03–1.22) |
| Exponential LogPDF at 4,096, 16 bytes off | 1.02 (0.95–2.96) | 1.20 (1.06–1.26) | 1.17 (0.43–1.18) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.02 (0.92–2.98) | 1.15 (1.05–1.20) | 1.14 (0.39–1.18) |
| Exponential LogPDF at 16,384, 16 bytes off | 1.03 (0.92–1.03) | 1.17 (1.04–1.25) | 1.14 (1.12–1.22) |
| Exponential LogPDF at 102,400, 8 bytes off | 1.01 (0.99–1.01) | 1.07 (1.07–1.10) | 1.08 (1.07–1.09) |
| Exponential LogPDF at 102,400, 16 bytes off | 1.01 (0.99–2.41) | 1.11 (1.09–1.16) | 1.10 (0.45–1.17) |
| Exponential PDF at 4,096, 8 bytes off | 1.04 (1.04–1.53) | 1.04 (1.04–1.04) | 1.00 (0.68–1.00) |
| Exponential PDF at 4,096, 16 bytes off | 1.04 (1.04–1.10) | 1.04 (1.04–1.04) | 1.00 (0.95–1.00) |
| Exponential PDF at 16,384, 8 bytes off | 1.04 (0.96–1.10) | 1.04 (1.00–1.07) | 0.99 (0.97–1.05) |
| Exponential PDF at 16,384, 16 bytes off | 1.02 (1.01–1.05) | 1.03 (0.95–1.04) | 0.99 (0.94–1.03) |
| Exponential PDF at 102,400, 8 bytes off | 1.04 (0.99–1.04) | 1.02 (0.99–1.08) | 0.98 (0.98–1.05) |
| Exponential PDF at 102,400, 16 bytes off | 1.03 (0.99–1.15) | 1.02 (0.97–1.02) | 0.98 (0.89–0.99) |
| Gaussian CDF at 4,096, 8 bytes off | 1.01 (1.00–1.02) | 1.01 (1.01–1.06) | 1.00 (1.00–1.06) |
| Gaussian CDF at 4,096, 16 bytes off | 1.00 (1.00–1.17) | 1.01 (1.01–1.07) | 1.01 (0.91–1.01) |
| Gaussian CDF at 16,384, 8 bytes off | 1.01 (1.00–1.09) | 1.01 (1.01–1.01) | 1.00 (0.93–1.01) |
| Gaussian CDF at 16,384, 16 bytes off | 1.00 (1.00–1.04) | 1.01 (1.01–1.01) | 1.01 (0.97–1.01) |
| Gaussian CDF at 102,400, 8 bytes off | 1.01 (1.00–1.15) | 1.00 (1.00–1.05) | 1.00 (0.87–1.05) |
| Gaussian CDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.01 (1.00–1.06) | 1.01 (1.00–1.06) |
| Gaussian LogPDF at 4,096, 8 bytes off | 1.02 (0.96–1.02) | 1.13 (1.06–1.19) | 1.13 (1.10–1.17) |
| Gaussian LogPDF at 4,096, 16 bytes off | 1.01 (0.97–1.07) | 1.13 (1.07–1.15) | 1.10 (1.07–1.12) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.03 (0.81–3.63) | 1.09 (0.88–1.11) | 1.06 (0.30–1.09) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.02 (0.86–1.08) | 1.10 (0.88–1.17) | 1.08 (1.03–1.11) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.01 (0.98–1.03) | 1.05 (1.02–1.08) | 1.02 (1.00–1.10) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.00 (0.98–1.04) | 1.02 (1.02–1.13) | 1.02 (1.02–1.09) |
| Gaussian PDF at 4,096, 8 bytes off | 1.06 (1.03–1.09) | 1.03 (0.92–1.07) | 0.97 (0.88–0.99) |
| Gaussian PDF at 4,096, 16 bytes off | 1.06 (0.95–1.11) | 1.02 (0.92–1.08) | 0.97 (0.92–0.97) |
| Gaussian PDF at 16,384, 8 bytes off | 1.05 (1.00–1.14) | 1.01 (0.97–1.02) | 0.96 (0.89–0.96) |
| Gaussian PDF at 16,384, 16 bytes off | 1.06 (1.00–1.06) | 1.02 (0.97–1.05) | 0.96 (0.96–1.04) |
| Gaussian PDF at 102,400, 8 bytes off | 1.04 (1.03–1.09) | 1.01 (1.00–1.06) | 0.97 (0.92–1.02) |
| Gaussian PDF at 102,400, 16 bytes off | 1.04 (1.04–1.04) | 1.01 (1.01–1.06) | 0.97 (0.97–1.02) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.02 (1.00–1.14) | 1.19 (1.07–1.32) | 1.17 (1.04–1.18) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.02 (1.01–1.02) | 1.19 (1.19–1.25) | 1.18 (1.17–1.23) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 1.01 (0.99–1.02) | 1.16 (1.05–1.16) | 1.14 (1.05–1.14) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.03 (0.97–2.80) | 1.16 (1.05–1.17) | 1.13 (0.41–1.15) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.01) | 1.10 (1.02–1.16) | 1.10 (1.01–1.17) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.02) | 1.11 (1.04–1.17) | 1.10 (1.04–1.16) |
| Laplace LogPDF at 4,096, 8 bytes off | 1.00 (0.87–1.10) | 1.11 (1.07–1.26) | 1.10 (1.09–1.27) |
| Laplace LogPDF at 4,096, 16 bytes off | 0.99 (0.97–1.03) | 1.10 (0.98–1.12) | 1.11 (0.99–1.11) |
| Laplace LogPDF at 16,384, 8 bytes off | 1.02 (0.86–1.04) | 1.04 (0.86–1.08) | 1.05 (0.99–1.06) |
| Laplace LogPDF at 16,384, 16 bytes off | 1.02 (0.82–3.57) | 1.07 (0.91–1.13) | 1.06 (0.29–1.11) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.08 (1.03–2.53) | 1.04 (1.01–1.08) | 0.96 (0.41–1.04) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.01 (0.98–1.11) | 1.02 (0.99–1.07) | 1.01 (0.95–1.04) |
| LogNormal LogPDF at 4,096, 8 bytes off | 1.01 (0.99–1.01) | 1.03 (1.01–1.03) | 1.02 (1.02–1.03) |
| LogNormal LogPDF at 4,096, 16 bytes off | 1.01 (0.99–1.01) | 1.03 (1.01–1.03) | 1.02 (1.02–1.02) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.01 (0.98–1.28) | 1.03 (0.97–1.08) | 1.02 (0.85–1.02) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.01 (0.95–1.09) | 1.02 (0.97–1.08) | 1.02 (0.95–1.07) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.01 (0.98–1.06) | 1.02 (1.02–1.03) | 1.02 (0.97–1.05) |
| LogNormal LogPDF at 102,400, 16 bytes off | 1.01 (0.93–1.27) | 1.02 (1.00–1.10) | 1.02 (0.87–1.07) |
| Logistic LogPDF at 4,096, 8 bytes off | 1.02 (1.02–1.08) | 1.01 (1.01–1.06) | 0.98 (0.93–1.04) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.03 (1.02–1.08) | 1.01 (1.01–1.02) | 0.98 (0.93–0.99) |
| Logistic LogPDF at 16,384, 8 bytes off | 1.03 (1.02–1.35) | 1.00 (1.00–1.00) | 0.98 (0.74–0.98) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.02 (1.02–1.08) | 1.00 (1.00–1.01) | 0.98 (0.93–0.98) |
| Logistic LogPDF at 102,400, 8 bytes off | 1.03 (0.97–1.12) | 1.00 (0.95–1.01) | 0.98 (0.89–0.98) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.02 (0.97–1.05) | 1.00 (0.95–1.01) | 0.98 (0.96–0.98) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.02 (1.02–1.30) | 1.02 (1.02–1.11) | 1.00 (0.79–1.09) |
| StudentT LogPDF at 4,096, 16 bytes off | 1.02 (0.97–1.43) | 1.02 (1.02–1.11) | 1.00 (0.77–1.05) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.04 (1.01–1.37) | 1.01 (1.00–1.07) | 0.97 (0.78–0.99) |
| StudentT LogPDF at 16,384, 16 bytes off | 1.02 (1.01–1.11) | 1.02 (1.01–1.05) | 0.99 (0.92–1.05) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.02 (0.99–1.03) | 1.01 (0.97–1.06) | 0.99 (0.99–1.04) |
| StudentT LogPDF at 102,400, 16 bytes off | 1.02 (1.01–1.08) | 1.01 (0.97–1.06) | 0.98 (0.93–0.99) |
| Uniform CDF at 4,096, 8 bytes off | 1.00 (0.95–1.00) | 1.02 (0.97–1.02) | 1.02 (1.02–1.02) |
| Uniform CDF at 4,096, 16 bytes off | 1.00 (0.95–1.05) | 1.02 (0.97–1.08) | 1.02 (0.97–1.08) |
| Uniform CDF at 16,384, 8 bytes off | 1.00 (1.00–1.55) | 1.01 (1.01–1.05) | 1.01 (0.68–1.01) |
| Uniform CDF at 16,384, 16 bytes off | 1.00 (1.00–1.05) | 1.01 (1.01–1.01) | 1.01 (0.95–1.01) |
| Uniform CDF at 102,400, 8 bytes off | 1.00 (1.00–1.48) | 1.00 (0.95–1.08) | 1.00 (0.64–1.08) |
| Uniform CDF at 102,400, 16 bytes off | 1.00 (0.95–1.05) | 1.00 (1.00–1.05) | 1.00 (1.00–1.05) |
| Uniform PDF at 4,096, 8 bytes off | 1.01 (0.89–1.06) | 1.21 (1.13–1.33) | 1.20 (1.12–1.27) |
| Uniform PDF at 4,096, 16 bytes off | 1.01 (0.94–1.01) | 1.21 (1.06–1.21) | 1.20 (1.13–1.21) |
| Uniform PDF at 16,384, 8 bytes off | 1.01 (0.92–1.06) | 1.19 (1.08–1.19) | 1.17 (1.12–1.18) |
| Uniform PDF at 16,384, 16 bytes off | 1.02 (0.97–1.03) | 1.20 (1.18–1.20) | 1.18 (1.15–1.21) |
| Uniform PDF at 102,400, 8 bytes off | 1.01 (0.93–1.08) | 1.14 (1.12–1.18) | 1.11 (1.08–1.23) |
| Uniform PDF at 102,400, 16 bytes off | 1.00 (0.99–1.12) | 1.12 (1.11–1.24) | 1.13 (1.00–1.16) |

Over 1.10 when off: 0 of 72 (0.0%). Brought to it or below by the head: none. Slower by over 3% with it: Exponential LogPDF at 4,096, 8 bytes off, Exponential LogPDF at 4,096, 16 bytes off, Exponential LogPDF at 16,384, 8 bytes off, Exponential LogPDF at 16,384, 16 bytes off, Exponential LogPDF at 102,400, 8 bytes off, Exponential LogPDF at 102,400, 16 bytes off, Gaussian LogPDF at 4,096, 8 bytes off, Gaussian LogPDF at 4,096, 16 bytes off, Gaussian LogPDF at 16,384, 8 bytes off, Gaussian LogPDF at 16,384, 16 bytes off, HalfNormal LogPDF at 4,096, 8 bytes off, HalfNormal LogPDF at 4,096, 16 bytes off, HalfNormal LogPDF at 16,384, 8 bytes off, HalfNormal LogPDF at 16,384, 16 bytes off, HalfNormal LogPDF at 102,400, 8 bytes off, HalfNormal LogPDF at 102,400, 16 bytes off, Laplace LogPDF at 4,096, 8 bytes off, Laplace LogPDF at 4,096, 16 bytes off, Laplace LogPDF at 16,384, 8 bytes off, Laplace LogPDF at 16,384, 16 bytes off, Uniform PDF at 4,096, 8 bytes off, Uniform PDF at 4,096, 16 bytes off, Uniform PDF at 16,384, 8 bytes off, Uniform PDF at 16,384, 16 bytes off, Uniform PDF at 102,400, 8 bytes off, Uniform PDF at 102,400, 16 bytes off.

**The short first block does not meet its limits**: no reason to build it here.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 1,024 | 0.343 | 0.342 | 1.00 (0.97–1.05) |
| Exponential LogPDF at 4,096 | 0.329 | 0.325 | 0.99 (0.98–1.12) |
| Exponential LogPDF at 32,768 | 0.387 | 0.389 | 1.01 (0.98–1.03) |
| Exponential LogPDF at 102,400 | 0.389 | 0.385 | 0.99 (0.98–1.00) |
| Exponential LogPDF at 512,000 | 0.506 | 0.497 | 0.97 (0.79–1.02) |
| Gaussian CDF at 1,024 | 12.019 | 12.145 | 1.01 (1.01–1.06) |
| Gaussian CDF at 4,096 | 12.574 | 12.591 | 1.01 (1.00–1.05) |
| Gaussian CDF at 32,768 | 13.297 | 13.234 | 1.00 (0.99–1.02) |
| Gaussian CDF at 102,400 | 13.474 | 13.231 | 0.98 (0.98–1.01) |
| Gaussian CDF at 512,000 | 13.787 | 13.628 | 0.99 (0.96–1.00) |
| Gaussian LogPDF at 1,024 | 0.404 | 0.269 | 0.67 (0.66–0.69) |
| Gaussian LogPDF at 4,096 | 0.514 | 0.240 | 0.46 (0.46–0.49) |
| Gaussian LogPDF at 32,768 | 0.775 | 0.346 | 0.45 (0.45–0.47) |
| Gaussian LogPDF at 102,400 | 0.973 | 0.337 | 0.35 (0.34–0.36) |
| Gaussian LogPDF at 512,000 | 1.114 | 0.465 | 0.41 (0.36–0.43) |
| Gaussian PDF at 1,024 | 2.549 | 2.495 | 0.98 (0.98–1.00) |
| Gaussian PDF at 4,096 | 2.648 | 2.462 | 0.93 (0.92–0.98) |
| Gaussian PDF at 32,768 | 2.898 | 2.603 | 0.90 (0.88–0.92) |
| Gaussian PDF at 102,400 | 3.109 | 2.700 | 0.87 (0.86–0.91) |
| Gaussian PDF at 512,000 | 3.282 | 2.814 | 0.86 (0.82–0.87) |
| HalfNormal PDF at 1,024 | 2.786 | 2.787 | 1.00 (1.00–1.05) |
| HalfNormal PDF at 4,096 | 2.797 | 2.797 | 1.00 (0.99–1.05) |
| HalfNormal PDF at 32,768 | 2.931 | 2.941 | 1.00 (1.00–1.06) |
| HalfNormal PDF at 102,400 | 2.942 | 2.932 | 1.00 (0.99–1.01) |
| HalfNormal PDF at 512,000 | 3.231 | 3.203 | 0.99 (0.85–1.00) |
| Laplace LogPDF at 1,024 | 0.267 | 0.267 | 1.00 (0.98–1.06) |
| Laplace LogPDF at 4,096 | 0.235 | 0.235 | 1.01 (0.98–1.01) |
| Laplace LogPDF at 32,768 | 0.344 | 0.344 | 1.00 (0.97–1.05) |
| Laplace LogPDF at 102,400 | 0.335 | 0.342 | 1.01 (1.00–1.02) |
| Laplace LogPDF at 512,000 | 0.469 | 0.457 | 0.97 (0.74–1.02) |
| LogNormal LogPDF at 1,024 | 3.458 | 3.459 | 1.00 (1.00–1.11) |
| LogNormal LogPDF at 4,096 | 3.470 | 3.469 | 1.00 (0.99–1.11) |
| LogNormal LogPDF at 32,768 | 3.478 | 3.476 | 1.00 (1.00–1.06) |
| LogNormal LogPDF at 102,400 | 3.474 | 3.478 | 1.00 (1.00–1.11) |
| LogNormal LogPDF at 512,000 | 3.529 | 3.531 | 1.00 (1.00–1.05) |
| Pareto LogPDF at 1,024 | 3.390 | 3.390 | 1.00 (1.00–1.11) |
| Pareto LogPDF at 4,096 | 3.374 | 3.374 | 1.00 (0.99–1.08) |
| Pareto LogPDF at 32,768 | 3.440 | 3.440 | 1.00 (1.00–1.15) |
| Pareto LogPDF at 102,400 | 3.436 | 3.436 | 1.00 (1.00–1.02) |
| Pareto LogPDF at 512,000 | 3.659 | 3.658 | 1.01 (1.00–1.07) |
| StudentT LogPDF at 1,024 | 4.543 | 4.554 | 1.00 (1.00–1.06) |
| StudentT LogPDF at 4,096 | 4.593 | 4.550 | 0.99 (0.99–1.10) |
| StudentT LogPDF at 32,768 | 4.896 | 4.708 | 0.96 (0.96–1.07) |
| StudentT LogPDF at 102,400 | 5.222 | 4.735 | 0.91 (0.86–1.01) |
| StudentT LogPDF at 512,000 | 5.526 | 5.114 | 0.93 (0.92–0.97) |
| Uniform CDF at 1,024 | 0.613 | 0.613 | 1.00 (1.00–1.06) |
| Uniform CDF at 4,096 | 0.585 | 0.585 | 1.00 (1.00–1.05) |
| Uniform CDF at 32,768 | 0.578 | 0.578 | 1.00 (1.00–1.03) |
| Uniform CDF at 102,400 | 0.576 | 0.576 | 1.00 (1.00–1.06) |
| Uniform CDF at 512,000 | 0.635 | 0.632 | 0.99 (0.88–1.02) |
| Exponential LogPDF at 16,384 | 0.324 | 0.318 | 0.99 (0.88–1.04) |
| Exponential PDF at 16,384 | 2.776 | 2.705 | 1.00 (0.92–1.11) |
| Gaussian CDF at 16,384 | 12.018 | 10.973 | 1.01 (0.91–1.07) |
| Gaussian LogPDF at 16,384 | 0.563 | 0.238 | 0.46 (0.37–0.48) |
| Gaussian PDF at 16,384 | 2.685 | 2.345 | 0.93 (0.87–1.01) |
| HalfNormal LogPDF at 16,384 | 0.332 | 0.332 | 1.00 (0.90–1.11) |
| Laplace LogPDF at 16,384 | 0.230 | 0.234 | 1.09 (0.95–1.15) |
| LogNormal LogPDF at 16,384 | 3.459 | 3.276 | 1.00 (0.90–1.11) |
| Logistic LogPDF at 16,384 | 5.856 | 5.220 | 0.91 (0.88–1.03) |
| StudentT LogPDF at 16,384 | 4.703 | 4.138 | 0.97 (0.87–1.05) |
| Uniform CDF at 16,384 | 0.579 | 0.520 | 1.00 (0.90–1.11) |
| Uniform PDF at 16,384 | 0.348 | 0.345 | 0.99 (0.90–1.03) |

**Loses more than 10%: none.**

## F1: each of 32 page spacings

Slow: over 1.15 times the median spacing of its pass. *Steady* spacings are slow in most passes, *stray* ones in fewer.

| Library | Row | bytes past | worst | steady | stray |
|---|---|---|---|---|---|
| old | Gaussian LogPDF at 1,024 | 32 | 1.11 | 0 | 1 |
| old | Gaussian LogPDF at 1,024 | 64 | 1.28 | 0 | 2 |
| old | Gaussian LogPDF at 1,024 | 96 | 1.12 | 0 | 1 |
| old | Gaussian LogPDF at 1,024 | 128 | 1.11 | 0 | 1 |
| old | Gaussian LogPDF at 1,024 | 2112 | 1.06 | 0 | 0 |
| old | Gaussian LogPDF at 16,384 | 32 | 1.28 | 1 | 0 |
| old | Gaussian LogPDF at 16,384 | 64 | 1.13 | 0 | 1 |
| old | Gaussian LogPDF at 16,384 | 96 | 1.09 | 0 | 1 |
| old | Gaussian LogPDF at 16,384 | 128 | 1.09 | 0 | 0 |
| old | Gaussian LogPDF at 16,384 | 2112 | 1.03 | 0 | 0 |
| old | Laplace LogPDF at 1,024 | 32 | 1.15 | 0 | 1 |
| old | Laplace LogPDF at 1,024 | 64 | 1.34 | 0 | 5 |
| old | Laplace LogPDF at 1,024 | 96 | 1.26 | 0 | 2 |
| old | Laplace LogPDF at 1,024 | 128 | 1.19 | 0 | 2 |
| old | Laplace LogPDF at 1,024 | 2112 | 1.03 | 0 | 0 |
| old | Laplace LogPDF at 16,384 | 32 | 1.92 | 1 | 1 |
| old | Laplace LogPDF at 16,384 | 64 | 1.40 | 1 | 0 |
| old | Laplace LogPDF at 16,384 | 96 | 1.24 | 1 | 1 |
| old | Laplace LogPDF at 16,384 | 128 | 1.15 | 0 | 1 |
| old | Laplace LogPDF at 16,384 | 2112 | 1.02 | 0 | 0 |
| old | Uniform CDF at 1,024 | 32 | 1.11 | 0 | 1 |
| old | Uniform CDF at 1,024 | 64 | 1.11 | 0 | 1 |
| old | Uniform CDF at 1,024 | 96 | 1.08 | 0 | 1 |
| old | Uniform CDF at 1,024 | 128 | 1.11 | 0 | 3 |
| old | Uniform CDF at 1,024 | 2112 | 1.02 | 0 | 1 |
| old | Uniform CDF at 16,384 | 32 | 1.46 | 1 | 0 |
| old | Uniform CDF at 16,384 | 64 | 1.27 | 1 | 0 |
| old | Uniform CDF at 16,384 | 96 | 1.09 | 0 | 1 |
| old | Uniform CDF at 16,384 | 128 | 1.08 | 0 | 0 |
| old | Uniform CDF at 16,384 | 2112 | 1.01 | 0 | 0 |
| new | Gaussian LogPDF at 1,024 | 32 | 1.02 | 0 | 0 |
| new | Gaussian LogPDF at 1,024 | 64 | 1.01 | 0 | 1 |
| new | Gaussian LogPDF at 1,024 | 96 | 1.01 | 0 | 2 |
| new | Gaussian LogPDF at 1,024 | 128 | 1.01 | 0 | 0 |
| new | Gaussian LogPDF at 1,024 | 2112 | 1.01 | 0 | 0 |
| new | Gaussian LogPDF at 16,384 | 32 | 1.43 | 0 | 5 |
| new | Gaussian LogPDF at 16,384 | 64 | 1.18 | 0 | 2 |
| new | Gaussian LogPDF at 16,384 | 96 | 1.12 | 0 | 1 |
| new | Gaussian LogPDF at 16,384 | 128 | 1.13 | 0 | 1 |
| new | Gaussian LogPDF at 16,384 | 2112 | 1.03 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 32 | 1.01 | 0 | 2 |
| new | Laplace LogPDF at 1,024 | 64 | 1.00 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 96 | 1.01 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 128 | 1.03 | 0 | 1 |
| new | Laplace LogPDF at 1,024 | 2112 | 1.10 | 0 | 1 |
| new | Laplace LogPDF at 16,384 | 32 | 1.39 | 0 | 5 |
| new | Laplace LogPDF at 16,384 | 64 | 1.16 | 0 | 3 |
| new | Laplace LogPDF at 16,384 | 96 | 1.11 | 0 | 1 |
| new | Laplace LogPDF at 16,384 | 128 | 1.11 | 0 | 2 |
| new | Laplace LogPDF at 16,384 | 2112 | 1.02 | 0 | 0 |
| new | Uniform CDF at 1,024 | 32 | 1.00 | 0 | 1 |
| new | Uniform CDF at 1,024 | 64 | 1.05 | 0 | 2 |
| new | Uniform CDF at 1,024 | 96 | 1.03 | 0 | 0 |
| new | Uniform CDF at 1,024 | 128 | 1.03 | 0 | 0 |
| new | Uniform CDF at 1,024 | 2112 | 1.09 | 0 | 0 |
| new | Uniform CDF at 16,384 | 32 | 1.29 | 0 | 2 |
| new | Uniform CDF at 16,384 | 64 | 1.13 | 0 | 1 |
| new | Uniform CDF at 16,384 | 96 | 1.08 | 0 | 1 |
| new | Uniform CDF at 16,384 | 128 | 1.08 | 0 | 1 |
| new | Uniform CDF at 16,384 | 2112 | 1.01 | 0 | 0 |

The library does not work around F1 (decided 2026-12-28), so this is for the record.

## Slow cells

Slow: over 1.5 times the median. First a bare loop without a break, in blocks of about 1 ms; a spell is a run of slow blocks.

| Pass | blocks | spells | slow, ms | longest, ms |
|---|---|---|---|---|
| 1 | 49831 | 373 | 1167 | 18 |
| 2 | 50016 | 350 | 1085 | 15 |
| 3 | 45639 | 346 | 1763 | 35 |
| 4 | 45733 | 330 | 1581 | 28 |
| 5 | 44240 | 323 | 1585 | 22 |

| Cell | buffers | cells | slow | slow throughout |
|---|---|---|---|---|
| 120 ms | fixed | 842 | 0 | 0 |
| 120 ms | fresh | 952 | 0 | 0 |
| 250 ms | fixed | 359 | 1 | 0 |
| 250 ms | fresh | 461 | 0 | 0 |
| 400 ms | fixed | 340 | 0 | 0 |
| 400 ms | fresh | 323 | 0 | 0 |

**The longest spell is 35 ms.** None filled a 0.25 s cell. A cell *slow throughout* is one the retake rule misses.

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 5 | 169 of 180 (93.9%) |
| align-old | 180 | 5 | 146 of 180 (81.1%) |
| blocking-new | 140 | 5 | 2 of 140 (1.4%) |
| blocking-old | 140 | 5 | 31 of 140 (22.1%) |
| spacings-new (half a page off) | 192 | 5 | 162 of 192 (84.4%) |
| spacings-old (half a page off) | 192 | 5 | 173 of 192 (90.1%) |

- `align-new_1`: clock pin (start): stood down, 12% of held level samples off the level (1.44092 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_1`: clock pin (end): stood down, 12% of held level samples off the level (1.44092 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_2`: clock pin (start): stood down, 12% of held level samples off the level (1.44067 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_2`: clock pin (end): stood down, 12% of held level samples off the level (1.44067 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_3`: clock pin (start): stood down, 13% of held level samples off the level (1.44092 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_3`: clock pin (end): stood down, 13% of held level samples off the level (1.44092 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_2`: clock pin (start): stood down, 10% of held level samples off the level (1.44141 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_2`: clock pin (end): stood down, 10% of held level samples off the level (1.44141 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_4`: clock pin (start): stood down, 17% of held level samples off the level (1.44092 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_4`: clock pin (end): stood down, 17% of held level samples off the level (1.44092 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_1`: clock pin (start): stood down, 46% of held level samples off the level (1.44312 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_1`: clock pin (end): stood down, 46% of held level samples off the level (1.44312 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `slowcells-new_1`: clock pin (start): stood down, 10% of held level samples off the level (1.44067 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `slowcells-new_1`: clock pin (end): stood down, 10% of held level samples off the level (1.44067 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `slowcells-new_2`: clock pin (start): stood down, 14% of held level samples off the level (1.44092 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `slowcells-new_2`: clock pin (end): stood down, 14% of held level samples off the level (1.44092 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-new_1`: clock pin (start): stood down, 12% of held level samples off the level (1.44067 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-new_1`: clock pin (end): stood down, 12% of held level samples off the level (1.44067 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-new_3`: clock pin (start): stood down, 94% of held level samples off the level (1.44287 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-new_3`: clock pin (end): stood down, 94% of held level samples off the level (1.44287 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-old_2`: clock pin (start): stood down, 16% of held level samples off the level (1.44116 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-old_2`: clock pin (end): stood down, 16% of held level samples off the level (1.44116 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-old_3`: clock pin (start): stood down, 13% of held level samples off the level (1.44141 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `spacings-old_3`: clock pin (end): stood down, 13% of held level samples off the level (1.44141 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
