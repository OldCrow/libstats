# Step 4.4 check, K (AVX2)

Old ce9a9429, new 3ed57937; 5 passes, 2026-12-29 10:50 to 2026-12-29 12:00. Blocks and the short first block are decided on K and I.

## F2: blocks of 1,024 against one call

Above 1, blocks are faster. The last column removes the cost of a public call per block, which the library's own loop would not pay (an estimate from the two block sizes).

| Row | whole, ns | gain | gain without the calls |
|---|---|---|---|
| Exponential LogPDF at 102,400 | 0.385 | 0.89 (0.88–0.91) | 1.00 (0.98–1.04) |
| Exponential LogPDF at 512,000 | 0.511 | 0.91 (0.91–0.92) | 0.99 (0.98–1.01) |
| Gaussian CDF at 102,400 | 13.241 | 0.99 (0.99–0.99) | 1.00 (0.99–1.00) |
| Gaussian CDF at 512,000 | 13.650 | 1.00 (1.00–1.01) | 1.02 (1.01–1.02) |
| Gaussian LogPDF at 102,400 | 0.344 | 0.91 (0.89–0.91) | 1.03 (1.00–1.03) |
| Gaussian LogPDF at 512,000 | 0.482 | 0.92 (0.92–0.93) | 1.01 (0.99–1.02) |
| Gaussian PDF at 102,400 | 2.702 | 1.03 (1.03–1.04) | 1.06 (1.06–1.07) |
| Gaussian PDF at 512,000 | 2.830 | 1.02 (1.00–1.03) | 1.05 (1.00–1.06) |
| HalfNormal PDF at 102,400 | 2.932 | 1.01 (1.01–1.02) | 1.04 (1.04–1.05) |
| HalfNormal PDF at 512,000 | 3.220 | 1.06 (1.06–1.07) | 1.09 (1.09–1.12) |
| Laplace LogPDF at 102,400 | 0.335 | 0.90 (0.85–0.92) | 0.98 (0.88–1.04) |
| Laplace LogPDF at 512,000 | 0.480 | 0.93 (0.92–0.95) | 1.00 (0.97–1.02) |
| LogNormal LogPDF at 102,400 | 3.475 | 1.00 (1.00–1.00) | 1.02 (1.02–1.02) |
| LogNormal LogPDF at 512,000 | 3.532 | 1.00 (1.00–1.00) | 1.02 (1.02–1.03) |
| Pareto LogPDF at 102,400 | 3.436 | 1.01 (1.01–1.01) | 1.03 (1.03–1.03) |
| Pareto LogPDF at 512,000 | 3.675 | 1.06 (1.05–1.07) | 1.09 (1.08–1.09) |
| StudentT LogPDF at 102,400 | 4.721 | 1.01 (1.01–1.01) | 1.03 (1.03–1.03) |
| StudentT LogPDF at 512,000 | 5.171 | 1.07 (1.06–1.08) | 1.09 (1.07–1.15) |
| Uniform CDF at 102,400 | 0.576 | 0.92 (0.92–0.92) | 1.00 (1.00–1.00) |
| Uniform CDF at 512,000 | 0.640 | 0.93 (0.93–0.93) | 1.00 (1.00–1.01) |

**No row gains over 1.10.** Blocks are not needed here.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 1.02 (1.02–1.08) | 1.17 (1.15–1.18) | 1.15 (1.09–1.16) |
| Exponential LogPDF at 4,096, 16 bytes off | 1.02 (1.02–1.11) | 1.19 (1.07–1.31) | 1.17 (1.04–1.28) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.02 (1.02–1.21) | 1.16 (1.15–1.25) | 1.13 (1.03–1.18) |
| Exponential LogPDF at 16,384, 16 bytes off | 1.03 (1.02–2.98) | 1.17 (1.16–1.33) | 1.13 (0.39–1.20) |
| Exponential LogPDF at 102,400, 8 bytes off | 0.99 (0.95–1.06) | 1.08 (0.98–1.10) | 1.08 (1.03–1.08) |
| Exponential LogPDF at 102,400, 16 bytes off | 1.00 (0.90–1.08) | 1.08 (1.01–1.10) | 1.09 (1.02–1.13) |
| Exponential PDF at 4,096, 8 bytes off | 1.04 (1.04–1.52) | 1.04 (0.98–1.04) | 1.00 (0.65–1.00) |
| Exponential PDF at 4,096, 16 bytes off | 1.04 (0.99–1.04) | 1.04 (0.98–1.04) | 1.00 (1.00–1.05) |
| Exponential PDF at 16,384, 8 bytes off | 1.05 (1.04–1.09) | 1.04 (1.04–1.07) | 0.99 (0.95–1.03) |
| Exponential PDF at 16,384, 16 bytes off | 1.05 (1.04–1.05) | 1.04 (0.99–1.04) | 0.99 (0.94–0.99) |
| Exponential PDF at 102,400, 8 bytes off | 1.04 (1.04–1.36) | 1.02 (1.02–1.03) | 0.98 (0.75–0.98) |
| Exponential PDF at 102,400, 16 bytes off | 1.04 (0.98–1.07) | 1.02 (1.00–1.14) | 0.99 (0.98–1.07) |
| Gaussian CDF at 4,096, 8 bytes off | 1.00 (1.00–1.04) | 1.01 (0.95–1.01) | 1.00 (0.94–1.01) |
| Gaussian CDF at 4,096, 16 bytes off | 1.00 (1.00–1.17) | 1.01 (1.00–1.01) | 1.00 (0.87–1.01) |
| Gaussian CDF at 16,384, 8 bytes off | 1.01 (1.00–1.16) | 1.01 (1.01–1.06) | 1.00 (0.87–1.06) |
| Gaussian CDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.01) |
| Gaussian CDF at 102,400, 8 bytes off | 1.03 (1.00–1.14) | 1.01 (1.00–1.06) | 0.97 (0.88–1.05) |
| Gaussian CDF at 102,400, 16 bytes off | 1.03 (1.00–1.14) | 1.00 (0.98–1.03) | 0.98 (0.90–1.00) |
| Gaussian LogPDF at 4,096, 8 bytes off | 1.02 (0.95–1.11) | 1.14 (1.05–1.15) | 1.12 (1.04–1.12) |
| Gaussian LogPDF at 4,096, 16 bytes off | 1.03 (0.96–3.69) | 1.14 (1.07–1.15) | 1.10 (0.31–1.11) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.03 (1.01–1.07) | 1.11 (1.09–1.11) | 1.08 (1.03–1.09) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.04 (1.01–3.65) | 1.12 (1.09–1.13) | 1.08 (0.30–1.08) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.03 (1.00–1.06) | 1.05 (1.01–1.10) | 1.02 (1.00–1.05) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.03 (1.00–1.05) | 1.05 (1.05–1.08) | 1.04 (1.02–1.05) |
| Gaussian PDF at 4,096, 8 bytes off | 1.06 (1.06–1.14) | 1.03 (1.02–1.16) | 0.97 (0.92–1.01) |
| Gaussian PDF at 4,096, 16 bytes off | 1.06 (1.06–1.11) | 1.02 (1.02–1.05) | 0.97 (0.92–0.99) |
| Gaussian PDF at 16,384, 8 bytes off | 1.06 (1.05–1.11) | 1.02 (1.01–1.07) | 0.96 (0.91–1.01) |
| Gaussian PDF at 16,384, 16 bytes off | 1.06 (1.06–1.64) | 1.02 (1.02–1.02) | 0.96 (0.62–0.96) |
| Gaussian PDF at 102,400, 8 bytes off | 1.04 (1.04–1.14) | 1.01 (1.01–1.11) | 0.97 (0.97–1.02) |
| Gaussian PDF at 102,400, 16 bytes off | 1.04 (1.03–1.10) | 1.01 (1.00–1.08) | 0.97 (0.92–1.04) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.02 (0.94–2.81) | 1.19 (1.12–1.19) | 1.17 (0.42–1.19) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.02 (0.95–1.02) | 1.19 (1.13–1.19) | 1.17 (1.16–1.18) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 1.02 (0.96–2.82) | 1.16 (1.16–1.17) | 1.14 (0.41–1.20) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.03 (1.01–1.04) | 1.18 (1.11–1.18) | 1.15 (1.06–1.15) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.01 (0.99–1.01) | 1.11 (1.09–1.12) | 1.10 (1.10–1.11) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 1.01 (0.99–1.03) | 1.11 (1.09–1.12) | 1.09 (1.08–1.11) |
| Laplace LogPDF at 4,096, 8 bytes off | 1.04 (0.99–1.10) | 1.13 (1.09–1.27) | 1.09 (1.08–1.15) |
| Laplace LogPDF at 4,096, 16 bytes off | 1.02 (1.00–1.06) | 1.13 (1.10–1.16) | 1.10 (1.10–1.11) |
| Laplace LogPDF at 16,384, 8 bytes off | 1.02 (1.02–1.03) | 1.07 (1.06–1.09) | 1.05 (1.03–1.06) |
| Laplace LogPDF at 16,384, 16 bytes off | 1.04 (1.00–1.23) | 1.10 (1.04–1.10) | 1.05 (0.89–1.06) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.01 (1.00–1.05) | 1.04 (1.03–1.05) | 1.03 (0.98–1.04) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.01 (1.00–1.03) | 1.04 (1.02–1.07) | 1.01 (1.01–1.04) |
| LogNormal LogPDF at 4,096, 8 bytes off | 1.01 (1.01–1.02) | 1.03 (1.03–1.04) | 1.02 (1.02–1.02) |
| LogNormal LogPDF at 4,096, 16 bytes off | 1.01 (1.01–1.01) | 1.03 (1.03–1.04) | 1.02 (1.02–1.03) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.01 (0.98–1.01) | 1.03 (1.00–1.05) | 1.02 (1.02–1.04) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.01 (0.98–1.25) | 1.02 (1.00–1.03) | 1.02 (0.80–1.02) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.01 (1.01–1.28) | 1.02 (1.02–1.07) | 1.01 (0.80–1.02) |
| LogNormal LogPDF at 102,400, 16 bytes off | 1.01 (1.01–1.01) | 1.02 (1.02–1.13) | 1.02 (1.01–1.12) |
| Logistic LogPDF at 4,096, 8 bytes off | 1.03 (1.03–1.08) | 1.01 (0.98–1.01) | 0.98 (0.94–0.98) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.03 (1.03–1.04) | 1.01 (1.01–1.02) | 0.98 (0.98–0.98) |
| Logistic LogPDF at 16,384, 8 bytes off | 1.03 (1.02–1.35) | 1.00 (1.00–1.00) | 0.97 (0.74–0.98) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.03 (1.02–1.35) | 1.00 (0.99–1.05) | 0.98 (0.74–1.02) |
| Logistic LogPDF at 102,400, 8 bytes off | 1.03 (1.03–1.12) | 1.00 (1.00–1.08) | 0.97 (0.92–0.97) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.03 (1.03–1.10) | 1.00 (0.99–1.07) | 0.97 (0.92–0.97) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.02 (1.02–1.37) | 1.02 (1.02–1.02) | 1.00 (0.75–1.00) |
| StudentT LogPDF at 4,096, 16 bytes off | 1.02 (1.02–1.36) | 1.02 (1.02–1.02) | 1.00 (0.75–1.00) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.02 (1.00–1.37) | 1.02 (1.01–1.02) | 0.99 (0.74–1.01) |
| StudentT LogPDF at 16,384, 16 bytes off | 1.02 (1.02–1.14) | 1.02 (1.01–1.10) | 0.99 (0.97–0.99) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.02 (1.02–1.32) | 1.01 (1.01–1.01) | 0.98 (0.77–0.99) |
| StudentT LogPDF at 102,400, 16 bytes off | 1.02 (0.97–1.02) | 1.01 (0.96–1.01) | 0.99 (0.98–0.99) |
| Uniform CDF at 4,096, 8 bytes off | 1.00 (1.00–1.56) | 1.02 (1.02–1.04) | 1.02 (0.66–1.04) |
| Uniform CDF at 4,096, 16 bytes off | 1.00 (1.00–1.00) | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) |
| Uniform CDF at 16,384, 8 bytes off | 1.01 (1.00–1.05) | 1.01 (1.00–1.01) | 0.99 (0.95–1.01) |
| Uniform CDF at 16,384, 16 bytes off | 1.00 (0.95–1.05) | 1.01 (1.00–1.01) | 1.01 (0.95–1.06) |
| Uniform CDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.08) | 1.00 (1.00–1.08) |
| Uniform CDF at 102,400, 16 bytes off | 1.05 (1.00–1.15) | 1.00 (1.00–1.12) | 0.97 (0.90–1.00) |
| Uniform PDF at 4,096, 8 bytes off | 1.01 (1.01–1.04) | 1.21 (1.20–1.28) | 1.20 (1.16–1.26) |
| Uniform PDF at 4,096, 16 bytes off | 1.01 (1.00–1.01) | 1.21 (1.21–1.33) | 1.20 (1.20–1.31) |
| Uniform PDF at 16,384, 8 bytes off | 1.01 (0.96–1.01) | 1.19 (1.16–1.25) | 1.18 (1.18–1.24) |
| Uniform PDF at 16,384, 16 bytes off | 1.02 (0.97–2.73) | 1.20 (1.18–1.20) | 1.18 (0.44–1.21) |
| Uniform PDF at 102,400, 8 bytes off | 1.02 (0.99–1.05) | 1.13 (1.09–1.14) | 1.10 (1.06–1.13) |
| Uniform PDF at 102,400, 16 bytes off | 1.00 (0.96–1.06) | 1.13 (1.08–1.14) | 1.13 (1.07–1.14) |

Over 1.10 when off: 0 of 72 (0.0%). Brought to it or below by the head: none. Slower by over 3% with it: Exponential LogPDF at 4,096, 8 bytes off, Exponential LogPDF at 4,096, 16 bytes off, Exponential LogPDF at 16,384, 8 bytes off, Exponential LogPDF at 16,384, 16 bytes off, Exponential LogPDF at 102,400, 8 bytes off, Exponential LogPDF at 102,400, 16 bytes off, Gaussian LogPDF at 4,096, 8 bytes off, Gaussian LogPDF at 4,096, 16 bytes off, Gaussian LogPDF at 16,384, 8 bytes off, Gaussian LogPDF at 16,384, 16 bytes off, Gaussian LogPDF at 102,400, 16 bytes off, HalfNormal LogPDF at 4,096, 8 bytes off, HalfNormal LogPDF at 4,096, 16 bytes off, HalfNormal LogPDF at 16,384, 8 bytes off, HalfNormal LogPDF at 16,384, 16 bytes off, HalfNormal LogPDF at 102,400, 8 bytes off, HalfNormal LogPDF at 102,400, 16 bytes off, Laplace LogPDF at 4,096, 8 bytes off, Laplace LogPDF at 4,096, 16 bytes off, Laplace LogPDF at 16,384, 8 bytes off, Laplace LogPDF at 16,384, 16 bytes off, Laplace LogPDF at 102,400, 8 bytes off, Uniform PDF at 4,096, 8 bytes off, Uniform PDF at 4,096, 16 bytes off, Uniform PDF at 16,384, 8 bytes off, Uniform PDF at 16,384, 16 bytes off, Uniform PDF at 102,400, 8 bytes off, Uniform PDF at 102,400, 16 bytes off.

**The short first block does not meet its limits**: no reason to build it here.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 1,024 | 0.343 | 0.342 | 1.00 (1.00–1.06) |
| Exponential LogPDF at 4,096 | 0.329 | 0.326 | 0.99 (0.99–1.10) |
| Exponential LogPDF at 32,768 | 0.393 | 0.391 | 1.00 (0.99–1.17) |
| Exponential LogPDF at 102,400 | 0.384 | 0.385 | 1.00 (1.00–1.08) |
| Exponential LogPDF at 512,000 | 0.496 | 0.511 | 1.03 (0.91–1.06) |
| Gaussian CDF at 1,024 | 12.002 | 12.181 | 1.02 (1.01–1.12) |
| Gaussian CDF at 4,096 | 12.550 | 12.598 | 1.01 (1.00–1.11) |
| Gaussian CDF at 32,768 | 13.301 | 13.256 | 1.00 (0.99–1.11) |
| Gaussian CDF at 102,400 | 13.495 | 13.241 | 0.98 (0.98–1.09) |
| Gaussian CDF at 512,000 | 13.779 | 13.650 | 0.99 (0.94–1.11) |
| Gaussian LogPDF at 1,024 | 0.405 | 0.269 | 0.66 (0.66–0.70) |
| Gaussian LogPDF at 4,096 | 0.515 | 0.240 | 0.47 (0.46–0.52) |
| Gaussian LogPDF at 32,768 | 0.784 | 0.339 | 0.44 (0.43–0.49) |
| Gaussian LogPDF at 102,400 | 0.974 | 0.344 | 0.35 (0.35–0.38) |
| Gaussian LogPDF at 512,000 | 1.102 | 0.482 | 0.44 (0.40–0.47) |
| Gaussian PDF at 1,024 | 2.552 | 2.496 | 0.98 (0.97–1.03) |
| Gaussian PDF at 4,096 | 2.652 | 2.462 | 0.93 (0.93–0.98) |
| Gaussian PDF at 32,768 | 2.902 | 2.608 | 0.90 (0.90–0.90) |
| Gaussian PDF at 102,400 | 3.123 | 2.702 | 0.87 (0.86–0.92) |
| Gaussian PDF at 512,000 | 3.264 | 2.830 | 0.87 (0.82–0.91) |
| HalfNormal PDF at 1,024 | 2.789 | 2.788 | 1.00 (1.00–1.05) |
| HalfNormal PDF at 4,096 | 2.797 | 2.796 | 1.00 (1.00–1.03) |
| HalfNormal PDF at 32,768 | 2.942 | 2.935 | 1.00 (1.00–1.03) |
| HalfNormal PDF at 102,400 | 2.943 | 2.932 | 1.00 (0.99–1.00) |
| HalfNormal PDF at 512,000 | 3.218 | 3.220 | 0.98 (0.84–1.01) |
| Laplace LogPDF at 1,024 | 0.267 | 0.267 | 1.00 (1.00–1.11) |
| Laplace LogPDF at 4,096 | 0.235 | 0.235 | 1.00 (0.99–1.10) |
| Laplace LogPDF at 32,768 | 0.344 | 0.344 | 0.99 (0.97–1.14) |
| Laplace LogPDF at 102,400 | 0.335 | 0.335 | 1.00 (0.98–1.12) |
| Laplace LogPDF at 512,000 | 0.469 | 0.480 | 1.04 (0.95–1.07) |
| LogNormal LogPDF at 1,024 | 3.457 | 3.459 | 1.00 (1.00–1.06) |
| LogNormal LogPDF at 4,096 | 3.465 | 3.468 | 1.00 (1.00–1.11) |
| LogNormal LogPDF at 32,768 | 3.474 | 3.475 | 1.00 (1.00–1.11) |
| LogNormal LogPDF at 102,400 | 3.475 | 3.475 | 1.00 (1.00–1.11) |
| LogNormal LogPDF at 512,000 | 3.526 | 3.532 | 1.00 (1.00–1.11) |
| Pareto LogPDF at 1,024 | 3.390 | 3.390 | 1.00 (1.00–1.03) |
| Pareto LogPDF at 4,096 | 3.374 | 3.374 | 1.00 (1.00–1.03) |
| Pareto LogPDF at 32,768 | 3.436 | 3.441 | 1.00 (1.00–1.03) |
| Pareto LogPDF at 102,400 | 3.431 | 3.436 | 1.00 (1.00–1.04) |
| Pareto LogPDF at 512,000 | 3.662 | 3.675 | 1.00 (0.96–1.03) |
| StudentT LogPDF at 1,024 | 4.543 | 4.555 | 1.00 (1.00–1.06) |
| StudentT LogPDF at 4,096 | 4.597 | 4.552 | 0.99 (0.99–1.04) |
| StudentT LogPDF at 32,768 | 4.901 | 4.714 | 0.96 (0.96–1.01) |
| StudentT LogPDF at 102,400 | 5.207 | 4.721 | 0.91 (0.90–0.96) |
| StudentT LogPDF at 512,000 | 5.508 | 5.171 | 0.94 (0.92–0.94) |
| Uniform CDF at 1,024 | 0.613 | 0.613 | 1.00 (1.00–1.12) |
| Uniform CDF at 4,096 | 0.585 | 0.585 | 1.00 (1.00–1.00) |
| Uniform CDF at 32,768 | 0.578 | 0.578 | 1.00 (1.00–1.04) |
| Uniform CDF at 102,400 | 0.576 | 0.576 | 1.00 (1.00–1.03) |
| Uniform CDF at 512,000 | 0.639 | 0.640 | 0.99 (0.94–1.03) |
| Exponential LogPDF at 16,384 | 0.323 | 0.318 | 0.98 (0.90–0.99) |
| Exponential PDF at 16,384 | 2.776 | 2.776 | 1.00 (0.94–1.05) |
| Gaussian CDF at 16,384 | 12.024 | 12.151 | 1.01 (0.95–1.09) |
| Gaussian LogPDF at 16,384 | 0.560 | 0.235 | 0.42 (0.39–0.44) |
| Gaussian PDF at 16,384 | 2.683 | 2.484 | 0.93 (0.87–0.93) |
| HalfNormal LogPDF at 16,384 | 0.333 | 0.332 | 1.00 (0.97–1.00) |
| Laplace LogPDF at 16,384 | 0.230 | 0.231 | 1.00 (0.91–1.06) |
| LogNormal LogPDF at 16,384 | 3.459 | 3.460 | 1.00 (0.95–1.09) |
| Logistic LogPDF at 16,384 | 5.854 | 5.788 | 0.99 (0.93–0.99) |
| StudentT LogPDF at 16,384 | 4.705 | 4.537 | 0.96 (0.96–1.04) |
| Uniform CDF at 16,384 | 0.579 | 0.579 | 1.00 (0.95–1.01) |
| Uniform PDF at 16,384 | 0.348 | 0.348 | 1.00 (0.94–1.14) |

**Loses more than 10%: none.**

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 5 | 132 of 180 (73.3%) |
| align-old | 180 | 5 | 121 of 180 (67.2%) |
| blocking-new | 140 | 5 | 3 of 140 (2.1%) |
| blocking-old | 140 | 5 | 52 of 140 (37.1%) |

- `align-new_2`: clock pin (start): stood down, 15% of held level samples off the level (1.44116 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_2`: clock pin (end): stood down, 15% of held level samples off the level (1.44116 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_5`: clock pin (start): stood down, 35% of held level samples off the level (1.44214 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_5`: clock pin (end): stood down, 35% of held level samples off the level (1.44214 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_2`: clock pin (start): stood down, 50% of held level samples off the level (1.44312 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_2`: clock pin (end): stood down, 50% of held level samples off the level (1.44312 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_5`: clock pin (start): stood down, 16% of held level samples off the level (1.44067 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_5`: clock pin (end): stood down, 16% of held level samples off the level (1.44067 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_1`: clock pin (start): stood down, 42% of held level samples off the level (1.44263 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_1`: clock pin (end): stood down, 42% of held level samples off the level (1.44263 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
