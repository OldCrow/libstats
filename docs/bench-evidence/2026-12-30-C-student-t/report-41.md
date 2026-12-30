# Step 4.4 check, C (AVX2)

Old 1b5d45f8, new c40797de; 3 passes, 2026-12-30 08:49 to 2026-12-30 10:52. Blocks and the short first block are decided on K and I.

## F2: blocks of 1,024 against one call

Above 1, blocks are faster. The last column removes the cost of a public call per block, which the library's own loop would not pay (an estimate from the two block sizes).

| Row | whole, ns | gain | gain without the calls |
|---|---|---|---|
| Exponential LogPDF at 102,400 | 0.356 | 0.92 (0.87–0.93) | 0.99 (0.98–1.08) |
| Exponential LogPDF at 512,000 | 0.377 | 0.90 (0.90–0.94) | 1.04 (1.02–1.23) |
| Gaussian CDF at 102,400 | 10.859 | 0.94 (0.88–1.00) | 0.93 (0.80–1.01) |
| Gaussian CDF at 512,000 | 10.947 | 1.00 (0.97–1.04) | 1.01 (0.96–1.04) |
| Gaussian LogPDF at 102,400 | 0.312 | 0.91 (0.86–1.00) | 1.05 (0.99–1.17) |
| Gaussian LogPDF at 512,000 | 0.320 | 0.93 (0.88–0.94) | 1.04 (1.02–1.13) |
| Gaussian PDF at 102,400 | 2.342 | 1.04 (1.01–1.08) | 1.06 (0.99–1.11) |
| Gaussian PDF at 512,000 | 2.391 | 1.03 (1.03–1.06) | 1.06 (1.04–1.12) |
| HalfNormal PDF at 102,400 | 2.616 | 1.03 (0.95–1.03) | 1.04 (0.96–1.06) |
| HalfNormal PDF at 512,000 | 2.631 | 1.04 (1.03–1.05) | 1.06 (1.05–1.07) |
| Laplace LogPDF at 102,400 | 0.311 | 0.89 (0.84–0.90) | 1.04 (0.91–1.06) |
| Laplace LogPDF at 512,000 | 0.328 | 0.91 (0.85–0.91) | 1.03 (0.93–1.07) |
| LogNormal LogPDF at 102,400 | 2.821 | 1.00 (0.94–1.00) | 1.02 (0.97–1.02) |
| LogNormal LogPDF at 512,000 | 2.949 | 1.00 (1.00–1.00) | 1.02 (1.02–1.02) |
| Pareto LogPDF at 102,400 | 2.933 | 0.98 (0.92–1.02) | 1.00 (0.86–1.04) |
| Pareto LogPDF at 512,000 | 2.970 | 1.07 (1.02–1.08) | 1.10 (1.05–1.12) |
| StudentT LogPDF at 102,400 | 3.227 | 1.04 (1.03–1.09) | 1.08 (1.05–1.37) |
| StudentT LogPDF at 512,000 | 3.257 | 1.04 (1.03–1.06) | 1.05 (1.05–1.08) |
| Uniform CDF at 102,400 | 0.470 | 0.91 (0.84–0.92) | 0.99 (0.84–1.00) |
| Uniform CDF at 512,000 | 0.507 | 0.91 (0.90–0.91) | 1.00 (0.98–1.00) |

**No row gains over 1.10.** Blocks are not needed here.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 1.02 (0.99–1.04) | 1.14 (1.14–1.17) | 1.14 (1.10–1.15) |
| Exponential LogPDF at 4,096, 16 bytes off | 1.01 (0.97–1.02) | 1.14 (1.10–1.17) | 1.14 (1.12–1.15) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.00 (0.95–1.01) | 1.09 (1.05–1.12) | 1.12 (1.09–1.12) |
| Exponential LogPDF at 16,384, 16 bytes off | 0.99 (0.98–1.11) | 1.10 (1.08–1.22) | 1.10 (1.09–1.12) |
| Exponential LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.03) | 1.10 (0.91–1.10) | 1.07 (0.91–1.09) |
| Exponential LogPDF at 102,400, 16 bytes off | 1.00 (0.91–1.01) | 1.09 (1.02–1.10) | 1.09 (1.08–1.12) |
| Exponential PDF at 4,096, 8 bytes off | 1.05 (1.00–1.05) | 1.04 (1.03–1.04) | 0.99 (0.99–1.04) |
| Exponential PDF at 4,096, 16 bytes off | 1.05 (1.05–1.05) | 1.04 (1.04–1.04) | 0.99 (0.99–0.99) |
| Exponential PDF at 16,384, 8 bytes off | 1.05 (1.05–1.05) | 1.02 (0.90–1.03) | 0.98 (0.85–0.98) |
| Exponential PDF at 16,384, 16 bytes off | 1.05 (0.92–1.06) | 1.03 (0.89–1.03) | 0.97 (0.96–0.98) |
| Exponential PDF at 102,400, 8 bytes off | 1.06 (1.04–1.08) | 1.01 (1.01–1.03) | 0.97 (0.94–0.97) |
| Exponential PDF at 102,400, 16 bytes off | 1.05 (1.04–1.08) | 1.02 (1.01–1.09) | 0.98 (0.96–1.01) |
| Gaussian CDF at 4,096, 8 bytes off | 1.01 (1.00–1.13) | 1.01 (0.98–1.01) | 1.00 (0.87–1.00) |
| Gaussian CDF at 4,096, 16 bytes off | 1.00 (1.00–1.00) | 1.01 (1.01–1.04) | 1.01 (1.01–1.03) |
| Gaussian CDF at 16,384, 8 bytes off | 1.00 (0.84–1.01) | 1.01 (0.92–1.01) | 1.00 (1.00–1.09) |
| Gaussian CDF at 16,384, 16 bytes off | 1.00 (0.91–1.00) | 1.01 (0.89–1.01) | 1.00 (0.98–1.00) |
| Gaussian CDF at 102,400, 8 bytes off | 1.00 (1.00–1.15) | 1.00 (0.99–1.00) | 1.00 (0.86–1.00) |
| Gaussian CDF at 102,400, 16 bytes off | 1.00 (1.00–1.15) | 1.00 (1.00–1.15) | 1.00 (1.00–1.00) |
| Gaussian LogPDF at 4,096, 8 bytes off | 1.01 (0.99–1.03) | 1.13 (1.05–1.15) | 1.12 (1.06–1.13) |
| Gaussian LogPDF at 4,096, 16 bytes off | 1.01 (0.99–1.02) | 1.12 (1.12–1.15) | 1.12 (1.11–1.13) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.08 (1.02–1.15) | 1.14 (1.01–1.18) | 1.02 (0.99–1.05) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.03 (0.88–1.10) | 1.11 (0.97–1.15) | 1.08 (1.04–1.09) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.02 (1.01–1.05) | 1.04 (0.92–1.08) | 1.02 (0.90–1.03) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.05 (0.99–1.05) | 1.05 (0.98–1.07) | 0.99 (0.99–1.02) |
| Gaussian PDF at 4,096, 8 bytes off | 1.07 (1.06–1.07) | 1.02 (0.95–1.02) | 0.96 (0.89–0.96) |
| Gaussian PDF at 4,096, 16 bytes off | 1.07 (0.99–1.07) | 1.02 (0.96–1.02) | 0.96 (0.96–0.97) |
| Gaussian PDF at 16,384, 8 bytes off | 1.06 (1.06–1.06) | 1.01 (0.95–1.01) | 0.95 (0.89–0.95) |
| Gaussian PDF at 16,384, 16 bytes off | 1.06 (0.96–1.07) | 1.01 (1.01–1.01) | 0.95 (0.95–1.05) |
| Gaussian PDF at 102,400, 8 bytes off | 1.05 (1.04–1.12) | 0.99 (0.98–1.00) | 0.95 (0.87–0.96) |
| Gaussian PDF at 102,400, 16 bytes off | 1.03 (1.02–1.04) | 1.00 (0.99–1.00) | 0.96 (0.96–0.98) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.00 (0.99–1.05) | 1.16 (1.15–1.22) | 1.16 (1.16–1.17) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.03 (1.00–1.07) | 1.16 (1.15–1.22) | 1.16 (1.08–1.19) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 1.00 (0.98–1.02) | 1.11 (1.05–1.15) | 1.13 (1.06–1.13) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.02 (0.98–1.03) | 1.16 (1.11–1.23) | 1.14 (1.13–1.19) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.08 (1.03–1.14) | 1.10 (1.08–1.17) | 1.02 (1.02–1.05) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 1.01 (1.00–1.06) | 1.11 (1.06–1.17) | 1.10 (1.05–1.11) |
| Laplace LogPDF at 4,096, 8 bytes off | 1.02 (1.02–1.03) | 1.08 (1.08–1.15) | 1.06 (1.05–1.13) |
| Laplace LogPDF at 4,096, 16 bytes off | 1.02 (0.99–1.05) | 1.12 (1.11–1.12) | 1.10 (1.07–1.12) |
| Laplace LogPDF at 16,384, 8 bytes off | 0.96 (0.92–0.96) | 1.08 (0.94–1.09) | 1.12 (1.03–1.13) |
| Laplace LogPDF at 16,384, 16 bytes off | 0.99 (0.96–1.03) | 1.03 (1.01–1.09) | 1.06 (1.04–1.07) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.02 (1.02–1.21) | 1.07 (1.04–1.21) | 1.02 (1.00–1.05) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.02 (0.99–1.06) | 1.11 (1.07–1.17) | 1.05 (1.05–1.17) |
| LogNormal LogPDF at 4,096, 8 bytes off | 1.01 (0.96–1.01) | 1.04 (1.03–1.05) | 1.03 (1.03–1.09) |
| LogNormal LogPDF at 4,096, 16 bytes off | 1.01 (1.01–1.02) | 1.04 (1.03–1.04) | 1.03 (1.02–1.03) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.01 (1.00–1.01) | 1.03 (1.03–1.03) | 1.02 (1.02–1.02) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.01 (1.00–1.01) | 1.02 (1.02–1.03) | 1.02 (1.01–1.02) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.01 (1.00–1.01) | 1.02 (0.99–1.03) | 1.02 (0.99–1.02) |
| LogNormal LogPDF at 102,400, 16 bytes off | 1.01 (0.94–1.01) | 1.02 (1.02–1.03) | 1.02 (1.02–1.09) |
| Logistic LogPDF at 4,096, 8 bytes off | 1.02 (1.02–1.09) | 1.01 (1.01–1.01) | 0.99 (0.93–0.99) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.02 (0.99–1.02) | 1.01 (1.00–1.01) | 0.99 (0.99–1.01) |
| Logistic LogPDF at 16,384, 8 bytes off | 1.02 (1.01–1.03) | 1.01 (0.95–1.01) | 0.98 (0.94–0.98) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.02 (1.01–1.02) | 1.01 (1.00–1.01) | 0.98 (0.98–0.99) |
| Logistic LogPDF at 102,400, 8 bytes off | 1.02 (1.01–1.02) | 1.00 (0.96–1.00) | 0.98 (0.95–0.98) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.02 (1.02–1.02) | 1.00 (1.00–1.00) | 0.98 (0.98–0.98) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.03 (1.03–1.05) | 1.02 (0.98–1.02) | 0.99 (0.94–0.99) |
| StudentT LogPDF at 4,096, 16 bytes off | 1.03 (1.03–1.18) | 1.02 (1.02–1.02) | 0.99 (0.87–0.99) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.04 (1.04–1.05) | 1.03 (1.03–1.08) | 0.99 (0.99–1.04) |
| StudentT LogPDF at 16,384, 16 bytes off | 1.05 (1.03–1.11) | 1.04 (1.02–1.05) | 0.98 (0.94–0.99) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.02 (1.02–1.20) | 1.00 (0.99–1.01) | 0.98 (0.83–0.98) |
| StudentT LogPDF at 102,400, 16 bytes off | 1.02 (1.01–1.21) | 1.01 (1.00–1.18) | 0.98 (0.98–0.98) |
| Uniform CDF at 4,096, 8 bytes off | 1.00 (1.00–1.04) | 1.02 (1.02–1.04) | 1.02 (1.01–1.02) |
| Uniform CDF at 4,096, 16 bytes off | 1.00 (1.00–1.12) | 1.02 (1.01–1.02) | 1.02 (0.90–1.02) |
| Uniform CDF at 16,384, 8 bytes off | 1.00 (0.99–1.00) | 1.01 (0.97–1.01) | 1.01 (0.98–1.01) |
| Uniform CDF at 16,384, 16 bytes off | 1.00 (0.99–1.00) | 1.01 (1.00–1.01) | 1.01 (1.01–1.01) |
| Uniform CDF at 102,400, 8 bytes off | 1.00 (1.00–1.02) | 1.01 (1.00–1.15) | 1.01 (1.00–1.12) |
| Uniform CDF at 102,400, 16 bytes off | 1.00 (1.00–1.14) | 1.01 (1.01–1.01) | 1.01 (0.89–1.01) |
| Uniform PDF at 4,096, 8 bytes off | 1.01 (0.99–1.01) | 1.17 (1.17–1.18) | 1.17 (1.16–1.19) |
| Uniform PDF at 4,096, 16 bytes off | 1.01 (0.98–1.03) | 1.17 (1.13–1.18) | 1.15 (1.14–1.16) |
| Uniform PDF at 16,384, 8 bytes off | 1.04 (0.96–1.13) | 1.15 (1.09–1.17) | 1.13 (1.02–1.14) |
| Uniform PDF at 16,384, 16 bytes off | 1.03 (0.95–1.13) | 1.16 (1.09–1.28) | 1.13 (1.13–1.14) |
| Uniform PDF at 102,400, 8 bytes off | 0.99 (0.96–1.00) | 1.06 (1.05–1.22) | 1.11 (1.06–1.22) |
| Uniform PDF at 102,400, 16 bytes off | 0.99 (0.97–1.00) | 1.08 (1.07–1.09) | 1.09 (1.09–1.10) |

Over 1.10 when off: 0 of 72 (0.0%). Brought to it or below by the head: none. Slower by over 3% with it: Exponential LogPDF at 4,096, 8 bytes off, Exponential LogPDF at 4,096, 16 bytes off, Exponential LogPDF at 16,384, 8 bytes off, Exponential LogPDF at 16,384, 16 bytes off, Exponential LogPDF at 102,400, 8 bytes off, Exponential LogPDF at 102,400, 16 bytes off, Gaussian LogPDF at 4,096, 8 bytes off, Gaussian LogPDF at 4,096, 16 bytes off, Gaussian LogPDF at 16,384, 16 bytes off, HalfNormal LogPDF at 4,096, 8 bytes off, HalfNormal LogPDF at 4,096, 16 bytes off, HalfNormal LogPDF at 16,384, 8 bytes off, HalfNormal LogPDF at 16,384, 16 bytes off, HalfNormal LogPDF at 102,400, 16 bytes off, Laplace LogPDF at 4,096, 8 bytes off, Laplace LogPDF at 4,096, 16 bytes off, Laplace LogPDF at 16,384, 8 bytes off, Laplace LogPDF at 16,384, 16 bytes off, Laplace LogPDF at 102,400, 16 bytes off, Uniform PDF at 4,096, 8 bytes off, Uniform PDF at 4,096, 16 bytes off, Uniform PDF at 16,384, 8 bytes off, Uniform PDF at 16,384, 16 bytes off, Uniform PDF at 102,400, 8 bytes off, Uniform PDF at 102,400, 16 bytes off.

**The short first block does not meet its limits**: no reason to build it here.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 1,024 | 0.664 | 0.316 | 0.47 (0.41–0.53) |
| Exponential LogPDF at 4,096 | 0.700 | 0.302 | 0.43 (0.37–0.48) |
| Exponential LogPDF at 32,768 | 0.876 | 0.371 | 0.41 (0.39–0.50) |
| Exponential LogPDF at 102,400 | 0.951 | 0.356 | 0.37 (0.34–0.48) |
| Exponential LogPDF at 512,000 | 0.951 | 0.377 | 0.38 (0.35–0.51) |
| Gaussian CDF at 1,024 | 9.607 | 9.682 | 1.04 (0.92–1.08) |
| Gaussian CDF at 4,096 | 10.149 | 10.292 | 1.04 (0.90–1.14) |
| Gaussian CDF at 32,768 | 10.873 | 10.900 | 1.00 (0.89–1.29) |
| Gaussian CDF at 102,400 | 11.021 | 10.859 | 0.99 (0.86–1.09) |
| Gaussian CDF at 512,000 | 11.066 | 10.947 | 0.99 (0.89–1.29) |
| Gaussian LogPDF at 1,024 | 0.380 | 0.234 | 0.62 (0.53–0.73) |
| Gaussian LogPDF at 4,096 | 0.450 | 0.209 | 0.46 (0.41–0.53) |
| Gaussian LogPDF at 32,768 | 0.717 | 0.314 | 0.42 (0.41–0.52) |
| Gaussian LogPDF at 102,400 | 0.889 | 0.312 | 0.35 (0.32–0.46) |
| Gaussian LogPDF at 512,000 | 0.894 | 0.320 | 0.36 (0.34–0.45) |
| Gaussian PDF at 1,024 | 2.238 | 2.186 | 0.98 (0.88–0.99) |
| Gaussian PDF at 4,096 | 2.324 | 2.103 | 0.93 (0.84–0.97) |
| Gaussian PDF at 32,768 | 2.549 | 2.258 | 0.88 (0.80–0.99) |
| Gaussian PDF at 102,400 | 2.772 | 2.342 | 0.87 (0.80–0.93) |
| Gaussian PDF at 512,000 | 2.773 | 2.391 | 0.85 (0.79–1.13) |
| HalfNormal PDF at 1,024 | 2.609 | 2.440 | 0.94 (0.83–1.03) |
| HalfNormal PDF at 4,096 | 2.648 | 2.317 | 0.92 (0.87–0.94) |
| HalfNormal PDF at 32,768 | 2.866 | 2.605 | 0.91 (0.80–1.03) |
| HalfNormal PDF at 102,400 | 2.996 | 2.616 | 0.87 (0.79–1.01) |
| HalfNormal PDF at 512,000 | 3.022 | 2.631 | 0.86 (0.79–1.20) |
| Laplace LogPDF at 1,024 | 1.106 | 0.248 | 0.22 (0.19–0.24) |
| Laplace LogPDF at 4,096 | 1.162 | 0.217 | 0.19 (0.16–0.23) |
| Laplace LogPDF at 32,768 | 1.450 | 0.308 | 0.22 (0.19–0.23) |
| Laplace LogPDF at 102,400 | 1.603 | 0.311 | 0.19 (0.18–0.22) |
| Laplace LogPDF at 512,000 | 1.625 | 0.328 | 0.20 (0.18–0.25) |
| LogNormal LogPDF at 1,024 | 3.511 | 2.759 | 0.83 (0.73–0.90) |
| LogNormal LogPDF at 4,096 | 3.561 | 2.862 | 0.82 (0.72–0.92) |
| LogNormal LogPDF at 32,768 | 3.637 | 2.944 | 0.81 (0.70–0.98) |
| LogNormal LogPDF at 102,400 | 3.632 | 2.821 | 0.81 (0.71–0.87) |
| LogNormal LogPDF at 512,000 | 3.660 | 2.949 | 0.80 (0.70–1.03) |
| Pareto LogPDF at 1,024 | 3.194 | 2.715 | 0.90 (0.78–0.97) |
| Pareto LogPDF at 4,096 | 3.183 | 2.819 | 0.90 (0.80–1.02) |
| Pareto LogPDF at 32,768 | 3.296 | 2.741 | 0.89 (0.79–0.96) |
| Pareto LogPDF at 102,400 | 3.402 | 2.933 | 0.86 (0.75–1.00) |
| Pareto LogPDF at 512,000 | 3.403 | 2.970 | 0.87 (0.80–1.15) |
| StudentT LogPDF at 1,024 | 3.775 | 2.839 | 0.80 (0.71–0.82) |
| StudentT LogPDF at 4,096 | 3.821 | 2.988 | 0.79 (0.71–0.85) |
| StudentT LogPDF at 32,768 | 4.100 | 3.223 | 0.79 (0.68–0.90) |
| StudentT LogPDF at 102,400 | 4.396 | 3.227 | 0.74 (0.66–0.84) |
| StudentT LogPDF at 512,000 | 4.457 | 3.257 | 0.73 (0.64–1.00) |
| Uniform CDF at 1,024 | 1.218 | 0.505 | 0.44 (0.39–0.48) |
| Uniform CDF at 4,096 | 1.193 | 0.512 | 0.43 (0.37–0.48) |
| Uniform CDF at 32,768 | 1.199 | 0.493 | 0.42 (0.38–0.47) |
| Uniform CDF at 102,400 | 1.200 | 0.470 | 0.42 (0.37–0.43) |
| Uniform CDF at 512,000 | 1.202 | 0.507 | 0.42 (0.38–0.55) |
| Exponential LogPDF at 16,384 | 0.767 | 0.309 | 0.42 (0.40–0.44) |
| Exponential PDF at 16,384 | 2.598 | 2.486 | 0.96 (0.95–1.01) |
| Gaussian CDF at 16,384 | 10.657 | 10.757 | 1.01 (1.01–1.10) |
| Gaussian LogPDF at 16,384 | 0.548 | 0.235 | 0.42 (0.42–0.49) |
| Gaussian PDF at 16,384 | 2.404 | 2.178 | 0.92 (0.91–0.97) |
| HalfNormal LogPDF at 16,384 | 0.814 | 0.303 | 0.36 (0.34–0.37) |
| Laplace LogPDF at 16,384 | 1.236 | 0.254 | 0.21 (0.18–0.21) |
| LogNormal LogPDF at 16,384 | 3.583 | 2.941 | 0.82 (0.82–0.83) |
| Logistic LogPDF at 16,384 | 5.877 | 4.966 | 0.84 (0.84–0.87) |
| StudentT LogPDF at 16,384 | 3.991 | 3.021 | 0.76 (0.74–0.76) |
| Uniform CDF at 16,384 | 1.189 | 0.506 | 0.43 (0.43–0.45) |
| Uniform PDF at 16,384 | 0.414 | 0.325 | 0.78 (0.72–0.80) |

**Loses more than 10%: none.**

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 3 | 77 of 180 (42.8%) |
| align-old | 180 | 3 | 59 of 180 (32.8%) |
| blocking-new | 140 | 3 | 126 of 140 (90.0%) |
| blocking-old | 140 | 3 | 71 of 140 (50.7%) |

- `align-new_1`: clock pin (start): stood down, 98% of held level samples off the level (1.29517 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-new_1`: clock pin (end): stood down, 98% of held level samples off the level (1.29517 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_1`: clock pin (start): stood down, 98% of held level samples off the level (1.30249 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_1`: clock pin (end): stood down, 98% of held level samples off the level (1.30249 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_1`: clock pin (start): stood down, 60% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_1`: clock pin (end): stood down, 60% of held level samples off the level (1.26294 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_2`: clock pin (start): stood down, 17% of held level samples off the level (1.26147 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-new_2`: clock pin (end): stood down, 17% of held level samples off the level (1.26147 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_1`: clock pin (start): stood down, 43% of held level samples off the level (1.26245 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `blocking-old_1`: clock pin (end): stood down, 43% of held level samples off the level (1.26245 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
