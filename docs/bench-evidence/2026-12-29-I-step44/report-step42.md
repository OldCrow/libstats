# Step 4.4 check, I (AVX)

Old 1b5d45f8, new 9eb7968c; 3 passes, 2026-12-29 17:52 to 2026-12-29 18:53. Blocks and the short first block are decided on K and I.

## F2: blocks of 1,024 against one call

Above 1, blocks are faster. The last column removes the cost of a public call per block, which the library's own loop would not pay (an estimate from the two block sizes).

| Row | whole, ns | gain | gain without the calls |
|---|---|---|---|
| Exponential LogPDF at 102,400 | 0.618 | 0.97 (0.97–0.97) | 1.00 (1.00–1.00) |
| Exponential LogPDF at 512,000 | 0.766 | 0.98 (0.98–0.98) | 1.00 (1.00–1.01) |
| Gaussian CDF at 102,400 | 16.647 | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) |
| Gaussian CDF at 512,000 | 16.951 | 1.03 (1.02–1.08) | 1.03 (1.03–1.08) |
| Gaussian LogPDF at 102,400 | 0.521 | 0.96 (0.96–0.96) | 1.00 (1.00–1.00) |
| Gaussian LogPDF at 512,000 | 0.714 | 0.97 (0.97–0.98) | 1.00 (0.99–1.00) |
| Gaussian PDF at 102,400 | 4.822 | 1.04 (1.04–1.04) | 1.05 (1.05–1.05) |
| Gaussian PDF at 512,000 | 5.043 | 1.04 (1.04–1.04) | 1.06 (1.05–1.06) |
| HalfNormal PDF at 102,400 | 5.197 | 1.05 (1.05–1.05) | 1.06 (1.06–1.06) |
| HalfNormal PDF at 512,000 | 5.515 | 1.08 (1.08–1.08) | 1.09 (1.09–1.09) |
| Laplace LogPDF at 102,400 | 0.521 | 0.96 (0.96–0.96) | 1.00 (1.00–1.00) |
| Laplace LogPDF at 512,000 | 0.717 | 0.97 (0.97–0.98) | 1.00 (0.99–1.00) |
| LogNormal LogPDF at 102,400 | 6.020 | 1.00 (1.00–1.00) | 1.01 (1.01–1.01) |
| LogNormal LogPDF at 512,000 | 6.050 | 1.00 (1.00–1.00) | 1.01 (1.01–1.01) |
| Pareto LogPDF at 102,400 | 6.103 | 1.04 (1.04–1.04) | 1.05 (1.05–1.05) |
| Pareto LogPDF at 512,000 | 6.292 | 1.07 (1.06–1.07) | 1.08 (1.08–1.08) |
| StudentT LogPDF at 102,400 | 8.053 | 1.03 (1.03–1.03) | 1.03 (1.03–1.03) |
| StudentT LogPDF at 512,000 | 8.517 | 1.05 (1.05–1.05) | 1.05 (1.05–1.06) |
| Uniform CDF at 102,400 | 2.024 | 0.99 (0.99–0.99) | 1.00 (1.00–1.00) |
| Uniform CDF at 512,000 | 2.048 | 0.99 (0.99–0.99) | 1.00 (1.00–1.00) |

**No row gains over 1.10.** Blocks are not needed here.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 1.30 (1.29–1.30) | 1.32 (1.32–1.32) | 1.02 (1.02–1.02) |
| Exponential LogPDF at 4,096, 16 bytes off | 1.25 (1.25–1.25) | 1.10 (1.09–1.10) | 0.88 (0.88–0.88) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.27 (1.27–1.29) | 1.27 (1.26–1.29) | 1.00 (1.00–1.00) |
| Exponential LogPDF at 16,384, 16 bytes off | 1.25 (1.19–1.25) | 1.11 (1.05–1.11) | 0.89 (0.88–0.89) |
| Exponential LogPDF at 102,400, 8 bytes off | 1.15 (1.15–1.15) | 1.13 (1.13–1.13) | 0.98 (0.98–0.98) |
| Exponential LogPDF at 102,400, 16 bytes off | 1.12 (1.12–1.13) | 1.04 (1.04–1.04) | 0.92 (0.92–0.92) |
| Exponential PDF at 4,096, 8 bytes off | 1.14 (1.13–1.14) | 1.05 (1.05–1.05) | 0.92 (0.92–0.92) |
| Exponential PDF at 4,096, 16 bytes off | 1.09 (1.09–1.10) | 1.02 (1.01–1.02) | 0.93 (0.93–0.93) |
| Exponential PDF at 16,384, 8 bytes off | 1.14 (1.14–1.14) | 1.04 (1.04–1.04) | 0.92 (0.92–0.92) |
| Exponential PDF at 16,384, 16 bytes off | 1.09 (1.09–1.10) | 1.01 (1.01–1.02) | 0.93 (0.93–0.93) |
| Exponential PDF at 102,400, 8 bytes off | 1.12 (1.12–1.12) | 1.02 (1.02–1.03) | 0.92 (0.92–0.92) |
| Exponential PDF at 102,400, 16 bytes off | 1.07 (1.07–1.07) | 1.01 (1.01–1.01) | 0.94 (0.94–0.94) |
| Gaussian CDF at 4,096, 8 bytes off | 1.03 (1.03–1.03) | 1.01 (1.01–1.01) | 0.99 (0.98–0.99) |
| Gaussian CDF at 4,096, 16 bytes off | 1.01 (1.01–1.02) | 1.00 (1.00–1.01) | 0.99 (0.99–0.99) |
| Gaussian CDF at 16,384, 8 bytes off | 1.03 (1.03–1.03) | 1.01 (1.01–1.02) | 0.99 (0.99–0.99) |
| Gaussian CDF at 16,384, 16 bytes off | 1.01 (1.01–1.01) | 1.00 (1.00–1.01) | 0.99 (0.99–0.99) |
| Gaussian CDF at 102,400, 8 bytes off | 1.02 (1.02–1.02) | 1.00 (1.00–1.01) | 0.98 (0.98–0.99) |
| Gaussian CDF at 102,400, 16 bytes off | 1.01 (1.01–1.01) | 1.00 (1.00–1.01) | 0.99 (0.99–0.99) |
| Gaussian LogPDF at 4,096, 8 bytes off | 1.31 (1.31–1.34) | 1.10 (1.10–1.13) | 0.84 (0.84–0.84) |
| Gaussian LogPDF at 4,096, 16 bytes off | 1.28 (1.28–1.30) | 1.07 (1.07–1.09) | 0.84 (0.83–0.84) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.31 (1.28–1.31) | 1.11 (1.09–1.13) | 0.85 (0.85–0.86) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.29 (1.23–1.29) | 1.09 (1.03–1.10) | 0.85 (0.84–0.85) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.17 (1.17–1.17) | 1.06 (1.06–1.06) | 0.90 (0.90–0.91) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.15 (1.15–1.15) | 1.03 (1.02–1.03) | 0.90 (0.89–0.90) |
| Gaussian PDF at 4,096, 8 bytes off | 1.15 (1.14–1.15) | 1.01 (1.01–1.02) | 0.88 (0.88–0.88) |
| Gaussian PDF at 4,096, 16 bytes off | 1.10 (1.10–1.10) | 1.01 (1.01–1.01) | 0.92 (0.92–0.93) |
| Gaussian PDF at 16,384, 8 bytes off | 1.14 (1.13–1.15) | 1.01 (1.01–1.02) | 0.89 (0.88–0.89) |
| Gaussian PDF at 16,384, 16 bytes off | 1.09 (1.09–1.10) | 1.00 (1.00–1.01) | 0.92 (0.92–0.92) |
| Gaussian PDF at 102,400, 8 bytes off | 1.12 (1.12–1.13) | 1.01 (1.00–1.01) | 0.90 (0.90–0.90) |
| Gaussian PDF at 102,400, 16 bytes off | 1.08 (1.08–1.09) | 1.00 (1.00–1.01) | 0.93 (0.93–0.93) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.29 (1.29–1.30) | 1.32 (1.32–1.33) | 1.02 (1.02–1.02) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.25 (1.25–1.26) | 1.10 (1.10–1.10) | 0.88 (0.88–0.88) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 1.27 (1.26–1.28) | 1.28 (1.27–1.30) | 1.01 (1.00–1.01) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.25 (1.19–1.25) | 1.12 (1.05–1.12) | 0.89 (0.88–0.90) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.16 (1.15–1.16) | 1.14 (1.14–1.15) | 0.99 (0.99–0.99) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 1.13 (1.13–1.13) | 1.04 (1.04–1.04) | 0.92 (0.92–0.92) |
| Laplace LogPDF at 4,096, 8 bytes off | 1.32 (1.32–1.33) | 1.10 (1.10–1.11) | 0.83 (0.83–0.83) |
| Laplace LogPDF at 4,096, 16 bytes off | 1.29 (1.28–1.30) | 1.07 (1.07–1.08) | 0.83 (0.83–0.83) |
| Laplace LogPDF at 16,384, 8 bytes off | 1.31 (1.28–1.31) | 1.10 (1.08–1.12) | 0.85 (0.84–0.85) |
| Laplace LogPDF at 16,384, 16 bytes off | 1.29 (1.23–1.29) | 1.09 (1.02–1.09) | 0.85 (0.83–0.85) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.17 (1.17–1.17) | 1.06 (1.05–1.06) | 0.90 (0.90–0.90) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.15 (1.15–1.15) | 1.03 (1.02–1.03) | 0.89 (0.89–0.89) |
| LogNormal LogPDF at 4,096, 8 bytes off | 1.07 (1.07–1.07) | 1.03 (1.03–1.03) | 0.96 (0.96–0.97) |
| LogNormal LogPDF at 4,096, 16 bytes off | 1.05 (1.05–1.06) | 1.02 (1.02–1.02) | 0.97 (0.97–0.97) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.07 (1.07–1.07) | 1.03 (1.03–1.03) | 0.96 (0.96–0.96) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.05 (1.05–1.06) | 1.02 (1.01–1.02) | 0.97 (0.96–0.97) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.07 (1.07–1.07) | 1.02 (1.02–1.03) | 0.96 (0.96–0.96) |
| LogNormal LogPDF at 102,400, 16 bytes off | 1.05 (1.05–1.05) | 1.01 (1.01–1.02) | 0.96 (0.96–0.97) |
| Logistic LogPDF at 4,096, 8 bytes off | 1.08 (1.07–1.08) | 1.00 (1.00–1.01) | 0.93 (0.93–0.93) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.06 (1.06–1.06) | 1.00 (1.00–1.00) | 0.95 (0.95–0.95) |
| Logistic LogPDF at 16,384, 8 bytes off | 1.08 (1.08–1.08) | 1.00 (1.00–1.00) | 0.93 (0.93–0.93) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.06 (1.05–1.06) | 1.00 (1.00–1.00) | 0.95 (0.95–0.95) |
| Logistic LogPDF at 102,400, 8 bytes off | 1.08 (1.08–1.08) | 1.00 (1.00–1.00) | 0.93 (0.92–0.93) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.06 (1.06–1.06) | 1.00 (1.00–1.00) | 0.95 (0.95–0.95) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.07 (1.07–1.07) | 1.02 (1.02–1.02) | 0.95 (0.95–0.96) |
| StudentT LogPDF at 4,096, 16 bytes off | 1.05 (1.05–1.06) | 1.01 (1.01–1.01) | 0.96 (0.95–0.96) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.07 (1.07–1.07) | 1.02 (1.01–1.02) | 0.95 (0.95–0.95) |
| StudentT LogPDF at 16,384, 16 bytes off | 1.06 (1.05–1.06) | 1.01 (1.01–1.01) | 0.96 (0.95–0.96) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.06 (1.06–1.06) | 1.01 (1.01–1.02) | 0.95 (0.95–0.96) |
| StudentT LogPDF at 102,400, 16 bytes off | 1.05 (1.05–1.05) | 1.01 (1.01–1.01) | 0.96 (0.96–0.96) |
| Uniform CDF at 4,096, 8 bytes off | 1.06 (1.06–1.06) | 1.01 (1.01–1.01) | 0.95 (0.95–0.95) |
| Uniform CDF at 4,096, 16 bytes off | 1.06 (1.06–1.06) | 1.01 (1.00–1.01) | 0.95 (0.95–0.95) |
| Uniform CDF at 16,384, 8 bytes off | 1.06 (1.06–1.06) | 1.01 (1.01–1.01) | 0.95 (0.95–0.95) |
| Uniform CDF at 16,384, 16 bytes off | 1.06 (1.06–1.06) | 1.00 (1.00–1.00) | 0.95 (0.95–0.95) |
| Uniform CDF at 102,400, 8 bytes off | 1.06 (1.06–1.06) | 1.01 (1.01–1.01) | 0.95 (0.95–0.95) |
| Uniform CDF at 102,400, 16 bytes off | 1.06 (1.06–1.06) | 1.00 (1.00–1.00) | 0.95 (0.95–0.95) |
| Uniform PDF at 4,096, 8 bytes off | 1.28 (1.28–1.28) | 1.11 (1.11–1.11) | 0.87 (0.87–0.87) |
| Uniform PDF at 4,096, 16 bytes off | 1.24 (1.24–1.24) | 1.03 (1.03–1.03) | 0.83 (0.83–0.83) |
| Uniform PDF at 16,384, 8 bytes off | 1.26 (1.26–1.27) | 1.10 (1.10–1.13) | 0.88 (0.88–0.89) |
| Uniform PDF at 16,384, 16 bytes off | 1.24 (1.19–1.25) | 1.06 (0.99–1.06) | 0.85 (0.83–0.86) |
| Uniform PDF at 102,400, 8 bytes off | 1.14 (1.14–1.14) | 1.06 (1.06–1.06) | 0.93 (0.93–0.93) |
| Uniform PDF at 102,400, 16 bytes off | 1.12 (1.12–1.12) | 1.02 (1.02–1.02) | 0.91 (0.91–0.91) |

Over 1.10 when off: 36 of 72 (50.0%). Brought to it or below by the head: Exponential LogPDF at 4,096, 16 bytes off, Exponential LogPDF at 102,400, 16 bytes off, Exponential PDF at 4,096, 8 bytes off, Exponential PDF at 16,384, 8 bytes off, Exponential PDF at 102,400, 8 bytes off, Gaussian LogPDF at 4,096, 16 bytes off, Gaussian LogPDF at 16,384, 16 bytes off, Gaussian LogPDF at 102,400, 8 bytes off, Gaussian LogPDF at 102,400, 16 bytes off, Gaussian PDF at 4,096, 8 bytes off, Gaussian PDF at 16,384, 8 bytes off, Gaussian PDF at 102,400, 8 bytes off, HalfNormal LogPDF at 4,096, 16 bytes off, HalfNormal LogPDF at 102,400, 16 bytes off, Laplace LogPDF at 4,096, 8 bytes off, Laplace LogPDF at 4,096, 16 bytes off, Laplace LogPDF at 16,384, 16 bytes off, Laplace LogPDF at 102,400, 8 bytes off, Laplace LogPDF at 102,400, 16 bytes off, Uniform PDF at 4,096, 16 bytes off, Uniform PDF at 16,384, 16 bytes off, Uniform PDF at 102,400, 8 bytes off, Uniform PDF at 102,400, 16 bytes off. Slower by over 3% with it: none.

**The short first block meets its limits.** Build it.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 1,024 | 0.955 | 0.357 | 0.37 (0.37–0.38) |
| Exponential LogPDF at 4,096 | 1.138 | 0.444 | 0.39 (0.39–0.39) |
| Exponential LogPDF at 32,768 | 1.366 | 0.614 | 0.45 (0.45–0.45) |
| Exponential LogPDF at 102,400 | 1.426 | 0.618 | 0.43 (0.43–0.43) |
| Exponential LogPDF at 512,000 | 1.861 | 0.766 | 0.41 (0.41–0.41) |
| Gaussian CDF at 1,024 | 14.749 | 14.743 | 1.00 (0.99–1.02) |
| Gaussian CDF at 4,096 | 15.593 | 15.560 | 1.00 (0.99–1.01) |
| Gaussian CDF at 32,768 | 16.799 | 16.729 | 0.99 (0.98–1.01) |
| Gaussian CDF at 102,400 | 16.844 | 16.647 | 0.99 (0.98–1.01) |
| Gaussian CDF at 512,000 | 17.188 | 16.951 | 1.00 (0.98–1.02) |
| Gaussian LogPDF at 1,024 | 0.702 | 0.251 | 0.36 (0.35–0.36) |
| Gaussian LogPDF at 4,096 | 1.087 | 0.357 | 0.33 (0.33–0.33) |
| Gaussian LogPDF at 32,768 | 1.479 | 0.518 | 0.35 (0.35–0.36) |
| Gaussian LogPDF at 102,400 | 1.664 | 0.521 | 0.31 (0.31–0.31) |
| Gaussian LogPDF at 512,000 | 1.917 | 0.714 | 0.37 (0.37–0.37) |
| Gaussian PDF at 1,024 | 4.640 | 4.343 | 0.94 (0.94–0.96) |
| Gaussian PDF at 4,096 | 5.016 | 4.512 | 0.90 (0.90–0.92) |
| Gaussian PDF at 32,768 | 5.381 | 4.747 | 0.88 (0.87–0.90) |
| Gaussian PDF at 102,400 | 5.586 | 4.822 | 0.86 (0.86–0.89) |
| Gaussian PDF at 512,000 | 5.856 | 5.043 | 0.86 (0.85–0.89) |
| HalfNormal PDF at 1,024 | 5.064 | 4.684 | 0.92 (0.92–0.95) |
| HalfNormal PDF at 4,096 | 5.322 | 4.870 | 0.92 (0.91–0.94) |
| HalfNormal PDF at 32,768 | 5.635 | 5.180 | 0.92 (0.92–0.94) |
| HalfNormal PDF at 102,400 | 5.764 | 5.197 | 0.90 (0.90–0.92) |
| HalfNormal PDF at 512,000 | 6.119 | 5.515 | 0.89 (0.89–0.92) |
| Laplace LogPDF at 1,024 | 1.981 | 0.249 | 0.13 (0.13–0.13) |
| Laplace LogPDF at 4,096 | 2.128 | 0.358 | 0.17 (0.17–0.17) |
| Laplace LogPDF at 32,768 | 2.572 | 0.520 | 0.20 (0.20–0.20) |
| Laplace LogPDF at 102,400 | 2.770 | 0.521 | 0.19 (0.19–0.19) |
| Laplace LogPDF at 512,000 | 3.220 | 0.717 | 0.22 (0.21–0.22) |
| LogNormal LogPDF at 1,024 | 6.989 | 5.991 | 0.86 (0.86–0.88) |
| LogNormal LogPDF at 4,096 | 7.203 | 6.013 | 0.83 (0.83–0.86) |
| LogNormal LogPDF at 32,768 | 7.249 | 6.014 | 0.83 (0.83–0.85) |
| LogNormal LogPDF at 102,400 | 7.237 | 6.020 | 0.83 (0.83–0.85) |
| LogNormal LogPDF at 512,000 | 7.383 | 6.050 | 0.82 (0.81–0.84) |
| Pareto LogPDF at 1,024 | 6.466 | 5.843 | 0.90 (0.90–0.93) |
| Pareto LogPDF at 4,096 | 6.549 | 5.976 | 0.91 (0.91–0.94) |
| Pareto LogPDF at 32,768 | 6.723 | 6.109 | 0.91 (0.91–0.93) |
| Pareto LogPDF at 102,400 | 6.796 | 6.103 | 0.90 (0.90–0.92) |
| Pareto LogPDF at 512,000 | 7.119 | 6.292 | 0.88 (0.88–0.90) |
| StudentT LogPDF at 1,024 | 7.827 | 7.513 | 0.96 (0.96–0.98) |
| StudentT LogPDF at 4,096 | 8.101 | 7.741 | 0.95 (0.95–0.97) |
| StudentT LogPDF at 32,768 | 8.669 | 8.036 | 0.93 (0.92–0.95) |
| StudentT LogPDF at 102,400 | 8.924 | 8.053 | 0.90 (0.90–0.92) |
| StudentT LogPDF at 512,000 | 9.367 | 8.517 | 0.91 (0.90–0.92) |
| Uniform CDF at 1,024 | 2.956 | 2.046 | 0.69 (0.69–0.69) |
| Uniform CDF at 4,096 | 2.936 | 2.028 | 0.69 (0.69–0.69) |
| Uniform CDF at 32,768 | 2.935 | 2.026 | 0.69 (0.69–0.69) |
| Uniform CDF at 102,400 | 2.935 | 2.024 | 0.69 (0.69–0.69) |
| Uniform CDF at 512,000 | 2.977 | 2.048 | 0.69 (0.69–0.69) |
| Exponential LogPDF at 16,384 | 1.242 | 0.487 | 0.39 (0.38–0.40) |
| Exponential PDF at 16,384 | 5.131 | 4.924 | 0.96 (0.95–0.97) |
| Gaussian CDF at 16,384 | 16.386 | 16.352 | 1.00 (0.99–1.00) |
| Gaussian LogPDF at 16,384 | 1.255 | 0.393 | 0.31 (0.31–0.32) |
| Gaussian PDF at 16,384 | 5.151 | 4.595 | 0.89 (0.89–0.90) |
| HalfNormal LogPDF at 16,384 | 1.565 | 0.499 | 0.32 (0.31–0.33) |
| Laplace LogPDF at 16,384 | 2.373 | 0.393 | 0.17 (0.16–0.17) |
| LogNormal LogPDF at 16,384 | 7.205 | 6.008 | 0.83 (0.83–0.84) |
| Logistic LogPDF at 16,384 | 12.329 | 10.332 | 0.84 (0.83–0.84) |
| StudentT LogPDF at 16,384 | 8.418 | 7.823 | 0.93 (0.92–0.93) |
| Uniform CDF at 16,384 | 2.934 | 2.025 | 0.69 (0.69–0.69) |
| Uniform PDF at 16,384 | 0.894 | 0.477 | 0.54 (0.53–0.54) |

**Loses more than 10%: none.**

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 3 | 0 of 180 (0.0%) |
| align-old | 180 | 3 | 0 of 180 (0.0%) |
| blocking-new | 140 | 3 | 0 of 140 (0.0%) |
| blocking-old | 140 | 3 | 0 of 140 (0.0%) |
