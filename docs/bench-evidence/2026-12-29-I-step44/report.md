# Step 4.4 check, I (AVX)

Old ce9a9429, new 9eb7968c; 5 passes, 2026-12-29 15:03 to 2026-12-29 17:52. Blocks and the short first block are decided on K and I.

## F2: blocks of 1,024 against one call

Above 1, blocks are faster. The last column removes the cost of a public call per block, which the library's own loop would not pay (an estimate from the two block sizes).

| Row | whole, ns | gain | gain without the calls |
|---|---|---|---|
| Exponential LogPDF at 102,400 | 0.618 | 0.97 (0.97–0.97) | 1.00 (1.00–1.00) |
| Exponential LogPDF at 512,000 | 0.754 | 0.97 (0.97–0.98) | 1.00 (0.99–1.00) |
| Gaussian CDF at 102,400 | 16.619 | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) |
| Gaussian CDF at 512,000 | 16.890 | 1.03 (1.03–1.03) | 1.03 (1.03–1.03) |
| Gaussian LogPDF at 102,400 | 0.521 | 0.96 (0.96–0.96) | 1.00 (1.00–1.00) |
| Gaussian LogPDF at 512,000 | 0.701 | 0.97 (0.97–0.98) | 1.00 (1.00–1.01) |
| Gaussian PDF at 102,400 | 4.820 | 1.04 (1.04–1.04) | 1.05 (1.05–1.06) |
| Gaussian PDF at 512,000 | 5.007 | 1.04 (1.04–1.04) | 1.06 (1.05–1.06) |
| HalfNormal PDF at 102,400 | 5.191 | 1.05 (1.05–1.05) | 1.06 (1.06–1.07) |
| HalfNormal PDF at 512,000 | 5.473 | 1.08 (1.08–1.09) | 1.09 (1.08–1.09) |
| Laplace LogPDF at 102,400 | 0.520 | 0.96 (0.96–0.96) | 1.00 (1.00–1.00) |
| Laplace LogPDF at 512,000 | 0.703 | 0.97 (0.97–0.97) | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 102,400 | 6.011 | 1.00 (1.00–1.00) | 1.01 (1.01–1.01) |
| LogNormal LogPDF at 512,000 | 6.042 | 1.00 (1.00–1.00) | 1.01 (1.01–1.02) |
| Pareto LogPDF at 102,400 | 6.098 | 1.04 (1.04–1.04) | 1.05 (1.05–1.05) |
| Pareto LogPDF at 512,000 | 6.276 | 1.07 (1.06–1.07) | 1.08 (1.07–1.08) |
| StudentT LogPDF at 102,400 | 8.042 | 1.03 (1.03–1.03) | 1.03 (1.03–1.03) |
| StudentT LogPDF at 512,000 | 8.464 | 1.06 (1.05–1.06) | 1.06 (1.05–1.06) |
| Uniform CDF at 102,400 | 2.024 | 0.99 (0.99–0.99) | 1.00 (1.00–1.00) |
| Uniform CDF at 512,000 | 2.042 | 0.99 (0.99–0.99) | 1.00 (1.00–1.00) |

**No row gains over 1.10.** Blocks are not needed here.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 1.30 (1.29–1.30) | 1.32 (1.31–1.33) | 1.02 (1.02–1.02) |
| Exponential LogPDF at 4,096, 16 bytes off | 1.25 (1.24–1.26) | 1.09 (1.08–1.10) | 0.88 (0.87–0.88) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.28 (1.22–1.35) | 1.29 (1.23–1.35) | 1.00 (1.00–1.01) |
| Exponential LogPDF at 16,384, 16 bytes off | 1.24 (1.16–1.32) | 1.09 (1.03–1.18) | 0.89 (0.88–0.89) |
| Exponential LogPDF at 102,400, 8 bytes off | 1.15 (1.15–1.15) | 1.13 (1.13–1.13) | 0.98 (0.98–0.98) |
| Exponential LogPDF at 102,400, 16 bytes off | 1.12 (1.12–1.13) | 1.04 (1.04–1.04) | 0.92 (0.92–0.92) |
| Exponential PDF at 4,096, 8 bytes off | 1.14 (1.14–1.14) | 1.05 (1.04–1.05) | 0.92 (0.92–0.92) |
| Exponential PDF at 4,096, 16 bytes off | 1.09 (1.09–1.09) | 1.02 (1.01–1.02) | 0.93 (0.93–0.93) |
| Exponential PDF at 16,384, 8 bytes off | 1.14 (1.13–1.16) | 1.04 (1.03–1.06) | 0.92 (0.92–0.92) |
| Exponential PDF at 16,384, 16 bytes off | 1.09 (1.08–1.10) | 1.01 (1.00–1.03) | 0.93 (0.93–0.93) |
| Exponential PDF at 102,400, 8 bytes off | 1.12 (1.12–1.12) | 1.02 (1.02–1.02) | 0.92 (0.91–0.92) |
| Exponential PDF at 102,400, 16 bytes off | 1.07 (1.07–1.07) | 1.01 (1.00–1.01) | 0.94 (0.94–0.94) |
| Gaussian CDF at 4,096, 8 bytes off | 1.03 (1.03–1.03) | 1.01 (1.01–1.01) | 0.98 (0.98–0.99) |
| Gaussian CDF at 4,096, 16 bytes off | 1.02 (1.01–1.02) | 1.01 (1.00–1.01) | 0.99 (0.99–0.99) |
| Gaussian CDF at 16,384, 8 bytes off | 1.03 (1.02–1.03) | 1.01 (1.01–1.02) | 0.99 (0.99–0.99) |
| Gaussian CDF at 16,384, 16 bytes off | 1.01 (1.01–1.02) | 1.00 (1.00–1.01) | 0.99 (0.99–0.99) |
| Gaussian CDF at 102,400, 8 bytes off | 1.02 (1.02–1.02) | 1.01 (1.01–1.01) | 0.98 (0.98–0.99) |
| Gaussian CDF at 102,400, 16 bytes off | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) | 0.99 (0.99–0.99) |
| Gaussian LogPDF at 4,096, 8 bytes off | 1.32 (1.30–1.34) | 1.10 (1.09–1.11) | 0.84 (0.83–0.84) |
| Gaussian LogPDF at 4,096, 16 bytes off | 1.29 (1.27–1.31) | 1.08 (1.06–1.09) | 0.83 (0.83–0.84) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.31 (1.24–1.40) | 1.12 (1.06–1.21) | 0.85 (0.84–0.87) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.29 (1.20–1.37) | 1.09 (1.01–1.17) | 0.85 (0.84–0.85) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.17 (1.17–1.17) | 1.06 (1.05–1.06) | 0.90 (0.90–0.90) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.15 (1.15–1.15) | 1.03 (1.03–1.03) | 0.90 (0.89–0.90) |
| Gaussian PDF at 4,096, 8 bytes off | 1.15 (1.15–1.15) | 1.01 (1.01–1.02) | 0.88 (0.88–0.88) |
| Gaussian PDF at 4,096, 16 bytes off | 1.10 (1.10–1.10) | 1.01 (1.01–1.02) | 0.92 (0.92–0.92) |
| Gaussian PDF at 16,384, 8 bytes off | 1.14 (1.13–1.14) | 1.01 (1.00–1.01) | 0.89 (0.88–0.89) |
| Gaussian PDF at 16,384, 16 bytes off | 1.09 (1.09–1.10) | 1.00 (1.00–1.01) | 0.92 (0.92–0.92) |
| Gaussian PDF at 102,400, 8 bytes off | 1.12 (1.12–1.12) | 1.01 (1.00–1.01) | 0.90 (0.90–0.90) |
| Gaussian PDF at 102,400, 16 bytes off | 1.08 (1.08–1.08) | 1.00 (1.00–1.00) | 0.93 (0.93–0.93) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.29 (1.29–1.30) | 1.32 (1.32–1.32) | 1.02 (1.02–1.02) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.25 (1.24–1.25) | 1.10 (1.09–1.11) | 0.88 (0.88–0.88) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 1.28 (1.22–1.35) | 1.29 (1.24–1.36) | 1.01 (1.01–1.01) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.24 (1.17–1.31) | 1.10 (1.03–1.17) | 0.89 (0.88–0.90) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.16 (1.15–1.16) | 1.14 (1.14–1.15) | 0.99 (0.99–0.99) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 1.13 (1.13–1.13) | 1.04 (1.04–1.04) | 0.92 (0.92–0.93) |
| Laplace LogPDF at 4,096, 8 bytes off | 1.32 (1.31–1.34) | 1.09 (1.09–1.11) | 0.83 (0.83–0.84) |
| Laplace LogPDF at 4,096, 16 bytes off | 1.30 (1.28–1.31) | 1.07 (1.06–1.08) | 0.83 (0.82–0.83) |
| Laplace LogPDF at 16,384, 8 bytes off | 1.31 (1.24–1.40) | 1.11 (1.05–1.21) | 0.85 (0.84–0.86) |
| Laplace LogPDF at 16,384, 16 bytes off | 1.29 (1.20–1.36) | 1.09 (1.00–1.16) | 0.84 (0.84–0.85) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.17 (1.17–1.18) | 1.06 (1.06–1.06) | 0.90 (0.90–0.90) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.15 (1.15–1.16) | 1.03 (1.03–1.04) | 0.89 (0.89–0.90) |
| LogNormal LogPDF at 4,096, 8 bytes off | 1.07 (1.07–1.07) | 1.03 (1.03–1.03) | 0.96 (0.96–0.96) |
| LogNormal LogPDF at 4,096, 16 bytes off | 1.05 (1.05–1.05) | 1.02 (1.02–1.02) | 0.97 (0.97–0.97) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.07 (1.07–1.07) | 1.03 (1.03–1.03) | 0.96 (0.96–0.96) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.05 (1.05–1.05) | 1.02 (1.02–1.02) | 0.97 (0.97–0.97) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.07 (1.07–1.07) | 1.02 (1.02–1.03) | 0.96 (0.96–0.96) |
| LogNormal LogPDF at 102,400, 16 bytes off | 1.05 (1.05–1.05) | 1.02 (1.01–1.02) | 0.97 (0.97–0.97) |
| Logistic LogPDF at 4,096, 8 bytes off | 1.08 (1.08–1.08) | 1.01 (1.00–1.01) | 0.93 (0.93–0.93) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.06 (1.06–1.07) | 1.00 (1.00–1.01) | 0.95 (0.94–0.95) |
| Logistic LogPDF at 16,384, 8 bytes off | 1.08 (1.08–1.08) | 1.00 (1.00–1.00) | 0.93 (0.93–0.93) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.06 (1.06–1.06) | 1.00 (1.00–1.00) | 0.95 (0.94–0.95) |
| Logistic LogPDF at 102,400, 8 bytes off | 1.08 (1.08–1.08) | 1.00 (1.00–1.00) | 0.93 (0.93–0.93) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.06 (1.06–1.06) | 1.00 (1.00–1.00) | 0.94 (0.94–0.95) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.07 (1.07–1.07) | 1.02 (1.02–1.02) | 0.95 (0.95–0.95) |
| StudentT LogPDF at 4,096, 16 bytes off | 1.05 (1.05–1.06) | 1.01 (1.01–1.01) | 0.96 (0.96–0.96) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.07 (1.06–1.08) | 1.01 (1.01–1.03) | 0.95 (0.95–0.95) |
| StudentT LogPDF at 16,384, 16 bytes off | 1.06 (1.05–1.06) | 1.01 (1.00–1.02) | 0.95 (0.95–0.96) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.06 (1.06–1.06) | 1.01 (1.01–1.02) | 0.96 (0.95–0.96) |
| StudentT LogPDF at 102,400, 16 bytes off | 1.05 (1.05–1.05) | 1.01 (1.01–1.01) | 0.96 (0.96–0.96) |
| Uniform CDF at 4,096, 8 bytes off | 1.06 (1.06–1.07) | 1.01 (1.01–1.01) | 0.95 (0.95–0.95) |
| Uniform CDF at 4,096, 16 bytes off | 1.06 (1.05–1.06) | 1.00 (1.00–1.01) | 0.95 (0.95–0.95) |
| Uniform CDF at 16,384, 8 bytes off | 1.06 (1.06–1.06) | 1.01 (1.01–1.01) | 0.95 (0.95–0.95) |
| Uniform CDF at 16,384, 16 bytes off | 1.06 (1.06–1.06) | 1.00 (1.00–1.00) | 0.95 (0.95–0.95) |
| Uniform CDF at 102,400, 8 bytes off | 1.06 (1.06–1.06) | 1.01 (1.01–1.01) | 0.95 (0.95–0.95) |
| Uniform CDF at 102,400, 16 bytes off | 1.06 (1.06–1.06) | 1.00 (1.00–1.00) | 0.95 (0.95–0.95) |
| Uniform PDF at 4,096, 8 bytes off | 1.27 (1.27–1.29) | 1.11 (1.10–1.11) | 0.87 (0.86–0.87) |
| Uniform PDF at 4,096, 16 bytes off | 1.24 (1.23–1.24) | 1.03 (1.02–1.03) | 0.83 (0.83–0.83) |
| Uniform PDF at 16,384, 8 bytes off | 1.26 (1.22–1.34) | 1.11 (1.07–1.20) | 0.88 (0.88–0.90) |
| Uniform PDF at 16,384, 16 bytes off | 1.23 (1.17–1.30) | 1.04 (0.98–1.11) | 0.85 (0.84–0.86) |
| Uniform PDF at 102,400, 8 bytes off | 1.14 (1.14–1.14) | 1.06 (1.06–1.06) | 0.93 (0.93–0.93) |
| Uniform PDF at 102,400, 16 bytes off | 1.12 (1.12–1.12) | 1.02 (1.02–1.02) | 0.91 (0.91–0.91) |

Over 1.10 when off: 36 of 72 (50.0%). Brought to it or below by the head: Exponential LogPDF at 4,096, 16 bytes off, Exponential LogPDF at 16,384, 16 bytes off, Exponential LogPDF at 102,400, 16 bytes off, Exponential PDF at 4,096, 8 bytes off, Exponential PDF at 16,384, 8 bytes off, Exponential PDF at 102,400, 8 bytes off, Gaussian LogPDF at 4,096, 8 bytes off, Gaussian LogPDF at 4,096, 16 bytes off, Gaussian LogPDF at 16,384, 16 bytes off, Gaussian LogPDF at 102,400, 8 bytes off, Gaussian LogPDF at 102,400, 16 bytes off, Gaussian PDF at 4,096, 8 bytes off, Gaussian PDF at 16,384, 8 bytes off, Gaussian PDF at 102,400, 8 bytes off, HalfNormal LogPDF at 4,096, 16 bytes off, HalfNormal LogPDF at 16,384, 16 bytes off, HalfNormal LogPDF at 102,400, 16 bytes off, Laplace LogPDF at 4,096, 8 bytes off, Laplace LogPDF at 4,096, 16 bytes off, Laplace LogPDF at 16,384, 16 bytes off, Laplace LogPDF at 102,400, 8 bytes off, Laplace LogPDF at 102,400, 16 bytes off, Uniform PDF at 4,096, 16 bytes off, Uniform PDF at 16,384, 16 bytes off, Uniform PDF at 102,400, 8 bytes off, Uniform PDF at 102,400, 16 bytes off. Slower by over 3% with it: none.

**The short first block meets its limits.** Build it.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 1,024 | 0.357 | 0.355 | 1.00 (0.99–1.00) |
| Exponential LogPDF at 4,096 | 0.443 | 0.443 | 1.00 (1.00–1.00) |
| Exponential LogPDF at 32,768 | 0.610 | 0.610 | 1.00 (0.99–1.02) |
| Exponential LogPDF at 102,400 | 0.618 | 0.618 | 1.00 (1.00–1.00) |
| Exponential LogPDF at 512,000 | 0.757 | 0.754 | 1.00 (0.96–1.05) |
| Gaussian CDF at 1,024 | 14.705 | 14.768 | 1.00 (0.99–1.02) |
| Gaussian CDF at 4,096 | 15.668 | 15.564 | 0.99 (0.98–1.01) |
| Gaussian CDF at 32,768 | 16.821 | 16.644 | 0.99 (0.98–0.99) |
| Gaussian CDF at 102,400 | 16.905 | 16.619 | 0.98 (0.97–0.99) |
| Gaussian CDF at 512,000 | 17.284 | 16.890 | 0.98 (0.97–0.98) |
| Gaussian LogPDF at 1,024 | 0.657 | 0.248 | 0.38 (0.37–0.38) |
| Gaussian LogPDF at 4,096 | 1.059 | 0.358 | 0.34 (0.33–0.34) |
| Gaussian LogPDF at 32,768 | 1.467 | 0.516 | 0.35 (0.34–0.36) |
| Gaussian LogPDF at 102,400 | 1.664 | 0.521 | 0.31 (0.31–0.31) |
| Gaussian LogPDF at 512,000 | 1.924 | 0.701 | 0.37 (0.36–0.37) |
| Gaussian PDF at 1,024 | 4.613 | 4.342 | 0.94 (0.94–0.95) |
| Gaussian PDF at 4,096 | 4.997 | 4.512 | 0.90 (0.89–0.90) |
| Gaussian PDF at 32,768 | 5.371 | 4.743 | 0.89 (0.87–0.89) |
| Gaussian PDF at 102,400 | 5.585 | 4.820 | 0.86 (0.86–0.87) |
| Gaussian PDF at 512,000 | 5.837 | 5.007 | 0.86 (0.86–0.86) |
| HalfNormal PDF at 1,024 | 4.666 | 4.678 | 1.00 (1.00–1.00) |
| HalfNormal PDF at 4,096 | 4.866 | 4.869 | 1.00 (1.00–1.01) |
| HalfNormal PDF at 32,768 | 5.169 | 5.168 | 1.00 (1.00–1.00) |
| HalfNormal PDF at 102,400 | 5.191 | 5.191 | 1.00 (1.00–1.00) |
| HalfNormal PDF at 512,000 | 5.473 | 5.473 | 1.00 (0.99–1.01) |
| Laplace LogPDF at 1,024 | 0.248 | 0.248 | 1.00 (1.00–1.00) |
| Laplace LogPDF at 4,096 | 0.356 | 0.357 | 1.00 (1.00–1.00) |
| Laplace LogPDF at 32,768 | 0.516 | 0.516 | 1.00 (0.99–1.02) |
| Laplace LogPDF at 102,400 | 0.520 | 0.520 | 1.00 (1.00–1.00) |
| Laplace LogPDF at 512,000 | 0.710 | 0.703 | 0.99 (0.91–1.01) |
| LogNormal LogPDF at 1,024 | 5.974 | 5.970 | 1.00 (0.99–1.00) |
| LogNormal LogPDF at 4,096 | 6.018 | 6.009 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 32,768 | 6.017 | 6.016 | 1.00 (1.00–1.01) |
| LogNormal LogPDF at 102,400 | 6.014 | 6.011 | 1.00 (1.00–1.01) |
| LogNormal LogPDF at 512,000 | 6.040 | 6.042 | 1.00 (1.00–1.00) |
| Pareto LogPDF at 1,024 | 5.844 | 5.840 | 1.00 (0.99–1.00) |
| Pareto LogPDF at 4,096 | 5.984 | 5.973 | 1.00 (0.99–1.00) |
| Pareto LogPDF at 32,768 | 6.099 | 6.102 | 1.00 (1.00–1.00) |
| Pareto LogPDF at 102,400 | 6.104 | 6.098 | 1.00 (0.99–1.01) |
| Pareto LogPDF at 512,000 | 6.294 | 6.276 | 1.00 (1.00–1.00) |
| StudentT LogPDF at 1,024 | 7.794 | 7.504 | 0.96 (0.96–0.97) |
| StudentT LogPDF at 4,096 | 8.108 | 7.724 | 0.95 (0.95–0.95) |
| StudentT LogPDF at 32,768 | 8.626 | 8.019 | 0.93 (0.93–0.93) |
| StudentT LogPDF at 102,400 | 8.880 | 8.042 | 0.91 (0.90–0.91) |
| StudentT LogPDF at 512,000 | 9.336 | 8.464 | 0.91 (0.90–0.91) |
| Uniform CDF at 1,024 | 2.036 | 2.037 | 1.00 (1.00–1.00) |
| Uniform CDF at 4,096 | 2.027 | 2.027 | 1.00 (1.00–1.00) |
| Uniform CDF at 32,768 | 2.025 | 2.025 | 1.00 (1.00–1.00) |
| Uniform CDF at 102,400 | 2.024 | 2.024 | 1.00 (1.00–1.00) |
| Uniform CDF at 512,000 | 2.042 | 2.042 | 1.00 (1.00–1.00) |
| Exponential LogPDF at 16,384 | 0.486 | 0.477 | 0.98 (0.92–1.04) |
| Exponential PDF at 16,384 | 4.934 | 4.895 | 0.99 (0.99–1.01) |
| Gaussian CDF at 16,384 | 16.494 | 16.318 | 0.99 (0.99–1.00) |
| Gaussian LogPDF at 16,384 | 1.256 | 0.386 | 0.31 (0.30–0.33) |
| Gaussian PDF at 16,384 | 5.179 | 4.618 | 0.89 (0.88–0.90) |
| HalfNormal LogPDF at 16,384 | 0.499 | 0.488 | 0.98 (0.93–1.03) |
| Laplace LogPDF at 16,384 | 0.391 | 0.384 | 0.98 (0.92–1.06) |
| LogNormal LogPDF at 16,384 | 6.010 | 6.007 | 1.00 (1.00–1.00) |
| Logistic LogPDF at 16,384 | 10.588 | 10.292 | 0.97 (0.97–0.97) |
| StudentT LogPDF at 16,384 | 8.439 | 7.788 | 0.92 (0.92–0.94) |
| Uniform CDF at 16,384 | 2.025 | 2.025 | 1.00 (1.00–1.00) |
| Uniform PDF at 16,384 | 0.474 | 0.469 | 0.99 (0.93–1.04) |

**Loses more than 10%: none.**

## F1: each of 32 page spacings

Slow: over 1.15 times the median spacing of its pass. *Steady* spacings are slow in most passes, *stray* ones in fewer.

| Library | Row | bytes past | worst | steady | stray |
|---|---|---|---|---|---|
| old | Gaussian LogPDF at 1,024 | 32 | 1.00 | 0 | 0 |
| old | Gaussian LogPDF at 1,024 | 64 | 1.00 | 0 | 0 |
| old | Gaussian LogPDF at 1,024 | 96 | 1.00 | 0 | 0 |
| old | Gaussian LogPDF at 1,024 | 128 | 1.00 | 0 | 0 |
| old | Gaussian LogPDF at 1,024 | 2112 | 1.00 | 0 | 0 |
| old | Gaussian LogPDF at 16,384 | 32 | 1.04 | 0 | 0 |
| old | Gaussian LogPDF at 16,384 | 64 | 1.02 | 0 | 0 |
| old | Gaussian LogPDF at 16,384 | 96 | 1.02 | 0 | 0 |
| old | Gaussian LogPDF at 16,384 | 128 | 1.02 | 0 | 0 |
| old | Gaussian LogPDF at 16,384 | 2112 | 1.02 | 0 | 0 |
| old | Laplace LogPDF at 1,024 | 32 | 1.00 | 0 | 1 |
| old | Laplace LogPDF at 1,024 | 64 | 1.00 | 0 | 1 |
| old | Laplace LogPDF at 1,024 | 96 | 1.00 | 0 | 1 |
| old | Laplace LogPDF at 1,024 | 128 | 1.01 | 0 | 1 |
| old | Laplace LogPDF at 1,024 | 2112 | 1.00 | 0 | 0 |
| old | Laplace LogPDF at 16,384 | 32 | 1.15 | 0 | 2 |
| old | Laplace LogPDF at 16,384 | 64 | 1.07 | 0 | 1 |
| old | Laplace LogPDF at 16,384 | 96 | 1.04 | 0 | 0 |
| old | Laplace LogPDF at 16,384 | 128 | 1.03 | 0 | 0 |
| old | Laplace LogPDF at 16,384 | 2112 | 1.02 | 0 | 0 |
| old | Uniform CDF at 1,024 | 32 | 1.00 | 0 | 1 |
| old | Uniform CDF at 1,024 | 64 | 1.00 | 0 | 0 |
| old | Uniform CDF at 1,024 | 96 | 1.00 | 0 | 0 |
| old | Uniform CDF at 1,024 | 128 | 1.00 | 0 | 0 |
| old | Uniform CDF at 1,024 | 2112 | 1.00 | 0 | 0 |
| old | Uniform CDF at 16,384 | 32 | 1.03 | 0 | 0 |
| old | Uniform CDF at 16,384 | 64 | 1.00 | 0 | 0 |
| old | Uniform CDF at 16,384 | 96 | 1.00 | 0 | 0 |
| old | Uniform CDF at 16,384 | 128 | 1.00 | 0 | 0 |
| old | Uniform CDF at 16,384 | 2112 | 1.00 | 0 | 0 |
| new | Gaussian LogPDF at 1,024 | 32 | 1.00 | 0 | 2 |
| new | Gaussian LogPDF at 1,024 | 64 | 1.00 | 0 | 2 |
| new | Gaussian LogPDF at 1,024 | 96 | 1.00 | 0 | 2 |
| new | Gaussian LogPDF at 1,024 | 128 | 1.00 | 0 | 2 |
| new | Gaussian LogPDF at 1,024 | 2112 | 1.00 | 0 | 0 |
| new | Gaussian LogPDF at 16,384 | 32 | 1.17 | 0 | 10 |
| new | Gaussian LogPDF at 16,384 | 64 | 1.08 | 0 | 0 |
| new | Gaussian LogPDF at 16,384 | 96 | 1.05 | 0 | 0 |
| new | Gaussian LogPDF at 16,384 | 128 | 1.03 | 0 | 0 |
| new | Gaussian LogPDF at 16,384 | 2112 | 1.01 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 32 | 1.00 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 64 | 1.00 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 96 | 1.00 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 128 | 1.00 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 2112 | 1.00 | 0 | 0 |
| new | Laplace LogPDF at 16,384 | 32 | 1.13 | 0 | 1 |
| new | Laplace LogPDF at 16,384 | 64 | 1.05 | 0 | 0 |
| new | Laplace LogPDF at 16,384 | 96 | 1.04 | 0 | 0 |
| new | Laplace LogPDF at 16,384 | 128 | 1.03 | 0 | 0 |
| new | Laplace LogPDF at 16,384 | 2112 | 1.02 | 0 | 0 |
| new | Uniform CDF at 1,024 | 32 | 1.00 | 0 | 1 |
| new | Uniform CDF at 1,024 | 64 | 1.00 | 0 | 0 |
| new | Uniform CDF at 1,024 | 96 | 1.00 | 0 | 0 |
| new | Uniform CDF at 1,024 | 128 | 1.00 | 0 | 0 |
| new | Uniform CDF at 1,024 | 2112 | 1.00 | 0 | 0 |
| new | Uniform CDF at 16,384 | 32 | 1.04 | 0 | 0 |
| new | Uniform CDF at 16,384 | 64 | 1.00 | 0 | 0 |
| new | Uniform CDF at 16,384 | 96 | 1.00 | 0 | 0 |
| new | Uniform CDF at 16,384 | 128 | 1.00 | 0 | 0 |
| new | Uniform CDF at 16,384 | 2112 | 1.00 | 0 | 0 |

The library does not work around F1 (decided 2026-12-28), so this is for the record.

## Slow cells

Slow: over 1.5 times the median. First a bare loop without a break, in blocks of about 1 ms; a spell is a run of slow blocks.

| Pass | blocks | spells | slow, ms | longest, ms |
|---|---|---|---|---|
| 1 | 46894 | 61 | 443 | 76 |
| 2 | 46951 | 74 | 301 | 12 |
| 3 | 47022 | 30 | 203 | 76 |
| 4 | 46761 | 77 | 436 | 74 |
| 5 | 46876 | 76 | 294 | 11 |

| Cell | buffers | cells | slow | slow throughout |
|---|---|---|---|---|
| 120 ms | fixed | 1169 | 0 | 0 |
| 120 ms | fresh | 1181 | 0 | 0 |
| 250 ms | fixed | 530 | 0 | 0 |
| 250 ms | fresh | 502 | 0 | 0 |
| 400 ms | fixed | 320 | 0 | 0 |
| 400 ms | fresh | 324 | 0 | 0 |

**The longest spell is 76 ms.** None filled a 0.25 s cell. A cell *slow throughout* is one the retake rule misses.

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 5 | 2 of 180 (1.1%) |
| align-old | 180 | 5 | 0 of 180 (0.0%) |
| blocking-new | 140 | 5 | 0 of 140 (0.0%) |
| blocking-old | 140 | 5 | 3 of 140 (2.1%) |
| spacings-new (half a page off) | 192 | 5 | 0 of 192 (0.0%) |
| spacings-old (half a page off) | 192 | 5 | 0 of 192 (0.0%) |
