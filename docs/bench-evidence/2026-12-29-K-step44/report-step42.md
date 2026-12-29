# Step 4.4 check, K (AVX2)

Old 1b5d45f8, new 3ed57937; 3 passes, 2026-12-29 10:05 to 2026-12-29 10:46. Blocks and the short first block are decided on K and I.

## F2: blocks of 1,024 against one call

Above 1, blocks are faster. The last column removes the cost of a public call per block, which the library's own loop would not pay (an estimate from the two block sizes).

| Row | whole, ns | gain | gain without the calls |
|---|---|---|---|
| Exponential LogPDF at 102,400 | 0.385 | 0.89 (0.88–0.89) | 0.99 (0.97–1.00) |
| Exponential LogPDF at 512,000 | 0.504 | 0.91 (0.91–0.92) | 0.99 (0.99–1.00) |
| Gaussian CDF at 102,400 | 13.230 | 0.99 (0.99–0.99) | 1.00 (1.00–1.00) |
| Gaussian CDF at 512,000 | 13.648 | 1.00 (0.99–1.01) | 1.01 (0.98–1.03) |
| Gaussian LogPDF at 102,400 | 0.343 | 0.91 (0.89–0.92) | 1.03 (1.02–1.05) |
| Gaussian LogPDF at 512,000 | 0.474 | 0.91 (0.91–0.95) | 0.99 (0.95–1.03) |
| Gaussian PDF at 102,400 | 2.704 | 1.03 (1.02–1.04) | 1.06 (1.06–1.07) |
| Gaussian PDF at 512,000 | 2.827 | 1.02 (1.02–1.03) | 1.05 (1.04–1.06) |
| HalfNormal PDF at 102,400 | 2.944 | 1.02 (1.01–1.02) | 1.05 (1.04–1.05) |
| HalfNormal PDF at 512,000 | 3.218 | 1.07 (1.05–1.07) | 1.10 (1.08–1.10) |
| Laplace LogPDF at 102,400 | 0.342 | 0.90 (0.90–0.90) | 0.99 (0.99–1.00) |
| Laplace LogPDF at 512,000 | 0.466 | 0.92 (0.91–0.94) | 0.99 (0.99–1.02) |
| LogNormal LogPDF at 102,400 | 3.476 | 1.00 (1.00–1.00) | 1.02 (1.02–1.02) |
| LogNormal LogPDF at 512,000 | 3.528 | 1.00 (0.99–1.00) | 1.02 (1.00–1.02) |
| Pareto LogPDF at 102,400 | 3.436 | 1.01 (1.01–1.01) | 1.03 (1.03–1.03) |
| Pareto LogPDF at 512,000 | 3.655 | 1.06 (1.05–1.09) | 1.08 (1.08–1.12) |
| StudentT LogPDF at 102,400 | 4.736 | 1.01 (1.01–1.01) | 1.03 (1.03–1.03) |
| StudentT LogPDF at 512,000 | 5.161 | 1.07 (1.06–1.07) | 1.08 (1.08–1.10) |
| Uniform CDF at 102,400 | 0.576 | 0.92 (0.92–0.92) | 1.00 (1.00–1.00) |
| Uniform CDF at 512,000 | 0.633 | 0.93 (0.93–0.94) | 1.01 (1.01–1.01) |

**No row gains over 1.10.** Blocks are not needed here.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 1.02 (1.01–1.02) | 1.17 (1.17–1.18) | 1.16 (1.15–1.16) |
| Exponential LogPDF at 4,096, 16 bytes off | 1.02 (1.01–1.02) | 1.19 (1.19–1.20) | 1.18 (1.17–1.18) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.02 (1.00–1.03) | 1.15 (1.13–1.16) | 1.13 (1.13–1.13) |
| Exponential LogPDF at 16,384, 16 bytes off | 1.03 (1.02–1.04) | 1.16 (1.16–1.17) | 1.13 (1.12–1.14) |
| Exponential LogPDF at 102,400, 8 bytes off | 1.00 (0.99–1.01) | 1.08 (1.08–1.10) | 1.09 (1.08–1.09) |
| Exponential LogPDF at 102,400, 16 bytes off | 0.99 (0.99–1.03) | 1.09 (1.09–1.10) | 1.10 (1.07–1.10) |
| Exponential PDF at 4,096, 8 bytes off | 1.04 (1.04–1.04) | 1.04 (1.04–1.04) | 1.00 (1.00–1.00) |
| Exponential PDF at 4,096, 16 bytes off | 1.04 (1.04–1.04) | 1.04 (1.04–1.04) | 1.00 (1.00–1.00) |
| Exponential PDF at 16,384, 8 bytes off | 1.04 (1.04–1.04) | 1.03 (1.03–1.04) | 0.99 (0.99–0.99) |
| Exponential PDF at 16,384, 16 bytes off | 1.05 (1.04–1.05) | 1.03 (1.02–1.04) | 0.99 (0.98–0.99) |
| Exponential PDF at 102,400, 8 bytes off | 1.04 (1.01–1.04) | 1.02 (1.00–1.02) | 0.98 (0.96–1.01) |
| Exponential PDF at 102,400, 16 bytes off | 1.04 (1.03–1.04) | 1.02 (1.02–1.02) | 0.98 (0.98–0.98) |
| Gaussian CDF at 4,096, 8 bytes off | 1.01 (1.00–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.01) |
| Gaussian CDF at 4,096, 16 bytes off | 1.00 (1.00–1.00) | 1.01 (1.01–1.01) | 1.01 (1.00–1.01) |
| Gaussian CDF at 16,384, 8 bytes off | 1.00 (1.00–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.01) |
| Gaussian CDF at 16,384, 16 bytes off | 1.00 (1.00–1.16) | 1.01 (1.01–1.01) | 1.01 (0.87–1.01) |
| Gaussian CDF at 102,400, 8 bytes off | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian CDF at 102,400, 16 bytes off | 1.00 (1.00–1.01) | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) |
| Gaussian LogPDF at 4,096, 8 bytes off | 1.02 (1.02–1.03) | 1.14 (1.14–1.15) | 1.11 (1.10–1.13) |
| Gaussian LogPDF at 4,096, 16 bytes off | 1.03 (1.02–1.03) | 1.14 (1.11–1.14) | 1.12 (1.08–1.12) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.01 (1.00–1.02) | 1.09 (1.07–1.10) | 1.07 (1.07–1.08) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.04 (1.01–1.08) | 1.12 (1.10–1.14) | 1.08 (1.06–1.08) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.03 (1.01–1.05) | 1.05 (1.03–1.06) | 1.02 (1.01–1.02) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.03 (1.01–1.03) | 1.05 (1.03–1.05) | 1.02 (1.02–1.02) |
| Gaussian PDF at 4,096, 8 bytes off | 1.06 (1.06–1.06) | 1.03 (1.03–1.03) | 0.97 (0.97–0.97) |
| Gaussian PDF at 4,096, 16 bytes off | 1.06 (1.06–1.06) | 1.03 (1.02–1.03) | 0.97 (0.97–0.97) |
| Gaussian PDF at 16,384, 8 bytes off | 1.05 (1.03–1.06) | 1.01 (1.01–1.02) | 0.96 (0.96–0.99) |
| Gaussian PDF at 16,384, 16 bytes off | 1.05 (1.03–1.06) | 1.02 (1.01–1.02) | 0.96 (0.96–0.99) |
| Gaussian PDF at 102,400, 8 bytes off | 1.04 (1.04–1.04) | 1.01 (1.00–1.01) | 0.97 (0.96–0.97) |
| Gaussian PDF at 102,400, 16 bytes off | 1.04 (1.03–1.52) | 1.01 (1.00–1.01) | 0.97 (0.66–0.97) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.03 (1.02–1.03) | 1.19 (1.19–1.19) | 1.16 (1.15–1.17) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.02 (1.02–1.05) | 1.19 (1.19–1.19) | 1.17 (1.14–1.17) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 1.01 (0.99–1.01) | 1.16 (1.14–1.16) | 1.14 (1.14–1.15) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.01 (1.01–1.04) | 1.17 (1.16–1.17) | 1.15 (1.13–1.16) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.01 (1.00–2.37) | 1.12 (1.09–1.12) | 1.10 (0.47–1.11) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 1.01 (0.99–1.01) | 1.11 (1.10–1.12) | 1.10 (1.10–1.11) |
| Laplace LogPDF at 4,096, 8 bytes off | 1.02 (1.01–1.03) | 1.12 (1.08–1.13) | 1.09 (1.06–1.11) |
| Laplace LogPDF at 4,096, 16 bytes off | 1.03 (1.01–3.73) | 1.12 (1.11–1.13) | 1.09 (0.30–1.10) |
| Laplace LogPDF at 16,384, 8 bytes off | 1.02 (1.02–1.03) | 1.07 (1.05–1.08) | 1.05 (1.04–1.05) |
| Laplace LogPDF at 16,384, 16 bytes off | 1.04 (1.01–1.09) | 1.10 (1.07–1.13) | 1.06 (1.04–1.06) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.03 (1.01–1.04) | 1.04 (1.02–1.05) | 1.01 (0.99–1.04) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.03 (1.01–1.04) | 1.03 (1.02–1.05) | 1.00 (0.99–1.03) |
| LogNormal LogPDF at 4,096, 8 bytes off | 1.01 (1.01–1.33) | 1.03 (1.03–1.03) | 1.02 (0.77–1.02) |
| LogNormal LogPDF at 4,096, 16 bytes off | 1.01 (1.01–1.27) | 1.03 (1.03–1.03) | 1.02 (0.81–1.02) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.01 (1.01–1.01) | 1.03 (1.02–1.03) | 1.02 (1.02–1.02) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.01 (1.01–1.01) | 1.02 (1.02–1.03) | 1.02 (1.02–1.02) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.01 (1.01–1.01) | 1.02 (1.02–1.02) | 1.02 (1.01–1.02) |
| LogNormal LogPDF at 102,400, 16 bytes off | 1.01 (1.01–1.01) | 1.02 (1.02–1.02) | 1.01 (1.01–1.01) |
| Logistic LogPDF at 4,096, 8 bytes off | 1.02 (1.01–1.02) | 1.01 (1.01–1.01) | 0.99 (0.99–0.99) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.02 (1.02–1.03) | 1.01 (1.01–1.01) | 0.99 (0.98–0.99) |
| Logistic LogPDF at 16,384, 8 bytes off | 1.02 (1.02–1.35) | 1.00 (1.00–1.00) | 0.98 (0.74–0.98) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.02 (1.02–1.02) | 1.00 (1.00–1.00) | 0.98 (0.98–0.98) |
| Logistic LogPDF at 102,400, 8 bytes off | 1.02 (1.02–1.02) | 1.00 (1.00–1.00) | 0.98 (0.98–0.98) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.02 (1.02–1.02) | 1.00 (1.00–1.00) | 0.98 (0.98–0.98) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) | 1.00 (1.00–1.00) |
| StudentT LogPDF at 4,096, 16 bytes off | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) | 1.00 (1.00–1.00) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) | 0.99 (0.99–0.99) |
| StudentT LogPDF at 16,384, 16 bytes off | 1.02 (1.02–1.03) | 1.02 (1.01–1.02) | 0.99 (0.99–0.99) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.02 (1.02–1.02) | 1.01 (1.00–1.01) | 0.99 (0.99–0.99) |
| StudentT LogPDF at 102,400, 16 bytes off | 1.02 (1.02–1.02) | 1.01 (1.01–1.01) | 0.98 (0.98–0.99) |
| Uniform CDF at 4,096, 8 bytes off | 1.00 (1.00–1.00) | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) |
| Uniform CDF at 4,096, 16 bytes off | 1.00 (1.00–1.00) | 1.02 (1.02–1.10) | 1.02 (1.02–1.10) |
| Uniform CDF at 16,384, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (1.00–1.01) | 1.01 (1.01–1.01) |
| Uniform CDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.01 (1.00–1.01) | 1.01 (1.01–1.01) |
| Uniform CDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Uniform CDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Uniform PDF at 4,096, 8 bytes off | 1.01 (1.00–1.01) | 1.21 (1.21–1.21) | 1.20 (1.20–1.21) |
| Uniform PDF at 4,096, 16 bytes off | 1.01 (1.01–1.01) | 1.21 (1.21–1.21) | 1.20 (1.20–1.20) |
| Uniform PDF at 16,384, 8 bytes off | 1.01 (1.00–1.01) | 1.19 (1.17–1.19) | 1.18 (1.17–1.18) |
| Uniform PDF at 16,384, 16 bytes off | 1.02 (1.01–1.03) | 1.20 (1.20–1.20) | 1.18 (1.17–1.19) |
| Uniform PDF at 102,400, 8 bytes off | 1.01 (0.99–1.01) | 1.14 (1.12–1.14) | 1.13 (1.12–1.13) |
| Uniform PDF at 102,400, 16 bytes off | 1.01 (0.99–1.01) | 1.13 (1.12–1.14) | 1.13 (1.11–1.13) |

Over 1.10 when off: 0 of 72 (0.0%). Brought to it or below by the head: none. Slower by over 3% with it: Exponential LogPDF at 4,096, 8 bytes off, Exponential LogPDF at 4,096, 16 bytes off, Exponential LogPDF at 16,384, 8 bytes off, Exponential LogPDF at 16,384, 16 bytes off, Exponential LogPDF at 102,400, 8 bytes off, Exponential LogPDF at 102,400, 16 bytes off, Gaussian LogPDF at 4,096, 8 bytes off, Gaussian LogPDF at 4,096, 16 bytes off, Gaussian LogPDF at 16,384, 8 bytes off, Gaussian LogPDF at 16,384, 16 bytes off, HalfNormal LogPDF at 4,096, 8 bytes off, HalfNormal LogPDF at 4,096, 16 bytes off, HalfNormal LogPDF at 16,384, 8 bytes off, HalfNormal LogPDF at 16,384, 16 bytes off, HalfNormal LogPDF at 102,400, 8 bytes off, HalfNormal LogPDF at 102,400, 16 bytes off, Laplace LogPDF at 4,096, 8 bytes off, Laplace LogPDF at 4,096, 16 bytes off, Laplace LogPDF at 16,384, 8 bytes off, Laplace LogPDF at 16,384, 16 bytes off, Uniform PDF at 4,096, 8 bytes off, Uniform PDF at 4,096, 16 bytes off, Uniform PDF at 16,384, 8 bytes off, Uniform PDF at 16,384, 16 bytes off, Uniform PDF at 102,400, 8 bytes off, Uniform PDF at 102,400, 16 bytes off.

**The short first block does not meet its limits**: no reason to build it here.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 1,024 | 0.577 | 0.342 | 0.59 (0.59–0.59) |
| Exponential LogPDF at 4,096 | 0.657 | 0.325 | 0.49 (0.49–0.50) |
| Exponential LogPDF at 32,768 | 0.868 | 0.387 | 0.44 (0.44–0.45) |
| Exponential LogPDF at 102,400 | 0.909 | 0.385 | 0.42 (0.42–0.42) |
| Exponential LogPDF at 512,000 | 1.226 | 0.504 | 0.40 (0.40–0.43) |
| Gaussian CDF at 1,024 | 12.095 | 12.134 | 1.01 (0.99–1.01) |
| Gaussian CDF at 4,096 | 12.612 | 12.628 | 1.01 (0.97–1.01) |
| Gaussian CDF at 32,768 | 13.326 | 13.236 | 0.99 (0.99–0.99) |
| Gaussian CDF at 102,400 | 13.525 | 13.230 | 0.98 (0.98–0.98) |
| Gaussian CDF at 512,000 | 13.811 | 13.648 | 0.99 (0.98–1.00) |
| Gaussian LogPDF at 1,024 | 0.417 | 0.269 | 0.64 (0.64–0.64) |
| Gaussian LogPDF at 4,096 | 0.521 | 0.239 | 0.46 (0.46–0.46) |
| Gaussian LogPDF at 32,768 | 0.785 | 0.338 | 0.43 (0.43–0.43) |
| Gaussian LogPDF at 102,400 | 0.973 | 0.343 | 0.35 (0.34–0.35) |
| Gaussian LogPDF at 512,000 | 1.112 | 0.474 | 0.43 (0.42–0.43) |
| Gaussian PDF at 1,024 | 2.558 | 2.496 | 0.98 (0.97–0.98) |
| Gaussian PDF at 4,096 | 2.659 | 2.462 | 0.93 (0.92–0.93) |
| Gaussian PDF at 32,768 | 2.905 | 2.632 | 0.91 (0.90–0.91) |
| Gaussian PDF at 102,400 | 3.123 | 2.704 | 0.87 (0.87–0.87) |
| Gaussian PDF at 512,000 | 3.263 | 2.827 | 0.87 (0.86–0.87) |
| HalfNormal PDF at 1,024 | 2.833 | 2.786 | 0.98 (0.98–0.99) |
| HalfNormal PDF at 4,096 | 2.881 | 2.797 | 0.97 (0.97–0.97) |
| HalfNormal PDF at 32,768 | 3.125 | 2.930 | 0.94 (0.94–0.94) |
| HalfNormal PDF at 102,400 | 3.259 | 2.944 | 0.90 (0.90–0.91) |
| HalfNormal PDF at 512,000 | 3.575 | 3.218 | 0.89 (0.88–0.91) |
| Laplace LogPDF at 1,024 | 1.207 | 0.268 | 0.22 (0.22–0.22) |
| Laplace LogPDF at 4,096 | 1.276 | 0.236 | 0.18 (0.18–0.18) |
| Laplace LogPDF at 32,768 | 1.531 | 0.337 | 0.22 (0.21–0.24) |
| Laplace LogPDF at 102,400 | 1.727 | 0.342 | 0.20 (0.20–0.20) |
| Laplace LogPDF at 512,000 | 2.056 | 0.466 | 0.23 (0.22–0.24) |
| LogNormal LogPDF at 1,024 | 3.970 | 3.459 | 0.87 (0.87–0.87) |
| LogNormal LogPDF at 4,096 | 4.049 | 3.468 | 0.86 (0.86–0.86) |
| LogNormal LogPDF at 32,768 | 4.113 | 3.476 | 0.85 (0.84–0.85) |
| LogNormal LogPDF at 102,400 | 4.100 | 3.476 | 0.85 (0.85–0.85) |
| LogNormal LogPDF at 512,000 | 4.209 | 3.528 | 0.84 (0.83–0.84) |
| Pareto LogPDF at 1,024 | 3.618 | 3.390 | 0.94 (0.94–0.94) |
| Pareto LogPDF at 4,096 | 3.602 | 3.374 | 0.94 (0.94–0.94) |
| Pareto LogPDF at 32,768 | 3.735 | 3.438 | 0.92 (0.92–0.92) |
| Pareto LogPDF at 102,400 | 3.839 | 3.436 | 0.89 (0.89–0.90) |
| Pareto LogPDF at 512,000 | 4.083 | 3.655 | 0.89 (0.89–0.93) |
| StudentT LogPDF at 1,024 | 4.490 | 4.557 | 1.01 (1.01–1.02) |
| StudentT LogPDF at 4,096 | 4.540 | 4.553 | 1.00 (1.00–1.00) |
| StudentT LogPDF at 32,768 | 4.830 | 4.697 | 0.97 (0.97–0.98) |
| StudentT LogPDF at 102,400 | 5.152 | 4.736 | 0.92 (0.92–0.92) |
| StudentT LogPDF at 512,000 | 5.462 | 5.161 | 0.94 (0.94–0.95) |
| Uniform CDF at 1,024 | 1.384 | 0.613 | 0.44 (0.44–0.44) |
| Uniform CDF at 4,096 | 1.353 | 0.585 | 0.43 (0.43–0.43) |
| Uniform CDF at 32,768 | 1.358 | 0.578 | 0.43 (0.43–0.43) |
| Uniform CDF at 102,400 | 1.358 | 0.576 | 0.42 (0.42–0.42) |
| Uniform CDF at 512,000 | 1.391 | 0.633 | 0.45 (0.45–0.46) |
| Exponential LogPDF at 16,384 | 0.654 | 0.319 | 0.51 (0.48–0.51) |
| Exponential PDF at 16,384 | 2.778 | 2.780 | 1.01 (1.00–1.11) |
| Gaussian CDF at 16,384 | 12.055 | 12.175 | 1.01 (1.01–1.07) |
| Gaussian LogPDF at 16,384 | 0.565 | 0.238 | 0.46 (0.42–0.46) |
| Gaussian PDF at 16,384 | 2.657 | 2.488 | 0.94 (0.93–1.03) |
| HalfNormal LogPDF at 16,384 | 0.786 | 0.335 | 0.44 (0.42–0.47) |
| Laplace LogPDF at 16,384 | 1.350 | 0.234 | 0.19 (0.17–0.19) |
| LogNormal LogPDF at 16,384 | 4.022 | 3.460 | 0.86 (0.86–0.96) |
| Logistic LogPDF at 16,384 | 6.699 | 5.791 | 0.87 (0.86–0.96) |
| StudentT LogPDF at 16,384 | 4.637 | 4.540 | 0.98 (0.98–1.09) |
| Uniform CDF at 16,384 | 1.350 | 0.579 | 0.43 (0.43–0.48) |
| Uniform PDF at 16,384 | 0.460 | 0.348 | 0.79 (0.76–0.84) |

**Loses more than 10%: none.**

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 3 | 11 of 180 (6.1%) |
| align-old | 180 | 3 | 112 of 180 (62.2%) |
| blocking-new | 140 | 3 | 0 of 140 (0.0%) |
| blocking-old | 140 | 3 | 0 of 140 (0.0%) |

- `align-old_3`: clock pin (start): stood down, 20% of held level samples off the level (1.44165 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `align-old_3`: clock pin (end): stood down, 20% of held level samples off the level (1.44165 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
