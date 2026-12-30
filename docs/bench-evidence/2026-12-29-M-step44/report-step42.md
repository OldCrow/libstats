# Step 4.4 check, M (NEON)

Old 1b5d45f8, new 9eb7968c; 3 passes, 2026-12-29 18:14 to 2026-12-29 18:33. Blocks and the short first block are decided on K and I.

## F2: blocks of 1,024 against one call

Above 1, blocks are faster. The last column removes the cost of a public call per block, which the library's own loop would not pay (an estimate from the two block sizes).

| Row | whole, ns | gain | gain without the calls |
|---|---|---|---|
| Exponential LogPDF at 102,400 | 0.299 | 0.91 (0.91–0.91) | 1.11 (1.04–1.12) |
| Exponential LogPDF at 512,000 | 0.299 | 0.87 (0.87–0.87) | 1.01 (0.98–1.02) |
| Gaussian CDF at 102,400 | 4.652 | 1.00 (0.99–1.01) | 1.01 (1.00–1.02) |
| Gaussian CDF at 512,000 | 4.796 | 1.02 (1.02–1.02) | 1.03 (1.03–1.03) |
| Gaussian LogPDF at 102,400 | 0.219 | 0.83 (0.83–0.85) | 0.97 (0.97–1.07) |
| Gaussian LogPDF at 512,000 | 0.219 | 0.84 (0.84–0.85) | 0.99 (0.98–1.00) |
| Gaussian PDF at 102,400 | 1.338 | 0.94 (0.94–0.94) | 0.98 (0.98–0.98) |
| Gaussian PDF at 512,000 | 1.435 | 1.01 (1.00–1.01) | 1.05 (1.05–1.05) |
| HalfNormal PDF at 102,400 | 1.577 | 0.96 (0.96–0.96) | 0.98 (0.98–0.99) |
| HalfNormal PDF at 512,000 | 1.711 | 1.04 (1.03–1.04) | 1.06 (1.06–1.08) |
| Laplace LogPDF at 102,400 | 0.219 | 0.85 (0.82–0.86) | 0.98 (0.91–0.99) |
| Laplace LogPDF at 512,000 | 0.219 | 0.83 (0.81–0.84) | 0.95 (0.88–1.01) |
| LogNormal LogPDF at 102,400 | 2.131 | 1.01 (1.01–1.01) | 1.02 (1.02–1.03) |
| LogNormal LogPDF at 512,000 | 2.162 | 1.02 (1.02–1.02) | 1.04 (1.04–1.06) |
| Pareto LogPDF at 102,400 | 1.972 | 0.98 (0.98–0.98) | 1.00 (0.99–1.01) |
| Pareto LogPDF at 512,000 | 2.068 | 1.02 (1.02–1.02) | 1.06 (1.05–1.06) |
| StudentT LogPDF at 102,400 | 2.951 | 0.97 (0.97–0.98) | 0.97 (0.97–0.99) |
| StudentT LogPDF at 512,000 | 3.078 | 1.03 (1.02–1.03) | 1.05 (1.03–1.07) |
| Uniform CDF at 102,400 | 0.366 | 0.89 (0.88–0.90) | 0.98 (0.94–0.98) |
| Uniform CDF at 512,000 | 0.368 | 0.87 (0.87–0.88) | 0.97 (0.95–0.99) |

**No row gains over 1.10.** Blocks are not needed here.

Over it in the estimate only, so for the user to weigh: Exponential LogPDF at 102,400.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 1.00 (1.00–1.01) | 1.02 (1.02–1.03) | 1.02 (1.02–1.03) |
| Exponential LogPDF at 4,096, 16 bytes off | 1.01 (1.00–1.02) | 1.02 (1.01–1.03) | 1.01 (1.01–1.02) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.00 (1.00–1.00) | 1.03 (1.02–1.03) | 1.03 (1.02–1.03) |
| Exponential LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.01 (1.00–1.01) | 1.01 (1.00–1.01) |
| Exponential LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.03 (1.03–1.03) | 1.03 (1.02–1.03) |
| Exponential LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Exponential PDF at 4,096, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Exponential PDF at 4,096, 16 bytes off | 1.00 (0.99–1.00) | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) |
| Exponential PDF at 16,384, 8 bytes off | 1.02 (1.02–1.02) | 1.01 (1.01–1.02) | 1.00 (0.99–1.00) |
| Exponential PDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Exponential PDF at 102,400, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (0.99–1.00) |
| Exponential PDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian CDF at 4,096, 8 bytes off | 1.00 (0.98–1.02) | 1.01 (0.97–1.02) | 1.00 (0.99–1.01) |
| Gaussian CDF at 4,096, 16 bytes off | 0.99 (0.97–1.02) | 1.01 (0.97–1.01) | 1.00 (0.99–1.01) |
| Gaussian CDF at 16,384, 8 bytes off | 1.00 (1.00–1.02) | 1.00 (0.99–1.02) | 1.00 (0.99–1.00) |
| Gaussian CDF at 16,384, 16 bytes off | 0.99 (0.98–1.00) | 0.99 (0.99–1.03) | 1.02 (1.00–1.03) |
| Gaussian CDF at 102,400, 8 bytes off | 1.00 (1.00–1.01) | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) |
| Gaussian CDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian LogPDF at 4,096, 8 bytes off | 1.01 (1.01–1.03) | 1.04 (1.03–1.04) | 1.02 (1.02–1.03) |
| Gaussian LogPDF at 4,096, 16 bytes off | 1.01 (1.01–1.02) | 1.03 (1.02–1.03) | 1.01 (1.00–1.02) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (1.01–1.02) | 1.01 (1.01–1.01) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.01 (1.00–1.01) | 1.01 (1.00–1.01) | 1.00 (1.00–1.00) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.02 (1.02–1.02) | 1.01 (1.01–1.02) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian PDF at 4,096, 8 bytes off | 1.01 (1.01–1.02) | 1.00 (1.00–1.01) | 0.99 (0.98–0.99) |
| Gaussian PDF at 4,096, 16 bytes off | 1.00 (0.99–1.01) | 1.00 (0.99–1.00) | 1.00 (0.99–1.02) |
| Gaussian PDF at 16,384, 8 bytes off | 0.92 (0.92–0.93) | 1.01 (1.00–1.01) | 1.09 (1.09–1.10) |
| Gaussian PDF at 16,384, 16 bytes off | 0.99 (0.98–1.00) | 0.99 (0.99–1.01) | 1.00 (1.00–1.02) |
| Gaussian PDF at 102,400, 8 bytes off | 1.03 (1.02–1.04) | 1.00 (1.00–1.01) | 0.98 (0.97–0.98) |
| Gaussian PDF at 102,400, 16 bytes off | 1.00 (0.99–1.00) | 1.00 (0.99–1.01) | 1.00 (1.00–1.01) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.01 (1.01–1.01) | 1.03 (1.03–1.03) | 1.02 (1.02–1.02) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.00 (1.00–1.01) | 1.02 (1.02–1.04) | 1.02 (1.02–1.03) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 1.01 (1.01–1.01) | 1.03 (1.03–1.03) | 1.02 (1.02–1.03) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.01 (1.00–1.01) | 1.03 (1.03–1.03) | 1.03 (1.03–1.03) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Laplace LogPDF at 4,096, 8 bytes off | 1.01 (1.00–1.01) | 1.02 (1.01–1.03) | 1.02 (1.00–1.02) |
| Laplace LogPDF at 4,096, 16 bytes off | 1.01 (1.01–1.01) | 1.02 (1.02–1.03) | 1.01 (1.01–1.02) |
| Laplace LogPDF at 16,384, 8 bytes off | 1.00 (0.99–1.00) | 1.01 (1.01–1.02) | 1.01 (1.01–1.02) |
| Laplace LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.01 (0.99–1.01) | 1.01 (0.99–1.01) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 4,096, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (0.99–1.01) | 1.00 (0.99–1.00) |
| LogNormal LogPDF at 4,096, 16 bytes off | 1.00 (0.98–1.00) | 1.00 (0.99–1.00) | 1.00 (0.99–1.02) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.01 (1.01–1.02) | 1.01 (1.01–1.02) | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.00 (0.98–1.01) | 1.01 (1.00–1.01) | 1.01 (1.00–1.02) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.02) | 1.01 (1.01–1.04) | 1.00 (1.00–1.02) |
| LogNormal LogPDF at 102,400, 16 bytes off | 1.01 (1.01–1.04) | 1.01 (1.01–1.01) | 1.00 (0.97–1.00) |
| Logistic LogPDF at 4,096, 8 bytes off | 1.01 (1.01–1.01) | 1.00 (1.00–1.01) | 1.00 (0.99–1.00) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Logistic LogPDF at 16,384, 8 bytes off | 0.99 (0.98–1.00) | 1.01 (1.00–1.01) | 1.02 (1.01–1.03) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (0.99–1.00) | 1.00 (0.99–1.00) |
| Logistic LogPDF at 102,400, 8 bytes off | 0.98 (0.98–0.99) | 1.01 (1.00–1.01) | 1.02 (1.01–1.03) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (0.99–1.01) | 1.00 (1.00–1.01) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.01 (0.99–1.01) | 1.01 (0.99–1.01) | 1.00 (1.00–1.00) |
| StudentT LogPDF at 4,096, 16 bytes off | 1.00 (0.99–1.02) | 1.02 (1.00–1.02) | 1.02 (1.00–1.02) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.01 (1.00–1.02) | 1.00 (0.99–1.02) | 1.00 (0.99–1.00) |
| StudentT LogPDF at 16,384, 16 bytes off | 1.01 (0.98–1.01) | 1.00 (0.98–1.02) | 1.00 (0.99–1.00) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.01 (0.98–1.01) | 0.99 (0.97–1.02) | 1.00 (0.98–1.01) |
| StudentT LogPDF at 102,400, 16 bytes off | 0.98 (0.97–1.02) | 0.98 (0.97–1.02) | 1.00 (1.00–1.00) |
| Uniform CDF at 4,096, 8 bytes off | 1.00 (0.98–1.02) | 1.01 (1.00–1.04) | 1.01 (0.99–1.03) |
| Uniform CDF at 4,096, 16 bytes off | 1.00 (0.99–1.02) | 1.01 (1.01–1.03) | 1.01 (1.01–1.01) |
| Uniform CDF at 16,384, 8 bytes off | 1.00 (1.00–1.02) | 1.00 (1.00–1.00) | 0.99 (0.99–1.00) |
| Uniform CDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.01 (1.01–1.02) | 1.00 (1.00–1.01) |
| Uniform CDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) |
| Uniform CDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (0.99–1.00) |
| Uniform PDF at 4,096, 8 bytes off | 1.02 (1.00–1.02) | 1.02 (1.00–1.02) | 1.00 (0.99–1.02) |
| Uniform PDF at 4,096, 16 bytes off | 1.00 (0.99–1.01) | 1.03 (1.02–1.03) | 1.02 (1.02–1.02) |
| Uniform PDF at 16,384, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (1.01–1.02) | 1.01 (1.01–1.02) |
| Uniform PDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.01) |
| Uniform PDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (1.01–1.01) | 1.01 (1.00–1.01) |
| Uniform PDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |

Over 1.10 when off: 0 of 72 (0.0%). Brought to it or below by the head: none. Slower by over 3% with it: Gaussian PDF at 16,384, 8 bytes off.

**The short first block does not meet its limits**: no reason to build it here.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 1,024 | 0.677 | 0.322 | 0.48 (0.48–0.48) |
| Exponential LogPDF at 4,096 | 0.638 | 0.304 | 0.48 (0.48–0.48) |
| Exponential LogPDF at 32,768 | 0.646 | 0.300 | 0.46 (0.46–0.46) |
| Exponential LogPDF at 102,400 | 0.649 | 0.299 | 0.46 (0.46–0.46) |
| Exponential LogPDF at 512,000 | 0.709 | 0.299 | 0.42 (0.42–0.42) |
| Gaussian CDF at 1,024 | 3.477 | 3.395 | 0.98 (0.97–0.99) |
| Gaussian CDF at 4,096 | 3.617 | 3.609 | 0.99 (0.97–1.00) |
| Gaussian CDF at 32,768 | 4.552 | 4.428 | 0.97 (0.97–0.98) |
| Gaussian CDF at 102,400 | 4.672 | 4.652 | 0.98 (0.98–1.00) |
| Gaussian CDF at 512,000 | 4.925 | 4.796 | 0.97 (0.97–0.97) |
| Gaussian LogPDF at 1,024 | 0.731 | 0.243 | 0.33 (0.33–0.34) |
| Gaussian LogPDF at 4,096 | 0.653 | 0.225 | 0.34 (0.34–0.34) |
| Gaussian LogPDF at 32,768 | 0.704 | 0.220 | 0.31 (0.31–0.32) |
| Gaussian LogPDF at 102,400 | 0.701 | 0.219 | 0.31 (0.31–0.31) |
| Gaussian LogPDF at 512,000 | 0.893 | 0.219 | 0.25 (0.24–0.25) |
| Gaussian PDF at 1,024 | 1.691 | 1.394 | 0.81 (0.81–0.82) |
| Gaussian PDF at 4,096 | 1.625 | 1.340 | 0.82 (0.82–0.83) |
| Gaussian PDF at 32,768 | 1.661 | 1.338 | 0.81 (0.81–0.81) |
| Gaussian PDF at 102,400 | 1.652 | 1.338 | 0.81 (0.81–0.81) |
| Gaussian PDF at 512,000 | 1.873 | 1.435 | 0.76 (0.76–0.78) |
| HalfNormal PDF at 1,024 | 1.836 | 1.605 | 0.88 (0.87–0.88) |
| HalfNormal PDF at 4,096 | 1.749 | 1.577 | 0.90 (0.89–0.91) |
| HalfNormal PDF at 32,768 | 1.794 | 1.576 | 0.88 (0.88–0.89) |
| HalfNormal PDF at 102,400 | 1.789 | 1.577 | 0.88 (0.88–0.88) |
| HalfNormal PDF at 512,000 | 1.936 | 1.711 | 0.89 (0.88–0.89) |
| Laplace LogPDF at 1,024 | 1.211 | 0.242 | 0.20 (0.20–0.20) |
| Laplace LogPDF at 4,096 | 1.184 | 0.224 | 0.19 (0.19–0.19) |
| Laplace LogPDF at 32,768 | 1.202 | 0.220 | 0.18 (0.18–0.18) |
| Laplace LogPDF at 102,400 | 1.213 | 0.219 | 0.18 (0.18–0.18) |
| Laplace LogPDF at 512,000 | 1.321 | 0.219 | 0.17 (0.17–0.17) |
| LogNormal LogPDF at 1,024 | 2.932 | 2.093 | 0.71 (0.71–0.71) |
| LogNormal LogPDF at 4,096 | 2.963 | 2.104 | 0.71 (0.71–0.71) |
| LogNormal LogPDF at 32,768 | 3.055 | 2.133 | 0.70 (0.70–0.70) |
| LogNormal LogPDF at 102,400 | 3.047 | 2.131 | 0.70 (0.69–0.71) |
| LogNormal LogPDF at 512,000 | 3.013 | 2.162 | 0.72 (0.71–0.72) |
| Pareto LogPDF at 1,024 | 2.189 | 2.001 | 0.91 (0.90–0.91) |
| Pareto LogPDF at 4,096 | 2.177 | 1.974 | 0.91 (0.91–0.92) |
| Pareto LogPDF at 32,768 | 2.183 | 1.971 | 0.90 (0.90–0.92) |
| Pareto LogPDF at 102,400 | 2.183 | 1.972 | 0.90 (0.90–0.90) |
| Pareto LogPDF at 512,000 | 2.307 | 2.068 | 0.89 (0.88–0.91) |
| StudentT LogPDF at 1,024 | 3.327 | 2.950 | 0.89 (0.88–0.91) |
| StudentT LogPDF at 4,096 | 3.225 | 2.950 | 0.90 (0.90–0.92) |
| StudentT LogPDF at 32,768 | 3.256 | 2.910 | 0.89 (0.89–0.90) |
| StudentT LogPDF at 102,400 | 3.244 | 2.951 | 0.91 (0.91–0.91) |
| StudentT LogPDF at 512,000 | 3.543 | 3.078 | 0.87 (0.85–0.88) |
| Uniform CDF at 1,024 | 0.805 | 0.388 | 0.48 (0.47–0.48) |
| Uniform CDF at 4,096 | 0.787 | 0.371 | 0.47 (0.47–0.47) |
| Uniform CDF at 32,768 | 0.794 | 0.367 | 0.46 (0.46–0.46) |
| Uniform CDF at 102,400 | 0.794 | 0.366 | 0.46 (0.46–0.46) |
| Uniform CDF at 512,000 | 0.796 | 0.368 | 0.46 (0.46–0.46) |
| Exponential LogPDF at 16,384 | 0.632 | 0.302 | 0.48 (0.48–0.48) |
| Exponential PDF at 16,384 | 1.665 | 1.567 | 0.94 (0.94–0.94) |
| Gaussian CDF at 16,384 | 4.489 | 4.195 | 0.94 (0.93–0.94) |
| Gaussian LogPDF at 16,384 | 0.807 | 0.222 | 0.27 (0.27–0.28) |
| Gaussian PDF at 16,384 | 1.800 | 1.472 | 0.82 (0.81–0.82) |
| HalfNormal LogPDF at 16,384 | 0.898 | 0.329 | 0.37 (0.36–0.37) |
| Laplace LogPDF at 16,384 | 1.282 | 0.222 | 0.17 (0.17–0.17) |
| LogNormal LogPDF at 16,384 | 3.003 | 2.137 | 0.71 (0.70–0.72) |
| Logistic LogPDF at 16,384 | 4.547 | 3.411 | 0.75 (0.75–0.76) |
| StudentT LogPDF at 16,384 | 3.474 | 2.935 | 0.84 (0.84–0.86) |
| Uniform CDF at 16,384 | 0.784 | 0.373 | 0.47 (0.47–0.48) |
| Uniform PDF at 16,384 | 0.242 | 0.286 | 1.18 (1.18–1.19) |

**Loses more than 10%: Uniform PDF at 16,384.**

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 3 | 0 of 180 (0.0%) |
| align-old | 180 | 3 | 0 of 180 (0.0%) |
| blocking-new | 140 | 3 | 0 of 140 (0.0%) |
| blocking-old | 140 | 3 | 0 of 140 (0.0%) |
