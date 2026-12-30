# Step 4.4 check, M (NEON)

Old ce9a9429, new 9eb7968c; 5 passes, 2026-12-29 17:04 to 2026-12-29 18:14. Blocks and the short first block are decided on K and I.

## F2: blocks of 1,024 against one call

Above 1, blocks are faster. The last column removes the cost of a public call per block, which the library's own loop would not pay (an estimate from the two block sizes).

| Row | whole, ns | gain | gain without the calls |
|---|---|---|---|
| Exponential LogPDF at 102,400 | 0.299 | 0.91 (0.89–0.92) | 1.05 (1.03–1.11) |
| Exponential LogPDF at 512,000 | 0.299 | 0.87 (0.86–0.87) | 0.96 (0.96–0.99) |
| Gaussian CDF at 102,400 | 4.585 | 0.99 (0.98–1.00) | 1.00 (0.99–1.01) |
| Gaussian CDF at 512,000 | 4.770 | 1.02 (1.01–1.02) | 1.03 (1.03–1.05) |
| Gaussian LogPDF at 102,400 | 0.219 | 0.83 (0.81–0.85) | 0.93 (0.89–0.97) |
| Gaussian LogPDF at 512,000 | 0.219 | 0.84 (0.83–0.85) | 0.98 (0.97–0.99) |
| Gaussian PDF at 102,400 | 1.338 | 0.94 (0.94–0.94) | 0.98 (0.98–0.99) |
| Gaussian PDF at 512,000 | 1.433 | 1.01 (0.99–1.01) | 1.06 (1.02–1.06) |
| HalfNormal PDF at 102,400 | 1.577 | 0.96 (0.96–0.96) | 0.98 (0.98–0.99) |
| HalfNormal PDF at 512,000 | 1.724 | 1.04 (1.04–1.04) | 1.07 (1.07–1.08) |
| Laplace LogPDF at 102,400 | 0.219 | 0.85 (0.81–0.87) | 0.98 (0.92–1.02) |
| Laplace LogPDF at 512,000 | 0.219 | 0.84 (0.81–0.84) | 0.97 (0.88–0.99) |
| LogNormal LogPDF at 102,400 | 2.132 | 1.01 (1.00–1.01) | 1.03 (1.02–1.03) |
| LogNormal LogPDF at 512,000 | 2.169 | 1.02 (1.00–1.03) | 1.05 (1.03–1.06) |
| Pareto LogPDF at 102,400 | 1.973 | 0.97 (0.97–0.98) | 0.99 (0.99–1.00) |
| Pareto LogPDF at 512,000 | 2.078 | 1.02 (1.02–1.02) | 1.05 (1.05–1.06) |
| StudentT LogPDF at 102,400 | 2.950 | 0.97 (0.97–0.98) | 0.99 (0.97–1.01) |
| StudentT LogPDF at 512,000 | 3.088 | 1.02 (1.00–1.04) | 1.03 (1.01–1.06) |
| Uniform CDF at 102,400 | 0.366 | 0.90 (0.88–0.91) | 1.00 (0.95–1.01) |
| Uniform CDF at 512,000 | 0.368 | 0.88 (0.88–0.88) | 0.95 (0.92–0.99) |

**No row gains over 1.10.** Blocks are not needed here.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 1.01 (1.00–1.01) | 1.03 (1.01–1.03) | 1.02 (1.01–1.03) |
| Exponential LogPDF at 4,096, 16 bytes off | 1.01 (1.00–1.01) | 1.02 (1.01–1.02) | 1.02 (1.01–1.02) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.00 (1.00–1.01) | 1.03 (1.02–1.03) | 1.03 (1.02–1.03) |
| Exponential LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.02) | 1.00 (1.00–1.01) |
| Exponential LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.03 (1.02–1.03) | 1.03 (1.02–1.03) |
| Exponential LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Exponential PDF at 4,096, 8 bytes off | 1.01 (0.99–1.01) | 1.01 (1.00–1.01) | 1.00 (1.00–1.01) |
| Exponential PDF at 4,096, 16 bytes off | 1.00 (1.00–1.00) | 1.01 (1.00–1.01) | 1.01 (1.00–1.01) |
| Exponential PDF at 16,384, 8 bytes off | 1.02 (1.02–1.02) | 1.01 (1.01–1.01) | 0.99 (0.99–1.00) |
| Exponential PDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.00 (1.00–1.01) | 1.00 (0.99–1.00) |
| Exponential PDF at 102,400, 8 bytes off | 1.01 (1.01–1.02) | 1.01 (1.01–1.02) | 0.99 (0.99–1.00) |
| Exponential PDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian CDF at 4,096, 8 bytes off | 1.00 (0.99–1.02) | 1.00 (0.99–1.01) | 1.00 (0.98–1.01) |
| Gaussian CDF at 4,096, 16 bytes off | 0.99 (0.98–1.02) | 1.02 (0.98–1.02) | 1.00 (1.00–1.02) |
| Gaussian CDF at 16,384, 8 bytes off | 1.01 (0.98–1.02) | 1.00 (0.99–1.02) | 1.00 (0.98–1.02) |
| Gaussian CDF at 16,384, 16 bytes off | 1.01 (0.98–1.04) | 1.02 (0.98–1.02) | 1.00 (0.98–1.01) |
| Gaussian CDF at 102,400, 8 bytes off | 1.00 (1.00–1.01) | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) |
| Gaussian CDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.01) | 1.00 (0.99–1.01) |
| Gaussian LogPDF at 4,096, 8 bytes off | 1.01 (1.00–1.01) | 1.03 (1.01–1.03) | 1.02 (1.00–1.03) |
| Gaussian LogPDF at 4,096, 16 bytes off | 1.01 (1.00–1.01) | 1.03 (1.02–1.03) | 1.02 (1.01–1.03) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.00 (1.00–1.01) | 1.02 (1.02–1.02) | 1.01 (1.00–1.02) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.00 (0.99–1.01) | 1.01 (1.01–1.02) | 1.00 (1.00–1.02) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.01) | 1.02 (1.02–1.02) | 1.01 (1.01–1.02) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian PDF at 4,096, 8 bytes off | 1.01 (1.01–1.03) | 1.00 (0.98–1.02) | 0.99 (0.98–0.99) |
| Gaussian PDF at 4,096, 16 bytes off | 1.00 (0.99–1.02) | 1.00 (0.98–1.02) | 1.00 (1.00–1.00) |
| Gaussian PDF at 16,384, 8 bytes off | 0.93 (0.92–0.93) | 1.01 (1.00–1.01) | 1.09 (1.09–1.09) |
| Gaussian PDF at 16,384, 16 bytes off | 1.00 (0.99–1.01) | 1.00 (1.00–1.00) | 1.00 (0.99–1.00) |
| Gaussian PDF at 102,400, 8 bytes off | 1.03 (1.02–1.03) | 1.01 (1.00–1.01) | 0.98 (0.97–0.98) |
| Gaussian PDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.01 (1.00–1.04) | 1.03 (1.03–1.03) | 1.02 (0.99–1.03) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.01 (1.00–1.01) | 1.02 (1.02–1.02) | 1.01 (1.01–1.01) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 1.00 (1.00–1.01) | 1.03 (1.02–1.03) | 1.02 (1.02–1.03) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.01 (1.00–1.01) | 1.00 (1.00–1.00) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.01) | 1.03 (1.03–1.03) | 1.03 (1.03–1.03) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Laplace LogPDF at 4,096, 8 bytes off | 1.00 (0.99–1.02) | 1.02 (1.01–1.03) | 1.02 (1.01–1.02) |
| Laplace LogPDF at 4,096, 16 bytes off | 1.01 (0.99–1.01) | 1.03 (1.01–1.04) | 1.02 (1.02–1.03) |
| Laplace LogPDF at 16,384, 8 bytes off | 1.00 (0.99–1.01) | 1.01 (1.00–1.02) | 1.01 (1.00–1.02) |
| Laplace LogPDF at 16,384, 16 bytes off | 1.00 (0.99–1.01) | 1.00 (0.99–1.01) | 1.01 (0.99–1.01) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 4,096, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (0.99–1.01) | 1.00 (0.98–1.00) |
| LogNormal LogPDF at 4,096, 16 bytes off | 1.00 (0.98–1.00) | 1.00 (0.98–1.00) | 1.00 (0.99–1.02) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.02 (1.02–1.03) | 1.01 (1.01–1.02) | 0.99 (0.99–1.00) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.01 (1.00–1.02) | 1.01 (1.01–1.02) | 1.01 (1.00–1.01) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.02 (1.01–1.02) | 1.02 (1.01–1.02) |
| LogNormal LogPDF at 102,400, 16 bytes off | 1.01 (1.00–1.03) | 1.01 (1.01–1.01) | 1.00 (0.98–1.01) |
| Logistic LogPDF at 4,096, 8 bytes off | 1.01 (1.00–1.01) | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.01) | 1.00 (1.00–1.01) |
| Logistic LogPDF at 16,384, 8 bytes off | 0.99 (0.98–0.99) | 1.01 (0.99–1.01) | 1.01 (1.00–1.02) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.00 (0.99–1.00) | 1.00 (0.99–1.00) | 1.00 (1.00–1.01) |
| Logistic LogPDF at 102,400, 8 bytes off | 0.98 (0.98–1.00) | 1.00 (1.00–1.01) | 1.01 (1.01–1.02) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.00 (0.99–1.02) | 1.00 (0.99–1.01) | 1.00 (0.99–1.01) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.01 (0.99–1.01) | 1.00 (0.99–1.00) | 0.99 (0.98–1.01) |
| StudentT LogPDF at 4,096, 16 bytes off | 1.00 (0.98–1.02) | 0.99 (0.98–1.02) | 1.00 (0.99–1.00) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.01 (1.01–1.01) | 1.00 (0.99–1.02) | 0.99 (0.97–1.01) |
| StudentT LogPDF at 16,384, 16 bytes off | 1.00 (0.98–1.01) | 0.98 (0.98–1.00) | 1.00 (0.98–1.00) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.01 (0.99–1.01) | 1.00 (0.99–1.01) | 1.00 (0.98–1.01) |
| StudentT LogPDF at 102,400, 16 bytes off | 1.00 (0.99–1.00) | 1.00 (0.98–1.00) | 1.00 (0.98–1.01) |
| Uniform CDF at 4,096, 8 bytes off | 1.00 (0.98–1.03) | 1.00 (1.00–1.02) | 1.01 (0.98–1.02) |
| Uniform CDF at 4,096, 16 bytes off | 1.00 (0.98–1.00) | 1.02 (0.99–1.02) | 1.01 (1.01–1.02) |
| Uniform CDF at 16,384, 8 bytes off | 1.00 (0.99–1.01) | 1.01 (1.01–1.02) | 1.01 (1.01–1.03) |
| Uniform CDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.01 (0.99–1.01) | 1.00 (0.99–1.00) |
| Uniform CDF at 102,400, 8 bytes off | 1.00 (1.00–1.02) | 1.01 (1.01–1.03) | 1.01 (1.01–1.02) |
| Uniform CDF at 102,400, 16 bytes off | 1.00 (1.00–1.01) | 1.00 (1.00–1.02) | 1.00 (1.00–1.01) |
| Uniform PDF at 4,096, 8 bytes off | 1.01 (0.98–1.02) | 1.02 (1.01–1.04) | 1.02 (1.01–1.06) |
| Uniform PDF at 4,096, 16 bytes off | 1.01 (0.99–1.02) | 1.02 (1.01–1.04) | 1.02 (1.00–1.03) |
| Uniform PDF at 16,384, 8 bytes off | 1.00 (0.99–1.01) | 1.01 (1.01–1.02) | 1.01 (1.01–1.03) |
| Uniform PDF at 16,384, 16 bytes off | 1.00 (0.99–1.01) | 1.01 (1.00–1.02) | 1.01 (1.00–1.03) |
| Uniform PDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) |
| Uniform PDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |

Over 1.10 when off: 0 of 72 (0.0%). Brought to it or below by the head: none. Slower by over 3% with it: Gaussian PDF at 16,384, 8 bytes off.

**The short first block does not meet its limits**: no reason to build it here.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 1,024 | 0.323 | 0.322 | 1.00 (1.00–1.01) |
| Exponential LogPDF at 4,096 | 0.304 | 0.304 | 1.00 (1.00–1.03) |
| Exponential LogPDF at 32,768 | 0.300 | 0.300 | 1.00 (1.00–1.00) |
| Exponential LogPDF at 102,400 | 0.299 | 0.299 | 1.00 (1.00–1.00) |
| Exponential LogPDF at 512,000 | 0.299 | 0.299 | 1.00 (1.00–1.00) |
| Gaussian CDF at 1,024 | 3.463 | 3.429 | 0.98 (0.97–1.01) |
| Gaussian CDF at 4,096 | 3.638 | 3.649 | 1.00 (0.98–1.05) |
| Gaussian CDF at 32,768 | 4.525 | 4.443 | 0.98 (0.98–1.00) |
| Gaussian CDF at 102,400 | 4.665 | 4.585 | 0.98 (0.98–0.99) |
| Gaussian CDF at 512,000 | 4.935 | 4.770 | 0.97 (0.96–0.97) |
| Gaussian LogPDF at 1,024 | 0.722 | 0.243 | 0.34 (0.33–0.36) |
| Gaussian LogPDF at 4,096 | 0.651 | 0.225 | 0.35 (0.34–0.35) |
| Gaussian LogPDF at 32,768 | 0.704 | 0.220 | 0.31 (0.31–0.32) |
| Gaussian LogPDF at 102,400 | 0.701 | 0.219 | 0.31 (0.31–0.32) |
| Gaussian LogPDF at 512,000 | 0.890 | 0.219 | 0.25 (0.24–0.25) |
| Gaussian PDF at 1,024 | 1.698 | 1.383 | 0.82 (0.81–0.82) |
| Gaussian PDF at 4,096 | 1.621 | 1.340 | 0.83 (0.83–0.84) |
| Gaussian PDF at 32,768 | 1.662 | 1.339 | 0.81 (0.80–0.82) |
| Gaussian PDF at 102,400 | 1.652 | 1.338 | 0.81 (0.81–0.81) |
| Gaussian PDF at 512,000 | 1.879 | 1.433 | 0.76 (0.76–0.77) |
| HalfNormal PDF at 1,024 | 1.605 | 1.605 | 1.00 (1.00–1.00) |
| HalfNormal PDF at 4,096 | 1.575 | 1.577 | 1.00 (1.00–1.00) |
| HalfNormal PDF at 32,768 | 1.574 | 1.576 | 1.00 (1.00–1.00) |
| HalfNormal PDF at 102,400 | 1.574 | 1.577 | 1.00 (1.00–1.00) |
| HalfNormal PDF at 512,000 | 1.719 | 1.724 | 1.00 (0.99–1.01) |
| Laplace LogPDF at 1,024 | 0.242 | 0.242 | 1.00 (1.00–1.00) |
| Laplace LogPDF at 4,096 | 0.224 | 0.224 | 1.00 (1.00–1.00) |
| Laplace LogPDF at 32,768 | 0.220 | 0.220 | 1.00 (1.00–1.00) |
| Laplace LogPDF at 102,400 | 0.219 | 0.219 | 1.00 (1.00–1.00) |
| Laplace LogPDF at 512,000 | 0.219 | 0.219 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 1,024 | 2.094 | 2.093 | 1.00 (1.00–1.01) |
| LogNormal LogPDF at 4,096 | 2.107 | 2.104 | 1.00 (1.00–1.01) |
| LogNormal LogPDF at 32,768 | 2.145 | 2.135 | 1.00 (0.99–1.01) |
| LogNormal LogPDF at 102,400 | 2.135 | 2.132 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 512,000 | 2.160 | 2.169 | 1.00 (1.00–1.00) |
| Pareto LogPDF at 1,024 | 2.001 | 2.000 | 1.00 (1.00–1.01) |
| Pareto LogPDF at 4,096 | 1.974 | 1.974 | 1.00 (0.99–1.00) |
| Pareto LogPDF at 32,768 | 1.974 | 1.971 | 1.00 (1.00–1.00) |
| Pareto LogPDF at 102,400 | 1.973 | 1.973 | 1.00 (1.00–1.02) |
| Pareto LogPDF at 512,000 | 2.075 | 2.078 | 1.00 (0.99–1.01) |
| StudentT LogPDF at 1,024 | 3.301 | 2.964 | 0.90 (0.87–0.91) |
| StudentT LogPDF at 4,096 | 3.244 | 2.910 | 0.90 (0.90–0.91) |
| StudentT LogPDF at 32,768 | 3.294 | 2.955 | 0.90 (0.88–0.91) |
| StudentT LogPDF at 102,400 | 3.290 | 2.950 | 0.90 (0.88–0.91) |
| StudentT LogPDF at 512,000 | 3.510 | 3.088 | 0.87 (0.87–0.88) |
| Uniform CDF at 1,024 | 0.387 | 0.388 | 1.00 (0.98–1.05) |
| Uniform CDF at 4,096 | 0.371 | 0.371 | 1.00 (1.00–1.01) |
| Uniform CDF at 32,768 | 0.368 | 0.367 | 1.00 (1.00–1.00) |
| Uniform CDF at 102,400 | 0.366 | 0.366 | 1.00 (1.00–1.00) |
| Uniform CDF at 512,000 | 0.368 | 0.368 | 1.00 (1.00–1.01) |
| Exponential LogPDF at 16,384 | 0.302 | 0.302 | 1.00 (1.00–1.00) |
| Exponential PDF at 16,384 | 1.570 | 1.567 | 1.00 (1.00–1.00) |
| Gaussian CDF at 16,384 | 4.595 | 4.198 | 0.92 (0.88–0.94) |
| Gaussian LogPDF at 16,384 | 0.728 | 0.222 | 0.30 (0.30–0.31) |
| Gaussian PDF at 16,384 | 1.834 | 1.464 | 0.80 (0.79–0.81) |
| HalfNormal LogPDF at 16,384 | 0.330 | 0.329 | 1.00 (1.00–1.00) |
| Laplace LogPDF at 16,384 | 0.222 | 0.223 | 1.01 (0.99–1.01) |
| LogNormal LogPDF at 16,384 | 2.139 | 2.135 | 1.00 (1.00–1.01) |
| Logistic LogPDF at 16,384 | 3.740 | 3.414 | 0.91 (0.89–0.92) |
| StudentT LogPDF at 16,384 | 3.479 | 2.978 | 0.85 (0.84–0.87) |
| Uniform CDF at 16,384 | 0.373 | 0.373 | 1.00 (0.99–1.00) |
| Uniform PDF at 16,384 | 0.286 | 0.286 | 1.00 (1.00–1.00) |

**Loses more than 10%: none.**

## F1: each of 32 page spacings

Slow: over 1.15 times the median spacing of its pass. *Steady* spacings are slow in most passes, *stray* ones in fewer.

| Library | Row | bytes past | worst | steady | stray |
|---|---|---|---|---|---|
| old | Gaussian LogPDF at 1,024 | 32 | 1.04 | 0 | 0 |
| old | Gaussian LogPDF at 1,024 | 64 | 1.02 | 0 | 0 |
| old | Gaussian LogPDF at 1,024 | 96 | 1.03 | 0 | 0 |
| old | Gaussian LogPDF at 1,024 | 128 | 1.03 | 0 | 0 |
| old | Gaussian LogPDF at 1,024 | 2112 | 1.02 | 0 | 0 |
| old | Gaussian LogPDF at 16,384 | 32 | 1.03 | 0 | 0 |
| old | Gaussian LogPDF at 16,384 | 64 | 1.03 | 0 | 0 |
| old | Gaussian LogPDF at 16,384 | 96 | 1.02 | 0 | 0 |
| old | Gaussian LogPDF at 16,384 | 128 | 1.02 | 0 | 0 |
| old | Gaussian LogPDF at 16,384 | 2112 | 1.03 | 0 | 0 |
| old | Laplace LogPDF at 1,024 | 32 | 1.16 | 0 | 2 |
| old | Laplace LogPDF at 1,024 | 64 | 1.12 | 0 | 0 |
| old | Laplace LogPDF at 1,024 | 96 | 1.19 | 0 | 6 |
| old | Laplace LogPDF at 1,024 | 128 | 1.04 | 0 | 0 |
| old | Laplace LogPDF at 1,024 | 2112 | 1.12 | 0 | 0 |
| old | Laplace LogPDF at 16,384 | 32 | 1.02 | 0 | 0 |
| old | Laplace LogPDF at 16,384 | 64 | 1.02 | 0 | 0 |
| old | Laplace LogPDF at 16,384 | 96 | 1.01 | 0 | 0 |
| old | Laplace LogPDF at 16,384 | 128 | 1.02 | 0 | 0 |
| old | Laplace LogPDF at 16,384 | 2112 | 1.00 | 0 | 0 |
| old | Uniform CDF at 1,024 | 32 | 1.10 | 0 | 0 |
| old | Uniform CDF at 1,024 | 64 | 1.02 | 0 | 0 |
| old | Uniform CDF at 1,024 | 96 | 1.12 | 0 | 0 |
| old | Uniform CDF at 1,024 | 128 | 1.05 | 0 | 0 |
| old | Uniform CDF at 1,024 | 2112 | 1.09 | 0 | 0 |
| old | Uniform CDF at 16,384 | 32 | 1.02 | 0 | 0 |
| old | Uniform CDF at 16,384 | 64 | 1.02 | 0 | 0 |
| old | Uniform CDF at 16,384 | 96 | 1.02 | 0 | 0 |
| old | Uniform CDF at 16,384 | 128 | 1.01 | 0 | 0 |
| old | Uniform CDF at 16,384 | 2112 | 1.02 | 0 | 0 |
| new | Gaussian LogPDF at 1,024 | 32 | 1.04 | 0 | 0 |
| new | Gaussian LogPDF at 1,024 | 64 | 1.13 | 0 | 0 |
| new | Gaussian LogPDF at 1,024 | 96 | 1.18 | 0 | 3 |
| new | Gaussian LogPDF at 1,024 | 128 | 1.12 | 0 | 0 |
| new | Gaussian LogPDF at 1,024 | 2112 | 1.14 | 0 | 0 |
| new | Gaussian LogPDF at 16,384 | 32 | 1.01 | 0 | 0 |
| new | Gaussian LogPDF at 16,384 | 64 | 1.01 | 0 | 0 |
| new | Gaussian LogPDF at 16,384 | 96 | 1.02 | 0 | 0 |
| new | Gaussian LogPDF at 16,384 | 128 | 1.02 | 0 | 0 |
| new | Gaussian LogPDF at 16,384 | 2112 | 1.01 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 32 | 1.08 | 0 | 1 |
| new | Laplace LogPDF at 1,024 | 64 | 1.12 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 96 | 1.17 | 0 | 4 |
| new | Laplace LogPDF at 1,024 | 128 | 1.10 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 2112 | 1.13 | 0 | 0 |
| new | Laplace LogPDF at 16,384 | 32 | 1.01 | 0 | 0 |
| new | Laplace LogPDF at 16,384 | 64 | 1.02 | 0 | 0 |
| new | Laplace LogPDF at 16,384 | 96 | 1.01 | 0 | 0 |
| new | Laplace LogPDF at 16,384 | 128 | 1.01 | 0 | 0 |
| new | Laplace LogPDF at 16,384 | 2112 | 1.02 | 0 | 0 |
| new | Uniform CDF at 1,024 | 32 | 1.10 | 0 | 0 |
| new | Uniform CDF at 1,024 | 64 | 1.10 | 0 | 0 |
| new | Uniform CDF at 1,024 | 96 | 1.10 | 0 | 0 |
| new | Uniform CDF at 1,024 | 128 | 1.07 | 0 | 0 |
| new | Uniform CDF at 1,024 | 2112 | 1.04 | 0 | 0 |
| new | Uniform CDF at 16,384 | 32 | 1.02 | 0 | 0 |
| new | Uniform CDF at 16,384 | 64 | 1.00 | 0 | 0 |
| new | Uniform CDF at 16,384 | 96 | 1.01 | 0 | 0 |
| new | Uniform CDF at 16,384 | 128 | 1.01 | 0 | 0 |
| new | Uniform CDF at 16,384 | 2112 | 1.02 | 0 | 0 |

The library does not work around F1 (decided 2026-12-28), so this is for the record.

## Slow cells

Slow: over 1.5 times the median. First a bare loop without a break, in blocks of about 1 ms; a spell is a run of slow blocks.

| Pass | blocks | spells | slow, ms | longest, ms |
|---|---|---|---|---|
| 1 | 34652 | 2 | 6 | 3 |
| 2 | 34726 | 0 | 0 | 0 |
| 3 | 34699 | 0 | 0 | 0 |
| 4 | 34709 | 2 | 11 | 7 |
| 5 | 34655 | 0 | 0 | 0 |

| Cell | buffers | cells | slow | slow throughout |
|---|---|---|---|---|
| 120 ms | fixed | 1250 | 0 | 0 |
| 120 ms | fresh | 1250 | 0 | 0 |
| 250 ms | fixed | 600 | 0 | 0 |
| 250 ms | fresh | 600 | 0 | 0 |
| 400 ms | fixed | 375 | 0 | 0 |
| 400 ms | fresh | 375 | 0 | 0 |

**The longest spell is 7 ms.** None filled a 0.25 s cell. A cell *slow throughout* is one the retake rule misses.

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 5 | 0 of 180 (0.0%) |
| align-old | 180 | 5 | 0 of 180 (0.0%) |
| blocking-new | 140 | 5 | 2 of 140 (1.4%) |
| blocking-old | 140 | 5 | 0 of 140 (0.0%) |
| spacings-new (half a page off) | 192 | 5 | 14 of 192 (7.3%) |
| spacings-old (half a page off) | 192 | 5 | 11 of 192 (5.7%) |
