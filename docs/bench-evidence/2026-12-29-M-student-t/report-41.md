# Step 4.4 check, M (NEON)

Old 1b5d45f8, new 39b63720; 3 passes, 2026-12-29 23:49 to 2026-12-30 00:08. Blocks and the short first block are decided on K and I.

## F2: blocks of 1,024 against one call

Above 1, blocks are faster. The last column removes the cost of a public call per block, which the library's own loop would not pay (an estimate from the two block sizes).

| Row | whole, ns | gain | gain without the calls |
|---|---|---|---|
| Exponential LogPDF at 102,400 | 0.239 | 0.83 (0.82–0.84) | 0.94 (0.93–0.98) |
| Exponential LogPDF at 512,000 | 0.241 | 0.83 (0.81–0.83) | 0.95 (0.89–0.95) |
| Gaussian CDF at 102,400 | 4.485 | 0.99 (0.98–0.99) | 1.00 (0.97–1.00) |
| Gaussian CDF at 512,000 | 4.680 | 1.02 (1.02–1.03) | 1.03 (1.02–1.04) |
| Gaussian LogPDF at 102,400 | 0.180 | 0.80 (0.77–0.82) | 0.99 (0.91–1.06) |
| Gaussian LogPDF at 512,000 | 0.179 | 0.78 (0.78–0.79) | 0.96 (0.95–0.97) |
| Gaussian PDF at 102,400 | 1.300 | 0.93 (0.93–0.94) | 0.98 (0.97–0.98) |
| Gaussian PDF at 512,000 | 1.396 | 1.01 (1.00–1.01) | 1.05 (1.05–1.06) |
| HalfNormal PDF at 102,400 | 1.483 | 0.96 (0.94–0.96) | 0.99 (0.98–0.99) |
| HalfNormal PDF at 512,000 | 1.639 | 1.06 (1.04–1.06) | 1.09 (1.09–1.09) |
| Laplace LogPDF at 102,400 | 0.180 | 0.79 (0.77–0.80) | 0.98 (0.96–1.01) |
| Laplace LogPDF at 512,000 | 0.179 | 0.79 (0.79–0.79) | 0.97 (0.97–0.99) |
| LogNormal LogPDF at 102,400 | 2.095 | 1.01 (1.01–1.01) | 1.03 (1.03–1.03) |
| LogNormal LogPDF at 512,000 | 2.115 | 1.02 (1.01–1.02) | 1.04 (1.04–1.05) |
| Pareto LogPDF at 102,400 | 1.919 | 0.97 (0.95–0.97) | 0.98 (0.98–0.99) |
| Pareto LogPDF at 512,000 | 2.035 | 1.02 (1.02–1.02) | 1.05 (1.04–1.05) |
| StudentT LogPDF at 102,400 | 2.172 | 0.97 (0.97–0.97) | 0.98 (0.98–0.98) |
| StudentT LogPDF at 512,000 | 2.294 | 1.02 (1.02–1.02) | 1.04 (1.03–1.04) |
| Uniform CDF at 102,400 | 0.366 | 0.89 (0.88–0.90) | 0.99 (0.94–1.00) |
| Uniform CDF at 512,000 | 0.368 | 0.88 (0.88–0.88) | 0.95 (0.94–0.97) |

**No row gains over 1.10.** Blocks are not needed here.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 1.01 (1.00–1.05) | 1.04 (1.04–1.04) | 1.03 (0.98–1.03) |
| Exponential LogPDF at 4,096, 16 bytes off | 1.00 (1.00–1.01) | 1.02 (1.02–1.03) | 1.02 (1.01–1.03) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.01 (1.01–1.02) | 1.04 (1.04–1.05) | 1.03 (1.03–1.03) |
| Exponential LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.01 (1.00–1.01) | 1.00 (0.99–1.00) |
| Exponential LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.04 (1.04–1.04) | 1.04 (1.04–1.04) |
| Exponential LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Exponential PDF at 4,096, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Exponential PDF at 4,096, 16 bytes off | 1.00 (1.00–1.00) | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) |
| Exponential PDF at 16,384, 8 bytes off | 1.03 (1.02–1.03) | 1.01 (1.01–1.02) | 0.99 (0.99–0.99) |
| Exponential PDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Exponential PDF at 102,400, 8 bytes off | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) | 1.00 (1.00–1.00) |
| Exponential PDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian CDF at 4,096, 8 bytes off | 1.00 (0.99–1.00) | 1.01 (1.00–1.01) | 1.00 (1.00–1.02) |
| Gaussian CDF at 4,096, 16 bytes off | 0.99 (0.95–1.00) | 0.98 (0.97–1.01) | 1.02 (0.99–1.02) |
| Gaussian CDF at 16,384, 8 bytes off | 1.01 (1.01–1.01) | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) |
| Gaussian CDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.00 (0.99–1.00) | 0.99 (0.98–1.00) |
| Gaussian CDF at 102,400, 8 bytes off | 1.01 (0.99–1.01) | 1.02 (0.99–1.03) | 1.01 (1.00–1.02) |
| Gaussian CDF at 102,400, 16 bytes off | 1.00 (0.98–1.02) | 1.00 (0.99–1.00) | 1.00 (0.99–1.00) |
| Gaussian LogPDF at 4,096, 8 bytes off | 1.05 (1.03–1.06) | 1.04 (1.03–1.06) | 1.01 (0.98–1.01) |
| Gaussian LogPDF at 4,096, 16 bytes off | 1.01 (1.01–1.01) | 1.03 (1.03–1.03) | 1.02 (1.01–1.02) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.01 (1.00–1.01) | 1.02 (1.02–1.02) | 1.01 (1.01–1.03) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.01 (1.01–1.01) | 1.01 (1.00–1.01) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian PDF at 4,096, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.00–1.01) | 0.99 (0.99–0.99) |
| Gaussian PDF at 4,096, 16 bytes off | 1.00 (0.99–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian PDF at 16,384, 8 bytes off | 0.95 (0.94–0.95) | 1.01 (1.01–1.01) | 1.07 (1.06–1.07) |
| Gaussian PDF at 16,384, 16 bytes off | 1.00 (1.00–1.02) | 1.00 (1.00–1.00) | 1.00 (0.99–1.00) |
| Gaussian PDF at 102,400, 8 bytes off | 1.03 (1.03–1.04) | 1.01 (1.01–1.01) | 0.98 (0.98–0.98) |
| Gaussian PDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.00 (0.97–1.01) | 1.03 (0.98–1.04) | 1.03 (1.02–1.03) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.00 (0.98–1.01) | 1.02 (0.98–1.03) | 1.02 (1.00–1.02) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 1.01 (1.00–1.01) | 1.04 (1.04–1.04) | 1.03 (1.03–1.04) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.01 (1.00–1.01) | 1.00 (1.00–1.00) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.01) | 1.03 (1.03–1.03) | 1.03 (1.03–1.03) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Laplace LogPDF at 4,096, 8 bytes off | 1.06 (1.01–1.07) | 1.03 (1.03–1.03) | 0.97 (0.96–1.01) |
| Laplace LogPDF at 4,096, 16 bytes off | 1.01 (1.00–1.01) | 1.02 (1.02–1.03) | 1.02 (1.02–1.02) |
| Laplace LogPDF at 16,384, 8 bytes off | 1.00 (1.00–1.01) | 1.03 (1.02–1.03) | 1.02 (1.01–1.02) |
| Laplace LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.01 (1.01–1.02) | 1.00 (1.00–1.01) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 4,096, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (1.00–1.01) | 1.00 (0.99–1.00) |
| LogNormal LogPDF at 4,096, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (0.99–1.00) | 1.00 (0.99–1.00) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (1.00–1.02) | 1.01 (1.00–1.01) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.00 (0.98–1.00) | 1.00 (0.99–1.00) | 1.00 (1.00–1.01) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.01) | 1.01 (1.01–1.02) | 1.01 (1.01–1.01) |
| LogNormal LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.01) | 1.00 (0.99–1.00) | 1.00 (0.98–1.00) |
| Logistic LogPDF at 4,096, 8 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Logistic LogPDF at 16,384, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (1.01–1.01) | 1.01 (1.01–1.02) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) |
| Logistic LogPDF at 102,400, 8 bytes off | 0.99 (0.99–1.00) | 1.00 (1.00–1.01) | 1.01 (1.01–1.01) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| StudentT LogPDF at 4,096, 16 bytes off | 1.00 (0.99–1.00) | 1.00 (1.00–1.01) | 1.00 (1.00–1.02) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.02 (1.02–1.02) | 1.01 (1.00–1.01) | 0.99 (0.99–0.99) |
| StudentT LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.01 (1.01–1.03) | 1.01 (1.00–1.02) | 0.99 (0.99–1.00) |
| StudentT LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.02) | 1.00 (0.99–1.02) | 1.00 (1.00–1.00) |
| Uniform CDF at 4,096, 8 bytes off | 1.00 (1.00–1.01) | 1.02 (1.01–1.04) | 1.01 (1.01–1.03) |
| Uniform CDF at 4,096, 16 bytes off | 1.01 (1.00–1.02) | 1.01 (1.01–1.03) | 1.01 (1.00–1.01) |
| Uniform CDF at 16,384, 8 bytes off | 1.00 (1.00–1.01) | 1.01 (1.00–1.03) | 1.01 (1.00–1.02) |
| Uniform CDF at 16,384, 16 bytes off | 1.00 (1.00–1.02) | 1.00 (1.00–1.03) | 1.00 (1.00–1.00) |
| Uniform CDF at 102,400, 8 bytes off | 1.00 (0.99–1.00) | 1.01 (1.01–1.02) | 1.01 (1.01–1.02) |
| Uniform CDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (0.99–1.00) | 1.00 (0.98–1.00) |
| Uniform PDF at 4,096, 8 bytes off | 1.01 (1.00–1.01) | 1.02 (1.02–1.02) | 1.01 (1.01–1.02) |
| Uniform PDF at 4,096, 16 bytes off | 1.01 (1.00–1.02) | 1.02 (1.02–1.02) | 1.02 (1.00–1.02) |
| Uniform PDF at 16,384, 8 bytes off | 1.00 (0.99–1.00) | 1.01 (1.00–1.01) | 1.01 (1.01–1.01) |
| Uniform PDF at 16,384, 16 bytes off | 1.00 (0.99–1.01) | 1.00 (1.00–1.02) | 1.01 (1.00–1.01) |
| Uniform PDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (1.00–1.01) | 1.01 (1.01–1.01) |
| Uniform PDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |

Over 1.10 when off: 0 of 72 (0.0%). Brought to it or below by the head: none. Slower by over 3% with it: Exponential LogPDF at 102,400, 8 bytes off, Gaussian PDF at 16,384, 8 bytes off, HalfNormal LogPDF at 16,384, 8 bytes off, HalfNormal LogPDF at 102,400, 8 bytes off.

**The short first block does not meet its limits**: no reason to build it here.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 1,024 | 0.677 | 0.263 | 0.39 (0.39–0.39) |
| Exponential LogPDF at 4,096 | 0.638 | 0.245 | 0.38 (0.38–0.38) |
| Exponential LogPDF at 32,768 | 0.649 | 0.241 | 0.37 (0.37–0.37) |
| Exponential LogPDF at 102,400 | 0.652 | 0.239 | 0.37 (0.36–0.37) |
| Exponential LogPDF at 512,000 | 0.717 | 0.241 | 0.34 (0.34–0.34) |
| Gaussian CDF at 1,024 | 3.481 | 3.311 | 0.95 (0.95–0.95) |
| Gaussian CDF at 4,096 | 3.606 | 3.473 | 0.96 (0.95–0.96) |
| Gaussian CDF at 32,768 | 4.551 | 4.344 | 0.95 (0.94–0.96) |
| Gaussian CDF at 102,400 | 4.663 | 4.485 | 0.96 (0.96–0.97) |
| Gaussian CDF at 512,000 | 4.938 | 4.680 | 0.95 (0.94–0.96) |
| Gaussian LogPDF at 1,024 | 0.726 | 0.208 | 0.29 (0.28–0.29) |
| Gaussian LogPDF at 4,096 | 0.657 | 0.186 | 0.28 (0.28–0.28) |
| Gaussian LogPDF at 32,768 | 0.704 | 0.180 | 0.26 (0.26–0.26) |
| Gaussian LogPDF at 102,400 | 0.702 | 0.180 | 0.26 (0.25–0.26) |
| Gaussian LogPDF at 512,000 | 0.889 | 0.179 | 0.20 (0.20–0.20) |
| Gaussian PDF at 1,024 | 1.714 | 1.359 | 0.79 (0.79–0.80) |
| Gaussian PDF at 4,096 | 1.613 | 1.302 | 0.81 (0.80–0.82) |
| Gaussian PDF at 32,768 | 1.662 | 1.300 | 0.78 (0.78–0.79) |
| Gaussian PDF at 102,400 | 1.652 | 1.300 | 0.79 (0.79–0.79) |
| Gaussian PDF at 512,000 | 1.875 | 1.396 | 0.75 (0.74–0.75) |
| HalfNormal PDF at 1,024 | 1.859 | 1.503 | 0.81 (0.81–0.83) |
| HalfNormal PDF at 4,096 | 1.769 | 1.473 | 0.83 (0.82–0.84) |
| HalfNormal PDF at 32,768 | 1.795 | 1.487 | 0.83 (0.83–0.83) |
| HalfNormal PDF at 102,400 | 1.789 | 1.483 | 0.83 (0.83–0.83) |
| HalfNormal PDF at 512,000 | 1.946 | 1.639 | 0.84 (0.84–0.84) |
| Laplace LogPDF at 1,024 | 1.211 | 0.207 | 0.17 (0.17–0.17) |
| Laplace LogPDF at 4,096 | 1.185 | 0.186 | 0.16 (0.16–0.16) |
| Laplace LogPDF at 32,768 | 1.199 | 0.181 | 0.15 (0.15–0.15) |
| Laplace LogPDF at 102,400 | 1.225 | 0.180 | 0.15 (0.15–0.15) |
| Laplace LogPDF at 512,000 | 1.329 | 0.179 | 0.13 (0.13–0.13) |
| LogNormal LogPDF at 1,024 | 2.875 | 2.053 | 0.71 (0.70–0.71) |
| LogNormal LogPDF at 4,096 | 2.959 | 2.064 | 0.70 (0.69–0.70) |
| LogNormal LogPDF at 32,768 | 3.052 | 2.109 | 0.69 (0.69–0.70) |
| LogNormal LogPDF at 102,400 | 3.044 | 2.095 | 0.69 (0.69–0.69) |
| LogNormal LogPDF at 512,000 | 3.072 | 2.115 | 0.69 (0.69–0.70) |
| Pareto LogPDF at 1,024 | 2.230 | 1.942 | 0.87 (0.87–0.88) |
| Pareto LogPDF at 4,096 | 2.177 | 1.918 | 0.90 (0.88–0.92) |
| Pareto LogPDF at 32,768 | 2.182 | 1.924 | 0.88 (0.88–0.91) |
| Pareto LogPDF at 102,400 | 2.184 | 1.919 | 0.88 (0.88–0.88) |
| Pareto LogPDF at 512,000 | 2.312 | 2.035 | 0.88 (0.88–0.88) |
| StudentT LogPDF at 1,024 | 3.352 | 2.204 | 0.66 (0.66–0.67) |
| StudentT LogPDF at 4,096 | 3.200 | 2.169 | 0.68 (0.67–0.68) |
| StudentT LogPDF at 32,768 | 3.296 | 2.179 | 0.66 (0.66–0.67) |
| StudentT LogPDF at 102,400 | 3.294 | 2.172 | 0.66 (0.66–0.67) |
| StudentT LogPDF at 512,000 | 3.563 | 2.294 | 0.64 (0.64–0.65) |
| Uniform CDF at 1,024 | 0.806 | 0.388 | 0.48 (0.48–0.48) |
| Uniform CDF at 4,096 | 0.786 | 0.371 | 0.47 (0.47–0.47) |
| Uniform CDF at 32,768 | 0.794 | 0.367 | 0.46 (0.46–0.47) |
| Uniform CDF at 102,400 | 0.795 | 0.366 | 0.46 (0.45–0.46) |
| Uniform CDF at 512,000 | 0.795 | 0.368 | 0.46 (0.46–0.46) |
| Exponential LogPDF at 16,384 | 0.633 | 0.243 | 0.38 (0.38–0.39) |
| Exponential PDF at 16,384 | 1.689 | 1.483 | 0.88 (0.88–0.89) |
| Gaussian CDF at 16,384 | 4.514 | 4.119 | 0.92 (0.91–0.92) |
| Gaussian LogPDF at 16,384 | 0.813 | 0.183 | 0.23 (0.22–0.23) |
| Gaussian PDF at 16,384 | 1.833 | 1.400 | 0.76 (0.76–0.76) |
| HalfNormal LogPDF at 16,384 | 0.900 | 0.286 | 0.32 (0.32–0.32) |
| Laplace LogPDF at 16,384 | 1.293 | 0.183 | 0.14 (0.14–0.14) |
| LogNormal LogPDF at 16,384 | 3.019 | 2.141 | 0.71 (0.70–0.71) |
| Logistic LogPDF at 16,384 | 4.550 | 3.329 | 0.73 (0.73–0.73) |
| StudentT LogPDF at 16,384 | 3.508 | 2.203 | 0.63 (0.62–0.63) |
| Uniform CDF at 16,384 | 0.785 | 0.374 | 0.48 (0.47–0.48) |
| Uniform PDF at 16,384 | 0.243 | 0.248 | 1.02 (1.01–1.02) |

**Loses more than 10%: none.**

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 3 | 0 of 180 (0.0%) |
| align-old | 180 | 3 | 0 of 180 (0.0%) |
| blocking-new | 140 | 3 | 0 of 140 (0.0%) |
| blocking-old | 140 | 3 | 0 of 140 (0.0%) |
