# Step 4.4 check, M (NEON)

Old 1b5d45f8, new 91e91746; 3 passes, 2026-12-29 21:37 to 2026-12-29 21:56. Blocks and the short first block are decided on K and I.

## F2: blocks of 1,024 against one call

Above 1, blocks are faster. The last column removes the cost of a public call per block, which the library's own loop would not pay (an estimate from the two block sizes).

| Row | whole, ns | gain | gain without the calls |
|---|---|---|---|
| Exponential LogPDF at 102,400 | 0.240 | 0.84 (0.83–0.85) | 0.96 (0.93–0.98) |
| Exponential LogPDF at 512,000 | 0.241 | 0.83 (0.82–0.84) | 0.94 (0.90–0.95) |
| Gaussian CDF at 102,400 | 4.496 | 0.99 (0.99–0.99) | 1.00 (1.00–1.01) |
| Gaussian CDF at 512,000 | 4.692 | 1.02 (1.02–1.02) | 1.04 (1.03–1.04) |
| Gaussian LogPDF at 102,400 | 0.180 | 0.79 (0.78–0.79) | 0.96 (0.93–0.96) |
| Gaussian LogPDF at 512,000 | 0.180 | 0.79 (0.78–0.79) | 0.96 (0.96–0.97) |
| Gaussian PDF at 102,400 | 1.298 | 0.93 (0.93–0.93) | 0.97 (0.96–0.97) |
| Gaussian PDF at 512,000 | 1.391 | 1.00 (1.00–1.00) | 1.05 (1.04–1.05) |
| HalfNormal PDF at 102,400 | 1.484 | 0.96 (0.96–0.96) | 0.99 (0.99–0.99) |
| HalfNormal PDF at 512,000 | 1.628 | 1.05 (1.04–1.05) | 1.08 (1.08–1.09) |
| Laplace LogPDF at 102,400 | 0.180 | 0.79 (0.79–0.81) | 0.96 (0.95–0.98) |
| Laplace LogPDF at 512,000 | 0.180 | 0.79 (0.78–0.80) | 0.97 (0.93–0.98) |
| LogNormal LogPDF at 102,400 | 2.093 | 1.00 (0.99–1.00) | 1.02 (1.01–1.02) |
| LogNormal LogPDF at 512,000 | 2.100 | 1.00 (1.00–1.01) | 1.04 (1.03–1.04) |
| Pareto LogPDF at 102,400 | 1.918 | 0.97 (0.96–0.98) | 1.00 (0.99–1.00) |
| Pareto LogPDF at 512,000 | 2.026 | 1.02 (1.01–1.02) | 1.06 (1.05–1.06) |
| StudentT LogPDF at 102,400 | 2.857 | 0.96 (0.96–0.97) | 0.97 (0.97–0.99) |
| StudentT LogPDF at 512,000 | 2.987 | 1.00 (0.99–1.00) | 1.02 (1.00–1.02) |
| Uniform CDF at 102,400 | 0.366 | 0.90 (0.89–0.90) | 0.97 (0.97–0.99) |
| Uniform CDF at 512,000 | 0.368 | 0.90 (0.86–0.90) | 0.98 (0.92–0.98) |

**No row gains over 1.10.** Blocks are not needed here.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 1.01 (1.00–1.01) | 1.04 (1.04–1.06) | 1.03 (1.03–1.05) |
| Exponential LogPDF at 4,096, 16 bytes off | 1.01 (1.00–1.02) | 1.03 (1.03–1.04) | 1.02 (1.02–1.02) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.01 (1.01–1.02) | 1.05 (1.04–1.05) | 1.04 (1.03–1.04) |
| Exponential LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.01 (1.01–1.01) | 1.01 (1.00–1.01) |
| Exponential LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.04 (1.04–1.04) | 1.04 (1.04–1.04) |
| Exponential LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Exponential PDF at 4,096, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Exponential PDF at 4,096, 16 bytes off | 1.00 (1.00–1.02) | 1.01 (1.00–1.01) | 1.01 (0.98–1.01) |
| Exponential PDF at 16,384, 8 bytes off | 1.02 (1.02–1.02) | 1.02 (1.01–1.02) | 0.99 (0.99–1.00) |
| Exponential PDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Exponential PDF at 102,400, 8 bytes off | 1.02 (1.02–1.02) | 1.01 (1.01–1.02) | 1.00 (1.00–1.00) |
| Exponential PDF at 102,400, 16 bytes off | 1.00 (0.99–1.00) | 1.00 (0.99–1.00) | 1.00 (1.00–1.00) |
| Gaussian CDF at 4,096, 8 bytes off | 0.99 (0.99–1.01) | 0.99 (0.99–1.03) | 1.00 (1.00–1.02) |
| Gaussian CDF at 4,096, 16 bytes off | 0.98 (0.98–1.01) | 0.98 (0.98–1.02) | 1.00 (1.00–1.02) |
| Gaussian CDF at 16,384, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.00–1.03) | 1.00 (1.00–1.02) |
| Gaussian CDF at 16,384, 16 bytes off | 1.01 (1.00–1.01) | 1.00 (1.00–1.02) | 1.00 (0.99–1.01) |
| Gaussian CDF at 102,400, 8 bytes off | 1.01 (1.00–1.01) | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) |
| Gaussian CDF at 102,400, 16 bytes off | 1.00 (0.99–1.00) | 1.00 (0.99–1.00) | 1.00 (0.99–1.00) |
| Gaussian LogPDF at 4,096, 8 bytes off | 1.01 (1.01–1.02) | 1.03 (1.03–1.03) | 1.02 (1.01–1.02) |
| Gaussian LogPDF at 4,096, 16 bytes off | 1.00 (1.00–1.01) | 1.03 (1.02–1.04) | 1.02 (1.02–1.03) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.00 (1.00–1.01) | 1.02 (1.02–1.03) | 1.02 (1.02–1.02) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.01 (1.01–1.02) | 1.01 (1.00–1.02) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian PDF at 4,096, 8 bytes off | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) | 0.99 (0.99–0.99) |
| Gaussian PDF at 4,096, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian PDF at 16,384, 8 bytes off | 0.93 (0.92–0.94) | 1.01 (1.01–1.02) | 1.09 (1.08–1.10) |
| Gaussian PDF at 16,384, 16 bytes off | 1.00 (0.99–1.00) | 1.00 (1.00–1.01) | 1.00 (1.00–1.01) |
| Gaussian PDF at 102,400, 8 bytes off | 1.02 (1.02–1.03) | 1.01 (1.00–1.01) | 0.98 (0.98–0.99) |
| Gaussian PDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.01 (1.00–1.01) | 1.03 (1.02–1.04) | 1.02 (1.02–1.03) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.01 (1.00–1.01) | 1.02 (1.01–1.03) | 1.01 (1.01–1.02) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 1.01 (1.01–1.01) | 1.03 (1.03–1.03) | 1.02 (1.02–1.02) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.01 (1.00–1.01) | 1.01 (1.00–1.01) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.03 (1.03–1.03) | 1.03 (1.03–1.03) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Laplace LogPDF at 4,096, 8 bytes off | 1.02 (1.02–1.02) | 1.03 (1.02–1.03) | 1.01 (1.00–1.01) |
| Laplace LogPDF at 4,096, 16 bytes off | 1.01 (1.00–1.01) | 1.04 (1.02–1.04) | 1.03 (1.01–1.04) |
| Laplace LogPDF at 16,384, 8 bytes off | 1.00 (1.00–1.00) | 1.03 (1.02–1.03) | 1.02 (1.02–1.02) |
| Laplace LogPDF at 16,384, 16 bytes off | 1.01 (1.00–1.01) | 1.01 (1.01–1.02) | 1.01 (1.00–1.01) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 4,096, 8 bytes off | 1.01 (1.00–1.01) | 1.01 (1.00–1.01) | 1.00 (0.99–1.00) |
| LogNormal LogPDF at 4,096, 16 bytes off | 0.99 (0.99–1.00) | 1.00 (1.00–1.00) | 1.01 (1.01–1.02) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.02 (1.00–1.02) | 1.02 (1.01–1.02) | 1.01 (1.00–1.01) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.01 (1.00–1.02) | 1.01 (1.00–1.02) | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.00 (0.99–1.00) | 1.01 (0.98–1.02) | 1.01 (1.00–1.02) |
| LogNormal LogPDF at 102,400, 16 bytes off | 1.00 (0.98–1.01) | 0.99 (0.98–1.00) | 1.00 (0.99–1.01) |
| Logistic LogPDF at 4,096, 8 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.01) | 1.00 (1.00–1.01) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.00 (1.00–1.01) | 1.00 (1.00–1.01) | 1.00 (1.00–1.01) |
| Logistic LogPDF at 16,384, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.00 (1.00–1.01) | 1.00 (0.99–1.00) |
| Logistic LogPDF at 102,400, 8 bytes off | 1.00 (0.99–1.00) | 1.01 (1.00–1.01) | 1.01 (1.01–1.02) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.01) | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.00 (1.00–1.01) | 1.00 (0.99–1.00) | 1.00 (1.00–1.00) |
| StudentT LogPDF at 4,096, 16 bytes off | 0.99 (0.99–1.00) | 0.99 (0.99–1.00) | 1.01 (1.00–1.01) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.02) | 1.00 (0.99–1.01) |
| StudentT LogPDF at 16,384, 16 bytes off | 0.99 (0.99–1.01) | 1.00 (0.99–1.01) | 1.00 (0.99–1.02) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.01 (1.01–1.02) | 1.01 (1.01–1.01) | 1.00 (0.99–1.00) |
| StudentT LogPDF at 102,400, 16 bytes off | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) | 1.00 (0.99–1.00) |
| Uniform CDF at 4,096, 8 bytes off | 1.01 (1.00–1.02) | 1.02 (1.00–1.03) | 1.01 (1.00–1.01) |
| Uniform CDF at 4,096, 16 bytes off | 1.00 (1.00–1.01) | 1.02 (1.01–1.03) | 1.01 (1.01–1.03) |
| Uniform CDF at 16,384, 8 bytes off | 1.00 (0.99–1.00) | 1.01 (1.00–1.01) | 1.01 (1.01–1.02) |
| Uniform CDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (0.99–1.01) | 1.00 (0.99–1.01) |
| Uniform CDF at 102,400, 8 bytes off | 0.99 (0.99–1.00) | 1.01 (1.00–1.01) | 1.01 (1.01–1.02) |
| Uniform CDF at 102,400, 16 bytes off | 1.00 (0.99–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.01) |
| Uniform PDF at 4,096, 8 bytes off | 1.00 (0.99–1.03) | 1.02 (1.02–1.03) | 1.02 (1.01–1.03) |
| Uniform PDF at 4,096, 16 bytes off | 1.01 (1.01–1.02) | 1.01 (1.01–1.03) | 1.01 (1.01–1.01) |
| Uniform PDF at 16,384, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (1.01–1.02) | 1.01 (1.01–1.01) |
| Uniform PDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.01 (1.00–1.01) | 1.01 (1.00–1.01) |
| Uniform PDF at 102,400, 8 bytes off | 1.00 (1.00–1.01) | 1.01 (1.01–1.01) | 1.01 (1.00–1.01) |
| Uniform PDF at 102,400, 16 bytes off | 1.00 (1.00–1.01) | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) |

Over 1.10 when off: 0 of 72 (0.0%). Brought to it or below by the head: none. Slower by over 3% with it: Exponential LogPDF at 4,096, 8 bytes off, Exponential LogPDF at 16,384, 8 bytes off, Exponential LogPDF at 102,400, 8 bytes off, Gaussian PDF at 16,384, 8 bytes off, HalfNormal LogPDF at 102,400, 8 bytes off.

**The short first block does not meet its limits**: no reason to build it here.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 1,024 | 0.680 | 0.263 | 0.39 (0.39–0.41) |
| Exponential LogPDF at 4,096 | 0.640 | 0.245 | 0.38 (0.38–0.39) |
| Exponential LogPDF at 32,768 | 0.647 | 0.241 | 0.38 (0.37–0.38) |
| Exponential LogPDF at 102,400 | 0.650 | 0.240 | 0.37 (0.37–0.38) |
| Exponential LogPDF at 512,000 | 0.716 | 0.241 | 0.34 (0.33–0.34) |
| Gaussian CDF at 1,024 | 3.487 | 3.279 | 0.94 (0.93–0.94) |
| Gaussian CDF at 4,096 | 3.591 | 3.430 | 0.95 (0.95–0.96) |
| Gaussian CDF at 32,768 | 4.529 | 4.340 | 0.95 (0.95–0.97) |
| Gaussian CDF at 102,400 | 4.691 | 4.496 | 0.96 (0.96–0.97) |
| Gaussian CDF at 512,000 | 4.964 | 4.692 | 0.95 (0.94–0.95) |
| Gaussian LogPDF at 1,024 | 0.721 | 0.208 | 0.29 (0.28–0.29) |
| Gaussian LogPDF at 4,096 | 0.657 | 0.187 | 0.28 (0.28–0.29) |
| Gaussian LogPDF at 32,768 | 0.702 | 0.181 | 0.26 (0.26–0.26) |
| Gaussian LogPDF at 102,400 | 0.700 | 0.180 | 0.26 (0.26–0.26) |
| Gaussian LogPDF at 512,000 | 0.895 | 0.180 | 0.20 (0.20–0.20) |
| Gaussian PDF at 1,024 | 1.701 | 1.359 | 0.80 (0.79–0.81) |
| Gaussian PDF at 4,096 | 1.608 | 1.302 | 0.81 (0.80–0.81) |
| Gaussian PDF at 32,768 | 1.661 | 1.299 | 0.78 (0.78–0.79) |
| Gaussian PDF at 102,400 | 1.655 | 1.298 | 0.78 (0.78–0.79) |
| Gaussian PDF at 512,000 | 1.884 | 1.391 | 0.74 (0.73–0.75) |
| HalfNormal PDF at 1,024 | 1.827 | 1.503 | 0.82 (0.82–0.85) |
| HalfNormal PDF at 4,096 | 1.763 | 1.475 | 0.84 (0.83–0.84) |
| HalfNormal PDF at 32,768 | 1.786 | 1.489 | 0.83 (0.83–0.84) |
| HalfNormal PDF at 102,400 | 1.789 | 1.484 | 0.83 (0.83–0.84) |
| HalfNormal PDF at 512,000 | 1.938 | 1.628 | 0.84 (0.83–0.85) |
| Laplace LogPDF at 1,024 | 1.213 | 0.207 | 0.17 (0.17–0.17) |
| Laplace LogPDF at 4,096 | 1.185 | 0.186 | 0.16 (0.16–0.16) |
| Laplace LogPDF at 32,768 | 1.196 | 0.181 | 0.15 (0.15–0.16) |
| Laplace LogPDF at 102,400 | 1.217 | 0.180 | 0.15 (0.15–0.15) |
| Laplace LogPDF at 512,000 | 1.336 | 0.180 | 0.13 (0.13–0.14) |
| LogNormal LogPDF at 1,024 | 2.882 | 2.072 | 0.71 (0.71–0.72) |
| LogNormal LogPDF at 4,096 | 2.963 | 2.064 | 0.70 (0.68–0.70) |
| LogNormal LogPDF at 32,768 | 3.009 | 2.099 | 0.70 (0.69–0.70) |
| LogNormal LogPDF at 102,400 | 3.015 | 2.093 | 0.69 (0.68–0.70) |
| LogNormal LogPDF at 512,000 | 3.027 | 2.100 | 0.69 (0.69–0.70) |
| Pareto LogPDF at 1,024 | 2.206 | 1.954 | 0.89 (0.88–0.89) |
| Pareto LogPDF at 4,096 | 2.171 | 1.920 | 0.88 (0.88–0.89) |
| Pareto LogPDF at 32,768 | 2.187 | 1.919 | 0.88 (0.86–0.88) |
| Pareto LogPDF at 102,400 | 2.182 | 1.918 | 0.88 (0.88–0.90) |
| Pareto LogPDF at 512,000 | 2.308 | 2.026 | 0.88 (0.88–0.89) |
| StudentT LogPDF at 1,024 | 3.309 | 2.895 | 0.87 (0.87–0.88) |
| StudentT LogPDF at 4,096 | 3.225 | 2.824 | 0.88 (0.87–0.88) |
| StudentT LogPDF at 32,768 | 3.292 | 2.868 | 0.87 (0.87–0.87) |
| StudentT LogPDF at 102,400 | 3.264 | 2.857 | 0.87 (0.87–0.88) |
| StudentT LogPDF at 512,000 | 3.545 | 2.987 | 0.84 (0.84–0.85) |
| Uniform CDF at 1,024 | 0.808 | 0.383 | 0.47 (0.47–0.48) |
| Uniform CDF at 4,096 | 0.790 | 0.370 | 0.47 (0.47–0.47) |
| Uniform CDF at 32,768 | 0.797 | 0.367 | 0.46 (0.46–0.46) |
| Uniform CDF at 102,400 | 0.794 | 0.366 | 0.46 (0.46–0.46) |
| Uniform CDF at 512,000 | 0.793 | 0.368 | 0.46 (0.46–0.47) |
| Exponential LogPDF at 16,384 | 0.640 | 0.244 | 0.38 (0.38–0.39) |
| Exponential PDF at 16,384 | 1.694 | 1.487 | 0.88 (0.88–0.89) |
| Gaussian CDF at 16,384 | 4.506 | 4.089 | 0.90 (0.90–0.91) |
| Gaussian LogPDF at 16,384 | 0.782 | 0.183 | 0.23 (0.23–0.24) |
| Gaussian PDF at 16,384 | 1.819 | 1.421 | 0.78 (0.76–0.78) |
| HalfNormal LogPDF at 16,384 | 0.894 | 0.286 | 0.32 (0.32–0.32) |
| Laplace LogPDF at 16,384 | 1.235 | 0.183 | 0.15 (0.15–0.15) |
| LogNormal LogPDF at 16,384 | 3.061 | 2.086 | 0.69 (0.68–0.69) |
| Logistic LogPDF at 16,384 | 4.562 | 3.321 | 0.73 (0.72–0.74) |
| StudentT LogPDF at 16,384 | 3.470 | 2.898 | 0.83 (0.83–0.84) |
| Uniform CDF at 16,384 | 0.788 | 0.373 | 0.47 (0.47–0.48) |
| Uniform PDF at 16,384 | 0.242 | 0.247 | 1.02 (1.01–1.02) |

**Loses more than 10%: none.**

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 3 | 0 of 180 (0.0%) |
| align-old | 180 | 3 | 0 of 180 (0.0%) |
| blocking-new | 140 | 3 | 0 of 140 (0.0%) |
| blocking-old | 140 | 3 | 0 of 140 (0.0%) |
