# Step 4.4 check, Z (AVX-512)

Old ce9a9429, new 191386bc; 5 passes, 2026-12-28 19:44 to 2026-12-28 20:39. Blocks and the short first block are decided on K and I.

## F2: blocks of 1,024 against one call

Above 1, blocks are faster. The last column removes the cost of a public call per block, which the library's own loop would not pay (an estimate from the two block sizes).

| Row | whole, ns | gain | gain without the calls |
|---|---|---|---|
| Exponential LogPDF at 102,400 | 0.145 | 0.91 (0.91–0.91) | 0.98 (0.97–0.99) |
| Exponential LogPDF at 512,000 | 0.145 | 0.91 (0.90–0.92) | 0.98 (0.96–0.99) |
| Gaussian CDF at 102,400 | 4.661 | 1.01 (1.00–1.01) | 1.01 (1.00–1.01) |
| Gaussian CDF at 512,000 | 4.899 | 0.99 (0.99–0.99) | 0.99 (0.98–0.99) |
| Gaussian LogPDF at 102,400 | 0.131 | 0.88 (0.87–0.89) | 1.00 (0.98–1.00) |
| Gaussian LogPDF at 512,000 | 0.130 | 0.87 (0.83–0.88) | 1.00 (0.98–1.66) |
| Gaussian PDF at 102,400 | 0.789 | 0.97 (0.96–0.97) | 1.00 (1.00–1.01) |
| Gaussian PDF at 512,000 | 0.795 | 0.97 (0.96–1.01) | 1.01 (1.00–1.05) |
| HalfNormal PDF at 102,400 | 0.877 | 1.01 (1.01–1.01) | 1.03 (1.03–1.03) |
| HalfNormal PDF at 512,000 | 0.878 | 1.01 (0.98–1.04) | 1.03 (1.00–1.03) |
| Laplace LogPDF at 102,400 | 0.131 | 0.88 (0.87–0.88) | 1.00 (0.96–1.00) |
| Laplace LogPDF at 512,000 | 0.130 | 0.88 (0.87–0.89) | 1.01 (0.99–1.09) |
| LogNormal LogPDF at 102,400 | 0.804 | 1.00 (1.00–1.01) | 1.04 (1.04–1.04) |
| LogNormal LogPDF at 512,000 | 0.804 | 1.00 (1.00–1.01) | 1.04 (1.04–1.04) |
| Pareto LogPDF at 102,400 | 0.785 | 1.01 (1.01–1.02) | 1.06 (1.06–1.06) |
| Pareto LogPDF at 512,000 | 0.787 | 1.01 (1.01–1.06) | 1.06 (1.05–1.10) |
| StudentT LogPDF at 102,400 | 1.889 | 1.00 (0.99–1.00) | 1.00 (1.00–1.01) |
| StudentT LogPDF at 512,000 | 1.879 | 0.99 (0.98–1.00) | 0.99 (0.99–0.99) |
| Uniform CDF at 102,400 | 0.247 | 0.94 (0.94–0.95) | 1.01 (1.00–1.01) |
| Uniform CDF at 512,000 | 0.247 | 0.94 (0.94–0.94) | 1.00 (1.00–1.01) |

**No row gains over 1.10.** Blocks are not needed here.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 1.12 (1.12–1.13) | 1.27 (1.26–1.27) | 1.13 (1.12–1.13) |
| Exponential LogPDF at 4,096, 16 bytes off | 1.12 (1.12–1.13) | 1.26 (1.26–1.27) | 1.12 (1.12–1.12) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.13 (1.13–1.13) | 1.25 (1.24–1.25) | 1.10 (1.10–1.11) |
| Exponential LogPDF at 16,384, 16 bytes off | 1.13 (1.13–1.13) | 1.25 (1.24–1.25) | 1.10 (1.10–1.10) |
| Exponential LogPDF at 102,400, 8 bytes off | 1.08 (1.07–1.08) | 1.03 (1.00–1.05) | 0.96 (0.93–0.98) |
| Exponential LogPDF at 102,400, 16 bytes off | 1.08 (1.05–1.08) | 1.02 (1.01–1.02) | 0.94 (0.94–0.97) |
| Exponential PDF at 4,096, 8 bytes off | 1.06 (1.05–1.06) | 1.08 (1.07–1.08) | 1.02 (1.02–1.02) |
| Exponential PDF at 4,096, 16 bytes off | 1.05 (1.05–1.06) | 1.07 (1.07–1.08) | 1.02 (1.02–1.02) |
| Exponential PDF at 16,384, 8 bytes off | 1.06 (1.05–1.06) | 1.06 (1.05–1.06) | 1.00 (1.00–1.00) |
| Exponential PDF at 16,384, 16 bytes off | 1.06 (1.05–1.06) | 1.06 (1.05–1.06) | 1.00 (1.00–1.01) |
| Exponential PDF at 102,400, 8 bytes off | 1.03 (1.03–1.04) | 1.02 (1.01–1.04) | 0.98 (0.97–1.01) |
| Exponential PDF at 102,400, 16 bytes off | 1.03 (1.03–1.03) | 1.01 (1.00–1.01) | 0.97 (0.97–0.98) |
| Gaussian CDF at 4,096, 8 bytes off | 1.01 (1.01–1.02) | 1.02 (1.02–1.02) | 1.00 (1.00–1.01) |
| Gaussian CDF at 4,096, 16 bytes off | 1.01 (1.01–1.02) | 1.02 (1.02–1.02) | 1.00 (1.00–1.01) |
| Gaussian CDF at 16,384, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Gaussian CDF at 16,384, 16 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Gaussian CDF at 102,400, 8 bytes off | 1.01 (1.00–1.01) | 1.00 (0.99–1.01) | 0.99 (0.99–1.00) |
| Gaussian CDF at 102,400, 16 bytes off | 1.01 (1.00–1.02) | 1.00 (0.99–1.01) | 1.00 (0.99–1.00) |
| Gaussian LogPDF at 4,096, 8 bytes off | 1.03 (1.02–1.03) | 1.01 (1.01–1.01) | 0.98 (0.98–0.99) |
| Gaussian LogPDF at 4,096, 16 bytes off | 1.03 (1.02–1.03) | 1.01 (1.01–1.01) | 0.98 (0.98–0.99) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.02 (1.02–1.03) | 0.98 (0.98–0.99) | 0.96 (0.96–0.96) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.02 (1.02–1.02) | 0.98 (0.98–0.98) | 0.96 (0.96–0.96) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.08 (1.06–1.10) | 1.01 (0.99–1.05) | 0.93 (0.93–0.95) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.08 (1.04–1.09) | 1.01 (0.99–1.02) | 0.93 (0.93–0.98) |
| Gaussian PDF at 4,096, 8 bytes off | 1.04 (1.02–1.04) | 1.02 (1.01–1.02) | 0.99 (0.98–0.99) |
| Gaussian PDF at 4,096, 16 bytes off | 1.04 (1.02–1.04) | 1.02 (1.01–1.02) | 0.99 (0.98–0.99) |
| Gaussian PDF at 16,384, 8 bytes off | 1.05 (1.05–1.05) | 1.01 (1.01–1.01) | 0.96 (0.96–0.96) |
| Gaussian PDF at 16,384, 16 bytes off | 1.05 (1.05–1.05) | 1.01 (1.01–1.02) | 0.96 (0.96–0.97) |
| Gaussian PDF at 102,400, 8 bytes off | 1.06 (1.05–1.06) | 1.02 (1.01–1.02) | 0.96 (0.95–0.96) |
| Gaussian PDF at 102,400, 16 bytes off | 1.05 (1.05–1.06) | 1.01 (1.01–1.01) | 0.96 (0.95–0.96) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.08 (1.08–1.09) | 1.15 (1.15–1.15) | 1.06 (1.06–1.07) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.08 (1.08–1.09) | 1.15 (1.15–1.15) | 1.06 (1.06–1.07) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 1.09 (1.08–1.09) | 1.12 (1.12–1.13) | 1.04 (1.04–1.04) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.08 (1.08–1.09) | 1.12 (1.12–1.13) | 1.04 (1.04–1.04) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.18 (1.15–1.18) | 1.10 (1.07–1.12) | 0.94 (0.93–0.96) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 1.17 (1.12–1.18) | 1.09 (1.08–1.11) | 0.93 (0.93–0.97) |
| Laplace LogPDF at 4,096, 8 bytes off | 1.03 (1.02–1.03) | 1.01 (1.01–1.02) | 0.99 (0.98–0.99) |
| Laplace LogPDF at 4,096, 16 bytes off | 1.03 (1.02–1.04) | 1.01 (1.01–1.02) | 0.98 (0.98–1.00) |
| Laplace LogPDF at 16,384, 8 bytes off | 1.02 (1.02–1.03) | 0.98 (0.98–0.99) | 0.96 (0.96–0.96) |
| Laplace LogPDF at 16,384, 16 bytes off | 1.02 (1.02–1.03) | 0.98 (0.98–0.99) | 0.96 (0.96–0.96) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.09 (1.08–1.09) | 1.01 (1.01–1.01) | 0.93 (0.92–0.93) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.09 (1.07–1.09) | 1.01 (1.01–1.05) | 0.93 (0.93–0.98) |
| LogNormal LogPDF at 4,096, 8 bytes off | 1.01 (1.01–1.01) | 1.02 (1.02–1.02) | 1.01 (1.01–1.01) |
| LogNormal LogPDF at 4,096, 16 bytes off | 1.01 (1.01–1.01) | 1.02 (1.02–1.02) | 1.01 (1.00–1.01) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.01 (1.00–1.01) | 1.01 (1.00–1.01) | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.01 (1.00–1.01) | 1.01 (1.00–1.01) | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.01 (1.01–1.02) | 1.01 (1.00–1.01) | 0.99 (0.99–1.00) |
| LogNormal LogPDF at 102,400, 16 bytes off | 1.01 (1.01–1.01) | 1.01 (1.00–1.01) | 1.00 (0.99–1.00) |
| Logistic LogPDF at 4,096, 8 bytes off | 1.02 (0.88–1.03) | 1.01 (0.84–1.02) | 0.99 (0.95–0.99) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.02 (0.83–1.03) | 1.01 (0.79–1.02) | 0.99 (0.96–1.00) |
| Logistic LogPDF at 16,384, 8 bytes off | 1.02 (1.01–1.04) | 1.00 (0.94–1.01) | 0.98 (0.93–0.98) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.03 (0.98–1.03) | 1.01 (0.93–1.01) | 0.98 (0.93–0.98) |
| Logistic LogPDF at 102,400, 8 bytes off | 1.03 (1.01–1.04) | 1.01 (0.95–1.01) | 0.97 (0.93–0.98) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.03 (1.02–1.03) | 1.01 (0.95–1.01) | 0.98 (0.93–0.98) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) | 1.00 (1.00–1.00) |
| StudentT LogPDF at 4,096, 16 bytes off | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) | 1.00 (1.00–1.00) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.02 (1.02–1.02) | 1.01 (1.01–1.01) | 0.99 (0.99–1.00) |
| StudentT LogPDF at 16,384, 16 bytes off | 1.02 (1.02–1.02) | 1.01 (1.01–1.01) | 0.99 (0.99–1.00) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.02 (1.02–1.02) | 1.01 (1.01–1.01) | 0.99 (0.99–0.99) |
| StudentT LogPDF at 102,400, 16 bytes off | 1.02 (1.01–1.02) | 1.01 (1.01–1.01) | 0.99 (0.99–0.99) |
| Uniform CDF at 4,096, 8 bytes off | 1.00 (1.00–1.00) | 1.03 (1.02–1.03) | 1.02 (1.02–1.03) |
| Uniform CDF at 4,096, 16 bytes off | 1.00 (1.00–1.00) | 1.02 (1.02–1.03) | 1.02 (1.02–1.03) |
| Uniform CDF at 16,384, 8 bytes off | 1.00 (1.00–1.00) | 1.01 (1.01–1.01) | 1.01 (1.00–1.01) |
| Uniform CDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.01 (1.00–1.01) | 1.01 (1.00–1.01) |
| Uniform CDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Uniform CDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Uniform PDF at 4,096, 8 bytes off | 1.12 (1.11–1.12) | 1.11 (1.11–1.11) | 0.99 (0.99–0.99) |
| Uniform PDF at 4,096, 16 bytes off | 1.12 (1.12–1.12) | 1.11 (1.11–1.11) | 0.99 (0.99–0.99) |
| Uniform PDF at 16,384, 8 bytes off | 1.13 (1.12–1.13) | 1.08 (1.08–1.09) | 0.96 (0.96–0.96) |
| Uniform PDF at 16,384, 16 bytes off | 1.13 (1.13–1.13) | 1.08 (1.08–1.09) | 0.96 (0.96–0.96) |
| Uniform PDF at 102,400, 8 bytes off | 1.21 (1.19–1.23) | 1.09 (1.05–1.12) | 0.89 (0.88–0.93) |
| Uniform PDF at 102,400, 16 bytes off | 1.21 (1.19–1.24) | 1.07 (1.06–1.14) | 0.89 (0.88–0.92) |

Over 1.10 when off: 12 of 72 (16.7%). Brought to it or below by the head: HalfNormal LogPDF at 102,400, 8 bytes off, HalfNormal LogPDF at 102,400, 16 bytes off, Uniform PDF at 16,384, 8 bytes off, Uniform PDF at 16,384, 16 bytes off, Uniform PDF at 102,400, 8 bytes off, Uniform PDF at 102,400, 16 bytes off. Slower by over 3% with it: Exponential LogPDF at 4,096, 8 bytes off, Exponential LogPDF at 4,096, 16 bytes off, Exponential LogPDF at 16,384, 8 bytes off, Exponential LogPDF at 16,384, 16 bytes off, HalfNormal LogPDF at 4,096, 8 bytes off, HalfNormal LogPDF at 4,096, 16 bytes off, HalfNormal LogPDF at 16,384, 8 bytes off, HalfNormal LogPDF at 16,384, 16 bytes off.

**The short first block does not meet its limits**: no reason to build it here.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 1,024 | 0.113 | 0.113 | 1.00 (1.00–1.04) |
| Exponential LogPDF at 4,096 | 0.114 | 0.113 | 1.00 (0.99–1.01) |
| Exponential LogPDF at 32,768 | 0.107 | 0.106 | 1.00 (0.99–1.00) |
| Exponential LogPDF at 102,400 | 0.145 | 0.145 | 1.00 (1.00–1.00) |
| Exponential LogPDF at 512,000 | 0.157 | 0.145 | 1.00 (0.82–1.09) |
| Gaussian CDF at 1,024 | 3.339 | 3.320 | 0.99 (0.99–1.00) |
| Gaussian CDF at 4,096 | 3.467 | 3.396 | 0.98 (0.98–0.98) |
| Gaussian CDF at 32,768 | 3.439 | 3.376 | 0.98 (0.98–0.99) |
| Gaussian CDF at 102,400 | 4.677 | 4.661 | 1.00 (0.99–1.00) |
| Gaussian CDF at 512,000 | 4.973 | 4.899 | 0.99 (0.95–0.99) |
| Gaussian LogPDF at 1,024 | 0.259 | 0.072 | 0.28 (0.28–0.29) |
| Gaussian LogPDF at 4,096 | 0.295 | 0.118 | 0.40 (0.40–0.40) |
| Gaussian LogPDF at 32,768 | 0.286 | 0.113 | 0.39 (0.39–0.40) |
| Gaussian LogPDF at 102,400 | 0.313 | 0.131 | 0.42 (0.42–0.42) |
| Gaussian LogPDF at 512,000 | 0.344 | 0.130 | 0.39 (0.32–0.43) |
| Gaussian PDF at 1,024 | 0.872 | 0.741 | 0.85 (0.85–0.85) |
| Gaussian PDF at 4,096 | 0.896 | 0.772 | 0.86 (0.86–0.86) |
| Gaussian PDF at 32,768 | 0.884 | 0.766 | 0.87 (0.87–0.87) |
| Gaussian PDF at 102,400 | 0.913 | 0.789 | 0.86 (0.86–0.87) |
| Gaussian PDF at 512,000 | 0.949 | 0.795 | 0.84 (0.83–0.89) |
| HalfNormal PDF at 1,024 | 0.840 | 0.840 | 1.00 (1.00–1.01) |
| HalfNormal PDF at 4,096 | 0.836 | 0.836 | 1.00 (0.99–1.00) |
| HalfNormal PDF at 32,768 | 0.826 | 0.825 | 1.00 (1.00–1.00) |
| HalfNormal PDF at 102,400 | 0.877 | 0.877 | 1.00 (1.00–1.00) |
| HalfNormal PDF at 512,000 | 0.906 | 0.878 | 1.00 (0.94–1.03) |
| Laplace LogPDF at 1,024 | 0.075 | 0.075 | 1.01 (0.99–1.02) |
| Laplace LogPDF at 4,096 | 0.118 | 0.118 | 1.00 (0.99–1.00) |
| Laplace LogPDF at 32,768 | 0.113 | 0.113 | 1.00 (1.00–1.00) |
| Laplace LogPDF at 102,400 | 0.134 | 0.131 | 0.98 (0.98–0.98) |
| Laplace LogPDF at 512,000 | 0.142 | 0.130 | 0.96 (0.73–0.97) |
| LogNormal LogPDF at 1,024 | 0.797 | 0.797 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 4,096 | 0.806 | 0.807 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 32,768 | 0.800 | 0.800 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 102,400 | 0.804 | 0.804 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 512,000 | 0.806 | 0.804 | 1.00 (1.00–1.00) |
| Pareto LogPDF at 1,024 | 0.772 | 0.772 | 1.00 (1.00–1.00) |
| Pareto LogPDF at 4,096 | 0.757 | 0.757 | 1.00 (1.00–1.00) |
| Pareto LogPDF at 32,768 | 0.746 | 0.746 | 1.00 (1.00–1.00) |
| Pareto LogPDF at 102,400 | 0.786 | 0.785 | 1.00 (1.00–1.00) |
| Pareto LogPDF at 512,000 | 0.801 | 0.787 | 1.00 (0.97–1.01) |
| StudentT LogPDF at 1,024 | 1.958 | 1.813 | 0.93 (0.93–0.94) |
| StudentT LogPDF at 4,096 | 1.956 | 1.845 | 0.94 (0.94–0.94) |
| StudentT LogPDF at 32,768 | 1.942 | 1.836 | 0.95 (0.94–0.95) |
| StudentT LogPDF at 102,400 | 1.985 | 1.889 | 0.95 (0.95–0.96) |
| StudentT LogPDF at 512,000 | 2.041 | 1.879 | 0.92 (0.91–0.95) |
| Uniform CDF at 1,024 | 0.259 | 0.259 | 1.00 (1.00–1.00) |
| Uniform CDF at 4,096 | 0.249 | 0.249 | 1.00 (1.00–1.00) |
| Uniform CDF at 32,768 | 0.245 | 0.245 | 1.00 (1.00–1.00) |
| Uniform CDF at 102,400 | 0.246 | 0.247 | 1.00 (1.00–1.00) |
| Uniform CDF at 512,000 | 0.247 | 0.247 | 1.00 (0.99–1.01) |
| Exponential LogPDF at 16,384 | 0.107 | 0.108 | 1.00 (0.99–1.01) |
| Exponential PDF at 16,384 | 0.812 | 0.812 | 1.00 (1.00–1.00) |
| Gaussian CDF at 16,384 | 3.446 | 3.384 | 0.98 (0.98–0.98) |
| Gaussian LogPDF at 16,384 | 0.288 | 0.114 | 0.39 (0.39–0.39) |
| Gaussian PDF at 16,384 | 0.887 | 0.766 | 0.86 (0.86–0.87) |
| HalfNormal LogPDF at 16,384 | 0.122 | 0.122 | 1.00 (0.98–1.00) |
| Laplace LogPDF at 16,384 | 0.114 | 0.114 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 16,384 | 0.801 | 0.801 | 1.00 (1.00–1.01) |
| Logistic LogPDF at 16,384 | 1.634 | 1.498 | 0.92 (0.92–1.01) |
| StudentT LogPDF at 16,384 | 1.949 | 1.837 | 0.94 (0.94–0.94) |
| Uniform CDF at 16,384 | 0.246 | 0.246 | 1.00 (1.00–1.00) |
| Uniform PDF at 16,384 | 0.117 | 0.117 | 1.00 (0.93–1.01) |

**Loses more than 10%: none.**

## F1: each of 32 page spacings

Slow: over 1.15 times the median spacing of its pass. *Steady* spacings are slow in most passes, *stray* ones in fewer.

| Library | Row | bytes past | worst | steady | stray |
|---|---|---|---|---|---|
| old | Gaussian LogPDF at 1,024 | 32 | 1.06 | 0 | 2 |
| old | Gaussian LogPDF at 1,024 | 64 | 2.33 | 2 | 9 |
| old | Gaussian LogPDF at 1,024 | 96 | 1.75 | 2 | 9 |
| old | Gaussian LogPDF at 1,024 | 128 | 1.66 | 2 | 7 |
| old | Gaussian LogPDF at 1,024 | 2112 | 1.01 | 0 | 2 |
| old | Gaussian LogPDF at 16,384 | 32 | 1.01 | 0 | 0 |
| old | Gaussian LogPDF at 16,384 | 64 | 2.21 | 2 | 10 |
| old | Gaussian LogPDF at 16,384 | 96 | 1.61 | 2 | 10 |
| old | Gaussian LogPDF at 16,384 | 128 | 1.53 | 2 | 10 |
| old | Gaussian LogPDF at 16,384 | 2112 | 1.01 | 0 | 0 |
| old | Laplace LogPDF at 1,024 | 32 | 1.29 | 0 | 11 |
| old | Laplace LogPDF at 1,024 | 64 | 7.14 | 4 | 13 |
| old | Laplace LogPDF at 1,024 | 96 | 4.44 | 4 | 16 |
| old | Laplace LogPDF at 1,024 | 128 | 4.05 | 3 | 9 |
| old | Laplace LogPDF at 1,024 | 2112 | 1.03 | 0 | 2 |
| old | Laplace LogPDF at 16,384 | 32 | 1.01 | 0 | 0 |
| old | Laplace LogPDF at 16,384 | 64 | 5.05 | 2 | 10 |
| old | Laplace LogPDF at 16,384 | 96 | 3.17 | 2 | 10 |
| old | Laplace LogPDF at 16,384 | 128 | 2.80 | 2 | 10 |
| old | Laplace LogPDF at 16,384 | 2112 | 1.01 | 0 | 0 |
| old | Uniform CDF at 1,024 | 32 | 1.05 | 0 | 0 |
| old | Uniform CDF at 1,024 | 64 | 2.91 | 2 | 7 |
| old | Uniform CDF at 1,024 | 96 | 1.93 | 2 | 7 |
| old | Uniform CDF at 1,024 | 128 | 1.76 | 2 | 7 |
| old | Uniform CDF at 1,024 | 2112 | 1.00 | 0 | 0 |
| old | Uniform CDF at 16,384 | 32 | 1.01 | 0 | 0 |
| old | Uniform CDF at 16,384 | 64 | 3.11 | 2 | 10 |
| old | Uniform CDF at 16,384 | 96 | 2.02 | 2 | 10 |
| old | Uniform CDF at 16,384 | 128 | 1.83 | 2 | 10 |
| old | Uniform CDF at 16,384 | 2112 | 1.01 | 0 | 0 |
| new | Gaussian LogPDF at 1,024 | 32 | 1.17 | 0 | 8 |
| new | Gaussian LogPDF at 1,024 | 64 | 12.89 | 2 | 19 |
| new | Gaussian LogPDF at 1,024 | 96 | 7.47 | 2 | 18 |
| new | Gaussian LogPDF at 1,024 | 128 | 6.77 | 0 | 19 |
| new | Gaussian LogPDF at 1,024 | 2112 | 1.02 | 0 | 1 |
| new | Gaussian LogPDF at 16,384 | 32 | 1.01 | 0 | 4 |
| new | Gaussian LogPDF at 16,384 | 64 | 5.33 | 2 | 10 |
| new | Gaussian LogPDF at 16,384 | 96 | 3.29 | 2 | 10 |
| new | Gaussian LogPDF at 16,384 | 128 | 2.97 | 2 | 10 |
| new | Gaussian LogPDF at 16,384 | 2112 | 1.01 | 0 | 0 |
| new | Laplace LogPDF at 1,024 | 32 | 1.24 | 0 | 7 |
| new | Laplace LogPDF at 1,024 | 64 | 11.66 | 2 | 18 |
| new | Laplace LogPDF at 1,024 | 96 | 6.91 | 3 | 17 |
| new | Laplace LogPDF at 1,024 | 128 | 6.00 | 0 | 17 |
| new | Laplace LogPDF at 1,024 | 2112 | 1.26 | 0 | 5 |
| new | Laplace LogPDF at 16,384 | 32 | 1.01 | 0 | 0 |
| new | Laplace LogPDF at 16,384 | 64 | 5.06 | 2 | 10 |
| new | Laplace LogPDF at 16,384 | 96 | 3.17 | 2 | 10 |
| new | Laplace LogPDF at 16,384 | 128 | 2.80 | 2 | 10 |
| new | Laplace LogPDF at 16,384 | 2112 | 1.01 | 0 | 0 |
| new | Uniform CDF at 1,024 | 32 | 1.04 | 0 | 0 |
| new | Uniform CDF at 1,024 | 64 | 4.71 | 0 | 11 |
| new | Uniform CDF at 1,024 | 96 | 2.77 | 0 | 11 |
| new | Uniform CDF at 1,024 | 128 | 2.47 | 0 | 11 |
| new | Uniform CDF at 1,024 | 2112 | 1.01 | 0 | 0 |
| new | Uniform CDF at 16,384 | 32 | 1.01 | 0 | 0 |
| new | Uniform CDF at 16,384 | 64 | 3.11 | 2 | 10 |
| new | Uniform CDF at 16,384 | 96 | 2.02 | 2 | 10 |
| new | Uniform CDF at 16,384 | 128 | 1.84 | 2 | 10 |
| new | Uniform CDF at 16,384 | 2112 | 1.01 | 0 | 0 |

The library does not work around F1 (decided 2026-12-28), so this is for the record.

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 5 | 8 of 180 (4.4%) |
| align-old | 180 | 5 | 5 of 180 (2.8%) |
| blocking-new | 140 | 5 | 9 of 140 (6.4%) |
| blocking-old | 140 | 5 | 8 of 140 (5.7%) |
| spacings-new (half a page off) | 192 | 5 | 64 of 192 (33.3%) |
| spacings-old (half a page off) | 192 | 5 | 4 of 192 (2.1%) |
