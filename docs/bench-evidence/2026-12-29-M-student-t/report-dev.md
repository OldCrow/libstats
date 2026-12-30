# Step 4.4 check, M (NEON)

Old 17ecdbb2, new 39b63720; 3 passes, 2026-12-30 00:08 to 2026-12-30 00:20. Blocks and the short first block are decided on K and I.

## F2: blocks of 1,024 against one call

Above 1, blocks are faster. The last column removes the cost of a public call per block, which the library's own loop would not pay (an estimate from the two block sizes).

| Row | whole, ns | gain | gain without the calls |
|---|---|---|---|
| Exponential LogPDF at 102,400 | 0.239 | 0.85 (0.85–0.85) | 1.01 (1.01–1.03) |
| Exponential LogPDF at 512,000 | 0.241 | 0.81 (0.80–0.81) | 0.88 (0.88–0.89) |
| Gaussian CDF at 102,400 | 4.513 | 0.98 (0.98–0.99) | 0.99 (0.97–1.01) |
| Gaussian CDF at 512,000 | 4.687 | 1.02 (1.02–1.04) | 1.05 (1.03–1.05) |
| Gaussian LogPDF at 102,400 | 0.180 | 0.76 (0.74–0.82) | 0.86 (0.85–1.00) |
| Gaussian LogPDF at 512,000 | 0.179 | 0.79 (0.79–0.79) | 0.97 (0.96–0.98) |
| Gaussian PDF at 102,400 | 1.300 | 0.94 (0.93–0.94) | 0.98 (0.97–0.98) |
| Gaussian PDF at 512,000 | 1.397 | 1.00 (1.00–1.00) | 1.05 (1.04–1.06) |
| HalfNormal PDF at 102,400 | 1.482 | 0.96 (0.96–0.96) | 0.99 (0.98–0.99) |
| HalfNormal PDF at 512,000 | 1.631 | 1.05 (1.05–1.05) | 1.09 (1.08–1.09) |
| Laplace LogPDF at 102,400 | 0.180 | 0.79 (0.77–0.82) | 1.01 (0.88–1.05) |
| Laplace LogPDF at 512,000 | 0.179 | 0.79 (0.79–0.79) | 0.97 (0.94–0.98) |
| LogNormal LogPDF at 102,400 | 2.093 | 1.01 (1.01–1.01) | 1.03 (1.02–1.03) |
| LogNormal LogPDF at 512,000 | 2.113 | 1.02 (1.01–1.02) | 1.04 (1.04–1.05) |
| Pareto LogPDF at 102,400 | 1.921 | 0.97 (0.97–0.98) | 0.99 (0.99–0.99) |
| Pareto LogPDF at 512,000 | 2.036 | 1.03 (1.03–1.04) | 1.05 (1.05–1.08) |
| StudentT LogPDF at 102,400 | 2.173 | 0.97 (0.97–0.97) | 0.98 (0.98–0.98) |
| StudentT LogPDF at 512,000 | 2.290 | 1.02 (1.01–1.02) | 1.03 (1.03–1.03) |
| Uniform CDF at 102,400 | 0.367 | 0.90 (0.89–0.90) | 0.98 (0.97–1.02) |
| Uniform CDF at 512,000 | 0.368 | 0.88 (0.87–0.88) | 0.93 (0.93–0.97) |

**No row gains over 1.10.** Blocks are not needed here.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 1,024 | 0.263 | 0.263 | 1.00 (1.00–1.00) |
| Exponential LogPDF at 4,096 | 0.245 | 0.245 | 1.00 (1.00–1.00) |
| Exponential LogPDF at 32,768 | 0.241 | 0.241 | 1.00 (1.00–1.00) |
| Exponential LogPDF at 102,400 | 0.240 | 0.239 | 1.00 (1.00–1.00) |
| Exponential LogPDF at 512,000 | 0.241 | 0.241 | 1.00 (1.00–1.00) |
| Gaussian CDF at 1,024 | 3.309 | 3.313 | 1.00 (0.99–1.00) |
| Gaussian CDF at 4,096 | 3.477 | 3.447 | 1.00 (0.99–1.00) |
| Gaussian CDF at 32,768 | 4.377 | 4.364 | 1.00 (0.98–1.01) |
| Gaussian CDF at 102,400 | 4.491 | 4.513 | 1.01 (0.98–1.01) |
| Gaussian CDF at 512,000 | 4.656 | 4.687 | 1.01 (1.00–1.02) |
| Gaussian LogPDF at 1,024 | 0.208 | 0.208 | 1.00 (1.00–1.00) |
| Gaussian LogPDF at 4,096 | 0.186 | 0.186 | 1.00 (1.00–1.03) |
| Gaussian LogPDF at 32,768 | 0.180 | 0.180 | 1.00 (0.99–1.01) |
| Gaussian LogPDF at 102,400 | 0.180 | 0.180 | 1.00 (1.00–1.00) |
| Gaussian LogPDF at 512,000 | 0.179 | 0.179 | 1.00 (1.00–1.00) |
| Gaussian PDF at 1,024 | 1.359 | 1.359 | 1.00 (0.99–1.00) |
| Gaussian PDF at 4,096 | 1.302 | 1.302 | 1.00 (1.00–1.01) |
| Gaussian PDF at 32,768 | 1.299 | 1.298 | 1.00 (0.99–1.00) |
| Gaussian PDF at 102,400 | 1.300 | 1.300 | 1.00 (1.00–1.00) |
| Gaussian PDF at 512,000 | 1.391 | 1.397 | 1.00 (1.00–1.01) |
| HalfNormal PDF at 1,024 | 1.503 | 1.502 | 1.00 (1.00–1.00) |
| HalfNormal PDF at 4,096 | 1.474 | 1.473 | 1.00 (1.00–1.00) |
| HalfNormal PDF at 32,768 | 1.487 | 1.487 | 1.00 (1.00–1.00) |
| HalfNormal PDF at 102,400 | 1.481 | 1.482 | 1.00 (1.00–1.00) |
| HalfNormal PDF at 512,000 | 1.629 | 1.631 | 1.00 (0.99–1.00) |
| Laplace LogPDF at 1,024 | 0.207 | 0.207 | 1.00 (1.00–1.00) |
| Laplace LogPDF at 4,096 | 0.186 | 0.186 | 1.00 (1.00–1.00) |
| Laplace LogPDF at 32,768 | 0.180 | 0.181 | 1.00 (1.00–1.01) |
| Laplace LogPDF at 102,400 | 0.180 | 0.180 | 1.00 (1.00–1.00) |
| Laplace LogPDF at 512,000 | 0.179 | 0.179 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 1,024 | 2.053 | 2.053 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 4,096 | 2.064 | 2.064 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 32,768 | 2.104 | 2.106 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 102,400 | 2.091 | 2.093 | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 512,000 | 2.114 | 2.113 | 1.00 (1.00–1.00) |
| Pareto LogPDF at 1,024 | 1.955 | 1.941 | 0.99 (0.99–0.99) |
| Pareto LogPDF at 4,096 | 1.920 | 1.916 | 1.00 (1.00–1.00) |
| Pareto LogPDF at 32,768 | 1.919 | 1.917 | 1.00 (1.00–1.00) |
| Pareto LogPDF at 102,400 | 1.919 | 1.921 | 1.00 (1.00–1.00) |
| Pareto LogPDF at 512,000 | 2.031 | 2.036 | 1.00 (1.00–1.02) |
| StudentT LogPDF at 1,024 | 2.911 | 2.204 | 0.76 (0.74–0.77) |
| StudentT LogPDF at 4,096 | 2.858 | 2.169 | 0.76 (0.76–0.76) |
| StudentT LogPDF at 32,768 | 2.871 | 2.179 | 0.76 (0.76–0.76) |
| StudentT LogPDF at 102,400 | 2.860 | 2.173 | 0.76 (0.76–0.76) |
| StudentT LogPDF at 512,000 | 3.003 | 2.290 | 0.76 (0.76–0.76) |
| Uniform CDF at 1,024 | 0.388 | 0.383 | 0.99 (0.99–1.00) |
| Uniform CDF at 4,096 | 0.371 | 0.371 | 1.00 (0.99–1.00) |
| Uniform CDF at 32,768 | 0.367 | 0.367 | 1.00 (1.00–1.00) |
| Uniform CDF at 102,400 | 0.366 | 0.367 | 1.00 (1.00–1.00) |
| Uniform CDF at 512,000 | 0.368 | 0.368 | 1.00 (1.00–1.00) |

**Loses more than 10%: none.**

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| blocking-new | 140 | 3 | 0 of 140 (0.0%) |
| blocking-old | 140 | 3 | 0 of 140 (0.0%) |
