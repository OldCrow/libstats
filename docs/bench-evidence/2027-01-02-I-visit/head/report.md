# Step 4.4 check, I (AVX)

Old 02acb4ab, new 7bd6c334; 5 passes, 2027-01-02 01:55 to 2027-01-02 03:17. Blocks and the short first block are decided on K and I.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 1.11 (1.10–1.11) | 1.13 (1.12–1.13) | 1.02 (1.01–1.02) |
| Exponential LogPDF at 4,096, 16 bytes off | 1.03 (1.03–1.04) | 1.05 (1.05–1.06) | 1.02 (1.02–1.02) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.12 (1.04–1.20) | 1.12 (1.04–1.20) | 1.00 (1.00–1.01) |
| Exponential LogPDF at 16,384, 16 bytes off | 1.04 (0.98–1.14) | 1.04 (0.98–1.14) | 1.00 (1.00–1.01) |
| Exponential LogPDF at 102,400, 8 bytes off | 1.06 (1.06–1.06) | 1.06 (1.06–1.06) | 1.00 (1.00–1.00) |
| Exponential LogPDF at 102,400, 16 bytes off | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) | 1.00 (1.00–1.00) |
| Exponential PDF at 4,096, 8 bytes off | 1.03 (1.03–1.03) | 1.03 (1.03–1.03) | 1.00 (1.00–1.00) |
| Exponential PDF at 4,096, 16 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Exponential PDF at 16,384, 8 bytes off | 1.03 (1.01–1.04) | 1.03 (1.01–1.04) | 1.00 (1.00–1.00) |
| Exponential PDF at 16,384, 16 bytes off | 1.01 (1.00–1.02) | 1.01 (1.00–1.02) | 1.00 (1.00–1.00) |
| Exponential PDF at 102,400, 8 bytes off | 1.02 (1.01–1.02) | 1.01 (1.01–1.02) | 1.00 (1.00–1.00) |
| Exponential PDF at 102,400, 16 bytes off | 1.01 (1.00–1.01) | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) |
| Gaussian CDF at 4,096, 8 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian CDF at 4,096, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) |
| Gaussian CDF at 16,384, 8 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian CDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian CDF at 102,400, 8 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian CDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian LogPDF at 4,096, 8 bytes off | 1.09 (1.09–1.10) | 1.11 (1.11–1.12) | 1.02 (1.02–1.02) |
| Gaussian LogPDF at 4,096, 16 bytes off | 1.06 (1.05–1.06) | 1.08 (1.07–1.09) | 1.02 (1.02–1.02) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.10 (1.04–1.18) | 1.10 (1.04–1.18) | 1.00 (1.00–1.01) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.06 (1.00–1.16) | 1.07 (1.01–1.16) | 1.01 (1.00–1.01) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.06 (1.06–1.06) | 1.06 (1.06–1.06) | 1.00 (1.00–1.00) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.03 (1.03–1.03) | 1.03 (1.03–1.03) | 1.00 (1.00–1.00) |
| Gaussian PDF at 4,096, 8 bytes off | 1.01 (1.01–1.01) | 1.02 (1.01–1.02) | 1.00 (1.00–1.00) |
| Gaussian PDF at 4,096, 16 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Gaussian PDF at 16,384, 8 bytes off | 1.01 (1.00–1.02) | 1.01 (1.00–1.02) | 1.00 (1.00–1.00) |
| Gaussian PDF at 16,384, 16 bytes off | 1.01 (1.00–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Gaussian PDF at 102,400, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.00–1.01) | 1.00 (1.00–1.00) |
| Gaussian PDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.13 (1.12–1.13) | 1.14 (1.14–1.15) | 1.01 (1.01–1.02) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.03 (1.02–1.03) | 1.05 (1.04–1.05) | 1.02 (1.01–1.02) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 1.13 (1.05–1.20) | 1.13 (1.06–1.21) | 1.00 (1.00–1.00) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.03 (0.97–1.12) | 1.04 (0.98–1.12) | 1.00 (1.00–1.01) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.07 (1.07–1.07) | 1.07 (1.07–1.07) | 1.00 (1.00–1.00) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) | 1.00 (1.00–1.00) |
| Laplace LogPDF at 4,096, 8 bytes off | 1.08 (1.08–1.09) | 1.11 (1.10–1.11) | 1.02 (1.02–1.02) |
| Laplace LogPDF at 4,096, 16 bytes off | 1.05 (1.05–1.06) | 1.08 (1.07–1.08) | 1.02 (1.02–1.02) |
| Laplace LogPDF at 16,384, 8 bytes off | 1.09 (1.03–1.16) | 1.09 (1.03–1.17) | 1.00 (1.00–1.00) |
| Laplace LogPDF at 16,384, 16 bytes off | 1.06 (1.00–1.15) | 1.06 (1.01–1.15) | 1.01 (1.00–1.01) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.06 (1.05–1.06) | 1.06 (1.05–1.06) | 1.00 (1.00–1.00) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.03 (1.03–1.03) | 1.03 (1.03–1.03) | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 4,096, 8 bytes off | 1.07 (1.07–1.07) | 1.03 (1.02–1.03) | 0.96 (0.96–0.96) |
| LogNormal LogPDF at 4,096, 16 bytes off | 1.05 (1.05–1.05) | 1.01 (1.01–1.01) | 0.97 (0.97–0.97) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.07 (1.07–1.07) | 1.03 (1.02–1.03) | 0.96 (0.96–0.96) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.05 (1.05–1.05) | 1.01 (1.01–1.01) | 0.96 (0.96–0.97) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.07 (1.07–1.07) | 1.02 (1.02–1.03) | 0.96 (0.96–0.96) |
| LogNormal LogPDF at 102,400, 16 bytes off | 1.05 (1.05–1.05) | 1.01 (1.01–1.01) | 0.96 (0.96–0.97) |
| Logistic LogPDF at 4,096, 8 bytes off | 1.08 (1.07–1.08) | 1.00 (1.00–1.01) | 0.93 (0.93–0.94) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.06 (1.05–1.06) | 1.00 (1.00–1.00) | 0.95 (0.95–0.95) |
| Logistic LogPDF at 16,384, 8 bytes off | 1.08 (1.08–1.08) | 1.00 (1.00–1.00) | 0.93 (0.93–0.93) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.06 (1.06–1.06) | 1.00 (1.00–1.01) | 0.95 (0.94–0.95) |
| Logistic LogPDF at 102,400, 8 bytes off | 1.08 (1.08–1.08) | 1.00 (1.00–1.00) | 0.93 (0.93–0.93) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.06 (1.05–1.06) | 1.00 (1.00–1.00) | 0.95 (0.94–0.95) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.02 (1.01–1.02) | 1.02 (1.02–1.02) | 1.00 (1.00–1.01) |
| StudentT LogPDF at 4,096, 16 bytes off | 1.02 (1.02–1.02) | 1.01 (1.01–1.01) | 0.99 (0.99–0.99) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.01 (1.00–1.02) | 1.02 (1.01–1.03) | 1.00 (1.00–1.00) |
| StudentT LogPDF at 16,384, 16 bytes off | 1.01 (1.01–1.02) | 1.01 (1.00–1.02) | 0.99 (0.99–0.99) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.02) | 1.00 (1.00–1.00) |
| StudentT LogPDF at 102,400, 16 bytes off | 1.01 (1.01–1.02) | 1.01 (1.00–1.01) | 1.00 (0.99–1.00) |
| Uniform CDF at 4,096, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Uniform CDF at 4,096, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Uniform CDF at 16,384, 8 bytes off | 1.01 (1.00–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Uniform CDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Uniform CDF at 102,400, 8 bytes off | 1.01 (1.00–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Uniform CDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Uniform PDF at 4,096, 8 bytes off | 1.11 (1.11–1.11) | 1.12 (1.12–1.13) | 1.02 (1.01–1.02) |
| Uniform PDF at 4,096, 16 bytes off | 1.02 (1.02–1.02) | 1.04 (1.03–1.04) | 1.02 (1.02–1.02) |
| Uniform PDF at 16,384, 8 bytes off | 1.12 (1.03–1.19) | 1.12 (1.04–1.20) | 1.00 (1.00–1.01) |
| Uniform PDF at 16,384, 16 bytes off | 1.03 (0.97–1.12) | 1.03 (0.97–1.13) | 1.00 (1.00–1.01) |
| Uniform PDF at 102,400, 8 bytes off | 1.06 (1.06–1.06) | 1.06 (1.06–1.06) | 1.00 (1.00–1.00) |
| Uniform PDF at 102,400, 16 bytes off | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) | 1.00 (1.00–1.00) |

Over 1.10 when off: 6 of 72 (8.3%). Brought to it or below by the head: none. Slower by over 3% with it: none.

**The short first block does not meet its limits**: no reason to build it here.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 16,384 | 0.487 | 0.444 | 0.89 (0.87–0.94) |
| Exponential PDF at 16,384 | 4.924 | 4.916 | 0.99 (0.97–1.00) |
| Gaussian CDF at 16,384 | 16.331 | 15.982 | 0.98 (0.96–0.98) |
| Gaussian LogPDF at 16,384 | 0.393 | 0.393 | 0.99 (0.96–1.06) |
| Gaussian PDF at 16,384 | 4.590 | 4.611 | 1.00 (0.97–1.01) |
| HalfNormal LogPDF at 16,384 | 0.497 | 0.472 | 0.92 (0.90–0.97) |
| Laplace LogPDF at 16,384 | 0.393 | 0.387 | 0.98 (0.94–1.04) |
| LogNormal LogPDF at 16,384 | 6.007 | 6.006 | 1.00 (0.98–1.00) |
| Logistic LogPDF at 16,384 | 10.307 | 10.343 | 1.00 (0.98–1.00) |
| StudentT LogPDF at 16,384 | 7.801 | 6.328 | 0.81 (0.80–0.82) |
| Uniform CDF at 16,384 | 2.025 | 2.035 | 1.01 (1.00–1.01) |
| Uniform PDF at 16,384 | 0.474 | 0.468 | 0.97 (0.93–1.01) |

**Loses more than 10%: none.**

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 5 | 0 of 180 (0.0%) |
| align-old | 180 | 5 | 0 of 180 (0.0%) |
| alignshort-new | 240 | 5 | 0 of 240 (0.0%) |
| alignshort-old | 240 | 5 | 9 of 240 (3.8%) |
