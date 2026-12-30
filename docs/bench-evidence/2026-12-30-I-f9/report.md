# Step 4.4 check, I (AVX)

Old 02acb4ab, new e1f4bd0c; 5 passes, 2026-12-30 13:18 to 2026-12-30 13:59. Blocks and the short first block are decided on K and I.

## F9: output off a 32-byte boundary

Each against the aligned output; `head` makes a short first call.

| Row | off | off, with head | head against off |
|---|---|---|---|
| Exponential LogPDF at 4,096, 8 bytes off | 1.30 (1.29–1.30) | 1.31 (1.30–1.31) | 1.01 (1.01–1.01) |
| Exponential LogPDF at 4,096, 16 bytes off | 1.09 (1.08–1.09) | 1.10 (1.10–1.10) | 1.02 (1.01–1.02) |
| Exponential LogPDF at 16,384, 8 bytes off | 1.22 (1.18–1.25) | 1.23 (1.18–1.25) | 1.00 (1.00–1.00) |
| Exponential LogPDF at 16,384, 16 bytes off | 1.06 (1.01–1.07) | 1.07 (1.01–1.08) | 1.00 (1.00–1.01) |
| Exponential LogPDF at 102,400, 8 bytes off | 1.12 (1.12–1.12) | 1.12 (1.12–1.12) | 1.00 (1.00–1.00) |
| Exponential LogPDF at 102,400, 16 bytes off | 1.04 (1.03–1.04) | 1.04 (1.03–1.04) | 1.00 (1.00–1.00) |
| Exponential PDF at 4,096, 8 bytes off | 1.04 (1.04–1.04) | 1.05 (1.04–1.05) | 1.00 (1.00–1.00) |
| Exponential PDF at 4,096, 16 bytes off | 1.01 (1.01–1.01) | 1.02 (1.01–1.02) | 1.00 (1.00–1.00) |
| Exponential PDF at 16,384, 8 bytes off | 1.03 (1.03–1.04) | 1.04 (1.03–1.04) | 1.00 (1.00–1.00) |
| Exponential PDF at 16,384, 16 bytes off | 1.01 (1.00–1.01) | 1.01 (1.00–1.01) | 1.00 (1.00–1.00) |
| Exponential PDF at 102,400, 8 bytes off | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) | 1.00 (1.00–1.00) |
| Exponential PDF at 102,400, 16 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Gaussian CDF at 4,096, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (0.99–1.00) |
| Gaussian CDF at 4,096, 16 bytes off | 1.00 (1.00–1.01) | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) |
| Gaussian CDF at 16,384, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.00–1.01) | 1.00 (0.99–1.00) |
| Gaussian CDF at 16,384, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Gaussian CDF at 102,400, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.00–1.01) | 1.00 (0.99–1.00) |
| Gaussian CDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (0.99–1.00) | 1.00 (0.99–1.00) |
| Gaussian LogPDF at 4,096, 8 bytes off | 1.09 (1.09–1.11) | 1.11 (1.11–1.13) | 1.02 (1.01–1.02) |
| Gaussian LogPDF at 4,096, 16 bytes off | 1.06 (1.06–1.07) | 1.08 (1.08–1.09) | 1.02 (1.02–1.02) |
| Gaussian LogPDF at 16,384, 8 bytes off | 1.07 (1.02–1.08) | 1.07 (1.02–1.08) | 1.00 (1.00–1.01) |
| Gaussian LogPDF at 16,384, 16 bytes off | 1.04 (0.99–1.06) | 1.04 (1.00–1.06) | 1.00 (1.00–1.01) |
| Gaussian LogPDF at 102,400, 8 bytes off | 1.06 (1.05–1.06) | 1.06 (1.06–1.06) | 1.00 (1.00–1.00) |
| Gaussian LogPDF at 102,400, 16 bytes off | 1.03 (1.03–1.03) | 1.03 (1.03–1.03) | 1.00 (1.00–1.00) |
| Gaussian PDF at 4,096, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.02) | 1.00 (1.00–1.01) |
| Gaussian PDF at 4,096, 16 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Gaussian PDF at 16,384, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Gaussian PDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.01 (1.00–1.01) | 1.00 (1.00–1.00) |
| Gaussian PDF at 102,400, 8 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Gaussian PDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| HalfNormal LogPDF at 4,096, 8 bytes off | 1.32 (1.31–1.32) | 1.33 (1.32–1.33) | 1.01 (1.01–1.01) |
| HalfNormal LogPDF at 4,096, 16 bytes off | 1.09 (1.08–1.09) | 1.10 (1.10–1.11) | 1.02 (1.01–1.02) |
| HalfNormal LogPDF at 16,384, 8 bytes off | 1.25 (1.20–1.27) | 1.26 (1.21–1.28) | 1.00 (1.00–1.01) |
| HalfNormal LogPDF at 16,384, 16 bytes off | 1.07 (1.02–1.09) | 1.07 (1.02–1.09) | 1.00 (1.00–1.01) |
| HalfNormal LogPDF at 102,400, 8 bytes off | 1.15 (1.14–1.15) | 1.15 (1.14–1.15) | 1.00 (1.00–1.00) |
| HalfNormal LogPDF at 102,400, 16 bytes off | 1.04 (1.04–1.04) | 1.04 (1.04–1.04) | 1.00 (1.00–1.00) |
| Laplace LogPDF at 4,096, 8 bytes off | 1.08 (1.08–1.10) | 1.10 (1.09–1.11) | 1.02 (1.01–1.02) |
| Laplace LogPDF at 4,096, 16 bytes off | 1.06 (1.05–1.07) | 1.08 (1.07–1.08) | 1.02 (1.02–1.02) |
| Laplace LogPDF at 16,384, 8 bytes off | 1.06 (1.01–1.07) | 1.06 (1.02–1.07) | 1.00 (1.00–1.01) |
| Laplace LogPDF at 16,384, 16 bytes off | 1.04 (0.99–1.06) | 1.04 (1.00–1.06) | 1.00 (1.00–1.01) |
| Laplace LogPDF at 102,400, 8 bytes off | 1.06 (1.05–1.06) | 1.06 (1.05–1.06) | 1.00 (1.00–1.00) |
| Laplace LogPDF at 102,400, 16 bytes off | 1.03 (1.02–1.03) | 1.03 (1.02–1.03) | 1.00 (1.00–1.00) |
| LogNormal LogPDF at 4,096, 8 bytes off | 1.07 (1.07–1.07) | 1.03 (1.03–1.03) | 0.96 (0.96–0.96) |
| LogNormal LogPDF at 4,096, 16 bytes off | 1.05 (1.05–1.05) | 1.02 (1.02–1.02) | 0.97 (0.97–0.97) |
| LogNormal LogPDF at 16,384, 8 bytes off | 1.07 (1.07–1.07) | 1.02 (1.02–1.03) | 0.96 (0.96–0.96) |
| LogNormal LogPDF at 16,384, 16 bytes off | 1.05 (1.05–1.05) | 1.02 (1.02–1.02) | 0.97 (0.97–0.97) |
| LogNormal LogPDF at 102,400, 8 bytes off | 1.07 (1.07–1.07) | 1.02 (1.02–1.02) | 0.96 (0.96–0.96) |
| LogNormal LogPDF at 102,400, 16 bytes off | 1.05 (1.05–1.05) | 1.02 (1.01–1.02) | 0.97 (0.97–0.97) |
| Logistic LogPDF at 4,096, 8 bytes off | 1.08 (1.08–1.08) | 1.00 (1.00–1.00) | 0.93 (0.93–0.93) |
| Logistic LogPDF at 4,096, 16 bytes off | 1.06 (1.06–1.06) | 1.00 (1.00–1.01) | 0.95 (0.95–0.95) |
| Logistic LogPDF at 16,384, 8 bytes off | 1.08 (1.08–1.08) | 1.00 (1.00–1.00) | 0.93 (0.93–0.93) |
| Logistic LogPDF at 16,384, 16 bytes off | 1.06 (1.06–1.06) | 1.00 (1.00–1.00) | 0.95 (0.95–0.95) |
| Logistic LogPDF at 102,400, 8 bytes off | 1.08 (1.08–1.08) | 1.00 (1.00–1.00) | 0.93 (0.93–0.93) |
| Logistic LogPDF at 102,400, 16 bytes off | 1.06 (1.06–1.06) | 1.00 (1.00–1.00) | 0.95 (0.94–0.95) |
| StudentT LogPDF at 4,096, 8 bytes off | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) | 0.99 (0.99–0.99) |
| StudentT LogPDF at 4,096, 16 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| StudentT LogPDF at 16,384, 8 bytes off | 1.02 (1.01–1.02) | 1.01 (1.01–1.02) | 1.00 (0.99–1.00) |
| StudentT LogPDF at 16,384, 16 bytes off | 1.01 (1.00–1.01) | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) |
| StudentT LogPDF at 102,400, 8 bytes off | 1.02 (1.01–1.02) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| StudentT LogPDF at 102,400, 16 bytes off | 1.01 (1.01–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Uniform CDF at 4,096, 8 bytes off | 1.01 (1.00–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Uniform CDF at 4,096, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Uniform CDF at 16,384, 8 bytes off | 1.01 (1.00–1.01) | 1.01 (1.01–1.01) | 1.00 (1.00–1.00) |
| Uniform CDF at 16,384, 16 bytes off | 1.00 (1.00–1.01) | 1.00 (1.00–1.01) | 1.00 (1.00–1.00) |
| Uniform CDF at 102,400, 8 bytes off | 1.00 (1.00–1.01) | 1.01 (1.00–1.01) | 1.00 (1.00–1.00) |
| Uniform CDF at 102,400, 16 bytes off | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) |
| Uniform PDF at 4,096, 8 bytes off | 1.10 (1.10–1.11) | 1.12 (1.11–1.13) | 1.01 (1.01–1.02) |
| Uniform PDF at 4,096, 16 bytes off | 1.02 (1.02–1.02) | 1.03 (1.03–1.04) | 1.02 (1.01–1.02) |
| Uniform PDF at 16,384, 8 bytes off | 1.08 (1.03–1.09) | 1.08 (1.04–1.10) | 1.00 (1.00–1.01) |
| Uniform PDF at 16,384, 16 bytes off | 1.01 (0.96–1.02) | 1.01 (0.96–1.03) | 1.00 (1.00–1.01) |
| Uniform PDF at 102,400, 8 bytes off | 1.06 (1.06–1.06) | 1.06 (1.06–1.06) | 1.00 (1.00–1.00) |
| Uniform PDF at 102,400, 16 bytes off | 1.02 (1.02–1.02) | 1.02 (1.02–1.02) | 1.00 (1.00–1.00) |

Over 1.10 when off: 7 of 72 (9.7%). Brought to it or below by the head: none. Slower by over 3% with it: none.

**The short first block does not meet its limits**: no reason to build it here.

## New against old

New time over old, one call, aligned output. Below 1 is a gain.

| Row | old, ns | new, ns | new / old |
|---|---|---|---|
| Exponential LogPDF at 16,384 | 0.491 | 0.495 | 1.01 (1.00–1.02) |
| Exponential PDF at 16,384 | 4.924 | 4.944 | 1.00 (1.00–1.03) |
| Gaussian CDF at 16,384 | 16.310 | 16.346 | 1.00 (1.00–1.04) |
| Gaussian LogPDF at 16,384 | 0.399 | 0.395 | 1.01 (0.98–1.02) |
| Gaussian PDF at 16,384 | 4.582 | 4.594 | 1.00 (1.00–1.03) |
| HalfNormal LogPDF at 16,384 | 0.502 | 0.496 | 0.99 (0.98–1.00) |
| Laplace LogPDF at 16,384 | 0.398 | 0.389 | 0.99 (0.97–1.00) |
| LogNormal LogPDF at 16,384 | 6.007 | 6.003 | 1.00 (1.00–1.02) |
| Logistic LogPDF at 16,384 | 10.284 | 10.336 | 1.00 (1.00–1.04) |
| StudentT LogPDF at 16,384 | 7.802 | 7.832 | 1.00 (1.00–1.03) |
| Uniform CDF at 16,384 | 2.025 | 2.035 | 1.00 (1.00–1.01) |
| Uniform PDF at 16,384 | 0.482 | 0.467 | 0.98 (0.97–0.99) |

**Loses more than 10%: none.**

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| align-new | 180 | 5 | 0 of 180 (0.0%) |
| align-old | 180 | 5 | 0 of 180 (0.0%) |
