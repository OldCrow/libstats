## (A) PARALLEL / VECTORIZED, mean of 2 round(s); crossover at 1.25x

Even-split baseline: 2026-11-28-zen4-pool-proto\r1_gap_t12.csv, 2026-11-28-zen4-pool-proto\r2_gap_t12.csv

| Row | Gap | 4,096 | 10,000 | 15,000 | 25,000 | 50,000 | 100,000 | 200,000 | Crossover | Even split |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GammaCDF | busy 0 ms | 1.00 | 0.21 | 0.19 | 0.18 | 0.17 | 0.17 | 0.16 | 10,000 | 10,000 |
| GammaCDF | busy 2 ms | 1.00 | 0.21 | 0.21 | 0.20 | 0.19 | 0.18 | 0.17 | 10,000 | 10,000 |
| GammaCDF | busy 20 ms | 1.00 | 0.25 | 0.26 | 0.21 | 0.19 | 0.18 | 0.17 | 10,000 | 10,000 |
| GammaCDF | sleep 2 ms | 1.00 | 0.21 | 0.21 | 0.20 | 0.19 | 0.18 | 0.17 | 10,000 | - |
| GammaCDF | sleep 20 ms | 1.01 | 0.21 | 0.20 | 0.20 | 0.19 | 0.18 | 0.17 | 10,000 | - |
| LogNormal | busy 0 ms | 1.00 | 1.00 | 0.63 | 0.53 | 0.36 | 0.23 | 0.11 | 15,000 | 15,000 |
| LogNormal | busy 2 ms | 1.00 | 1.00 | 1.06 | 0.87 | 0.57 | 0.29 | 0.14 | 50,000 | 25,000 |
| LogNormal | busy 20 ms | 1.01 | 0.95 | 1.12 | 0.92 | 0.62 | 0.43 | 0.17 | 50,000 | 50,000 |
| LogNormal | sleep 2 ms | 1.06 | 1.01 | 1.01 | 0.52 | 0.43 | 0.31 | 0.23 | 25,000 | - |
| LogNormal | sleep 20 ms | 0.95 | 1.02 | 1.32 | 0.94 | 0.56 | 0.46 | 0.26 | 50,000 | - |
| Poisson | busy 0 ms | 1.00 | 0.38 | 0.32 | 0.25 | 0.19 | 0.17 | 0.17 | 10,000 | 10,000 |
| Poisson | busy 2 ms | 1.00 | 0.63 | 0.40 | 0.28 | 0.22 | 0.19 | 0.18 | 10,000 | 10,000 |
| Poisson | busy 20 ms | 0.99 | 0.60 | 0.53 | 0.39 | 0.26 | 0.21 | 0.19 | 10,000 | 12,500 |
| Poisson | sleep 2 ms | 1.01 | 0.59 | 0.48 | 0.28 | 0.20 | 0.18 | 0.19 | 10,000 | - |
| Poisson | sleep 20 ms | 0.94 | 0.54 | 0.38 | 0.27 | 0.20 | 0.18 | 0.18 | 10,000 | - |

Worst P/V: 1.32, LogNormal sleep 20 ms at 15,000.

## (B) Trace cells, mean of the rounds; earlier trace at 12 threads

Earlier trace: 2026-11-28-zen4-pool-split\trace\r1.txt, 2026-11-28-zen4-pool-split\trace\r2.txt

| Cell | Gap | ns/elem | Workers | Last start us | Last end us | Earlier ns/elem | Earlier workers | Earlier last start | Earlier last end |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GammaCDF 15,000 | 0 ms | 19.70 | 12.0 | 244 | 289 | 21.23 | 12.0 | 27 | 315 |
| GammaCDF 15,000 | 2 ms | 21.55 | 12.0 | 258 | 315 | 24.32 | 12.0 | 87 | 359 |
| GammaCDF 15,000 | 20 ms | 25.05 | 11.5 | 308 | 364 | 25.64 | 12.0 | 111 | 372 |
| GammaCDF 20,000 | 0 ms | 18.79 | 12.0 | 311 | 369 | 20.87 | 12.0 | 28 | 414 |
| GammaCDF 20,000 | 2 ms | 20.26 | 12.0 | 365 | 403 | 21.83 | 12.0 | 46 | 432 |
| GammaCDF 20,000 | 20 ms | 22.41 | 11.5 | 391 | 431 | 23.19 | 12.0 | 58 | 454 |
| LogNormal 10,000 | 0 ms | 1.26 | 9.5 | 9 | 10 | 2.63 | 6.0 | 22 | 25 |
| LogNormal 10,000 | 2 ms | 2.58 | 6.5 | 22 | 23 | 2.80 | 6.0 | 23 | 26 |
| LogNormal 10,000 | 20 ms | 4.51 | 6.0 | 39 | 41 | 5.25 | 5.5 | 40 | 46 |

## Stop conditions

- STOP: LogNormal sleep 20000 us at 15000: P/V 1.32 > 1.25 (mean, long gap)
