## (A) PARALLEL / VECTORIZED, mean of 2 round(s); crossover at 1.25x

Even-split baseline: 2026-11-28-zen4-pool-proto\r1_gap_t12.csv, 2026-11-28-zen4-pool-proto\r2_gap_t12.csv

| Row | Gap | 4,096 | 10,000 | 15,000 | 25,000 | 50,000 | 100,000 | 200,000 | Crossover | Even split |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GammaCDF | busy 0 ms | 1.00 | 0.21 | 0.20 | 0.18 | 0.17 | 0.17 | 0.17 | 10,000 | 10,000 |
| GammaCDF | busy 2 ms | 1.00 | 0.22 | 0.22 | 0.19 | 0.19 | 0.18 | 0.17 | 10,000 | 10,000 |
| GammaCDF | busy 20 ms | 1.00 | 0.25 | 0.23 | 0.21 | 0.19 | 0.18 | 0.17 | 10,000 | 10,000 |
| GammaCDF | sleep 2 ms | 1.00 | 0.21 | 0.19 | 0.19 | 0.20 | 0.18 | 0.17 | 10,000 | - |
| GammaCDF | sleep 20 ms | 1.00 | 0.20 | 0.20 | 0.20 | 0.20 | 0.19 | 0.17 | 10,000 | - |
| LogNormal | busy 0 ms | 1.00 | 1.00 | 0.63 | 0.51 | 0.36 | 0.23 | 0.13 | 15,000 | 15,000 |
| LogNormal | busy 2 ms | 1.01 | 1.02 | 0.84 | 0.79 | 0.50 | 0.34 | 0.16 | 25,000 | 25,000 |
| LogNormal | busy 20 ms | 0.97 | 1.07 | 1.15 | 0.88 | 0.62 | 0.44 | 0.21 | 50,000 | 50,000 |
| LogNormal | sleep 2 ms | 1.02 | 1.06 | 1.13 | 0.59 | 0.45 | 0.32 | 0.26 | 25,000 | - |
| LogNormal | sleep 20 ms | 1.06 | 1.18 | 1.08 | 0.87 | 0.66 | 0.49 | 0.24 | 50,000 | - |
| Poisson | busy 0 ms | 1.00 | 0.37 | 0.32 | 0.25 | 0.19 | 0.17 | 0.16 | 10,000 | 10,000 |
| Poisson | busy 2 ms | 1.01 | 0.58 | 0.41 | 0.29 | 0.22 | 0.19 | 0.18 | 10,000 | 10,000 |
| Poisson | busy 20 ms | 0.99 | 0.55 | 0.48 | 0.36 | 0.25 | 0.21 | 0.19 | 10,000 | 12,500 |
| Poisson | sleep 2 ms | 0.94 | 0.59 | 0.47 | 0.32 | 0.23 | 0.20 | 0.20 | 10,000 | - |
| Poisson | sleep 20 ms | 1.15 | 0.57 | 0.43 | 0.33 | 0.22 | 0.19 | 0.20 | 10,000 | - |

Worst P/V: 1.18, LogNormal sleep 20 ms at 10,000.

## (B) Trace cells, mean of the rounds; earlier trace at 12 threads

Earlier trace: 2026-11-28-zen4-pool-split\trace\r1.txt, 2026-11-28-zen4-pool-split\trace\r2.txt

| Cell | Gap | ns/elem | Workers | Last start us | Last end us | Earlier ns/elem | Earlier workers | Earlier last start | Earlier last end |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GammaCDF 15,000 | 0 ms | 19.71 | 12.0 | 245 | 289 | 21.23 | 12.0 | 27 | 315 |
| GammaCDF 15,000 | 2 ms | 21.51 | 12.0 | 258 | 315 | 24.32 | 12.0 | 87 | 359 |
| GammaCDF 15,000 | 20 ms | 25.54 | 11.5 | 317 | 367 | 25.64 | 12.0 | 111 | 372 |
| GammaCDF 20,000 | 0 ms | 18.91 | 12.0 | 315 | 371 | 20.87 | 12.0 | 28 | 414 |
| GammaCDF 20,000 | 2 ms | 20.10 | 12.0 | 364 | 401 | 21.83 | 12.0 | 46 | 432 |
| GammaCDF 20,000 | 20 ms | 21.86 | 12.0 | 387 | 426 | 23.19 | 12.0 | 58 | 454 |
| LogNormal 10,000 | 0 ms | 1.38 | 9.0 | 9 | 11 | 2.63 | 6.0 | 22 | 25 |
| LogNormal 10,000 | 2 ms | 2.46 | 8.0 | 20 | 21 | 2.80 | 6.0 | 23 | 26 |
| LogNormal 10,000 | 20 ms | 4.65 | 7.0 | 40 | 43 | 5.25 | 5.5 | 40 | 46 |

## Stop conditions

None: no P/V above 1.25 at 25,000 or above, none above 1.1 in every round below a 20 ms gap, none above 1.25 on the mean from it.
