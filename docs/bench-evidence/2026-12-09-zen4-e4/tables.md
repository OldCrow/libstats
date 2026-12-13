## (A) PARALLEL / VECTORIZED, mean of 2 round(s); crossover at 1.25x

Even-split baseline: 2026-11-28-zen4-pool-proto\r1_gap_t12.csv, 2026-11-28-zen4-pool-proto\r2_gap_t12.csv

| Row | Gap | 4,096 | 10,000 | 15,000 | 25,000 | 50,000 | 100,000 | 200,000 | Crossover | Even split |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GammaCDF | busy 0 ms | 1.00 | 0.21 | 0.19 | 0.18 | 0.17 | 0.17 | 0.17 | 10,000 | 10,000 |
| GammaCDF | busy 2 ms | 1.00 | 0.22 | 0.21 | 0.20 | 0.19 | 0.18 | 0.17 | 10,000 | 10,000 |
| GammaCDF | busy 20 ms | 1.00 | 0.25 | 0.24 | 0.21 | 0.19 | 0.18 | 0.17 | 10,000 | 10,000 |
| GammaCDF | sleep 2 ms | 0.99 | 0.21 | 0.20 | 0.19 | 0.20 | 0.19 | 0.17 | 10,000 | - |
| GammaCDF | sleep 20 ms | 1.00 | 0.22 | 0.21 | 0.20 | 0.20 | 0.18 | 0.17 | 10,000 | - |
| LogNormal | busy 0 ms | 1.00 | 0.82 | 0.60 | 0.41 | 0.25 | 0.22 | 0.12 | 15,000 | 15,000 |
| LogNormal | busy 2 ms | 1.01 | 1.36 | 0.96 | 0.65 | 0.41 | 0.30 | 0.15 | 25,000 | 25,000 |
| LogNormal | busy 20 ms | 1.22 | 1.70 | 1.31 | 0.89 | 0.68 | 0.41 | 0.19 | 50,000 | 50,000 |
| LogNormal | sleep 2 ms | 0.99 | 1.51 | 0.81 | 0.61 | 0.47 | 0.45 | 0.23 | 25,000 | - |
| LogNormal | sleep 20 ms | 0.76 | 1.47 | 1.05 | 0.86 | 0.58 | 0.45 | 0.26 | 50,000 | - |
| Poisson | busy 0 ms | 1.00 | 0.34 | 0.28 | 0.25 | 0.19 | 0.17 | 0.16 | 10,000 | 10,000 |
| Poisson | busy 2 ms | 1.00 | 0.43 | 0.32 | 0.28 | 0.22 | 0.19 | 0.18 | 10,000 | 10,000 |
| Poisson | busy 20 ms | 1.02 | 0.58 | 0.44 | 0.34 | 0.26 | 0.21 | 0.19 | 10,000 | 12,500 |
| Poisson | sleep 2 ms | 0.94 | 0.45 | 0.36 | 0.29 | 0.23 | 0.18 | 0.19 | 10,000 | - |
| Poisson | sleep 20 ms | 1.03 | 0.55 | 0.42 | 0.30 | 0.22 | 0.19 | 0.19 | 10,000 | - |

Worst P/V: 1.70, LogNormal busy 20 ms at 10,000.

## (B) Trace cells, mean of the rounds; earlier trace at 12 threads

Earlier trace: 2026-11-28-zen4-pool-split\trace\r1.txt, 2026-11-28-zen4-pool-split\trace\r2.txt

| Cell | Gap | ns/elem | Workers | Last start us | Last end us | Earlier ns/elem | Earlier workers | Earlier last start | Earlier last end |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GammaCDF 15,000 | 0 ms | 19.89 | 12.0 | 246 | 292 | 21.23 | 12.0 | 27 | 315 |
| GammaCDF 15,000 | 2 ms | 21.51 | 12.0 | 258 | 314 | 24.32 | 12.0 | 87 | 359 |
| GammaCDF 15,000 | 20 ms | 25.95 | 12.0 | 325 | 379 | 25.64 | 12.0 | 111 | 372 |
| GammaCDF 20,000 | 0 ms | 18.85 | 12.0 | 313 | 370 | 20.87 | 12.0 | 28 | 414 |
| GammaCDF 20,000 | 2 ms | 20.21 | 12.0 | 366 | 403 | 21.83 | 12.0 | 46 | 432 |
| GammaCDF 20,000 | 20 ms | 22.05 | 12.0 | 388 | 428 | 23.19 | 12.0 | 58 | 454 |
| LogNormal 10,000 | 0 ms | 1.44 | 9.0 | 10 | 11 | 2.63 | 6.0 | 22 | 25 |
| LogNormal 10,000 | 2 ms | 2.54 | 8.0 | 20 | 22 | 2.80 | 6.0 | 23 | 26 |
| LogNormal 10,000 | 20 ms | 4.72 | 6.5 | 40 | 42 | 5.25 | 5.5 | 40 | 46 |

## Stop conditions

- STOP: LogNormal busy 2000 us at 10000: P/V 1.40, 1.32 > 1.1 in every round
- STOP: LogNormal busy 20000 us at 10000: P/V 1.73, 1.67 > 1.1 in every round
- STOP: LogNormal busy 20000 us at 15000: P/V 1.27, 1.35 > 1.1 in every round
- STOP: LogNormal sleep 2000 us at 10000: P/V 1.49, 1.53 > 1.1 in every round
- STOP: LogNormal sleep 20000 us at 10000: P/V 1.25, 1.69 > 1.1 in every round
