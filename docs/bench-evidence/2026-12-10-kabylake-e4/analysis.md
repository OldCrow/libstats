## (A) PARALLEL / VECTORIZED, mean of 2 round(s); crossover at 1.25x

Even-split baseline: 2026-11-28-kabylake-pool-proto/r1_gap_t8.csv, 2026-11-28-kabylake-pool-proto/r2_gap_t8.csv

| Row | Gap | 4,096 | 10,000 | 15,000 | 25,000 | 50,000 | 100,000 | 200,000 | Crossover | Even split |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GammaCDF | busy 0 ms | 0.24 | 0.21 | 0.21 | 0.19 | 0.19 | 0.18 | 0.17 | 4,096 | 4,096 |
| GammaCDF | busy 2 ms | 0.30 | 0.22 | 0.22 | 0.21 | 0.21 | 0.19 | 0.18 | 4,096 | 4,096 |
| GammaCDF | busy 20 ms | 0.27 | 0.21 | 0.21 | 0.19 | 0.18 | 0.18 | 0.17 | 4,096 | 4,096 |
| GammaCDF | sleep 2 ms | 0.27 | 0.25 | 0.22 | 0.23 | 0.23 | 0.20 | 0.18 | 4,096 | - |
| GammaCDF | sleep 20 ms | 0.28 | 0.24 | 0.23 | 0.28 | 0.23 | 0.22 | 0.21 | 4,096 | - |
| LogNormal | busy 0 ms | 0.87 | 0.56 | 0.48 | 0.39 | 0.33 | 0.28 | 0.25 | 10,000 | 10,000 |
| LogNormal | busy 2 ms | 1.42 | 1.18 | 0.96 | 0.71 | 0.45 | 0.34 | 0.28 | 25,000 | 50,000 |
| LogNormal | busy 20 ms | 1.67 | 1.25 | 0.96 | 0.72 | 0.47 | 0.34 | 0.25 | 25,000 | 50,000 |
| LogNormal | sleep 2 ms | 1.46 | 0.72 | 0.64 | 0.49 | 0.35 | 0.31 | 0.29 | 10,000 | - |
| LogNormal | sleep 20 ms | 1.24 | 0.72 | 0.63 | 0.48 | 0.35 | 0.32 | 0.33 | 10,000 | - |
| Poisson | busy 0 ms | 0.46 | 0.38 | 0.35 | 0.31 | 0.23 | 0.26 | 0.24 | 4,096 | 4,096 |
| Poisson | busy 2 ms | 1.08 | 0.61 | 0.48 | 0.39 | 0.28 | 0.26 | 0.24 | 10,000 | 10,000 |
| Poisson | busy 20 ms | 1.08 | 0.61 | 0.48 | 0.38 | 0.30 | 0.26 | 0.23 | 10,000 | 10,000 |
| Poisson | sleep 2 ms | 0.70 | 0.45 | 0.38 | 0.36 | 0.25 | 0.28 | 0.31 | 4,096 | - |
| Poisson | sleep 20 ms | 0.71 | 0.45 | 0.39 | 0.36 | 0.32 | 0.28 | 0.27 | 4,096 | - |

Worst P/V: 1.67, LogNormal busy 20 ms at 4,096.

## (B) Trace cells, mean of the rounds; earlier trace at 8 threads

Earlier trace: 2026-11-29-kabylake-pool-split/trace/r1.txt, 2026-11-29-kabylake-pool-split/trace/r2.txt

| Cell | Gap | ns/elem | Workers | Last start us | Last end us | Earlier ns/elem | Earlier workers | Earlier last start | Earlier last end |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GammaCDF 15,000 | 0 ms | 60.10 | 8.0 | 765 | 886 | 65.81 | 8.0 | 127 | 971 |
| GammaCDF 15,000 | 2 ms | 63.06 | 8.0 | 817 | 929 | 88.03 | 6.5 | 654 | 1305 |
| GammaCDF 15,000 | 20 ms | 59.54 | 8.0 | 758 | 874 | 73.15 | 8.0 | 116 | 1076 |
| GammaCDF 20,000 | 0 ms | 59.65 | 8.0 | 1063 | 1172 | 77.55 | 6.5 | 899 | 1528 |
| GammaCDF 20,000 | 2 ms | 62.00 | 7.5 | 1106 | 1225 | 73.97 | 7.5 | 872 | 1453 |
| GammaCDF 20,000 | 20 ms | 59.27 | 8.0 | 1052 | 1165 | 60.04 | 8.0 | 521 | 1159 |
| LogNormal 10,000 | 0 ms | 4.85 | 8.0 | 35 | 42 | 5.33 | 6.0 | 31 | 46 |
| LogNormal 10,000 | 2 ms | 9.37 | 7.0 | 80 | 86 | 10.95 | 5.5 | 79 | 96 |
| LogNormal 10,000 | 20 ms | 9.51 | 8.0 | 76 | 86 | 11.32 | 7.0 | 76 | 95 |

## Stop conditions

- STOP: LogNormal busy 2000 us at 4096: P/V 1.42, 1.42 > 1.1 in every round
- STOP: LogNormal busy 2000 us at 10000: P/V 1.15, 1.20 > 1.1 in every round
- STOP: LogNormal busy 20000 us at 4096: P/V 1.67 > 1.25 (mean, long gap)
- STOP: LogNormal sleep 2000 us at 4096: P/V 1.45, 1.46 > 1.1 in every round
