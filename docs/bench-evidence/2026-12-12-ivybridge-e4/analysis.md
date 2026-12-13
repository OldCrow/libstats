## (A) PARALLEL / VECTORIZED, mean of 2 round(s); crossover at 1.25x

Even-split baseline: 2026-11-29-ivybridge-pool-proto/r1_gap_t8_schedutil.csv, 2026-11-29-ivybridge-pool-proto/r2_gap_t8_schedutil.csv

| Row | Gap | 4,096 | 10,000 | 15,000 | 25,000 | 50,000 | 100,000 | 200,000 | Crossover | Even split |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GammaCDF | busy 0 ms | 0.19 | 0.18 | 0.19 | 0.18 | 0.18 | 0.18 | 0.17 | 4,096 | 4,096 |
| GammaCDF | busy 2 ms | 0.21 | 0.20 | 0.19 | 0.18 | 0.18 | 0.18 | 0.17 | 4,096 | 4,096 |
| GammaCDF | busy 20 ms | 0.24 | 0.25 | 0.19 | 0.19 | 0.18 | 0.18 | 0.17 | 4,096 | 4,096 |
| GammaCDF | sleep 2 ms | 0.32 | 0.26 | 0.22 | 0.23 | 0.22 | 0.20 | 0.19 | 4,096 | - |
| GammaCDF | sleep 20 ms | 0.20 | 0.23 | 0.32 | 0.33 | 0.27 | 0.19 | 0.19 | 4,096 | - |
| LogNormal | busy 0 ms | 0.68 | 0.43 | 0.34 | 0.29 | 0.25 | 0.23 | 0.22 | 4,096 | 4,096 |
| LogNormal | busy 2 ms | 1.25 | 0.79 | 0.59 | 0.44 | 0.32 | 0.27 | 0.24 | 10,000 | 100,000 |
| LogNormal | busy 20 ms | 1.19 | 0.80 | 0.59 | 0.44 | 0.32 | 0.27 | 0.24 | 15,000 | 200,000 |
| LogNormal | sleep 2 ms | 1.13 | 0.72 | 0.52 | 0.42 | 0.32 | 0.26 | 0.32 | 10,000 | - |
| LogNormal | sleep 20 ms | 1.11 | 0.75 | 0.52 | 0.40 | 0.32 | 0.26 | 0.23 | 10,000 | - |
| Poisson | busy 0 ms | 0.35 | 0.27 | 0.25 | 0.23 | 0.22 | 0.21 | 0.21 | 4,096 | 4,096 |
| Poisson | busy 2 ms | 0.65 | 0.39 | 0.33 | 0.28 | 0.25 | 0.23 | 0.22 | 4,096 | 25,000 |
| Poisson | busy 20 ms | 0.66 | 0.40 | 0.33 | 0.28 | 0.24 | 0.23 | 0.22 | 4,096 | 50,000 |
| Poisson | sleep 2 ms | 0.66 | 0.38 | 0.33 | 0.28 | 0.27 | 0.31 | 0.24 | 4,096 | - |
| Poisson | sleep 20 ms | 0.64 | 0.39 | 0.33 | 0.29 | 0.24 | 0.22 | 0.21 | 4,096 | - |

Worst P/V: 1.25, LogNormal busy 2 ms at 4,096.

## (B) Trace cells, mean of the rounds; earlier trace at 8 threads

Earlier trace: 2026-11-29-ivybridge-pool-proto/trace/r1.txt, 2026-11-29-ivybridge-pool-proto/trace/r2.txt

| Cell | Gap | ns/elem | Workers | Last start us | Last end us | Earlier ns/elem | Earlier workers | Earlier last start | Earlier last end |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GammaCDF 15,000 | 0 ms | 146.11 | 8.0 | 1893 | 2157 | 189.80 | 8.0 | 991 | 2807 |
| GammaCDF 15,000 | 2 ms | 147.47 | 8.0 | 1903 | 2179 | 182.41 | 8.0 | 885 | 2724 |
| GammaCDF 15,000 | 20 ms | 178.29 | 8.0 | 1905 | 2602 | 596.07 | 8.0 | 3308 | 8869 |
| GammaCDF 20,000 | 0 ms | 147.36 | 8.0 | 2695 | 2920 | 139.30 | 8.0 | 1166 | 2777 |
| GammaCDF 20,000 | 2 ms | 147.37 | 8.0 | 2705 | 2930 | 159.85 | 8.0 | 1690 | 3163 |
| GammaCDF 20,000 | 20 ms | 148.83 | 8.0 | 2705 | 2938 | 457.97 | 8.0 | 5390 | 9090 |
| LogNormal 10,000 | 0 ms | 4.96 | 8.0 | 36 | 42 | 6.53 | 7.0 | 36 | 58 |
| LogNormal 10,000 | 2 ms | 9.59 | 8.0 | 82 | 87 | 21.24 | 6.0 | 83 | 195 |
| LogNormal 10,000 | 20 ms | 9.93 | 8.0 | 82 | 88 | 19.06 | 7.0 | 85 | 167 |

## Stop conditions

- STOP: LogNormal busy 2000 us at 4096: P/V 1.25 > 1.25 (mean, 2 helper(s) after a gap)
