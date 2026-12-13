## (A) PARALLEL / VECTORIZED, mean of 2 round(s); crossover at 1.25x

Even-split baseline: 2026-11-29-ivybridge-pool-proto/r1_gap_t8_schedutil.csv, 2026-11-29-ivybridge-pool-proto/r2_gap_t8_schedutil.csv

| Row | Gap | 4,096 | 10,000 | 15,000 | 25,000 | 50,000 | 100,000 | 200,000 | Crossover | Even split |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GammaCDF | busy 0 ms | 0.19 | 0.19 | 0.19 | 0.18 | 0.18 | 0.18 | 0.17 | 4,096 | 4,096 |
| GammaCDF | busy 2 ms | 0.22 | 0.19 | 0.19 | 0.18 | 0.18 | 0.18 | 0.17 | 4,096 | 4,096 |
| GammaCDF | busy 20 ms | 0.24 | 0.25 | 0.20 | 0.19 | 0.18 | 0.18 | 0.17 | 4,096 | 4,096 |
| GammaCDF | sleep 2 ms | 0.34 | 0.23 | 0.20 | 0.19 | 0.18 | 0.18 | 0.17 | 4,096 | - |
| GammaCDF | sleep 20 ms | 0.20 | 0.20 | 0.27 | 0.34 | 0.25 | 0.18 | 0.18 | 4,096 | - |
| LogNormal | busy 0 ms | 0.65 | 0.43 | 0.34 | 0.29 | 0.25 | 0.23 | 0.22 | 4,096 | 4,096 |
| LogNormal | busy 2 ms | 1.23 | 0.78 | 0.59 | 0.43 | 0.32 | 0.27 | 0.24 | 10,000 | 100,000 |
| LogNormal | busy 20 ms | 1.20 | 0.80 | 0.60 | 0.44 | 0.33 | 0.26 | 0.24 | 15,000 | 200,000 |
| LogNormal | sleep 2 ms | 1.06 | 0.75 | 0.54 | 0.42 | 0.33 | 0.26 | 0.32 | 10,000 | - |
| LogNormal | sleep 20 ms | 1.13 | 0.76 | 0.52 | 0.41 | 0.32 | 0.26 | 0.23 | 10,000 | - |
| Poisson | busy 0 ms | 0.34 | 0.26 | 0.25 | 0.23 | 0.22 | 0.21 | 0.21 | 4,096 | 4,096 |
| Poisson | busy 2 ms | 0.64 | 0.39 | 0.33 | 0.28 | 0.24 | 0.22 | 0.21 | 4,096 | 25,000 |
| Poisson | busy 20 ms | 0.65 | 0.39 | 0.33 | 0.28 | 0.25 | 0.22 | 0.21 | 4,096 | 50,000 |
| Poisson | sleep 2 ms | 0.64 | 0.38 | 0.33 | 0.28 | 0.27 | 0.32 | 0.24 | 4,096 | - |
| Poisson | sleep 20 ms | 0.65 | 0.38 | 0.33 | 0.28 | 0.25 | 0.22 | 0.21 | 4,096 | - |

Worst P/V: 1.23, LogNormal busy 2 ms at 4,096.

## (B) Trace cells, mean of the rounds; earlier trace at 8 threads

Earlier trace: 2026-11-29-ivybridge-pool-proto/trace/r1.txt, 2026-11-29-ivybridge-pool-proto/trace/r2.txt

| Cell | Gap | ns/elem | Workers | Last start us | Last end us | Earlier ns/elem | Earlier workers | Earlier last start | Earlier last end |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GammaCDF 15,000 | 0 ms | 143.96 | 8.0 | 1883 | 2136 | 189.80 | 8.0 | 991 | 2807 |
| GammaCDF 15,000 | 2 ms | 147.78 | 8.0 | 1904 | 2182 | 182.41 | 8.0 | 885 | 2724 |
| GammaCDF 15,000 | 20 ms | 178.53 | 8.0 | 1905 | 2597 | 596.07 | 8.0 | 3308 | 8869 |
| GammaCDF 20,000 | 0 ms | 148.32 | 8.0 | 2703 | 2932 | 139.30 | 8.0 | 1166 | 2777 |
| GammaCDF 20,000 | 2 ms | 147.47 | 8.0 | 2705 | 2932 | 159.85 | 8.0 | 1690 | 3163 |
| GammaCDF 20,000 | 20 ms | 153.97 | 8.0 | 2706 | 3049 | 457.97 | 8.0 | 5390 | 9090 |
| LogNormal 10,000 | 0 ms | 4.97 | 8.0 | 36 | 42 | 6.53 | 7.0 | 36 | 58 |
| LogNormal 10,000 | 2 ms | 9.57 | 8.0 | 81 | 87 | 21.24 | 6.0 | 83 | 195 |
| LogNormal 10,000 | 20 ms | 10.22 | 8.0 | 85 | 91 | 19.06 | 7.0 | 85 | 167 |

## Stop conditions

None: no P/V above 1.25 at 25,000 or above, none above 1.1 in every round below a 20 ms gap, none above 1.25 on the mean from it, or after any gap where the floor wakes 1-2 helpers.
