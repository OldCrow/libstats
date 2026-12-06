# E2 stage 2, floor rules: /home/wolfman/Development/libstats/build-ivb-proto/wt/docs/bench-evidence/2026-12-05-ivybridge-e2-stage2

## 0. Integrity

- timed rows: 4104; rounds: [1, 2]; join bounds: [50, 100] us
- rows not bit-identical: 0
- sleeping cells over 1.5x the gap asked: 0

## 1. Cost estimates (ns per element, vec of 10,000 back to back, per process)

| File | GammaCDF | LogNormal | Poisson | tier |
|---|---|---|---|---|
| r1_busy_cheap.csv |  | 12.06 | 33.97 | 20.24 |
| r1_busy_cheap_j100.csv |  | 12.01 | 33.98 | 20.20 |
| r1_sleep_cheap.csv |  | 12.04 | 33.97 | 20.22 |
| r1_sleep_cheap_j100.csv |  | 12.00 | 33.97 | 20.19 |
| r1_sleep_gamma.csv | 779.53 | 12.05 | 34.05 | 20.26 |
| r1_sleep_gamma_j100.csv | 780.31 | 12.03 | 33.97 | 20.22 |
| r2_busy_cheap.csv |  | 12.02 | 33.96 | 20.20 |
| r2_busy_cheap_j100.csv |  | 12.74 | 35.98 | 21.41 |
| r2_sleep_cheap.csv |  | 12.04 | 34.00 | 20.23 |
| r2_sleep_cheap_j100.csv |  | 12.06 | 33.97 | 20.24 |
| r2_sleep_gamma.csv | 780.99 | 12.08 | 33.97 | 20.25 |
| r2_sleep_gamma_j100.csv | 779.66 | 12.04 | 34.04 | 20.25 |

Spread over processes: GammaCDF 779.53–780.99 (max/min 1.00); LogNormal 12.00–12.74 (max/min 1.06); Poisson 33.96–35.98 (max/min 1.06); tier 20.19–21.41 (max/min 1.06)

## 2. Per cell: vec and each rule at floor 0 (ns/element, mean of rounds), best schedule

| Row | Size | State | vec | guided | guidedNC | guidedJ | Best | Best ÷ vec |
|---|---|---|---|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | 790.68 | 156.14 | 177.60 | 156.15 | guidedJ/F25r 155.56 | 0.20 |
| GammaCDF | 20,000 | sleep 2 ms | 787.36 | 155.41 | 166.55 | 155.00 | guidedJ 155.00 | 0.20 |
| GammaCDF | 15,000 | sleep 20 ms | 1567.56 | 435.13 | 483.73 | 436.10 | guided/F10t 434.24 | 0.28 |
| GammaCDF | 20,000 | sleep 20 ms | 1232.72 | 422.94 | 458.43 | 435.36 | guided 422.94 | 0.34 |
| LogNormal | 4,096 | busy 0 ms | 11.97 | 7.75 | 8.30 | 8.02 | guided 7.75 | 0.65 |
| LogNormal | 6,000 | busy 0 ms | 11.95 | 6.19 | 6.69 | 6.35 | guided/F10r 6.18 | 0.52 |
| LogNormal | 10,000 | busy 0 ms | 11.98 | 4.90 | 5.22 | 4.93 | guided/F25t 4.88 | 0.41 |
| LogNormal | 15,000 | busy 0 ms | 12.11 | 4.20 | 4.48 | 4.19 | guided/F25r 4.17 | 0.34 |
| LogNormal | 25,000 | busy 0 ms | 12.26 | 3.62 | 3.80 | 3.64 | guided/F50t 3.60 | 0.29 |
| LogNormal | 4,096 | busy 2 ms | 12.45 | 18.63 | 34.50 | 18.66 | vec 12.45 | 1.00 |
| LogNormal | 6,000 | busy 2 ms | 12.32 | 13.97 | 27.91 | 13.93 | guided/F100r 12.31 | 1.00 |
| LogNormal | 10,000 | busy 2 ms | 12.28 | 9.35 | 20.25 | 9.53 | guided 9.35 | 0.76 |
| LogNormal | 15,000 | busy 2 ms | 12.26 | 7.26 | 16.19 | 7.29 | guided/F25t 7.22 | 0.59 |
| LogNormal | 25,000 | busy 2 ms | 12.36 | 5.38 | 12.84 | 5.40 | guided/F10t 5.38 | 0.43 |
| LogNormal | 4,096 | busy 20 ms | 12.58 | 19.47 | 28.66 | 19.14 | guidedNC/F50r 12.57 | 1.00 |
| LogNormal | 6,000 | busy 20 ms | 12.44 | 14.38 | 26.81 | 14.37 | guided/F100r 12.40 | 1.00 |
| LogNormal | 10,000 | busy 20 ms | 12.30 | 9.78 | 20.81 | 9.97 | guided/F10t 9.50 | 0.77 |
| LogNormal | 15,000 | busy 20 ms | 12.31 | 7.61 | 16.41 | 7.55 | guidedJ/F25t 7.29 | 0.59 |
| LogNormal | 25,000 | busy 20 ms | 12.40 | 5.54 | 13.03 | 5.55 | guided/F25r 5.46 | 0.44 |
| LogNormal | 4,096 | sleep 2 ms | 42.31 | 58.80 | 63.05 | 60.75 | guided/F25r 40.09 | 0.95 |
| LogNormal | 6,000 | sleep 2 ms | 41.65 | 45.01 | 46.84 | 45.11 | guidedJ/F50r 38.08 | 0.91 |
| LogNormal | 10,000 | sleep 2 ms | 40.86 | 30.13 | 32.31 | 30.70 | guided/F10r 30.09 | 0.74 |
| LogNormal | 15,000 | sleep 2 ms | 43.46 | 23.19 | 24.30 | 22.82 | guidedJ/F25t 22.68 | 0.52 |
| LogNormal | 25,000 | sleep 2 ms | 42.71 | 17.51 | 18.84 | 17.67 | guided/F50t 17.38 | 0.41 |
| LogNormal | 4,096 | sleep 20 ms | 42.27 | 58.79 | 63.08 | 58.70 | vec 42.27 | 1.00 |
| LogNormal | 6,000 | sleep 20 ms | 41.68 | 45.21 | 44.22 | 44.90 | guidedJ/F100t 38.53 | 0.92 |
| LogNormal | 10,000 | sleep 20 ms | 40.74 | 29.57 | 31.26 | 30.31 | guidedJ/F10t 29.41 | 0.72 |
| LogNormal | 15,000 | sleep 20 ms | 42.89 | 23.19 | 23.40 | 22.35 | guidedJ/F25t 22.22 | 0.52 |
| LogNormal | 25,000 | sleep 20 ms | 42.43 | 17.60 | 17.99 | 17.57 | guided/F25t 17.36 | 0.41 |
| Poisson | 4,096 | busy 0 ms | 34.09 | 12.27 | 13.74 | 12.24 | guidedJ 12.24 | 0.36 |
| Poisson | 6,000 | busy 0 ms | 34.01 | 10.37 | 11.23 | 10.28 | guidedJ/F10t 10.28 | 0.30 |
| Poisson | 10,000 | busy 0 ms | 33.97 | 8.98 | 9.90 | 9.04 | guided/F25r 8.97 | 0.26 |
| Poisson | 15,000 | busy 0 ms | 34.13 | 8.42 | 8.94 | 8.44 | guided/F50r 8.40 | 0.25 |
| Poisson | 25,000 | busy 0 ms | 34.10 | 7.86 | 8.09 | 7.89 | guided 7.86 | 0.23 |
| Poisson | 4,096 | busy 2 ms | 34.11 | 22.12 | 48.51 | 22.46 | guided/F25r 21.92 | 0.64 |
| Poisson | 6,000 | busy 2 ms | 34.02 | 17.63 | 39.99 | 17.07 | guidedJ/F10r 16.94 | 0.50 |
| Poisson | 10,000 | busy 2 ms | 33.99 | 13.20 | 32.00 | 13.27 | guided/F10t 13.17 | 0.39 |
| Poisson | 15,000 | busy 2 ms | 34.11 | 11.14 | 29.27 | 11.24 | guided/F10t 11.11 | 0.33 |
| Poisson | 25,000 | busy 2 ms | 34.09 | 9.47 | 26.23 | 9.54 | guided/F10r 9.46 | 0.28 |
| Poisson | 4,096 | busy 20 ms | 34.18 | 22.41 | 46.88 | 22.89 | guided/F25r 22.33 | 0.65 |
| Poisson | 6,000 | busy 20 ms | 34.07 | 17.81 | 39.70 | 17.72 | guidedJ 17.72 | 0.52 |
| Poisson | 10,000 | busy 20 ms | 34.03 | 13.44 | 33.19 | 13.58 | guided/F10t 13.27 | 0.39 |
| Poisson | 15,000 | busy 20 ms | 34.12 | 11.22 | 29.81 | 11.35 | guided/F25t 11.18 | 0.33 |
| Poisson | 25,000 | busy 20 ms | 34.11 | 9.53 | 26.22 | 9.61 | guided/F25r 9.51 | 0.28 |
| Poisson | 4,096 | sleep 2 ms | 110.93 | 70.67 | 80.26 | 71.98 | guided/F25r 68.79 | 0.62 |
| Poisson | 6,000 | sleep 2 ms | 113.51 | 54.69 | 59.12 | 54.82 | guided/F10t 54.12 | 0.48 |
| Poisson | 10,000 | sleep 2 ms | 109.67 | 41.88 | 45.58 | 42.63 | guided/F10t 41.68 | 0.38 |
| Poisson | 15,000 | sleep 2 ms | 108.77 | 35.82 | 38.09 | 36.15 | guided/F10r 35.70 | 0.33 |
| Poisson | 25,000 | sleep 2 ms | 107.98 | 30.54 | 32.74 | 30.87 | guidedJ/F100r 30.48 | 0.28 |
| Poisson | 4,096 | sleep 20 ms | 108.04 | 72.94 | 76.73 | 73.09 | guided/F10r 71.35 | 0.66 |
| Poisson | 6,000 | sleep 20 ms | 112.58 | 55.41 | 56.86 | 53.41 | guidedJ 53.41 | 0.47 |
| Poisson | 10,000 | sleep 20 ms | 110.35 | 41.85 | 43.59 | 43.91 | guided 41.85 | 0.38 |
| Poisson | 15,000 | sleep 20 ms | 108.99 | 35.96 | 36.52 | 36.71 | guidedJ/F10t 35.57 | 0.33 |
| Poisson | 25,000 | sleep 20 ms | 108.34 | 30.68 | 31.57 | 31.00 | guided/F50r 30.62 | 0.28 |

## 3. Floors: time ÷ the cell's best, geometric mean (worst) over each state's cells

Floor 0 wakes every helper; a floor wakes floor(N × cost ÷ F) helpers, none = the caller alone. Cheap rows (Poisson, LogNormal) and Gamma CDF apart: the tier's cost is the cheap rows' geometric mean, so it under-helps Gamma CDF by design.

### cheap rows

| Rule | Cost | Floor | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|---|---|---|
| guided | - | 0 | 1.003 (1.01) | 1.061 (1.50) | 1.072 (1.55) | 1.065 (1.47) | 1.064 (1.39) |
| guided | row | 10 | 1.012 (1.10) | 1.061 (1.50) | 1.071 (1.57) | 1.062 (1.46) | 1.069 (1.45) |
| guided | row | 25 | 1.104 (1.38) | 1.045 (1.18) | 1.046 (1.19) | 1.039 (1.32) | 1.053 (1.32) |
| guided | row | 50 | 1.272 (1.73) | 1.088 (1.32) | 1.086 (1.31) | 1.086 (1.20) | 1.092 (1.26) |
| guided | row | 100 | 1.582 (1.99) | 1.134 (1.48) | 1.136 (1.44) | 1.154 (1.40) | 1.154 (1.44) |
| guided | tier | 10 | 1.010 (1.08) | 1.062 (1.51) | 1.068 (1.55) | 1.060 (1.45) | 1.062 (1.40) |
| guided | tier | 25 | 1.081 (1.31) | 1.085 (1.54) | 1.090 (1.56) | 1.089 (1.53) | 1.094 (1.46) |
| guided | tier | 50 | 1.307 (2.04) | 1.122 (1.48) | 1.119 (1.43) | 1.102 (1.39) | 1.113 (1.44) |
| guided | tier | 100 | 1.648 (2.78) | 1.236 (1.60) | 1.223 (1.60) | 1.236 (1.58) | 1.245 (1.56) |
| guidedNC | - | 0 | 1.077 (1.12) | 2.415 (2.77) | 2.345 (2.76) | 1.144 (1.57) | 1.096 (1.49) |
| guidedNC | row | 10 | 1.084 (1.20) | 2.370 (2.76) | 2.297 (2.74) | 1.155 (1.66) | 1.114 (1.56) |
| guidedNC | row | 25 | 1.463 (8.41) | 2.673 (5.45) | 2.654 (5.44) | 1.205 (2.10) | 1.183 (2.07) |
| guidedNC | row | 50 | 2.157 (10.24) | 2.673 (5.05) | 2.641 (4.96) | 1.264 (1.89) | 1.288 (1.88) |
| guidedNC | row | 100 | 3.311 (11.72) | 3.005 (6.48) | 3.098 (6.57) | 1.490 (2.36) | 1.526 (2.41) |
| guidedNC | tier | 10 | 1.072 (1.12) | 2.411 (2.77) | 2.232 (2.72) | 1.148 (1.58) | 1.104 (1.44) |
| guidedNC | tier | 25 | 1.387 (4.37) | 2.476 (2.75) | 2.468 (2.69) | 1.194 (1.73) | 1.163 (1.61) |
| guidedNC | tier | 50 | 2.517 (11.73) | 3.197 (6.33) | 3.203 (6.35) | 1.366 (2.27) | 1.402 (2.20) |
| guidedNC | tier | 100 | 3.219 (13.04) | 2.980 (5.64) | 3.059 (7.38) | 1.504 (2.54) | 1.578 (2.60) |
| guidedJ | - | 0 | 1.011 (1.03) | 1.064 (1.50) | 1.077 (1.52) | 1.076 (1.52) | 1.067 (1.39) |
| guidedJ | row | 10 | 1.016 (1.09) | 1.064 (1.52) | 1.079 (1.59) | 1.079 (1.56) | 1.075 (1.47) |
| guidedJ | row | 25 | 1.146 (2.13) | 1.085 (1.50) | 1.097 (1.52) | 1.076 (1.39) | 1.078 (1.43) |
| guidedJ | row | 50 | 1.292 (2.14) | 1.118 (1.35) | 1.118 (1.37) | 1.098 (1.30) | 1.133 (1.37) |
| guidedJ | row | 100 | 1.651 (2.21) | 1.193 (1.53) | 1.188 (1.46) | 1.170 (1.44) | 1.199 (1.53) |
| guidedJ | tier | 10 | 1.010 (1.03) | 1.063 (1.49) | 1.077 (1.54) | 1.075 (1.50) | 1.061 (1.38) |
| guidedJ | tier | 25 | 1.076 (1.28) | 1.086 (1.51) | 1.103 (1.57) | 1.115 (1.60) | 1.114 (1.52) |
| guidedJ | tier | 50 | 1.343 (2.26) | 1.176 (1.51) | 1.176 (1.50) | 1.151 (1.44) | 1.174 (1.78) |
| guidedJ | tier | 100 | 1.713 (2.78) | 1.276 (1.58) | 1.267 (1.57) | 1.252 (1.61) | 1.282 (1.66) |

Best floor (us) per rule and cost, cheap rows (geometric mean in brackets):

| Rule | Cost | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|---|---|
| guided | row | 0 (1.003) | 25 (1.045) | 25 (1.046) | 25 (1.039) | 25 (1.053) |
| guided | tier | 0 (1.003) | 0 (1.061) | 10 (1.068) | 10 (1.060) | 10 (1.062) |
| guidedNC | row | 0 (1.077) | 10 (2.370) | 10 (2.297) | 0 (1.144) | 0 (1.096) |
| guidedNC | tier | 10 (1.072) | 10 (2.411) | 10 (2.232) | 0 (1.144) | 0 (1.096) |
| guidedJ | row | 0 (1.011) | 0 (1.064) | 0 (1.077) | 0 (1.076) | 0 (1.067) |
| guidedJ | tier | 10 (1.010) | 10 (1.063) | 0 (1.077) | 10 (1.075) | 10 (1.061) |

### Gamma CDF

| Rule | Cost | Floor | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|
| guided | - | 0 | 1.003 (1.00) | 1.001 (1.00) |
| guided | row | 10 | 1.004 (1.01) | 1.014 (1.03) |
| guided | row | 25 | 1.006 (1.01) | 1.018 (1.03) |
| guided | row | 50 | 1.007 (1.01) | 1.016 (1.03) |
| guided | row | 100 | 1.005 (1.01) | 1.015 (1.03) |
| guided | tier | 10 | 1.005 (1.01) | 1.017 (1.03) |
| guided | tier | 25 | 1.007 (1.01) | 1.016 (1.03) |
| guided | tier | 50 | 1.041 (1.08) | 1.064 (1.10) |
| guided | tier | 100 | 1.684 (1.99) | 1.584 (1.70) |
| guidedNC | - | 0 | 1.108 (1.14) | 1.099 (1.11) |
| guidedNC | row | 10 | 1.108 (1.14) | 1.107 (1.11) |
| guidedNC | row | 25 | 1.108 (1.15) | 1.085 (1.09) |
| guidedNC | row | 50 | 1.112 (1.15) | 1.088 (1.11) |
| guidedNC | row | 100 | 1.110 (1.15) | 1.084 (1.11) |
| guidedNC | tier | 10 | 1.108 (1.14) | 1.070 (1.07) |
| guidedNC | tier | 25 | 1.109 (1.15) | 1.066 (1.07) |
| guidedNC | tier | 50 | 1.144 (1.22) | 1.121 (1.19) |
| guidedNC | tier | 100 | 3.327 (4.65) | 1.796 (1.97) |
| guidedJ | - | 0 | 1.002 (1.00) | 1.017 (1.03) |
| guidedJ | row | 10 | 1.003 (1.00) | 1.016 (1.03) |
| guidedJ | row | 25 | 1.002 (1.00) | 1.015 (1.03) |
| guidedJ | row | 50 | 1.002 (1.00) | 1.016 (1.03) |
| guidedJ | row | 100 | 1.002 (1.00) | 1.017 (1.03) |
| guidedJ | tier | 10 | 1.002 (1.00) | 1.015 (1.03) |
| guidedJ | tier | 25 | 1.002 (1.00) | 1.014 (1.03) |
| guidedJ | tier | 50 | 1.047 (1.09) | 1.065 (1.10) |
| guidedJ | tier | 100 | 1.661 (1.86) | 1.564 (1.66) |

Best floor (us) per rule and cost, Gamma CDF (geometric mean in brackets):

| Rule | Cost | sleep 2 ms | sleep 20 ms |
|---|---|---|---|
| guided | row | 0 (1.003) | 0 (1.001) |
| guided | tier | 0 (1.003) | 0 (1.001) |
| guidedNC | row | 0 (1.108) | 100 (1.084) |
| guidedNC | tier | 0 (1.108) | 25 (1.066) |
| guidedJ | row | 0 (1.002) | 25 (1.015) |
| guidedJ | tier | 0 (1.002) | 25 (1.014) |

## 4. guidedJ against guided and guidedNC, floor 0, round by round

| Row | Size | State | guided ÷ guidedNC | guidedJ ÷ guidedNC | guidedJ ÷ guided |
|---|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | 0.88, 0.88 | 0.88, 0.88 | 1.00, 1.00 |
| GammaCDF | 20,000 | sleep 2 ms | 0.93, 0.93 | 0.93, 0.93 | 1.00, 1.00 |
| GammaCDF | 15,000 | sleep 20 ms | 0.90, 0.90 | 0.90, 0.90 | 1.00, 1.00 |
| GammaCDF | 20,000 | sleep 20 ms | 0.95, 0.89 | 0.95, 0.95 | 0.99, 1.07 |
| LogNormal | 4,096 | busy 0 ms | 0.94, 0.93 | 0.97, 0.96 | 1.03, 1.03 |
| LogNormal | 6,000 | busy 0 ms | 0.92, 0.93 | 0.95, 0.95 | 1.02, 1.03 |
| LogNormal | 10,000 | busy 0 ms | 0.94, 0.94 | 0.94, 0.95 | 1.00, 1.01 |
| LogNormal | 15,000 | busy 0 ms | 0.93, 0.94 | 0.93, 0.94 | 1.00, 1.00 |
| LogNormal | 25,000 | busy 0 ms | 0.95, 0.95 | 0.96, 0.96 | 1.01, 1.01 |
| LogNormal | 4,096 | busy 2 ms | 0.51, 0.57 | 0.51, 0.57 | 1.01, 1.00 |
| LogNormal | 6,000 | busy 2 ms | 0.50, 0.50 | 0.50, 0.50 | 1.00, 0.99 |
| LogNormal | 10,000 | busy 2 ms | 0.46, 0.46 | 0.47, 0.47 | 1.01, 1.02 |
| LogNormal | 15,000 | busy 2 ms | 0.45, 0.45 | 0.45, 0.45 | 1.01, 1.00 |
| LogNormal | 25,000 | busy 2 ms | 0.42, 0.42 | 0.42, 0.42 | 1.00, 1.00 |
| LogNormal | 4,096 | busy 20 ms | 0.54, 0.92 | 0.53, 0.90 | 0.99, 0.98 |
| LogNormal | 6,000 | busy 20 ms | 0.56, 0.51 | 0.57, 0.51 | 1.01, 0.99 |
| LogNormal | 10,000 | busy 20 ms | 0.48, 0.46 | 0.48, 0.48 | 1.01, 1.03 |
| LogNormal | 15,000 | busy 20 ms | 0.47, 0.46 | 0.47, 0.45 | 1.01, 0.97 |
| LogNormal | 25,000 | busy 20 ms | 0.42, 0.43 | 0.43, 0.42 | 1.02, 0.99 |
| LogNormal | 4,096 | sleep 2 ms | 0.92, 0.94 | 0.96, 0.97 | 1.04, 1.03 |
| LogNormal | 6,000 | sleep 2 ms | 0.96, 0.96 | 0.94, 0.98 | 0.98, 1.02 |
| LogNormal | 10,000 | sleep 2 ms | 0.93, 0.93 | 0.95, 0.95 | 1.02, 1.02 |
| LogNormal | 15,000 | sleep 2 ms | 0.96, 0.95 | 0.94, 0.94 | 0.98, 0.99 |
| LogNormal | 25,000 | sleep 2 ms | 0.94, 0.92 | 0.95, 0.93 | 1.01, 1.01 |
| LogNormal | 4,096 | sleep 20 ms | 0.94, 0.93 | 0.93, 0.93 | 1.00, 1.00 |
| LogNormal | 6,000 | sleep 20 ms | 1.02, 1.03 | 1.02, 1.01 | 1.00, 0.99 |
| LogNormal | 10,000 | sleep 20 ms | 0.92, 0.97 | 0.94, 0.99 | 1.03, 1.02 |
| LogNormal | 15,000 | sleep 20 ms | 0.99, 0.99 | 0.96, 0.95 | 0.97, 0.96 |
| LogNormal | 25,000 | sleep 20 ms | 0.98, 0.97 | 0.99, 0.96 | 1.01, 0.99 |
| Poisson | 4,096 | busy 0 ms | 0.90, 0.89 | 0.90, 0.89 | 1.00, 1.00 |
| Poisson | 6,000 | busy 0 ms | 0.92, 0.92 | 0.91, 0.92 | 0.99, 0.99 |
| Poisson | 10,000 | busy 0 ms | 0.90, 0.91 | 0.91, 0.92 | 1.01, 1.00 |
| Poisson | 15,000 | busy 0 ms | 0.94, 0.94 | 0.95, 0.94 | 1.00, 1.00 |
| Poisson | 25,000 | busy 0 ms | 0.96, 0.98 | 0.96, 0.99 | 1.00, 1.00 |
| Poisson | 4,096 | busy 2 ms | 0.46, 0.46 | 0.46, 0.46 | 1.02, 1.01 |
| Poisson | 6,000 | busy 2 ms | 0.44, 0.44 | 0.41, 0.44 | 0.94, 1.00 |
| Poisson | 10,000 | busy 2 ms | 0.42, 0.41 | 0.42, 0.41 | 1.01, 1.00 |
| Poisson | 15,000 | busy 2 ms | 0.38, 0.38 | 0.38, 0.39 | 1.01, 1.01 |
| Poisson | 25,000 | busy 2 ms | 0.36, 0.36 | 0.36, 0.36 | 1.01, 1.01 |
| Poisson | 4,096 | busy 20 ms | 0.48, 0.48 | 0.49, 0.49 | 1.02, 1.02 |
| Poisson | 6,000 | busy 20 ms | 0.45, 0.45 | 0.45, 0.45 | 0.99, 1.00 |
| Poisson | 10,000 | busy 20 ms | 0.41, 0.40 | 0.41, 0.41 | 1.01, 1.01 |
| Poisson | 15,000 | busy 20 ms | 0.37, 0.38 | 0.38, 0.39 | 1.02, 1.01 |
| Poisson | 25,000 | busy 20 ms | 0.36, 0.36 | 0.36, 0.37 | 1.00, 1.01 |
| Poisson | 4,096 | sleep 2 ms | 0.87, 0.89 | 0.89, 0.90 | 1.03, 1.01 |
| Poisson | 6,000 | sleep 2 ms | 0.92, 0.93 | 0.93, 0.92 | 1.01, 0.99 |
| Poisson | 10,000 | sleep 2 ms | 0.91, 0.92 | 0.93, 0.94 | 1.02, 1.02 |
| Poisson | 15,000 | sleep 2 ms | 0.94, 0.94 | 0.94, 0.95 | 1.00, 1.02 |
| Poisson | 25,000 | sleep 2 ms | 0.94, 0.93 | 0.94, 0.94 | 1.01, 1.01 |
| Poisson | 4,096 | sleep 20 ms | 0.96, 0.94 | 0.96, 0.94 | 1.00, 1.00 |
| Poisson | 6,000 | sleep 20 ms | 0.97, 0.98 | 0.93, 0.94 | 0.97, 0.96 |
| Poisson | 10,000 | sleep 20 ms | 0.97, 0.95 | 1.03, 0.98 | 1.07, 1.03 |
| Poisson | 15,000 | sleep 20 ms | 1.00, 0.97 | 1.02, 0.99 | 1.02, 1.02 |
| Poisson | 25,000 | sleep 20 ms | 0.98, 0.96 | 0.99, 0.97 | 1.01, 1.01 |

## 5. The join bound's sensitivity: guidedJ at the alternative bound ÷ at 50 us

Per cell, floor 0 and the geometric mean over the eight floor schedules.

| Row | Size | State | 100 us, F0 | 100 us, floors |
|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | 1.001 | 1.003 |
| GammaCDF | 20,000 | sleep 2 ms | 1.005 | 0.997 |
| GammaCDF | 15,000 | sleep 20 ms | 0.999 | 1.001 |
| GammaCDF | 20,000 | sleep 20 ms | 0.999 | 1.001 |
| LogNormal | 4,096 | busy 0 ms | 1.001 | 1.002 |
| LogNormal | 6,000 | busy 0 ms | 1.002 | 0.988 |
| LogNormal | 10,000 | busy 0 ms | 1.002 | 0.993 |
| LogNormal | 15,000 | busy 0 ms | 1.057 | 1.006 |
| LogNormal | 25,000 | busy 0 ms | 0.997 | 0.997 |
| LogNormal | 4,096 | busy 2 ms | 1.008 | 1.028 |
| LogNormal | 6,000 | busy 2 ms | 0.999 | 0.990 |
| LogNormal | 10,000 | busy 2 ms | 1.006 | 1.001 |
| LogNormal | 15,000 | busy 2 ms | 1.007 | 0.999 |
| LogNormal | 25,000 | busy 2 ms | 1.004 | 1.004 |
| LogNormal | 4,096 | busy 20 ms | 1.007 | 1.029 |
| LogNormal | 6,000 | busy 20 ms | 0.987 | 0.990 |
| LogNormal | 10,000 | busy 20 ms | 1.003 | 0.997 |
| LogNormal | 15,000 | busy 20 ms | 0.970 | 0.992 |
| LogNormal | 25,000 | busy 20 ms | 0.994 | 0.993 |
| LogNormal | 4,096 | sleep 2 ms | 0.978 | 1.052 |
| LogNormal | 6,000 | sleep 2 ms | 1.002 | 1.048 |
| LogNormal | 10,000 | sleep 2 ms | 0.666 | 0.663 |
| LogNormal | 15,000 | sleep 2 ms | 1.014 | 1.014 |
| LogNormal | 25,000 | sleep 2 ms | 1.012 | 1.013 |
| LogNormal | 4,096 | sleep 20 ms | 0.990 | 1.022 |
| LogNormal | 6,000 | sleep 20 ms | 0.651 | 0.710 |
| LogNormal | 10,000 | sleep 20 ms | 0.984 | 1.028 |
| LogNormal | 15,000 | sleep 20 ms | 1.032 | 1.013 |
| LogNormal | 25,000 | sleep 20 ms | 1.020 | 0.997 |
| Poisson | 4,096 | busy 0 ms | 1.223 | 1.054 |
| Poisson | 6,000 | busy 0 ms | 1.010 | 0.995 |
| Poisson | 10,000 | busy 0 ms | 1.000 | 0.997 |
| Poisson | 15,000 | busy 0 ms | 1.003 | 1.001 |
| Poisson | 25,000 | busy 0 ms | 1.001 | 1.001 |
| Poisson | 4,096 | busy 2 ms | 0.980 | 1.000 |
| Poisson | 6,000 | busy 2 ms | 1.035 | 1.020 |
| Poisson | 10,000 | busy 2 ms | 1.003 | 0.998 |
| Poisson | 15,000 | busy 2 ms | 1.003 | 1.003 |
| Poisson | 25,000 | busy 2 ms | 1.000 | 1.001 |
| Poisson | 4,096 | busy 20 ms | 0.999 | 0.995 |
| Poisson | 6,000 | busy 20 ms | 0.999 | 0.995 |
| Poisson | 10,000 | busy 20 ms | 0.995 | 1.000 |
| Poisson | 15,000 | busy 20 ms | 0.996 | 1.002 |
| Poisson | 25,000 | busy 20 ms | 0.998 | 1.000 |
| Poisson | 4,096 | sleep 2 ms | 0.983 | 1.030 |
| Poisson | 6,000 | sleep 2 ms | 1.015 | 1.024 |
| Poisson | 10,000 | sleep 2 ms | 0.998 | 1.000 |
| Poisson | 15,000 | sleep 2 ms | 1.002 | 1.001 |
| Poisson | 25,000 | sleep 2 ms | 0.996 | 1.002 |
| Poisson | 4,096 | sleep 20 ms | 1.004 | 1.040 |
| Poisson | 6,000 | sleep 20 ms | 0.999 | 1.003 |
| Poisson | 10,000 | sleep 20 ms | 0.983 | 0.993 |
| Poisson | 15,000 | sleep 20 ms | 0.979 | 1.004 |
| Poisson | 25,000 | sleep 20 ms | 0.994 | 0.999 |

## 6. Traces, floor 0 (medians per call, mean over rounds)

| Row | Size | State | Rule | First worker us | Runners | Caller share | Join wait us | Join timeout | Join wait p90 us |
|---|---|---|---|---|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | guided | 41.0 | 7.5 | 0.133 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 15,000 | sleep 2 ms | guidedJ | 33.9 | 7.0 | 0.160 | 15.3 | 0.000 | 20.6 |
| GammaCDF | 15,000 | sleep 2 ms | guidedNC | 58.3 | 6.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 2 ms | guided | 42.3 | 7.5 | 0.135 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 2 ms | guidedJ | 34.2 | 7.5 | 0.133 | 16.6 | 0.003 | 38.3 |
| GammaCDF | 20,000 | sleep 2 ms | guidedNC | 52.3 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 15,000 | sleep 20 ms | guided | 60.5 | 7.0 | 0.139 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 15,000 | sleep 20 ms | guidedJ | 59.2 | 7.0 | 0.147 | 22.2 | 0.026 | 30.2 |
| GammaCDF | 15,000 | sleep 20 ms | guidedNC | 64.3 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 20 ms | guided | 69.8 | 7.5 | 0.135 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 20 ms | guidedJ | 93.2 | 8.0 | 0.125 | 45.4 | 0.242 | 53.3 |
| GammaCDF | 20,000 | sleep 20 ms | guidedNC | 85.8 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 0 ms | guided | 8.4 | 8.0 | 0.188 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 0 ms | guidedJ | 8.4 | 8.0 | 0.125 | 3.6 | 0.000 | 4.7 |
| LogNormal | 4,096 | busy 0 ms | guidedNC | 8.9 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 0 ms | guided | 8.4 | 8.0 | 0.139 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 0 ms | guidedJ | 8.4 | 8.0 | 0.139 | 3.6 | 0.000 | 4.7 |
| LogNormal | 6,000 | busy 0 ms | guidedNC | 8.9 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 0 ms | guided | 8.5 | 8.0 | 0.147 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 0 ms | guidedJ | 8.5 | 8.0 | 0.134 | 3.5 | 0.000 | 4.8 |
| LogNormal | 10,000 | busy 0 ms | guidedNC | 9.2 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 0 ms | guided | 8.6 | 8.0 | 0.141 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 0 ms | guidedJ | 8.6 | 8.0 | 0.132 | 3.6 | 0.000 | 4.8 |
| LogNormal | 15,000 | busy 0 ms | guidedNC | 9.4 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 0 ms | guided | 8.7 | 8.0 | 0.133 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 0 ms | guidedJ | 8.8 | 8.0 | 0.128 | 4.7 | 0.000 | 5.7 |
| LogNormal | 25,000 | busy 0 ms | guidedNC | 9.5 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 2 ms | guided | 14.6 | 5.0 | 0.438 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 2 ms | guidedJ | 12.5 | 5.5 | 0.375 | 8.1 | 0.000 | 9.2 |
| LogNormal | 4,096 | busy 2 ms | guidedNC | 13.9 | 6.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 2 ms | guided | 14.4 | 7.0 | 0.392 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 2 ms | guidedJ | 12.6 | 7.0 | 0.352 | 8.2 | 0.000 | 9.4 |
| LogNormal | 6,000 | busy 2 ms | guidedNC | 14.3 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 2 ms | guided | 14.1 | 8.0 | 0.294 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 2 ms | guidedJ | 12.9 | 8.0 | 0.262 | 8.9 | 0.000 | 10.3 |
| LogNormal | 10,000 | busy 2 ms | guidedNC | 14.7 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 2 ms | guided | 14.2 | 8.0 | 0.239 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 2 ms | guidedJ | 13.1 | 8.0 | 0.226 | 9.0 | 0.000 | 10.2 |
| LogNormal | 15,000 | busy 2 ms | guidedNC | 14.8 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 2 ms | guided | 14.1 | 8.0 | 0.200 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 2 ms | guidedJ | 13.2 | 8.0 | 0.190 | 9.1 | 0.000 | 10.4 |
| LogNormal | 25,000 | busy 2 ms | guidedNC | 14.9 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 20 ms | guided | 15.1 | 6.0 | 0.438 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 20 ms | guidedJ | 12.7 | 6.0 | 0.375 | 8.4 | 0.000 | 9.7 |
| LogNormal | 4,096 | busy 20 ms | guidedNC | 13.4 | 6.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 20 ms | guided | 15.6 | 7.0 | 0.363 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 20 ms | guidedJ | 12.9 | 7.0 | 0.315 | 8.6 | 0.000 | 9.7 |
| LogNormal | 6,000 | busy 20 ms | guidedNC | 13.9 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 20 ms | guided | 14.3 | 8.0 | 0.272 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 20 ms | guidedJ | 13.2 | 8.0 | 0.262 | 9.1 | 0.000 | 14.1 |
| LogNormal | 10,000 | busy 20 ms | guidedNC | 14.9 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 20 ms | guided | 14.9 | 8.0 | 0.235 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 20 ms | guidedJ | 13.4 | 8.0 | 0.222 | 8.6 | 0.000 | 14.3 |
| LogNormal | 15,000 | busy 20 ms | guidedNC | 14.9 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 20 ms | guided | 14.4 | 8.0 | 0.193 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 20 ms | guidedJ | 13.5 | 8.0 | 0.182 | 8.8 | 0.000 | 12.1 |
| LogNormal | 25,000 | busy 20 ms | guidedNC | 14.8 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 2 ms | guided | 81.2 | 6.5 | 0.312 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 2 ms | guidedJ | 83.2 | 7.0 | 0.250 | 42.4 | 0.147 | 52.2 |
| LogNormal | 4,096 | sleep 2 ms | guidedNC | 85.1 | 6.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 2 ms | guided | 81.4 | 7.5 | 0.277 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 2 ms | guidedJ | 84.1 | 8.0 | 0.224 | 44.0 | 0.124 | 52.1 |
| LogNormal | 6,000 | sleep 2 ms | guidedNC | 86.1 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 2 ms | guided | 81.2 | 8.0 | 0.228 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 2 ms | guidedJ | 84.0 | 8.0 | 0.182 | 44.1 | 0.124 | 52.4 |
| LogNormal | 10,000 | sleep 2 ms | guidedNC | 88.6 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 2 ms | guided | 81.2 | 8.0 | 0.201 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 2 ms | guidedJ | 84.4 | 8.0 | 0.166 | 45.2 | 0.170 | 52.8 |
| LogNormal | 15,000 | sleep 2 ms | guidedNC | 86.1 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 2 ms | guided | 81.8 | 8.0 | 0.171 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 2 ms | guidedJ | 82.7 | 8.0 | 0.149 | 43.8 | 0.129 | 52.2 |
| LogNormal | 25,000 | sleep 2 ms | guidedNC | 85.7 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 20 ms | guided | 81.7 | 6.0 | 0.344 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 20 ms | guidedJ | 85.6 | 7.0 | 0.250 | 40.9 | 0.161 | 54.0 |
| LogNormal | 4,096 | sleep 20 ms | guidedNC | 86.2 | 6.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 20 ms | guided | 83.6 | 7.0 | 0.277 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 20 ms | guidedJ | 85.8 | 7.5 | 0.203 | 42.3 | 0.102 | 110.4 |
| LogNormal | 6,000 | sleep 20 ms | guidedNC | 89.8 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 20 ms | guided | 83.7 | 8.0 | 0.230 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 20 ms | guidedJ | 85.5 | 8.0 | 0.176 | 42.7 | 0.173 | 141.4 |
| LogNormal | 10,000 | sleep 20 ms | guidedNC | 87.8 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 20 ms | guided | 82.2 | 8.0 | 0.201 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 20 ms | guidedJ | 85.2 | 8.0 | 0.151 | 43.8 | 0.102 | 54.0 |
| LogNormal | 15,000 | sleep 20 ms | guidedNC | 90.2 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 20 ms | guided | 82.4 | 8.0 | 0.170 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 20 ms | guidedJ | 86.4 | 8.0 | 0.148 | 44.4 | 0.122 | 212.8 |
| LogNormal | 25,000 | sleep 20 ms | guidedNC | 88.7 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 0 ms | guided | 8.2 | 8.0 | 0.125 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 0 ms | guidedJ | 8.4 | 8.0 | 0.125 | 3.6 | 0.000 | 4.7 |
| Poisson | 4,096 | busy 0 ms | guidedNC | 8.6 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 0 ms | guided | 8.6 | 8.0 | 0.139 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 0 ms | guidedJ | 8.5 | 8.0 | 0.139 | 3.6 | 0.000 | 4.8 |
| Poisson | 6,000 | busy 0 ms | guidedNC | 9.2 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 0 ms | guided | 8.5 | 8.0 | 0.134 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 0 ms | guidedJ | 8.7 | 8.0 | 0.129 | 4.6 | 0.000 | 5.3 |
| Poisson | 10,000 | busy 0 ms | guidedNC | 9.3 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 0 ms | guided | 8.6 | 8.0 | 0.134 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 0 ms | guidedJ | 8.9 | 8.0 | 0.131 | 4.7 | 0.000 | 5.7 |
| Poisson | 15,000 | busy 0 ms | guidedNC | 9.5 | 7.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 0 ms | guided | 8.9 | 8.0 | 0.131 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 0 ms | guidedJ | 9.1 | 8.0 | 0.128 | 4.7 | 0.000 | 5.8 |
| Poisson | 25,000 | busy 0 ms | guidedNC | 9.7 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 2 ms | guided | 11.2 | 8.0 | 0.250 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 2 ms | guidedJ | 12.2 | 8.0 | 0.250 | 7.7 | 0.000 | 9.6 |
| Poisson | 4,096 | busy 2 ms | guidedNC | 14.9 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 2 ms | guided | 11.6 | 8.0 | 0.235 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 2 ms | guidedJ | 12.3 | 8.0 | 0.208 | 7.9 | 0.000 | 9.8 |
| Poisson | 6,000 | busy 2 ms | guidedNC | 15.0 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 2 ms | guided | 11.5 | 8.0 | 0.192 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 2 ms | guidedJ | 12.6 | 8.0 | 0.179 | 8.7 | 0.001 | 11.2 |
| Poisson | 10,000 | busy 2 ms | guidedNC | 14.9 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 2 ms | guided | 11.2 | 8.0 | 0.167 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 2 ms | guidedJ | 12.6 | 8.0 | 0.164 | 8.6 | 0.000 | 12.2 |
| Poisson | 15,000 | busy 2 ms | guidedNC | 15.8 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 2 ms | guided | 11.4 | 8.0 | 0.151 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 2 ms | guidedJ | 12.6 | 8.0 | 0.146 | 8.6 | 0.000 | 10.1 |
| Poisson | 25,000 | busy 2 ms | guidedNC | 14.9 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 20 ms | guided | 12.2 | 8.0 | 0.250 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 20 ms | guidedJ | 13.2 | 8.0 | 0.250 | 8.2 | 0.000 | 10.2 |
| Poisson | 4,096 | busy 20 ms | guidedNC | 15.2 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 20 ms | guided | 12.6 | 8.0 | 0.235 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 20 ms | guidedJ | 13.4 | 8.0 | 0.192 | 8.1 | 0.000 | 11.1 |
| Poisson | 6,000 | busy 20 ms | guidedNC | 15.4 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 20 ms | guided | 12.2 | 8.0 | 0.192 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 20 ms | guidedJ | 13.4 | 8.0 | 0.179 | 8.7 | 0.000 | 11.8 |
| Poisson | 10,000 | busy 20 ms | guidedNC | 15.0 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 20 ms | guided | 12.2 | 8.0 | 0.169 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 20 ms | guidedJ | 13.8 | 8.0 | 0.163 | 8.6 | 0.000 | 13.1 |
| Poisson | 15,000 | busy 20 ms | guidedNC | 15.9 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 20 ms | guided | 11.9 | 8.0 | 0.151 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 20 ms | guidedJ | 13.8 | 8.0 | 0.146 | 8.7 | 0.000 | 12.1 |
| Poisson | 25,000 | busy 20 ms | guidedNC | 15.3 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 2 ms | guided | 78.5 | 8.0 | 0.188 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 2 ms | guidedJ | 84.3 | 8.0 | 0.188 | 45.5 | 0.163 | 52.6 |
| Poisson | 4,096 | sleep 2 ms | guidedNC | 87.1 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 2 ms | guided | 78.7 | 8.0 | 0.192 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 2 ms | guidedJ | 84.2 | 8.0 | 0.154 | 44.2 | 0.118 | 52.4 |
| Poisson | 6,000 | sleep 2 ms | guidedNC | 86.3 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 2 ms | guided | 77.4 | 8.0 | 0.173 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 2 ms | guidedJ | 82.8 | 8.0 | 0.147 | 43.3 | 0.107 | 52.1 |
| Poisson | 10,000 | sleep 2 ms | guidedNC | 87.1 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 2 ms | guided | 80.1 | 8.0 | 0.149 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 2 ms | guidedJ | 85.9 | 8.0 | 0.145 | 46.4 | 0.175 | 52.8 |
| Poisson | 15,000 | sleep 2 ms | guidedNC | 84.3 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 2 ms | guided | 80.7 | 8.0 | 0.143 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 2 ms | guidedJ | 85.7 | 8.0 | 0.136 | 44.9 | 0.229 | 53.4 |
| Poisson | 25,000 | sleep 2 ms | guidedNC | 88.6 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 20 ms | guided | 81.4 | 8.0 | 0.188 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 20 ms | guidedJ | 85.3 | 8.0 | 0.188 | 39.7 | 0.091 | 53.2 |
| Poisson | 4,096 | sleep 20 ms | guidedNC | 94.2 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 20 ms | guided | 79.7 | 8.0 | 0.192 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 20 ms | guidedJ | 85.1 | 8.0 | 0.139 | 40.5 | 0.133 | 65.4 |
| Poisson | 6,000 | sleep 20 ms | guidedNC | 92.9 | 7.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 20 ms | guided | 80.3 | 8.0 | 0.173 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 20 ms | guidedJ | 83.9 | 8.0 | 0.144 | 42.7 | 0.143 | 206.3 |
| Poisson | 10,000 | sleep 20 ms | guidedNC | 87.8 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 20 ms | guided | 80.6 | 8.0 | 0.149 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 20 ms | guidedJ | 88.4 | 8.0 | 0.141 | 43.7 | 0.194 | 248.7 |
| Poisson | 15,000 | sleep 20 ms | guidedNC | 89.8 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 20 ms | guided | 82.8 | 8.0 | 0.143 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 20 ms | guidedJ | 87.7 | 8.0 | 0.134 | 45.0 | 0.135 | 355.4 |
| Poisson | 25,000 | sleep 20 ms | guidedNC | 96.5 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |

## 7. vec per process (the bimodality guard): ns/element by round, max ÷ min

| Row | Size | State | Rounds | max ÷ min |
|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | 793.05, 788.31 | 1.01 |
| GammaCDF | 20,000 | sleep 2 ms | 789.77, 784.95 | 1.01 |
| GammaCDF | 15,000 | sleep 20 ms | 1526.89, 1608.23 | 1.05 |
| GammaCDF | 20,000 | sleep 20 ms | 1258.46, 1206.97 | 1.04 |
| LogNormal | 4,096 | busy 0 ms | 11.97, 11.98 | 1.00 |
| LogNormal | 6,000 | busy 0 ms | 11.92, 11.98 | 1.00 |
| LogNormal | 10,000 | busy 0 ms | 11.97, 11.99 | 1.00 |
| LogNormal | 15,000 | busy 0 ms | 12.12, 12.10 | 1.00 |
| LogNormal | 25,000 | busy 0 ms | 12.28, 12.24 | 1.00 |
| LogNormal | 4,096 | busy 2 ms | 12.42, 12.49 | 1.01 |
| LogNormal | 6,000 | busy 2 ms | 12.33, 12.32 | 1.00 |
| LogNormal | 10,000 | busy 2 ms | 12.28, 12.27 | 1.00 |
| LogNormal | 15,000 | busy 2 ms | 12.27, 12.24 | 1.00 |
| LogNormal | 25,000 | busy 2 ms | 12.36, 12.36 | 1.00 |
| LogNormal | 4,096 | busy 20 ms | 12.58, 12.58 | 1.00 |
| LogNormal | 6,000 | busy 20 ms | 12.44, 12.44 | 1.00 |
| LogNormal | 10,000 | busy 20 ms | 12.30, 12.30 | 1.00 |
| LogNormal | 15,000 | busy 20 ms | 12.34, 12.29 | 1.00 |
| LogNormal | 25,000 | busy 20 ms | 12.41, 12.38 | 1.00 |
| LogNormal | 4,096 | sleep 2 ms | 42.48, 42.15 | 1.01 |
| LogNormal | 6,000 | sleep 2 ms | 41.84, 41.46 | 1.01 |
| LogNormal | 10,000 | sleep 2 ms | 41.20, 40.52 | 1.02 |
| LogNormal | 15,000 | sleep 2 ms | 42.90, 44.01 | 1.03 |
| LogNormal | 25,000 | sleep 2 ms | 42.19, 43.23 | 1.02 |
| LogNormal | 4,096 | sleep 20 ms | 42.81, 41.73 | 1.03 |
| LogNormal | 6,000 | sleep 20 ms | 42.32, 41.05 | 1.03 |
| LogNormal | 10,000 | sleep 20 ms | 40.98, 40.50 | 1.01 |
| LogNormal | 15,000 | sleep 20 ms | 43.18, 42.60 | 1.01 |
| LogNormal | 25,000 | sleep 20 ms | 42.11, 42.76 | 1.02 |
| Poisson | 4,096 | busy 0 ms | 34.09, 34.09 | 1.00 |
| Poisson | 6,000 | busy 0 ms | 34.01, 34.00 | 1.00 |
| Poisson | 10,000 | busy 0 ms | 33.97, 33.98 | 1.00 |
| Poisson | 15,000 | busy 0 ms | 34.12, 34.13 | 1.00 |
| Poisson | 25,000 | busy 0 ms | 34.10, 34.10 | 1.00 |
| Poisson | 4,096 | busy 2 ms | 34.11, 34.11 | 1.00 |
| Poisson | 6,000 | busy 2 ms | 34.02, 34.02 | 1.00 |
| Poisson | 10,000 | busy 2 ms | 33.98, 33.99 | 1.00 |
| Poisson | 15,000 | busy 2 ms | 34.10, 34.11 | 1.00 |
| Poisson | 25,000 | busy 2 ms | 34.09, 34.10 | 1.00 |
| Poisson | 4,096 | busy 20 ms | 34.21, 34.15 | 1.00 |
| Poisson | 6,000 | busy 20 ms | 34.09, 34.05 | 1.00 |
| Poisson | 10,000 | busy 20 ms | 34.03, 34.03 | 1.00 |
| Poisson | 15,000 | busy 20 ms | 34.12, 34.12 | 1.00 |
| Poisson | 25,000 | busy 20 ms | 34.11, 34.11 | 1.00 |
| Poisson | 4,096 | sleep 2 ms | 113.97, 107.90 | 1.06 |
| Poisson | 6,000 | sleep 2 ms | 114.71, 112.31 | 1.02 |
| Poisson | 10,000 | sleep 2 ms | 109.64, 109.70 | 1.00 |
| Poisson | 15,000 | sleep 2 ms | 108.72, 108.83 | 1.00 |
| Poisson | 25,000 | sleep 2 ms | 107.92, 108.04 | 1.00 |
| Poisson | 4,096 | sleep 20 ms | 108.22, 107.87 | 1.00 |
| Poisson | 6,000 | sleep 20 ms | 112.58, 112.58 | 1.00 |
| Poisson | 10,000 | sleep 20 ms | 109.64, 111.05 | 1.01 |
| Poisson | 15,000 | sleep 20 ms | 108.86, 109.12 | 1.00 |
| Poisson | 25,000 | sleep 20 ms | 108.53, 108.14 | 1.00 |

Cells with vec max ÷ min above 1.3: 0
