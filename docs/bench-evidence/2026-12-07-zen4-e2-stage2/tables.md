# E2 stage 2, floor rules: C:\Users\gdwol\Development\libstats-proto-pool-wake\docs\bench-evidence\2026-12-07-zen4-e2-stage2

## 0. Integrity

- timed rows: 3024; rounds: [1, 2]; join bounds: [50] us
- rows not bit-identical: 0
- sleeping cells over 1.5x the gap asked: 88
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3105 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3108 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3155 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3155 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3158 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3100 us
  - r1_sleep_cheap.csv ('Poisson', 6000, 'sleep', 2000) achieved 3135 us
  - r1_sleep_cheap.csv ('Poisson', 6000, 'sleep', 2000) achieved 3150 us
  - r1_sleep_cheap.csv ('Poisson', 6000, 'sleep', 2000) achieved 3101 us
  - r1_sleep_cheap.csv ('LogNormal', 4096, 'sleep', 2000) achieved 3094 us
  - r1_sleep_cheap.csv ('LogNormal', 4096, 'sleep', 2000) achieved 3140 us
  - r1_sleep_cheap.csv ('LogNormal', 4096, 'sleep', 2000) achieved 3109 us
  - r1_sleep_cheap.csv ('LogNormal', 4096, 'sleep', 2000) achieved 3128 us
  - r1_sleep_cheap.csv ('LogNormal', 4096, 'sleep', 2000) achieved 3115 us
  - r1_sleep_cheap.csv ('LogNormal', 4096, 'sleep', 2000) achieved 3122 us
  - r1_sleep_cheap.csv ('LogNormal', 4096, 'sleep', 2000) achieved 3098 us
  - r1_sleep_cheap.csv ('LogNormal', 4096, 'sleep', 2000) achieved 3106 us
  - r1_sleep_cheap.csv ('LogNormal', 4096, 'sleep', 2000) achieved 3114 us
  - r1_sleep_cheap.csv ('LogNormal', 4096, 'sleep', 2000) achieved 3091 us
  - r1_sleep_cheap.csv ('LogNormal', 4096, 'sleep', 2000) achieved 3098 us

## 1. Cost estimates (ns per element, vec of 10,000 back to back, per process)

| File | GammaCDF | LogNormal | Poisson | tier |
|---|---|---|---|---|
| r1_busy_cheap.csv |  | 2.06 | 10.40 | 4.63 |
| r1_sleep_cheap.csv |  | 2.06 | 10.41 | 4.63 |
| r1_sleep_gamma.csv | 104.70 | 2.08 | 10.40 | 4.65 |
| r2_busy_cheap.csv |  | 2.06 | 10.40 | 4.63 |
| r2_sleep_cheap.csv |  | 2.08 | 10.40 | 4.65 |
| r2_sleep_gamma.csv | 104.27 | 2.07 | 10.41 | 4.64 |

Spread over processes: GammaCDF 104.27–104.70 (max/min 1.00); LogNormal 2.06–2.08 (max/min 1.01); Poisson 10.40–10.41 (max/min 1.00); tier 4.63–4.65 (max/min 1.00)

## 2. Per cell: vec and each rule at floor 0 (ns/element, mean of rounds), best schedule

| Row | Size | State | vec | guided | guidedNC | guidedJ | Best | Best ÷ vec |
|---|---|---|---|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | 132.72 | 22.50 | 22.87 | 23.10 | guided 22.50 | 0.17 |
| GammaCDF | 20,000 | sleep 2 ms | 128.28 | 22.50 | 22.59 | 22.57 | guided/F25r 22.40 | 0.17 |
| GammaCDF | 15,000 | sleep 20 ms | 134.68 | 26.95 | 28.13 | 27.54 | guided 26.95 | 0.20 |
| GammaCDF | 20,000 | sleep 20 ms | 122.11 | 25.96 | 26.39 | 25.91 | guided/F100r 25.41 | 0.21 |
| LogNormal | 4,096 | busy 0 ms | 2.08 | 2.33 | 4.48 | 4.17 | guided/F100r 2.08 | 1.00 |
| LogNormal | 6,000 | busy 0 ms | 2.07 | 1.46 | 3.04 | 2.88 | guided 1.46 | 0.71 |
| LogNormal | 10,000 | busy 0 ms | 2.06 | 0.95 | 1.56 | 1.10 | guided 0.95 | 0.46 |
| LogNormal | 15,000 | busy 0 ms | 2.06 | 0.77 | 1.15 | 0.82 | guided 0.77 | 0.38 |
| LogNormal | 25,000 | busy 0 ms | 2.05 | 0.62 | 0.89 | 0.65 | guided 0.62 | 0.30 |
| LogNormal | 4,096 | busy 2 ms | 2.16 | 5.16 | 5.10 | 5.32 | guided/F10r 2.14 | 0.99 |
| LogNormal | 6,000 | busy 2 ms | 2.12 | 3.73 | 3.64 | 3.76 | guided/F100t 2.12 | 1.00 |
| LogNormal | 10,000 | busy 2 ms | 2.10 | 2.50 | 2.42 | 2.49 | guidedJ/F100t 2.09 | 1.00 |
| LogNormal | 15,000 | busy 2 ms | 2.07 | 1.90 | 2.09 | 1.90 | guided/F10t 1.74 | 0.84 |
| LogNormal | 25,000 | busy 2 ms | 2.09 | 1.25 | 1.46 | 1.27 | guided/F10t 1.24 | 0.59 |
| LogNormal | 4,096 | busy 20 ms | 3.00 | 7.91 | 8.89 | 7.87 | guidedNC/F50r 2.76 | 0.92 |
| LogNormal | 6,000 | busy 20 ms | 2.80 | 6.20 | 7.52 | 5.72 | guidedNC/F50r 2.58 | 0.92 |
| LogNormal | 10,000 | busy 20 ms | 2.67 | 4.47 | 5.00 | 4.51 | guided/F100t 2.53 | 0.95 |
| LogNormal | 15,000 | busy 20 ms | 2.62 | 3.24 | 3.82 | 3.42 | guidedNC/F50r 2.48 | 0.95 |
| LogNormal | 25,000 | busy 20 ms | 2.43 | 2.28 | 2.60 | 2.32 | guided 2.28 | 0.94 |
| LogNormal | 4,096 | sleep 2 ms | 6.78 | 7.79 | 7.61 | 7.51 | guided/F25t 4.15 | 0.61 |
| LogNormal | 6,000 | sleep 2 ms | 4.88 | 5.44 | 5.54 | 5.34 | guidedNC/F100t 4.79 | 0.98 |
| LogNormal | 10,000 | sleep 2 ms | 4.88 | 3.45 | 3.70 | 3.42 | guidedJ 3.42 | 0.70 |
| LogNormal | 15,000 | sleep 2 ms | 4.37 | 2.47 | 3.15 | 2.47 | guidedJ 2.47 | 0.56 |
| LogNormal | 25,000 | sleep 2 ms | 4.04 | 2.06 | 2.37 | 1.97 | guidedJ/F10r 1.88 | 0.47 |
| LogNormal | 4,096 | sleep 20 ms | 8.07 | 24.26 | 23.16 | 22.30 | guided/F100t 7.69 | 0.95 |
| LogNormal | 6,000 | sleep 20 ms | 6.78 | 16.62 | 15.18 | 16.96 | guidedNC/F25r 5.45 | 0.80 |
| LogNormal | 10,000 | sleep 20 ms | 5.33 | 10.28 | 11.33 | 10.73 | vec 5.33 | 1.00 |
| LogNormal | 15,000 | sleep 20 ms | 5.72 | 7.83 | 6.34 | 8.00 | guidedJ/F50r 5.12 | 0.90 |
| LogNormal | 25,000 | sleep 20 ms | 5.36 | 4.51 | 4.61 | 4.58 | guided/F50r 4.39 | 0.82 |
| Poisson | 4,096 | busy 0 ms | 10.45 | 5.40 | 5.72 | 5.38 | guidedJ 5.38 | 0.52 |
| Poisson | 6,000 | busy 0 ms | 10.40 | 4.12 | 4.96 | 4.18 | guidedJ/F10r 3.81 | 0.37 |
| Poisson | 10,000 | busy 0 ms | 10.40 | 3.29 | 3.94 | 3.31 | guided 3.29 | 0.32 |
| Poisson | 15,000 | busy 0 ms | 10.39 | 2.90 | 3.32 | 2.95 | guided 2.90 | 0.28 |
| Poisson | 25,000 | busy 0 ms | 10.43 | 2.57 | 2.79 | 2.57 | guided/F10r 2.55 | 0.24 |
| Poisson | 4,096 | busy 2 ms | 10.52 | 8.54 | 9.29 | 8.94 | guided/F25r 8.19 | 0.78 |
| Poisson | 6,000 | busy 2 ms | 10.47 | 6.46 | 7.20 | 6.63 | guided/F10r 6.11 | 0.58 |
| Poisson | 10,000 | busy 2 ms | 10.45 | 5.07 | 5.59 | 4.88 | guided/F10r 4.70 | 0.45 |
| Poisson | 15,000 | busy 2 ms | 10.51 | 3.98 | 4.57 | 3.95 | guidedJ/F10r 3.93 | 0.37 |
| Poisson | 25,000 | busy 2 ms | 11.37 | 3.52 | 3.85 | 3.27 | guided/F25r 3.19 | 0.28 |
| Poisson | 4,096 | busy 20 ms | 11.73 | 13.53 | 14.62 | 14.78 | guidedJ/F50t 11.36 | 0.97 |
| Poisson | 6,000 | busy 20 ms | 12.12 | 10.34 | 10.81 | 10.18 | guidedJ 10.18 | 0.84 |
| Poisson | 10,000 | busy 20 ms | 12.18 | 7.11 | 7.79 | 7.34 | guided 7.11 | 0.58 |
| Poisson | 15,000 | busy 20 ms | 12.53 | 5.49 | 6.06 | 5.45 | guidedJ 5.45 | 0.44 |
| Poisson | 25,000 | busy 20 ms | 12.49 | 4.13 | 4.48 | 4.25 | guided 4.13 | 0.33 |
| Poisson | 4,096 | sleep 2 ms | 20.35 | 12.17 | 12.79 | 11.41 | guidedJ/F10r 10.93 | 0.54 |
| Poisson | 6,000 | sleep 2 ms | 19.98 | 8.73 | 9.68 | 8.50 | guided/F10r 8.08 | 0.40 |
| Poisson | 10,000 | sleep 2 ms | 19.48 | 6.27 | 6.91 | 6.21 | guided/F10r 5.78 | 0.30 |
| Poisson | 15,000 | sleep 2 ms | 19.18 | 5.05 | 5.40 | 5.06 | guided/F25r 4.92 | 0.26 |
| Poisson | 25,000 | sleep 2 ms | 19.21 | 4.02 | 4.35 | 4.04 | guided 4.02 | 0.21 |
| Poisson | 4,096 | sleep 20 ms | 20.96 | 23.95 | 25.50 | 24.44 | guided/F10t 20.34 | 0.97 |
| Poisson | 6,000 | sleep 20 ms | 20.34 | 15.97 | 13.72 | 15.62 | guidedNC 13.72 | 0.67 |
| Poisson | 10,000 | sleep 20 ms | 19.80 | 11.57 | 12.19 | 12.66 | guidedJ/F10r 11.09 | 0.56 |
| Poisson | 15,000 | sleep 20 ms | 19.59 | 8.63 | 9.21 | 9.09 | guided/F10r 7.67 | 0.39 |
| Poisson | 25,000 | sleep 20 ms | 19.39 | 6.37 | 6.47 | 6.08 | guidedJ/F10t 5.78 | 0.30 |

## 3. Floors: time ÷ the cell's best, geometric mean (worst) over each state's cells

Floor 0 wakes every helper; a floor wakes floor(N × cost ÷ F) helpers, none = the caller alone. Cheap rows (Poisson, LogNormal) and Gamma CDF apart: the tier's cost is the cheap rows' geometric mean, so it under-helps Gamma CDF by design.

### cheap rows

| Rule | Cost | Floor | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|---|---|---|
| guided | - | 0 | 1.021 (1.12) | 1.222 (2.42) | 1.345 (2.87) | 1.122 (1.88) | 1.483 (3.15) |
| guided | row | 10 | 1.180 (1.76) | 1.082 (1.31) | 1.188 (1.69) | 1.101 (1.65) | 1.242 (1.88) |
| guided | row | 25 | 1.364 (2.16) | 1.112 (1.51) | 1.129 (1.25) | 1.321 (2.06) | 1.157 (1.45) |
| guided | row | 50 | 1.627 (2.65) | 1.217 (1.59) | 1.138 (1.41) | 1.430 (1.88) | 1.213 (1.51) |
| guided | row | 100 | 1.999 (3.30) | 1.380 (1.93) | 1.194 (1.86) | 1.729 (2.51) | 1.301 (1.93) |
| guided | tier | 10 | 1.175 (1.64) | 1.194 (1.80) | 1.321 (2.44) | 1.164 (1.62) | 1.409 (3.00) |
| guided | tier | 25 | 1.508 (1.96) | 1.249 (1.69) | 1.254 (1.59) | 1.374 (1.88) | 1.349 (1.96) |
| guided | tier | 50 | 1.918 (3.17) | 1.391 (2.22) | 1.268 (1.91) | 1.776 (3.40) | 1.342 (1.90) |
| guided | tier | 100 | 2.140 (3.58) | 1.475 (2.69) | 1.281 (2.28) | 1.989 (3.92) | 1.360 (2.55) |
| guidedNC | - | 0 | 1.418 (2.16) | 1.311 (2.39) | 1.503 (3.22) | 1.220 (1.83) | 1.456 (3.01) |
| guidedNC | row | 10 | 1.479 (2.28) | 1.475 (2.86) | 1.521 (3.75) | 1.221 (1.47) | 1.429 (2.99) |
| guidedNC | row | 25 | 1.829 (3.60) | 1.512 (2.43) | 1.477 (2.62) | 1.482 (2.07) | 1.353 (2.01) |
| guidedNC | row | 50 | 2.201 (4.93) | 1.599 (3.06) | 1.445 (2.36) | 1.737 (2.70) | 1.418 (1.98) |
| guidedNC | row | 100 | 2.490 (4.65) | 1.735 (4.57) | 1.477 (3.86) | 2.058 (3.94) | 1.529 (3.08) |
| guidedNC | tier | 10 | 1.698 (2.47) | 1.741 (3.45) | 1.829 (4.09) | 1.398 (2.12) | 1.649 (3.06) |
| guidedNC | tier | 25 | 2.405 (4.59) | 2.077 (3.77) | 2.053 (3.72) | 1.778 (3.51) | 1.823 (3.25) |
| guidedNC | tier | 50 | 2.427 (4.73) | 1.817 (4.68) | 1.584 (3.81) | 2.010 (3.92) | 1.592 (3.09) |
| guidedNC | tier | 100 | 2.573 (5.33) | 1.789 (5.68) | 1.511 (4.83) | 2.167 (4.78) | 1.560 (3.68) |
| guidedJ | - | 0 | 1.191 (2.01) | 1.222 (2.49) | 1.362 (2.85) | 1.099 (1.81) | 1.500 (3.11) |
| guidedJ | row | 10 | 1.191 (1.76) | 1.127 (1.59) | 1.274 (3.18) | 1.167 (1.90) | 1.406 (2.79) |
| guidedJ | row | 25 | 1.392 (2.16) | 1.153 (1.50) | 1.209 (1.73) | 1.300 (1.96) | 1.299 (1.67) |
| guidedJ | row | 50 | 1.640 (2.65) | 1.273 (1.75) | 1.197 (1.41) | 1.467 (1.82) | 1.257 (1.60) |
| guidedJ | row | 100 | 2.012 (3.29) | 1.410 (2.10) | 1.245 (1.92) | 1.851 (2.53) | 1.351 (1.90) |
| guidedJ | tier | 10 | 1.213 (1.63) | 1.281 (2.17) | 1.518 (4.04) | 1.316 (3.23) | 1.559 (2.74) |
| guidedJ | tier | 25 | 1.552 (1.94) | 1.362 (1.92) | 1.499 (3.11) | 1.469 (1.92) | 1.509 (2.52) |
| guidedJ | tier | 50 | 1.940 (3.17) | 1.425 (2.22) | 1.335 (1.97) | 1.821 (3.40) | 1.437 (1.93) |
| guidedJ | tier | 100 | 2.153 (3.58) | 1.505 (2.73) | 1.332 (2.29) | 2.090 (3.92) | 1.448 (2.55) |

Best floor (us) per rule and cost, cheap rows (geometric mean in brackets):

| Rule | Cost | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|---|---|
| guided | row | 0 (1.021) | 10 (1.082) | 25 (1.129) | 10 (1.101) | 25 (1.157) |
| guided | tier | 0 (1.021) | 10 (1.194) | 25 (1.254) | 0 (1.122) | 50 (1.342) |
| guidedNC | row | 0 (1.418) | 0 (1.311) | 50 (1.445) | 0 (1.220) | 25 (1.353) |
| guidedNC | tier | 0 (1.418) | 0 (1.311) | 0 (1.503) | 0 (1.220) | 0 (1.456) |
| guidedJ | row | 10 (1.191) | 10 (1.127) | 50 (1.197) | 0 (1.099) | 50 (1.257) |
| guidedJ | tier | 0 (1.191) | 0 (1.222) | 100 (1.332) | 0 (1.099) | 50 (1.437) |

### Gamma CDF

| Rule | Cost | Floor | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|
| guided | - | 0 | 1.002 (1.00) | 1.011 (1.02) |
| guided | row | 10 | 1.012 (1.02) | 1.026 (1.03) |
| guided | row | 25 | 1.004 (1.01) | 1.024 (1.03) |
| guided | row | 50 | 1.006 (1.01) | 1.029 (1.03) |
| guided | row | 100 | 1.005 (1.01) | 1.013 (1.03) |
| guided | tier | 10 | 1.156 (1.25) | 1.194 (1.32) |
| guided | tier | 25 | 2.221 (2.45) | 2.139 (2.27) |
| guided | tier | 50 | 3.385 (3.50) | 2.965 (2.98) |
| guided | tier | 100 | 5.692 (5.76) | 4.847 (4.90) |
| guidedNC | - | 0 | 1.013 (1.02) | 1.041 (1.04) |
| guidedNC | row | 10 | 1.007 (1.01) | 1.023 (1.02) |
| guidedNC | row | 25 | 1.021 (1.02) | 1.021 (1.02) |
| guidedNC | row | 50 | 1.015 (1.03) | 1.031 (1.03) |
| guidedNC | row | 100 | 1.020 (1.03) | 1.014 (1.02) |
| guidedNC | tier | 10 | 1.284 (1.37) | 1.267 (1.42) |
| guidedNC | tier | 25 | 3.192 (3.57) | 2.651 (3.01) |
| guidedNC | tier | 50 | 6.142 (6.26) | 5.138 (5.17) |
| guidedNC | tier | 100 | 5.610 (5.71) | 4.842 (4.92) |
| guidedJ | - | 0 | 1.017 (1.03) | 1.021 (1.02) |
| guidedJ | row | 10 | 1.005 (1.01) | 1.032 (1.04) |
| guidedJ | row | 25 | 1.002 (1.00) | 1.027 (1.03) |
| guidedJ | row | 50 | 1.003 (1.00) | 1.040 (1.05) |
| guidedJ | row | 100 | 1.010 (1.01) | 1.020 (1.03) |
| guidedJ | tier | 10 | 1.172 (1.29) | 1.204 (1.33) |
| guidedJ | tier | 25 | 2.281 (2.45) | 2.137 (2.30) |
| guidedJ | tier | 50 | 3.429 (3.50) | 2.904 (2.91) |
| guidedJ | tier | 100 | 5.532 (5.66) | 4.764 (4.79) |

Best floor (us) per rule and cost, Gamma CDF (geometric mean in brackets):

| Rule | Cost | sleep 2 ms | sleep 20 ms |
|---|---|---|---|
| guided | row | 0 (1.002) | 0 (1.011) |
| guided | tier | 0 (1.002) | 0 (1.011) |
| guidedNC | row | 10 (1.007) | 100 (1.014) |
| guidedNC | tier | 0 (1.013) | 0 (1.041) |
| guidedJ | row | 25 (1.002) | 100 (1.020) |
| guidedJ | tier | 0 (1.017) | 0 (1.021) |

## 4. guidedJ against guided and guidedNC, floor 0, round by round

| Row | Size | State | guided ÷ guidedNC | guidedJ ÷ guidedNC | guidedJ ÷ guided |
|---|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | 0.98, 0.99 | 1.00, 1.02 | 1.02, 1.04 |
| GammaCDF | 20,000 | sleep 2 ms | 1.01, 0.99 | 1.00, 1.00 | 0.99, 1.01 |
| GammaCDF | 15,000 | sleep 20 ms | 0.95, 0.97 | 0.99, 0.97 | 1.05, 1.00 |
| GammaCDF | 20,000 | sleep 20 ms | 1.01, 0.96 | 1.00, 0.96 | 1.00, 1.00 |
| LogNormal | 4,096 | busy 0 ms | 0.48, 0.56 | 0.93, 0.93 | 1.93, 1.67 |
| LogNormal | 6,000 | busy 0 ms | 0.47, 0.49 | 0.93, 0.96 | 1.98, 1.97 |
| LogNormal | 10,000 | busy 0 ms | 0.61, 0.61 | 0.71, 0.70 | 1.16, 1.15 |
| LogNormal | 15,000 | busy 0 ms | 0.66, 0.68 | 0.70, 0.73 | 1.07, 1.06 |
| LogNormal | 25,000 | busy 0 ms | 0.69, 0.70 | 0.72, 0.73 | 1.05, 1.04 |
| LogNormal | 4,096 | busy 2 ms | 1.00, 1.02 | 1.06, 1.02 | 1.06, 1.00 |
| LogNormal | 6,000 | busy 2 ms | 1.03, 1.02 | 1.03, 1.04 | 1.00, 1.02 |
| LogNormal | 10,000 | busy 2 ms | 0.98, 1.09 | 0.96, 1.11 | 0.98, 1.02 |
| LogNormal | 15,000 | busy 2 ms | 0.91, 0.91 | 0.91, 0.91 | 1.00, 1.00 |
| LogNormal | 25,000 | busy 2 ms | 0.85, 0.85 | 0.90, 0.84 | 1.05, 0.98 |
| LogNormal | 4,096 | busy 20 ms | 0.92, 0.86 | 0.94, 0.83 | 1.02, 0.97 |
| LogNormal | 6,000 | busy 20 ms | 0.83, 0.82 | 0.79, 0.74 | 0.94, 0.90 |
| LogNormal | 10,000 | busy 20 ms | 0.92, 0.86 | 0.95, 0.86 | 1.03, 0.99 |
| LogNormal | 15,000 | busy 20 ms | 0.84, 0.85 | 0.92, 0.87 | 1.10, 1.01 |
| LogNormal | 25,000 | busy 20 ms | 0.89, 0.86 | 0.92, 0.86 | 1.03, 1.01 |
| LogNormal | 4,096 | sleep 2 ms | 0.99, 1.06 | 0.96, 1.02 | 0.97, 0.96 |
| LogNormal | 6,000 | sleep 2 ms | 0.99, 0.98 | 0.94, 0.99 | 0.95, 1.01 |
| LogNormal | 10,000 | sleep 2 ms | 0.97, 0.90 | 0.92, 0.93 | 0.95, 1.04 |
| LogNormal | 15,000 | sleep 2 ms | 0.75, 0.83 | 0.71, 0.86 | 0.96, 1.04 |
| LogNormal | 25,000 | sleep 2 ms | 0.93, 0.82 | 0.85, 0.81 | 0.92, 0.99 |
| LogNormal | 4,096 | sleep 20 ms | 1.10, 0.99 | 0.96, 0.96 | 0.87, 0.97 |
| LogNormal | 6,000 | sleep 20 ms | 1.06, 1.13 | 1.10, 1.14 | 1.03, 1.01 |
| LogNormal | 10,000 | sleep 20 ms | 0.92, 0.90 | 0.93, 0.97 | 1.01, 1.08 |
| LogNormal | 15,000 | sleep 20 ms | 1.26, 1.21 | 1.22, 1.31 | 0.96, 1.08 |
| LogNormal | 25,000 | sleep 20 ms | 1.06, 0.89 | 1.05, 0.93 | 0.99, 1.05 |
| Poisson | 4,096 | busy 0 ms | 0.93, 0.95 | 0.94, 0.94 | 1.00, 0.99 |
| Poisson | 6,000 | busy 0 ms | 0.83, 0.83 | 0.82, 0.86 | 0.99, 1.04 |
| Poisson | 10,000 | busy 0 ms | 0.84, 0.83 | 0.85, 0.83 | 1.01, 1.01 |
| Poisson | 15,000 | busy 0 ms | 0.88, 0.87 | 0.89, 0.89 | 1.02, 1.02 |
| Poisson | 25,000 | busy 0 ms | 0.92, 0.92 | 0.92, 0.92 | 1.00, 1.00 |
| Poisson | 4,096 | busy 2 ms | 0.95, 0.89 | 1.00, 0.92 | 1.05, 1.04 |
| Poisson | 6,000 | busy 2 ms | 0.91, 0.88 | 0.93, 0.92 | 1.01, 1.04 |
| Poisson | 10,000 | busy 2 ms | 0.92, 0.90 | 0.91, 0.84 | 0.99, 0.93 |
| Poisson | 15,000 | busy 2 ms | 0.86, 0.88 | 0.82, 0.90 | 0.96, 1.03 |
| Poisson | 25,000 | busy 2 ms | 0.93, 0.89 | 0.86, 0.84 | 0.92, 0.94 |
| Poisson | 4,096 | busy 20 ms | 0.95, 0.90 | 1.07, 0.95 | 1.13, 1.06 |
| Poisson | 6,000 | busy 20 ms | 0.88, 1.04 | 0.98, 0.90 | 1.12, 0.87 |
| Poisson | 10,000 | busy 20 ms | 0.95, 0.88 | 1.04, 0.85 | 1.10, 0.97 |
| Poisson | 15,000 | busy 20 ms | 0.92, 0.89 | 0.91, 0.89 | 1.00, 0.99 |
| Poisson | 25,000 | busy 20 ms | 0.95, 0.90 | 0.96, 0.94 | 1.01, 1.05 |
| Poisson | 4,096 | sleep 2 ms | 0.92, 0.98 | 0.94, 0.85 | 1.01, 0.86 |
| Poisson | 6,000 | sleep 2 ms | 0.93, 0.88 | 0.95, 0.81 | 1.02, 0.93 |
| Poisson | 10,000 | sleep 2 ms | 0.89, 0.92 | 0.88, 0.91 | 0.99, 0.99 |
| Poisson | 15,000 | sleep 2 ms | 0.96, 0.91 | 1.00, 0.88 | 1.04, 0.96 |
| Poisson | 25,000 | sleep 2 ms | 0.93, 0.92 | 0.94, 0.92 | 1.01, 1.00 |
| Poisson | 4,096 | sleep 20 ms | 0.76, 1.12 | 1.01, 0.91 | 1.33, 0.81 |
| Poisson | 6,000 | sleep 20 ms | 1.29, 1.10 | 1.31, 1.04 | 1.02, 0.95 |
| Poisson | 10,000 | sleep 20 ms | 1.04, 0.86 | 1.10, 0.98 | 1.06, 1.14 |
| Poisson | 15,000 | sleep 20 ms | 0.92, 0.96 | 1.08, 0.90 | 1.18, 0.94 |
| Poisson | 25,000 | sleep 20 ms | 0.95, 1.02 | 0.87, 1.01 | 0.92, 0.99 |

## 6. Traces, floor 0 (medians per call, mean over rounds)

| Row | Size | State | Rule | First worker us | Runners | Caller share | Join wait us | Join timeout | Join wait p90 us |
|---|---|---|---|---|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | guided | 9.4 | 12.0 | 0.081 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 15,000 | sleep 2 ms | guidedJ | 9.2 | 12.0 | 0.082 | 0.1 | 0.000 | 0.1 |
| GammaCDF | 15,000 | sleep 2 ms | guidedNC | 9.5 | 12.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 2 ms | guided | 9.3 | 12.0 | 0.081 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 2 ms | guidedJ | 9.3 | 12.0 | 0.086 | 0.1 | 0.000 | 0.1 |
| GammaCDF | 20,000 | sleep 2 ms | guidedNC | 9.2 | 12.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 15,000 | sleep 20 ms | guided | 46.9 | 12.0 | 0.081 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 15,000 | sleep 20 ms | guidedJ | 51.0 | 12.0 | 0.081 | 0.5 | 0.000 | 0.8 |
| GammaCDF | 15,000 | sleep 20 ms | guidedNC | 48.4 | 12.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 20 ms | guided | 52.8 | 12.0 | 0.082 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 20 ms | guidedJ | 46.4 | 12.0 | 0.084 | 0.5 | 0.000 | 0.8 |
| GammaCDF | 20,000 | sleep 20 ms | guidedNC | 46.0 | 12.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 0 ms | guided | 1.1 | 5.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 0 ms | guidedJ | 1.0 | 4.5 | 0.000 | 0.1 | 0.000 | 0.6 |
| LogNormal | 4,096 | busy 0 ms | guidedNC | 0.9 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 0 ms | guided | 1.2 | 9.0 | 0.128 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 0 ms | guidedJ | 1.0 | 5.5 | 0.000 | 0.1 | 0.000 | 0.6 |
| LogNormal | 6,000 | busy 0 ms | guidedNC | 0.9 | 5.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 0 ms | guided | 1.4 | 11.0 | 0.122 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 0 ms | guidedJ | 1.2 | 10.0 | 0.051 | 0.1 | 0.000 | 0.8 |
| LogNormal | 10,000 | busy 0 ms | guidedNC | 1.0 | 7.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 0 ms | guided | 1.4 | 12.0 | 0.115 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 0 ms | guidedJ | 1.3 | 11.0 | 0.085 | 0.1 | 0.000 | 0.8 |
| LogNormal | 15,000 | busy 0 ms | guidedNC | 1.1 | 9.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 0 ms | guided | 1.4 | 12.0 | 0.104 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 0 ms | guidedJ | 1.3 | 12.0 | 0.077 | 0.1 | 0.000 | 0.8 |
| LogNormal | 25,000 | busy 0 ms | guidedNC | 1.1 | 11.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 2 ms | guided | 8.4 | 5.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 2 ms | guidedJ | 8.2 | 4.5 | 0.000 | 0.0 | 0.000 | 0.1 |
| LogNormal | 4,096 | busy 2 ms | guidedNC | 8.3 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 2 ms | guided | 8.2 | 6.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 2 ms | guidedJ | 8.1 | 6.0 | 0.000 | 0.0 | 0.000 | 0.1 |
| LogNormal | 6,000 | busy 2 ms | guidedNC | 8.2 | 5.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 2 ms | guided | 8.2 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 2 ms | guidedJ | 8.0 | 8.0 | 0.013 | 0.0 | 0.000 | 0.1 |
| LogNormal | 10,000 | busy 2 ms | guidedNC | 8.0 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 2 ms | guided | 8.0 | 9.5 | 0.042 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 2 ms | guidedJ | 8.0 | 10.0 | 0.034 | 0.1 | 0.000 | 0.1 |
| LogNormal | 15,000 | busy 2 ms | guidedNC | 8.2 | 9.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 2 ms | guided | 8.0 | 10.5 | 0.060 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 2 ms | guidedJ | 8.1 | 10.0 | 0.067 | 0.1 | 0.000 | 0.1 |
| LogNormal | 25,000 | busy 2 ms | guidedNC | 8.8 | 11.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 20 ms | guided | 15.7 | 2.0 | 0.093 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 20 ms | guidedJ | 16.2 | 2.0 | 0.094 | 0.1 | 0.000 | 0.2 |
| LogNormal | 4,096 | busy 20 ms | guidedNC | 16.2 | 2.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 20 ms | guided | 15.6 | 3.0 | 0.159 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 20 ms | guidedJ | 15.7 | 3.5 | 0.000 | 0.1 | 0.000 | 0.2 |
| LogNormal | 6,000 | busy 20 ms | guidedNC | 16.1 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 20 ms | guided | 15.3 | 6.0 | 0.141 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 20 ms | guidedJ | 16.0 | 6.0 | 0.128 | 0.1 | 0.000 | 0.2 |
| LogNormal | 10,000 | busy 20 ms | guidedNC | 15.1 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 20 ms | guided | 15.6 | 9.0 | 0.190 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 20 ms | guidedJ | 16.1 | 9.0 | 0.121 | 0.1 | 0.000 | 0.2 |
| LogNormal | 15,000 | busy 20 ms | guidedNC | 16.1 | 9.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 20 ms | guided | 15.1 | 10.5 | 0.142 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 20 ms | guidedJ | 15.4 | 10.0 | 0.143 | 0.1 | 0.010 | 0.2 |
| LogNormal | 25,000 | busy 20 ms | guidedNC | 15.7 | 10.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 2 ms | guided | 11.3 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 2 ms | guidedJ | 11.3 | 3.0 | 0.000 | 0.1 | 0.000 | 0.1 |
| LogNormal | 4,096 | sleep 2 ms | guidedNC | 11.6 | 3.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 2 ms | guided | 10.4 | 4.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 2 ms | guidedJ | 12.1 | 4.5 | 0.009 | 0.1 | 0.000 | 0.2 |
| LogNormal | 6,000 | sleep 2 ms | guidedNC | 11.5 | 4.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 2 ms | guided | 11.2 | 5.5 | 0.051 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 2 ms | guidedJ | 11.2 | 6.0 | 0.026 | 0.1 | 0.000 | 0.2 |
| LogNormal | 10,000 | sleep 2 ms | guidedNC | 10.5 | 5.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 2 ms | guided | 10.4 | 7.5 | 0.058 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 2 ms | guidedJ | 10.9 | 7.0 | 0.068 | 0.1 | 0.000 | 0.2 |
| LogNormal | 15,000 | sleep 2 ms | guidedNC | 10.6 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 2 ms | guided | 12.0 | 10.0 | 0.092 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 2 ms | guidedJ | 10.6 | 10.0 | 0.089 | 0.1 | 0.000 | 0.2 |
| LogNormal | 25,000 | sleep 2 ms | guidedNC | 10.6 | 10.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 20 ms | guided | 47.5 | 6.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 20 ms | guidedJ | 35.5 | 5.0 | 0.000 | 0.3 | 0.000 | 0.6 |
| LogNormal | 4,096 | sleep 20 ms | guidedNC | 38.0 | 5.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 20 ms | guided | 42.2 | 6.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 20 ms | guidedJ | 52.2 | 7.5 | 0.000 | 0.5 | 0.000 | 0.8 |
| LogNormal | 6,000 | sleep 20 ms | guidedNC | 41.6 | 6.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 20 ms | guided | 44.6 | 9.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 20 ms | guidedJ | 51.0 | 10.0 | 0.025 | 0.4 | 0.000 | 0.7 |
| LogNormal | 10,000 | sleep 20 ms | guidedNC | 35.7 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 20 ms | guided | 45.7 | 10.5 | 0.025 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 20 ms | guidedJ | 36.1 | 10.0 | 0.000 | 0.4 | 0.000 | 0.6 |
| LogNormal | 15,000 | sleep 20 ms | guidedNC | 40.3 | 10.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 20 ms | guided | 42.2 | 11.0 | 0.010 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 20 ms | guidedJ | 45.9 | 11.0 | 0.000 | 0.5 | 0.000 | 0.9 |
| LogNormal | 25,000 | sleep 20 ms | guidedNC | 50.2 | 11.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 0 ms | guided | 0.9 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 0 ms | guidedJ | 0.9 | 8.0 | 0.000 | 0.0 | 0.000 | 0.1 |
| Poisson | 4,096 | busy 0 ms | guidedNC | 0.9 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 0 ms | guided | 0.9 | 11.0 | 0.043 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 0 ms | guidedJ | 0.9 | 11.0 | 0.043 | 0.0 | 0.000 | 0.1 |
| Poisson | 6,000 | busy 0 ms | guidedNC | 0.9 | 10.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 0 ms | guided | 0.9 | 12.0 | 0.072 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 0 ms | guidedJ | 0.9 | 12.0 | 0.072 | 0.0 | 0.000 | 0.1 |
| Poisson | 10,000 | busy 0 ms | guidedNC | 1.4 | 12.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 0 ms | guided | 0.9 | 12.0 | 0.077 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 0 ms | guidedJ | 0.9 | 12.0 | 0.077 | 0.0 | 0.000 | 0.1 |
| Poisson | 15,000 | busy 0 ms | guidedNC | 4.3 | 12.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 0 ms | guided | 0.9 | 12.0 | 0.082 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 0 ms | guidedJ | 1.0 | 12.0 | 0.088 | 0.0 | 0.000 | 0.1 |
| Poisson | 25,000 | busy 0 ms | guidedNC | 4.5 | 12.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 2 ms | guided | 8.8 | 8.5 | 0.062 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 2 ms | guidedJ | 8.6 | 8.0 | 0.062 | 0.0 | 0.000 | 0.1 |
| Poisson | 4,096 | busy 2 ms | guidedNC | 8.9 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 2 ms | guided | 8.2 | 11.0 | 0.085 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 2 ms | guidedJ | 8.1 | 11.0 | 0.073 | 0.0 | 0.000 | 0.1 |
| Poisson | 6,000 | busy 2 ms | guidedNC | 8.7 | 10.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 2 ms | guided | 8.2 | 12.0 | 0.077 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 2 ms | guidedJ | 8.1 | 12.0 | 0.077 | 0.1 | 0.000 | 0.1 |
| Poisson | 10,000 | busy 2 ms | guidedNC | 8.4 | 12.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 2 ms | guided | 8.3 | 11.5 | 0.100 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 2 ms | guidedJ | 8.2 | 12.0 | 0.098 | 0.0 | 0.000 | 0.1 |
| Poisson | 15,000 | busy 2 ms | guidedNC | 8.6 | 12.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 2 ms | guided | 8.2 | 12.0 | 0.113 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 2 ms | guidedJ | 8.2 | 12.0 | 0.113 | 0.1 | 0.000 | 0.1 |
| Poisson | 25,000 | busy 2 ms | guidedNC | 8.3 | 12.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 20 ms | guided | 16.4 | 7.0 | 0.188 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 20 ms | guidedJ | 15.7 | 7.0 | 0.219 | 0.1 | 0.000 | 0.2 |
| Poisson | 4,096 | busy 20 ms | guidedNC | 17.0 | 7.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 20 ms | guided | 16.1 | 9.5 | 0.192 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 20 ms | guidedJ | 15.9 | 9.5 | 0.192 | 0.1 | 0.000 | 0.2 |
| Poisson | 6,000 | busy 20 ms | guidedNC | 16.9 | 9.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 20 ms | guided | 16.5 | 11.0 | 0.064 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 20 ms | guidedJ | 16.1 | 11.0 | 0.086 | 0.1 | 0.000 | 0.3 |
| Poisson | 10,000 | busy 20 ms | guidedNC | 15.4 | 10.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 20 ms | guided | 15.2 | 11.5 | 0.139 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 20 ms | guidedJ | 15.1 | 11.5 | 0.116 | 0.1 | 0.000 | 0.3 |
| Poisson | 15,000 | busy 20 ms | guidedNC | 15.4 | 11.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 20 ms | guided | 15.1 | 12.0 | 0.137 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 20 ms | guidedJ | 16.6 | 12.0 | 0.121 | 0.1 | 0.000 | 0.3 |
| Poisson | 25,000 | busy 20 ms | guidedNC | 15.0 | 11.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 2 ms | guided | 13.6 | 7.0 | 0.125 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 2 ms | guidedJ | 11.2 | 6.5 | 0.093 | 0.1 | 0.000 | 0.1 |
| Poisson | 4,096 | sleep 2 ms | guidedNC | 12.3 | 6.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 2 ms | guided | 14.2 | 10.5 | 0.128 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 2 ms | guidedJ | 12.6 | 10.0 | 0.107 | 0.1 | 0.000 | 0.1 |
| Poisson | 6,000 | sleep 2 ms | guidedNC | 11.1 | 10.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 2 ms | guided | 13.7 | 12.0 | 0.109 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 2 ms | guidedJ | 12.2 | 11.5 | 0.109 | 0.1 | 0.000 | 0.1 |
| Poisson | 10,000 | sleep 2 ms | guidedNC | 12.1 | 12.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 2 ms | guided | 11.5 | 12.0 | 0.096 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 2 ms | guidedJ | 10.8 | 12.0 | 0.087 | 0.1 | 0.000 | 0.1 |
| Poisson | 15,000 | sleep 2 ms | guidedNC | 10.8 | 12.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 2 ms | guided | 13.3 | 12.0 | 0.092 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 2 ms | guidedJ | 11.3 | 11.5 | 0.088 | 0.1 | 0.000 | 0.1 |
| Poisson | 25,000 | sleep 2 ms | guidedNC | 13.3 | 12.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 20 ms | guided | 45.1 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 20 ms | guidedJ | 42.2 | 8.0 | 0.031 | 0.5 | 0.000 | 0.7 |
| Poisson | 4,096 | sleep 20 ms | guidedNC | 43.5 | 8.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 20 ms | guided | 35.2 | 10.5 | 0.052 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 20 ms | guidedJ | 45.8 | 10.0 | 0.021 | 0.5 | 0.000 | 0.6 |
| Poisson | 6,000 | sleep 20 ms | guidedNC | 47.0 | 9.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 20 ms | guided | 47.6 | 11.0 | 0.033 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 20 ms | guidedJ | 46.5 | 11.0 | 0.000 | 0.5 | 0.000 | 0.7 |
| Poisson | 10,000 | sleep 20 ms | guidedNC | 47.7 | 11.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 20 ms | guided | 46.7 | 11.0 | 0.026 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 20 ms | guidedJ | 44.6 | 11.0 | 0.009 | 0.5 | 0.000 | 0.6 |
| Poisson | 15,000 | sleep 20 ms | guidedNC | 46.1 | 11.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 20 ms | guided | 43.0 | 11.0 | 0.078 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 20 ms | guidedJ | 45.8 | 11.0 | 0.045 | 0.5 | 0.000 | 0.7 |
| Poisson | 25,000 | sleep 20 ms | guidedNC | 47.1 | 11.0 | 0.000 | 0.0 | 0.000 | 0.0 |

## 7. vec per process (the bimodality guard): ns/element by round, max ÷ min

| Row | Size | State | Rounds | max ÷ min |
|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | 133.31, 132.13 | 1.01 |
| GammaCDF | 20,000 | sleep 2 ms | 132.68, 123.89 | 1.07 |
| GammaCDF | 15,000 | sleep 20 ms | 133.57, 135.78 | 1.02 |
| GammaCDF | 20,000 | sleep 20 ms | 124.51, 119.70 | 1.04 |
| LogNormal | 4,096 | busy 0 ms | 2.08, 2.08 | 1.00 |
| LogNormal | 6,000 | busy 0 ms | 2.07, 2.07 | 1.00 |
| LogNormal | 10,000 | busy 0 ms | 2.06, 2.06 | 1.00 |
| LogNormal | 15,000 | busy 0 ms | 2.05, 2.06 | 1.00 |
| LogNormal | 25,000 | busy 0 ms | 2.05, 2.05 | 1.00 |
| LogNormal | 4,096 | busy 2 ms | 2.17, 2.15 | 1.01 |
| LogNormal | 6,000 | busy 2 ms | 2.12, 2.13 | 1.01 |
| LogNormal | 10,000 | busy 2 ms | 2.09, 2.11 | 1.01 |
| LogNormal | 15,000 | busy 2 ms | 2.07, 2.07 | 1.00 |
| LogNormal | 25,000 | busy 2 ms | 2.10, 2.09 | 1.00 |
| LogNormal | 4,096 | busy 20 ms | 3.12, 2.88 | 1.08 |
| LogNormal | 6,000 | busy 20 ms | 2.92, 2.68 | 1.09 |
| LogNormal | 10,000 | busy 20 ms | 2.58, 2.75 | 1.07 |
| LogNormal | 15,000 | busy 20 ms | 2.61, 2.62 | 1.00 |
| LogNormal | 25,000 | busy 20 ms | 2.41, 2.46 | 1.02 |
| LogNormal | 4,096 | sleep 2 ms | 6.81, 6.74 | 1.01 |
| LogNormal | 6,000 | sleep 2 ms | 3.97, 5.78 | 1.46 **bimodal?** |
| LogNormal | 10,000 | sleep 2 ms | 4.92, 4.85 | 1.01 |
| LogNormal | 15,000 | sleep 2 ms | 4.37, 4.37 | 1.00 |
| LogNormal | 25,000 | sleep 2 ms | 4.03, 4.05 | 1.00 |
| LogNormal | 4,096 | sleep 20 ms | 9.30, 6.84 | 1.36 **bimodal?** |
| LogNormal | 6,000 | sleep 20 ms | 5.80, 7.75 | 1.34 **bimodal?** |
| LogNormal | 10,000 | sleep 20 ms | 6.00, 4.67 | 1.28 |
| LogNormal | 15,000 | sleep 20 ms | 5.65, 5.78 | 1.02 |
| LogNormal | 25,000 | sleep 20 ms | 5.10, 5.62 | 1.10 |
| Poisson | 4,096 | busy 0 ms | 10.45, 10.45 | 1.00 |
| Poisson | 6,000 | busy 0 ms | 10.40, 10.40 | 1.00 |
| Poisson | 10,000 | busy 0 ms | 10.40, 10.40 | 1.00 |
| Poisson | 15,000 | busy 0 ms | 10.39, 10.39 | 1.00 |
| Poisson | 25,000 | busy 0 ms | 10.44, 10.43 | 1.00 |
| Poisson | 4,096 | busy 2 ms | 10.52, 10.52 | 1.00 |
| Poisson | 6,000 | busy 2 ms | 10.47, 10.47 | 1.00 |
| Poisson | 10,000 | busy 2 ms | 10.45, 10.45 | 1.00 |
| Poisson | 15,000 | busy 2 ms | 10.53, 10.48 | 1.01 |
| Poisson | 25,000 | busy 2 ms | 11.44, 11.30 | 1.01 |
| Poisson | 4,096 | busy 20 ms | 11.69, 11.77 | 1.01 |
| Poisson | 6,000 | busy 20 ms | 12.03, 12.20 | 1.01 |
| Poisson | 10,000 | busy 20 ms | 11.93, 12.43 | 1.04 |
| Poisson | 15,000 | busy 20 ms | 12.57, 12.48 | 1.01 |
| Poisson | 25,000 | busy 20 ms | 12.52, 12.46 | 1.00 |
| Poisson | 4,096 | sleep 2 ms | 20.39, 20.31 | 1.00 |
| Poisson | 6,000 | sleep 2 ms | 20.02, 19.95 | 1.00 |
| Poisson | 10,000 | sleep 2 ms | 19.35, 19.61 | 1.01 |
| Poisson | 15,000 | sleep 2 ms | 19.17, 19.18 | 1.00 |
| Poisson | 25,000 | sleep 2 ms | 19.27, 19.15 | 1.01 |
| Poisson | 4,096 | sleep 20 ms | 21.07, 20.85 | 1.01 |
| Poisson | 6,000 | sleep 20 ms | 20.32, 20.37 | 1.00 |
| Poisson | 10,000 | sleep 20 ms | 19.71, 19.89 | 1.01 |
| Poisson | 15,000 | sleep 20 ms | 19.58, 19.59 | 1.00 |
| Poisson | 25,000 | sleep 20 ms | 19.40, 19.38 | 1.00 |

Cells with vec max ÷ min above 1.3: 3

