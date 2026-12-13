# E2 stage 2, floor rules: /Users/wolfman/Development/libstats-proto-pool-wake/docs/bench-evidence/2026-12-06-m1-e2-stage2

## 0. Integrity

- timed rows: 3024; rounds: [1, 2]; join bounds: [50] us
- rows not bit-identical: 0
- sleeping cells over 1.5x the gap asked: 1208
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3026 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3024 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3018 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3025 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3025 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3024 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3025 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3022 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3025 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3024 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3025 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3024 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3025 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3024 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3026 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3026 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3025 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3026 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3026 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3025 us

## 1. Cost estimates (ns per element, vec of 10,000 back to back, per process)

| File | GammaCDF | LogNormal | Poisson | tier |
|---|---|---|---|---|
| r1_busy_cheap.csv |  | 3.92 | 9.15 | 5.99 |
| r1_sleep_cheap.csv |  | 3.94 | 9.15 | 6.01 |
| r1_sleep_gamma.csv | 292.53 | 3.92 | 9.15 | 5.99 |
| r2_busy_cheap.csv |  | 3.92 | 9.15 | 5.99 |
| r2_sleep_cheap.csv |  | 3.91 | 9.15 | 5.99 |
| r2_sleep_gamma.csv | 292.56 | 3.92 | 9.15 | 5.99 |

Spread over processes: GammaCDF 292.53–292.56 (max/min 1.00); LogNormal 3.91–3.94 (max/min 1.01); Poisson 9.15–9.15 (max/min 1.00); tier 5.99–6.01 (max/min 1.00)

## 2. Per cell: vec and each rule at floor 0 (ns/element, mean of rounds), best schedule

| Row | Size | State | vec | guided | guidedNC | guidedJ | Best | Best ÷ vec |
|---|---|---|---|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | 345.91 | 137.21 | 136.38 | 141.88 | guided/F25r 133.08 | 0.38 |
| GammaCDF | 20,000 | sleep 2 ms | 329.02 | 125.33 | 129.04 | 127.02 | guidedJ/F25r 112.32 | 0.34 |
| GammaCDF | 15,000 | sleep 20 ms | 607.21 | 363.16 | 362.03 | 355.31 | guidedNC/F50r 339.41 | 0.56 |
| GammaCDF | 20,000 | sleep 20 ms | 545.76 | 309.54 | 288.03 | 276.84 | guided/F50r 276.25 | 0.51 |
| LogNormal | 4,096 | busy 0 ms | 3.91 | 6.47 | 6.77 | 6.58 | guidedJ/F10r 3.48 | 0.89 |
| LogNormal | 6,000 | busy 0 ms | 4.06 | 4.90 | 5.44 | 5.95 | guidedJ/F25t 3.12 | 0.77 |
| LogNormal | 10,000 | busy 0 ms | 4.00 | 3.82 | 3.90 | 3.94 | guided/F50t 2.82 | 0.70 |
| LogNormal | 15,000 | busy 0 ms | 4.06 | 3.24 | 3.10 | 2.84 | guided/F50t 2.52 | 0.62 |
| LogNormal | 25,000 | busy 0 ms | 3.98 | 2.08 | 2.34 | 2.31 | guided 2.08 | 0.52 |
| LogNormal | 4,096 | busy 2 ms | 3.96 | 8.94 | 9.41 | 10.20 | guided/F50r 3.95 | 1.00 |
| LogNormal | 6,000 | busy 2 ms | 4.04 | 7.70 | 7.37 | 7.51 | guided/F100r 3.97 | 0.98 |
| LogNormal | 10,000 | busy 2 ms | 3.96 | 5.88 | 4.98 | 4.94 | guided/F50t 3.78 | 0.95 |
| LogNormal | 15,000 | busy 2 ms | 4.00 | 4.43 | 4.60 | 4.54 | guided/F50t 3.38 | 0.85 |
| LogNormal | 25,000 | busy 2 ms | 3.91 | 3.04 | 3.16 | 3.13 | guided/F100t 2.84 | 0.73 |
| LogNormal | 4,096 | busy 20 ms | 4.08 | 9.08 | 9.58 | 9.65 | guided/F50r 4.04 | 0.99 |
| LogNormal | 6,000 | busy 20 ms | 3.99 | 10.07 | 8.41 | 8.62 | vec 3.99 | 1.00 |
| LogNormal | 10,000 | busy 20 ms | 4.03 | 8.08 | 7.76 | 7.99 | guided/F25r 3.92 | 0.97 |
| LogNormal | 15,000 | busy 20 ms | 4.02 | 5.82 | 5.36 | 6.04 | guided/F50t 3.47 | 0.86 |
| LogNormal | 25,000 | busy 20 ms | 3.89 | 3.78 | 3.62 | 3.91 | guided/F100t 2.86 | 0.73 |
| LogNormal | 4,096 | sleep 2 ms | 31.93 | 22.22 | 22.24 | 22.19 | guided/F10t 21.83 | 0.68 |
| LogNormal | 6,000 | sleep 2 ms | 31.86 | 17.94 | 18.35 | 18.14 | guided/F10t 17.03 | 0.53 |
| LogNormal | 10,000 | sleep 2 ms | 31.59 | 14.33 | 14.73 | 15.12 | guided/F10r 13.81 | 0.44 |
| LogNormal | 15,000 | sleep 2 ms | 31.42 | 12.30 | 12.70 | 14.09 | guided/F25t 11.91 | 0.38 |
| LogNormal | 25,000 | sleep 2 ms | 31.59 | 11.90 | 11.76 | 11.60 | guidedJ/F25r 11.10 | 0.35 |
| LogNormal | 4,096 | sleep 20 ms | 32.80 | 26.42 | 27.32 | 26.77 | guided/F10t 26.37 | 0.80 |
| LogNormal | 6,000 | sleep 20 ms | 32.73 | 20.11 | 22.32 | 21.63 | guided/F10t 19.99 | 0.61 |
| LogNormal | 10,000 | sleep 20 ms | 33.24 | 18.32 | 19.12 | 19.97 | guided/F10r 18.07 | 0.54 |
| LogNormal | 15,000 | sleep 20 ms | 29.45 | 17.89 | 16.37 | 18.07 | guided/F10r 15.15 | 0.51 |
| LogNormal | 25,000 | sleep 20 ms | 32.14 | 13.07 | 14.24 | 124.70 | guided/F25t 12.76 | 0.40 |
| Poisson | 4,096 | busy 0 ms | 9.14 | 8.30 | 8.53 | 8.24 | guided/F25r 6.33 | 0.69 |
| Poisson | 6,000 | busy 0 ms | 9.13 | 6.69 | 6.67 | 6.52 | guided/F50r 5.11 | 0.56 |
| Poisson | 10,000 | busy 0 ms | 9.15 | 5.22 | 5.28 | 5.14 | guidedJ/F10t 4.84 | 0.53 |
| Poisson | 15,000 | busy 0 ms | 9.14 | 4.40 | 4.45 | 4.25 | guided/F25t 3.97 | 0.43 |
| Poisson | 25,000 | busy 0 ms | 9.24 | 3.71 | 3.74 | 3.68 | guidedNC/F50r 3.43 | 0.37 |
| Poisson | 4,096 | busy 2 ms | 9.14 | 14.19 | 13.62 | 14.07 | guidedNC/F100t 9.13 | 1.00 |
| Poisson | 6,000 | busy 2 ms | 9.47 | 9.23 | 10.72 | 10.54 | guided/F50r 7.83 | 0.83 |
| Poisson | 10,000 | busy 2 ms | 9.15 | 7.32 | 7.41 | 7.42 | guidedJ/F25r 6.55 | 0.72 |
| Poisson | 15,000 | busy 2 ms | 9.15 | 5.57 | 5.59 | 5.62 | guidedJ/F25t 5.28 | 0.58 |
| Poisson | 25,000 | busy 2 ms | 9.15 | 4.08 | 4.11 | 3.88 | guidedNC/F25r 3.86 | 0.42 |
| Poisson | 4,096 | busy 20 ms | 9.14 | 13.95 | 17.32 | 17.26 | guidedNC/F25t 9.14 | 1.00 |
| Poisson | 6,000 | busy 20 ms | 9.14 | 13.44 | 13.23 | 14.23 | guided/F50r 7.85 | 0.86 |
| Poisson | 10,000 | busy 20 ms | 9.16 | 8.93 | 8.88 | 9.07 | guided/F50r 6.68 | 0.73 |
| Poisson | 15,000 | busy 20 ms | 9.15 | 7.06 | 6.46 | 6.70 | guidedJ/F50r 5.87 | 0.64 |
| Poisson | 25,000 | busy 20 ms | 9.32 | 4.57 | 4.63 | 4.52 | guidedNC/F25r 4.46 | 0.48 |
| Poisson | 4,096 | sleep 2 ms | 82.53 | 33.37 | 33.81 | 33.87 | guided/F10r 21.00 | 0.25 |
| Poisson | 6,000 | sleep 2 ms | 82.29 | 28.46 | 29.21 | 28.94 | guided/F10r 27.37 | 0.33 |
| Poisson | 10,000 | sleep 2 ms | 82.14 | 25.65 | 26.05 | 25.75 | guided/F25r 24.12 | 0.29 |
| Poisson | 15,000 | sleep 2 ms | 82.08 | 24.16 | 24.07 | 23.92 | guidedJ/F25t 23.84 | 0.29 |
| Poisson | 25,000 | sleep 2 ms | 82.08 | 22.71 | 22.77 | 22.57 | guidedJ/F10t 14.46 | 0.18 |
| Poisson | 4,096 | sleep 20 ms | 82.89 | 39.33 | 42.64 | 37.95 | guided/F10r 37.27 | 0.45 |
| Poisson | 6,000 | sleep 20 ms | 74.30 | 33.75 | 32.78 | 33.92 | guidedNC/F10r 29.52 | 0.40 |
| Poisson | 10,000 | sleep 20 ms | 82.36 | 27.78 | 28.37 | 28.60 | guided/F10t 27.50 | 0.33 |
| Poisson | 15,000 | sleep 20 ms | 82.17 | 25.27 | 26.08 | 25.29 | guided/F25t 24.73 | 0.30 |
| Poisson | 25,000 | sleep 20 ms | 82.27 | 23.26 | 23.74 | 23.45 | guided 23.26 | 0.28 |

## 3. Floors: time ÷ the cell's best, geometric mean (worst) over each state's cells

Floor 0 wakes every helper; a floor wakes floor(N × cost ÷ F) helpers, none = the caller alone. Cheap rows (Poisson, LogNormal) and Gamma CDF apart: the tier's cost is the cheap rows' geometric mean, so it under-helps Gamma CDF by design.

### cheap rows

| Rule | Cost | Floor | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|---|---|---|
| guided | - | 0 | 1.275 (1.86) | 1.362 (2.27) | 1.602 (2.53) | 1.132 (1.59) | 1.044 (1.18) |
| guided | row | 10 | 1.169 (1.56) | 1.323 (1.95) | 1.520 (2.15) | 1.085 (1.57) | 1.026 (1.10) |
| guided | row | 25 | 1.156 (1.50) | 1.119 (1.78) | 1.181 (1.56) | 1.338 (2.25) | 1.179 (1.67) |
| guided | row | 50 | 1.196 (1.44) | 1.043 (1.30) | 1.036 (1.13) | 1.796 (3.93) | 1.517 (2.23) |
| guided | row | 100 | 1.484 (1.93) | 1.147 (1.40) | 1.121 (1.37) | 2.421 (3.93) | 1.963 (2.99) |
| guided | tier | 10 | 1.225 (1.63) | 1.434 (2.35) | 1.579 (2.38) | 1.130 (1.67) | 1.027 (1.14) |
| guided | tier | 25 | 1.157 (1.44) | 1.126 (1.60) | 1.246 (2.00) | 1.347 (2.89) | 1.226 (2.22) |
| guided | tier | 50 | 1.242 (1.79) | 1.063 (1.22) | 1.055 (1.23) | 1.844 (3.93) | 1.537 (2.80) |
| guided | tier | 100 | 1.519 (2.32) | 1.177 (1.73) | 1.147 (1.56) | 2.528 (3.93) | 2.072 (3.34) |
| guidedNC | - | 0 | 1.313 (1.94) | 1.368 (2.38) | 1.575 (2.37) | 1.146 (1.61) | 1.076 (1.14) |
| guidedNC | row | 10 | 1.303 (1.91) | 1.335 (2.05) | 1.503 (2.07) | 1.290 (1.87) | 1.158 (1.71) |
| guidedNC | row | 25 | 1.332 (1.70) | 1.181 (1.35) | 1.186 (1.45) | 1.742 (4.26) | 1.495 (2.54) |
| guidedNC | row | 50 | 1.525 (2.11) | 1.219 (1.58) | 1.190 (1.57) | 2.437 (3.93) | 2.023 (3.19) |
| guidedNC | row | 100 | 1.614 (2.45) | 1.235 (1.89) | 1.192 (1.67) | 2.682 (3.93) | 2.192 (3.46) |
| guidedNC | tier | 10 | 1.352 (1.94) | 1.395 (2.31) | 1.666 (2.80) | 1.281 (2.60) | 1.173 (1.56) |
| guidedNC | tier | 25 | 1.389 (2.04) | 1.217 (1.50) | 1.262 (1.67) | 1.784 (3.93) | 1.550 (3.05) |
| guidedNC | tier | 50 | 1.632 (2.45) | 1.286 (1.89) | 1.245 (1.67) | 2.554 (3.93) | 2.118 (3.46) |
| guidedNC | tier | 100 | 1.717 (2.79) | 1.305 (2.52) | 1.263 (2.17) | 2.807 (4.23) | 2.360 (3.63) |
| guidedJ | - | 0 | 1.291 (1.91) | 1.373 (2.58) | 1.633 (2.39) | 1.154 (1.61) | 1.333 (9.78) |
| guidedJ | row | 10 | 1.230 (1.85) | 1.324 (2.11) | 1.573 (2.13) | 1.147 (1.56) | 1.150 (2.05) |
| guidedJ | row | 25 | 1.228 (1.63) | 1.067 (1.25) | 1.156 (1.38) | 1.406 (2.33) | 1.250 (1.63) |
| guidedJ | row | 50 | 1.215 (1.44) | 1.047 (1.10) | 1.041 (1.11) | 1.786 (3.93) | 1.541 (2.24) |
| guidedJ | row | 100 | 1.491 (1.93) | 1.149 (1.40) | 1.114 (1.38) | 2.397 (3.93) | 1.977 (2.99) |
| guidedJ | tier | 10 | 1.273 (1.87) | 1.369 (2.03) | 1.642 (3.17) | 1.133 (1.80) | 1.117 (1.32) |
| guidedJ | tier | 25 | 1.207 (1.61) | 1.121 (1.48) | 1.223 (1.77) | 1.434 (3.93) | 1.264 (2.24) |
| guidedJ | tier | 50 | 1.256 (1.79) | 1.073 (1.21) | 1.059 (1.17) | 1.879 (3.93) | 1.590 (2.80) |
| guidedJ | tier | 100 | 1.520 (2.32) | 1.184 (1.73) | 1.156 (1.56) | 2.479 (3.93) | 2.080 (3.33) |

Best floor (us) per rule and cost, cheap rows (geometric mean in brackets):

| Rule | Cost | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|---|---|
| guided | row | 25 (1.156) | 50 (1.043) | 50 (1.036) | 10 (1.085) | 10 (1.026) |
| guided | tier | 25 (1.157) | 50 (1.063) | 50 (1.055) | 10 (1.130) | 10 (1.027) |
| guidedNC | row | 10 (1.303) | 25 (1.181) | 25 (1.186) | 0 (1.146) | 0 (1.076) |
| guidedNC | tier | 0 (1.313) | 25 (1.217) | 50 (1.245) | 0 (1.146) | 0 (1.076) |
| guidedJ | row | 50 (1.215) | 50 (1.047) | 50 (1.041) | 10 (1.147) | 10 (1.150) |
| guidedJ | tier | 25 (1.207) | 50 (1.073) | 50 (1.059) | 10 (1.133) | 10 (1.117) |

### Gamma CDF

| Rule | Cost | Floor | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|
| guided | - | 0 | 1.073 (1.12) | 1.095 (1.12) |
| guided | row | 10 | 1.070 (1.13) | 1.051 (1.07) |
| guided | row | 25 | 1.076 (1.16) | 1.067 (1.08) |
| guided | row | 50 | 1.075 (1.14) | 1.035 (1.07) |
| guided | row | 100 | 1.088 (1.10) | 1.077 (1.11) |
| guided | tier | 10 | 1.067 (1.14) | 1.061 (1.06) |
| guided | tier | 25 | 1.477 (1.60) | 1.067 (1.09) |
| guided | tier | 50 | 1.479 (1.55) | 1.401 (1.49) |
| guided | tier | 100 | 2.019 (2.55) | 1.757 (1.92) |
| guidedNC | - | 0 | 1.085 (1.15) | 1.055 (1.07) |
| guidedNC | row | 10 | 1.074 (1.10) | 1.036 (1.05) |
| guidedNC | row | 25 | 1.135 (1.14) | 1.141 (1.15) |
| guidedNC | row | 50 | 1.084 (1.15) | 1.040 (1.08) |
| guidedNC | row | 100 | 1.119 (1.13) | 1.082 (1.11) |
| guidedNC | tier | 10 | 1.140 (1.14) | 1.068 (1.08) |
| guidedNC | tier | 25 | 1.405 (1.62) | 1.094 (1.17) |
| guidedNC | tier | 50 | 2.044 (2.60) | 1.694 (1.81) |
| guidedNC | tier | 100 | 2.775 (2.99) | 1.915 (1.96) |
| guidedJ | - | 0 | 1.098 (1.13) | 1.024 (1.05) |
| guidedJ | row | 10 | 1.124 (1.14) | 1.058 (1.09) |
| guidedJ | row | 25 | 1.017 (1.03) | 1.050 (1.06) |
| guidedJ | row | 50 | 1.102 (1.10) | 1.088 (1.10) |
| guidedJ | row | 100 | 1.087 (1.14) | 1.064 (1.08) |
| guidedJ | tier | 10 | 1.076 (1.14) | 1.065 (1.07) |
| guidedJ | tier | 25 | 1.456 (1.52) | 1.070 (1.08) |
| guidedJ | tier | 50 | 1.547 (1.66) | 1.409 (1.46) |
| guidedJ | tier | 100 | 2.033 (2.58) | 1.911 (2.17) |

Best floor (us) per rule and cost, Gamma CDF (geometric mean in brackets):

| Rule | Cost | sleep 2 ms | sleep 20 ms |
|---|---|---|---|
| guided | row | 10 (1.070) | 50 (1.035) |
| guided | tier | 10 (1.067) | 10 (1.061) |
| guidedNC | row | 10 (1.074) | 10 (1.036) |
| guidedNC | tier | 0 (1.085) | 0 (1.055) |
| guidedJ | row | 25 (1.017) | 0 (1.024) |
| guidedJ | tier | 10 (1.076) | 0 (1.024) |

## 4. guidedJ against guided and guidedNC, floor 0, round by round

| Row | Size | State | guided ÷ guidedNC | guidedJ ÷ guidedNC | guidedJ ÷ guided |
|---|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | 1.01, 1.00 | 1.00, 1.08 | 0.99, 1.08 |
| GammaCDF | 20,000 | sleep 2 ms | 1.01, 0.93 | 0.98, 0.99 | 0.97, 1.06 |
| GammaCDF | 15,000 | sleep 20 ms | 0.95, 1.05 | 0.97, 0.99 | 1.02, 0.94 |
| GammaCDF | 20,000 | sleep 20 ms | 1.14, 1.00 | 0.93, 1.00 | 0.81, 0.99 |
| LogNormal | 4,096 | busy 0 ms | 0.94, 0.98 | 0.96, 0.99 | 1.02, 1.02 |
| LogNormal | 6,000 | busy 0 ms | 0.66, 1.16 | 1.04, 1.16 | 1.57, 0.99 |
| LogNormal | 10,000 | busy 0 ms | 1.07, 0.91 | 1.15, 0.90 | 1.08, 0.99 |
| LogNormal | 15,000 | busy 0 ms | 1.07, 1.02 | 0.97, 0.87 | 0.90, 0.85 |
| LogNormal | 25,000 | busy 0 ms | 1.01, 0.77 | 0.98, 1.00 | 0.97, 1.30 |
| LogNormal | 4,096 | busy 2 ms | 1.07, 0.84 | 1.03, 1.13 | 0.97, 1.35 |
| LogNormal | 6,000 | busy 2 ms | 1.04, 1.05 | 0.99, 1.05 | 0.95, 1.00 |
| LogNormal | 10,000 | busy 2 ms | 1.08, 1.28 | 0.99, 1.00 | 0.91, 0.78 |
| LogNormal | 15,000 | busy 2 ms | 0.95, 0.97 | 0.99, 0.98 | 1.04, 1.01 |
| LogNormal | 25,000 | busy 2 ms | 0.95, 0.98 | 0.99, 1.00 | 1.04, 1.02 |
| LogNormal | 4,096 | busy 20 ms | 0.79, 1.10 | 1.06, 0.96 | 1.35, 0.87 |
| LogNormal | 6,000 | busy 20 ms | 0.96, 1.43 | 0.94, 1.10 | 0.98, 0.77 |
| LogNormal | 10,000 | busy 20 ms | 1.13, 0.97 | 1.06, 1.01 | 0.94, 1.04 |
| LogNormal | 15,000 | busy 20 ms | 0.97, 1.23 | 1.01, 1.27 | 1.05, 1.03 |
| LogNormal | 25,000 | busy 20 ms | 1.13, 0.97 | 1.09, 1.07 | 0.97, 1.10 |
| LogNormal | 4,096 | sleep 2 ms | 1.00, 1.00 | 0.99, 1.00 | 0.99, 1.00 |
| LogNormal | 6,000 | sleep 2 ms | 0.98, 0.98 | 0.99, 0.99 | 1.01, 1.02 |
| LogNormal | 10,000 | sleep 2 ms | 0.96, 0.99 | 1.05, 1.00 | 1.10, 1.01 |
| LogNormal | 15,000 | sleep 2 ms | 0.98, 0.96 | 1.17, 1.05 | 1.20, 1.10 |
| LogNormal | 25,000 | sleep 2 ms | 0.99, 1.03 | 1.01, 0.97 | 1.01, 0.93 |
| LogNormal | 4,096 | sleep 20 ms | 0.92, 1.02 | 0.97, 0.99 | 1.06, 0.97 |
| LogNormal | 6,000 | sleep 20 ms | 0.93, 0.87 | 1.02, 0.93 | 1.09, 1.06 |
| LogNormal | 10,000 | sleep 20 ms | 0.97, 0.95 | 1.08, 1.00 | 1.11, 1.06 |
| LogNormal | 15,000 | sleep 20 ms | 1.00, 1.20 | 1.03, 1.19 | 1.03, 0.99 |
| LogNormal | 25,000 | sleep 20 ms | 1.02, 0.82 | 16.61, 1.00 | 16.28, 1.22 |
| Poisson | 4,096 | busy 0 ms | 0.98, 0.97 | 0.97, 0.97 | 0.99, 0.99 |
| Poisson | 6,000 | busy 0 ms | 1.01, 0.99 | 0.97, 0.98 | 0.96, 0.99 |
| Poisson | 10,000 | busy 0 ms | 0.99, 0.99 | 0.98, 0.97 | 0.99, 0.97 |
| Poisson | 15,000 | busy 0 ms | 1.00, 0.98 | 0.96, 0.95 | 0.96, 0.98 |
| Poisson | 25,000 | busy 0 ms | 0.99, 1.00 | 0.98, 1.00 | 0.99, 1.00 |
| Poisson | 4,096 | busy 2 ms | 1.12, 0.97 | 1.11, 0.97 | 0.99, 0.99 |
| Poisson | 6,000 | busy 2 ms | 0.72, 1.01 | 0.97, 0.99 | 1.36, 0.99 |
| Poisson | 10,000 | busy 2 ms | 0.99, 0.99 | 1.00, 1.00 | 1.01, 1.01 |
| Poisson | 15,000 | busy 2 ms | 0.99, 1.00 | 1.00, 1.01 | 1.01, 1.01 |
| Poisson | 25,000 | busy 2 ms | 1.00, 0.98 | 1.00, 0.89 | 1.00, 0.90 |
| Poisson | 4,096 | busy 20 ms | 0.67, 0.94 | 0.98, 1.01 | 1.47, 1.07 |
| Poisson | 6,000 | busy 20 ms | 0.98, 1.05 | 1.03, 1.12 | 1.04, 1.07 |
| Poisson | 10,000 | busy 20 ms | 0.98, 1.03 | 1.00, 1.05 | 1.01, 1.02 |
| Poisson | 15,000 | busy 20 ms | 1.05, 1.13 | 1.05, 1.02 | 1.00, 0.91 |
| Poisson | 25,000 | busy 20 ms | 0.96, 1.01 | 0.93, 1.03 | 0.96, 1.02 |
| Poisson | 4,096 | sleep 2 ms | 0.97, 1.00 | 1.00, 1.00 | 1.03, 1.00 |
| Poisson | 6,000 | sleep 2 ms | 0.96, 0.99 | 0.98, 1.00 | 1.02, 1.01 |
| Poisson | 10,000 | sleep 2 ms | 0.98, 0.99 | 0.99, 0.99 | 1.01, 1.00 |
| Poisson | 15,000 | sleep 2 ms | 1.00, 1.01 | 0.99, 1.00 | 0.99, 0.99 |
| Poisson | 25,000 | sleep 2 ms | 0.99, 1.00 | 0.99, 0.99 | 1.00, 0.99 |
| Poisson | 4,096 | sleep 20 ms | 0.83, 1.04 | 0.81, 0.99 | 0.98, 0.95 |
| Poisson | 6,000 | sleep 20 ms | 1.00, 1.06 | 1.03, 1.04 | 1.03, 0.98 |
| Poisson | 10,000 | sleep 20 ms | 0.97, 0.99 | 0.98, 1.04 | 1.01, 1.05 |
| Poisson | 15,000 | sleep 20 ms | 0.96, 0.98 | 0.98, 0.96 | 1.03, 0.98 |
| Poisson | 25,000 | sleep 20 ms | 0.98, 0.98 | 0.99, 0.99 | 1.01, 1.01 |

## 6. Traces, floor 0 (medians per call, mean over rounds)

| Row | Size | State | Rule | First worker us | Runners | Caller share | Join wait us | Join timeout | Join wait p90 us |
|---|---|---|---|---|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | guided | 15.9 | 8.0 | 0.140 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 15,000 | sleep 2 ms | guidedJ | 15.3 | 8.0 | 0.117 | 28.1 | 0.000 | 3261.6 |
| GammaCDF | 15,000 | sleep 2 ms | guidedNC | 18.6 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 2 ms | guided | 15.6 | 8.0 | 0.131 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 2 ms | guidedJ | 15.0 | 8.0 | 0.136 | 30.6 | 0.000 | 1606.6 |
| GammaCDF | 20,000 | sleep 2 ms | guidedNC | 18.4 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 15,000 | sleep 20 ms | guided | 39.1 | 4.0 | 0.245 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 15,000 | sleep 20 ms | guidedJ | 35.1 | 4.0 | 0.034 | 4466.8 | 0.000 | 6962.9 |
| GammaCDF | 15,000 | sleep 20 ms | guidedNC | 36.0 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 20 ms | guided | 36.5 | 6.0 | 0.243 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 20 ms | guidedJ | 40.2 | 7.5 | 0.036 | 4420.9 | 0.000 | 6735.6 |
| GammaCDF | 20,000 | sleep 20 ms | guidedNC | 38.8 | 5.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 0 ms | guided | 3.9 | 4.0 | 0.344 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 0 ms | guidedJ | 4.0 | 4.0 | 0.000 | 9.7 | 0.000 | 27.3 |
| LogNormal | 4,096 | busy 0 ms | guidedNC | 4.5 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 0 ms | guided | 4.3 | 4.0 | 0.329 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 0 ms | guidedJ | 4.2 | 4.0 | 0.000 | 12.6 | 0.000 | 32.9 |
| LogNormal | 6,000 | busy 0 ms | guidedNC | 4.5 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 0 ms | guided | 4.8 | 5.0 | 0.286 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 0 ms | guidedJ | 4.2 | 5.0 | 0.026 | 17.6 | 0.000 | 39.6 |
| LogNormal | 10,000 | busy 0 ms | guidedNC | 4.7 | 5.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 0 ms | guided | 4.7 | 5.0 | 0.272 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 0 ms | guidedJ | 4.2 | 5.0 | 0.030 | 6.2 | 0.000 | 45.2 |
| LogNormal | 15,000 | busy 0 ms | guidedNC | 4.8 | 5.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 0 ms | guided | 5.0 | 6.0 | 0.279 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 0 ms | guidedJ | 4.5 | 6.5 | 0.027 | 31.9 | 0.000 | 56.3 |
| LogNormal | 25,000 | busy 0 ms | guidedNC | 5.0 | 6.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 2 ms | guided | 16.6 | 2.0 | 0.875 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 2 ms | guidedJ | 7.2 | 2.0 | 0.000 | 27.8 | 0.000 | 32.2 |
| LogNormal | 4,096 | busy 2 ms | guidedNC | 11.8 | 2.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 2 ms | guided | 18.4 | 3.0 | 0.829 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 2 ms | guidedJ | 7.5 | 4.0 | 0.000 | 34.3 | 0.000 | 46.6 |
| LogNormal | 6,000 | busy 2 ms | guidedNC | 11.3 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 2 ms | guided | 19.6 | 6.0 | 0.619 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 2 ms | guidedJ | 7.5 | 6.0 | 0.000 | 41.5 | 0.000 | 43.2 |
| LogNormal | 10,000 | busy 2 ms | guidedNC | 11.9 | 6.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 2 ms | guided | 19.6 | 6.0 | 0.523 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 2 ms | guidedJ | 10.9 | 8.0 | 0.017 | 42.0 | 0.000 | 44.2 |
| LogNormal | 15,000 | busy 2 ms | guidedNC | 11.4 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 2 ms | guided | 19.6 | 8.0 | 0.409 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 2 ms | guidedJ | 10.6 | 8.0 | 0.064 | 42.2 | 0.000 | 53.1 |
| LogNormal | 25,000 | busy 2 ms | guidedNC | 11.0 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 20 ms | guided | 0.0 | 1.0 | 1.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 20 ms | guidedJ | 10.9 | 1.0 | 0.000 | 28.4 | 0.000 | 32.3 |
| LogNormal | 4,096 | busy 20 ms | guidedNC | 8.1 | 1.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 20 ms | guided | 29.6 | 2.0 | 0.915 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 20 ms | guidedJ | 10.9 | 2.0 | 0.000 | 35.4 | 0.000 | 41.2 |
| LogNormal | 6,000 | busy 20 ms | guidedNC | 8.4 | 2.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 20 ms | guided | 29.6 | 4.0 | 0.740 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 20 ms | guidedJ | 7.7 | 4.5 | 0.000 | 42.1 | 0.000 | 46.8 |
| LogNormal | 10,000 | busy 20 ms | guidedNC | 7.8 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 20 ms | guided | 29.8 | 6.0 | 0.609 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 20 ms | guidedJ | 7.2 | 6.5 | 0.051 | 42.4 | 0.000 | 52.2 |
| LogNormal | 15,000 | busy 20 ms | guidedNC | 7.7 | 6.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 20 ms | guided | 29.8 | 7.0 | 0.484 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 20 ms | guidedJ | 7.4 | 7.0 | 0.107 | 43.2 | 0.000 | 72.1 |
| LogNormal | 25,000 | busy 20 ms | guidedNC | 8.1 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 2 ms | guided | 25.9 | 4.0 | 0.250 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 2 ms | guidedJ | 25.9 | 4.0 | 0.000 | 64.3 | 0.000 | 79.4 |
| LogNormal | 4,096 | sleep 2 ms | guidedNC | 27.2 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 2 ms | guided | 25.4 | 4.0 | 0.276 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 2 ms | guidedJ | 26.1 | 4.0 | 0.000 | 84.2 | 0.000 | 104.8 |
| LogNormal | 6,000 | sleep 2 ms | guidedNC | 27.4 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 2 ms | guided | 25.4 | 4.0 | 0.272 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 2 ms | guidedJ | 27.0 | 4.0 | 0.000 | 109.2 | 0.000 | 158.8 |
| LogNormal | 10,000 | sleep 2 ms | guidedNC | 29.3 | 3.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 2 ms | guided | 26.2 | 4.0 | 0.268 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 2 ms | guidedJ | 25.6 | 4.0 | 0.000 | 164.0 | 0.000 | 197.3 |
| LogNormal | 15,000 | sleep 2 ms | guidedNC | 27.4 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 2 ms | guided | 25.8 | 4.0 | 0.260 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 2 ms | guidedJ | 26.1 | 4.0 | 0.000 | 247.9 | 0.000 | 278.1 |
| LogNormal | 25,000 | sleep 2 ms | guidedNC | 27.4 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 20 ms | guided | 36.1 | 4.0 | 0.281 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 20 ms | guidedJ | 33.5 | 4.0 | 0.000 | 69.9 | 0.000 | 98.1 |
| LogNormal | 4,096 | sleep 20 ms | guidedNC | 37.2 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 20 ms | guided | 35.2 | 4.0 | 0.296 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 20 ms | guidedJ | 38.2 | 3.5 | 0.000 | 105.5 | 0.000 | 144.9 |
| LogNormal | 6,000 | sleep 20 ms | guidedNC | 35.8 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 20 ms | guided | 35.5 | 4.0 | 0.275 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 20 ms | guidedJ | 36.1 | 4.0 | 0.000 | 117.2 | 0.000 | 167.5 |
| LogNormal | 10,000 | sleep 20 ms | guidedNC | 36.7 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 20 ms | guided | 37.0 | 4.0 | 0.275 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 20 ms | guidedJ | 38.4 | 4.0 | 0.000 | 176.4 | 0.000 | 239.5 |
| LogNormal | 15,000 | sleep 20 ms | guidedNC | 33.2 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 20 ms | guided | 38.8 | 4.0 | 0.266 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 20 ms | guidedJ | 32.7 | 4.0 | 0.000 | 256.4 | 0.000 | 320.9 |
| LogNormal | 25,000 | sleep 20 ms | guidedNC | 39.0 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 0 ms | guided | 4.8 | 4.0 | 0.375 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 0 ms | guidedJ | 4.2 | 4.0 | 0.000 | 15.1 | 0.000 | 38.6 |
| Poisson | 4,096 | busy 0 ms | guidedNC | 4.7 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 0 ms | guided | 4.5 | 4.0 | 0.272 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 0 ms | guidedJ | 4.2 | 4.5 | 0.000 | 20.1 | 0.000 | 43.4 |
| Poisson | 6,000 | busy 0 ms | guidedNC | 4.6 | 5.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 0 ms | guided | 4.8 | 5.0 | 0.331 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 0 ms | guidedJ | 4.3 | 5.5 | 0.000 | 31.8 | 0.000 | 54.0 |
| Poisson | 10,000 | busy 0 ms | guidedNC | 4.8 | 6.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 0 ms | guided | 5.0 | 6.0 | 0.294 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 0 ms | guidedJ | 4.4 | 6.5 | 0.017 | 42.2 | 0.000 | 63.9 |
| Poisson | 15,000 | busy 0 ms | guidedNC | 4.9 | 6.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 0 ms | guided | 4.8 | 8.0 | 0.291 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 0 ms | guidedJ | 4.7 | 8.0 | 0.015 | 60.5 | 0.000 | 84.0 |
| Poisson | 25,000 | busy 0 ms | guidedNC | 5.0 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 2 ms | guided | 19.6 | 4.0 | 0.688 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 2 ms | guidedJ | 11.1 | 5.0 | 0.000 | 34.2 | 0.000 | 40.8 |
| Poisson | 4,096 | busy 2 ms | guidedNC | 11.6 | 5.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 2 ms | guided | 19.6 | 6.0 | 0.573 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 2 ms | guidedJ | 10.8 | 6.0 | 0.000 | 41.0 | 0.000 | 42.2 |
| Poisson | 6,000 | busy 2 ms | guidedNC | 11.4 | 6.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 2 ms | guided | 19.6 | 8.0 | 0.454 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 2 ms | guidedJ | 10.0 | 8.0 | 0.046 | 42.7 | 0.000 | 58.0 |
| Poisson | 10,000 | busy 2 ms | guidedNC | 10.4 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 2 ms | guided | 19.6 | 8.0 | 0.368 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 2 ms | guidedJ | 10.8 | 8.0 | 0.092 | 42.0 | 0.000 | 52.8 |
| Poisson | 15,000 | busy 2 ms | guidedNC | 11.1 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 2 ms | guided | 19.6 | 8.0 | 0.307 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 2 ms | guidedJ | 10.8 | 8.0 | 0.132 | 42.0 | 0.000 | 53.4 |
| Poisson | 25,000 | busy 2 ms | guidedNC | 11.1 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 20 ms | guided | 29.9 | 3.0 | 0.750 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 20 ms | guidedJ | 7.9 | 3.0 | 0.000 | 39.6 | 0.000 | 42.4 |
| Poisson | 4,096 | busy 20 ms | guidedNC | 7.9 | 3.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 20 ms | guided | 29.8 | 4.0 | 0.659 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 20 ms | guidedJ | 7.0 | 5.0 | 0.000 | 42.2 | 0.000 | 46.3 |
| Poisson | 6,000 | busy 20 ms | guidedNC | 7.8 | 5.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 20 ms | guided | 30.0 | 7.0 | 0.514 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 20 ms | guidedJ | 7.0 | 7.0 | 0.098 | 42.2 | 0.000 | 56.1 |
| Poisson | 10,000 | busy 20 ms | guidedNC | 7.9 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 20 ms | guided | 29.8 | 7.0 | 0.412 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 20 ms | guidedJ | 7.0 | 7.0 | 0.128 | 42.4 | 0.000 | 64.5 |
| Poisson | 15,000 | busy 20 ms | guidedNC | 7.7 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 20 ms | guided | 30.0 | 8.0 | 0.331 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 20 ms | guidedJ | 7.0 | 8.0 | 0.157 | 42.2 | 0.000 | 75.1 |
| Poisson | 25,000 | busy 20 ms | guidedNC | 7.7 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 2 ms | guided | 25.6 | 4.0 | 0.250 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 2 ms | guidedJ | 26.1 | 4.0 | 0.000 | 113.9 | 0.000 | 128.5 |
| Poisson | 4,096 | sleep 2 ms | guidedNC | 27.6 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 2 ms | guided | 25.5 | 4.0 | 0.267 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 2 ms | guidedJ | 25.9 | 4.0 | 0.000 | 148.8 | 0.000 | 179.1 |
| Poisson | 6,000 | sleep 2 ms | guidedNC | 24.8 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 2 ms | guided | 25.1 | 4.0 | 0.262 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 2 ms | guidedJ | 25.6 | 4.0 | 0.000 | 229.8 | 0.000 | 266.6 |
| Poisson | 10,000 | sleep 2 ms | guidedNC | 27.6 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 2 ms | guided | 25.4 | 4.0 | 0.258 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 2 ms | guidedJ | 26.1 | 4.0 | 0.000 | 333.3 | 0.000 | 371.8 |
| Poisson | 15,000 | sleep 2 ms | guidedNC | 27.7 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 2 ms | guided | 25.9 | 4.0 | 0.254 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 2 ms | guidedJ | 25.8 | 4.0 | 0.000 | 537.0 | 0.000 | 576.2 |
| Poisson | 25,000 | sleep 2 ms | guidedNC | 27.8 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 20 ms | guided | 32.8 | 4.0 | 0.312 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 20 ms | guidedJ | 36.0 | 4.0 | 0.000 | 117.3 | 0.000 | 163.2 |
| Poisson | 4,096 | sleep 20 ms | guidedNC | 39.5 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 20 ms | guided | 38.2 | 4.0 | 0.281 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 20 ms | guidedJ | 38.2 | 4.0 | 0.000 | 129.0 | 0.000 | 200.3 |
| Poisson | 6,000 | sleep 20 ms | guidedNC | 40.5 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 20 ms | guided | 40.9 | 4.0 | 0.263 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 20 ms | guidedJ | 36.2 | 4.0 | 0.000 | 212.6 | 0.000 | 381.0 |
| Poisson | 10,000 | sleep 20 ms | guidedNC | 41.9 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 20 ms | guided | 34.0 | 4.0 | 0.260 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 20 ms | guidedJ | 34.8 | 4.0 | 0.000 | 263.6 | 0.000 | 438.3 |
| Poisson | 15,000 | sleep 20 ms | guidedNC | 39.0 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 20 ms | guided | 35.8 | 4.0 | 0.256 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 20 ms | guidedJ | 33.1 | 4.0 | 0.000 | 407.0 | 0.000 | 681.9 |
| Poisson | 25,000 | sleep 20 ms | guidedNC | 36.4 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |

## 7. vec per process (the bimodality guard): ns/element by round, max ÷ min

| Row | Size | State | Rounds | max ÷ min |
|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | 342.59, 349.23 | 1.02 |
| GammaCDF | 20,000 | sleep 2 ms | 325.52, 332.52 | 1.02 |
| GammaCDF | 15,000 | sleep 20 ms | 572.42, 642.00 | 1.12 |
| GammaCDF | 20,000 | sleep 20 ms | 570.76, 520.76 | 1.10 |
| LogNormal | 4,096 | busy 0 ms | 3.89, 3.93 | 1.01 |
| LogNormal | 6,000 | busy 0 ms | 4.01, 4.10 | 1.02 |
| LogNormal | 10,000 | busy 0 ms | 4.00, 4.01 | 1.00 |
| LogNormal | 15,000 | busy 0 ms | 4.09, 4.03 | 1.02 |
| LogNormal | 25,000 | busy 0 ms | 3.98, 3.99 | 1.00 |
| LogNormal | 4,096 | busy 2 ms | 3.92, 4.01 | 1.02 |
| LogNormal | 6,000 | busy 2 ms | 4.04, 4.04 | 1.00 |
| LogNormal | 10,000 | busy 2 ms | 3.96, 3.96 | 1.00 |
| LogNormal | 15,000 | busy 2 ms | 3.99, 4.01 | 1.00 |
| LogNormal | 25,000 | busy 2 ms | 3.89, 3.93 | 1.01 |
| LogNormal | 4,096 | busy 20 ms | 4.07, 4.09 | 1.00 |
| LogNormal | 6,000 | busy 20 ms | 4.01, 3.96 | 1.01 |
| LogNormal | 10,000 | busy 20 ms | 4.03, 4.04 | 1.00 |
| LogNormal | 15,000 | busy 20 ms | 4.01, 4.03 | 1.00 |
| LogNormal | 25,000 | busy 20 ms | 3.90, 3.89 | 1.00 |
| LogNormal | 4,096 | sleep 2 ms | 31.93, 31.93 | 1.00 |
| LogNormal | 6,000 | sleep 2 ms | 31.85, 31.88 | 1.00 |
| LogNormal | 10,000 | sleep 2 ms | 31.59, 31.59 | 1.00 |
| LogNormal | 15,000 | sleep 2 ms | 31.42, 31.42 | 1.00 |
| LogNormal | 25,000 | sleep 2 ms | 31.66, 31.51 | 1.00 |
| LogNormal | 4,096 | sleep 20 ms | 32.67, 32.93 | 1.01 |
| LogNormal | 6,000 | sleep 20 ms | 32.58, 32.87 | 1.01 |
| LogNormal | 10,000 | sleep 20 ms | 34.32, 32.17 | 1.07 |
| LogNormal | 15,000 | sleep 20 ms | 33.43, 25.46 | 1.31 **bimodal?** |
| LogNormal | 25,000 | sleep 20 ms | 32.70, 31.58 | 1.04 |
| Poisson | 4,096 | busy 0 ms | 9.14, 9.14 | 1.00 |
| Poisson | 6,000 | busy 0 ms | 9.13, 9.13 | 1.00 |
| Poisson | 10,000 | busy 0 ms | 9.15, 9.15 | 1.00 |
| Poisson | 15,000 | busy 0 ms | 9.14, 9.14 | 1.00 |
| Poisson | 25,000 | busy 0 ms | 9.32, 9.15 | 1.02 |
| Poisson | 4,096 | busy 2 ms | 9.14, 9.14 | 1.00 |
| Poisson | 6,000 | busy 2 ms | 9.79, 9.14 | 1.07 |
| Poisson | 10,000 | busy 2 ms | 9.15, 9.15 | 1.00 |
| Poisson | 15,000 | busy 2 ms | 9.15, 9.14 | 1.00 |
| Poisson | 25,000 | busy 2 ms | 9.15, 9.15 | 1.00 |
| Poisson | 4,096 | busy 20 ms | 9.14, 9.14 | 1.00 |
| Poisson | 6,000 | busy 20 ms | 9.15, 9.14 | 1.00 |
| Poisson | 10,000 | busy 20 ms | 9.15, 9.17 | 1.00 |
| Poisson | 15,000 | busy 20 ms | 9.15, 9.15 | 1.00 |
| Poisson | 25,000 | busy 20 ms | 9.16, 9.48 | 1.04 |
| Poisson | 4,096 | sleep 2 ms | 82.53, 82.52 | 1.00 |
| Poisson | 6,000 | sleep 2 ms | 82.29, 82.28 | 1.00 |
| Poisson | 10,000 | sleep 2 ms | 82.15, 82.14 | 1.00 |
| Poisson | 15,000 | sleep 2 ms | 82.08, 82.08 | 1.00 |
| Poisson | 25,000 | sleep 2 ms | 82.08, 82.08 | 1.00 |
| Poisson | 4,096 | sleep 20 ms | 82.95, 82.83 | 1.00 |
| Poisson | 6,000 | sleep 20 ms | 66.06, 82.53 | 1.25 |
| Poisson | 10,000 | sleep 20 ms | 82.36, 82.36 | 1.00 |
| Poisson | 15,000 | sleep 20 ms | 82.20, 82.14 | 1.00 |
| Poisson | 25,000 | sleep 20 ms | 82.31, 82.22 | 1.00 |

Cells with vec max ÷ min above 1.3: 1

vec's cluster (SCHED_CPU traced passes; mean over rounds):

| Row | Size | State | Calls starting on E | P ns/element | E ns/element |
|---|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | 0.00 | 347.2 | 0.0 |
| GammaCDF | 20,000 | sleep 2 ms | 0.00 | 327.9 | 0.0 |
| GammaCDF | 15,000 | sleep 20 ms | 0.81 | 381.0 | 743.9 |
| GammaCDF | 20,000 | sleep 20 ms | 0.50 | 467.1 | 601.2 |
| LogNormal | 4,096 | busy 0 ms | 0.00 | 4.0 | 0.0 |
| LogNormal | 6,000 | busy 0 ms | 0.00 | 4.0 | 0.0 |
| LogNormal | 10,000 | busy 0 ms | 0.00 | 4.0 | 7.7 |
| LogNormal | 15,000 | busy 0 ms | 0.00 | 4.0 | 0.0 |
| LogNormal | 25,000 | busy 0 ms | 0.00 | 4.0 | 0.0 |
| LogNormal | 4,096 | busy 2 ms | 0.00 | 3.9 | 0.0 |
| LogNormal | 6,000 | busy 2 ms | 0.00 | 4.0 | 0.0 |
| LogNormal | 10,000 | busy 2 ms | 0.00 | 3.9 | 0.0 |
| LogNormal | 15,000 | busy 2 ms | 0.00 | 4.0 | 0.0 |
| LogNormal | 25,000 | busy 2 ms | 0.00 | 3.9 | 0.0 |
| LogNormal | 4,096 | busy 20 ms | 0.00 | 4.0 | 0.0 |
| LogNormal | 6,000 | busy 20 ms | 0.00 | 4.0 | 0.0 |
| LogNormal | 10,000 | busy 20 ms | 0.00 | 4.0 | 0.0 |
| LogNormal | 15,000 | busy 20 ms | 0.00 | 4.0 | 0.0 |
| LogNormal | 25,000 | busy 20 ms | 0.00 | 3.9 | 0.0 |
| LogNormal | 4,096 | sleep 2 ms | 1.00 | 0.0 | 32.1 |
| LogNormal | 6,000 | sleep 2 ms | 1.00 | 0.0 | 31.9 |
| LogNormal | 10,000 | sleep 2 ms | 1.00 | 0.0 | 26.6 |
| LogNormal | 15,000 | sleep 2 ms | 1.00 | 0.0 | 31.4 |
| LogNormal | 25,000 | sleep 2 ms | 1.00 | 0.0 | 31.3 |
| LogNormal | 4,096 | sleep 20 ms | 1.00 | 0.0 | 32.9 |
| LogNormal | 6,000 | sleep 20 ms | 0.94 | 5.0 | 32.7 |
| LogNormal | 10,000 | sleep 20 ms | 0.99 | 2.7 | 32.2 |
| LogNormal | 15,000 | sleep 20 ms | 1.00 | 0.0 | 31.8 |
| LogNormal | 25,000 | sleep 20 ms | 1.00 | 0.0 | 31.5 |
| Poisson | 4,096 | busy 0 ms | 0.00 | 9.1 | 19.6 |
| Poisson | 6,000 | busy 0 ms | 0.00 | 9.1 | 0.0 |
| Poisson | 10,000 | busy 0 ms | 0.00 | 9.2 | 0.0 |
| Poisson | 15,000 | busy 0 ms | 0.00 | 9.1 | 0.0 |
| Poisson | 25,000 | busy 0 ms | 0.00 | 9.2 | 0.0 |
| Poisson | 4,096 | busy 2 ms | 0.00 | 9.1 | 0.0 |
| Poisson | 6,000 | busy 2 ms | 0.00 | 9.1 | 0.0 |
| Poisson | 10,000 | busy 2 ms | 0.00 | 9.2 | 0.0 |
| Poisson | 15,000 | busy 2 ms | 0.00 | 9.1 | 22.5 |
| Poisson | 25,000 | busy 2 ms | 0.00 | 9.2 | 0.0 |
| Poisson | 4,096 | busy 20 ms | 0.00 | 9.1 | 0.0 |
| Poisson | 6,000 | busy 20 ms | 0.00 | 9.2 | 0.0 |
| Poisson | 10,000 | busy 20 ms | 0.00 | 9.2 | 0.0 |
| Poisson | 15,000 | busy 20 ms | 0.00 | 9.1 | 0.0 |
| Poisson | 25,000 | busy 20 ms | 0.00 | 9.2 | 0.0 |
| Poisson | 4,096 | sleep 2 ms | 0.99 | 17.9 | 82.5 |
| Poisson | 6,000 | sleep 2 ms | 1.00 | 0.0 | 82.3 |
| Poisson | 10,000 | sleep 2 ms | 0.91 | 13.9 | 82.1 |
| Poisson | 15,000 | sleep 2 ms | 1.00 | 0.0 | 82.1 |
| Poisson | 25,000 | sleep 2 ms | 0.99 | 17.8 | 82.1 |
| Poisson | 4,096 | sleep 20 ms | 0.96 | 4.7 | 82.7 |
| Poisson | 6,000 | sleep 20 ms | 0.91 | 13.1 | 82.5 |
| Poisson | 10,000 | sleep 20 ms | 1.00 | 0.0 | 82.3 |
| Poisson | 15,000 | sleep 20 ms | 1.00 | 0.0 | 82.4 |
| Poisson | 25,000 | sleep 20 ms | 1.00 | 0.0 | 82.2 |
