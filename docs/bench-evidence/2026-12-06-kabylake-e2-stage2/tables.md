# E2 stage 2, floor rules: /Users/wolfman/Development/libstats-proto/docs/bench-evidence/2026-12-06-kabylake-e2-stage2

## 0. Integrity

- timed rows: 4104; rounds: [1, 2]; join bounds: [50, 100] us
- rows not bit-identical: 0
- sleeping cells over 1.5x the gap asked: 1478
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3188 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3186 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3185 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3186 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3185 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3186 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3187 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3189 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3190 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3189 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3186 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3185 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3186 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3186 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3186 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3186 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3189 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3188 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3187 us
  - r1_sleep_cheap.csv ('Poisson', 4096, 'sleep', 2000) achieved 3184 us

## 1. Cost estimates (ns per element, vec of 10,000 back to back, per process)

| File | GammaCDF | LogNormal | Poisson | tier |
|---|---|---|---|---|
| r1_busy_cheap.csv |  | 6.01 | 22.81 | 11.71 |
| r1_busy_cheap_j100.csv |  | 6.01 | 21.65 | 11.41 |
| r1_sleep_cheap.csv |  | 6.02 | 21.66 | 11.42 |
| r1_sleep_cheap_j100.csv |  | 6.36 | 21.65 | 11.74 |
| r1_sleep_gamma.csv | 293.30 | 6.04 | 21.65 | 11.43 |
| r1_sleep_gamma_j100.csv | 289.29 | 6.29 | 21.65 | 11.66 |
| r2_busy_cheap.csv |  | 6.04 | 21.66 | 11.44 |
| r2_busy_cheap_j100.csv |  | 6.06 | 21.66 | 11.45 |
| r2_sleep_cheap.csv |  | 6.17 | 22.17 | 11.70 |
| r2_sleep_cheap_j100.csv |  | 6.02 | 21.66 | 11.42 |
| r2_sleep_gamma.csv | 293.89 | 6.36 | 22.87 | 12.06 |
| r2_sleep_gamma_j100.csv | 292.43 | 6.02 | 21.65 | 11.42 |

Spread over processes: GammaCDF 289.29–293.89 (max/min 1.02); LogNormal 6.01–6.36 (max/min 1.06); Poisson 21.65–22.87 (max/min 1.06); tier 11.41–12.06 (max/min 1.06)

## 2. Per cell: vec and each rule at floor 0 (ns/element, mean of rounds), best schedule

| Row | Size | State | vec | guided | guidedNC | guidedJ | Best | Best ÷ vec |
|---|---|---|---|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | 440.21 | 121.40 | 120.76 | 120.17 | guided/F25t 103.76 | 0.24 |
| GammaCDF | 20,000 | sleep 2 ms | 409.40 | 116.09 | 115.51 | 115.17 | guided/F10r 87.85 | 0.21 |
| GammaCDF | 15,000 | sleep 20 ms | 513.00 | 121.71 | 121.19 | 120.40 | guidedJ/F10r 120.32 | 0.23 |
| GammaCDF | 20,000 | sleep 20 ms | 482.90 | 117.29 | 115.56 | 115.92 | guidedJ/F100r 100.25 | 0.21 |
| LogNormal | 4,096 | busy 0 ms | 5.91 | 6.28 | 8.15 | 7.00 | guided/F25t 4.78 | 0.81 |
| LogNormal | 6,000 | busy 0 ms | 6.04 | 5.65 | 6.15 | 5.67 | guided/F50t 4.21 | 0.70 |
| LogNormal | 10,000 | busy 0 ms | 6.03 | 3.85 | 4.47 | 3.95 | guided/F10r 3.70 | 0.61 |
| LogNormal | 15,000 | busy 0 ms | 6.14 | 3.13 | 3.40 | 3.26 | guided/F25t 2.97 | 0.48 |
| LogNormal | 25,000 | busy 0 ms | 6.25 | 2.51 | 2.65 | 2.52 | guidedJ/F25t 2.49 | 0.40 |
| LogNormal | 4,096 | busy 2 ms | 8.30 | 20.09 | 20.48 | 20.35 | guided/F100r 8.28 | 1.00 |
| LogNormal | 6,000 | busy 2 ms | 7.93 | 14.68 | 14.82 | 14.33 | vec 7.93 | 1.00 |
| LogNormal | 10,000 | busy 2 ms | 7.23 | 9.47 | 9.63 | 9.79 | guidedJ/F100r 7.05 | 0.98 |
| LogNormal | 15,000 | busy 2 ms | 6.78 | 6.93 | 6.97 | 6.69 | guided/F100t 6.16 | 0.91 |
| LogNormal | 25,000 | busy 2 ms | 6.65 | 4.76 | 4.75 | 4.84 | guidedNC 4.75 | 0.71 |
| LogNormal | 4,096 | busy 20 ms | 8.51 | 19.38 | 20.56 | 20.63 | guidedNC/F25r 8.40 | 0.99 |
| LogNormal | 6,000 | busy 20 ms | 7.95 | 14.93 | 15.41 | 14.79 | guidedNC/F50r 7.90 | 0.99 |
| LogNormal | 10,000 | busy 20 ms | 7.30 | 10.04 | 9.91 | 9.89 | guidedNC/F100r 7.25 | 0.99 |
| LogNormal | 15,000 | busy 20 ms | 6.91 | 7.19 | 7.34 | 7.25 | guided/F50r 6.80 | 0.98 |
| LogNormal | 25,000 | busy 20 ms | 6.82 | 4.80 | 4.90 | 4.93 | guided 4.80 | 0.70 |
| LogNormal | 4,096 | sleep 2 ms | 21.99 | 33.08 | 35.01 | 34.47 | guided/F100r 21.94 | 1.00 |
| LogNormal | 6,000 | sleep 2 ms | 23.00 | 26.96 | 28.26 | 25.37 | guidedNC/F10t 20.65 | 0.90 |
| LogNormal | 10,000 | sleep 2 ms | 21.45 | 18.27 | 19.15 | 19.15 | guidedJ/F100r 15.36 | 0.72 |
| LogNormal | 15,000 | sleep 2 ms | 20.90 | 13.61 | 14.18 | 13.87 | guided 13.61 | 0.65 |
| LogNormal | 25,000 | sleep 2 ms | 20.84 | 10.12 | 10.05 | 10.08 | guidedJ/F10t 8.24 | 0.40 |
| LogNormal | 4,096 | sleep 20 ms | 22.01 | 33.42 | 35.08 | 34.63 | guidedJ/F100r 21.94 | 1.00 |
| LogNormal | 6,000 | sleep 20 ms | 22.93 | 26.62 | 26.10 | 27.12 | guidedJ/F50r 21.68 | 0.95 |
| LogNormal | 10,000 | sleep 20 ms | 21.47 | 17.89 | 19.25 | 18.82 | guidedNC/F10r 15.34 | 0.71 |
| LogNormal | 15,000 | sleep 20 ms | 20.91 | 13.72 | 13.96 | 13.70 | guided/F25t 13.11 | 0.63 |
| LogNormal | 25,000 | sleep 20 ms | 20.56 | 10.13 | 10.14 | 10.14 | guided/F10r 9.61 | 0.47 |
| Poisson | 4,096 | busy 0 ms | 21.77 | 10.87 | 13.44 | 12.58 | guided/F10r 10.72 | 0.49 |
| Poisson | 6,000 | busy 0 ms | 21.67 | 9.40 | 10.44 | 9.95 | guided/F10t 8.73 | 0.40 |
| Poisson | 10,000 | busy 0 ms | 21.65 | 8.04 | 8.25 | 7.63 | guidedJ 7.63 | 0.35 |
| Poisson | 15,000 | busy 0 ms | 21.71 | 7.48 | 7.21 | 6.87 | guidedJ 6.87 | 0.32 |
| Poisson | 25,000 | busy 0 ms | 21.65 | 6.88 | 6.46 | 6.57 | guidedNC/F10r 6.33 | 0.29 |
| Poisson | 4,096 | busy 2 ms | 21.74 | 25.17 | 25.47 | 25.24 | guided/F25t 19.66 | 0.90 |
| Poisson | 6,000 | busy 2 ms | 21.68 | 18.34 | 18.14 | 18.00 | guided/F50t 17.79 | 0.82 |
| Poisson | 10,000 | busy 2 ms | 22.24 | 13.17 | 13.03 | 13.28 | guidedJ/F10t 12.48 | 0.56 |
| Poisson | 15,000 | busy 2 ms | 21.66 | 10.39 | 10.38 | 10.38 | guided/F10t 10.37 | 0.48 |
| Poisson | 25,000 | busy 2 ms | 21.66 | 8.41 | 8.29 | 8.22 | guidedJ/F10r 8.16 | 0.38 |
| Poisson | 4,096 | busy 20 ms | 21.76 | 24.61 | 26.81 | 25.51 | guided/F50r 21.38 | 0.98 |
| Poisson | 6,000 | busy 20 ms | 21.82 | 18.85 | 19.77 | 18.91 | guided/F50t 18.23 | 0.84 |
| Poisson | 10,000 | busy 20 ms | 22.52 | 13.44 | 13.67 | 13.42 | guided/F25r 13.11 | 0.58 |
| Poisson | 15,000 | busy 20 ms | 21.73 | 10.56 | 10.69 | 10.68 | guided 10.56 | 0.49 |
| Poisson | 25,000 | busy 20 ms | 21.76 | 8.27 | 8.46 | 8.35 | guidedJ/F25r 8.25 | 0.38 |
| Poisson | 4,096 | sleep 2 ms | 65.33 | 48.67 | 52.97 | 51.18 | guided/F10r 46.69 | 0.71 |
| Poisson | 6,000 | sleep 2 ms | 64.76 | 35.70 | 39.77 | 36.43 | guided 35.70 | 0.55 |
| Poisson | 10,000 | sleep 2 ms | 64.28 | 27.95 | 28.61 | 28.14 | guidedJ/F10t 27.62 | 0.43 |
| Poisson | 15,000 | sleep 2 ms | 60.45 | 23.10 | 23.86 | 23.37 | guidedJ/F25t 22.63 | 0.37 |
| Poisson | 25,000 | sleep 2 ms | 54.61 | 19.57 | 19.36 | 19.32 | guidedJ/F10r 18.33 | 0.34 |
| Poisson | 4,096 | sleep 20 ms | 65.34 | 49.08 | 51.34 | 48.97 | guided/F10t 46.36 | 0.71 |
| Poisson | 6,000 | sleep 20 ms | 64.81 | 36.98 | 39.09 | 32.43 | guidedJ 32.43 | 0.50 |
| Poisson | 10,000 | sleep 20 ms | 64.30 | 27.54 | 28.56 | 27.77 | guidedJ/F10t 26.84 | 0.42 |
| Poisson | 15,000 | sleep 20 ms | 60.46 | 22.32 | 23.87 | 23.27 | guided 22.32 | 0.37 |
| Poisson | 25,000 | sleep 20 ms | 54.25 | 19.43 | 17.17 | 19.21 | guidedNC 17.17 | 0.32 |

## 3. Floors: time ÷ the cell's best, geometric mean (worst) over each state's cells

Floor 0 wakes every helper; a floor wakes floor(N × cost ÷ F) helpers, none = the caller alone. Cheap rows (Poisson, LogNormal) and Gamma CDF apart: the tier's cost is the cheap rows' geometric mean, so it under-helps Gamma CDF by design.

### cheap rows

| Rule | Cost | Floor | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|---|---|---|
| guided | - | 0 | 1.102 (1.34) | 1.257 (2.43) | 1.228 (2.31) | 1.127 (1.51) | 1.129 (1.52) |
| guided | row | 10 | 1.112 (1.43) | 1.248 (2.29) | 1.238 (2.43) | 1.131 (1.59) | 1.134 (1.61) |
| guided | row | 25 | 1.104 (1.24) | 1.133 (1.48) | 1.101 (1.35) | 1.084 (1.23) | 1.072 (1.15) |
| guided | row | 50 | 1.221 (1.43) | 1.076 (1.23) | 1.060 (1.19) | 1.106 (1.25) | 1.106 (1.29) |
| guided | row | 100 | 1.486 (2.08) | 1.077 (1.31) | 1.057 (1.27) | 1.224 (1.55) | 1.256 (1.60) |
| guided | tier | 10 | 1.132 (1.63) | 1.254 (2.40) | 1.235 (2.27) | 1.112 (1.28) | 1.121 (1.44) |
| guided | tier | 25 | 1.164 (1.47) | 1.203 (1.83) | 1.206 (1.90) | 1.129 (1.45) | 1.140 (1.35) |
| guided | tier | 50 | 1.261 (2.03) | 1.140 (1.36) | 1.100 (1.33) | 1.153 (1.40) | 1.153 (1.41) |
| guided | tier | 100 | 1.570 (2.49) | 1.151 (1.40) | 1.139 (1.41) | 1.327 (1.82) | 1.323 (2.00) |
| guidedNC | - | 0 | 1.203 (1.70) | 1.259 (2.47) | 1.266 (2.45) | 1.176 (1.60) | 1.152 (1.60) |
| guidedNC | row | 10 | 1.249 (2.10) | 1.275 (2.51) | 1.275 (2.59) | 1.190 (1.77) | 1.163 (1.76) |
| guidedNC | row | 25 | 1.319 (2.05) | 1.240 (1.94) | 1.258 (2.40) | 1.213 (1.54) | 1.220 (1.47) |
| guidedNC | row | 50 | 1.561 (2.50) | 1.317 (1.85) | 1.321 (1.94) | 1.321 (1.75) | 1.337 (1.82) |
| guidedNC | row | 100 | 1.776 (2.90) | 1.262 (1.86) | 1.270 (1.94) | 1.447 (2.62) | 1.484 (2.33) |
| guidedNC | tier | 10 | 1.220 (1.83) | 1.263 (2.47) | 1.269 (2.54) | 1.150 (1.67) | 1.191 (1.72) |
| guidedNC | tier | 25 | 1.438 (2.47) | 1.384 (2.47) | 1.408 (2.44) | 1.291 (1.74) | 1.309 (1.75) |
| guidedNC | tier | 50 | 1.640 (2.90) | 1.400 (2.23) | 1.408 (2.32) | 1.362 (2.12) | 1.400 (2.33) |
| guidedNC | tier | 100 | 2.163 (3.62) | 1.550 (2.54) | 1.551 (2.56) | 1.713 (2.82) | 1.723 (2.85) |
| guidedJ | - | 0 | 1.125 (1.46) | 1.253 (2.46) | 1.244 (2.46) | 1.140 (1.57) | 1.130 (1.58) |
| guidedJ | row | 10 | 1.161 (1.72) | 1.237 (2.44) | 1.257 (2.53) | 1.139 (1.61) | 1.155 (1.65) |
| guidedJ | row | 25 | 1.134 (1.33) | 1.170 (1.70) | 1.158 (1.88) | 1.116 (1.24) | 1.121 (1.23) |
| guidedJ | row | 50 | 1.231 (1.44) | 1.164 (1.52) | 1.149 (1.51) | 1.127 (1.30) | 1.127 (1.30) |
| guidedJ | row | 100 | 1.474 (2.11) | 1.124 (1.31) | 1.112 (1.32) | 1.227 (1.54) | 1.232 (1.41) |
| guidedJ | tier | 10 | 1.143 (1.68) | 1.235 (2.45) | 1.250 (2.50) | 1.126 (1.58) | 1.150 (1.58) |
| guidedJ | tier | 25 | 1.196 (1.54) | 1.320 (2.64) | 1.302 (2.34) | 1.175 (1.44) | 1.178 (1.41) |
| guidedJ | tier | 50 | 1.292 (2.08) | 1.238 (2.01) | 1.206 (1.96) | 1.192 (1.40) | 1.202 (1.48) |
| guidedJ | tier | 100 | 1.569 (2.48) | 1.268 (1.54) | 1.253 (1.54) | 1.339 (1.82) | 1.352 (2.00) |

Best floor (us) per rule and cost, cheap rows (geometric mean in brackets):

| Rule | Cost | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|---|---|
| guided | row | 0 (1.102) | 50 (1.076) | 100 (1.057) | 25 (1.084) | 25 (1.072) |
| guided | tier | 0 (1.102) | 50 (1.140) | 50 (1.100) | 10 (1.112) | 10 (1.121) |
| guidedNC | row | 0 (1.203) | 25 (1.240) | 25 (1.258) | 0 (1.176) | 0 (1.152) |
| guidedNC | tier | 0 (1.203) | 0 (1.259) | 0 (1.266) | 10 (1.150) | 0 (1.152) |
| guidedJ | row | 0 (1.125) | 100 (1.124) | 100 (1.112) | 25 (1.116) | 25 (1.121) |
| guidedJ | tier | 0 (1.125) | 10 (1.235) | 50 (1.206) | 10 (1.126) | 0 (1.130) |

### Gamma CDF

| Rule | Cost | Floor | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|
| guided | - | 0 | 1.243 (1.32) | 1.088 (1.17) |
| guided | row | 10 | 1.082 (1.17) | 1.075 (1.14) |
| guided | row | 25 | 1.235 (1.30) | 1.080 (1.16) |
| guided | row | 50 | 1.236 (1.31) | 1.083 (1.16) |
| guided | row | 100 | 1.240 (1.31) | 1.081 (1.16) |
| guided | tier | 10 | 1.239 (1.31) | 1.102 (1.16) |
| guided | tier | 25 | 1.141 (1.30) | 1.099 (1.16) |
| guided | tier | 50 | 1.621 (1.62) | 1.452 (1.48) |
| guided | tier | 100 | 2.495 (2.78) | 2.211 (2.43) |
| guidedNC | - | 0 | 1.237 (1.31) | 1.078 (1.15) |
| guidedNC | row | 10 | 1.231 (1.30) | 1.077 (1.15) |
| guidedNC | row | 25 | 1.232 (1.30) | 1.080 (1.16) |
| guidedNC | row | 50 | 1.226 (1.31) | 1.077 (1.15) |
| guidedNC | row | 100 | 1.232 (1.30) | 1.079 (1.15) |
| guidedNC | tier | 10 | 1.229 (1.31) | 1.076 (1.16) |
| guidedNC | tier | 25 | 1.302 (1.31) | 1.139 (1.15) |
| guidedNC | tier | 50 | 1.836 (2.06) | 1.731 (1.82) |
| guidedNC | tier | 100 | 3.535 (4.39) | 3.453 (4.26) |
| guidedJ | - | 0 | 1.232 (1.31) | 1.076 (1.16) |
| guidedJ | row | 10 | 1.191 (1.22) | 1.075 (1.16) |
| guidedJ | row | 25 | 1.225 (1.31) | 1.079 (1.16) |
| guidedJ | row | 50 | 1.228 (1.30) | 1.083 (1.16) |
| guidedJ | row | 100 | 1.233 (1.31) | 1.000 (1.00) |
| guidedJ | tier | 10 | 1.228 (1.31) | 1.077 (1.16) |
| guidedJ | tier | 25 | 1.198 (1.20) | 1.096 (1.16) |
| guidedJ | tier | 50 | 1.637 (1.65) | 1.449 (1.48) |
| guidedJ | tier | 100 | 2.275 (2.78) | 2.217 (2.44) |

Best floor (us) per rule and cost, Gamma CDF (geometric mean in brackets):

| Rule | Cost | sleep 2 ms | sleep 20 ms |
|---|---|---|---|
| guided | row | 10 (1.082) | 10 (1.075) |
| guided | tier | 25 (1.141) | 0 (1.088) |
| guidedNC | row | 50 (1.226) | 50 (1.077) |
| guidedNC | tier | 10 (1.229) | 10 (1.076) |
| guidedJ | row | 10 (1.191) | 100 (1.000) |
| guidedJ | tier | 25 (1.198) | 0 (1.076) |

## 4. guidedJ against guided and guidedNC, floor 0, round by round

| Row | Size | State | guided ÷ guidedNC | guidedJ ÷ guidedNC | guidedJ ÷ guided |
|---|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | 1.01, 1.00 | 1.00, 0.99 | 0.99, 0.99 |
| GammaCDF | 20,000 | sleep 2 ms | 1.00, 1.01 | 1.00, 1.00 | 0.99, 0.99 |
| GammaCDF | 15,000 | sleep 20 ms | 1.01, 1.00 | 1.00, 0.99 | 0.99, 0.99 |
| GammaCDF | 20,000 | sleep 20 ms | 1.01, 1.02 | 1.01, 1.00 | 0.99, 0.98 |
| LogNormal | 4,096 | busy 0 ms | 0.82, 0.72 | 0.88, 0.84 | 1.08, 1.16 |
| LogNormal | 6,000 | busy 0 ms | 0.90, 0.94 | 0.91, 0.93 | 1.02, 0.99 |
| LogNormal | 10,000 | busy 0 ms | 0.82, 0.90 | 0.91, 0.86 | 1.10, 0.95 |
| LogNormal | 15,000 | busy 0 ms | 0.89, 0.95 | 0.98, 0.93 | 1.10, 0.99 |
| LogNormal | 25,000 | busy 0 ms | 0.95, 0.94 | 0.97, 0.94 | 1.02, 0.99 |
| LogNormal | 4,096 | busy 2 ms | 0.99, 0.98 | 0.99, 0.99 | 1.01, 1.02 |
| LogNormal | 6,000 | busy 2 ms | 0.98, 1.00 | 0.96, 0.97 | 0.98, 0.97 |
| LogNormal | 10,000 | busy 2 ms | 0.99, 0.97 | 1.02, 1.01 | 1.03, 1.04 |
| LogNormal | 15,000 | busy 2 ms | 0.99, 1.00 | 0.98, 0.94 | 0.99, 0.94 |
| LogNormal | 25,000 | busy 2 ms | 1.02, 0.99 | 1.02, 1.02 | 1.00, 1.03 |
| LogNormal | 4,096 | busy 20 ms | 0.99, 0.89 | 0.98, 1.03 | 0.99, 1.15 |
| LogNormal | 6,000 | busy 20 ms | 0.98, 0.95 | 0.95, 0.96 | 0.97, 1.01 |
| LogNormal | 10,000 | busy 20 ms | 1.02, 1.01 | 1.00, 1.00 | 0.98, 0.99 |
| LogNormal | 15,000 | busy 20 ms | 0.99, 0.97 | 0.97, 1.00 | 0.99, 1.03 |
| LogNormal | 25,000 | busy 20 ms | 1.00, 0.97 | 1.01, 1.00 | 1.02, 1.04 |
| LogNormal | 4,096 | sleep 2 ms | 1.04, 0.85 | 1.02, 0.95 | 0.98, 1.12 |
| LogNormal | 6,000 | sleep 2 ms | 0.95, 0.95 | 0.89, 0.90 | 0.94, 0.95 |
| LogNormal | 10,000 | sleep 2 ms | 0.96, 0.95 | 1.01, 0.99 | 1.05, 1.05 |
| LogNormal | 15,000 | sleep 2 ms | 0.93, 0.99 | 0.96, 0.99 | 1.04, 1.00 |
| LogNormal | 25,000 | sleep 2 ms | 1.00, 1.01 | 0.99, 1.02 | 0.99, 1.00 |
| LogNormal | 4,096 | sleep 20 ms | 1.02, 0.89 | 1.02, 0.95 | 1.01, 1.07 |
| LogNormal | 6,000 | sleep 20 ms | 0.95, 1.10 | 0.99, 1.10 | 1.04, 1.00 |
| LogNormal | 10,000 | sleep 20 ms | 0.91, 0.95 | 1.00, 0.95 | 1.11, 1.00 |
| LogNormal | 15,000 | sleep 20 ms | 0.92, 1.05 | 0.91, 1.07 | 0.98, 1.01 |
| LogNormal | 25,000 | sleep 20 ms | 1.01, 0.99 | 0.99, 1.01 | 0.99, 1.02 |
| Poisson | 4,096 | busy 0 ms | 0.83, 0.79 | 0.92, 0.95 | 1.11, 1.20 |
| Poisson | 6,000 | busy 0 ms | 0.89, 0.91 | 0.97, 0.94 | 1.08, 1.04 |
| Poisson | 10,000 | busy 0 ms | 0.98, 0.96 | 0.93, 0.91 | 0.95, 0.95 |
| Poisson | 15,000 | busy 0 ms | 0.95, 1.13 | 0.94, 0.97 | 0.98, 0.86 |
| Poisson | 25,000 | busy 0 ms | 1.07, 1.06 | 1.01, 1.02 | 0.95, 0.97 |
| Poisson | 4,096 | busy 2 ms | 1.00, 0.98 | 0.99, 1.00 | 0.99, 1.01 |
| Poisson | 6,000 | busy 2 ms | 1.03, 1.00 | 0.98, 1.00 | 0.96, 1.01 |
| Poisson | 10,000 | busy 2 ms | 1.02, 1.00 | 1.02, 1.02 | 1.00, 1.01 |
| Poisson | 15,000 | busy 2 ms | 1.00, 1.00 | 1.02, 0.98 | 1.02, 0.98 |
| Poisson | 25,000 | busy 2 ms | 1.01, 1.02 | 0.99, 0.99 | 0.98, 0.97 |
| Poisson | 4,096 | busy 20 ms | 0.93, 0.91 | 0.99, 0.91 | 1.07, 1.00 |
| Poisson | 6,000 | busy 20 ms | 0.94, 0.97 | 0.93, 0.98 | 0.99, 1.01 |
| Poisson | 10,000 | busy 20 ms | 0.99, 0.98 | 0.98, 0.98 | 1.00, 1.00 |
| Poisson | 15,000 | busy 20 ms | 0.99, 0.99 | 0.99, 1.01 | 1.00, 1.02 |
| Poisson | 25,000 | busy 20 ms | 0.96, 0.99 | 0.97, 1.00 | 1.01, 1.01 |
| Poisson | 4,096 | sleep 2 ms | 0.89, 0.94 | 0.98, 0.95 | 1.10, 1.00 |
| Poisson | 6,000 | sleep 2 ms | 0.85, 0.94 | 0.86, 0.97 | 1.02, 1.02 |
| Poisson | 10,000 | sleep 2 ms | 0.95, 1.00 | 0.95, 1.02 | 1.00, 1.02 |
| Poisson | 15,000 | sleep 2 ms | 0.96, 0.98 | 0.98, 0.98 | 1.02, 1.00 |
| Poisson | 25,000 | sleep 2 ms | 1.02, 1.00 | 1.01, 0.99 | 0.99, 0.99 |
| Poisson | 4,096 | sleep 20 ms | 0.98, 0.94 | 0.97, 0.94 | 0.99, 1.00 |
| Poisson | 6,000 | sleep 20 ms | 0.95, 0.94 | 0.70, 0.96 | 0.74, 1.02 |
| Poisson | 10,000 | sleep 20 ms | 0.97, 0.96 | 0.97, 0.98 | 1.00, 1.01 |
| Poisson | 15,000 | sleep 20 ms | 0.91, 0.96 | 0.98, 0.97 | 1.08, 1.01 |
| Poisson | 25,000 | sleep 20 ms | 1.30, 1.00 | 1.29, 0.99 | 0.99, 0.99 |

## 5. The join bound's sensitivity: guidedJ at the alternative bound ÷ at 50 us

Per cell, floor 0 and the geometric mean over the eight floor schedules.

| Row | Size | State | 100 us, F0 | 100 us, floors |
|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | 1.001 | 0.997 |
| GammaCDF | 20,000 | sleep 2 ms | 0.989 | 1.027 |
| GammaCDF | 15,000 | sleep 20 ms | 0.999 | 1.004 |
| GammaCDF | 20,000 | sleep 20 ms | 0.998 | 1.016 |
| LogNormal | 4,096 | busy 0 ms | 1.116 | 0.994 |
| LogNormal | 6,000 | busy 0 ms | 0.971 | 1.018 |
| LogNormal | 10,000 | busy 0 ms | 1.040 | 0.987 |
| LogNormal | 15,000 | busy 0 ms | 0.968 | 1.012 |
| LogNormal | 25,000 | busy 0 ms | 1.003 | 1.014 |
| LogNormal | 4,096 | busy 2 ms | 1.003 | 0.984 |
| LogNormal | 6,000 | busy 2 ms | 1.014 | 1.067 |
| LogNormal | 10,000 | busy 2 ms | 0.977 | 1.005 |
| LogNormal | 15,000 | busy 2 ms | 1.023 | 1.001 |
| LogNormal | 25,000 | busy 2 ms | 0.999 | 0.995 |
| LogNormal | 4,096 | busy 20 ms | 0.999 | 1.000 |
| LogNormal | 6,000 | busy 20 ms | 0.985 | 1.017 |
| LogNormal | 10,000 | busy 20 ms | 1.009 | 1.014 |
| LogNormal | 15,000 | busy 20 ms | 1.004 | 1.001 |
| LogNormal | 25,000 | busy 20 ms | 0.995 | 1.000 |
| LogNormal | 4,096 | sleep 2 ms | 1.022 | 0.990 |
| LogNormal | 6,000 | sleep 2 ms | 1.017 | 1.015 |
| LogNormal | 10,000 | sleep 2 ms | 0.990 | 1.046 |
| LogNormal | 15,000 | sleep 2 ms | 1.023 | 0.981 |
| LogNormal | 25,000 | sleep 2 ms | 1.000 | 1.007 |
| LogNormal | 4,096 | sleep 20 ms | 0.995 | 0.996 |
| LogNormal | 6,000 | sleep 20 ms | 0.995 | 1.017 |
| LogNormal | 10,000 | sleep 20 ms | 0.981 | 1.002 |
| LogNormal | 15,000 | sleep 20 ms | 1.025 | 1.030 |
| LogNormal | 25,000 | sleep 20 ms | 0.996 | 1.005 |
| Poisson | 4,096 | busy 0 ms | 1.014 | 1.009 |
| Poisson | 6,000 | busy 0 ms | 1.092 | 1.034 |
| Poisson | 10,000 | busy 0 ms | 1.017 | 0.993 |
| Poisson | 15,000 | busy 0 ms | 1.012 | 0.999 |
| Poisson | 25,000 | busy 0 ms | 1.018 | 1.014 |
| Poisson | 4,096 | busy 2 ms | 1.016 | 1.003 |
| Poisson | 6,000 | busy 2 ms | 1.024 | 0.997 |
| Poisson | 10,000 | busy 2 ms | 0.985 | 0.995 |
| Poisson | 15,000 | busy 2 ms | 1.009 | 0.998 |
| Poisson | 25,000 | busy 2 ms | 1.001 | 0.999 |
| Poisson | 4,096 | busy 20 ms | 1.024 | 1.008 |
| Poisson | 6,000 | busy 20 ms | 1.035 | 1.010 |
| Poisson | 10,000 | busy 20 ms | 1.002 | 0.973 |
| Poisson | 15,000 | busy 20 ms | 0.998 | 1.003 |
| Poisson | 25,000 | busy 20 ms | 1.008 | 1.003 |
| Poisson | 4,096 | sleep 2 ms | 0.999 | 0.982 |
| Poisson | 6,000 | sleep 2 ms | 1.076 | 1.004 |
| Poisson | 10,000 | sleep 2 ms | 1.028 | 1.011 |
| Poisson | 15,000 | sleep 2 ms | 0.987 | 0.992 |
| Poisson | 25,000 | sleep 2 ms | 1.007 | 0.984 |
| Poisson | 4,096 | sleep 20 ms | 1.044 | 1.006 |
| Poisson | 6,000 | sleep 20 ms | 1.105 | 1.004 |
| Poisson | 10,000 | sleep 20 ms | 1.032 | 1.000 |
| Poisson | 15,000 | sleep 20 ms | 0.984 | 1.003 |
| Poisson | 25,000 | sleep 20 ms | 0.993 | 1.010 |

## 6. Traces, floor 0 (medians per call, mean over rounds)

| Row | Size | State | Rule | First worker us | Runners | Caller share | Join wait us | Join timeout | Join wait p90 us |
|---|---|---|---|---|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | guided | 66.2 | 8.0 | 0.135 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 15,000 | sleep 2 ms | guidedJ | 48.5 | 8.0 | 0.127 | 102.0 | 0.000 | 893.8 |
| GammaCDF | 15,000 | sleep 2 ms | guidedNC | 52.1 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 2 ms | guided | 88.8 | 8.0 | 0.138 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 2 ms | guidedJ | 48.5 | 8.0 | 0.122 | 101.8 | 0.000 | 1569.0 |
| GammaCDF | 20,000 | sleep 2 ms | guidedNC | 51.8 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 15,000 | sleep 20 ms | guided | 59.9 | 8.0 | 0.135 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 15,000 | sleep 20 ms | guidedJ | 48.5 | 8.0 | 0.125 | 105.0 | 0.000 | 1828.7 |
| GammaCDF | 15,000 | sleep 20 ms | guidedNC | 52.5 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 20 ms | guided | 71.5 | 8.0 | 0.134 | 0.0 | 0.000 | 0.0 |
| GammaCDF | 20,000 | sleep 20 ms | guidedJ | 49.0 | 8.0 | 0.122 | 112.5 | 0.000 | 1111.2 |
| GammaCDF | 20,000 | sleep 20 ms | guidedNC | 52.5 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 0 ms | guided | 8.3 | 5.0 | 0.312 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 0 ms | guidedJ | 10.3 | 6.0 | 0.188 | 5.7 | 0.000 | 15.6 |
| LogNormal | 4,096 | busy 0 ms | guidedNC | 11.2 | 5.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 0 ms | guided | 10.8 | 6.5 | 0.277 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 0 ms | guidedJ | 9.9 | 7.0 | 0.181 | 6.2 | 0.000 | 15.4 |
| LogNormal | 6,000 | busy 0 ms | guidedNC | 13.7 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 0 ms | guided | 7.4 | 6.0 | 0.249 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 0 ms | guidedJ | 10.8 | 8.0 | 0.169 | 6.2 | 0.000 | 25.2 |
| LogNormal | 10,000 | busy 0 ms | guidedNC | 13.6 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 0 ms | guided | 8.8 | 6.0 | 0.237 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 0 ms | guidedJ | 10.1 | 7.5 | 0.147 | 7.2 | 0.000 | 36.8 |
| LogNormal | 15,000 | busy 0 ms | guidedNC | 14.0 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 0 ms | guided | 11.7 | 8.0 | 0.177 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 0 ms | guidedJ | 10.6 | 8.0 | 0.143 | 6.3 | 0.000 | 43.4 |
| LogNormal | 25,000 | busy 0 ms | guidedNC | 14.1 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 2 ms | guided | 7.5 | 3.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 2 ms | guidedJ | 7.3 | 3.0 | 0.000 | 0.2 | 0.000 | 76.2 |
| LogNormal | 4,096 | busy 2 ms | guidedNC | 7.7 | 3.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 2 ms | guided | 8.2 | 5.0 | 0.181 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 2 ms | guidedJ | 7.8 | 5.0 | 0.000 | 40.8 | 0.000 | 81.1 |
| LogNormal | 6,000 | busy 2 ms | guidedNC | 8.2 | 5.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 2 ms | guided | 7.9 | 6.0 | 0.122 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 2 ms | guidedJ | 7.6 | 7.0 | 0.000 | 4.8 | 0.000 | 84.2 |
| LogNormal | 10,000 | busy 2 ms | guidedNC | 8.2 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 2 ms | guided | 8.1 | 7.5 | 0.038 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 2 ms | guidedJ | 7.9 | 7.5 | 0.017 | 31.2 | 0.000 | 83.8 |
| LogNormal | 15,000 | busy 2 ms | guidedNC | 7.6 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 2 ms | guided | 7.8 | 7.5 | 0.068 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 2 ms | guidedJ | 7.7 | 8.0 | 0.051 | 4.5 | 0.000 | 91.2 |
| LogNormal | 25,000 | busy 2 ms | guidedNC | 8.2 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 20 ms | guided | 52.0 | 3.5 | 0.563 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | busy 20 ms | guidedJ | 8.6 | 4.0 | 0.000 | 73.7 | 0.000 | 80.5 |
| LogNormal | 4,096 | busy 20 ms | guidedNC | 9.8 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 20 ms | guided | 61.8 | 5.0 | 0.558 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | busy 20 ms | guidedJ | 10.0 | 5.0 | 0.000 | 73.1 | 0.000 | 85.9 |
| LogNormal | 6,000 | busy 20 ms | guidedNC | 9.6 | 5.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 20 ms | guided | 59.5 | 6.5 | 0.416 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | busy 20 ms | guidedJ | 8.5 | 7.5 | 0.074 | 74.3 | 0.010 | 86.5 |
| LogNormal | 10,000 | busy 20 ms | guidedNC | 11.7 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 20 ms | guided | 63.4 | 7.5 | 0.340 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | busy 20 ms | guidedJ | 8.6 | 8.0 | 0.084 | 75.0 | 0.000 | 86.2 |
| LogNormal | 15,000 | busy 20 ms | guidedNC | 9.3 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 20 ms | guided | 61.9 | 8.0 | 0.265 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | busy 20 ms | guidedJ | 9.0 | 8.0 | 0.087 | 75.0 | 0.000 | 106.7 |
| LogNormal | 25,000 | busy 20 ms | guidedNC | 12.8 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 2 ms | guided | 87.2 | 3.0 | 0.781 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 2 ms | guidedJ | 48.3 | 4.0 | 0.000 | 93.9 | 0.000 | 122.8 |
| LogNormal | 4,096 | sleep 2 ms | guidedNC | 51.9 | 3.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 2 ms | guided | 87.8 | 4.0 | 0.629 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 2 ms | guidedJ | 48.1 | 5.0 | 0.000 | 101.8 | 0.000 | 129.9 |
| LogNormal | 6,000 | sleep 2 ms | guidedNC | 51.5 | 5.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 2 ms | guided | 87.8 | 6.0 | 0.489 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 2 ms | guidedJ | 47.9 | 7.0 | 0.026 | 100.2 | 0.000 | 147.8 |
| LogNormal | 10,000 | sleep 2 ms | guidedNC | 51.8 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 2 ms | guided | 88.0 | 7.0 | 0.389 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 2 ms | guidedJ | 48.2 | 8.0 | 0.062 | 103.0 | 0.000 | 169.8 |
| LogNormal | 15,000 | sleep 2 ms | guidedNC | 51.5 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 2 ms | guided | 87.8 | 7.0 | 0.296 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 2 ms | guidedJ | 48.0 | 8.0 | 0.077 | 101.5 | 0.000 | 210.4 |
| LogNormal | 25,000 | sleep 2 ms | guidedNC | 51.8 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 20 ms | guided | 69.6 | 3.5 | 0.563 | 0.0 | 0.000 | 0.0 |
| LogNormal | 4,096 | sleep 20 ms | guidedJ | 48.3 | 4.5 | 0.000 | 91.9 | 0.000 | 116.5 |
| LogNormal | 4,096 | sleep 20 ms | guidedNC | 51.8 | 4.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 20 ms | guided | 83.6 | 5.0 | 0.560 | 0.0 | 0.000 | 0.0 |
| LogNormal | 6,000 | sleep 20 ms | guidedJ | 48.1 | 6.0 | 0.000 | 83.9 | 0.000 | 125.7 |
| LogNormal | 6,000 | sleep 20 ms | guidedNC | 52.1 | 6.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 20 ms | guided | 67.0 | 6.5 | 0.397 | 0.0 | 0.000 | 0.0 |
| LogNormal | 10,000 | sleep 20 ms | guidedJ | 49.0 | 7.5 | 0.038 | 102.4 | 0.000 | 144.9 |
| LogNormal | 10,000 | sleep 20 ms | guidedNC | 52.0 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 20 ms | guided | 66.8 | 7.5 | 0.308 | 0.0 | 0.000 | 0.0 |
| LogNormal | 15,000 | sleep 20 ms | guidedJ | 48.4 | 7.5 | 0.034 | 103.1 | 0.000 | 163.4 |
| LogNormal | 15,000 | sleep 20 ms | guidedNC | 52.3 | 7.5 | 0.000 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 20 ms | guided | 76.2 | 7.0 | 0.260 | 0.0 | 0.000 | 0.0 |
| LogNormal | 25,000 | sleep 20 ms | guidedJ | 49.7 | 8.0 | 0.082 | 102.2 | 0.000 | 216.1 |
| LogNormal | 25,000 | sleep 20 ms | guidedNC | 52.0 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 0 ms | guided | 11.2 | 7.5 | 0.219 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 0 ms | guidedJ | 12.0 | 8.0 | 0.125 | 7.0 | 0.000 | 13.4 |
| Poisson | 4,096 | busy 0 ms | guidedNC | 14.1 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 0 ms | guided | 8.8 | 4.0 | 0.267 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 0 ms | guidedJ | 12.1 | 8.0 | 0.139 | 7.2 | 0.000 | 33.4 |
| Poisson | 6,000 | busy 0 ms | guidedNC | 14.1 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 0 ms | guided | 10.6 | 6.5 | 0.189 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 0 ms | guidedJ | 10.3 | 8.0 | 0.131 | 8.3 | 0.000 | 43.8 |
| Poisson | 10,000 | busy 0 ms | guidedNC | 14.1 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 0 ms | guided | 7.3 | 4.0 | 0.263 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 0 ms | guidedJ | 10.6 | 8.0 | 0.129 | 9.2 | 0.000 | 64.7 |
| Poisson | 15,000 | busy 0 ms | guidedNC | 14.4 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 0 ms | guided | 9.8 | 4.0 | 0.261 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 0 ms | guidedJ | 8.1 | 8.0 | 0.114 | 27.1 | 0.000 | 165.7 |
| Poisson | 25,000 | busy 0 ms | guidedNC | 13.2 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 2 ms | guided | 7.7 | 6.0 | 0.031 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 2 ms | guidedJ | 7.7 | 7.0 | 0.031 | 36.0 | 0.000 | 80.4 |
| Poisson | 4,096 | busy 2 ms | guidedNC | 7.8 | 6.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 2 ms | guided | 7.3 | 8.0 | 0.043 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 2 ms | guidedJ | 8.2 | 8.0 | 0.064 | 61.3 | 0.000 | 82.6 |
| Poisson | 6,000 | busy 2 ms | guidedNC | 7.7 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 2 ms | guided | 9.8 | 8.0 | 0.128 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 2 ms | guidedJ | 7.3 | 8.0 | 0.077 | 4.5 | 0.000 | 81.8 |
| Poisson | 10,000 | busy 2 ms | guidedNC | 8.2 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 2 ms | guided | 7.3 | 8.0 | 0.090 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 2 ms | guidedJ | 7.1 | 8.0 | 0.083 | 0.1 | 0.000 | 77.2 |
| Poisson | 15,000 | busy 2 ms | guidedNC | 7.1 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 2 ms | guided | 8.5 | 6.5 | 0.136 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 2 ms | guidedJ | 7.4 | 8.0 | 0.100 | 15.7 | 0.000 | 132.8 |
| Poisson | 25,000 | busy 2 ms | guidedNC | 8.9 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 20 ms | guided | 62.9 | 6.0 | 0.438 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | busy 20 ms | guidedJ | 8.7 | 7.0 | 0.062 | 73.2 | 0.000 | 87.0 |
| Poisson | 4,096 | busy 20 ms | guidedNC | 9.1 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 20 ms | guided | 62.0 | 7.0 | 0.331 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | busy 20 ms | guidedJ | 10.3 | 8.0 | 0.085 | 72.4 | 0.000 | 88.5 |
| Poisson | 6,000 | busy 20 ms | guidedNC | 10.4 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 20 ms | guided | 60.7 | 8.0 | 0.250 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | busy 20 ms | guidedJ | 8.8 | 8.0 | 0.110 | 72.2 | 0.000 | 104.1 |
| Poisson | 10,000 | busy 20 ms | guidedNC | 9.2 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 20 ms | guided | 61.4 | 8.0 | 0.207 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | busy 20 ms | guidedJ | 9.3 | 8.0 | 0.102 | 76.8 | 0.000 | 132.9 |
| Poisson | 15,000 | busy 20 ms | guidedNC | 9.4 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 20 ms | guided | 58.6 | 8.0 | 0.178 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | busy 20 ms | guidedJ | 8.7 | 8.0 | 0.117 | 71.8 | 0.000 | 116.5 |
| Poisson | 25,000 | busy 20 ms | guidedNC | 10.4 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 2 ms | guided | 90.5 | 6.0 | 0.438 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 2 ms | guidedJ | 48.3 | 7.0 | 0.062 | 96.2 | 0.000 | 140.1 |
| Poisson | 4,096 | sleep 2 ms | guidedNC | 52.0 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 2 ms | guided | 75.3 | 7.0 | 0.331 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 2 ms | guidedJ | 48.3 | 8.0 | 0.064 | 98.7 | 0.000 | 164.4 |
| Poisson | 6,000 | sleep 2 ms | guidedNC | 52.1 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 2 ms | guided | 89.2 | 7.5 | 0.253 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 2 ms | guidedJ | 48.2 | 8.0 | 0.090 | 100.2 | 0.000 | 190.6 |
| Poisson | 10,000 | sleep 2 ms | guidedNC | 51.8 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 2 ms | guided | 88.2 | 7.5 | 0.215 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 2 ms | guidedJ | 48.2 | 8.0 | 0.099 | 109.5 | 0.000 | 299.9 |
| Poisson | 15,000 | sleep 2 ms | guidedNC | 51.6 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 2 ms | guided | 75.6 | 7.5 | 0.180 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 2 ms | guidedJ | 48.7 | 8.0 | 0.116 | 106.2 | 0.000 | 435.1 |
| Poisson | 25,000 | sleep 2 ms | guidedNC | 51.9 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 20 ms | guided | 81.0 | 6.5 | 0.375 | 0.0 | 0.000 | 0.0 |
| Poisson | 4,096 | sleep 20 ms | guidedJ | 49.1 | 7.0 | 0.062 | 102.5 | 0.000 | 142.9 |
| Poisson | 4,096 | sleep 20 ms | guidedNC | 52.9 | 7.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 20 ms | guided | 73.8 | 7.5 | 0.277 | 0.0 | 0.000 | 0.0 |
| Poisson | 6,000 | sleep 20 ms | guidedJ | 48.6 | 7.5 | 0.043 | 93.4 | 0.000 | 169.7 |
| Poisson | 6,000 | sleep 20 ms | guidedNC | 52.4 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 20 ms | guided | 78.4 | 8.0 | 0.233 | 0.0 | 0.000 | 0.0 |
| Poisson | 10,000 | sleep 20 ms | guidedJ | 48.8 | 7.5 | 0.048 | 101.2 | 0.000 | 233.2 |
| Poisson | 10,000 | sleep 20 ms | guidedNC | 52.4 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 20 ms | guided | 75.8 | 8.0 | 0.203 | 0.0 | 0.000 | 0.0 |
| Poisson | 15,000 | sleep 20 ms | guidedJ | 49.0 | 8.0 | 0.100 | 108.0 | 0.000 | 299.5 |
| Poisson | 15,000 | sleep 20 ms | guidedNC | 52.2 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 20 ms | guided | 60.7 | 8.0 | 0.165 | 0.0 | 0.000 | 0.0 |
| Poisson | 25,000 | sleep 20 ms | guidedJ | 48.8 | 8.0 | 0.119 | 99.0 | 0.000 | 433.6 |
| Poisson | 25,000 | sleep 20 ms | guidedNC | 53.7 | 8.0 | 0.000 | 0.0 | 0.000 | 0.0 |

## 7. vec per process (the bimodality guard): ns/element by round, max ÷ min

| Row | Size | State | Rounds | max ÷ min |
|---|---|---|---|---|
| GammaCDF | 15,000 | sleep 2 ms | 420.94, 459.48 | 1.09 |
| GammaCDF | 20,000 | sleep 2 ms | 409.34, 409.47 | 1.00 |
| GammaCDF | 15,000 | sleep 20 ms | 512.26, 513.73 | 1.00 |
| GammaCDF | 20,000 | sleep 20 ms | 483.72, 482.07 | 1.00 |
| LogNormal | 4,096 | busy 0 ms | 5.88, 5.94 | 1.01 |
| LogNormal | 6,000 | busy 0 ms | 6.02, 6.06 | 1.01 |
| LogNormal | 10,000 | busy 0 ms | 6.01, 6.04 | 1.01 |
| LogNormal | 15,000 | busy 0 ms | 6.05, 6.23 | 1.03 |
| LogNormal | 25,000 | busy 0 ms | 6.22, 6.28 | 1.01 |
| LogNormal | 4,096 | busy 2 ms | 8.31, 8.30 | 1.00 |
| LogNormal | 6,000 | busy 2 ms | 7.93, 7.92 | 1.00 |
| LogNormal | 10,000 | busy 2 ms | 7.09, 7.36 | 1.04 |
| LogNormal | 15,000 | busy 2 ms | 6.76, 6.81 | 1.01 |
| LogNormal | 25,000 | busy 2 ms | 6.62, 6.68 | 1.01 |
| LogNormal | 4,096 | busy 20 ms | 8.43, 8.60 | 1.02 |
| LogNormal | 6,000 | busy 20 ms | 7.92, 7.96 | 1.01 |
| LogNormal | 10,000 | busy 20 ms | 7.33, 7.27 | 1.01 |
| LogNormal | 15,000 | busy 20 ms | 6.91, 6.92 | 1.00 |
| LogNormal | 25,000 | busy 20 ms | 6.67, 6.98 | 1.05 |
| LogNormal | 4,096 | sleep 2 ms | 22.02, 21.96 | 1.00 |
| LogNormal | 6,000 | sleep 2 ms | 23.00, 23.00 | 1.00 |
| LogNormal | 10,000 | sleep 2 ms | 21.43, 21.47 | 1.00 |
| LogNormal | 15,000 | sleep 2 ms | 20.86, 20.94 | 1.00 |
| LogNormal | 25,000 | sleep 2 ms | 20.78, 20.90 | 1.01 |
| LogNormal | 4,096 | sleep 20 ms | 22.04, 21.97 | 1.00 |
| LogNormal | 6,000 | sleep 20 ms | 22.98, 22.89 | 1.00 |
| LogNormal | 10,000 | sleep 20 ms | 21.41, 21.52 | 1.01 |
| LogNormal | 15,000 | sleep 20 ms | 20.88, 20.95 | 1.00 |
| LogNormal | 25,000 | sleep 20 ms | 20.86, 20.26 | 1.03 |
| Poisson | 4,096 | busy 0 ms | 21.83, 21.71 | 1.01 |
| Poisson | 6,000 | busy 0 ms | 21.67, 21.67 | 1.00 |
| Poisson | 10,000 | busy 0 ms | 21.65, 21.65 | 1.00 |
| Poisson | 15,000 | busy 0 ms | 21.78, 21.65 | 1.01 |
| Poisson | 25,000 | busy 0 ms | 21.65, 21.66 | 1.00 |
| Poisson | 4,096 | busy 2 ms | 21.74, 21.73 | 1.00 |
| Poisson | 6,000 | busy 2 ms | 21.68, 21.68 | 1.00 |
| Poisson | 10,000 | busy 2 ms | 21.66, 22.82 | 1.05 |
| Poisson | 15,000 | busy 2 ms | 21.66, 21.66 | 1.00 |
| Poisson | 25,000 | busy 2 ms | 21.66, 21.66 | 1.00 |
| Poisson | 4,096 | busy 20 ms | 21.75, 21.77 | 1.00 |
| Poisson | 6,000 | busy 20 ms | 21.90, 21.73 | 1.01 |
| Poisson | 10,000 | busy 20 ms | 22.18, 22.85 | 1.03 |
| Poisson | 15,000 | busy 20 ms | 21.67, 21.78 | 1.01 |
| Poisson | 25,000 | busy 20 ms | 21.71, 21.80 | 1.00 |
| Poisson | 4,096 | sleep 2 ms | 65.35, 65.30 | 1.00 |
| Poisson | 6,000 | sleep 2 ms | 64.78, 64.74 | 1.00 |
| Poisson | 10,000 | sleep 2 ms | 64.32, 64.24 | 1.00 |
| Poisson | 15,000 | sleep 2 ms | 60.44, 60.47 | 1.00 |
| Poisson | 25,000 | sleep 2 ms | 54.61, 54.61 | 1.00 |
| Poisson | 4,096 | sleep 20 ms | 65.41, 65.27 | 1.00 |
| Poisson | 6,000 | sleep 20 ms | 64.84, 64.78 | 1.00 |
| Poisson | 10,000 | sleep 20 ms | 64.40, 64.20 | 1.00 |
| Poisson | 15,000 | sleep 20 ms | 60.47, 60.45 | 1.00 |
| Poisson | 25,000 | sleep 20 ms | 54.28, 54.22 | 1.00 |

Cells with vec max ÷ min above 1.3: 0
