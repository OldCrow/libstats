# E2 stage 2 follow-up: K, 2026-12-07 (e2_followup_analyze.py on this directory)

## 0. Correctness

- Timed rows read: 2396; BitIdentical=0: 0; sleeping gaps over 1.5x: 439
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 15000, 'sleep', 2000), 'vec', '3175.9')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 15000, 'sleep', 2000), 'guided', '3185.8')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 15000, 'sleep', 2000), 'guidedNC', '3192.5')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 15000, 'sleep', 2000), 'guidedJ', '3191.5')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 20000, 'sleep', 2000), 'vec', '3176.5')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 20000, 'sleep', 2000), 'guided', '3192.0')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 20000, 'sleep', 2000), 'guidedNC', '3191.5')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 20000, 'sleep', 2000), 'guidedJ', '3192.5')
  - gap over 1.5x: ('r1_gsleep_yield.csv', ('GammaCDF', 15000, 'sleep', 2000), 'vec', '3180.8')
  - gap over 1.5x: ('r1_gsleep_yield.csv', ('GammaCDF', 15000, 'sleep', 2000), 'guided', '3167.2')
  - gap over 1.5x: ('r1_gsleep_yield.csv', ('GammaCDF', 15000, 'sleep', 2000), 'guidedNC', '3186.1')
  - gap over 1.5x: ('r1_gsleep_yield.csv', ('GammaCDF', 15000, 'sleep', 2000), 'guidedJ', '3192.4')
  - gap over 1.5x: ('r1_gsleep_yield.csv', ('GammaCDF', 20000, 'sleep', 2000), 'vec', '3173.0')
  - gap over 1.5x: ('r1_gsleep_yield.csv', ('GammaCDF', 20000, 'sleep', 2000), 'guided', '3174.6')
  - gap over 1.5x: ('r1_gsleep_yield.csv', ('GammaCDF', 20000, 'sleep', 2000), 'guidedNC', '3193.2')
  - gap over 1.5x: ('r1_gsleep_yield.csv', ('GammaCDF', 20000, 'sleep', 2000), 'guidedJ', '3182.7')
  - gap over 1.5x: ('r1_sleep_ekey.csv', ('Poisson', 4096, 'sleep', 2000), 'vec', '3188.8')
  - gap over 1.5x: ('r1_sleep_ekey.csv', ('Poisson', 4096, 'sleep', 2000), 'guided', '3185.8')
  - gap over 1.5x: ('r1_sleep_ekey.csv', ('Poisson', 4096, 'sleep', 2000), 'guided/F25r', '3186.9')
  - gap over 1.5x: ('r1_sleep_ekey.csv', ('Poisson', 4096, 'sleep', 2000), 'guided/F25rE', '3187.7')

## 1. Wait part: time ÷ the cell's best, geomean over the state's cells (worst)

| Schedule | Wait | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms | Gamma busy 0 ms | Gamma sleep 2 ms | Gamma sleep 20 ms |
|---|---|---|---|---|---|---|---|---|---|
| `vec` | yield | 2.150 (3.36) | 1.340 (2.79) | 1.317 (2.69) | 1.724 (2.96) | 1.749 (2.92) | 5.000 (5.05) | 4.172 (4.40) | 4.240 (4.26) |
| `vec` | spin | 2.160 (3.41) | 1.341 (2.81) | 1.323 (2.70) | 1.815 (2.96) | 1.792 (2.92) | 5.115 (5.12) | 4.167 (4.39) | 4.214 (4.27) |
| `guided` | yield | 1.095 (1.42) | 1.223 (2.41) | 1.221 (2.37) | 1.167 (1.60) | 1.119 (1.60) | 1.433 (1.48) | 1.060 (1.12) | 1.013 (1.02) |
| `guided` | spin | 1.127 (1.41) | 1.214 (2.39) | 1.231 (2.36) | 1.176 (1.63) | 1.139 (1.47) | 1.479 (1.48) | 1.123 (1.23) | 1.006 (1.01) |
| `guided/F25r` | yield | 1.061 (1.20) | 1.134 (1.49) | 1.144 (1.65) | 1.112 (1.31) | 1.105 (1.29) | — | — | — |
| `guided/F25r` | spin | 1.127 (1.47) | 1.093 (1.41) | 1.090 (1.37) | 1.115 (1.23) | 1.110 (1.29) | — | — | — |
| `guidedJ` | yield | 1.108 (1.57) | 1.222 (2.44) | 1.237 (2.38) | 1.179 (1.56) | 1.158 (1.57) | 1.000 (1.00) | 1.018 (1.04) | 1.003 (1.00) |
| `guidedJ` | spin | 1.126 (1.46) | 1.235 (2.51) | 1.260 (2.54) | 1.198 (1.72) | 1.169 (1.79) | 1.315 (1.49) | 1.144 (1.25) | 1.002 (1.00) |
| `guidedJ/F25r` | yield | 1.114 (1.25) | 1.241 (2.34) | 1.236 (2.23) | 1.131 (1.41) | 1.144 (1.35) | — | — | — |
| `guidedJ/F25r` | spin | 1.098 (1.26) | 1.119 (1.50) | 1.146 (1.54) | 1.162 (1.35) | 1.154 (1.39) | — | — | — |
| `guidedJ/F50r` | yield | 1.214 (1.43) | 1.128 (1.51) | 1.142 (1.53) | 1.167 (1.47) | 1.146 (1.49) | — | — | — |
| `guidedJ/F50r` | spin | 1.244 (1.50) | 1.088 (1.26) | 1.134 (1.34) | 1.181 (1.46) | 1.166 (1.48) | — | — | — |
| `guidedNC` | yield | — | — | — | — | — | 1.013 (1.03) | 1.119 (1.23) | 1.005 (1.01) |
| `guidedNC` | spin | — | — | — | — | — | 1.005 (1.01) | 1.136 (1.24) | 1.000 (1.00) |

## 2. spin ÷ yield per schedule and state: geomean [min–max]

| Schedule | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms | Gamma busy 0 ms | Gamma sleep 2 ms | Gamma sleep 20 ms |
|---|---|---|---|---|---|---|---|---|
| `vec` | 1.005 [0.98–1.03] | 1.001 [0.95–1.05] | 1.004 [0.95–1.06] | 1.053 [1.00–1.43] | 1.024 [0.99–1.30] | 1.023 [1.01–1.03] | 0.999 [1.00–1.00] | 0.994 [0.99–1.00] |
| `guided` | 1.030 [0.95–1.35] | 0.992 [0.98–1.01] | 1.008 [0.99–1.03] | 1.007 [0.96–1.04] | 1.018 [0.91–1.25] | 1.032 [1.00–1.06] | 1.059 [1.03–1.09] | 0.992 [0.99–0.99] |
| `guided/F25r` | 1.062 [0.91–1.41] | 0.964 [0.69–1.05] | 0.952 [0.63–1.04] | 1.003 [0.87–1.13] | 1.004 [0.92–1.07] | — | — | — |
| `guidedJ` | 1.016 [0.93–1.29] | 1.010 [0.98–1.04] | 1.019 [0.99–1.07] | 1.016 [0.74–1.12] | 1.010 [0.77–1.14] | 1.315 [1.16–1.49] | 1.124 [1.01–1.25] | 1.000 [1.00–1.00] |
| `guidedJ/F25r` | 0.986 [0.83–1.10] | 0.902 [0.44–1.05] | 0.927 [0.47–1.04] | 1.027 [0.91–1.23] | 1.009 [0.91–1.12] | — | — | — |
| `guidedJ/F50r` | 1.025 [0.98–1.08] | 0.965 [0.79–1.08] | 0.993 [0.82–1.11] | 1.012 [0.95–1.10] | 1.017 [0.89–1.09] | — | — | — |
| `guidedNC` | — | — | — | — | — | 0.993 [0.98–1.00] | 1.015 [1.00–1.03] | 0.996 [0.99–1.00] |

## 3. The tail: largest P90 ÷ median over the state's cells and rounds

| Schedule | Wait | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms | Gamma busy 0 ms | Gamma sleep 2 ms | Gamma sleep 20 ms |
|---|---|---|---|---|---|---|---|---|---|
| `vec` | yield | 1.16 | 1.27 | 1.50 | 2.50 | 1.86 | 1.12 | 1.12 | 1.02 |
| `vec` | spin | 1.34 | 1.49 | 1.32 | 1.03 | 1.07 | 1.13 | 1.08 | 1.03 |
| `guided` | yield | 1.61 | 1.26 | 1.30 | 1.23 | 1.93 | 1.13 | 1.52 | 1.18 |
| `guided` | spin | 1.97 | 1.22 | 1.20 | 1.23 | 1.35 | 1.03 | 1.29 | 1.40 |
| `guided/F25r` | yield | 1.49 | 1.53 | 1.61 | 1.42 | 1.25 | — | — | — |
| `guided/F25r` | spin | 1.72 | 1.54 | 1.48 | 1.27 | 1.38 | — | — | — |
| `guidedJ` | yield | 1.38 | 1.23 | 1.22 | 1.24 | 1.25 | 1.17 | 1.65 | 1.15 |
| `guidedJ` | spin | 1.49 | 1.73 | 1.33 | 2.08 | 1.98 | 1.45 | 1.39 | 1.21 |
| `guidedJ/F25r` | yield | 1.31 | 1.34 | 1.50 | 1.70 | 1.22 | — | — | — |
| `guidedJ/F25r` | spin | 1.45 | 1.44 | 1.78 | 1.39 | 1.24 | — | — | — |
| `guidedJ/F50r` | yield | 1.34 | 1.32 | 1.30 | 1.15 | 1.26 | — | — | — |
| `guidedJ/F50r` | spin | 1.62 | 1.41 | 1.37 | 1.17 | 1.21 | — | — | — |
| `guidedNC` | yield | — | — | — | — | — | 1.29 | 1.09 | 1.22 |
| `guidedNC` | spin | — | — | — | — | — | 1.22 | 1.08 | 1.08 |

## 4. Wait part traces: mean over rounds and cells

| State | Rule | Wait | First worker µs | Join wait µs | Timeout frac | Wait p90 µs | Wait max µs | Caller share | Runners |
|---|---|---|---|---|---|---|---|---|---|
| busy 0 ms | `guided` | yield | 9.5 | 0.0 | 0.000 | 0.0 | 0.0 | 0.237 | 5.8 |
| busy 0 ms | `guided` | spin | 9.5 | 0.0 | 0.000 | 0.0 | 0.0 | 0.241 | 5.8 |
| busy 0 ms | `guidedJ` | yield | 9.8 | 11.1 | 0.000 | 54.5 | 310.6 | 0.139 | 7.2 |
| busy 0 ms | `guidedJ` | spin | 9.1 | 2.8 | 0.006 | 10.6 | 375.4 | 0.229 | 5.7 |
| busy 0 ms | `guidedJ/F25r` | yield | 9.5 | 10.0 | 0.000 | 39.7 | 452.7 | 0.275 | 5.1 |
| busy 0 ms | `guidedJ/F25r` | spin | 9.1 | 3.7 | 0.006 | 10.4 | 313.3 | 0.352 | 4.1 |
| busy 2 ms | `guided` | yield | 8.8 | 0.0 | 0.000 | 0.0 | 0.0 | 0.077 | 6.3 |
| busy 2 ms | `guided` | spin | 13.5 | 0.0 | 0.000 | 0.0 | 0.0 | 0.128 | 6.5 |
| busy 2 ms | `guidedJ` | yield | 7.6 | 29.3 | 0.000 | 93.2 | 319.6 | 0.039 | 7.0 |
| busy 2 ms | `guidedJ` | spin | 11.8 | 3.4 | 0.232 | 51.9 | 335.3 | 0.098 | 6.5 |
| busy 2 ms | `guidedJ/F25r` | yield | 7.5 | 40.3 | 0.000 | 71.8 | 351.4 | 0.172 | 5.0 |
| busy 2 ms | `guidedJ/F25r` | spin | 12.5 | 4.9 | 0.186 | 43.4 | 239.7 | 0.258 | 4.8 |
| busy 20 ms | `guided` | yield | 61.5 | 0.0 | 0.000 | 0.0 | 0.0 | 0.368 | 6.8 |
| busy 20 ms | `guided` | spin | 62.1 | 0.0 | 0.000 | 0.0 | 0.0 | 0.370 | 6.8 |
| busy 20 ms | `guidedJ` | yield | 9.4 | 73.3 | 0.000 | 98.9 | 218.7 | 0.073 | 7.2 |
| busy 20 ms | `guidedJ` | spin | 61.1 | 54.0 | 0.629 | 58.0 | 176.0 | 0.236 | 7.2 |
| busy 20 ms | `guidedJ/F25r` | yield | 9.8 | 64.9 | 0.000 | 80.1 | 207.8 | 0.212 | 5.2 |
| busy 20 ms | `guidedJ/F25r` | spin | 53.3 | 45.8 | 0.499 | 51.7 | 144.8 | 0.343 | 5.1 |
| sleep 2 ms | `guided` | yield | 83.2 | 0.0 | 0.000 | 0.0 | 0.0 | 0.400 | 6.1 |
| sleep 2 ms | `guided` | spin | 85.5 | 0.0 | 0.000 | 0.0 | 0.0 | 0.400 | 6.2 |
| sleep 2 ms | `guidedJ` | yield | 46.3 | 98.3 | 0.000 | 197.9 | 532.3 | 0.056 | 7.0 |
| sleep 2 ms | `guidedJ` | spin | 82.7 | 46.7 | 0.653 | 50.4 | 75.2 | 0.251 | 6.7 |
| sleep 2 ms | `guidedJ/F25r` | yield | 44.4 | 85.6 | 0.001 | 167.4 | 633.9 | 0.193 | 5.2 |
| sleep 2 ms | `guidedJ/F25r` | spin | 76.6 | 42.4 | 0.627 | 45.4 | 80.4 | 0.358 | 4.8 |
| sleep 20 ms | `guided` | yield | 76.8 | 0.0 | 0.000 | 0.0 | 0.0 | 0.358 | 6.6 |
| sleep 20 ms | `guided` | spin | 72.3 | 0.0 | 0.000 | 0.0 | 0.0 | 0.352 | 6.6 |
| sleep 20 ms | `guidedJ` | yield | 47.7 | 99.6 | 0.000 | 189.6 | 473.5 | 0.059 | 7.0 |
| sleep 20 ms | `guidedJ` | spin | 75.6 | 39.1 | 0.456 | 49.6 | 84.5 | 0.231 | 7.2 |
| sleep 20 ms | `guidedJ/F25r` | yield | 43.1 | 83.0 | 0.000 | 157.0 | 502.2 | 0.196 | 5.0 |
| sleep 20 ms | `guidedJ/F25r` | spin | 70.3 | 39.7 | 0.461 | 45.4 | 80.6 | 0.349 | 5.0 |
| Gamma busy 0 ms | `guided` | yield | 40.7 | 0.0 | 0.000 | 0.0 | 0.0 | 0.217 | 4.8 |
| Gamma busy 0 ms | `guided` | spin | 40.1 | 0.0 | 0.000 | 0.0 | 0.0 | 0.244 | 4.0 |
| Gamma busy 0 ms | `guidedJ` | yield | 9.1 | 276.2 | 0.000 | 1178.5 | 1758.5 | 0.092 | 7.8 |
| Gamma busy 0 ms | `guidedJ` | spin | 39.6 | 34.9 | 0.244 | 53.2 | 1287.4 | 0.214 | 5.0 |
| Gamma busy 0 ms | `guidedNC` | yield | 8.8 | 0.0 | 0.000 | 0.0 | 0.0 | 0.000 | 8.0 |
| Gamma busy 0 ms | `guidedNC` | spin | 10.8 | 0.0 | 0.000 | 0.0 | 0.0 | 0.000 | 7.8 |
| Gamma sleep 2 ms | `guided` | yield | 83.5 | 0.0 | 0.000 | 0.0 | 0.0 | 0.138 | 8.0 |
| Gamma sleep 2 ms | `guided` | spin | 90.8 | 0.0 | 0.000 | 0.0 | 0.0 | 0.137 | 8.0 |
| Gamma sleep 2 ms | `guidedJ` | yield | 48.8 | 102.5 | 0.000 | 1152.6 | 2817.1 | 0.125 | 8.0 |
| Gamma sleep 2 ms | `guidedJ` | spin | 76.8 | 45.3 | 0.555 | 50.4 | 231.9 | 0.132 | 8.0 |
| Gamma sleep 2 ms | `guidedNC` | yield | 48.2 | 0.0 | 0.000 | 0.0 | 0.0 | 0.000 | 8.0 |
| Gamma sleep 2 ms | `guidedNC` | spin | 52.1 | 0.0 | 0.000 | 0.0 | 0.0 | 0.000 | 8.0 |
| Gamma sleep 20 ms | `guided` | yield | 84.7 | 0.0 | 0.000 | 0.0 | 0.0 | 0.137 | 8.0 |
| Gamma sleep 20 ms | `guided` | spin | 79.1 | 0.0 | 0.000 | 0.0 | 0.0 | 0.137 | 8.0 |
| Gamma sleep 20 ms | `guidedJ` | yield | 48.5 | 105.0 | 0.007 | 1462.4 | 2364.7 | 0.120 | 8.0 |
| Gamma sleep 20 ms | `guidedJ` | spin | 89.0 | 50.2 | 0.615 | 50.4 | 61.7 | 0.135 | 7.8 |
| Gamma sleep 20 ms | `guidedNC` | yield | 50.0 | 0.0 | 0.000 | 0.0 | 0.0 | 0.000 | 8.0 |
| Gamma sleep 20 ms | `guidedNC` | spin | 51.1 | 0.0 | 0.000 | 0.0 | 0.0 | 0.000 | 8.0 |

## 5. E-key part: time ÷ the cell's best (worst); E schedules ÷ twin, ÷ floor 0, EKeyFrac

| Schedule | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|---|
| `vec` | 2.051 (3.26) | 1.372 (2.71) | 1.347 (2.61) | 1.969 (4.21) | 1.818 (3.16) |
| `guided` | 1.038 (1.17) | 1.229 (2.18) | 1.235 (2.30) | 1.136 (1.45) | 1.087 (1.31) |
| `guided/F25r` | 1.053 (1.19) | 1.115 (1.40) | 1.103 (1.30) | 1.069 (1.24) | 1.040 (1.21) |
| `guided/F25rE` | 1.060 (1.22); ÷twin 1.007 [0.99–1.03]; ÷F0 1.022; key 0.00 | 1.105 (1.36); ÷twin 0.991 [0.97–1.04]; ÷F0 0.899; key 0.00 | 1.104 (1.32); ÷twin 1.001 [0.95–1.03]; ÷F0 0.894; key 0.00 | 1.075 (1.21); ÷twin 1.005 [0.94–1.07]; ÷F0 0.947; key 0.00 | 1.052 (1.12); ÷twin 1.012 [0.83–1.09]; ÷F0 0.968; key 0.00 |
| `guided/F50r` | 1.152 (1.45) | 1.063 (1.20) | 1.068 (1.18) | 1.130 (1.35) | 1.109 (1.26) |
| `guided/F50rE` | 1.150 (1.43); ÷twin 0.998 [0.96–1.04]; ÷F0 1.108; key 0.00 | 1.041 (1.20); ÷twin 0.979 [0.88–1.02]; ÷F0 0.847; key 0.00 | 1.041 (1.16); ÷twin 0.975 [0.88–1.02]; ÷F0 0.843; key 0.00 | 1.100 (1.36); ÷twin 0.973 [0.86–1.11]; ÷F0 0.969; key 0.00 | 1.120 (1.26); ÷twin 1.010 [0.98–1.07]; ÷F0 1.031; key 0.00 |
| `guidedJ` | 1.074 (1.30) | 1.243 (2.47) | 1.255 (2.45) | 1.113 (1.48) | 1.140 (1.64) |
| `guidedJ/F25r` | 1.072 (1.26) | 1.173 (1.90) | 1.181 (1.94) | 1.110 (1.23) | 1.114 (1.16) |
| `guidedJ/F25rE` | 1.071 (1.27); ÷twin 0.999 [0.93–1.05]; ÷F0 0.998; key 0.00 | 1.158 (1.98); ÷twin 0.988 [0.90–1.04]; ÷F0 0.932; key 0.00 | 1.160 (1.86); ÷twin 0.982 [0.96–1.01]; ÷F0 0.924; key 0.00 | 1.081 (1.15); ÷twin 0.974 [0.81–1.05]; ÷F0 0.971; key 0.00 | 1.110 (1.21); ÷twin 0.996 [0.94–1.05]; ÷F0 0.974; key 0.00 |
| `guidedJ/F50r` | 1.164 (1.42) | 1.143 (1.43) | 1.161 (1.48) | 1.177 (1.39) | 1.147 (1.36) |
| `guidedJ/F50rE` | 1.172 (1.42); ÷twin 1.007 [0.99–1.02]; ÷F0 1.092; key 0.00 | 1.154 (1.44); ÷twin 1.009 [0.99–1.13]; ÷F0 0.928; key 0.00 | 1.158 (1.48); ÷twin 0.998 [0.97–1.02]; ÷F0 0.923; key 0.00 | 1.183 (1.47); ÷twin 1.005 [0.87–1.10]; ÷F0 1.064; key 0.00 | 1.147 (1.30); ÷twin 1.000 [0.96–1.06]; ÷F0 1.007; key 0.00 |
