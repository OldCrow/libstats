# E2 stage 2 follow-up: e2followup-2026-12-07T01-09-10Z_sha-383fe2c

## 0. Correctness

- Timed rows read: 2396; BitIdentical=0: 0; sleeping gaps over 1.5x: 803
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 15000, 'sleep', 2000), 'vec', '3009.3')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 15000, 'sleep', 2000), 'guided', '3019.2')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 15000, 'sleep', 2000), 'guidedNC', '3018.2')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 15000, 'sleep', 2000), 'guidedJ', '3015.8')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 15000, 'sleep', 20000), 'vec', '30024.3')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 15000, 'sleep', 20000), 'guided', '30030.4')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 15000, 'sleep', 20000), 'guidedNC', '30028.0')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 15000, 'sleep', 20000), 'guidedJ', '30027.0')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 20000, 'sleep', 2000), 'vec', '3009.0')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 20000, 'sleep', 2000), 'guided', '3016.3')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 20000, 'sleep', 2000), 'guidedNC', '3016.6')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 20000, 'sleep', 2000), 'guidedJ', '3016.5')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 20000, 'sleep', 20000), 'vec', '30018.1')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 20000, 'sleep', 20000), 'guided', '30022.8')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 20000, 'sleep', 20000), 'guidedNC', '30022.0')
  - gap over 1.5x: ('r1_gsleep_spin.csv', ('GammaCDF', 20000, 'sleep', 20000), 'guidedJ', '30021.3')
  - gap over 1.5x: ('r1_gsleep_yield.csv', ('GammaCDF', 15000, 'sleep', 2000), 'vec', '3009.2')
  - gap over 1.5x: ('r1_gsleep_yield.csv', ('GammaCDF', 15000, 'sleep', 2000), 'guided', '3019.2')
  - gap over 1.5x: ('r1_gsleep_yield.csv', ('GammaCDF', 15000, 'sleep', 2000), 'guidedNC', '3015.9')
  - gap over 1.5x: ('r1_gsleep_yield.csv', ('GammaCDF', 15000, 'sleep', 2000), 'guidedJ', '3016.6')

## 1. Wait part: time ÷ the cell's best, geomean over the state's cells (worst)

| Schedule | Wait | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms | Gamma busy 0 ms | Gamma sleep 2 ms | Gamma sleep 20 ms |
|---|---|---|---|---|---|---|---|---|---|
| `vec` | yield | 1.612 (2.56) | 1.241 (2.27) | 1.195 (2.09) | 2.657 (3.61) | 2.453 (4.18) | 4.786 (4.84) | 2.833 (2.87) | 1.964 (2.22) |
| `vec` | spin | 1.609 (2.57) | 1.238 (2.23) | 1.193 (2.03) | 2.656 (3.65) | 2.530 (4.19) | 4.699 (4.73) | 2.888 (2.95) | 1.962 (2.00) |
| `guided` | yield | 1.218 (1.46) | 1.386 (2.30) | 1.528 (2.22) | 1.032 (1.15) | 1.044 (1.30) | 1.003 (1.01) | 1.093 (1.16) | 1.016 (1.03) |
| `guided` | spin | 1.207 (1.45) | 1.394 (2.39) | 1.526 (2.24) | 1.073 (1.47) | 1.077 (1.32) | 1.004 (1.01) | 1.088 (1.18) | 1.047 (1.05) |
| `guided/F25r` | yield | 1.073 (1.26) | 1.119 (1.66) | 1.180 (1.65) | 1.242 (2.07) | 1.168 (1.40) | — | — | — |
| `guided/F25r` | spin | 1.070 (1.28) | 1.115 (1.72) | 1.182 (1.54) | 1.244 (2.07) | 1.237 (1.72) | — | — | — |
| `guidedJ` | yield | 1.181 (1.43) | 1.309 (2.11) | 1.582 (2.27) | 1.066 (1.49) | 1.050 (1.20) | 1.003 (1.01) | 1.033 (1.07) | 1.091 (1.17) |
| `guidedJ` | spin | 1.213 (1.45) | 1.473 (2.98) | 1.906 (4.86) | 1.071 (1.48) | 1.075 (1.29) | 1.008 (1.01) | 1.050 (1.06) | 1.049 (1.08) |
| `guidedJ/F25r` | yield | 1.135 (1.67) | 1.056 (1.19) | 1.174 (1.42) | 1.321 (2.15) | 1.243 (1.74) | — | — | — |
| `guidedJ/F25r` | spin | 1.178 (2.49) | 1.148 (1.44) | 1.303 (1.78) | 1.301 (2.31) | 1.272 (1.73) | — | — | — |
| `guidedJ/F50r` | yield | 1.147 (1.48) | 1.023 (1.08) | 1.023 (1.22) | 1.698 (3.61) | 1.557 (2.30) | — | — | — |
| `guidedJ/F50r` | spin | 1.188 (1.48) | 1.108 (1.29) | 1.119 (1.32) | 1.741 (3.61) | 1.643 (2.30) | — | — | — |
| `guidedNC` | yield | — | — | — | — | — | 1.001 (1.00) | 1.098 (1.13) | 1.003 (1.01) |
| `guidedNC` | spin | — | — | — | — | — | 1.005 (1.01) | 1.139 (1.18) | 1.039 (1.05) |

## 2. spin ÷ yield per schedule and state: geomean [min–max]

| Schedule | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms | Gamma busy 0 ms | Gamma sleep 2 ms | Gamma sleep 20 ms |
|---|---|---|---|---|---|---|---|---|
| `vec` | 0.999 [0.99–1.01] | 0.998 [0.98–1.00] | 0.998 [0.97–1.01] | 1.000 [0.74–1.36] | 1.031 [1.00–1.34] | 0.982 [0.97–1.00] | 1.020 [1.01–1.03] | 0.999 [0.90–1.11] |
| `guided` | 0.991 [0.95–1.01] | 1.005 [0.99–1.04] | 0.998 [0.90–1.14] | 1.040 [1.00–1.47] | 1.032 [0.97–1.23] | 1.001 [1.00–1.00] | 0.995 [0.97–1.02] | 1.030 [1.01–1.05] |
| `guided/F25r` | 0.997 [0.97–1.02] | 0.996 [0.88–1.07] | 1.002 [0.93–1.08] | 1.002 [0.71–1.32] | 1.059 [0.92–1.28] | — | — | — |
| `guidedJ` | 1.027 [0.98–1.05] | 1.125 [1.02–1.41] | 1.204 [0.99–2.15] | 1.005 [0.92–1.17] | 1.024 [0.92–1.29] | 1.005 [1.00–1.01] | 1.016 [0.98–1.06] | 0.961 [0.92–1.00] |
| `guidedJ/F25r` | 1.038 [0.90–1.49] | 1.087 [1.00–1.33] | 1.109 [0.90–1.36] | 0.985 [0.91–1.08] | 1.024 [0.94–1.22] | — | — | — |
| `guidedJ/F50r` | 1.036 [0.96–1.31] | 1.084 [0.99–1.26] | 1.094 [1.00–1.21] | 1.026 [0.98–1.30] | 1.055 [0.98–1.32] | — | — | — |
| `guidedNC` | — | — | — | — | — | 1.004 [1.00–1.01] | 1.037 [1.03–1.04] | 1.036 [1.02–1.05] |

## 3. The tail: largest P90 ÷ median over the state's cells and rounds

| Schedule | Wait | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms | Gamma busy 0 ms | Gamma sleep 2 ms | Gamma sleep 20 ms |
|---|---|---|---|---|---|---|---|---|---|
| `vec` | yield | 1.04 | 1.04 | 1.06 | 1.05 | 1.19 | 1.04 | 1.08 | 1.54 |
| `vec` | spin | 1.04 | 1.04 | 1.11 | 2.11 | 1.16 | 1.01 | 1.05 | 1.60 |
| `guided` | yield | 1.99 | 1.45 | 1.83 | 2.32 | 1.50 | 1.08 | 1.75 | 1.72 |
| `guided` | spin | 1.98 | 1.46 | 1.89 | 1.28 | 1.40 | 1.13 | 1.79 | 1.65 |
| `guided/F25r` | yield | 1.68 | 1.46 | 1.52 | 1.96 | 1.71 | — | — | — |
| `guided/F25r` | spin | 1.68 | 1.47 | 1.51 | 2.38 | 1.42 | — | — | — |
| `guidedJ` | yield | 2.10 | 1.44 | 2.17 | 1.60 | 1.58 | 1.47 | 2.28 | 1.52 |
| `guidedJ` | spin | 2.27 | 1.78 | 1.54 | 1.33 | 1.42 | 1.40 | 1.94 | 1.42 |
| `guidedJ/F25r` | yield | 1.57 | 1.51 | 1.49 | 1.26 | 1.39 | — | — | — |
| `guidedJ/F25r` | spin | 2.31 | 1.53 | 1.47 | 1.37 | 1.46 | — | — | — |
| `guidedJ/F50r` | yield | 1.53 | 1.22 | 1.19 | 1.86 | 1.86 | — | — | — |
| `guidedJ/F50r` | spin | 2.22 | 1.27 | 1.31 | 1.14 | 1.33 | — | — | — |
| `guidedNC` | yield | — | — | — | — | — | 1.14 | 1.76 | 1.71 |
| `guidedNC` | spin | — | — | — | — | — | 1.21 | 1.72 | 1.40 |

## 4. Wait part traces: mean over rounds and cells

| State | Rule | Wait | First worker µs | Join wait µs | Timeout frac | Wait p90 µs | Wait max µs | Caller share | Runners |
|---|---|---|---|---|---|---|---|---|---|
| busy 0 ms | `guided` | yield | 4.6 | 0.0 | 0.000 | 0.0 | 0.0 | 0.294 | 5.2 |
| busy 0 ms | `guided` | spin | 4.6 | 0.0 | 0.000 | 0.0 | 0.0 | 0.301 | 5.1 |
| busy 0 ms | `guidedJ` | yield | 4.3 | 21.1 | 0.000 | 47.9 | 19404.4 | 0.018 | 5.3 |
| busy 0 ms | `guidedJ` | spin | 4.7 | 0.3 | 0.000 | 20.7 | 107.4 | 0.268 | 5.2 |
| busy 0 ms | `guidedJ/F25r` | yield | 3.4 | 21.1 | 0.000 | 39.4 | 199.0 | 0.317 | 3.4 |
| busy 0 ms | `guidedJ/F25r` | spin | 6.5 | 3.0 | 0.001 | 29.1 | 185.2 | 0.481 | 3.4 |
| busy 2 ms | `guided` | yield | 19.2 | 0.0 | 0.000 | 0.0 | 0.0 | 0.564 | 5.9 |
| busy 2 ms | `guided` | spin | 19.2 | 0.0 | 0.000 | 0.0 | 0.0 | 0.563 | 5.9 |
| busy 2 ms | `guidedJ` | yield | 9.7 | 39.1 | 0.000 | 46.9 | 165.9 | 0.035 | 6.3 |
| busy 2 ms | `guidedJ` | spin | 19.3 | 10.2 | 0.000 | 12.5 | 90.5 | 0.434 | 6.7 |
| busy 2 ms | `guidedJ/F25r` | yield | 7.3 | 27.5 | 0.000 | 32.0 | 477.7 | 0.301 | 3.4 |
| busy 2 ms | `guidedJ/F25r` | spin | 18.5 | 12.3 | 0.001 | 18.8 | 71.0 | 0.565 | 3.4 |
| busy 20 ms | `guided` | yield | 26.8 | 0.0 | 0.000 | 0.0 | 0.0 | 0.640 | 5.0 |
| busy 20 ms | `guided` | spin | 26.9 | 0.0 | 0.000 | 0.0 | 0.0 | 0.644 | 5.0 |
| busy 20 ms | `guidedJ` | yield | 8.2 | 40.0 | 0.000 | 51.9 | 100.1 | 0.053 | 5.2 |
| busy 20 ms | `guidedJ` | spin | 29.7 | 24.1 | 0.008 | 30.9 | 64.7 | 0.373 | 6.0 |
| busy 20 ms | `guidedJ/F25r` | yield | 6.6 | 30.8 | 0.000 | 35.5 | 95.1 | 0.314 | 3.4 |
| busy 20 ms | `guidedJ/F25r` | spin | 23.2 | 19.2 | 0.006 | 24.6 | 50.0 | 0.539 | 3.4 |
| sleep 2 ms | `guided` | yield | 25.3 | 0.0 | 0.000 | 0.0 | 0.0 | 0.278 | 4.0 |
| sleep 2 ms | `guided` | spin | 25.3 | 0.0 | 0.000 | 0.0 | 0.0 | 0.278 | 4.0 |
| sleep 2 ms | `guidedJ` | yield | 25.8 | 192.8 | 0.000 | 234.2 | 13646.2 | 0.000 | 4.0 |
| sleep 2 ms | `guidedJ` | spin | 25.4 | 2.4 | 0.008 | 8.7 | 108.8 | 0.262 | 4.0 |
| sleep 2 ms | `guidedJ/F25r` | yield | 17.6 | 103.7 | 0.000 | 171.6 | 9467.3 | 0.398 | 2.8 |
| sleep 2 ms | `guidedJ/F25r` | spin | 19.3 | 4.2 | 0.007 | 8.9 | 3307.4 | 0.464 | 2.8 |
| sleep 20 ms | `guided` | yield | 33.8 | 0.0 | 0.000 | 0.0 | 0.0 | 0.272 | 4.0 |
| sleep 20 ms | `guided` | spin | 34.4 | 0.0 | 0.000 | 0.0 | 0.0 | 0.266 | 4.0 |
| sleep 20 ms | `guidedJ` | yield | 35.5 | 158.6 | 0.000 | 253.9 | 1554.8 | 0.038 | 4.0 |
| sleep 20 ms | `guidedJ` | spin | 35.9 | 1.7 | 0.015 | 13.5 | 124.9 | 0.265 | 4.0 |
| sleep 20 ms | `guidedJ/F25r` | yield | 25.7 | 111.3 | 0.000 | 195.5 | 1697.8 | 0.396 | 2.8 |
| sleep 20 ms | `guidedJ/F25r` | spin | 27.0 | 4.3 | 0.023 | 15.9 | 274.5 | 0.465 | 2.8 |
| Gamma busy 0 ms | `guided` | yield | 12.6 | 0.0 | 0.000 | 0.0 | 0.0 | 0.180 | 8.0 |
| Gamma busy 0 ms | `guided` | spin | 13.4 | 0.0 | 0.000 | 0.0 | 0.0 | 0.180 | 8.0 |
| Gamma busy 0 ms | `guidedJ` | yield | 5.2 | 37.4 | 0.000 | 273.8 | 3784.8 | 0.175 | 8.0 |
| Gamma busy 0 ms | `guidedJ` | spin | 13.7 | 9.7 | 0.000 | 10.5 | 3244.2 | 0.180 | 8.0 |
| Gamma busy 0 ms | `guidedNC` | yield | 5.5 | 0.0 | 0.000 | 0.0 | 0.0 | 0.000 | 8.0 |
| Gamma busy 0 ms | `guidedNC` | spin | 5.7 | 0.0 | 0.000 | 0.0 | 0.0 | 0.000 | 8.0 |
| Gamma sleep 2 ms | `guided` | yield | 15.6 | 0.0 | 0.000 | 0.0 | 0.0 | 0.132 | 8.0 |
| Gamma sleep 2 ms | `guided` | spin | 15.9 | 0.0 | 0.000 | 0.0 | 0.0 | 0.148 | 8.0 |
| Gamma sleep 2 ms | `guidedJ` | yield | 14.1 | 34.5 | 0.000 | 2882.3 | 8776.0 | 0.135 | 8.0 |
| Gamma sleep 2 ms | `guidedJ` | spin | 15.3 | 4.2 | 0.002 | 10.3 | 50.0 | 0.153 | 8.0 |
| Gamma sleep 2 ms | `guidedNC` | yield | 18.7 | 0.0 | 0.000 | 0.0 | 0.0 | 0.000 | 8.0 |
| Gamma sleep 2 ms | `guidedNC` | spin | 18.9 | 0.0 | 0.000 | 0.0 | 0.0 | 0.000 | 8.0 |
| Gamma sleep 20 ms | `guided` | yield | 38.1 | 0.0 | 0.000 | 0.0 | 0.0 | 0.243 | 4.8 |
| Gamma sleep 20 ms | `guided` | spin | 38.2 | 0.0 | 0.000 | 0.0 | 0.0 | 0.233 | 6.0 |
| Gamma sleep 20 ms | `guidedJ` | yield | 37.0 | 2810.8 | 0.000 | 6935.9 | 9270.1 | 0.073 | 5.0 |
| Gamma sleep 20 ms | `guidedJ` | spin | 39.9 | 1.7 | 0.017 | 16.6 | 65.1 | 0.242 | 5.0 |
| Gamma sleep 20 ms | `guidedNC` | yield | 37.2 | 0.0 | 0.000 | 0.0 | 0.0 | 0.000 | 4.8 |
| Gamma sleep 20 ms | `guidedNC` | spin | 40.3 | 0.0 | 0.000 | 0.0 | 0.0 | 0.000 | 5.0 |

## 5. E-key part: time ÷ the cell's best (worst); E schedules ÷ twin, ÷ floor 0, EKeyFrac

| Schedule | busy 0 ms | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|---|
| `vec` | 1.609 (2.50) | 1.245 (2.18) | 1.214 (1.86) | 2.619 (3.64) | 2.407 (3.54) |
| `guided` | 1.208 (1.47) | 1.406 (2.42) | 1.538 (2.17) | 1.027 (1.12) | 1.019 (1.07) |
| `guided/F25r` | 1.067 (1.35) | 1.123 (1.68) | 1.195 (1.57) | 1.189 (1.80) | 1.186 (1.64) |
| `guided/F25rE` | 1.072 (1.33); ÷twin 1.005 [0.99–1.02]; ÷F0 0.887; key 0.00 | 1.130 (1.71); ÷twin 1.006 [1.00–1.05]; ÷F0 0.804; key 0.00 | 1.207 (1.57); ÷twin 1.010 [0.99–1.11]; ÷F0 0.785; key 0.00 | 1.027 (1.12); ÷twin 0.864 [0.56–1.04]; ÷F0 1.001; key 0.99 | 1.024 (1.09); ÷twin 0.863 [0.67–1.04]; ÷F0 1.005; key 0.98 |
| `guided/F50r` | 1.125 (1.47) | 1.025 (1.22) | 1.035 (1.16) | 1.642 (2.54) | 1.542 (2.26) |
| `guided/F50rE` | 1.132 (1.47); ÷twin 1.006 [1.00–1.02]; ÷F0 0.937; key 0.00 | 1.022 (1.22); ÷twin 0.997 [0.99–1.00]; ÷F0 0.727; key 0.00 | 1.031 (1.14); ÷twin 0.996 [0.98–1.01]; ÷F0 0.670; key 0.00 | 1.028 (1.11); ÷twin 0.626 [0.41–0.99]; ÷F0 1.001; key 0.99 | 1.021 (1.08); ÷twin 0.663 [0.48–1.00]; ÷F0 1.003; key 1.00 |
| `guidedJ` | 1.191 (1.44) | 1.321 (2.11) | 1.648 (2.29) | 1.035 (1.13) | 1.042 (1.09) |
| `guidedJ/F25r` | 1.137 (1.66) | 1.065 (1.29) | 1.153 (1.35) | 1.247 (1.80) | 1.223 (1.64) |
| `guidedJ/F25rE` | 1.136 (1.65); ÷twin 0.999 [0.98–1.02]; ÷F0 0.953; key 0.02 | 1.063 (1.30); ÷twin 0.998 [0.99–1.01]; ÷F0 0.805; key 0.00 | 1.169 (1.40); ÷twin 1.013 [0.94–1.06]; ÷F0 0.709; key 0.00 | 1.036 (1.13); ÷twin 0.831 [0.57–1.03]; ÷F0 1.001; key 0.99 | 1.036 (1.08); ÷twin 0.847 [0.62–1.02]; ÷F0 0.994; key 0.99 |
| `guidedJ/F50r` | 1.148 (1.47) | 1.025 (1.06) | 1.040 (1.13) | 1.665 (2.54) | 1.568 (2.26) |
| `guidedJ/F50rE` | 1.146 (1.47); ÷twin 0.999 [0.99–1.01]; ÷F0 0.962; key 0.00 | 1.025 (1.07); ÷twin 1.000 [0.99–1.01]; ÷F0 0.776; key 0.00 | 1.039 (1.12); ÷twin 0.999 [0.96–1.04]; ÷F0 0.630; key 0.00 | 1.020 (1.05); ÷twin 0.613 [0.41–0.99]; ÷F0 0.986; key 0.98 | 1.044 (1.07); ÷twin 0.666 [0.47–0.99]; ÷F0 1.002; key 0.99 |

## 6. E-key traces (#cpu): mean ERunners, CallStartOnE, ElemsOnE

| State | Schedule | ERunners | CallStartOnE | ElemsOnE |
|---|---|---|---|---|
| busy 0 ms | `guided/F50r` | 0.1 | 0.000 | 0.005 |
| busy 0 ms | `guided/F50rE` | 0.1 | 0.000 | 0.004 |
| busy 0 ms | `guidedJ/F50r` | 0.1 | 0.000 | 0.002 |
| busy 0 ms | `guidedJ/F50rE` | 0.1 | 0.000 | 0.002 |
| busy 0 ms | `vec` | 0.0 | 0.000 | 0.000 |
| busy 2 ms | `guided/F50r` | 0.2 | 0.001 | 0.024 |
| busy 2 ms | `guided/F50rE` | 0.3 | 0.000 | 0.029 |
| busy 2 ms | `guidedJ/F50r` | 0.2 | 0.000 | 0.018 |
| busy 2 ms | `guidedJ/F50rE` | 0.2 | 0.000 | 0.020 |
| busy 2 ms | `vec` | 0.0 | 0.001 | 0.000 |
| busy 20 ms | `guided/F50r` | 0.1 | 0.000 | 0.008 |
| busy 20 ms | `guided/F50rE` | 0.3 | 0.000 | 0.019 |
| busy 20 ms | `guidedJ/F50r` | 0.1 | 0.000 | 0.009 |
| busy 20 ms | `guidedJ/F50rE` | 0.1 | 0.000 | 0.009 |
| busy 20 ms | `vec` | 0.0 | 0.000 | 0.000 |
| sleep 2 ms | `guided/F50r` | 1.9 | 0.987 | 1.000 |
| sleep 2 ms | `guided/F50rE` | 3.8 | 0.952 | 0.953 |
| sleep 2 ms | `guidedJ/F50r` | 1.9 | 0.982 | 1.000 |
| sleep 2 ms | `guidedJ/F50rE` | 4.0 | 0.995 | 1.000 |
| sleep 2 ms | `vec` | 1.0 | 0.971 | 1.000 |
| sleep 20 ms | `guided/F50r` | 1.9 | 0.981 | 1.000 |
| sleep 20 ms | `guided/F50rE` | 4.0 | 0.994 | 1.000 |
| sleep 20 ms | `guidedJ/F50r` | 1.9 | 0.994 | 1.000 |
| sleep 20 ms | `guidedJ/F50rE` | 4.0 | 0.993 | 1.000 |
| sleep 20 ms | `vec` | 1.0 | 0.993 | 1.000 |
