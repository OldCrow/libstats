# Placement probes, machine Z, 2026-12-25 00:40

Commit `d3776c62`, tier AVX-512, 5 passes, gate cpu 8.0, Windows-11-10.0.26300-SP0.

## P1: output a little past the input, modulo 4 KiB (F1, F9)

| case | input alignment | walk | ns away from an alias | misalignment alone, worst ÷ best | slow offsets (bytes) | worst |
|---|---|---|---|---|---|---|
| Gaussian | shift0 | library | 0.272 | 1.32× | none |  |
| Gaussian | shift16 | library | 0.363 | 1.31× | none |  |
| Laplace | shift0 | library | 0.328 | 1.27× | none |  |
| Laplace | shift16 | library | 0.432 | 1.26× | none |  |
| Uniform | shift0 | library | 0.352 | 1.05× | none |  |
| Uniform | shift16 | library | 0.379 | 1.05× | none |  |
| loop-avx | shift0 | backward | 0.053 | 1.76× | none |  |
| loop-avx | shift0 | buffered | 0.108 | 1.22× | none |  |
| loop-avx | shift0 | forward | 0.053 | 1.26× | 8, 16, 24 | 1.15× |
| loop-avx | shift16 | backward | 0.093 | 1.76× | none |  |
| loop-avx | shift16 | buffered | 0.123 | 1.17× | none |  |
| loop-avx | shift16 | forward | 0.068 | 1.26× | none |  |
| loop-avx2 | shift0 | backward | 0.053 | 1.75× | none |  |
| loop-avx2 | shift0 | buffered | 0.108 | 1.15× | none |  |
| loop-avx2 | shift0 | forward | 0.053 | 1.26× | 8, 16, 24 | 1.15× |
| loop-avx2 | shift16 | backward | 0.093 | 1.76× | none |  |
| loop-avx2 | shift16 | buffered | 0.123 | 1.25× | none |  |
| loop-avx2 | shift16 | forward | 0.068 | 1.24× | none |  |
| loop-avx512 | shift0 | backward | 0.053 | 1.75× | none |  |
| loop-avx512 | shift0 | buffered | 0.117 | 1.13× | none |  |
| loop-avx512 | shift0 | forward | 0.053 | 1.28× | none |  |
| loop-avx512 | shift16 | backward | 0.093 | 1.54× | none |  |
| loop-avx512 | shift16 | buffered | 0.132 | 1.14× | none |  |
| loop-avx512 | shift16 | forward | 0.070 | 1.17× | 8, 256 | 1.19× |
| loop-base | shift0 | backward | 0.053 | 1.75× | none |  |
| loop-base | shift0 | buffered | 0.117 | 1.13× | none |  |
| loop-base | shift0 | forward | 0.053 | 1.27× | none |  |
| loop-base | shift16 | backward | 0.093 | 1.55× | none |  |
| loop-base | shift16 | buffered | 0.132 | 2.38× | none |  |
| loop-base | shift16 | forward | 0.070 | 1.18× | 8, 256 | 1.18× |

**F1 holds here**: worst library kernel 1.00×, worst forward loop 1.19×, backward 1.00×, through a stack block 1.00×. 1.00× means no slow offset.
**F9 matters for the library's kernels here**: an input 16 bytes off a cache line costs them at most 1.34×; the worst of all is loop-avx backward at 1.76×.

## P2: one long VECTORIZED call against blocks (F2)

| kernel | n | whole, ns | gain from blocks of 1,024 | of 512 |
|---|---|---|---|---|
| Exponential LogPDF | 1024 | 0.189 |  | 0.87× |
| Exponential LogPDF | 4096 | 0.283 | 1.16× | 1.04× |
| Exponential LogPDF | 32768 | 0.270 | 1.11× | 1.00× |
| Exponential LogPDF | 102400 | 0.327 | 1.20× | 1.10× |
| Exponential LogPDF | 512000 | 0.322 | 1.19× | 1.09× |
| Gaussian CDF | 1024 | 3.368 |  | 0.99× |
| Gaussian CDF | 4096 | 3.470 | 0.99× | 0.98× |
| Gaussian CDF | 32768 | 3.443 | 0.99× | 0.97× |
| Gaussian CDF | 102400 | 4.683 | 0.99× | 0.99× |
| Gaussian CDF | 512000 | 4.937 | 0.99× | 0.98× |
| Gaussian LogPDF | 1024 | 0.273 |  | 0.86× |
| Gaussian LogPDF | 4096 | 0.300 | 0.92× | 0.82× |
| Gaussian LogPDF | 32768 | 0.286 | 0.88× | 0.78× |
| Gaussian LogPDF | 102400 | 0.315 | 0.89× | 0.79× |
| Gaussian LogPDF | 512000 | 0.336 | 0.95× | 0.85× |
| Gaussian PDF | 1024 | 0.974 |  | 0.95× |
| Gaussian PDF | 4096 | 0.990 | 0.96× | 0.92× |
| Gaussian PDF | 32768 | 0.976 | 0.95× | 0.90× |
| Gaussian PDF | 102400 | 1.003 | 0.95× | 0.90× |
| Gaussian PDF | 512000 | 1.032 | 0.97× | 0.92× |
| HalfNormal PDF | 1024 | 0.966 |  | 0.95× |
| HalfNormal PDF | 4096 | 1.026 | 1.02× | 0.98× |
| HalfNormal PDF | 32768 | 1.013 | 1.01× | 0.97× |
| HalfNormal PDF | 102400 | 1.074 | 1.04× | 0.99× |
| HalfNormal PDF | 512000 | 1.079 | 1.04× | 1.00× |
| Laplace LogPDF | 1024 | 0.330 |  | 0.90× |
| Laplace LogPDF | 4096 | 0.389 | 1.01× | 0.94× |
| Laplace LogPDF | 32768 | 0.376 | 0.98× | 0.91× |
| Laplace LogPDF | 102400 | 0.441 | 1.07× | 1.00× |
| Laplace LogPDF | 512000 | 0.450 | 1.09× | 1.01× |
| LogNormal LogPDF | 1024 | 1.213 |  | 0.95× |
| LogNormal LogPDF | 4096 | 1.264 | 1.04× | 0.98× |
| LogNormal LogPDF | 32768 | 1.265 | 1.04× | 0.98× |
| LogNormal LogPDF | 102400 | 1.272 | 1.03× | 0.98× |
| LogNormal LogPDF | 512000 | 1.275 | 1.03× | 0.98× |
| Pareto LogPDF | 1024 | 1.004 |  | 0.96× |
| Pareto LogPDF | 4096 | 1.028 | 1.02× | 0.98× |
| Pareto LogPDF | 32768 | 1.017 | 1.01× | 0.97× |
| Pareto LogPDF | 102400 | 1.054 | 1.05× | 1.00× |
| Pareto LogPDF | 512000 | 1.058 | 1.05× | 1.00× |
| StudentT LogPDF | 1024 | 2.130 |  | 0.97× |
| StudentT LogPDF | 4096 | 2.124 | 0.98× | 0.95× |
| StudentT LogPDF | 32768 | 2.102 | 0.97× | 0.94× |
| StudentT LogPDF | 102400 | 2.143 | 0.97× | 0.95× |
| StudentT LogPDF | 512000 | 2.178 | 0.99× | 0.96× |
| Uniform CDF | 1024 | 0.354 |  | 0.96× |
| Uniform CDF | 4096 | 0.356 | 1.01× | 0.97× |
| Uniform CDF | 32768 | 0.351 | 1.00× | 0.96× |
| Uniform CDF | 102400 | 0.364 | 1.03× | 0.98× |
| Uniform CDF | 512000 | 0.362 | 1.02× | 0.98× |

**F2 holds here**: blocks of 1,024 beat the whole call in every pass in 2 cells above 32,768 elements; best Exponential LogPDF at 102400, 1.20×.
Blocks lose in 2 cells; worst Gaussian LogPDF at 32768, 0.88×.
LogNormal already works in blocks and is the control. Each block pays one dispatch, so a library loop would gain slightly more than this.

## P5: the slice job's cache line (F6)

| kernel | n | calls | as is, ns | patched, ns | gain | in every pass |
|---|---|---|---|---|---|---|
| Exponential PDF | 32768 | back-to-back | 0.5981 | 0.5969 | 1.00× | no |
| Exponential PDF | 32768 | spaced | 0.7812 | 0.8026 | 0.97× | no |
| Exponential PDF | 102400 | back-to-back | 0.3896 | 0.3884 | 1.00× | no |
| Exponential PDF | 102400 | spaced | 0.5352 | 0.5420 | 0.99× | no |
| Exponential PDF | 512000 | back-to-back | 0.1949 | 0.1968 | 0.99× | no |
| Exponential PDF | 512000 | spaced | 0.2295 | 0.2281 | 1.01× | no |
| Gaussian LogPDF | 32768 | back-to-back | 0.2858 | 0.2858 | 1.00× | no |
| Gaussian LogPDF | 32768 | spaced | 0.3021 | 0.2960 | 1.02× | no |
| Gaussian LogPDF | 102400 | back-to-back | 0.3140 | 0.3140 | 1.00× | no |
| Gaussian LogPDF | 102400 | spaced | 0.3223 | 0.3213 | 1.00× | no |
| Gaussian LogPDF | 512000 | back-to-back | 0.1165 | 0.1186 | 0.98× | no |
| Gaussian LogPDF | 512000 | spaced | 0.1553 | 0.1619 | 0.96× | no |
| Uniform PDF | 32768 | back-to-back | 0.1297 | 0.1295 | 1.00× | no |
| Uniform PDF | 32768 | spaced | 0.1404 | 0.1373 | 1.02× | no |
| Uniform PDF | 102400 | back-to-back | 0.1377 | 0.1346 | 1.02× | no |
| Uniform PDF | 102400 | spaced | 0.1396 | 0.1387 | 1.01× | no |
| Uniform PDF | 512000 | back-to-back | 0.0664 | 0.0702 | 0.95× | no |
| Uniform PDF | 512000 | spaced | 0.1037 | 0.1094 | 0.95× | no |

**F6 does not show here**: no cell gains more than 1.10× in every pass.

## P7: who owns the data between batches (F8)

| kernel | n | V kept, ns | P kept, ns | V rewritten | P rewritten | V consumed | P consumed | P ÷ V, kept → consumed |
|---|---|---|---|---|---|---|---|---|
| Gaussian LogPDF | 20480 | 0.317 | 0.308 | 0.98× | 0.97× | 1.49× | 1.49× | 0.97 → 0.97 |
| Gaussian LogPDF | 51200 | 0.324 | 0.318 | 0.99× | 1.01× | 1.51× | 1.50× | 0.98 → 0.98 |
| Gaussian LogPDF | 102400 | 0.322 | 0.318 | 1.01× | 1.01× | 1.50× | 1.51× | 0.99 → 0.99 |
| Gaussian LogPDF | 256000 | 0.341 | 0.239 | 1.17× | 1.32× | 1.63× | 2.06× | 0.70 → 0.88 |
| LogNormal CDF | 20480 | 3.887 | 2.446 | 1.00× | 1.02× | 1.04× | 1.07× | 0.63 → 0.65 |
| LogNormal CDF | 51200 | 4.234 | 1.318 | 1.00× | 0.97× | 1.04× | 1.10× | 0.31 → 0.33 |
| LogNormal CDF | 102400 | 4.474 | 1.062 | 1.00× | 0.96× | 1.04× | 1.17× | 0.24 → 0.27 |
| LogNormal CDF | 256000 | 4.537 | 0.934 | 1.01× | 1.01× | 1.05× | 1.27× | 0.21 → 0.25 |
| Uniform PDF | 20480 | 0.142 | 0.142 | 1.00× | 1.00× | 2.14× | 2.10× | 1.00 → 0.98 |
| Uniform PDF | 51200 | 0.145 | 0.143 | 1.03× | 1.05× | 2.12× | 2.16× | 0.99 → 1.01 |
| Uniform PDF | 102400 | 0.141 | 0.140 | 1.00× | 0.99× | 2.13× | 2.13× | 0.99 → 0.99 |
| Uniform PDF | 256000 | 0.141 | 0.121 | 1.58× | 1.87× | 2.67× | 3.15× | 0.86 → 1.01 |

**F8 holds here**: PARALLEL is under-charged in 4 of 12 cells (Gaussian LogPDF at 256000, LogNormal CDF at 102400, LogNormal CDF at 256000, Uniform PDF at 256000).

## Is the run steady?

| mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| alias | 1140 | 5 | 120 (11%) |
| blocking | 140 | 5 | 0 (0%) |
| ownership | 72 | 5 | 14 (19%) |
| pool | 18 | 5 | 3 (17%) |
| pool-patched | 18 | 5 | 4 (22%) |

- `alias_1`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 1140 pinned cells, 234 retakes, 8 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 234 waits for the level, 534.5 s in all, 0 timed out (60 s)
- `alias_2`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 1140 pinned cells, 225 retakes, 7 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 225 waits for the level, 519.0 s in all, 0 timed out (60 s)
- `alias_3`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 1140 pinned cells, 231 retakes, 8 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 231 waits for the level, 541.5 s in all, 0 timed out (60 s)
- `alias_4`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 1140 pinned cells, 275 retakes, 10 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 275 waits for the level, 684.1 s in all, 0 timed out (60 s)
- `alias_5`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 1140 pinned cells, 239 retakes, 13 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 239 waits for the level, 562.5 s in all, 0 timed out (60 s)
- `blocking_1`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 140 pinned cells, 29 retakes, 2 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 29 waits for the level, 62.0 s in all, 0 timed out (60 s)
- `blocking_2`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 140 pinned cells, 31 retakes, 1 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 31 waits for the level, 69.0 s in all, 0 timed out (60 s)
- `blocking_3`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 140 pinned cells, 28 retakes, 1 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 28 waits for the level, 54.0 s in all, 0 timed out (60 s)
- `blocking_4`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 140 pinned cells, 20 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 20 waits for the level, 37.5 s in all, 0 timed out (60 s)
- `blocking_5`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 140 pinned cells, 24 retakes, 1 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 24 waits for the level, 59.0 s in all, 0 timed out (60 s)
- `ownership_1`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 36 pinned cells, 13 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 5 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `ownership_2`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 36 pinned cells, 18 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 6 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `ownership_3`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 36 pinned cells, 14 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 3 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `ownership_4`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 36 pinned cells, 7 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 1 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `ownership_5`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 36 pinned cells, 10 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 3 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `pool-patched_1`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 0 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `pool-patched_2`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 0 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `pool-patched_3`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 0 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `pool-patched_4`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 0 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `pool-patched_5`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 0 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `pool_1`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 0 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `pool_2`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 0 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `pool_3`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 0 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `pool_4`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 0 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `pool_5`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 0 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
