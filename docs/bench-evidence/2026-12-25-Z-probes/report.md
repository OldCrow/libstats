# Placement probes, machine Z, 2026-12-24 22:30

Commit `d3776c62`, tier AVX-512, 5 passes, gate cpu 8.0, Windows-11-10.0.26300-SP0.

## P1: output a little past the input, modulo 4 KiB (F1, F9)

| case | input alignment | walk | ns away from an alias | misalignment alone, worst ÷ best | slow offsets (bytes) | worst |
|---|---|---|---|---|---|---|
| Gaussian | shift0 | library | 0.272 | 1.32× | none |  |
| Gaussian | shift16 | library | 0.363 | 1.31× | none |  |
| Laplace | shift0 | library | 0.327 | 1.27× | none |  |
| Laplace | shift16 | library | 0.429 | 1.25× | none |  |
| Uniform | shift0 | library | 0.352 | 1.05× | none |  |
| Uniform | shift16 | library | 0.378 | 1.05× | none |  |
| loop-avx | shift0 | backward | 0.053 | 1.76× | none |  |
| loop-avx | shift0 | buffered | 0.107 | 1.14× | none |  |
| loop-avx | shift0 | forward | 0.053 | 1.27× | 8, 16, 24 | 1.15× |
| loop-avx | shift16 | backward | 0.093 | 1.76× | none |  |
| loop-avx | shift16 | buffered | 0.123 | 1.38× | none |  |
| loop-avx | shift16 | forward | 0.068 | 1.24× | none |  |
| loop-avx2 | shift0 | backward | 0.053 | 1.76× | none |  |
| loop-avx2 | shift0 | buffered | 0.107 | 1.14× | none |  |
| loop-avx2 | shift0 | forward | 0.053 | 1.27× | 16 | 1.15× |
| loop-avx2 | shift16 | backward | 0.093 | 1.76× | none |  |
| loop-avx2 | shift16 | buffered | 0.122 | 1.28× | none |  |
| loop-avx2 | shift16 | forward | 0.068 | 1.24× | none |  |
| loop-avx512 | shift0 | backward | 0.053 | 1.75× | none |  |
| loop-avx512 | shift0 | buffered | 0.117 | 1.13× | none |  |
| loop-avx512 | shift0 | forward | 0.053 | 1.26× | none |  |
| loop-avx512 | shift16 | backward | 0.093 | 1.55× | none |  |
| loop-avx512 | shift16 | buffered | 0.132 | 1.21× | none |  |
| loop-avx512 | shift16 | forward | 0.070 | 1.17× | 8, 256 | 1.18× |
| loop-base | shift0 | backward | 0.053 | 1.75× | none |  |
| loop-base | shift0 | buffered | 0.117 | 1.12× | none |  |
| loop-base | shift0 | forward | 0.053 | 1.27× | 24 | 1.15× |
| loop-base | shift16 | backward | 0.092 | 1.55× | none |  |
| loop-base | shift16 | buffered | 0.132 | 1.30× | none |  |
| loop-base | shift16 | forward | 0.070 | 1.18× | 8, 256 | 1.19× |

**F1 holds here**: worst library kernel 1.00×, worst forward loop 1.19×, backward 1.00×, through a stack block 1.00×. 1.00× means no slow offset.
**F9 matters for the library's kernels here**: an input 16 bytes off a cache line costs them at most 1.33×; the worst of all is loop-avx backward at 1.75×.

## P2: one long VECTORIZED call against blocks (F2)

| kernel | n | whole, ns | gain from blocks of 1,024 | of 512 |
|---|---|---|---|---|
| Exponential LogPDF | 1024 | 0.189 |  | 0.87× |
| Exponential LogPDF | 4096 | 0.283 | 1.16× | 1.05× |
| Exponential LogPDF | 32768 | 0.271 | 1.11× | 1.00× |
| Exponential LogPDF | 102400 | 0.328 | 1.21× | 1.10× |
| Exponential LogPDF | 512000 | 0.337 | 1.18× | 1.08× |
| Gaussian CDF | 1024 | 3.365 |  | 0.99× |
| Gaussian CDF | 4096 | 3.468 | 0.99× | 0.98× |
| Gaussian CDF | 32768 | 3.439 | 0.99× | 0.97× |
| Gaussian CDF | 102400 | 4.696 | 0.99× | 0.99× |
| Gaussian CDF | 512000 | 4.949 | 0.98× | 0.97× |
| Gaussian LogPDF | 1024 | 0.271 |  | 0.86× |
| Gaussian LogPDF | 4096 | 0.299 | 0.92× | 0.82× |
| Gaussian LogPDF | 32768 | 0.286 | 0.88× | 0.78× |
| Gaussian LogPDF | 102400 | 0.314 | 0.89× | 0.79× |
| Gaussian LogPDF | 512000 | 0.339 | 0.95× | 0.84× |
| Gaussian PDF | 1024 | 0.972 |  | 0.94× |
| Gaussian PDF | 4096 | 0.990 | 0.97× | 0.92× |
| Gaussian PDF | 32768 | 0.975 | 0.95× | 0.90× |
| Gaussian PDF | 102400 | 1.004 | 0.95× | 0.90× |
| Gaussian PDF | 512000 | 1.034 | 0.97× | 0.92× |
| HalfNormal PDF | 1024 | 0.965 |  | 0.95× |
| HalfNormal PDF | 4096 | 1.027 | 1.02× | 0.98× |
| HalfNormal PDF | 32768 | 1.013 | 1.01× | 0.96× |
| HalfNormal PDF | 102400 | 1.073 | 1.04× | 0.99× |
| HalfNormal PDF | 512000 | 1.083 | 1.04× | 0.99× |
| Laplace LogPDF | 1024 | 0.327 |  | 0.91× |
| Laplace LogPDF | 4096 | 0.391 | 1.02× | 0.94× |
| Laplace LogPDF | 32768 | 0.376 | 0.98× | 0.91× |
| Laplace LogPDF | 102400 | 0.442 | 1.07× | 1.01× |
| Laplace LogPDF | 512000 | 0.462 | 1.10× | 1.04× |
| LogNormal LogPDF | 1024 | 1.213 |  | 0.94× |
| LogNormal LogPDF | 4096 | 1.260 | 1.02× | 0.96× |
| LogNormal LogPDF | 32768 | 1.268 | 1.02× | 0.97× |
| LogNormal LogPDF | 102400 | 1.276 | 1.01× | 0.97× |
| LogNormal LogPDF | 512000 | 1.279 | 1.01× | 0.97× |
| Pareto LogPDF | 1024 | 1.004 |  | 0.96× |
| Pareto LogPDF | 4096 | 1.030 | 1.03× | 0.98× |
| Pareto LogPDF | 32768 | 1.014 | 1.01× | 0.97× |
| Pareto LogPDF | 102400 | 1.053 | 1.05× | 1.00× |
| Pareto LogPDF | 512000 | 1.073 | 1.07× | 1.02× |
| StudentT LogPDF | 1024 | 2.128 |  | 0.97× |
| StudentT LogPDF | 4096 | 2.120 | 0.98× | 0.95× |
| StudentT LogPDF | 32768 | 2.103 | 0.97× | 0.94× |
| StudentT LogPDF | 102400 | 2.146 | 0.97× | 0.95× |
| StudentT LogPDF | 512000 | 2.189 | 0.98× | 0.96× |
| Uniform CDF | 1024 | 0.352 |  | 0.96× |
| Uniform CDF | 4096 | 0.356 | 1.01× | 0.97× |
| Uniform CDF | 32768 | 0.350 | 0.99× | 0.96× |
| Uniform CDF | 102400 | 0.362 | 1.02× | 0.97× |
| Uniform CDF | 512000 | 0.365 | 1.03× | 0.98× |

**F2 holds here**: blocks of 1,024 beat the whole call in every pass in 2 cells above 32,768 elements; best Exponential LogPDF at 102400, 1.21×.
Blocks lose in 2 cells; worst Gaussian LogPDF at 32768, 0.88×.
LogNormal already works in blocks and is the control. Each block pays one dispatch, so a library loop would gain slightly more than this.

## P3: how to settle the edges (F3, #361)

| code | inputs | no edges | separate pass | guarded pass | same pass |
|---|---|---|---|---|---|
| Uniform | half-random |  | 0.352 |  |  |
| Uniform | half-sorted |  | 0.352 |  |  |
| Uniform | inside |  | 0.352 |  |  |
| loop-avx | half-random | 0.264 | 0.602 | 0.741 | 0.257 |
| loop-avx | half-sorted | 0.264 | 0.602 | 0.742 | 0.258 |
| loop-avx | inside | 0.264 | 0.602 | 0.395 | 0.259 |
| loop-avx2 | half-random | 0.264 | 0.603 | 0.677 | 0.258 |
| loop-avx2 | half-sorted | 0.264 | 0.602 | 0.677 | 0.258 |
| loop-avx2 | inside | 0.264 | 0.602 | 0.327 | 0.259 |
| loop-avx512 | half-random | 0.238 | 0.341 | 0.433 | 0.239 |
| loop-avx512 | half-sorted | 0.238 | 0.341 | 0.433 | 0.239 |
| loop-avx512 | inside | 0.238 | 0.341 | 0.325 | 0.239 |
| loop-base | half-random | 0.238 | 0.341 | 0.433 | 0.239 |
| loop-base | half-sorted | 0.238 | 0.341 | 0.433 | 0.239 |
| loop-base | inside | 0.238 | 0.341 | 0.325 | 0.239 |

**One pass against the separate one**: from 1.42× (loop-avx512, half-random) to 2.34× faster (loop-avx, half-random). **Against the guarded one**: from 1.26× to 2.88× (loop-avx, half-random). ns per element; the Uniform rows are the library's own CDF.

## P4: caller's buffers against the kernel's scratch (F4, F10)

| kernel | typical ns | slow positions | worst | at (bytes) |
|---|---|---|---|---|
| Cauchy LogPDF | 2.778 | 0 of 64 |  |  |
| Gamma LogPDF | 1.223 | 0 of 64 |  |  |
| Gaussian LogPDF | 0.297 | 0 of 64 |  |  |
| Gumbel LogPDF | 1.227 | 0 of 64 |  |  |
| LogNormal CDF | 3.862 | 0 of 64 |  |  |
| LogNormal LogPDF | 1.264 | 0 of 64 |  |  |
| Logistic LogPDF | 2.105 | 0 of 64 |  |  |
| Weibull PDF | 3.989 | 0 of 64 |  |  |

**F4 does not show here**: no kernel with a scratch buffer has a slow position.

## P5: the slice job's cache line (F6)

| kernel | n | calls | as is, ns | patched, ns | gain | in every pass |
|---|---|---|---|---|---|---|
| Exponential PDF | 32768 | back-to-back | 0.6001 | 0.5990 | 1.00× | no |
| Exponential PDF | 32768 | spaced | 0.7904 | 0.7904 | 1.00× | no |
| Exponential PDF | 102400 | back-to-back | 0.3880 | 0.3885 | 1.00× | no |
| Exponential PDF | 102400 | spaced | 0.5420 | 0.5371 | 1.01× | no |
| Exponential PDF | 512000 | back-to-back | 0.1945 | 0.1941 | 1.00× | no |
| Exponential PDF | 512000 | spaced | 0.2281 | 0.2320 | 0.98× | no |
| Gaussian LogPDF | 32768 | back-to-back | 0.2858 | 0.2862 | 1.00× | no |
| Gaussian LogPDF | 32768 | spaced | 0.2960 | 0.2960 | 1.00× | no |
| Gaussian LogPDF | 102400 | back-to-back | 0.3137 | 0.3141 | 1.00× | no |
| Gaussian LogPDF | 102400 | spaced | 0.3184 | 0.3193 | 1.00× | no |
| Gaussian LogPDF | 512000 | back-to-back | 0.1158 | 0.1185 | 0.98× | no |
| Gaussian LogPDF | 512000 | spaced | 0.1602 | 0.1623 | 0.99× | no |
| Uniform PDF | 32768 | back-to-back | 0.1297 | 0.1298 | 1.00× | no |
| Uniform PDF | 32768 | spaced | 0.1404 | 0.1434 | 0.98× | no |
| Uniform PDF | 102400 | back-to-back | 0.1352 | 0.1344 | 1.01× | no |
| Uniform PDF | 102400 | spaced | 0.1387 | 0.1494 | 0.93× | no |
| Uniform PDF | 512000 | back-to-back | 0.0672 | 0.0718 | 0.94× | no |
| Uniform PDF | 512000 | spaced | 0.1055 | 0.1127 | 0.94× | no |

**F6 does not show here**: no cell gains more than 1.10× in every pass.

## P7: who owns the data between batches (F8)

| kernel | n | V kept, ns | P kept, ns | V rewritten | P rewritten | V consumed | P consumed | P ÷ V, kept → consumed |
|---|---|---|---|---|---|---|---|---|
| Gaussian LogPDF | 20480 | 0.312 | 0.298 | 0.98× | 1.00× | 1.50× | 1.52× | 0.95 → 0.97 |
| Gaussian LogPDF | 51200 | 0.326 | 0.324 | 0.99× | 0.98× | 1.47× | 1.46× | 0.99 → 0.99 |
| Gaussian LogPDF | 102400 | 0.333 | 0.319 | 0.98× | 1.00× | 1.47× | 1.50× | 0.96 → 0.98 |
| Gaussian LogPDF | 256000 | 0.353 | 0.260 | 1.13× | 1.21× | 1.63× | 1.89× | 0.74 → 0.86 |
| LogNormal CDF | 20480 | 3.901 | 2.427 | 0.99× | 1.00× | 1.03× | 1.06× | 0.62 → 0.64 |
| LogNormal CDF | 51200 | 4.227 | 1.281 | 0.99× | 1.00× | 1.04× | 1.14× | 0.30 → 0.33 |
| LogNormal CDF | 102400 | 4.467 | 1.025 | 1.00× | 0.98× | 1.04× | 1.26× | 0.23 → 0.28 |
| LogNormal CDF | 256000 | 4.544 | 0.943 | 1.01× | 1.03× | 1.04× | 1.28× | 0.21 → 0.26 |
| Uniform PDF | 20480 | 0.151 | 0.137 | 0.94× | 1.00× | 2.03× | 2.14× | 0.90 → 0.95 |
| Uniform PDF | 51200 | 0.143 | 0.152 | 1.05× | 1.04× | 2.18× | 2.01× | 1.07 → 0.99 |
| Uniform PDF | 102400 | 0.148 | 0.155 | 0.97× | 0.92× | 2.03× | 1.94× | 1.05 → 1.00 |
| Uniform PDF | 256000 | 0.155 | 0.132 | 1.43× | 1.93× | 2.49× | 3.01× | 0.85 → 1.03 |

**F8 holds here**: PARALLEL is under-charged in 4 of 12 cells (Gaussian LogPDF at 256000, LogNormal CDF at 102400, LogNormal CDF at 256000, Uniform PDF at 256000).

## #353: cost across parameters

| kernel | row it is dispatched on, ns | its cost against that row, by parameters |
|---|---|---|
| Gamma PDF | Gamma 2;1: 1.91 | (2, 1) 1.00×; (0.5, 1) 1.08×; (10, 1) 1.00×; (100, 1) 2.29×; (1e4, 1) 2.29× |
| Gamma LogPDF | Gamma 2;1: 1.22 | (2, 1) 1.00×; (0.5, 1) 1.14×; (10, 1) 1.00×; (100, 1) 3.02×; (1e4, 1) 3.02× |
| Gamma CDF | Gamma 2;1: 103.53 | (2, 1) 0.95×; (0.5, 1) 0.95×; (10, 1) 1.24×; (100, 1) 0.52×; (1e4, 1) 0.52× |
| Beta PDF | Beta 2;5: 3.54 | (2, 5) 0.90×; (0.5, 0.5) 0.90×; (50, 50) 2.30×; (1000, 2000) 2.30× |
| Beta LogPDF | Beta 2;5: 2.39 | (2, 5) 1.00×; (0.5, 0.5) 1.00×; (50, 50) 3.08×; (1000, 2000) 3.09× |
| Beta CDF | Beta 2;5: 249.80 | (2, 5) 1.01×; (0.5, 0.5) 1.48×; (50, 50) 1.07×; (1000, 2000) 1.91× |
| StudentT PDF | StudentT 5: 2.81 | (5) 1.00×; (1) 1.00×; (30) 1.00×; (100) 3.38×; (1e4) 3.37× |
| StudentT LogPDF | StudentT 5: 2.12 | (5) 1.00×; (1) 1.00×; (30) 1.00×; (100) 2.37×; (1e4) 2.33× |
| StudentT CDF | StudentT 5: 77.62 | (5) 1.00×; (1) 1.07×; (30) 1.05×; (100) 1.17×; (1e4) 1.14× |
| FisherF PDF | FisherF 5;10: 24.93 | (5, 10) 0.93×; (100, 200) 1.59× |
| FisherF LogPDF | FisherF 5;10: 19.10 | (5, 10) 0.91×; (100, 200) 1.96× |
| FisherF CDF | FisherF 5;10: 366.97 | (5, 10) 0.81×; (100, 200) 1.37× |
| InverseGamma PDF | InverseGamma 3;2: 10.19 | (3, 2) 0.99×; (50, 60) 1.25× |
| InverseGamma LogPDF | InverseGamma 3;2: 7.50 | (3, 2) 0.99×; (50, 60) 1.35× |
| InverseGamma CDF | InverseGamma 3;2: 115.28 | (3, 2) 1.08×; (50, 60) 0.75× |
| Poisson PDF | Poisson 3.5: 8.45 | (3.5) 1.11×; (0.5) 0.26×; (50) 2.47×; (5000) 2.47× |
| Poisson LogPDF | Poisson 3.5: 6.17 | (3.5) 1.02×; (0.5) 0.62×; (50) 2.97×; (5000) 2.97× |
| Poisson CDF | Poisson 3.5: 127.93 | (3.5) 0.89×; (0.5) 0.84×; (50) 0.41×; (5000) 0.41× |
| Binomial PDF | Binomial 20;0.5: 51.10 | (20, 0.5) 1.00×; (1, 0.5) 0.22×; (2, 0.5) 0.32×; (5, 0.5) 0.39×; (200, 0.5) 0.85×; (10000, 0.5) 0.85× |
| Binomial LogPDF | Binomial 20;0.5: 41.40 | (20, 0.5) 1.00×; (1, 0.5) 0.15×; (2, 0.5) 0.25×; (5, 0.5) 0.34×; (200, 0.5) 0.83×; (10000, 0.5) 0.83× |
| Binomial CDF | Binomial 20;0.5: 247.27 | (20, 0.5) 1.00×; (1, 0.5) 0.01×; (2, 0.5) 0.92×; (5, 0.5) 0.80×; (200, 0.5) 1.94×; (10000, 0.5) 1.94× |
| NegBinomial PDF | NegBinomial 5;0.5: 25.47 | (5, 0.5) 1.00×; (1, 0.5) 0.93×; (1.5, 0.5) 1.13×; (100, 0.5) 1.96× |
| NegBinomial LogPDF | NegBinomial 5;0.5: 19.53 | (5, 0.5) 1.00×; (1, 0.5) 0.98×; (1.5, 0.5) 1.20×; (100, 0.5) 2.05× |
| NegBinomial CDF | NegBinomial 5;0.5: 245.97 | (5, 0.5) 1.00×; (1, 0.5) 0.04×; (1.5, 0.5) 1.20×; (100, 0.5) 1.93× |
| Bernoulli PDF | Binomial 20;0.5: 51.10 | (0.5) 0.22× |
| Bernoulli LogPDF | Binomial 20;0.5: 41.40 | (0.5) 0.15× |
| Bernoulli CDF | Binomial 20;0.5: 247.27 | (0.5) 0.01× |
| Geometric PDF | NegBinomial 5;0.5: 25.47 | (0.5) 0.93×; (0.01) 2.08× |
| Geometric LogPDF | NegBinomial 5;0.5: 19.53 | (0.5) 0.99×; (0.01) 2.27× |
| Geometric CDF | NegBinomial 5;0.5: 245.97 | (0.5) 0.04×; (0.01) 0.04× |
| VonMises PDF | VonMises 0;2: 2.31 | (0, 2) 1.00×; (0, 0.1) 1.00×; (0, 50) 1.00×; (0, 1000) 1.00× |
| VonMises LogPDF | VonMises 0;2: 1.51 | (0, 2) 1.00×; (0, 0.1) 1.00×; (0, 50) 1.00×; (0, 1000) 1.00× |
| VonMises CDF | VonMises 0;2: 119.54 | (0, 2) 0.85×; (0, 0.1) 0.87×; (0, 50) 1.05×; (0, 1000) 1.05× |
| Gaussian PDF | Gaussian 0;1: 0.92 | (0, 1) 1.00×; (0.7, 1.9) 1.08× |
| Gaussian LogPDF | Gaussian 0;1: 0.23 | (0, 1) 1.00×; (0.7, 1.9) 1.31× |
| Gaussian CDF | Gaussian 0;1: 6.58 | (0, 1) 0.44×; (0.7, 1.9) 0.53× |
| Uniform PDF | Uniform 0;1: 0.14 | (0, 1) 1.00×; (0.4, 3.1) 1.00× |
| Uniform LogPDF | Uniform 0;1: 0.14 | (0, 1) 1.00×; (0.4, 3.1) 1.00× |
| Uniform CDF | Uniform 0;1: 0.35 | (0, 1) 1.00×; (0.4, 3.1) 1.00× |
| Exponential PDF | Exponential 1: 0.97 | (1) 1.00×; (1.7) 1.00× |
| Exponential LogPDF | Exponential 1: 0.28 | (1) 1.00×; (1.7) 1.00× |
| Exponential CDF | Exponential 1: 2.52 | (1) 1.00×; (1.7) 1.00× |
| LogNormal PDF | LogNormal 0;1: 1.98 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| LogNormal LogPDF | LogNormal 0;1: 1.26 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| LogNormal CDF | LogNormal 0;1: 3.85 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| Weibull PDF | Weibull 2;1: 4.01 | (2, 1) 1.00×; (1, 1) 1.04×; (1.6, 1) 1.00× |
| Weibull LogPDF | Weibull 2;1: 2.18 | (2, 1) 1.00×; (1, 1) 1.01×; (1.6, 1) 1.00× |
| Weibull CDF | Weibull 2;1: 4.05 | (2, 1) 1.00×; (1, 1) 1.00×; (1.6, 1) 1.00× |
| TruncatedNormal PDF | TruncatedNormal 0;1;-2;2: 1.47 | (0, 1, -2, 2) 1.00×; (0, 1, 4, 6) 1.00× |
| TruncatedNormal LogPDF | TruncatedNormal 0;1;-2;2: 0.77 | (0, 1, -2, 2) 1.00×; (0, 1, 4, 6) 1.00× |
| TruncatedNormal CDF | TruncatedNormal 0;1;-2;2: 9.60 | (0, 1, -2, 2) 1.55×; (0, 1, 4, 6) 3.16× |

**37 parameter points cost more than 2× or less than 1/2 of the row they are dispatched on**: Gamma(100, 1) PDF 2.29×, Gamma(1e4, 1) PDF 2.29×, Gamma(100, 1) LogPDF 3.02×, Gamma(1e4, 1) LogPDF 3.02×, Beta(50, 50) PDF 2.30×, Beta(1000, 2000) PDF 2.30×, Beta(50, 50) LogPDF 3.08×, Beta(1000, 2000) LogPDF 3.09×, StudentT(100) PDF 3.38×, StudentT(1e4) PDF 3.37×, StudentT(100) LogPDF 2.37×, StudentT(1e4) LogPDF 2.33×, Poisson(0.5) PDF 0.26×, Poisson(50) PDF 2.47×, Poisson(5000) PDF 2.47×, Poisson(50) LogPDF 2.97×, Poisson(5000) LogPDF 2.97×, Poisson(50) CDF 0.41×, Poisson(5000) CDF 0.41×, Binomial(1, 0.5) PDF 0.22×, Binomial(2, 0.5) PDF 0.32×, Binomial(5, 0.5) PDF 0.39×, Binomial(1, 0.5) LogPDF 0.15×, Binomial(2, 0.5) LogPDF 0.25×, Binomial(5, 0.5) LogPDF 0.34×, Binomial(1, 0.5) CDF 0.01×, NegBinomial(100, 0.5) LogPDF 2.05×, NegBinomial(1, 0.5) CDF 0.04×, Bernoulli(0.5) PDF 0.22×, Bernoulli(0.5) LogPDF 0.15×, Bernoulli(0.5) CDF 0.01×, Geometric(0.01) PDF 2.08×, Geometric(0.01) LogPDF 2.27×, Geometric(0.5) CDF 0.04×, Geometric(0.01) CDF 0.04×, Gaussian(0, 1) CDF 0.44×, TruncatedNormal(0, 1, 4, 6) CDF 3.16×.

## Is the run steady?

| mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| alias | 1140 | 5 | 121 (11%) |
| blocking | 140 | 5 | 18 (13%) |
| fixup | 54 | 5 | 0 (0%) |
| ownership | 72 | 5 | 25 (35%) |
| params | 207 | 5 | 1 (0%) |
| pool | 18 | 5 | 5 (28%) |
| pool-patched | 18 | 5 | 5 (28%) |
| scratch | 512 | 5 | 21 (4%) |

- `alias_1`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 1140 pinned cells, 264 retakes, 9 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 264 waits for the level, 649.5 s in all, 0 timed out (60 s)
- `alias_2`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 1140 pinned cells, 245 retakes, 8 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 245 waits for the level, 595.5 s in all, 0 timed out (60 s)
- `alias_3`: clock pin (start): stood down, 50% of held level samples off the level (1.04980 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `alias_3`: clock pin (end): stood down, 50% of held level samples off the level (1.04980 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `alias_3`: clock pin (end): off; 1140 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `alias_4`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 1140 pinned cells, 249 retakes, 14 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 249 waits for the level, 595.5 s in all, 0 timed out (60 s)
- `alias_5`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 1140 pinned cells, 236 retakes, 8 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 236 waits for the level, 544.0 s in all, 0 timed out (60 s)
- `blocking_1`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 140 pinned cells, 27 retakes, 2 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 27 waits for the level, 63.5 s in all, 0 timed out (60 s)
- `blocking_2`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 140 pinned cells, 24 retakes, 1 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 24 waits for the level, 62.0 s in all, 0 timed out (60 s)
- `blocking_3`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 140 pinned cells, 21 retakes, 1 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 21 waits for the level, 43.5 s in all, 0 timed out (60 s)
- `blocking_4`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 140 pinned cells, 22 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 22 waits for the level, 58.5 s in all, 0 timed out (60 s)
- `blocking_5`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 140 pinned cells, 22 retakes, 1 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 20 waits for the level, 51.0 s in all, 0 timed out (60 s)
- `fixup_1`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 54 pinned cells, 11 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 11 waits for the level, 29.5 s in all, 0 timed out (60 s)
- `fixup_2`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 54 pinned cells, 11 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 11 waits for the level, 22.5 s in all, 0 timed out (60 s)
- `fixup_3`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 54 pinned cells, 17 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 17 waits for the level, 49.5 s in all, 0 timed out (60 s)
- `fixup_4`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 54 pinned cells, 8 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 8 waits for the level, 13.0 s in all, 0 timed out (60 s)
- `fixup_5`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 54 pinned cells, 14 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 14 waits for the level, 36.5 s in all, 0 timed out (60 s)
- `ownership_1`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 36 pinned cells, 10 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 2 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `ownership_2`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 36 pinned cells, 20 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 6 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `ownership_3`: clock pin (start): stood down, 12% of held level samples off the level (1.04980 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `ownership_3`: clock pin (end): stood down, 12% of held level samples off the level (1.04980 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `ownership_3`: clock pin (end): off; 36 single-threaded cells, 11 retakes, 3 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `ownership_4`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 36 pinned cells, 21 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 8 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `ownership_5`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 36 pinned cells, 26 retakes, 0 off the level after 3 tries; throughput level 0.26855 ns/step; 10 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `params_1`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 207 pinned cells, 46 retakes, 2 off the level after 3 tries; throughput level 0.26855 ns/step; 1 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 43 waits for the level, 91.5 s in all, 0 timed out (60 s)
- `params_2`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 207 pinned cells, 46 retakes, 2 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 45 waits for the level, 100.0 s in all, 0 timed out (60 s)
- `params_3`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 207 pinned cells, 51 retakes, 1 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 49 waits for the level, 111.5 s in all, 0 timed out (60 s)
- `params_4`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 207 pinned cells, 54 retakes, 1 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 53 waits for the level, 128.5 s in all, 0 timed out (60 s)
- `params_5`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 207 pinned cells, 46 retakes, 1 off the level after 3 tries; throughput level 0.26855 ns/step; 1 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 42 waits for the level, 104.0 s in all, 0 timed out (60 s)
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
- `scratch_1`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 512 pinned cells, 96 retakes, 1 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 93 waits for the level, 207.5 s in all, 0 timed out (60 s)
- `scratch_2`: clock pin (start): stood down, 16% of held level samples off the level (1.04980 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `scratch_2`: clock pin (end): stood down, 16% of held level samples off the level (1.04980 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `scratch_2`: clock pin (end): off; 512 single-threaded cells, 5 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `scratch_3`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 512 pinned cells, 137 retakes, 4 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 131 waits for the level, 290.0 s in all, 0 timed out (60 s)
- `scratch_4`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 512 pinned cells, 110 retakes, 2 off the level after 3 tries; throughput level 0.26855 ns/step; 1 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 100 waits for the level, 230.0 s in all, 0 timed out (60 s)
- `scratch_5`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 512 pinned cells, 124 retakes, 8 off the level after 3 tries; throughput level 0.26855 ns/step; 3 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 117 waits for the level, 297.5 s in all, 0 timed out (60 s)
