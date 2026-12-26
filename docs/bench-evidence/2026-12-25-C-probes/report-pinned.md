# Placement probes, machine C, 2026-12-25 19:39

Commit `dd5615ea`, tier AVX2, 5 passes, gate load 2.0, macOS-26.7.5-x86_64-i386-64bit-Mach-O.

## P1: output a little past the input, modulo 4 KiB (F1, F9)

| case | input alignment | walk | ns away from an alias | misalignment alone, worst ÷ best | slow offsets (bytes) | worst |
|---|---|---|---|---|---|---|
| Gaussian | shift0 | library | 0.365 | 1.39× | none |  |
| Gaussian | shift16 | library | 0.505 | 1.39× | 16, 48, 80 | 1.35× |
| Laplace | shift0 | library | 1.101 | 1.14× | none |  |
| Laplace | shift16 | library | 1.201 | 1.14× | none |  |
| Uniform | shift0 | library | 1.214 | 1.00× | none |  |
| Uniform | shift16 | library | 1.215 | 1.00× | none |  |
| loop-avx | shift0 | backward | 0.081 | 1.30× | 4080 | 1.21× |
| loop-avx | shift0 | buffered | 0.159 | 1.15× | none |  |
| loop-avx | shift0 | forward | 0.068 | 1.57× | 8, 16, 24, 48, 80 | 1.66× |
| loop-avx | shift16 | backward | 0.105 | 1.31× | 4000, 4032, 4064, 4080 | 1.59× |
| loop-avx | shift16 | buffered | 0.181 | 1.86× | none |  |
| loop-avx | shift16 | forward | 0.105 | 1.59× | 48, 64, 80, 128, 192, 256, 384, 512 | 1.92× |
| loop-avx2 | shift0 | backward | 0.081 | 1.30× | 4080 | 1.19× |
| loop-avx2 | shift0 | buffered | 0.159 | 1.14× | none |  |
| loop-avx2 | shift0 | forward | 0.067 | 1.61× | 8, 16, 24, 48, 80, 256, 384 | 1.67× |
| loop-avx2 | shift16 | backward | 0.105 | 1.31× | 4000, 4032, 4064, 4080 | 1.59× |
| loop-avx2 | shift16 | buffered | 0.187 | 1.93× | none |  |
| loop-avx2 | shift16 | forward | 0.105 | 1.58× | 48, 64, 80, 128, 192, 256, 384 | 1.88× |
| loop-base | shift0 | backward | 0.130 | 1.29× | 4000, 4032, 4064 | 1.27× |
| loop-base | shift0 | buffered | 0.209 | 1.19× | none |  |
| loop-base | shift0 | forward | 0.133 | 1.27× | 24, 32, 48, 64, 80, 96, 128, 192, 256 | 1.33× |
| loop-base | shift16 | backward | 0.130 | 1.29× | 4000, 4032, 4064 | 1.27× |
| loop-base | shift16 | buffered | 0.238 | 1.64× | none |  |
| loop-base | shift16 | forward | 0.133 | 1.27× | 24, 32, 48, 64, 80, 96, 128, 192, 256 | 1.33× |

**F1 holds here**: worst library kernel 1.35×, worst forward loop 1.92×, backward 1.59×, through a stack block 1.00×. 1.00× means no slow offset.
**F9 matters for the library's kernels here**: an input and output both 16 bytes off a cache line cost them at most 1.38×; the worst of all is loop-avx2 forward at 1.61×.

## P1 at the worst page spacing, by batch size (F1)

| case | input alignment | n | walk | ns half a page away | slow offsets (bytes) | worst |
|---|---|---|---|---|---|---|
| Gaussian | shift0 | 1024 | library | 0.372 | none |  |
| Gaussian | shift0 | 16384 | library | 0.528 | 32 | 1.20× |
| Gaussian | shift0 | 32768 | library | 0.724 | none |  |
| Gaussian | shift16 | 1024 | library | 0.503 | 16 | 1.17× |
| Gaussian | shift16 | 16384 | library | 0.639 | 16, 32, 64 | 1.24× |
| Gaussian | shift16 | 32768 | library | 0.823 | none |  |
| Laplace | shift0 | 1024 | library | 1.100 | none |  |
| Laplace | shift0 | 16384 | library | 1.239 | none |  |
| Laplace | shift0 | 32768 | library | 1.433 | none |  |
| Laplace | shift16 | 1024 | library | 1.207 | none |  |
| Laplace | shift16 | 16384 | library | 1.331 | none |  |
| Laplace | shift16 | 32768 | library | 1.476 | none |  |
| Uniform | shift0 | 1024 | library | 1.216 | none |  |
| Uniform | shift0 | 16384 | library | 1.188 | none |  |
| Uniform | shift0 | 32768 | library | 1.202 | 16 | 1.57× |
| Uniform | shift16 | 1024 | library | 1.217 | none |  |
| Uniform | shift16 | 16384 | library | 1.189 | 16 | 1.29× |
| Uniform | shift16 | 32768 | library | 1.202 | 16 | 1.38× |
| loop-avx2 | shift0 | 1024 | backward | 0.083 | none |  |
| loop-avx2 | shift0 | 1024 | buffered | 0.161 | none |  |
| loop-avx2 | shift0 | 1024 | forward | 0.069 | 16 | 1.58× |
| loop-avx2 | shift0 | 16384 | backward | 0.155 | 4032 | 1.42× |
| loop-avx2 | shift0 | 16384 | buffered | 0.218 | none |  |
| loop-avx2 | shift0 | 16384 | forward | 0.153 | 16, 64, 96, 128 | 1.23× |
| loop-avx2 | shift0 | 32768 | backward | 0.313 | none |  |
| loop-avx2 | shift0 | 32768 | buffered | 0.359 | none |  |
| loop-avx2 | shift0 | 32768 | forward | 0.305 | none |  |
| loop-avx2 | shift16 | 1024 | backward | 0.106 | 4032 | 1.31× |
| loop-avx2 | shift16 | 1024 | buffered | 0.181 | none |  |
| loop-avx2 | shift16 | 1024 | forward | 0.106 | 64, 128, 256 | 1.27× |
| loop-avx2 | shift16 | 16384 | backward | 0.344 | 4032 | 1.21× |
| loop-avx2 | shift16 | 16384 | buffered | 0.287 | none |  |
| loop-avx2 | shift16 | 16384 | forward | 0.184 | 96 | 1.17× |
| loop-avx2 | shift16 | 32768 | backward | 0.471 | none |  |
| loop-avx2 | shift16 | 32768 | buffered | 0.388 | none |  |
| loop-avx2 | shift16 | 32768 | forward | 0.316 | none |  |

**F1 holds for the library's kernels at the worst of 32 page spacings**: 1.57× (Uniform CDF, n 32768, shift0, 16 bytes past); bare loops: forward 1.58×, backward 1.42×, through a stack block 1.00× (the block against the output only: its page against the input's is not varied). An ordinary buffer pair meets that spacing by chance.

## P2: one long VECTORIZED call against blocks (F2)

| kernel | n | whole, ns | gain from blocks of 1,024 | of 512 | without the calls (ns per call) |
|---|---|---|---|---|---|
| Exponential LogPDF | 1024 | 0.664 |  | 0.90× |  |
| Exponential LogPDF | 4096 | 0.705 | 0.99× | 0.90× | 1.11× (77) |
| Exponential LogPDF | 32768 | 0.904 | 1.05× | 0.98× | 1.13× (61) |
| Exponential LogPDF | 102400 | 0.929 | 1.05× | 0.98× | 1.13× (63) |
| Exponential LogPDF | 512000 | 0.970 | 1.10× | 1.02× | 1.20× (77) |
| Gaussian CDF | 1024 | 9.624 |  | 0.98× |  |
| Gaussian CDF | 4096 | 10.134 | 1.00× | 0.98× | 1.01× (131) |
| Gaussian CDF | 32768 | 10.825 | 1.00× | 0.99× | 1.01× (112) |
| Gaussian CDF | 102400 | 11.001 | 1.02× | 1.01× | 1.03× (125) |
| Gaussian CDF | 512000 | 11.056 | 1.02× | 1.01× | 1.02× (68) |
| Gaussian LogPDF | 1024 | 0.372 |  | 0.83× |  |
| Gaussian LogPDF | 4096 | 0.450 | 1.01× | 0.85× | 1.26× (88) |
| Gaussian LogPDF | 32768 | 0.700 | 1.16× | 1.03× | 1.33× (79) |
| Gaussian LogPDF | 102400 | 0.890 | 1.46× | 1.33× | 1.62× (60) |
| Gaussian LogPDF | 512000 | 0.894 | 1.44× | 1.28× | 1.63× (76) |
| Gaussian PDF | 1024 | 2.245 |  | 0.95× |  |
| Gaussian PDF | 4096 | 2.319 | 1.00× | 0.96× | 1.04× (95) |
| Gaussian PDF | 32768 | 2.562 | 1.03× | 1.00× | 1.07× (84) |
| Gaussian PDF | 102400 | 2.816 | 1.14× | 1.10× | 1.18× (95) |
| Gaussian PDF | 512000 | 2.787 | 1.12× | 1.08× | 1.16× (87) |
| HalfNormal PDF | 1024 | 2.610 |  | 0.96× |  |
| HalfNormal PDF | 4096 | 2.648 | 0.99× | 0.96× | 1.03× (94) |
| HalfNormal PDF | 32768 | 2.861 | 1.01× | 0.98× | 1.05× (94) |
| HalfNormal PDF | 102400 | 3.009 | 1.06× | 1.03× | 1.10× (93) |
| HalfNormal PDF | 512000 | 3.041 | 1.07× | 1.04× | 1.10× (87) |
| Laplace LogPDF | 1024 | 1.119 |  | 0.94× |  |
| Laplace LogPDF | 4096 | 1.156 | 0.96× | 0.92× | 1.01× (57) |
| Laplace LogPDF | 32768 | 1.415 | 1.05× | 1.00× | 1.11× (70) |
| Laplace LogPDF | 102400 | 1.634 | 1.22× | 1.17× | 1.28× (62) |
| Laplace LogPDF | 512000 | 1.653 | 1.23× | 1.17× | 1.30× (77) |
| LogNormal LogPDF | 1024 | 3.380 |  | 0.97× |  |
| LogNormal LogPDF | 4096 | 3.472 | 1.02× | 0.99× | 1.05× (106) |
| LogNormal LogPDF | 32768 | 3.544 | 1.02× | 0.99× | 1.05× (108) |
| LogNormal LogPDF | 102400 | 3.537 | 1.01× | 0.99× | 1.04× (95) |
| LogNormal LogPDF | 512000 | 3.559 | 1.01× | 0.99× | 1.04× (99) |
| Pareto LogPDF | 1024 | 3.189 |  | 0.97× |  |
| Pareto LogPDF | 4096 | 3.180 | 1.00× | 0.97× | 1.02× (84) |
| Pareto LogPDF | 32768 | 3.292 | 1.03× | 1.00× | 1.05× (84) |
| Pareto LogPDF | 102400 | 3.390 | 1.06× | 1.03× | 1.09× (85) |
| Pareto LogPDF | 512000 | 3.405 | 1.06× | 1.03× | 1.09× (85) |
| StudentT LogPDF | 1024 | 3.773 |  | 0.97× |  |
| StudentT LogPDF | 4096 | 3.819 | 1.00× | 0.97× | 1.03× (121) |
| StudentT LogPDF | 32768 | 4.109 | 1.03× | 1.00× | 1.06× (119) |
| StudentT LogPDF | 102400 | 4.429 | 1.11× | 1.08× | 1.14× (118) |
| StudentT LogPDF | 512000 | 4.478 | 1.12× | 1.09× | 1.15× (119) |
| Uniform CDF | 1024 | 1.217 |  | 0.96× |  |
| Uniform CDF | 4096 | 1.193 | 0.98× | 0.94× | 1.02× (46) |
| Uniform CDF | 32768 | 1.200 | 0.98× | 0.94× | 1.03× (57) |
| Uniform CDF | 102400 | 1.200 | 0.98× | 0.94× | 1.03× (56) |
| Uniform CDF | 512000 | 1.205 | 0.98× | 0.94× | 1.02× (52) |

**F2 holds here**: blocks of 1,024 beat the whole call in every pass in 9 cells above 32,768 elements; best Gaussian LogPDF at 102400, 1.46×.
LogNormal already works in blocks and is the control. Each block pays one dispatch, so a library loop would gain more: the last column estimates it from the two block sizes. Read it against the control's; the verdict uses the measured gain.

## P3: how to settle the edges (F3, #361)

| code | inputs | no edges | separate pass | guarded pass | same pass |
|---|---|---|---|---|---|
| Uniform | half-random |  | 4.805 |  |  |
| Uniform | half-sorted |  | 1.168 |  |  |
| Uniform | inside |  | 1.217 |  |  |
| loop-avx | half-random | 0.501 | 4.782 | 5.024 | 0.504 |
| loop-avx | half-sorted | 0.501 | 1.110 | 1.299 | 0.503 |
| loop-avx | inside | 0.501 | 1.182 | 0.700 | 0.504 |
| loop-avx2 | half-random | 0.501 | 0.651 | 0.747 | 0.503 |
| loop-avx2 | half-sorted | 0.501 | 0.651 | 0.747 | 0.503 |
| loop-avx2 | inside | 0.501 | 0.652 | 0.612 | 0.503 |
| loop-base | half-random | 0.503 | 4.771 | 5.023 | 0.532 |
| loop-base | half-sorted | 0.503 | 1.108 | 1.335 | 0.532 |
| loop-base | inside | 0.504 | 1.187 | 0.738 | 0.534 |

**One pass against the separate one**: from 1.29× (loop-avx2, half-random) to 9.49× faster (loop-avx, half-random). **Against the guarded one**: from 1.22× to 9.97× (loop-avx, half-random). ns per element; the Uniform rows are the library's own CDF.

## #353: cost across parameters

| kernel | row it is dispatched on, ns | its cost against that row, by parameters |
|---|---|---|
| Gamma PDF | Gamma 2;1: 5.83 | (2, 1) 1.00×; (0.5, 1) 1.00×; (10, 1) 1.00×; (100, 1) 3.31×; (1e4, 1) 3.31× |
| Gamma LogPDF | Gamma 2;1: 3.96 | (2, 1) 1.00×; (0.5, 1) 1.00×; (10, 1) 1.00×; (100, 1) 4.39×; (1e4, 1) 4.39× |
| Gamma CDF | Gamma 2;1: 273.94 | (2, 1) 0.91×; (0.5, 1) 0.83×; (10, 1) 1.25×; (100, 1) 0.55×; (1e4, 1) 0.55× |
| Beta PDF | Beta 2;5: 10.26 | (2, 5) 0.82×; (0.5, 0.5) 0.82×; (50, 50) 2.70×; (1000, 2000) 2.70× |
| Beta LogPDF | Beta 2;5: 8.18 | (2, 5) 0.80×; (0.5, 0.5) 0.79×; (50, 50) 3.15×; (1000, 2000) 3.15× |
| Beta CDF | Beta 2;5: 650.95 | (2, 5) 1.00×; (0.5, 0.5) 1.45×; (50, 50) 1.12×; (1000, 2000) 1.86× |
| StudentT PDF | StudentT 5: 6.22 | (5) 1.00×; (1) 1.00×; (30) 1.00×; (100) 2.54×; (1e4) 2.54× |
| StudentT LogPDF | StudentT 5: 3.86 | (5) 1.00×; (1) 1.00×; (30) 1.00×; (100) 2.05×; (1e4) 2.06× |
| StudentT CDF | StudentT 5: 114.50 | (5) 1.00×; (1) 1.04×; (30) 1.04×; (100) 1.32×; (1e4) 1.29× |
| FisherF PDF | FisherF 5;10: 40.99 | (5, 10) 0.95×; (100, 200) 2.01× |
| FisherF LogPDF | FisherF 5;10: 32.47 | (5, 10) 0.90×; (100, 200) 2.21× |
| FisherF CDF | FisherF 5;10: 928.25 | (5, 10) 0.84×; (100, 200) 1.34× |
| InverseGamma PDF | InverseGamma 3;2: 27.16 | (3, 2) 1.02×; (50, 60) 1.59× |
| InverseGamma LogPDF | InverseGamma 3;2: 21.69 | (3, 2) 1.06×; (50, 60) 1.75× |
| InverseGamma CDF | InverseGamma 3;2: 285.98 | (3, 2) 1.13×; (50, 60) 0.77× |
| Poisson PDF | Poisson 3.5: 21.88 | (3.5) 1.01×; (0.5) 0.48×; (50) 2.19×; (5000) 2.19× |
| Poisson LogPDF | Poisson 3.5: 11.18 | (3.5) 0.99×; (0.5) 0.97×; (50) 3.34×; (5000) 3.34× |
| Poisson CDF | Poisson 3.5: 307.52 | (3.5) 0.92×; (0.5) 0.92×; (50) 0.47×; (5000) 0.47× |
| Binomial PDF | Binomial 20;0.5: 100.95 | (20, 0.5) 1.00×; (1, 0.5) 0.22×; (2, 0.5) 0.33×; (5, 0.5) 0.40×; (200, 0.5) 0.89×; (10000, 0.5) 0.89× |
| Binomial LogPDF | Binomial 20;0.5: 85.20 | (20, 0.5) 1.00×; (1, 0.5) 0.19×; (2, 0.5) 0.28×; (5, 0.5) 0.30×; (200, 0.5) 0.88×; (10000, 0.5) 0.88× |
| Binomial CDF | Binomial 20;0.5: 668.93 | (20, 0.5) 1.00×; (1, 0.5) 0.01×; (2, 0.5) 0.91×; (5, 0.5) 0.78×; (200, 0.5) 1.81×; (10000, 0.5) 1.81× |
| NegBinomial PDF | NegBinomial 5;0.5: 46.31 | (5, 0.5) 1.00×; (1, 0.5) 0.85×; (1.5, 0.5) 1.31×; (100, 0.5) 2.17× |
| NegBinomial LogPDF | NegBinomial 5;0.5: 34.12 | (5, 0.5) 1.00×; (1, 0.5) 0.96×; (1.5, 0.5) 1.51×; (100, 0.5) 2.45× |
| NegBinomial CDF | NegBinomial 5;0.5: 652.03 | (5, 0.5) 1.00×; (1, 0.5) 0.03×; (1.5, 0.5) 1.23×; (100, 0.5) 1.82× |
| Bernoulli PDF | Binomial 20;0.5: 100.95 | (0.5) 0.22× |
| Bernoulli LogPDF | Binomial 20;0.5: 85.20 | (0.5) 0.19× |
| Bernoulli CDF | Binomial 20;0.5: 668.93 | (0.5) 0.01× |
| Geometric PDF | NegBinomial 5;0.5: 46.31 | (0.5) 0.85×; (0.01) 2.12× |
| Geometric LogPDF | NegBinomial 5;0.5: 34.12 | (0.5) 0.96×; (0.01) 2.42× |
| Geometric CDF | NegBinomial 5;0.5: 652.03 | (0.5) 0.03×; (0.01) 0.04× |
| VonMises PDF | VonMises 0;2: 6.26 | (0, 2) 1.00×; (0, 0.1) 1.00×; (0, 50) 1.00×; (0, 1000) 1.00× |
| VonMises LogPDF | VonMises 0;2: 3.68 | (0, 2) 1.00×; (0, 0.1) 1.00×; (0, 50) 1.00×; (0, 1000) 1.00× |
| VonMises CDF | VonMises 0;2: 217.05 | (0, 2) 0.87×; (0, 0.1) 0.87×; (0, 50) 1.05×; (0, 1000) 1.05× |
| Gaussian PDF | Gaussian 0;1: 2.26 | (0, 1) 1.00×; (0.7, 1.9) 1.04× |
| Gaussian LogPDF | Gaussian 0;1: 0.39 | (0, 1) 1.00×; (0.7, 1.9) 1.24× |
| Gaussian CDF | Gaussian 0;1: 9.66 | (0, 1) 1.00×; (0.7, 1.9) 1.10× |
| Uniform PDF | Uniform 0;1: 0.43 | (0, 1) 1.01×; (0.4, 3.1) 1.01× |
| Uniform LogPDF | Uniform 0;1: 0.49 | (0, 1) 1.00×; (0.4, 3.1) 1.00× |
| Uniform CDF | Uniform 0;1: 4.96 | (0, 1) 0.24×; (0.4, 3.1) 0.24× |
| Exponential PDF | Exponential 1: 2.58 | (1) 1.00×; (1.7) 1.00× |
| Exponential LogPDF | Exponential 1: 0.74 | (1) 1.00×; (1.7) 1.00× |
| Exponential CDF | Exponential 1: 10.79 | (1) 1.00×; (1.7) 1.00× |
| LogNormal PDF | LogNormal 0;1: 5.35 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| LogNormal LogPDF | LogNormal 0;1: 3.46 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| LogNormal CDF | LogNormal 0;1: 12.62 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| Weibull PDF | Weibull 2;1: 8.70 | (2, 1) 1.00×; (1, 1) 1.02×; (1.6, 1) 1.00× |
| Weibull LogPDF | Weibull 2;1: 6.76 | (2, 1) 1.00×; (1, 1) 1.04×; (1.6, 1) 1.00× |
| Weibull CDF | Weibull 2;1: 13.72 | (2, 1) 1.00×; (1, 1) 1.00×; (1.6, 1) 1.00× |
| TruncatedNormal PDF | TruncatedNormal 0;1;-2;2: 5.27 | (0, 1, -2, 2) 0.67×; (0, 1, 4, 6) 0.67× |
| TruncatedNormal LogPDF | TruncatedNormal 0;1;-2;2: 3.43 | (0, 1, -2, 2) 0.49×; (0, 1, 4, 6) 0.49× |
| TruncatedNormal CDF | TruncatedNormal 0;1;-2;2: 29.86 | (0, 1, -2, 2) 1.07×; (0, 1, 4, 6) 1.48× |

**42 parameter points cost more than 2× or less than 1/2 of the row they are dispatched on**: Gamma(100, 1) PDF 3.31×, Gamma(1e4, 1) PDF 3.31×, Gamma(100, 1) LogPDF 4.39×, Gamma(1e4, 1) LogPDF 4.39×, Beta(50, 50) PDF 2.70×, Beta(1000, 2000) PDF 2.70×, Beta(50, 50) LogPDF 3.15×, Beta(1000, 2000) LogPDF 3.15×, StudentT(100) PDF 2.54×, StudentT(1e4) PDF 2.54×, StudentT(100) LogPDF 2.05×, StudentT(1e4) LogPDF 2.06×, FisherF(100, 200) PDF 2.01×, FisherF(100, 200) LogPDF 2.21×, Poisson(0.5) PDF 0.48×, Poisson(50) PDF 2.19×, Poisson(5000) PDF 2.19×, Poisson(50) LogPDF 3.34×, Poisson(5000) LogPDF 3.34×, Poisson(50) CDF 0.47×, Poisson(5000) CDF 0.47×, Binomial(1, 0.5) PDF 0.22×, Binomial(2, 0.5) PDF 0.33×, Binomial(5, 0.5) PDF 0.40×, Binomial(1, 0.5) LogPDF 0.19×, Binomial(2, 0.5) LogPDF 0.28×, Binomial(5, 0.5) LogPDF 0.30×, Binomial(1, 0.5) CDF 0.01×, NegBinomial(100, 0.5) PDF 2.17×, NegBinomial(100, 0.5) LogPDF 2.45×, NegBinomial(1, 0.5) CDF 0.03×, Bernoulli(0.5) PDF 0.22×, Bernoulli(0.5) LogPDF 0.19×, Bernoulli(0.5) CDF 0.01×, Geometric(0.01) PDF 2.12×, Geometric(0.01) LogPDF 2.42×, Geometric(0.5) CDF 0.03×, Geometric(0.01) CDF 0.04×, Uniform(0, 1) CDF 0.24×, Uniform(0.4, 3.1) CDF 0.24×, TruncatedNormal(0, 1, -2, 2) LogPDF 0.49×, TruncatedNormal(0, 1, 4, 6) LogPDF 0.49×.

## Is the run steady?

| mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| alias (without buffered) | 684 | 3 | 9 (1%) |
| blocking | 140 | 3 | 0 (0%) |
| fixup | 42 | 5 | 0 (0%) |
| pages (controls) | 324 | 5 | 38 (12%) |
| params | 207 | 3 | 0 (0%) |

- `alias_1`: clock pin (end): 7 spinners, level 1.26025 ns/step (tol 1.5%), 912 pinned cells, 265 retakes, 30 off the level after 3 tries; throughput level 0.33789 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 265 waits for the level, 493.5 s in all, 0 timed out (60 s)
- `alias_2`: clock pin (end): 7 spinners, level 1.26050 ns/step (tol 1.5%), 912 pinned cells, 252 retakes, 31 off the level after 3 tries; throughput level 0.33813 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 252 waits for the level, 442.0 s in all, 0 timed out (60 s)
- `alias_4`: clock pin (end): 7 spinners, level 1.26050 ns/step (tol 1.5%), 912 pinned cells, 276 retakes, 30 off the level after 3 tries; throughput level 0.33813 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 276 waits for the level, 508.0 s in all, 0 timed out (60 s)
- `blocking_3`: clock pin (end): 7 spinners, level 1.26025 ns/step (tol 1.5%), 140 pinned cells, 46 retakes, 8 off the level after 3 tries; throughput level 0.33838 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 46 waits for the level, 94.5 s in all, 0 timed out (60 s)
- `blocking_4`: clock pin (end): 7 spinners, level 1.26025 ns/step (tol 1.5%), 140 pinned cells, 47 retakes, 6 off the level after 3 tries; throughput level 0.33838 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 46 waits for the level, 82.5 s in all, 0 timed out (60 s)
- `blocking_5`: clock pin (end): 7 spinners, level 1.26050 ns/step (tol 1.5%), 140 pinned cells, 51 retakes, 7 off the level after 3 tries; throughput level 0.33813 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 51 waits for the level, 95.5 s in all, 0 timed out (60 s)
- `fixup_1`: clock pin (end): 7 spinners, level 1.26050 ns/step (tol 1.5%), 42 pinned cells, 2 retakes, 0 off the level after 3 tries; throughput level 0.33813 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 2 waits for the level, 3.0 s in all, 0 timed out (60 s)
- `fixup_2`: clock pin (end): 7 spinners, level 1.26025 ns/step (tol 1.5%), 42 pinned cells, 1 retakes, 0 off the level after 3 tries; throughput level 0.33813 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 1 waits for the level, 1.5 s in all, 0 timed out (60 s)
- `fixup_3`: clock pin (end): 7 spinners, level 1.26050 ns/step (tol 1.5%), 42 pinned cells, 3 retakes, 0 off the level after 3 tries; throughput level 0.33838 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 3 waits for the level, 6.0 s in all, 0 timed out (60 s)
- `fixup_4`: clock pin (end): 7 spinners, level 1.26025 ns/step (tol 1.5%), 42 pinned cells, 4 retakes, 0 off the level after 3 tries; throughput level 0.33862 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 4 waits for the level, 7.5 s in all, 0 timed out (60 s)
- `fixup_5`: clock pin (end): 7 spinners, level 1.26025 ns/step (tol 1.5%), 42 pinned cells, 10 retakes, 0 off the level after 3 tries; throughput level 0.33813 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 10 waits for the level, 17.5 s in all, 0 timed out (60 s)
- `pages_1`: clock pin (end): 7 spinners, level 1.26050 ns/step (tol 1.5%), 648 pinned cells, 146 retakes, 16 off the level after 3 tries; throughput level 0.33813 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 141 waits for the level, 260.0 s in all, 0 timed out (60 s)
- `pages_2`: clock pin (end): 7 spinners, level 1.26025 ns/step (tol 1.5%), 648 pinned cells, 155 retakes, 19 off the level after 3 tries; throughput level 0.33813 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 151 waits for the level, 274.0 s in all, 0 timed out (60 s)
- `pages_3`: clock pin (end): 7 spinners, level 1.26025 ns/step (tol 1.5%), 648 pinned cells, 174 retakes, 28 off the level after 3 tries; throughput level 0.33813 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 171 waits for the level, 318.0 s in all, 0 timed out (60 s)
- `pages_4`: clock pin (end): 7 spinners, level 1.26025 ns/step (tol 1.5%), 648 pinned cells, 170 retakes, 23 off the level after 3 tries; throughput level 0.33813 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 165 waits for the level, 294.5 s in all, 0 timed out (60 s)
- `pages_5`: clock pin (end): 7 spinners, level 1.26025 ns/step (tol 1.5%), 648 pinned cells, 167 retakes, 28 off the level after 3 tries; throughput level 0.33838 ns/step; 1 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 163 waits for the level, 295.5 s in all, 0 timed out (60 s)
- `params_1`: clock pin (end): 7 spinners, level 1.26050 ns/step (tol 1.5%), 207 pinned cells, 31 retakes, 3 off the level after 3 tries; throughput level 0.33838 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 31 waits for the level, 57.5 s in all, 0 timed out (60 s)
- `params_3`: clock pin (end): 7 spinners, level 1.26050 ns/step (tol 1.5%), 207 pinned cells, 53 retakes, 4 off the level after 3 tries; throughput level 0.33838 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 53 waits for the level, 103.5 s in all, 0 timed out (60 s)
- `params_5`: clock pin (end): 7 spinners, level 1.26050 ns/step (tol 1.5%), 207 pinned cells, 42 retakes, 4 off the level after 3 tries; throughput level 0.33813 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 42 waits for the level, 90.5 s in all, 0 timed out (60 s)
