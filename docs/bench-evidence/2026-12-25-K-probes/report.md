# Placement probes, machine K, 2026-12-25 14:34

Commit `feb6675b`, tier AVX2, 5 passes, gate load 2.0, macOS-13.7.8-x86_64-i386-64bit-Mach-O.

## P1: output a little past the input, modulo 4 KiB (F1, F9)

| case | input alignment | walk | ns away from an alias | misalignment alone, worst ÷ best | slow offsets (bytes) | worst |
|---|---|---|---|---|---|---|
| Gaussian | shift0 | library | 0.416 | 1.38× | none |  |
| Gaussian | shift16 | library | 0.574 | 1.38× | 16, 48, 80 | 1.34× |
| Laplace | shift0 | library | 1.212 | 1.14× | none |  |
| Laplace | shift16 | library | 1.333 | 1.14× | none |  |
| Uniform | shift0 | library | 1.383 | 1.01× | none |  |
| Uniform | shift16 | library | 1.384 | 1.01× | none |  |
| loop-avx | shift0 | backward | 0.078 | 1.56× | 4080 | 1.73× |
| loop-avx | shift0 | buffered | 0.167 | 1.27× | none |  |
| loop-avx | shift0 | forward | 0.077 | 1.57× | 8, 16, 24, 48, 80 | 1.59× |
| loop-avx | shift16 | backward | 0.121 | 1.54× | 4000, 4032, 4064, 4080 | 1.83× |
| loop-avx | shift16 | buffered | 0.226 | 5.28× | none |  |
| loop-avx | shift16 | forward | 0.120 | 1.56× | 8, 24, 32, 48, 64, 80, 128, 192, 256, 384, 512 | 1.89× |
| loop-avx2 | shift0 | backward | 0.078 | 1.55× | 4080 | 1.49× |
| loop-avx2 | shift0 | buffered | 0.167 | 1.26× | none |  |
| loop-avx2 | shift0 | forward | 0.077 | 1.56× | 8, 16, 24, 48, 80, 192 | 1.61× |
| loop-avx2 | shift16 | backward | 0.121 | 9.78× | 4000, 4032, 4064, 4080 | 1.89× |
| loop-avx2 | shift16 | buffered | 0.207 | 2.12× | none |  |
| loop-avx2 | shift16 | forward | 0.120 | 1.56× | 8, 24, 32, 48, 64, 80, 128, 192, 256, 384, 512 | 1.89× |
| loop-base | shift0 | backward | 0.152 | 1.30× | 4000, 4032, 4064 | 1.35× |
| loop-base | shift0 | buffered | 0.236 | 1.26× | none |  |
| loop-base | shift0 | forward | 0.153 | 1.27× | 16, 24, 32, 48, 64, 80, 96, 128, 192, 256 | 1.44× |
| loop-base | shift16 | backward | 0.152 | 1.27× | 4000, 4032, 4064 | 1.35× |
| loop-base | shift16 | buffered | 0.273 | 1.65× | none |  |
| loop-base | shift16 | forward | 0.153 | 1.27× | 16, 24, 32, 48, 64, 80, 96, 128, 192, 256 | 1.44× |

**F1 holds here**: worst library kernel 1.34×, worst forward loop 1.89×, backward 1.89×, through a stack block 1.00×. 1.00× means no slow offset.
**F9 matters for the library's kernels here**: an input and output both 16 bytes off a cache line cost them at most 1.38×; the worst of all is loop-avx2 forward at 1.56×.

## P1 at the worst page spacing, by batch size (F1)

| case | input alignment | n | walk | ns half a page away | slow offsets (bytes) | worst |
|---|---|---|---|---|---|---|
| Gaussian | shift0 | 1024 | library | 0.419 | none |  |
| Gaussian | shift0 | 16384 | library | 0.565 | 32 | 1.27× |
| Gaussian | shift0 | 32768 | library | 0.793 | 16, 32 | 1.30× |
| Gaussian | shift16 | 1024 | library | 0.576 | 16 | 1.17× |
| Gaussian | shift16 | 16384 | library | 0.726 | none |  |
| Gaussian | shift16 | 32768 | library | 0.901 | 16, 32 | 1.27× |
| Laplace | shift0 | 1024 | library | 1.209 | none |  |
| Laplace | shift0 | 16384 | library | 1.373 | none |  |
| Laplace | shift0 | 32768 | library | 1.539 | none |  |
| Laplace | shift16 | 1024 | library | 1.337 | none |  |
| Laplace | shift16 | 16384 | library | 1.477 | none |  |
| Laplace | shift16 | 32768 | library | 1.597 | none |  |
| Uniform | shift0 | 1024 | library | 1.390 | none |  |
| Uniform | shift0 | 16384 | library | 1.349 | 32 | 1.17× |
| Uniform | shift0 | 32768 | library | 1.357 | 16, 32 | 1.57× |
| Uniform | shift16 | 1024 | library | 1.387 | none |  |
| Uniform | shift16 | 16384 | library | 1.352 | 32 | 1.16× |
| Uniform | shift16 | 32768 | library | 1.359 | 16, 32 | 1.57× |
| loop-avx2 | shift0 | 1024 | backward | 0.078 | 4032 | 1.17× |
| loop-avx2 | shift0 | 1024 | buffered | 0.171 | none |  |
| loop-avx2 | shift0 | 1024 | forward | 0.078 | 16, 96 | 1.48× |
| loop-avx2 | shift0 | 16384 | backward | 0.177 | 4032 | 1.81× |
| loop-avx2 | shift0 | 16384 | buffered | 0.243 | none |  |
| loop-avx2 | shift0 | 16384 | forward | 0.174 | 32, 64, 96, 128 | 1.22× |
| loop-avx2 | shift0 | 32768 | backward | 0.343 | none |  |
| loop-avx2 | shift0 | 32768 | buffered | 0.384 | none |  |
| loop-avx2 | shift0 | 32768 | forward | 0.331 | none |  |
| loop-avx2 | shift16 | 1024 | backward | 0.122 | 4032 | 1.32× |
| loop-avx2 | shift16 | 1024 | buffered | 0.209 | none |  |
| loop-avx2 | shift16 | 1024 | forward | 0.121 | 128, 256 | 1.27× |
| loop-avx2 | shift16 | 16384 | backward | 0.392 | 4032 | 1.39× |
| loop-avx2 | shift16 | 16384 | buffered | 0.309 | none |  |
| loop-avx2 | shift16 | 16384 | forward | 0.208 | 64, 96, 128 | 1.39× |
| loop-avx2 | shift16 | 32768 | backward | 0.524 | none |  |
| loop-avx2 | shift16 | 32768 | buffered | 0.419 | none |  |
| loop-avx2 | shift16 | 32768 | forward | 0.335 | none |  |

**F1 holds for the library's kernels at the worst of 32 page spacings**: 1.57× (Uniform CDF, n 32768, shift0, 16 bytes past); bare loops: forward 1.48×, backward 1.81×, through a stack block 1.00× (the block against the output only: its page against the input's is not varied). An ordinary buffer pair meets that spacing by chance.

## P2: one long VECTORIZED call against blocks (F2)

| kernel | n | whole, ns | gain from blocks of 1,024 | of 512 | without the calls (ns per call) |
|---|---|---|---|---|---|
| Exponential LogPDF | 1024 | 0.575 |  | 0.86× |  |
| Exponential LogPDF | 4096 | 0.654 | 0.98× | 0.89× | 1.08× (66) |
| Exponential LogPDF | 32768 | 0.881 | 1.07× | 1.02× | 1.13× (45) |
| Exponential LogPDF | 102400 | 0.920 | 1.12× | 1.06× | 1.20× (52) |
| Exponential LogPDF | 512000 | 1.243 | 1.32× | 1.23× | 1.41× (64) |
| Gaussian CDF | 1024 | 13.941 |  | 0.98× |  |
| Gaussian CDF | 4096 | 14.533 | 1.00× | 0.99× | 1.01× (163) |
| Gaussian CDF | 32768 | 15.309 | 1.00× | 0.99× | 1.01× (161) |
| Gaussian CDF | 102400 | 15.502 | 1.02× | 1.01× | 1.03× (156) |
| Gaussian CDF | 512000 | 15.814 | 1.02× | 1.01× | 1.03× (143) |
| Gaussian LogPDF | 1024 | 0.417 |  | 0.79× |  |
| Gaussian LogPDF | 4096 | 0.522 | 1.03× | 0.88× | 1.23× (85) |
| Gaussian LogPDF | 32768 | 0.776 | 1.17× | 1.05× | 1.32× (80) |
| Gaussian LogPDF | 102400 | 0.988 | 1.48× | 1.35× | 1.65× (68) |
| Gaussian LogPDF | 512000 | 1.106 | 1.35× | 1.24× | 1.49× (76) |
| Gaussian PDF | 1024 | 2.562 |  | 0.95× |  |
| Gaussian PDF | 4096 | 2.659 | 1.00× | 0.96× | 1.04× (105) |
| Gaussian PDF | 32768 | 2.899 | 1.03× | 1.00× | 1.07× (96) |
| Gaussian PDF | 102400 | 3.110 | 1.11× | 1.07× | 1.15× (101) |
| Gaussian PDF | 512000 | 3.267 | 1.11× | 1.06× | 1.16× (136) |
| HalfNormal PDF | 1024 | 2.834 |  | 0.96× |  |
| HalfNormal PDF | 4096 | 2.881 | 0.99× | 0.96× | 1.03× (100) |
| HalfNormal PDF | 32768 | 3.127 | 1.02× | 1.00× | 1.05× (82) |
| HalfNormal PDF | 102400 | 3.264 | 1.07× | 1.04× | 1.10× (87) |
| HalfNormal PDF | 512000 | 3.576 | 1.12× | 1.08× | 1.15× (99) |
| Laplace LogPDF | 1024 | 1.206 |  | 0.94× |  |
| Laplace LogPDF | 4096 | 1.281 | 0.97× | 0.94× | 1.01× (50) |
| Laplace LogPDF | 32768 | 1.535 | 1.05× | 1.02× | 1.09× (51) |
| Laplace LogPDF | 102400 | 1.746 | 1.19× | 1.16× | 1.24× (49) |
| Laplace LogPDF | 512000 | 2.061 | 1.28× | 1.24× | 1.33× (54) |
| LogNormal LogPDF | 1024 | 3.989 |  | 0.96× |  |
| LogNormal LogPDF | 4096 | 4.058 | 1.01× | 0.98× | 1.04× (121) |
| LogNormal LogPDF | 32768 | 4.121 | 1.01× | 0.98× | 1.04× (124) |
| LogNormal LogPDF | 102400 | 4.118 | 1.01× | 0.98× | 1.04× (119) |
| LogNormal LogPDF | 512000 | 4.241 | 1.01× | 0.98× | 1.03× (111) |
| Pareto LogPDF | 1024 | 3.609 |  | 0.97× |  |
| Pareto LogPDF | 4096 | 3.602 | 1.00× | 0.97× | 1.02× (94) |
| Pareto LogPDF | 32768 | 3.732 | 1.03× | 1.01× | 1.06× (87) |
| Pareto LogPDF | 102400 | 3.838 | 1.06× | 1.04× | 1.09× (87) |
| Pareto LogPDF | 512000 | 4.078 | 1.11× | 1.08× | 1.13× (86) |
| StudentT LogPDF | 1024 | 4.485 |  | 0.97× |  |
| StudentT LogPDF | 4096 | 4.531 | 0.99× | 0.96× | 1.02× (139) |
| StudentT LogPDF | 32768 | 4.833 | 1.03× | 1.00× | 1.06× (136) |
| StudentT LogPDF | 102400 | 5.139 | 1.09× | 1.06× | 1.13× (144) |
| StudentT LogPDF | 512000 | 5.442 | 1.11× | 1.09× | 1.14× (129) |
| Uniform CDF | 1024 | 1.386 |  | 0.96× |  |
| Uniform CDF | 4096 | 1.354 | 0.98× | 0.95× | 1.01× (46) |
| Uniform CDF | 32768 | 1.358 | 0.98× | 0.95× | 1.01× (47) |
| Uniform CDF | 102400 | 1.358 | 0.98× | 0.95× | 1.01× (49) |
| Uniform CDF | 512000 | 1.410 | 0.98× | 0.94× | 1.01× (55) |

**F2 holds here**: blocks of 1,024 beat the whole call in every pass in 11 cells above 32,768 elements; best Gaussian LogPDF at 102400, 1.48×.
LogNormal already works in blocks and is the control. Each block pays one dispatch, so a library loop would gain more: the last column estimates it from the two block sizes. Read it against the control's; the verdict uses the measured gain.

## P3: how to settle the edges (F3, #361)

| code | inputs | no edges | separate pass | guarded pass | same pass |
|---|---|---|---|---|---|
| Uniform | half-random |  | 5.391 |  |  |
| Uniform | half-sorted |  | 1.417 |  |  |
| Uniform | inside |  | 1.387 |  |  |
| loop-avx | half-random | 0.573 | 5.421 | 5.715 | 0.576 |
| loop-avx | half-sorted | 0.573 | 1.268 | 1.485 | 0.576 |
| loop-avx | inside | 0.573 | 1.351 | 0.801 | 0.576 |
| loop-avx2 | half-random | 0.573 | 0.789 | 0.898 | 0.576 |
| loop-avx2 | half-sorted | 0.573 | 0.789 | 0.898 | 0.576 |
| loop-avx2 | inside | 0.573 | 0.789 | 0.694 | 0.576 |
| loop-base | half-random | 0.574 | 5.420 | 5.744 | 0.602 |
| loop-base | half-sorted | 0.574 | 1.270 | 1.529 | 0.602 |
| loop-base | inside | 0.574 | 1.356 | 0.845 | 0.602 |

**One pass against the separate one**: from 1.37× (loop-avx2, half-sorted) to 9.40× faster (loop-avx, half-random). **Against the guarded one**: from 1.20× to 9.91× (loop-avx, half-random). ns per element; the Uniform rows are the library's own CDF.

## #353: cost across parameters

| kernel | row it is dispatched on, ns | its cost against that row, by parameters |
|---|---|---|
| Gamma PDF | Gamma 2;1: 6.81 | (2, 1) 1.00×; (0.5, 1) 1.00×; (10, 1) 1.00×; (100, 1) 3.13×; (1e4, 1) 3.13× |
| Gamma LogPDF | Gamma 2;1: 4.60 | (2, 1) 1.00×; (0.5, 1) 1.00×; (10, 1) 1.00×; (100, 1) 4.15×; (1e4, 1) 4.15× |
| Gamma CDF | Gamma 2;1: 320.54 | (2, 1) 0.91×; (0.5, 1) 0.81×; (10, 1) 1.24×; (100, 1) 0.54×; (1e4, 1) 0.54× |
| Beta PDF | Beta 2;5: 11.42 | (2, 5) 0.85×; (0.5, 0.5) 0.85×; (50, 50) 2.75×; (1000, 2000) 2.74× |
| Beta LogPDF | Beta 2;5: 9.27 | (2, 5) 0.82×; (0.5, 0.5) 0.82×; (50, 50) 3.15×; (1000, 2000) 3.15× |
| Beta CDF | Beta 2;5: 744.12 | (2, 5) 1.00×; (0.5, 0.5) 1.45×; (50, 50) 1.13×; (1000, 2000) 1.82× |
| StudentT PDF | StudentT 5: 6.78 | (5) 1.00×; (1) 1.00×; (30) 1.00×; (100) 2.63×; (1e4) 2.62× |
| StudentT LogPDF | StudentT 5: 4.57 | (5) 1.00×; (1) 1.00×; (30) 1.00×; (100) 1.91×; (1e4) 1.92× |
| StudentT CDF | StudentT 5: 128.05 | (5) 1.00×; (1) 1.05×; (30) 1.04×; (100) 1.31×; (1e4) 1.28× |
| FisherF PDF | FisherF 5;10: 45.10 | (5, 10) 0.93×; (100, 200) 2.04× |
| FisherF LogPDF | FisherF 5;10: 36.63 | (5, 10) 0.89×; (100, 200) 2.18× |
| FisherF CDF | FisherF 5;10: 1061.22 | (5, 10) 0.84×; (100, 200) 1.31× |
| InverseGamma PDF | InverseGamma 3;2: 28.63 | (3, 2) 1.04×; (50, 60) 1.68× |
| InverseGamma LogPDF | InverseGamma 3;2: 22.88 | (3, 2) 1.05×; (50, 60) 1.80× |
| InverseGamma CDF | InverseGamma 3;2: 328.74 | (3, 2) 1.14×; (50, 60) 0.77× |
| Poisson PDF | Poisson 3.5: 24.17 | (3.5) 1.01×; (0.5) 0.49×; (50) 2.15×; (5000) 2.15× |
| Poisson LogPDF | Poisson 3.5: 12.85 | (3.5) 0.99×; (0.5) 1.04×; (50) 3.12×; (5000) 3.12× |
| Poisson CDF | Poisson 3.5: 353.51 | (3.5) 0.92×; (0.5) 0.90×; (50) 0.47×; (5000) 0.47× |
| Binomial PDF | Binomial 20;0.5: 115.05 | (20, 0.5) 1.00×; (1, 0.5) 0.22×; (2, 0.5) 0.32×; (5, 0.5) 0.38×; (200, 0.5) 0.88×; (10000, 0.5) 0.88× |
| Binomial LogPDF | Binomial 20;0.5: 96.89 | (20, 0.5) 1.00×; (1, 0.5) 0.19×; (2, 0.5) 0.28×; (5, 0.5) 0.29×; (200, 0.5) 0.87×; (10000, 0.5) 0.87× |
| Binomial CDF | Binomial 20;0.5: 771.95 | (20, 0.5) 1.00×; (1, 0.5) 0.01×; (2, 0.5) 0.90×; (5, 0.5) 0.78×; (200, 0.5) 1.76×; (10000, 0.5) 1.76× |
| NegBinomial PDF | NegBinomial 5;0.5: 54.19 | (5, 0.5) 1.00×; (1, 0.5) 0.85×; (1.5, 0.5) 1.30×; (100, 0.5) 2.10× |
| NegBinomial LogPDF | NegBinomial 5;0.5: 39.66 | (5, 0.5) 1.00×; (1, 0.5) 0.95×; (1.5, 0.5) 1.49×; (100, 0.5) 2.38× |
| NegBinomial CDF | NegBinomial 5;0.5: 749.61 | (5, 0.5) 1.00×; (1, 0.5) 0.03×; (1.5, 0.5) 1.23×; (100, 0.5) 1.77× |
| Bernoulli PDF | Binomial 20;0.5: 115.05 | (0.5) 0.22× |
| Bernoulli LogPDF | Binomial 20;0.5: 96.89 | (0.5) 0.19× |
| Bernoulli CDF | Binomial 20;0.5: 771.95 | (0.5) 0.01× |
| Geometric PDF | NegBinomial 5;0.5: 54.19 | (0.5) 0.85×; (0.01) 2.05× |
| Geometric LogPDF | NegBinomial 5;0.5: 39.66 | (0.5) 0.95×; (0.01) 2.34× |
| Geometric CDF | NegBinomial 5;0.5: 749.61 | (0.5) 0.03×; (0.01) 0.04× |
| VonMises PDF | VonMises 0;2: 6.98 | (0, 2) 1.00×; (0, 0.1) 1.00×; (0, 50) 1.00×; (0, 1000) 1.00× |
| VonMises LogPDF | VonMises 0;2: 4.06 | (0, 2) 1.00×; (0, 0.1) 1.00×; (0, 50) 1.00×; (0, 1000) 1.00× |
| VonMises CDF | VonMises 0;2: 240.64 | (0, 2) 0.87×; (0, 0.1) 0.86×; (0, 50) 1.06×; (0, 1000) 1.06× |
| Gaussian PDF | Gaussian 0;1: 2.57 | (0, 1) 1.00×; (0.7, 1.9) 1.04× |
| Gaussian LogPDF | Gaussian 0;1: 0.43 | (0, 1) 1.01×; (0.7, 1.9) 1.28× |
| Gaussian CDF | Gaussian 0;1: 10.97 | (0, 1) 1.00×; (0.7, 1.9) 1.10× |
| Uniform PDF | Uniform 0;1: 0.49 | (0, 1) 1.00×; (0.4, 3.1) 1.00× |
| Uniform LogPDF | Uniform 0;1: 0.56 | (0, 1) 1.00×; (0.4, 3.1) 1.00× |
| Uniform CDF | Uniform 0;1: 5.65 | (0, 1) 0.24×; (0.4, 3.1) 0.24× |
| Exponential PDF | Exponential 1: 2.79 | (1) 1.00×; (1.7) 1.00× |
| Exponential LogPDF | Exponential 1: 0.69 | (1) 1.00×; (1.7) 1.00× |
| Exponential CDF | Exponential 1: 12.42 | (1) 1.00×; (1.7) 1.00× |
| LogNormal PDF | LogNormal 0;1: 6.22 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| LogNormal LogPDF | LogNormal 0;1: 4.09 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| LogNormal CDF | LogNormal 0;1: 14.47 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| Weibull PDF | Weibull 2;1: 8.55 | (2, 1) 1.00×; (1, 1) 1.24×; (1.6, 1) 1.00× |
| Weibull LogPDF | Weibull 2;1: 6.39 | (2, 1) 1.00×; (1, 1) 1.00×; (1.6, 1) 1.00× |
| Weibull CDF | Weibull 2;1: 15.30 | (2, 1) 1.00×; (1, 1) 1.00×; (1.6, 1) 1.00× |
| TruncatedNormal PDF | TruncatedNormal 0;1;-2;2: 6.04 | (0, 1, -2, 2) 0.67×; (0, 1, 4, 6) 0.67× |
| TruncatedNormal LogPDF | TruncatedNormal 0;1;-2;2: 3.89 | (0, 1, -2, 2) 0.50×; (0, 1, 4, 6) 0.50× |
| TruncatedNormal CDF | TruncatedNormal 0;1;-2;2: 33.82 | (0, 1, -2, 2) 1.07×; (0, 1, 4, 6) 1.50× |

**40 parameter points cost more than 2× or less than 1/2 of the row they are dispatched on**: Gamma(100, 1) PDF 3.13×, Gamma(1e4, 1) PDF 3.13×, Gamma(100, 1) LogPDF 4.15×, Gamma(1e4, 1) LogPDF 4.15×, Beta(50, 50) PDF 2.75×, Beta(1000, 2000) PDF 2.74×, Beta(50, 50) LogPDF 3.15×, Beta(1000, 2000) LogPDF 3.15×, StudentT(100) PDF 2.63×, StudentT(1e4) PDF 2.62×, FisherF(100, 200) PDF 2.04×, FisherF(100, 200) LogPDF 2.18×, Poisson(0.5) PDF 0.49×, Poisson(50) PDF 2.15×, Poisson(5000) PDF 2.15×, Poisson(50) LogPDF 3.12×, Poisson(5000) LogPDF 3.12×, Poisson(50) CDF 0.47×, Poisson(5000) CDF 0.47×, Binomial(1, 0.5) PDF 0.22×, Binomial(2, 0.5) PDF 0.32×, Binomial(5, 0.5) PDF 0.38×, Binomial(1, 0.5) LogPDF 0.19×, Binomial(2, 0.5) LogPDF 0.28×, Binomial(5, 0.5) LogPDF 0.29×, Binomial(1, 0.5) CDF 0.01×, NegBinomial(100, 0.5) PDF 2.10×, NegBinomial(100, 0.5) LogPDF 2.38×, NegBinomial(1, 0.5) CDF 0.03×, Bernoulli(0.5) PDF 0.22×, Bernoulli(0.5) LogPDF 0.19×, Bernoulli(0.5) CDF 0.01×, Geometric(0.01) PDF 2.05×, Geometric(0.01) LogPDF 2.34×, Geometric(0.5) CDF 0.03×, Geometric(0.01) CDF 0.04×, Uniform(0, 1) CDF 0.24×, Uniform(0.4, 3.1) CDF 0.24×, TruncatedNormal(0, 1, -2, 2) LogPDF 0.50×, TruncatedNormal(0, 1, 4, 6) LogPDF 0.50×.

## Is the run steady?

| mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| alias (without buffered) | 684 | 5 | 611 (89%) |
| blocking | 140 | 5 | 0 (0%) |
| fixup | 42 | 5 | 0 (0%) |
| pages (controls) | 324 | 5 | 58 (18%) |
| params | 207 | 5 | 123 (59%) |

- `alias_1`: clock pin (start): stood down, 18% of held level samples off the level (1.44092 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `alias_1`: clock pin (end): stood down, 18% of held level samples off the level (1.44092 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `alias_1`: clock pin (end): off; 912 single-threaded cells, 13 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `alias_2`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 912 pinned cells, 108 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 1 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 61 waits for the level, 102.0 s in all, 0 timed out (60 s)
- `alias_3`: clock pin (start): stood down, 10% of held level samples off the level (1.44067 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `alias_3`: clock pin (end): stood down, 10% of held level samples off the level (1.44067 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `alias_3`: clock pin (end): off; 912 single-threaded cells, 9 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `alias_4`: clock pin (end): 3 spinners, level 1.44067 ns/step (tol 1.5%), 912 pinned cells, 94 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 2 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 66 waits for the level, 122.5 s in all, 0 timed out (60 s)
- `alias_5`: clock pin (end): 3 spinners, level 1.44067 ns/step (tol 1.5%), 912 pinned cells, 91 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 1 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 61 waits for the level, 108.5 s in all, 0 timed out (60 s)
- `blocking_1`: clock pin (end): 3 spinners, level 1.44067 ns/step (tol 1.5%), 140 pinned cells, 14 retakes, 1 off the level after 3 tries; throughput level 0.38647 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 11 waits for the level, 21.0 s in all, 0 timed out (60 s)
- `blocking_2`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 140 pinned cells, 29 retakes, 0 off the level after 3 tries; throughput level 0.38623 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 28 waits for the level, 54.0 s in all, 0 timed out (60 s)
- `blocking_3`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 140 pinned cells, 12 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 11 waits for the level, 16.5 s in all, 0 timed out (60 s)
- `blocking_4`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 140 pinned cells, 10 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 8 waits for the level, 12.5 s in all, 0 timed out (60 s)
- `blocking_5`: clock pin (end): 3 spinners, level 1.44067 ns/step (tol 1.5%), 140 pinned cells, 11 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 9 waits for the level, 16.5 s in all, 0 timed out (60 s)
- `fixup_1`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 42 pinned cells, 3 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 3 waits for the level, 8.5 s in all, 0 timed out (60 s)
- `fixup_2`: clock pin (end): 3 spinners, level 1.44067 ns/step (tol 1.5%), 42 pinned cells, 5 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 5 waits for the level, 8.5 s in all, 0 timed out (60 s)
- `fixup_3`: clock pin (end): 3 spinners, level 1.44067 ns/step (tol 1.5%), 42 pinned cells, 3 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 2 waits for the level, 3.0 s in all, 0 timed out (60 s)
- `fixup_4`: clock pin (end): 3 spinners, level 1.44092 ns/step (tol 1.5%), 42 pinned cells, 4 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 4 waits for the level, 7.0 s in all, 0 timed out (60 s)
- `fixup_5`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 42 pinned cells, 2 retakes, 0 off the level after 3 tries; throughput level 0.38623 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 2 waits for the level, 3.0 s in all, 0 timed out (60 s)
- `pages_1`: clock pin (end): 3 spinners, level 1.44067 ns/step (tol 1.5%), 648 pinned cells, 94 retakes, 0 off the level after 3 tries; throughput level 0.38623 ns/step; 4 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 56 waits for the level, 93.5 s in all, 0 timed out (60 s)
- `pages_2`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 648 pinned cells, 115 retakes, 1 off the level after 3 tries; throughput level 0.38647 ns/step; 2 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 68 waits for the level, 116.5 s in all, 0 timed out (60 s)
- `pages_3`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 648 pinned cells, 85 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 3 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 43 waits for the level, 72.0 s in all, 0 timed out (60 s)
- `pages_4`: clock pin (end): 3 spinners, level 1.44067 ns/step (tol 1.5%), 648 pinned cells, 90 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 2 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 52 waits for the level, 97.5 s in all, 0 timed out (60 s)
- `pages_5`: clock pin (end): 3 spinners, level 1.44067 ns/step (tol 1.5%), 648 pinned cells, 76 retakes, 1 off the level after 3 tries; throughput level 0.38647 ns/step; 5 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 40 waits for the level, 75.5 s in all, 0 timed out (60 s)
- `params_1`: clock pin (end): 3 spinners, level 1.44067 ns/step (tol 1.5%), 207 pinned cells, 12 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 11 waits for the level, 18.0 s in all, 0 timed out (60 s)
- `params_2`: clock pin (start): stood down, 18% of held level samples off the level (1.44116 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `params_2`: clock pin (end): stood down, 18% of held level samples off the level (1.44116 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `params_2`: clock pin (end): off; 207 single-threaded cells, 3 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `params_3`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 207 pinned cells, 14 retakes, 0 off the level after 3 tries; throughput level 0.38623 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 14 waits for the level, 23.0 s in all, 0 timed out (60 s)
- `params_4`: clock pin (end): 3 spinners, level 1.44067 ns/step (tol 1.5%), 207 pinned cells, 27 retakes, 1 off the level after 3 tries; throughput level 0.38647 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 24 waits for the level, 36.0 s in all, 0 timed out (60 s)
- `params_5`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 207 pinned cells, 18 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 17 waits for the level, 30.0 s in all, 0 timed out (60 s)
