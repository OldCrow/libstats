# Placement probes, machine I, 2026-12-26 11:19

Commit `dd5615ea`, tier AVX, 5 passes, gate load 0.3, Linux-7.0.0-56-generic-x86_64-with-glibc2.39.

## P1: output a little past the input, modulo 4 KiB (F1, F9)

| case | input alignment | walk | ns away from an alias | misalignment alone, worst ÷ best | slow offsets (bytes) | worst |
|---|---|---|---|---|---|---|
| Gaussian | shift0 | library | 0.698 | 2.18× | 24 | 1.97× |
| Gaussian | shift16 | library | 1.230 | 2.15× | 24 | 1.93× |
| Laplace | shift0 | library | 1.974 | 1.31× | 24 | 1.56× |
| Laplace | shift16 | library | 2.349 | 1.31× | 24 | 1.55× |
| Uniform | shift0 | library | 2.954 | 1.00× | none |  |
| Uniform | shift16 | library | 2.954 | 1.00× | none |  |
| loop-avx | shift0 | backward | 0.150 | 2.20× | 4000, 4032, 4064, 4080 | 1.28× |
| loop-avx | shift0 | buffered | 0.345 | 1.55× | none |  |
| loop-avx | shift0 | forward | 0.151 | 2.21× | 16, 24, 32, 48, 64, 80, 96, 128, 192, 256 | 5.34× |
| loop-avx | shift16 | backward | 0.269 | 1.99× | 4000, 4032, 4080 | 1.20× |
| loop-avx | shift16 | buffered | 0.498 | 1.53× | none |  |
| loop-avx | shift16 | forward | 0.271 | 2.04× | 16, 24, 48, 80, 192 | 5.11× |
| loop-base | shift0 | backward | 0.154 | 1.42× | 4000, 4032, 4064, 4080 | 1.36× |
| loop-base | shift0 | buffered | 0.471 | 1.03× | none |  |
| loop-base | shift0 | forward | 0.295 | 1.00× | 24 | 1.15× |
| loop-base | shift16 | backward | 0.154 | 1.42× | 4000, 4032, 4064, 4080 | 1.35× |
| loop-base | shift16 | buffered | 0.649 | 1.38× | none |  |
| loop-base | shift16 | forward | 0.295 | 1.00× | 24 | 1.15× |

**F1 holds here**: worst library kernel 1.97×, worst forward loop 5.34×, backward 1.36×, through a stack block 1.00×. 1.00× means no slow offset.
**F9 matters for the library's kernels here**: an input and output both 16 bytes off a cache line cost them at most 1.76×; the worst of all is loop-avx backward at 1.80×.

## P1 at the worst page spacing, by batch size (F1)

| case | input alignment | n | walk | ns half a page away | slow offsets (bytes) | worst |
|---|---|---|---|---|---|---|
| Gaussian | shift0 | 1024 | library | 0.705 | none |  |
| Gaussian | shift0 | 16384 | library | 1.262 | none |  |
| Gaussian | shift0 | 32768 | library | 1.486 | none |  |
| Gaussian | shift16 | 1024 | library | 1.231 | none |  |
| Gaussian | shift16 | 16384 | library | 1.721 | none |  |
| Gaussian | shift16 | 32768 | library | 1.894 | none |  |
| Laplace | shift0 | 1024 | library | 1.982 | none |  |
| Laplace | shift0 | 16384 | library | 2.399 | none |  |
| Laplace | shift0 | 32768 | library | 2.574 | none |  |
| Laplace | shift16 | 1024 | library | 2.355 | none |  |
| Laplace | shift16 | 16384 | library | 2.717 | none |  |
| Laplace | shift16 | 32768 | library | 2.877 | none |  |
| Uniform | shift0 | 1024 | library | 2.961 | none |  |
| Uniform | shift0 | 16384 | library | 2.935 | none |  |
| Uniform | shift0 | 32768 | library | 2.937 | none |  |
| Uniform | shift16 | 1024 | library | 2.961 | none |  |
| Uniform | shift16 | 16384 | library | 2.935 | none |  |
| Uniform | shift16 | 32768 | library | 2.937 | none |  |
| loop-avx | shift0 | 1024 | backward | 0.153 | 4032 | 1.26× |
| loop-avx | shift0 | 1024 | buffered | 0.345 | none |  |
| loop-avx | shift0 | 1024 | forward | 0.154 | 16, 32, 64, 96, 128, 256 | 1.28× |
| loop-avx | shift0 | 16384 | backward | 0.378 | none |  |
| loop-avx | shift0 | 16384 | buffered | 0.486 | none |  |
| loop-avx | shift0 | 16384 | forward | 0.378 | none |  |
| loop-avx | shift0 | 32768 | backward | 0.498 | none |  |
| loop-avx | shift0 | 32768 | buffered | 0.589 | none |  |
| loop-avx | shift0 | 32768 | forward | 0.497 | none |  |
| loop-avx | shift16 | 1024 | backward | 0.272 | 4032 | 1.16× |
| loop-avx | shift16 | 1024 | buffered | 0.500 | none |  |
| loop-avx | shift16 | 1024 | forward | 0.274 | 16, 32, 256 | 1.17× |
| loop-avx | shift16 | 16384 | backward | 0.763 | none |  |
| loop-avx | shift16 | 16384 | buffered | 0.615 | none |  |
| loop-avx | shift16 | 16384 | forward | 0.481 | none |  |
| loop-avx | shift16 | 32768 | backward | 0.860 | none |  |
| loop-avx | shift16 | 32768 | buffered | 0.705 | none |  |
| loop-avx | shift16 | 32768 | forward | 0.571 | none |  |

**F1 does not show for the library's kernels at the worst of 32 page spacings**: 1.00×; bare loops: forward 1.28×, backward 1.26×, through a stack block 1.00× (the block against the output only: its page against the input's is not varied). An ordinary buffer pair meets that spacing by chance.

## P2: one long VECTORIZED call against blocks (F2)

| kernel | n | whole, ns | gain from blocks of 1,024 | of 512 | without the calls (ns per call) |
|---|---|---|---|---|---|
| Exponential LogPDF | 1024 | 0.952 |  | 0.90× |  |
| Exponential LogPDF | 4096 | 1.135 | 1.00× | 0.94× | 1.08× (80) |
| Exponential LogPDF | 32768 | 1.363 | 1.06× | 0.99× | 1.13× (86) |
| Exponential LogPDF | 102400 | 1.427 | 1.10× | 1.03× | 1.18× (85) |
| Exponential LogPDF | 512000 | 1.882 | 1.25× | 1.14× | 1.38× (146) |
| Gaussian CDF | 1024 | 14.723 |  | 0.99× |  |
| Gaussian CDF | 4096 | 15.649 | 1.01× | 1.00× | 1.02× (156) |
| Gaussian CDF | 32768 | 16.702 | 1.02× | 1.01× | 1.03× (117) |
| Gaussian CDF | 102400 | 16.828 | 1.03× | 1.02× | 1.04× (132) |
| Gaussian CDF | 512000 | 17.267 | 1.04× | 1.04× | 1.05× (111) |
| Gaussian LogPDF | 1024 | 0.696 |  | 0.84× |  |
| Gaussian LogPDF | 4096 | 1.086 | 1.24× | 1.11× | 1.41× (106) |
| Gaussian LogPDF | 32768 | 1.476 | 1.43× | 1.30× | 1.60× (108) |
| Gaussian LogPDF | 102400 | 1.665 | 1.61× | 1.46× | 1.78× (104) |
| Gaussian LogPDF | 512000 | 1.931 | 1.52× | 1.37× | 1.70× (139) |
| Gaussian PDF | 1024 | 4.636 |  | 0.96× |  |
| Gaussian PDF | 4096 | 5.024 | 1.04× | 1.01× | 1.08× (147) |
| Gaussian PDF | 32768 | 5.377 | 1.08× | 1.05× | 1.11× (149) |
| Gaussian PDF | 102400 | 5.588 | 1.12× | 1.09× | 1.15× (146) |
| Gaussian PDF | 512000 | 5.837 | 1.13× | 1.09× | 1.17× (184) |
| HalfNormal PDF | 1024 | 5.068 |  | 0.97× |  |
| HalfNormal PDF | 4096 | 5.336 | 1.01× | 0.98× | 1.03× (145) |
| HalfNormal PDF | 32768 | 5.632 | 1.03× | 1.01× | 1.06× (151) |
| HalfNormal PDF | 102400 | 5.764 | 1.06× | 1.03× | 1.09× (151) |
| HalfNormal PDF | 512000 | 6.169 | 1.10× | 1.07× | 1.13× (165) |
| Laplace LogPDF | 1024 | 1.977 |  | 0.94× |  |
| Laplace LogPDF | 4096 | 2.131 | 0.99× | 0.95× | 1.04× (97) |
| Laplace LogPDF | 32768 | 2.552 | 1.11× | 1.08× | 1.15× (75) |
| Laplace LogPDF | 102400 | 2.770 | 1.20× | 1.17× | 1.24× (73) |
| Laplace LogPDF | 512000 | 3.267 | 1.31× | 1.27× | 1.34× (64) |
| LogNormal LogPDF | 1024 | 6.995 |  | 0.97× |  |
| LogNormal LogPDF | 4096 | 7.202 | 1.02× | 0.99× | 1.06× (215) |
| LogNormal LogPDF | 32768 | 7.240 | 1.02× | 0.99× | 1.05× (198) |
| LogNormal LogPDF | 102400 | 7.246 | 1.02× | 0.99× | 1.05× (199) |
| LogNormal LogPDF | 512000 | 7.427 | 1.02× | 1.00× | 1.05× (207) |
| Pareto LogPDF | 1024 | 6.468 |  | 0.98× |  |
| Pareto LogPDF | 4096 | 6.515 | 1.01× | 0.99× | 1.02× (126) |
| Pareto LogPDF | 32768 | 6.706 | 1.03× | 1.01× | 1.05× (127) |
| Pareto LogPDF | 102400 | 6.804 | 1.05× | 1.03× | 1.07× (127) |
| Pareto LogPDF | 512000 | 7.168 | 1.10× | 1.08× | 1.12× (132) |
| StudentT LogPDF | 1024 | 7.837 |  | 0.97× |  |
| StudentT LogPDF | 4096 | 8.120 | 1.01× | 0.98× | 1.03× (172) |
| StudentT LogPDF | 32768 | 8.657 | 1.05× | 1.03× | 1.07× (158) |
| StudentT LogPDF | 102400 | 8.918 | 1.09× | 1.06× | 1.11× (161) |
| StudentT LogPDF | 512000 | 9.422 | 1.12× | 1.10× | 1.15× (212) |
| Uniform CDF | 1024 | 2.955 |  | 0.99× |  |
| Uniform CDF | 4096 | 2.936 | 0.99× | 0.98× | 1.00× (27) |
| Uniform CDF | 32768 | 2.935 | 0.99× | 0.98× | 1.00× (30) |
| Uniform CDF | 102400 | 2.935 | 0.99× | 0.98× | 1.00× (30) |
| Uniform CDF | 512000 | 2.975 | 1.00× | 0.98× | 1.01× (41) |

**F2 holds here**: blocks of 1,024 beat the whole call in every pass in 10 cells above 32,768 elements; best Gaussian LogPDF at 102400, 1.61×.
LogNormal already works in blocks and is the control. Each block pays one dispatch, so a library loop would gain more: the last column estimates it from the two block sizes. Read it against the control's; the verdict uses the measured gain.

## P4: caller's buffers against the kernel's scratch (F4, F10)

| kernel | typical ns | slow positions | worst | at (bytes) |
|---|---|---|---|---|
| Cauchy LogPDF | 10.089 | 0 of 64 |  |  |
| Gamma LogPDF | 8.291 | 0 of 64 |  |  |
| Gaussian LogPDF | 1.085 | 0 of 64 |  |  |
| Gumbel LogPDF | 6.452 | 0 of 64 |  |  |
| LogNormal CDF | 18.143 | 0 of 64 |  |  |
| LogNormal LogPDF | 7.197 | 0 of 64 |  |  |
| Logistic LogPDF | 12.307 | 0 of 64 |  |  |
| Weibull PDF | 16.234 | 0 of 64 |  |  |

**F4 does not show here**: no kernel with a scratch buffer has a slow position.

## #353: cost across parameters

| kernel | row it is dispatched on, ns | its cost against that row, by parameters |
|---|---|---|
| Gamma PDF | Gamma 2;1: 12.20 | (2, 1) 1.00×; (0.5, 1) 1.00×; (10, 1) 1.00×; (100, 1) 3.65×; (1e4, 1) 3.65× |
| Gamma LogPDF | Gamma 2;1: 8.29 | (2, 1) 1.00×; (0.5, 1) 1.00×; (10, 1) 1.00×; (100, 1) 4.90×; (1e4, 1) 4.90× |
| Gamma CDF | Gamma 2;1: 822.56 | (2, 1) 0.97×; (0.5, 1) 0.84×; (10, 1) 1.33×; (100, 1) 0.72×; (1e4, 1) 0.72× |
| Beta PDF | Beta 2;5: 19.95 | (2, 5) 0.86×; (0.5, 0.5) 0.86×; (50, 50) 2.13×; (1000, 2000) 2.40× |
| Beta LogPDF | Beta 2;5: 14.85 | (2, 5) 0.89×; (0.5, 0.5) 0.89×; (50, 50) 2.60×; (1000, 2000) 2.97× |
| Beta CDF | Beta 2;5: 1881.74 | (2, 5) 1.01×; (0.5, 0.5) 1.65×; (50, 50) 1.34×; (1000, 2000) 2.44× |
| StudentT PDF | StudentT 5: 12.42 | (5) 1.00×; (1) 1.00×; (30) 1.00×; (100) 2.36×; (1e4) 2.35× |
| StudentT LogPDF | StudentT 5: 8.18 | (5) 1.00×; (1) 1.00×; (30) 1.00×; (100) 1.36×; (1e4) 1.36× |
| StudentT CDF | StudentT 5: 230.75 | (5) 1.00×; (1) 1.01×; (30) 1.04×; (100) 1.20×; (1e4) 1.18× |
| FisherF PDF | FisherF 5;10: 63.77 | (5, 10) 0.94×; (100, 200) 2.02× |
| FisherF LogPDF | FisherF 5;10: 50.06 | (5, 10) 0.92×; (100, 200) 2.34× |
| FisherF CDF | FisherF 5;10: 2971.89 | (5, 10) 0.78×; (100, 200) 1.56× |
| InverseGamma PDF | InverseGamma 3;2: 67.68 | (3, 2) 1.00×; (50, 60) 1.93× |
| InverseGamma LogPDF | InverseGamma 3;2: 57.55 | (3, 2) 1.00×; (50, 60) 2.10× |
| InverseGamma CDF | InverseGamma 3;2: 794.61 | (3, 2) 1.15×; (50, 60) 0.91× |
| Poisson PDF | Poisson 3.5: 35.33 | (3.5) 1.02×; (0.5) 0.59×; (50) 2.16×; (5000) 2.17× |
| Poisson LogPDF | Poisson 3.5: 20.43 | (3.5) 1.01×; (0.5) 0.79×; (50) 3.28×; (5000) 3.29× |
| Poisson CDF | Poisson 3.5: 904.46 | (3.5) 0.95×; (0.5) 0.92×; (50) 0.63×; (5000) 0.63× |
| Binomial PDF | Binomial 20;0.5: 159.91 | (20, 0.5) 1.00×; (1, 0.5) 0.19×; (2, 0.5) 0.26×; (5, 0.5) 0.30×; (200, 0.5) 0.93×; (10000, 0.5) 0.93× |
| Binomial LogPDF | Binomial 20;0.5: 142.30 | (20, 0.5) 1.00×; (1, 0.5) 0.13×; (2, 0.5) 0.20×; (5, 0.5) 0.24×; (200, 0.5) 0.92×; (10000, 0.5) 0.92× |
| Binomial CDF | Binomial 20;0.5: 2271.56 | (20, 0.5) 1.00×; (1, 0.5) 0.00×; (2, 0.5) 0.91×; (5, 0.5) 0.78×; (200, 0.5) 2.04×; (10000, 0.5) 2.04× |
| NegBinomial PDF | NegBinomial 5;0.5: 69.11 | (5, 0.5) 1.00×; (1, 0.5) 0.82×; (1.5, 0.5) 1.14×; (100, 0.5) 2.43× |
| NegBinomial LogPDF | NegBinomial 5;0.5: 58.76 | (5, 0.5) 1.00×; (1, 0.5) 0.72×; (1.5, 0.5) 1.14×; (100, 0.5) 2.46× |
| NegBinomial CDF | NegBinomial 5;0.5: 2194.29 | (5, 0.5) 1.00×; (1, 0.5) 0.02×; (1.5, 0.5) 1.26×; (100, 0.5) 2.05× |
| Bernoulli PDF | Binomial 20;0.5: 159.91 | (0.5) 0.19× |
| Bernoulli LogPDF | Binomial 20;0.5: 142.30 | (0.5) 0.13× |
| Bernoulli CDF | Binomial 20;0.5: 2271.56 | (0.5) 0.00× |
| Geometric PDF | NegBinomial 5;0.5: 69.11 | (0.5) 0.82×; (0.01) 2.13× |
| Geometric LogPDF | NegBinomial 5;0.5: 58.76 | (0.5) 0.72×; (0.01) 2.15× |
| Geometric CDF | NegBinomial 5;0.5: 2194.29 | (0.5) 0.02×; (0.01) 0.02× |
| VonMises PDF | VonMises 0;2: 11.95 | (0, 2) 1.00×; (0, 0.1) 1.00×; (0, 50) 1.00×; (0, 1000) 1.00× |
| VonMises LogPDF | VonMises 0;2: 6.88 | (0, 2) 1.00×; (0, 0.1) 1.00×; (0, 50) 1.00×; (0, 1000) 1.00× |
| VonMises CDF | VonMises 0;2: 397.61 | (0, 2) 0.86×; (0, 0.1) 0.85×; (0, 50) 1.05×; (0, 1000) 1.05× |
| Gaussian PDF | Gaussian 0;1: 4.84 | (0, 1) 1.00×; (0.7, 1.9) 1.05× |
| Gaussian LogPDF | Gaussian 0;1: 0.91 | (0, 1) 1.00×; (0.7, 1.9) 1.25× |
| Gaussian CDF | Gaussian 0;1: 12.53 | (0, 1) 1.00×; (0.7, 1.9) 1.30× |
| Uniform PDF | Uniform 0;1: 0.90 | (0, 1) 1.00×; (0.4, 3.1) 1.00× |
| Uniform LogPDF | Uniform 0;1: 1.17 | (0, 1) 1.00×; (0.4, 3.1) 1.00× |
| Uniform CDF | Uniform 0;1: 5.94 | (0, 1) 0.36×; (0.4, 3.1) 0.50× |
| Exponential PDF | Exponential 1: 5.05 | (1) 1.00×; (1.7) 1.00× |
| Exponential LogPDF | Exponential 1: 1.19 | (1) 1.00×; (1.7) 1.00× |
| Exponential CDF | Exponential 1: 14.99 | (1) 1.00×; (1.7) 1.00× |
| LogNormal PDF | LogNormal 0;1: 11.17 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| LogNormal LogPDF | LogNormal 0;1: 7.20 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| LogNormal CDF | LogNormal 0;1: 18.55 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| Weibull PDF | Weibull 2;1: 16.16 | (2, 1) 1.00×; (1, 1) 0.99×; (1.6, 1) 1.00× |
| Weibull LogPDF | Weibull 2;1: 12.72 | (2, 1) 1.00×; (1, 1) 0.94×; (1.6, 1) 1.00× |
| Weibull CDF | Weibull 2;1: 24.12 | (2, 1) 1.00×; (1, 1) 1.00×; (1.6, 1) 1.00× |
| TruncatedNormal PDF | TruncatedNormal 0;1;-2;2: 9.76 | (0, 1, -2, 2) 0.81×; (0, 1, 4, 6) 0.81× |
| TruncatedNormal LogPDF | TruncatedNormal 0;1;-2;2: 5.60 | (0, 1, -2, 2) 0.72×; (0, 1, 4, 6) 0.72× |
| TruncatedNormal CDF | TruncatedNormal 0;1;-2;2: 38.26 | (0, 1, -2, 2) 1.08×; (0, 1, 4, 6) 1.83× |

**40 parameter points cost more than 2× or less than 1/2 of the row they are dispatched on**: Gamma(100, 1) PDF 3.65×, Gamma(1e4, 1) PDF 3.65×, Gamma(100, 1) LogPDF 4.90×, Gamma(1e4, 1) LogPDF 4.90×, Beta(50, 50) PDF 2.13×, Beta(1000, 2000) PDF 2.40×, Beta(50, 50) LogPDF 2.60×, Beta(1000, 2000) LogPDF 2.97×, Beta(1000, 2000) CDF 2.44×, StudentT(100) PDF 2.36×, StudentT(1e4) PDF 2.35×, FisherF(100, 200) PDF 2.02×, FisherF(100, 200) LogPDF 2.34×, InverseGamma(50, 60) LogPDF 2.10×, Poisson(50) PDF 2.16×, Poisson(5000) PDF 2.17×, Poisson(50) LogPDF 3.28×, Poisson(5000) LogPDF 3.29×, Binomial(1, 0.5) PDF 0.19×, Binomial(2, 0.5) PDF 0.26×, Binomial(5, 0.5) PDF 0.30×, Binomial(1, 0.5) LogPDF 0.13×, Binomial(2, 0.5) LogPDF 0.20×, Binomial(5, 0.5) LogPDF 0.24×, Binomial(1, 0.5) CDF 0.00×, Binomial(200, 0.5) CDF 2.04×, Binomial(10000, 0.5) CDF 2.04×, NegBinomial(100, 0.5) PDF 2.43×, NegBinomial(100, 0.5) LogPDF 2.46×, NegBinomial(1, 0.5) CDF 0.02×, NegBinomial(100, 0.5) CDF 2.05×, Bernoulli(0.5) PDF 0.19×, Bernoulli(0.5) LogPDF 0.13×, Bernoulli(0.5) CDF 0.00×, Geometric(0.01) PDF 2.13×, Geometric(0.01) LogPDF 2.15×, Geometric(0.5) CDF 0.02×, Geometric(0.01) CDF 0.02×, Uniform(0, 1) CDF 0.36×, Uniform(0.4, 3.1) CDF 0.50×.

## Is the run steady?

| mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| alias (without buffered) | 532 | 5 | 10 (2%) |
| blocking | 140 | 5 | 0 (0%) |
| pages (controls) | 324 | 5 | 8 (2%) |
| params | 207 | 5 | 10 (5%) |
| scratch | 512 | 5 | 5 (1%) |

- `alias_1`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 684 pinned cells, 2 retakes, 0 off the level after 3 tries; throughput level 0.59033 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 2 waits for the level, 3.0 s in all, 0 timed out (60 s)
- `alias_2`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 684 pinned cells, 8 retakes, 0 off the level after 3 tries; throughput level 0.59106 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 8 waits for the level, 12.0 s in all, 0 timed out (60 s)
- `alias_3`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 684 pinned cells, 3 retakes, 0 off the level after 3 tries; throughput level 0.59106 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 3 waits for the level, 4.5 s in all, 0 timed out (60 s)
- `alias_4`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 684 pinned cells, 2 retakes, 0 off the level after 3 tries; throughput level 0.59106 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 2 waits for the level, 3.0 s in all, 0 timed out (60 s)
- `alias_5`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 684 pinned cells, 1 retakes, 0 off the level after 3 tries; throughput level 0.59106 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 1 waits for the level, 1.5 s in all, 0 timed out (60 s)
- `blocking_1`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 140 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.59131 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `blocking_2`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 140 pinned cells, 2 retakes, 0 off the level after 3 tries; throughput level 0.59082 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 2 waits for the level, 3.0 s in all, 0 timed out (60 s)
- `blocking_3`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 140 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.59106 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `blocking_4`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 140 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.59229 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `blocking_5`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 140 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.59082 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `pages_1`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 648 pinned cells, 1 retakes, 0 off the level after 3 tries; throughput level 0.59204 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 1 waits for the level, 1.5 s in all, 0 timed out (60 s)
- `pages_2`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 648 pinned cells, 4 retakes, 0 off the level after 3 tries; throughput level 0.59082 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 4 waits for the level, 6.0 s in all, 0 timed out (60 s)
- `pages_3`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 648 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.59106 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `pages_4`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 648 pinned cells, 1 retakes, 0 off the level after 3 tries; throughput level 0.59204 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 1 waits for the level, 1.5 s in all, 0 timed out (60 s)
- `pages_5`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 648 pinned cells, 2 retakes, 0 off the level after 3 tries; throughput level 0.59106 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 2 waits for the level, 3.0 s in all, 0 timed out (60 s)
- `params_1`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 207 pinned cells, 3 retakes, 0 off the level after 3 tries; throughput level 0.59106 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 2 waits for the level, 3.0 s in all, 0 timed out (60 s)
- `params_2`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 207 pinned cells, 4 retakes, 0 off the level after 3 tries; throughput level 0.59131 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 4 waits for the level, 6.0 s in all, 0 timed out (60 s)
- `params_3`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 207 pinned cells, 2 retakes, 0 off the level after 3 tries; throughput level 0.59106 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 2 waits for the level, 3.5 s in all, 0 timed out (60 s)
- `params_4`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 207 pinned cells, 2 retakes, 0 off the level after 3 tries; throughput level 0.59253 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 2 waits for the level, 3.0 s in all, 0 timed out (60 s)
- `params_5`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 207 pinned cells, 3 retakes, 0 off the level after 3 tries; throughput level 0.59106 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 3 waits for the level, 4.5 s in all, 0 timed out (60 s)
- `scratch_1`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 512 pinned cells, 3 retakes, 0 off the level after 3 tries; throughput level 0.59106 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 3 waits for the level, 4.5 s in all, 0 timed out (60 s)
- `scratch_2`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 512 pinned cells, 4 retakes, 0 off the level after 3 tries; throughput level 0.59229 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 4 waits for the level, 6.0 s in all, 0 timed out (60 s)
- `scratch_3`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 512 pinned cells, 4 retakes, 0 off the level after 3 tries; throughput level 0.59082 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 4 waits for the level, 6.0 s in all, 0 timed out (60 s)
- `scratch_4`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 512 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.59204 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
- `scratch_5`: clock pin (end): 3 spinners, level 1.43628 ns/step (tol 1.5%), 512 pinned cells, 0 retakes, 0 off the level after 3 tries; throughput level 0.59082 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 0 waits for the level, 0.0 s in all, 0 timed out (60 s)
