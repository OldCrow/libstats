# Placement probes, machine K, 2026-12-25 16:28

Commit `feb6675b`, tier AVX2, 5 passes, gate load 2.0, macOS-13.7.8-x86_64-i386-64bit-Mach-O.

## P1: output a little past the input, modulo 4 KiB (F1, F9)

| case | input alignment | walk | ns away from an alias | misalignment alone, worst ÷ best | slow offsets (bytes) | worst |
|---|---|---|---|---|---|---|
| Gaussian | shift0 | library | 0.394 | 1.55× | none |  |
| Gaussian | shift16 | library | 0.545 | 1.52× | 16, 48, 80 | 1.34× |
| Laplace | shift0 | library | 1.205 | 1.27× | none |  |
| Laplace | shift16 | library | 1.239 | 1.23× | none |  |
| Uniform | shift0 | library | 1.303 | 1.27× | none |  |
| Uniform | shift16 | library | 1.306 | 1.12× | 24 | 1.68× |
| loop-avx | shift0 | backward | 0.078 | 1.66× | 4032, 4080 | 1.57× |
| loop-avx | shift0 | buffered | 0.163 | 1.39× | none |  |
| loop-avx | shift0 | forward | 0.074 | 1.66× | 8, 16, 24, 48, 80 | 1.58× |
| loop-avx | shift16 | backward | 0.110 | 10.52× | 4000, 4032, 4064, 4080 | 1.89× |
| loop-avx | shift16 | buffered | 0.206 | 2.29× | none |  |
| loop-avx | shift16 | forward | 0.114 | 1.67× | 8, 24, 32, 48, 64, 80, 128, 192, 256, 384, 512 | 1.89× |
| loop-avx2 | shift0 | backward | 0.074 | 1.73× | 4080 | 1.49× |
| loop-avx2 | shift0 | buffered | 0.158 | 1.41× | none |  |
| loop-avx2 | shift0 | forward | 0.075 | 1.74× | 8, 16, 24, 48, 80, 192, 384, 512 | 1.56× |
| loop-avx2 | shift16 | backward | 0.121 | 1.72× | 4000, 4032, 4064, 4080 | 1.88× |
| loop-avx2 | shift16 | buffered | 0.207 | 2.11× | none |  |
| loop-avx2 | shift16 | forward | 0.114 | 1.67× | 8, 24, 32, 48, 64, 80, 128, 192, 256, 384, 512 | 1.89× |
| loop-base | shift0 | backward | 0.143 | 1.41× | 4000, 4032, 4064 | 1.35× |
| loop-base | shift0 | buffered | 0.224 | 1.30× | none |  |
| loop-base | shift0 | forward | 0.144 | 1.33× | 16, 24, 32, 48, 64, 80, 96, 128, 192, 256 | 1.38× |
| loop-base | shift16 | backward | 0.143 | 1.28× | 4000, 4032, 4064 | 1.35× |
| loop-base | shift16 | buffered | 0.247 | 1.73× | none |  |
| loop-base | shift16 | forward | 0.144 | 1.41× | 16, 24, 32, 48, 64, 80, 96, 128, 192, 256 | 1.37× |

**F1 holds here**: worst library kernel 1.68×, worst forward loop 1.89×, backward 1.89×, through a stack block 1.00×. 1.00× means no slow offset.
**F9 matters for the library's kernels here**: an input and output both 16 bytes off a cache line cost them at most 1.46×; the worst of all is loop-avx2 backward at 1.64×.

## P1 at the worst page spacing, by batch size (F1)

| case | input alignment | n | walk | ns half a page away | slow offsets (bytes) | worst |
|---|---|---|---|---|---|---|
| Gaussian | shift0 | 1024 | library | 0.417 | none |  |
| Gaussian | shift0 | 16384 | library | 0.565 | 32 | 1.48× |
| Gaussian | shift0 | 32768 | library | 0.785 | none |  |
| Gaussian | shift16 | 1024 | library | 0.576 | 16, 96 | 1.33× |
| Gaussian | shift16 | 16384 | library | 0.726 | 32 | 1.41× |
| Gaussian | shift16 | 32768 | library | 0.900 | 32 | 1.17× |
| Laplace | shift0 | 1024 | library | 1.210 | none |  |
| Laplace | shift0 | 16384 | library | 1.372 | none |  |
| Laplace | shift0 | 32768 | library | 1.534 | 16 | 1.20× |
| Laplace | shift16 | 1024 | library | 1.335 | none |  |
| Laplace | shift16 | 16384 | library | 1.475 | none |  |
| Laplace | shift16 | 32768 | library | 1.596 | none |  |
| Uniform | shift0 | 1024 | library | 1.388 | none |  |
| Uniform | shift0 | 16384 | library | 1.349 | 32 | 1.29× |
| Uniform | shift0 | 32768 | library | 1.357 | 16, 32 | 1.19× |
| Uniform | shift16 | 1024 | library | 1.389 | none |  |
| Uniform | shift16 | 16384 | library | 1.352 | 32 | 1.29× |
| Uniform | shift16 | 32768 | library | 1.359 | 16 | 1.19× |
| loop-avx2 | shift0 | 1024 | backward | 0.078 | 4032 | 1.17× |
| loop-avx2 | shift0 | 1024 | buffered | 0.170 | none |  |
| loop-avx2 | shift0 | 1024 | forward | 0.079 | 16, 96 | 1.48× |
| loop-avx2 | shift0 | 16384 | backward | 0.174 | none |  |
| loop-avx2 | shift0 | 16384 | buffered | 0.242 | none |  |
| loop-avx2 | shift0 | 16384 | forward | 0.173 | 96 | 1.39× |
| loop-avx2 | shift0 | 32768 | backward | 0.336 | none |  |
| loop-avx2 | shift0 | 32768 | buffered | 0.379 | none |  |
| loop-avx2 | shift0 | 32768 | forward | 0.330 | none |  |
| loop-avx2 | shift16 | 1024 | backward | 0.122 | 4032 | 1.40× |
| loop-avx2 | shift16 | 1024 | buffered | 0.210 | none |  |
| loop-avx2 | shift16 | 1024 | forward | 0.121 | 64, 96, 128, 256 | 1.34× |
| loop-avx2 | shift16 | 16384 | backward | 0.393 | none |  |
| loop-avx2 | shift16 | 16384 | buffered | 0.338 | none |  |
| loop-avx2 | shift16 | 16384 | forward | 0.206 | 64, 128 | 1.24× |
| loop-avx2 | shift16 | 32768 | backward | 0.517 | none |  |
| loop-avx2 | shift16 | 32768 | buffered | 0.418 | none |  |
| loop-avx2 | shift16 | 32768 | forward | 0.332 | none |  |

**F1 holds for the library's kernels at the worst of 32 page spacings**: 1.48× (Gaussian LogPDF, n 16384, shift0, 32 bytes past); bare loops: forward 1.48×, backward 1.40×, through a stack block 1.00× (the block against the output only: its page against the input's is not varied). An ordinary buffer pair meets that spacing by chance.

## #353: cost across parameters

| kernel | row it is dispatched on, ns | its cost against that row, by parameters |
|---|---|---|
| Gamma PDF | Gamma 2;1: 6.81 | (2, 1) 1.00×; (0.5, 1) 1.00×; (10, 1) 1.00×; (100, 1) 3.13×; (1e4, 1) 3.13× |
| Gamma LogPDF | Gamma 2;1: 4.61 | (2, 1) 1.00×; (0.5, 1) 1.00×; (10, 1) 1.00×; (100, 1) 4.15×; (1e4, 1) 4.15× |
| Gamma CDF | Gamma 2;1: 320.29 | (2, 1) 0.91×; (0.5, 1) 0.82×; (10, 1) 1.24×; (100, 1) 0.54×; (1e4, 1) 0.54× |
| Beta PDF | Beta 2;5: 11.43 | (2, 5) 0.85×; (0.5, 0.5) 0.85×; (50, 50) 2.74×; (1000, 2000) 2.75× |
| Beta LogPDF | Beta 2;5: 9.26 | (2, 5) 0.82×; (0.5, 0.5) 0.82×; (50, 50) 3.16×; (1000, 2000) 3.16× |
| Beta CDF | Beta 2;5: 745.46 | (2, 5) 1.00×; (0.5, 0.5) 1.45×; (50, 50) 1.13×; (1000, 2000) 1.81× |
| StudentT PDF | StudentT 5: 6.77 | (5) 1.00×; (1) 1.00×; (30) 1.00×; (100) 2.63×; (1e4) 2.62× |
| StudentT LogPDF | StudentT 5: 4.57 | (5) 1.00×; (1) 1.00×; (30) 1.00×; (100) 1.91×; (1e4) 1.92× |
| StudentT CDF | StudentT 5: 128.19 | (5) 1.00×; (1) 1.05×; (30) 1.04×; (100) 1.31×; (1e4) 1.28× |
| FisherF PDF | FisherF 5;10: 45.08 | (5, 10) 0.93×; (100, 200) 2.04× |
| FisherF LogPDF | FisherF 5;10: 36.64 | (5, 10) 0.89×; (100, 200) 2.18× |
| FisherF CDF | FisherF 5;10: 1064.44 | (5, 10) 0.84×; (100, 200) 1.31× |
| InverseGamma PDF | InverseGamma 3;2: 28.77 | (3, 2) 1.04×; (50, 60) 1.64× |
| InverseGamma LogPDF | InverseGamma 3;2: 22.83 | (3, 2) 1.05×; (50, 60) 1.80× |
| InverseGamma CDF | InverseGamma 3;2: 329.16 | (3, 2) 1.14×; (50, 60) 0.76× |
| Poisson PDF | Poisson 3.5: 24.17 | (3.5) 1.01×; (0.5) 0.49×; (50) 2.15×; (5000) 2.15× |
| Poisson LogPDF | Poisson 3.5: 12.86 | (3.5) 0.99×; (0.5) 1.04×; (50) 3.11×; (5000) 3.11× |
| Poisson CDF | Poisson 3.5: 353.50 | (3.5) 0.92×; (0.5) 0.90×; (50) 0.47×; (5000) 0.47× |
| Binomial PDF | Binomial 20;0.5: 115.07 | (20, 0.5) 1.00×; (1, 0.5) 0.22×; (2, 0.5) 0.32×; (5, 0.5) 0.38×; (200, 0.5) 0.88×; (10000, 0.5) 0.88× |
| Binomial LogPDF | Binomial 20;0.5: 96.99 | (20, 0.5) 1.00×; (1, 0.5) 0.19×; (2, 0.5) 0.28×; (5, 0.5) 0.29×; (200, 0.5) 0.87×; (10000, 0.5) 0.87× |
| Binomial CDF | Binomial 20;0.5: 771.48 | (20, 0.5) 1.00×; (1, 0.5) 0.01×; (2, 0.5) 0.91×; (5, 0.5) 0.78×; (200, 0.5) 1.76×; (10000, 0.5) 1.76× |
| NegBinomial PDF | NegBinomial 5;0.5: 54.22 | (5, 0.5) 1.00×; (1, 0.5) 0.85×; (1.5, 0.5) 1.30×; (100, 0.5) 2.10× |
| NegBinomial LogPDF | NegBinomial 5;0.5: 39.76 | (5, 0.5) 1.00×; (1, 0.5) 0.94×; (1.5, 0.5) 1.49×; (100, 0.5) 2.37× |
| NegBinomial CDF | NegBinomial 5;0.5: 750.08 | (5, 0.5) 1.00×; (1, 0.5) 0.03×; (1.5, 0.5) 1.23×; (100, 0.5) 1.77× |
| Bernoulli PDF | Binomial 20;0.5: 115.07 | (0.5) 0.22× |
| Bernoulli LogPDF | Binomial 20;0.5: 96.99 | (0.5) 0.19× |
| Bernoulli CDF | Binomial 20;0.5: 771.48 | (0.5) 0.01× |
| Geometric PDF | NegBinomial 5;0.5: 54.22 | (0.5) 0.85×; (0.01) 2.05× |
| Geometric LogPDF | NegBinomial 5;0.5: 39.76 | (0.5) 0.94×; (0.01) 2.34× |
| Geometric CDF | NegBinomial 5;0.5: 750.08 | (0.5) 0.03×; (0.01) 0.04× |
| VonMises PDF | VonMises 0;2: 6.98 | (0, 2) 1.00×; (0, 0.1) 1.00×; (0, 50) 1.00×; (0, 1000) 1.00× |
| VonMises LogPDF | VonMises 0;2: 4.06 | (0, 2) 1.00×; (0, 0.1) 1.00×; (0, 50) 1.00×; (0, 1000) 1.00× |
| VonMises CDF | VonMises 0;2: 240.62 | (0, 2) 0.87×; (0, 0.1) 0.87×; (0, 50) 1.06×; (0, 1000) 1.06× |
| Gaussian PDF | Gaussian 0;1: 2.57 | (0, 1) 1.00×; (0.7, 1.9) 1.04× |
| Gaussian LogPDF | Gaussian 0;1: 0.44 | (0, 1) 1.00×; (0.7, 1.9) 1.25× |
| Gaussian CDF | Gaussian 0;1: 10.98 | (0, 1) 1.00×; (0.7, 1.9) 1.10× |
| Uniform PDF | Uniform 0;1: 0.49 | (0, 1) 1.00×; (0.4, 3.1) 1.00× |
| Uniform LogPDF | Uniform 0;1: 0.56 | (0, 1) 1.00×; (0.4, 3.1) 1.00× |
| Uniform CDF | Uniform 0;1: 5.65 | (0, 1) 0.24×; (0.4, 3.1) 0.24× |
| Exponential PDF | Exponential 1: 2.79 | (1) 1.00×; (1.7) 1.00× |
| Exponential LogPDF | Exponential 1: 0.69 | (1) 1.00×; (1.7) 1.00× |
| Exponential CDF | Exponential 1: 12.43 | (1) 1.00×; (1.7) 1.00× |
| LogNormal PDF | LogNormal 0;1: 6.23 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| LogNormal LogPDF | LogNormal 0;1: 4.09 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| LogNormal CDF | LogNormal 0;1: 14.49 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| Weibull PDF | Weibull 2;1: 8.57 | (2, 1) 1.00×; (1, 1) 1.24×; (1.6, 1) 1.00× |
| Weibull LogPDF | Weibull 2;1: 6.39 | (2, 1) 1.00×; (1, 1) 1.01×; (1.6, 1) 1.00× |
| Weibull CDF | Weibull 2;1: 15.32 | (2, 1) 1.00×; (1, 1) 1.00×; (1.6, 1) 1.00× |
| TruncatedNormal PDF | TruncatedNormal 0;1;-2;2: 6.04 | (0, 1, -2, 2) 0.67×; (0, 1, 4, 6) 0.67× |
| TruncatedNormal LogPDF | TruncatedNormal 0;1;-2;2: 3.89 | (0, 1, -2, 2) 0.50×; (0, 1, 4, 6) 0.49× |
| TruncatedNormal CDF | TruncatedNormal 0;1;-2;2: 33.78 | (0, 1, -2, 2) 1.07×; (0, 1, 4, 6) 1.50× |

**40 parameter points cost more than 2× or less than 1/2 of the row they are dispatched on**: Gamma(100, 1) PDF 3.13×, Gamma(1e4, 1) PDF 3.13×, Gamma(100, 1) LogPDF 4.15×, Gamma(1e4, 1) LogPDF 4.15×, Beta(50, 50) PDF 2.74×, Beta(1000, 2000) PDF 2.75×, Beta(50, 50) LogPDF 3.16×, Beta(1000, 2000) LogPDF 3.16×, StudentT(100) PDF 2.63×, StudentT(1e4) PDF 2.62×, FisherF(100, 200) PDF 2.04×, FisherF(100, 200) LogPDF 2.18×, Poisson(0.5) PDF 0.49×, Poisson(50) PDF 2.15×, Poisson(5000) PDF 2.15×, Poisson(50) LogPDF 3.11×, Poisson(5000) LogPDF 3.11×, Poisson(50) CDF 0.47×, Poisson(5000) CDF 0.47×, Binomial(1, 0.5) PDF 0.22×, Binomial(2, 0.5) PDF 0.32×, Binomial(5, 0.5) PDF 0.38×, Binomial(1, 0.5) LogPDF 0.19×, Binomial(2, 0.5) LogPDF 0.28×, Binomial(5, 0.5) LogPDF 0.29×, Binomial(1, 0.5) CDF 0.01×, NegBinomial(100, 0.5) PDF 2.10×, NegBinomial(100, 0.5) LogPDF 2.37×, NegBinomial(1, 0.5) CDF 0.03×, Bernoulli(0.5) PDF 0.22×, Bernoulli(0.5) LogPDF 0.19×, Bernoulli(0.5) CDF 0.01×, Geometric(0.01) PDF 2.05×, Geometric(0.01) LogPDF 2.34×, Geometric(0.5) CDF 0.03×, Geometric(0.01) CDF 0.04×, Uniform(0, 1) CDF 0.24×, Uniform(0.4, 3.1) CDF 0.24×, TruncatedNormal(0, 1, -2, 2) LogPDF 0.50×, TruncatedNormal(0, 1, 4, 6) LogPDF 0.49×.

## Is the run steady?

| mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| alias (without buffered) | 684 | 5 | 667 (98%) |
| pages (controls) | 324 | 5 | 285 (88%) |
| params | 207 | 5 | 0 (0%) |

- `alias_1`: clock pin (start): stood down, 18% of held level samples off the level (1.44116 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `alias_1`: clock pin (end): stood down, 18% of held level samples off the level (1.44116 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `alias_1`: clock pin (end): off; 912 single-threaded cells, 7 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `alias_2`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 912 pinned cells, 102 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 2 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 76 waits for the level, 134.0 s in all, 0 timed out (60 s)
- `alias_3`: clock pin (start): stood down, 12% of held level samples off the level (1.44092 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `alias_3`: clock pin (end): stood down, 12% of held level samples off the level (1.44092 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `alias_3`: clock pin (end): off; 912 single-threaded cells, 7 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `alias_4`: clock pin (end): 3 spinners, level 1.44067 ns/step (tol 1.5%), 912 pinned cells, 128 retakes, 2 off the level after 3 tries; throughput level 0.38647 ns/step; 1 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 96 waits for the level, 167.0 s in all, 0 timed out (60 s)
- `alias_5`: clock pin (start): stood down, 30% of held level samples off the level (1.44189 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `alias_5`: clock pin (end): stood down, 30% of held level samples off the level (1.44189 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `alias_5`: clock pin (end): off; 912 single-threaded cells, 12 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `pages_1`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 648 pinned cells, 102 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 65 waits for the level, 118.5 s in all, 0 timed out (60 s)
- `pages_2`: clock pin (start): stood down, 94% of held level samples off the level (1.44434 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `pages_2`: clock pin (end): stood down, 94% of held level samples off the level (1.44434 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `pages_2`: clock pin (end): off; 648 single-threaded cells, 24 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `pages_3`: clock pin (start): stood down, 28% of held level samples off the level (1.44141 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `pages_3`: clock pin (end): stood down, 28% of held level samples off the level (1.44141 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `pages_3`: clock pin (end): off; 648 single-threaded cells, 26 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `pages_4`: clock pin (end): 3 spinners, level 1.44067 ns/step (tol 1.5%), 648 pinned cells, 88 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 5 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 53 waits for the level, 94.5 s in all, 0 timed out (60 s)
- `pages_5`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 648 pinned cells, 98 retakes, 0 off the level after 3 tries; throughput level 0.38672 ns/step; 2 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 54 waits for the level, 100.0 s in all, 0 timed out (60 s)
- `params_1`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 207 pinned cells, 16 retakes, 0 off the level after 3 tries; throughput level 0.38672 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 14 waits for the level, 25.5 s in all, 0 timed out (60 s)
- `params_2`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 207 pinned cells, 13 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 13 waits for the level, 22.5 s in all, 0 timed out (60 s)
- `params_3`: clock pin (end): 3 spinners, level 1.44067 ns/step (tol 1.5%), 207 pinned cells, 20 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 19 waits for the level, 36.0 s in all, 0 timed out (60 s)
- `params_4`: clock pin (end): 3 spinners, level 1.44067 ns/step (tol 1.5%), 207 pinned cells, 21 retakes, 0 off the level after 3 tries; throughput level 0.38672 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 20 waits for the level, 36.0 s in all, 0 timed out (60 s)
- `params_5`: clock pin (end): 3 spinners, level 1.44043 ns/step (tol 1.5%), 207 pinned cells, 23 retakes, 0 off the level after 3 tries; throughput level 0.38647 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 22 waits for the level, 33.5 s in all, 0 timed out (60 s)
