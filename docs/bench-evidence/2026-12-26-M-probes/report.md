# Placement probes, machine M, 2026-12-26 17:26

Commit `2bf89708`, tier NEON, 5 passes, gate cpu 15.0, macOS-27.3.1-arm64-arm-64bit-Mach-O.

## P1: output a little past the input, modulo 4 KiB (F1, F9)

| case | input alignment | walk | ns away from an alias | misalignment alone, worst ÷ best | slow offsets (bytes) | worst |
|---|---|---|---|---|---|---|
| Gaussian | shift0 | library | 0.742 | 1.02× | none |  |
| Gaussian | shift16 | library | 0.742 | 1.02× | none |  |
| Laplace | shift0 | library | 1.200 | 1.05× | none |  |
| Laplace | shift16 | library | 1.199 | 1.05× | none |  |
| Uniform | shift0 | library | 0.805 | 1.00× | none |  |
| Uniform | shift16 | library | 0.805 | 1.00× | none |  |
| loop-base | shift0 | backward | 0.103 | 1.81× | none |  |
| loop-base | shift0 | buffered | 0.207 | 1.25× | none |  |
| loop-base | shift0 | forward | 0.103 | 1.51× | none |  |
| loop-base | shift16 | backward | 0.102 | 1.81× | none |  |
| loop-base | shift16 | buffered | 0.208 | 1.24× | none |  |
| loop-base | shift16 | forward | 0.102 | 1.49× | none |  |

**F1 does not show here**: worst library kernel 1.00×, worst forward loop 1.00×, backward 1.00×, through a stack block 1.00×. 1.00× means no slow offset.
**F9 does not matter for the library's kernels here**: an input and output both 16 bytes off a cache line cost them at most 1.00×; the worst of all is loop-base buffered at 1.01×.

## P1 at the worst page spacing, by batch size (F1)

| case | input alignment | n | walk | ns half a page away | slow offsets (bytes) | worst |
|---|---|---|---|---|---|---|
| Gaussian | shift0 | 1024 | library | 0.729 | none |  |
| Gaussian | shift0 | 16384 | library | 0.771 | 256, 1024 | 1.25× |
| Gaussian | shift0 | 32768 | library | 0.705 | none |  |
| Gaussian | shift16 | 1024 | library | 0.743 | none |  |
| Gaussian | shift16 | 16384 | library | 0.781 | 128, 256, 1024 | 1.23× |
| Gaussian | shift16 | 32768 | library | 0.715 | none |  |
| Laplace | shift0 | 1024 | library | 1.205 | none |  |
| Laplace | shift0 | 16384 | library | 1.249 | none |  |
| Laplace | shift0 | 32768 | library | 1.203 | none |  |
| Laplace | shift16 | 1024 | library | 1.204 | none |  |
| Laplace | shift16 | 16384 | library | 1.253 | none |  |
| Laplace | shift16 | 32768 | library | 1.215 | none |  |
| Uniform | shift0 | 1024 | library | 0.806 | none |  |
| Uniform | shift0 | 16384 | library | 0.784 | none |  |
| Uniform | shift0 | 32768 | library | 0.794 | none |  |
| Uniform | shift16 | 1024 | library | 0.806 | none |  |
| Uniform | shift16 | 16384 | library | 0.785 | none |  |
| Uniform | shift16 | 32768 | library | 0.794 | none |  |
| loop-base | shift0 | 1024 | backward | 0.104 | none |  |
| loop-base | shift0 | 1024 | buffered | 0.208 | none |  |
| loop-base | shift0 | 1024 | forward | 0.103 | none |  |
| loop-base | shift0 | 16384 | backward | 0.104 | none |  |
| loop-base | shift0 | 16384 | buffered | 0.283 | none |  |
| loop-base | shift0 | 16384 | forward | 0.104 | none |  |
| loop-base | shift0 | 32768 | backward | 0.168 | none |  |
| loop-base | shift0 | 32768 | buffered | 0.282 | none |  |
| loop-base | shift0 | 32768 | forward | 0.168 | none |  |
| loop-base | shift16 | 1024 | backward | 0.105 | none |  |
| loop-base | shift16 | 1024 | buffered | 0.212 | none |  |
| loop-base | shift16 | 1024 | forward | 0.105 | none |  |
| loop-base | shift16 | 16384 | backward | 0.183 | none |  |
| loop-base | shift16 | 16384 | buffered | 0.307 | none |  |
| loop-base | shift16 | 16384 | forward | 0.103 | none |  |
| loop-base | shift16 | 32768 | backward | 0.180 | none |  |
| loop-base | shift16 | 32768 | buffered | 0.306 | none |  |
| loop-base | shift16 | 32768 | forward | 0.169 | none |  |

**F1 holds for the library's kernels at the worst of 32 page spacings**: 1.25× (Gaussian LogPDF, n 16384, shift0, 256 bytes past); bare loops: forward 1.00×, backward 1.00×, through a stack block 1.00× (the block against the output only: its page against the input's is not varied). An ordinary buffer pair meets that spacing by chance.

## P2: one long VECTORIZED call against blocks (F2)

| kernel | n | whole, ns | gain from blocks of 1,024 | of 512 | without the calls (ns per call) |
|---|---|---|---|---|---|
| Exponential LogPDF | 1024 | 0.679 |  | 0.93× |  |
| Exponential LogPDF | 4096 | 0.638 | 0.94× | 0.88× | 1.00× (44) |
| Exponential LogPDF | 32768 | 0.646 | 0.91× | 0.88× | 0.95× (27) |
| Exponential LogPDF | 102400 | 0.649 | 0.91× | 0.89× | 0.94× (20) |
| Exponential LogPDF | 512000 | 0.705 | 1.02× | 0.95× | 1.10× (53) |
| Gaussian CDF | 1024 | 3.468 |  | 0.97× |  |
| Gaussian CDF | 4096 | 3.611 | 0.98× | 0.96× | 1.01× (88) |
| Gaussian CDF | 32768 | 4.521 | 0.99× | 0.96× | 1.01× (118) |
| Gaussian CDF | 102400 | 4.650 | 0.98× | 0.96× | 1.00× (103) |
| Gaussian CDF | 512000 | 4.912 | 1.03× | 1.00× | 1.05× (125) |
| Gaussian LogPDF | 1024 | 0.735 |  | 0.89× |  |
| Gaussian LogPDF | 4096 | 0.672 | 0.91× | 0.82× | 1.03× (89) |
| Gaussian LogPDF | 32768 | 0.705 | 0.92× | 0.81× | 1.05× (98) |
| Gaussian LogPDF | 102400 | 0.702 | 0.90× | 0.80× | 1.02× (96) |
| Gaussian LogPDF | 512000 | 0.887 | 1.13× | 1.00× | 1.29× (100) |
| Gaussian PDF | 1024 | 1.678 |  | 0.93× |  |
| Gaussian PDF | 4096 | 1.591 | 0.93× | 0.87× | 1.00× (127) |
| Gaussian PDF | 32768 | 1.667 | 0.94× | 0.89× | 1.00× (109) |
| Gaussian PDF | 102400 | 1.653 | 0.95× | 0.88× | 1.02× (131) |
| Gaussian PDF | 512000 | 1.849 | 1.06× | 0.99× | 1.14× (125) |
| HalfNormal PDF | 1024 | 1.819 |  | 0.95× |  |
| HalfNormal PDF | 4096 | 1.743 | 0.96× | 0.91× | 1.01× (100) |
| HalfNormal PDF | 32768 | 1.797 | 0.95× | 0.90× | 1.00× (106) |
| HalfNormal PDF | 102400 | 1.790 | 0.94× | 0.88× | 1.00× (123) |
| HalfNormal PDF | 512000 | 1.945 | 1.02× | 0.96× | 1.08× (118) |
| Laplace LogPDF | 1024 | 1.211 |  | 0.94× |  |
| Laplace LogPDF | 4096 | 1.180 | 0.97× | 0.92× | 1.02× (64) |
| Laplace LogPDF | 32768 | 1.194 | 0.96× | 0.92× | 1.01× (57) |
| Laplace LogPDF | 102400 | 1.212 | 0.98× | 0.93× | 1.02× (59) |
| Laplace LogPDF | 512000 | 1.321 | 1.06× | 1.02× | 1.10× (44) |
| LogNormal LogPDF | 1024 | 2.868 |  | 0.96× |  |
| LogNormal LogPDF | 4096 | 3.007 | 1.03× | 0.99× | 1.07× (104) |
| LogNormal LogPDF | 32768 | 3.042 | 1.03× | 0.99× | 1.06× (103) |
| LogNormal LogPDF | 102400 | 3.050 | 1.03× | 0.99× | 1.07× (112) |
| LogNormal LogPDF | 512000 | 3.070 | 1.03× | 0.99× | 1.07× (116) |
| Pareto LogPDF | 1024 | 2.232 |  | 0.97× |  |
| Pareto LogPDF | 4096 | 2.179 | 0.98× | 0.95× | 1.00× (64) |
| Pareto LogPDF | 32768 | 2.184 | 0.94× | 0.91× | 0.97× (71) |
| Pareto LogPDF | 102400 | 2.185 | 0.94× | 0.91× | 0.98× (93) |
| Pareto LogPDF | 512000 | 2.318 | 1.00× | 0.96× | 1.05× (104) |
| StudentT LogPDF | 1024 | 3.291 |  | 0.96× |  |
| StudentT LogPDF | 4096 | 3.209 | 0.97× | 0.92× | 1.02× (168) |
| StudentT LogPDF | 32768 | 3.254 | 0.95× | 0.92× | 0.98× (119) |
| StudentT LogPDF | 102400 | 3.239 | 0.96× | 0.93× | 0.99× (116) |
| StudentT LogPDF | 512000 | 3.507 | 1.04× | 1.00× | 1.09× (146) |
| Uniform CDF | 1024 | 0.805 |  | 0.97× |  |
| Uniform CDF | 4096 | 0.787 | 0.98× | 0.95× | 1.00× (22) |
| Uniform CDF | 32768 | 0.794 | 0.97× | 0.92× | 1.04× (52) |
| Uniform CDF | 102400 | 0.793 | 0.97× | 0.93× | 1.02× (40) |
| Uniform CDF | 512000 | 0.793 | 0.97× | 0.93× | 1.01× (38) |

**F2 holds here**: blocks of 1,024 beat the whole call in every pass in 1 cells above 32,768 elements; best Gaussian LogPDF at 512000, 1.13×.
Blocks lose in 1 cells; worst Gaussian LogPDF at 102400, 0.90×.
LogNormal already works in blocks and is the control. Each block pays one dispatch, so a library loop would gain more: the last column estimates it from the two block sizes. Read it against the control's; the verdict uses the measured gain.

## #353: cost across parameters

| kernel | row it is dispatched on, ns | its cost against that row, by parameters |
|---|---|---|
| Gamma PDF | Gamma 2;1: 3.91 | (2, 1) 1.00×; (0.5, 1) 1.09×; (10, 1) 1.00×; (100, 1) 2.48×; (1e4, 1) 2.48× |
| Gamma LogPDF | Gamma 2;1: 2.96 | (2, 1) 1.00×; (0.5, 1) 1.24×; (10, 1) 1.00×; (100, 1) 2.96×; (1e4, 1) 2.97× |
| Gamma CDF | Gamma 2;1: 291.92 | (2, 1) 0.93×; (0.5, 1) 0.79×; (10, 1) 1.24×; (100, 1) 0.65×; (1e4, 1) 0.65× |
| Beta PDF | Beta 2;5: 10.41 | (2, 5) 0.58×; (0.5, 0.5) 0.58×; (50, 50) 1.16×; (1000, 2000) 1.16× |
| Beta LogPDF | Beta 2;5: 9.22 | (2, 5) 0.56×; (0.5, 0.5) 0.56×; (50, 50) 1.21×; (1000, 2000) 1.21× |
| Beta CDF | Beta 2;5: 718.01 | (2, 5) 1.00×; (0.5, 0.5) 1.50×; (50, 50) 1.21×; (1000, 2000) 1.99× |
| StudentT PDF | StudentT 5: 4.17 | (5) 1.00×; (1) 1.00×; (30) 1.00×; (100) 1.87×; (1e4) 1.88× |
| StudentT LogPDF | StudentT 5: 3.24 | (5) 1.00×; (1) 1.00×; (30) 1.00×; (100) 1.38×; (1e4) 1.37× |
| StudentT CDF | StudentT 5: 93.31 | (5) 1.00×; (1) 1.08×; (30) 1.05×; (100) 1.06×; (1e4) 1.06× |
| FisherF PDF | FisherF 5;10: 39.34 | (5, 10) 0.97×; (100, 200) 1.32× |
| FisherF LogPDF | FisherF 5;10: 23.24 | (5, 10) 0.86×; (100, 200) 1.46× |
| FisherF CDF | FisherF 5;10: 1005.17 | (5, 10) 0.83×; (100, 200) 1.44× |
| InverseGamma PDF | InverseGamma 3;2: 12.12 | (3, 2) 1.24×; (50, 60) 1.52× |
| InverseGamma LogPDF | InverseGamma 3;2: 9.20 | (3, 2) 1.10×; (50, 60) 1.59× |
| InverseGamma CDF | InverseGamma 3;2: 270.31 | (3, 2) 1.16×; (50, 60) 0.85× |
| Poisson PDF | Poisson 3.5: 9.20 | (3.5) 1.00×; (0.5) 0.88×; (50) 2.72×; (5000) 2.72× |
| Poisson LogPDF | Poisson 3.5: 5.96 | (3.5) 0.94×; (0.5) 1.77×; (50) 3.08×; (5000) 3.09× |
| Poisson CDF | Poisson 3.5: 295.11 | (3.5) 0.94×; (0.5) 0.85×; (50) 0.63×; (5000) 0.64× |
| Binomial PDF | Binomial 20;0.5: 54.83 | (20, 0.5) 1.00×; (1, 0.5) 0.38×; (2, 0.5) 0.52×; (5, 0.5) 0.57×; (200, 0.5) 0.96×; (10000, 0.5) 0.96× |
| Binomial LogPDF | Binomial 20;0.5: 46.24 | (20, 0.5) 1.00×; (1, 0.5) 0.27×; (2, 0.5) 0.34×; (5, 0.5) 0.27×; (200, 0.5) 0.93×; (10000, 0.5) 0.94× |
| Binomial CDF | Binomial 20;0.5: 750.48 | (20, 0.5) 1.00×; (1, 0.5) 0.01×; (2, 0.5) 0.97×; (5, 0.5) 0.82×; (200, 0.5) 1.91×; (10000, 0.5) 1.91× |
| NegBinomial PDF | NegBinomial 5;0.5: 38.07 | (5, 0.5) 1.03×; (1, 0.5) 1.06×; (1.5, 0.5) 1.18×; (100, 0.5) 1.60× |
| NegBinomial LogPDF | NegBinomial 5;0.5: 18.46 | (5, 0.5) 1.00×; (1, 0.5) 1.19×; (1.5, 0.5) 1.42×; (100, 0.5) 2.51× |
| NegBinomial CDF | NegBinomial 5;0.5: 749.65 | (5, 0.5) 1.00×; (1, 0.5) 0.03×; (1.5, 0.5) 1.28×; (100, 0.5) 1.86× |
| Bernoulli PDF | Binomial 20;0.5: 54.83 | (0.5) 0.37× |
| Bernoulli LogPDF | Binomial 20;0.5: 46.24 | (0.5) 0.27× |
| Bernoulli CDF | Binomial 20;0.5: 750.48 | (0.5) 0.01× |
| Geometric PDF | NegBinomial 5;0.5: 38.07 | (0.5) 1.06×; (0.01) 1.63× |
| Geometric LogPDF | NegBinomial 5;0.5: 18.46 | (0.5) 1.19×; (0.01) 2.55× |
| Geometric CDF | NegBinomial 5;0.5: 749.65 | (0.5) 0.03×; (0.01) 0.03× |
| VonMises PDF | VonMises 0;2: 5.28 | (0, 2) 1.00×; (0, 0.1) 1.00×; (0, 50) 1.00×; (0, 1000) 1.00× |
| VonMises LogPDF | VonMises 0;2: 3.79 | (0, 2) 1.00×; (0, 0.1) 1.00×; (0, 50) 1.00×; (0, 1000) 1.00× |
| VonMises CDF | VonMises 0;2: 133.54 | (0, 2) 0.91×; (0, 0.1) 0.87×; (0, 50) 1.07×; (0, 1000) 1.07× |
| Gaussian PDF | Gaussian 0;1: 1.47 | (0, 1) 1.00×; (0.7, 1.9) 1.10× |
| Gaussian LogPDF | Gaussian 0;1: 0.51 | (0, 1) 1.00×; (0.7, 1.9) 1.29× |
| Gaussian CDF | Gaussian 0;1: 3.88 | (0, 1) 1.00×; (0.7, 1.9) 1.21× |
| Uniform PDF | Uniform 0;1: 0.25 | (0, 1) 1.00×; (0.4, 3.1) 1.00× |
| Uniform LogPDF | Uniform 0;1: 0.25 | (0, 1) 1.00×; (0.4, 3.1) 1.00× |
| Uniform CDF | Uniform 0;1: 4.29 | (0, 1) 0.19×; (0.4, 3.1) 0.19× |
| Exponential PDF | Exponential 1: 1.63 | (1) 1.00×; (1.7) 1.00× |
| Exponential LogPDF | Exponential 1: 0.66 | (1) 1.00×; (1.7) 1.00× |
| Exponential CDF | Exponential 1: 7.33 | (1) 1.00×; (1.7) 1.00× |
| LogNormal PDF | LogNormal 0;1: 3.99 | (0, 1) 0.99×; (0.3, 0.8) 0.99× |
| LogNormal LogPDF | LogNormal 0;1: 3.02 | (0, 1) 0.98×; (0.3, 0.8) 0.98× |
| LogNormal CDF | LogNormal 0;1: 5.99 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| Weibull PDF | Weibull 2;1: 6.35 | (2, 1) 1.01×; (1, 1) 1.01×; (1.6, 1) 1.01× |
| Weibull LogPDF | Weibull 2;1: 5.34 | (2, 1) 1.00×; (1, 1) 1.02×; (1.6, 1) 1.00× |
| Weibull CDF | Weibull 2;1: 6.73 | (2, 1) 1.00×; (1, 1) 1.00×; (1.6, 1) 1.00× |
| TruncatedNormal PDF | TruncatedNormal 0;1;-2;2: 3.89 | (0, 1, -2, 2) 0.60×; (0, 1, 4, 6) 0.60× |
| TruncatedNormal LogPDF | TruncatedNormal 0;1;-2;2: 3.06 | (0, 1, -2, 2) 0.45×; (0, 1, 4, 6) 0.45× |
| TruncatedNormal CDF | TruncatedNormal 0;1;-2;2: 17.94 | (0, 1, -2, 2) 1.09×; (0, 1, 4, 6) 1.41× |

**25 parameter points cost more than 2× or less than 1/2 of the row they are dispatched on**: Gamma(100, 1) PDF 2.48×, Gamma(1e4, 1) PDF 2.48×, Gamma(100, 1) LogPDF 2.96×, Gamma(1e4, 1) LogPDF 2.97×, Poisson(50) PDF 2.72×, Poisson(5000) PDF 2.72×, Poisson(50) LogPDF 3.08×, Poisson(5000) LogPDF 3.09×, Binomial(1, 0.5) PDF 0.38×, Binomial(1, 0.5) LogPDF 0.27×, Binomial(2, 0.5) LogPDF 0.34×, Binomial(5, 0.5) LogPDF 0.27×, Binomial(1, 0.5) CDF 0.01×, NegBinomial(100, 0.5) LogPDF 2.51×, NegBinomial(1, 0.5) CDF 0.03×, Bernoulli(0.5) PDF 0.37×, Bernoulli(0.5) LogPDF 0.27×, Bernoulli(0.5) CDF 0.01×, Geometric(0.01) LogPDF 2.55×, Geometric(0.5) CDF 0.03×, Geometric(0.01) CDF 0.03×, Uniform(0, 1) CDF 0.19×, Uniform(0.4, 3.1) CDF 0.19×, TruncatedNormal(0, 1, -2, 2) LogPDF 0.45×, TruncatedNormal(0, 1, 4, 6) LogPDF 0.45×.

## Is the run steady?

| mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| alias (without buffered) | 380 | 5 | 2 (1%) |
| blocking | 140 | 5 | 1 (1%) |
| pages (controls) | 324 | 5 | 21 (6%) |
| params | 207 | 5 | 5 (2%) |

- `alias_1`: clock pin (end): off; 456 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `alias_2`: clock pin (end): off; 456 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `alias_3`: clock pin (end): off; 456 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `alias_4`: clock pin (end): off; 456 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `alias_5`: clock pin (end): off; 456 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `blocking_1`: clock pin (end): off; 140 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `blocking_2`: clock pin (end): off; 140 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `blocking_3`: clock pin (end): off; 140 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `blocking_4`: clock pin (end): off; 140 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `blocking_5`: clock pin (end): off; 140 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `pages_1`: clock pin (end): off; 648 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `pages_2`: clock pin (end): off; 648 single-threaded cells, 2 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `pages_3`: clock pin (end): off; 648 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `pages_4`: clock pin (end): off; 648 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `pages_5`: clock pin (end): off; 648 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `params_1`: clock pin (end): off; 207 single-threaded cells, 1 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `params_2`: clock pin (end): off; 207 single-threaded cells, 3 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `params_3`: clock pin (end): off; 207 single-threaded cells, 5 retakes, 1 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `params_4`: clock pin (end): off; 207 single-threaded cells, 2 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `params_5`: clock pin (end): off; 207 single-threaded cells, 5 retakes, 2 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
