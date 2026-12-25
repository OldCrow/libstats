# Placement probes, machine Z, 2026-12-25 09:37

Commit `5039bdba`, tier AVX-512, 5 passes, gate cpu 8.0, Windows-11-10.0.26300-SP0.

## #353: cost across parameters

| kernel | row it is dispatched on, ns | its cost against that row, by parameters |
|---|---|---|
| Gamma PDF | Gamma 2;1: 1.93 | (2, 1) 1.00×; (0.5, 1) 1.08×; (10, 1) 1.00×; (100, 1) 2.28×; (1e4, 1) 2.28× |
| Gamma LogPDF | Gamma 2;1: 1.23 | (2, 1) 1.00×; (0.5, 1) 1.13×; (10, 1) 1.00×; (100, 1) 3.00×; (1e4, 1) 3.01× |
| Gamma CDF | Gamma 2;1: 104.06 | (2, 1) 0.95×; (0.5, 1) 0.97×; (10, 1) 1.23×; (100, 1) 0.52×; (1e4, 1) 0.52× |
| Beta PDF | Beta 2;5: 4.80 | (2, 5) 0.67×; (0.5, 0.5) 0.67×; (50, 50) 1.71×; (1000, 2000) 1.71× |
| Beta LogPDF | Beta 2;5: 2.40 | (2, 5) 1.00×; (0.5, 0.5) 1.00×; (50, 50) 3.08×; (1000, 2000) 3.08× |
| Beta CDF | Beta 2;5: 251.68 | (2, 5) 1.00×; (0.5, 0.5) 1.47×; (50, 50) 1.06×; (1000, 2000) 1.92× |
| StudentT PDF | StudentT 5: 2.85 | (5) 1.00×; (1) 1.00×; (30) 1.00×; (100) 3.36×; (1e4) 3.36× |
| StudentT LogPDF | StudentT 5: 2.16 | (5) 1.00×; (1) 1.00×; (30) 1.00×; (100) 2.35×; (1e4) 2.32× |
| StudentT CDF | StudentT 5: 79.35 | (5) 1.00×; (1) 1.07×; (30) 1.04×; (100) 1.16×; (1e4) 1.14× |
| FisherF PDF | FisherF 5;10: 26.01 | (5, 10) 0.93×; (100, 200) 1.52× |
| FisherF LogPDF | FisherF 5;10: 22.20 | (5, 10) 0.89×; (100, 200) 1.68× |
| FisherF CDF | FisherF 5;10: 370.17 | (5, 10) 0.82×; (100, 200) 1.36× |
| InverseGamma PDF | InverseGamma 3;2: 10.39 | (3, 2) 1.03×; (50, 60) 1.35× |
| InverseGamma LogPDF | InverseGamma 3;2: 7.70 | (3, 2) 1.04×; (50, 60) 1.47× |
| InverseGamma CDF | InverseGamma 3;2: 116.37 | (3, 2) 1.08×; (50, 60) 0.74× |
| Poisson PDF | Poisson 3.5: 12.98 | (3.5) 0.98×; (0.5) 0.54×; (50) 1.61×; (5000) 1.61× |
| Poisson LogPDF | Poisson 3.5: 6.57 | (3.5) 0.98×; (0.5) 1.37×; (50) 2.79×; (5000) 2.79× |
| Poisson CDF | Poisson 3.5: 128.27 | (3.5) 0.89×; (0.5) 0.84×; (50) 0.41×; (5000) 0.41× |
| Binomial PDF | Binomial 20;0.5: 51.16 | (20, 0.5) 1.00×; (1, 0.5) 0.29×; (2, 0.5) 0.41×; (5, 0.5) 0.40×; (200, 0.5) 0.85×; (10000, 0.5) 0.85× |
| Binomial LogPDF | Binomial 20;0.5: 41.49 | (20, 0.5) 1.00×; (1, 0.5) 0.29×; (2, 0.5) 0.42×; (5, 0.5) 0.36×; (200, 0.5) 0.83×; (10000, 0.5) 0.83× |
| Binomial CDF | Binomial 20;0.5: 247.51 | (20, 0.5) 1.00×; (1, 0.5) 0.02×; (2, 0.5) 0.92×; (5, 0.5) 0.80×; (200, 0.5) 1.94×; (10000, 0.5) 1.94× |
| NegBinomial PDF | NegBinomial 5;0.5: 26.06 | (5, 0.5) 1.00×; (1, 0.5) 1.09×; (1.5, 0.5) 1.30×; (100, 0.5) 1.93× |
| NegBinomial LogPDF | NegBinomial 5;0.5: 20.31 | (5, 0.5) 1.00×; (1, 0.5) 1.19×; (1.5, 0.5) 1.42×; (100, 0.5) 1.99× |
| NegBinomial CDF | NegBinomial 5;0.5: 247.27 | (5, 0.5) 1.00×; (1, 0.5) 0.04×; (1.5, 0.5) 1.19×; (100, 0.5) 1.92× |
| Bernoulli PDF | Binomial 20;0.5: 51.16 | (0.5) 0.29× |
| Bernoulli LogPDF | Binomial 20;0.5: 41.49 | (0.5) 0.29× |
| Bernoulli CDF | Binomial 20;0.5: 247.51 | (0.5) 0.02× |
| Geometric PDF | NegBinomial 5;0.5: 26.06 | (0.5) 1.09×; (0.01) 2.09× |
| Geometric LogPDF | NegBinomial 5;0.5: 20.31 | (0.5) 1.19×; (0.01) 2.24× |
| Geometric CDF | NegBinomial 5;0.5: 247.27 | (0.5) 0.04×; (0.01) 0.08× |
| VonMises PDF | VonMises 0;2: 2.34 | (0, 2) 1.00×; (0, 0.1) 1.00×; (0, 50) 1.00×; (0, 1000) 1.00× |
| VonMises LogPDF | VonMises 0;2: 1.54 | (0, 2) 1.00×; (0, 0.1) 1.00×; (0, 50) 1.00×; (0, 1000) 1.00× |
| VonMises CDF | VonMises 0;2: 119.80 | (0, 2) 0.86×; (0, 0.1) 0.88×; (0, 50) 1.07×; (0, 1000) 1.07× |
| Gaussian PDF | Gaussian 0;1: 0.95 | (0, 1) 1.00×; (0.7, 1.9) 1.07× |
| Gaussian LogPDF | Gaussian 0;1: 0.25 | (0, 1) 1.00×; (0.7, 1.9) 1.26× |
| Gaussian CDF | Gaussian 0;1: 6.65 | (0, 1) 0.55×; (0.7, 1.9) 0.73× |
| Uniform PDF | Uniform 0;1: 0.15 | (0, 1) 1.00×; (0.4, 3.1) 1.00× |
| Uniform LogPDF | Uniform 0;1: 0.14 | (0, 1) 1.00×; (0.4, 3.1) 1.00× |
| Uniform CDF | Uniform 0;1: 0.36 | (0, 1) 1.00×; (0.4, 3.1) 1.00× |
| Exponential PDF | Exponential 1: 1.00 | (1) 1.00×; (1.7) 1.00× |
| Exponential LogPDF | Exponential 1: 0.30 | (1) 1.00×; (1.7) 1.00× |
| Exponential CDF | Exponential 1: 6.53 | (1) 1.00×; (1.7) 1.00× |
| LogNormal PDF | LogNormal 0;1: 2.01 | (0, 1) 1.00×; (0.3, 0.8) 1.01× |
| LogNormal LogPDF | LogNormal 0;1: 1.27 | (0, 1) 1.00×; (0.3, 0.8) 1.00× |
| LogNormal CDF | LogNormal 0;1: 4.61 | (0, 1) 0.99×; (0.3, 0.8) 0.99× |
| Weibull PDF | Weibull 2;1: 3.99 | (2, 1) 1.00×; (1, 1) 1.05×; (1.6, 1) 1.00× |
| Weibull LogPDF | Weibull 2;1: 2.18 | (2, 1) 1.00×; (1, 1) 1.01×; (1.6, 1) 1.00× |
| Weibull CDF | Weibull 2;1: 4.06 | (2, 1) 1.00×; (1, 1) 1.00×; (1.6, 1) 1.00× |
| TruncatedNormal PDF | TruncatedNormal 0;1;-2;2: 1.47 | (0, 1, -2, 2) 1.00×; (0, 1, 4, 6) 1.00× |
| TruncatedNormal LogPDF | TruncatedNormal 0;1;-2;2: 0.78 | (0, 1, -2, 2) 1.00×; (0, 1, 4, 6) 1.01× |
| TruncatedNormal CDF | TruncatedNormal 0;1;-2;2: 18.55 | (0, 1, -2, 2) 1.07×; (0, 1, 4, 6) 1.69× |

**29 parameter points cost more than 2× or less than 1/2 of the row they are dispatched on**: Gamma(100, 1) PDF 2.28×, Gamma(1e4, 1) PDF 2.28×, Gamma(100, 1) LogPDF 3.00×, Gamma(1e4, 1) LogPDF 3.01×, Beta(50, 50) LogPDF 3.08×, Beta(1000, 2000) LogPDF 3.08×, StudentT(100) PDF 3.36×, StudentT(1e4) PDF 3.36×, StudentT(100) LogPDF 2.35×, StudentT(1e4) LogPDF 2.32×, Poisson(50) LogPDF 2.79×, Poisson(5000) LogPDF 2.79×, Poisson(50) CDF 0.41×, Poisson(5000) CDF 0.41×, Binomial(1, 0.5) PDF 0.29×, Binomial(2, 0.5) PDF 0.41×, Binomial(5, 0.5) PDF 0.40×, Binomial(1, 0.5) LogPDF 0.29×, Binomial(2, 0.5) LogPDF 0.42×, Binomial(5, 0.5) LogPDF 0.36×, Binomial(1, 0.5) CDF 0.02×, NegBinomial(1, 0.5) CDF 0.04×, Bernoulli(0.5) PDF 0.29×, Bernoulli(0.5) LogPDF 0.29×, Bernoulli(0.5) CDF 0.02×, Geometric(0.01) PDF 2.09×, Geometric(0.01) LogPDF 2.24×, Geometric(0.5) CDF 0.04×, Geometric(0.01) CDF 0.08×.

## Is the run steady?

| mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| params | 207 | 5 | 1 (0%) |

- `params_1`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 207 pinned cells, 46 retakes, 1 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 46 waits for the level, 112.0 s in all, 0 timed out (60 s)
- `params_2`: clock pin (start): stood down, 12% of held level samples off the level (1.04980 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `params_2`: clock pin (end): stood down, 12% of held level samples off the level (1.04980 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `params_2`: clock pin (end): off; 207 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `params_3`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 207 pinned cells, 79 retakes, 5 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 74 waits for the level, 216.0 s in all, 0 timed out (60 s)
- `params_4`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 207 pinned cells, 54 retakes, 2 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 54 waits for the level, 120.5 s in all, 0 timed out (60 s)
- `params_5`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 207 pinned cells, 49 retakes, 2 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 48 waits for the level, 135.0 s in all, 0 timed out (60 s)
