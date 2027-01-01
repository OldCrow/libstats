# Academic and Algorithm References

This document lists algorithmic references used by libstats.

## Numerical functions and SIMD

- SLEEF Project. Vectorised elementary function implementation techniques for exp and log (x86 tiers).
- musl libc (FreeBSD msun `s_erf.c`). Source of the four-region rational `erf` approximation in the x86 vector erf paths.
- Agner Fog. *Optimizing software in C++* and instruction tables for SIMD performance analysis.
- Abramowitz, M. and Stegun, I. A. (1964). *Handbook of Mathematical Functions*. Used for several classical approximations and special-function references.

- ARM optimized-routines (MIT): https://github.com/ARM-software/optimized-routines —
  acknowledged source of the NEON `vector_exp` table-kernel design and the
  comparison target of the NEON divergence audits.

## Statistical inference

- Hosking, J. R. M. (1990). "L-moments: Analysis and estimation of distributions using linear combinations of order statistics." *Journal of the Royal Statistical Society: Series B*, 52(1), 105–124.
- Royston, P. (1992). "Approximating the Shapiro-Wilk W-test for non-normality." *Statistics and Computing*, 2, 117–119.
- Royston, P. (1995). "Remark AS R94: A remark on Algorithm AS 181: The W-test for normality." *Applied Statistics*, 44(4), 547–551.
- Anderson, T. W., & Darling, D. A. (1952). "Asymptotic theory of certain 'goodness of fit' criteria based on stochastic processes." *Annals of Mathematical Statistics*, 23(2), 193–212.
- Birnbaum, Z. W., & Tingey, F. H. (1951). "One-sided confidence contours for probability distribution functions." *Annals of Mathematical Statistics*, 22(4), 592–596.
- Stephens, M. A. (1970). "Use of the Kolmogorov-Smirnov, Cramér-von Mises and related statistics without extensive tables." *Journal of the Royal Statistical Society B*, 32(1), 115–122.
- van den Broek, J. (1995). "A score test for zero inflation in a Poisson distribution." *Biometrics*, 51(2), 738–743.
- Jarque, C. M. and Bera, A. K. (1980). "Efficient tests for normality, homoscedasticity and serial independence of regression residuals." *Economics Letters*, 6(3), 255–259.
- Garwood, F. (1936). "Fiducial limits for the Poisson distribution." *Biometrika*, 28(3/4), 437–442.
- Clopper, C. J. and Pearson, E. S. (1934). "The use of confidence or fiducial limits illustrated in the case of the binomial." *Biometrika*, 26(4), 404–413.
- Wilson, E. B. and Hilferty, M. M. (1931). "The distribution of chi-square." *Proceedings of the National Academy of Sciences*, 17(12), 684–688.

## Distribution algorithms

- Devroye, L. (1986). *Non-Uniform Random Variate Generation*. Springer.
- Johnson, N. L., Kotz, S., and Balakrishnan, N. (1994–1997). *Continuous Univariate Distributions* and *Univariate Discrete Distributions*.
- Press, W. H. et al. (2007). *Numerical Recipes: The Art of Scientific Computing*, 3rd ed.
- Mardia, K. V. and Jupp, P. E. (2000). *Directional Statistics*. Wiley. Source of the standardized circular kurtosis that von Mises `getKurtosis()` returns.

## Parallelism and dispatch

- Blumofe, R. D. and Leiserson, C. E. (1999). "Scheduling multithreaded computations by work stealing." *Journal of the ACM*, 46(5), 720–748.
- Intel. *Intel 64 and IA-32 Architectures Optimization Reference Manual*.
- Arm. *Arm Architecture Reference Manual* and NEON programmer guidance.
