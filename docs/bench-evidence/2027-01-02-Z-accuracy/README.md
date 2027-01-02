# Accuracy of v3.0.0 on Z (L2, L2b), 2027-01-02

Zen 4, Windows 11, clang-cl 23.1.7, tier AVX-512, Release. Launch commit `9dbb4605`; release compared: v2.5.1. **Passed.**

| Check | Result |
|---|---|
| Fixed grid, 26,882 rows | 0 contract violations (`fixed.txt`) |
| Against v2.5.1 on its own inputs | 1,435 values better, 284 worse (`gate.txt`, `worse.txt`) |
| Off-grid, seed 213, 11,389 rows | 0 contract violations; 11,279 rows scored (`offgrid.txt`) |

**Worse than v2.5.1:** 260 `pdf` (at most 1,002 eps), 17 `logpdf`, 6 `quantile` (at most 56 eps), 1 `survival` (10), no `cdf`. Two rows are over the
limit, both Laplace `logpdf` where the log density is about 2e-15, so a relative score means nothing.

**Off-grid, the 110 rows without a score:** mpmath has no reference for 60 (39 NegativeBinomial `survival`, more than 10 million terms; 21 Fisher F
`quantile` at p below about 1e-50). For the other 50 the right answer is infinite (a density at its pole, a quantile beyond the range of a double);
the scorer compares those by sign and finiteness, and all agree.

**Off-grid, the highest scores:** densities, at most 1,622 eps (Erlang, shape 2,909). Over 32, other than densities and log densities:

- One `cdf`, 59: Fisher F(21490, 9667.3) at x = 0.98247. One ulp of x moves that CDF by 45 eps, so this is rounding.
- `quantile`, at most 105 eps: LogNormal and Fisher F where the result is between 1e-63 and 1e+247. It is the exponential of a number of size 40 to
  570, and rounding that number gives an error of this size.

**How it ran.** The sweeps were first made and scored at `48682470`. At `9dbb4605` all three came out bit for bit the same, the fixed grid was scored again
with the same scores, and `gate.txt`, `old.txt` and `offgrid.txt` are from the first scoring. The off-grid file was scored in eight parts at once (36 minutes),
because the time limit for a row does not work on Windows; line numbers in `offgrid.txt` are those of the parts.
