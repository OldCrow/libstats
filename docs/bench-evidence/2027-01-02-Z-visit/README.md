# The visit before the freeze, Z (Ryzen Zen 4, AVX-512), 2027-01-02

`python scripts/freeze_visit.py --machine Z --out ~/libstats-visit` at `7bd6c334`,
00:18 to 00:40, one attempt. Windows 11 Pro 10.0.26300, AMD Ryzen 7 7445HS,
clang-cl 23.1.7.

**PASS: all six checks.**

| Check | Result |
|---|---|
| `results` | pass: 128 tests, 0 compiler warnings; 2,040 fixed rows, 1,149 off-grid rows and 1,690 batch hashes changed, all listed |
| `score` | pass: every row scored. Fixed: 426 values clearly better, 17 clearly worse. Off-grid: 345 and 5 |
| `layout` | pass: the options as expected, none ignored |
| `gap`, `auto`, `capture` | pass: each tool built and finished; smokes, so their numbers are no record |

| File | Holds |
|---|---|
| `report.md`, `run.txt` | the table of checks, and when each ran |
| `bits.txt` | which methods moved, and by how many rows |
| `ctest.txt` | the test suite |
| `score-fixed.txt`, `score-offgrid.txt` | the changed rows against mpmath |
| `capture.txt` | the capture smoke's settings and clock |

## Looked at, none a failure

- **The 22 values clearly worse** are densities and quantiles of Weibull, Pareto,
  InverseGamma, FisherF and VonMises. The furthest is 377 eps (Weibull PDF, off-grid);
  on the fixed grid 364 eps. The limit is 4,096 eps.
- **FisherF LogPDF scores a relative error of 1** in 18 fixed rows, all with `d1 = 2`
  and `x` at most about 1e-20. The library returns 0 where the true value is at most
  1e-17 in size. The old build scores the same there.
- **InverseGamma quantile shows a relative error of 9.4e-4** off-grid, at the smallest
  subnormal probability. The scorer judges such a row by its CDF, and it is within the
  limit there.
- **786 of the 1,149 off-grid rows have no old row at the same input**, so they are held
  to the limit alone. All are within it.
- **One test shows as disabled**, `test_pool_unload_windows`, by design: its two cases,
  `_shared` and `_static`, run it.

Nothing was recommended and no decision was needed.
