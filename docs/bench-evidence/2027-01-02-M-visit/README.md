# M: the visit before the freeze, 2027-01-02

**All six checks passed on the first attempt**, at `cbd3cbc7`, by `scripts/freeze_visit.py` ("Joint visit
runbook" in `PLAN.md`). The run took 12 minutes (10:33 to 10:45).

- Machine: Mac mini 2020, Apple M1, macOS 27.3.1 (26C91), NEON.
- Compiler: AppleClang 21.0.0.21000503. CMake 4.5.2, Ninja 1.13.2, GoogleTest 1.18.0 (Homebrew).
- Python 3.15.3 with mpmath 1.4.1, in the checkout's `build-venv`.
- Run outside the Claude Code sandbox. The machine was not quiet, and did not need to be: a Time Machine
  backup was active shortly before the start.

| Check | Result | What it found |
|---|---|---|
| `results` | pass | 121 of 121 tests, no compiler warning. Every change is on the list: 2,038 rows of the fixed grid, 1,148 off-grid, 1,678 batch hashes |
| `score` | pass | All 3,186 changed rows scored. Fixed grid: 420 values clearly better, 18 clearly worse. Off-grid: 340 and 5 |
| `layout` | pass | No layout options, as expected on ARM |
| `gap`, `auto` | pass | Both smokes complete. Their numbers mean nothing |
| `capture` | pass | The smoke finished, with timing method `spaced-v3` |

`report.md` is the script's own table; `bits.txt`, `score-*.txt`, `ctest.txt` and `capture.txt` hold the detail.

## Lines that look odd and are not faults

Read from the run's row files, which are not kept here [DERIVED].

- **23 values are clearly worse than in the old build.** All are far inside the limit of 4,096 eps: the largest
  is a Weibull density at 376 eps (136 before). They are Weibull and Pareto densities and quantiles of Weibull,
  F, inverse gamma and von Mises. No CDF or survival value is among them.
- **F log-density, `max_rel` 1.0** (`score-fixed.txt`). 18 rows with d1 = 2 and x of 1e-20 or less: the library returns 0
  where the true value is at most 1.001e-17 in magnitude. The old build scores the same.
- **Inverse gamma quantile, `max_rel` 9.4e-4** (`score-offgrid.txt`), at p = 4.9e-324, the smallest subnormal. The
  oracle scores such a row 0.5, in the old build too.
- **`bits.txt` ends with "1680 differ" but lists 1,678 moved.** A comparison line by line gives 1,678. The
  other figure counts lines of `diff` output in `scripts/sweep_ab.sh`, and decides nothing when a list of expected changes is given, as here.
- **The truncated normal's five "listed, but did not move here" notes** are notes, as the runbook says.

## Recommendation and decision

Recommended: accept M's visit as passed; nothing here needs a change before the freeze.

Decided: accepted as passed [user, 2027-01-02].
