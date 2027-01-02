# The visit before the freeze on C

PLAN.md, "Joint visit runbook". Machine C: i9-9880H (Coffee Lake, AVX2 with FMA), MacBook Pro 2019,
macOS 26.7.5, AppleClang 21.0.0.21000101. Commit `432bca4f`, against `02acb4ab`. It holds the
GTest link-order fix from K's first attempt (`5de7542d`).

`~/libstats-venv/bin/python scripts/freeze_visit.py --machine C --out ~/Development/runs/libstats/visit`,
09:33 to 09:50, outside the Claude Code sandbox, on mains power.

## The six checks

**PASS**, first attempt. Table: `report.md`.

| Check | Result | Found |
|---|---|---|
| `results` | pass | 123 tests passed, no compiler or linker warning. 2,050 fixed rows, 1,149 off-grid rows and 1,686 batch hashes moved, all on the list |
| `score` | pass | 0 contract violations, 0 rows skipped. Fixed: 423 values clearly better, 18 clearly worse. Off-grid: 345 better, 5 worse. None too far off |
| `layout` | pass | the expected options, with the warning that AppleClang 21 ignores the one against the JCC erratum. C gives no timing record |
| `gap`, `auto`, `capture` | pass | all three build and finish; `capture` reports `spaced-v3` |

| File | Holds |
|---|---|
| `report.md`, `run.txt` | the table of checks, and when each ran |
| `bits.txt` | which methods moved, and by how many rows |
| `ctest.txt` | the test suite |
| `score-fixed.txt`, `score-offgrid.txt` | the changed rows against mpmath |
| `capture.txt` | the capture smoke's settings and clock |

## Looked at, none a failure

- **The 23 values clearly worse** are densities and quantiles of Weibull, Pareto, InverseGamma,
  FisherF and VonMises. The furthest is 377 eps (Weibull PDF, off-grid); on the fixed grid 364 eps.
  The limit is 4,096 eps.
- **FisherF LogPDF shows a relative error of 1.0** on the fixed grid, worst at F(2, 0.2), x = 1e-300.
  The old build scores the same at that input. The absolute error over all 48 rows is at most 1.4e-13.
- **InverseGamma quantile shows a relative error of 9.4e-4** off-grid, at the smallest subnormal
  probability. It passes the limit in the units `score` uses.
- **786 of the 1,149 off-grid rows have no old row at the same input**, so they are held to the limit
  alone. All are within it.
- **Five truncated normal methods with array x** are on the list but did not move here (`bits.txt`);
  the runbook calls this a note.
- **`bits.txt` says "1689 differ" but 1,686 moved.** Compared line by line, 1,686 hashes differ. The 1,689
  is `diff | grep -c` in `sweep_ab.sh`, which overcounts by three; with `--expect` it decides nothing.
- **The clock pin stood down** in the capture smoke: 10% of its samples were off the held level, at
  the limit. It matters only for timing, which C does not record.
- **GoogleTest** is 1.18.0 from MacPorts; C has no Homebrew. CMake found it, so the build did not fetch
  and compile its own copy, which the runbook says warns under AppleClang 21.

## Departures from the runbook

- **Not independent in the write-up.** The session read the READMEs of I and Z, and I's `report.md`,
  before it reached the instruction not to. The script alone decides each check, so the results are unaffected.
- **Worktree.** Another worktree, `nice-curran-548e06`, had the branch. The runbook says to work
  there; instead that clean worktree was detached at its commit (`f2eab162`) and the branch switched to in
  this session's worktree.
- mpmath was missing and was installed in `~/libstats-venv` with the user's agreement.

## Recommendation and decision

Recommended: C passes, and nothing found here holds up the freeze. User's decision
[2027-01-02]: **accepted as a pass**.
