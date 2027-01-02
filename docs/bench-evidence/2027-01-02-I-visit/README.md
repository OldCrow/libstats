# The visit before the freeze on I

PLAN.md, "Joint visit runbook". Machine I: i7-3820QM (Ivy Bridge, AVX without FMA), Linux Mint,
kernel 7.0.0-56, GCC 13.3.0, governor `schedutil`. Commit `7bd6c334`, against `02acb4ab`.

## The six checks [2027-01-02, 00:32 to 01:01]

**PASS**, first attempt. Table: `report.md`.

| Check | Result | Found |
|---|---|---|
| `results` | pass | 123 tests passed, no compiler warning. 2,035 fixed rows, 1,155 off-grid rows and 1,638 batch hashes moved, all on the list |
| `score` | pass | 0 contract violations, 0 rows skipped. Fixed: 427 values clearly better, 25 clearly worse. Off-grid: 343 better, 5 worse. None too far off |
| `layout` | pass | the expected options, no warning |
| `gap`, `auto`, `capture` | pass | all three build and finish; `capture` reports `spaced-v3` |

Notes, none a failure:

- Five truncated normal methods with array x are on the list but did not move here (`bits.txt`); the
  runbook calls this a note.
- `score-fixed.txt` shows a relative error of 1.0 for the F(2, 0.2) log-density at x = 1e-300. The true
  value is about 1e-300 in size and the library returns 0; `02acb4ab` scores the same.

## Departures from the runbook

- The work folder was `~/Development/runs/libstats/visit`, not `~/libstats-visit`: the user's rules keep
  run output out of `$HOME`, and the scripts refuse a folder in the checkout. The runbook now says so.
- Python was `~/.venvs/fleet-oracle/bin/python`, which has mpmath.

## Head check [2027-01-02, 01:55 to 03:17]

**Within its limit.** Smoke first (`complete`), then `RESULT: complete`: five passes of `align` and
`alignshort`, run from a terminal with Claude closed, each behind the 0.30 load gate. Tables:
`head/heads.txt`, `head/report.md`. Ignore the F9 verdict in `report.md`, as the runbook says.

- **No cell over 1.03x of the old build**: the worst is 1.019x, Gaussian LogPDF at 2,048, aligned. At
  1,024 the worst is 1.009x and the median 0.914x; at 2,048, 1.019x and 0.923x. So 1,024 is not too low for I.
- **The seven rows**, 8 bytes off against aligned. Five are still over 1.10x, which was accepted beforehand:

  | Row | old | new |
  |---|---|---|
  | Exponential LogPDF at 4,096 | 1.30 | 1.11 |
  | Exponential LogPDF at 16,384 | 1.25 | 1.12 |
  | Exponential LogPDF at 102,400 | 1.15 | 1.06 |
  | HalfNormal LogPDF at 4,096 | 1.29 | 1.13 |
  | HalfNormal LogPDF at 16,384 | 1.25 | 1.13 |
  | HalfNormal LogPDF at 102,400 | 1.16 | 1.07 |
  | Uniform PDF at 4,096 | 1.28 | 1.11 |

  Uniform PDF at 16,384, not one of the seven, is at 1.12x (old 1.25x).
- **256 and 512 elements**, where the library makes no head. Time with the probe's head over time without, same
  misaligned output, new build, median of 12 rows: 0.94 at 256 (8 and 16 bytes off); at 512, 0.97 (8
  off) and 0.96 (16 off). The best row is 0.86; the worst 1.01. A lower limit is a possible gain for a later release.
- **Steady**: 0 of 180, 0 of 180, 0 of 240 and 9 of 240 cells (3.8%, `alignshort-old`) differ by over 10%
  between passes; the limit is a tenth.

## Recommendation and decision

Recommended: I passes; keep `kAlignedHeadMin` at 1,024 for v3.0.0, and consider a lower limit later.
User's decision [2027-01-02]: **accepted as a pass**.
