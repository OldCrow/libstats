# Placement probes on K, 2026-12-25

MacBookPro14,3 (i7-7820HQ, Kaby Lake, macOS 13.7.8), AppleClang 15.0.0, AVX2,
at `feb6675b`. No compiler warning, self-test passed, no standby event.
Runbook and verdicts: `PLAN.md`, "Probe runbook".

| Files | From |
|---|---|
| `report.md`, `machine.json`, `logs/run.txt`; the `blocking` and `fixup` CSVs and logs | the full run, 14:34–16:21 |
| `first-run/` | that run's `alias`, `pages` and `params` |
| `report-repeat.md`, `machine-repeat.json`, `logs/run-repeat.txt`; the `alias`, `pages` and `params` CSVs and logs | the repeat of those modes, 16:28–17:44 |
| `report-pinned.md` | `probe_analyze.py`, unmodified, on the clock-pinned passes of both runs: `alias` 2, 4, 5 and repeat 2, 4; `pages` 1–5 and repeat 1, 4, 5. Its heading (repeat, 5 passes) comes from the repeat's `machine.json`: ignore it |

For the repeated modes read `report-repeat.md`.

**Machine state.** Ten of the user's own background processes were suspended
(SIGSTOP) during both runs: `photoanalysisd photolibraryd mediaanalysisd
cloudphotod corespotlightd spotlightknowledged biomesyncd
knowledgeconstructiond suggestd iPulse`. Earlier K sittings suspended none.
Malwarebytes and the system's own daemons ran. The output folder's name ended
in `.noindex`, to keep Spotlight out.

## Steadiness

Cells whose passes differ by more than 10%:

| Mode | Full run | Repeat | Pinned passes of both |
|---|---|---|---|
| `alias` (P1, without `buffered`) | 89% | 98% | 17% |
| `pages` (P1, controls) | 18% | 88% | 29% (8 passes) |
| `blocking` (P2) | 0% | – | – |
| `fixup` (P3) | 0% | – | – |
| `params` (#353) | 59% | 0% | – |

Two causes:

- **The clock pin stood down** in `alias` 1 and 3 and `params` 2 of the full
  run, and in `alias` 1, 3 and 5 and `pages` 2 and 3 of the repeat. Their
  clock step was 6–10% shorter than the pinned one, mostly enough to cross the 10% line. Ratios
  within a pass are barely affected; absolute costs that mix passes are, so read
  F9 in `report-pinned.md`.
- **Slow cells.** In 4.0% of the cell-passes of `alias` (369 of 9,120) and of
  `pages` (258 of 6,480), even the fastest call took over 2× the cell's best
  (`slow_cells.py DIR...`). Pages' near cells include real F1 cases. The usual
  multiples do not depend on the offset: about 7.2× for the AVX loops 16 bytes
  off, 6.2× for Gaussian, 2.7× for Laplace. They come in runs of consecutive
  cells more often than chance would give, and in pinned passes the reference clock was on
  its level.
  `blocking`, `fixup` and `params` have none above 1.5×; `blocking` and `params`
  time a cell for 0.4 s, `alias` and `pages` for 0.12 s. That fits spells of a
  few tenths of a second [not tested; source unknown].

F1 holds and F9 matters in all three reports; only the ratios and slow offsets
move.
