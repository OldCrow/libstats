# Placement probes on C, 2026-12-25

MacBookPro16,1 (i9-9880H, Coffee Lake, macOS 26.7.5), AppleClang 21.0.0, AVX2,
at `dd5615ea`, 19:39–22:20. No compiler warning, self-test passed, no standby
event. Runbook and verdicts: `PLAN.md`, "Probe runbook".

| File | What it is |
|---|---|
| `report.md`, `machine.json`, the CSVs, `logs/` | the one full run, five passes |
| `report-pinned.md` | `probe_analyze.py`, unmodified, on the clock-pinned passes: `alias` 1, 2, 4; `blocking` 3–5; `params` 1, 3, 5; all of `pages` and `fixup`. Its heading's "5 passes" comes from `machine.json`: ignore it |
| `slow_split.py` | counts slow cells near an alias and away from it |

**Machine state.** Nine of the user's background processes were suspended
(SIGSTOP) during the run and resumed after it: K's list without `biomesyncd`,
which was not running. The output folder's name ended in `.noindex`.

## Steadiness

Cells whose passes differ by more than 10%:

| Mode | All passes | Pinned passes |
|---|---|---|
| `alias` (P1, without `buffered`) | 73% | 1% (3 passes) |
| `pages` (P1, controls) | 12% | the same: all five were pinned |
| `blocking` (P2) | 100% | 0% (3 passes) |
| `fixup` (P3) | 0% | the same |
| `params` (#353) | 97% | 0% (3 passes) |

**The clock pin stood down** in `alias` 3 and 5, `blocking` 1 and 2 and `params`
2 and 4: 6 of 25 passes. The unpinned clock step was 11–13% shorter (1.096–1.121
against 1.261 ns), which alone crosses the 10% line. In `pages`, 32 of the 38
unsteady controls are one bare loop at 16,384 elements (`loop-avx2`).
No mode was repeated.

The verdicts are the same on all passes and on the pinned ones, except F2's
count: 4 cells on all passes, 9 on the pinned.

## Slow cells: not K's

Cell-passes whose fastest call took over 2× the cell's best (`slow_split.py`):

| Mode, cells | C | K, both runs |
|---|---|---|
| `alias` | 0 of 4,560 | 360 of 9,120 |
| `pages`, controls | 0 of 1,620 | 111 of 3,240 |
| `pages`, near an alias, n 1,024 | 18 of 540 | 72 of 1,080 |
| `pages`, near an alias, larger n | 0 of 1,080 | 79 of 2,160 |

K's slow cells fall on every kind of cell. C's fall only near an alias at 1,024
elements, in one or two passes of five, up to 7.7×. The clock was on its level in
them. That points to the page spacing a pass gets, not to spells of time [not
tested].

K's `slow_cells.py` counts 4 in `alias` here. They are an artefact: it divides by
the reference clock, and one bad reading (5.06 ns in `alias_5`) made the cell's
other four passes look slow. K's own counts hardly change on raw times (360
against 369).
