# Step 7 dry-run derivation (K, 2026-12-16)

A dry run of `scripts/derive_threshold_rows.py` on the four spaced bundles,
at dev `f5fce24`. Nothing was applied to the header and the tracked script was not edited.
Analysis and recommendations: PLAN.md, step 7 runbook, "Dry-run derivation".

| Table | new (spaced, gap 2000 us) | prev |
|---|---|---|
| kAvx512 | `2026-12-14T00-34-17Z_…_sha-850e05a` | `2026-11-24T07-53-40Z_…_sha-164cbce` |
| kAvx2 | `2026-12-14T21-01-41Z_…_sha-ca031b6` (Z direction: `2026-12-14T03-38-09Z_…_sha-850e05a`) | `2026-10-13T13-11-55Z_…_sha-d1adc95` |
| kAvx | `2026-12-15T03-44-20Z_…_sha-d5a5044` | `2026-11-21T21-09-06Z_…_sha-cfbb992` |
| kNeon | `2026-12-16T20-24-46Z_…_sha-9aeeb87` | `2026-11-22T17-20-47Z_…_sha-cfbb992` |

Every `prev` was captured back to back. Except `164cbce`, each one also
predates #320 (`8c55bfc`).

Variants (`derive_dry.py` is the tracked script with the TABLES above, run
from this directory against the repository's `scripts/`):

- `A/`: the runbook as written, at margin 1.25. Rule 2 (KEEP override) and the four
  user-decision sets (BENCH_CROSSOVER, TAKE_CANDIDATE, KEEP_ROW,
  DROP_OVERRIDE) apply. 95 values change.
- `B/`: the new data alone, at margin 1.25, with rule 2 off and the four sets empty
  (`DRY_CLEAN=1`). 119 values change.
- `C/`: as `B/` at `--margin 1`, to show what the margin alone moves. 149 values change.

`analysis.txt` is `analyze_variants.py .`: per table, B's directions, NEVER
moves, spread-maximum picks, Z-direction differences, and every row where A
and B differ, with the mechanism that decides it in A.
`row_costs_spaced.txt` is `scripts/derive_row_costs.py` on the four `new`
bundles (10,000–100,000), printed, not applied.

Reproduce: `DRY_CLEAN=1 python3 derive_dry.py --out <dir>` (unset for A, add
`--margin 1` for C).
