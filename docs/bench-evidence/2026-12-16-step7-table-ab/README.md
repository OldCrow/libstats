# Step 7 table A/B: the candidate header and the per-machine runs

`dispatch_thresholds.h.candidate` is the header each machine's A/B runs against (PLAN.md,
step 7 runbook, "Deriving"). It is the current header with two changes:

- **Rows:** `scripts/derive_threshold_rows.py` in its v3.0.0 mode, which reads the four spaced
  bundles at margin 1.25, with rule 2 and the four decision sets off [user, 2026-12-16]. 119
  values changed (Z 18, K 31, I 42, M 28), the same as variant B of
  `../2026-12-16-step7-dry-derivation/`. Step 7b re-captures with the code-layout options:
  I's bundle of 2026-12-19 (`…_sha-ee154c8`) changes 46 kAvx values; K's spaced-v2 bundle
  of 2026-12-19 (`…_sha-7a37440`) changes 25 kAvx2 values; M's spaced-v2 bundle of
  2026-12-19 (`2026-12-19T19-21-10Z_…_sha-7a37440`) changes 31 kNeon values. I's and Z's
  bundles are re-captured under spaced-v2 (PLAN.md, step 7b).
- **Costs:** `scripts/derive_row_costs.py` on the same four bundles: the median over three runs
  and 10,000–100,000 [user, 2026-12-16: keep the median]. The cost note no longer says
  PROVISIONAL. The two older PROVISIONAL notes above the kNeon and kAvx2 tables describe the
  rows being replaced; the final commit rewrites them.

Rebuild it from a clean tree (this reproduces the file byte for byte):

```bash
python3 scripts/derive_threshold_rows.py --out /tmp/rows      # writes dispatch_thresholds.h.proposed
python3 scripts/derive_row_costs.py kNeon=<M bundle> kAvx=<I bundle> kAvx2=<K bundle> kAvx512=<Z bundle>
# paste the four RowCostTable definitions over the proposed header's, with the
# data/profiles/dispatcher/ prefix on each bundle line, and the new cost note
```

## Runs

Each machine runs `scripts/table_ab_run.sh --table <its table>`. Each run's directory
(`build-ab/runs/<id>/`) is copied here as `<machine>/`: `logs/`, the four `tab_*.csv`,
`derive/rows_<table>.txt` and `judge.txt` (`scripts/table_ab_judge.py`). Z follows the
runbook's manual steps.
