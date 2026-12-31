# Slow-cell check, Z (Ryzen Zen 4, AVX-512), 2026-12-31

`python scripts/step44_run.py --machine Z --only slowcells --out DIR` at `21ab2c36`,
11:49 to 12:18, desktop idle. Five passes, all behind the quiet gate; no standby
events. The question: can a slow spell fill the dispatcher capture's 0.25 s cell?

**No: 0.25 s cells stand.** The longest spell lasted 27 ms. None of the 791 cells of
250 ms was slow from start to finish, the kind the capture's retake rule misses; one
was slow in part.

| File | Holds |
|---|---|
| `report.md` | the analysis, from `scripts/step44_analyze.py` |
| `slowcells-new_1.csv` to `_5.csv` | the passes |
| `machine.json`, `logs/` | the machine's settings and the run's log; the build logs are left out |

In pass 4 the clock pin stood down: 18% of its samples were off the clock it holds.
Its spells were the shortest of the five, so the answer does not rest on it.
