# E1 across the four machines: one view of the caller question

2026-12-01, Z. No new measurement: `e1_cross.py.txt` reads the committed E1
records of all four machines through K's loader
(`../2026-12-01-kabylake-e1-followup/analyze_e1b.py.txt`), and `e1_cross.md` is
its output.

| Machine | Folder | Logical threads |
|---|---|---|
| K | `../2026-12-01-kabylake-e1-followup/` (the per-thread-copy matrix) | 8 |
| I | `../2026-12-01-ivybridge-e1-sched/` | 8 |
| M | `../2026-12-01-m1-e1-sched/` | 8 |
| Z | `../2026-12-01-zen4-e1-sched/` | 12 |

Per machine, at logical and logical−1 threads, quiet and with two spinners: per
row, size and gap, `even` in ns per element; `guided`, `guidedNC`, `claim16`,
`claim16NC` and `vec` as fractions of `even` (mean of the rounds); and
`guided`/`guidedNC`, below 1 where the caller taking part is faster. Then the
traced first-worker start with the caller (`guided`, `claim16`) against without
(their NC). The closing table gives the `guided`/`guidedNC` range per machine,
condition, costly or cheap row, and back to back or after a gap (both thread
counts).

Rerun from the prototype worktree root:
`python e1_cross.py.txt .` (Python 3, standard library only; the script finds
the four folders under `docs/bench-evidence/`).

The reading of these tables is in dev's `PLAN.md`, step 5, "E1 across all four:
preliminary analysis".
