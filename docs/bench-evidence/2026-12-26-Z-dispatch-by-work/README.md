# Dispatch by work against the table, Zen 4 (2026-12-26)

Prototype `proto/dispatch-by-work` at `9e2a436a`, clang-cl, AVX-512, three passes, screen locked.
Valid: complete, clean tree, no standby, every gate quiet, no helper count changed between passes.

`judge.txt` is the pre-set judgement: **by work at 50 µs is not adopted by the rule.** On the
profiled parameters it is slower than the best path by 2.0% in the mean, against 1.2% for a table
derived from the same run's other passes, and 3.3% of its cells are over 1.25×, against 0.6%.

`work_figure.txt` looks for the cause and was written after the run was read. All 62 cells over
1.25× stayed VECTORIZED too long; none went PARALLEL too early. The figure is too high:

| Rule | profiled: mean / over 1.25× | other parameters: mean / over 1.25× |
|---|---|---|
| fresh table, 1.25× margin | 1.2% / 0.6% | 4.3% / 6.7% |
| fresh table, no margin | 0.0% / 0.0% | 1.5% / 2.7% |
| work, 50 µs (as run) | 2.0% / 3.3% | 2.1% / 4.0% |
| work, 30 µs | 0.5% / 0.1% | 0.4% / 0.2% |

- At 30 µs, 9–11% of the PARALLEL calls gain less than 1.25× (fresh table with the margin: 1–2%).
- Below 25 µs the figure has no effect: a batch wakes no helper under 25 µs of work.
- `work_figure.py` needs the prototype's `dispatch_thresholds.h`. It models the choice from the
  forced arms; no build has run at 30 µs.
- `work_figure_fine.txt`: steps of 1 µs from 25 to 34, and the gain by band of work. 28 to 35 µs
  all pass the rule; 35 is the one that keeps the 1.25× margin.
