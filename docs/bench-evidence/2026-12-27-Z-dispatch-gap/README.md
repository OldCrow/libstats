# From how much work PARALLEL pays after an idle pool, Zen 4 (2026-12-27)

`dispatch_gap_bench` of `proto/dispatch-by-work` at `533026ba`, clang-cl, AVX-512, three passes, screen
locked. Valid: complete, clean tree, no standby, every gate quiet.

`judge.txt` is the pre-set judgement: **28, 30, 35 and 40 µs fail, 50 and 70 µs pass.** It can only
rule a figure out.

The gaps' names understate the pool's rest. Each PARALLEL call follows two VECTORIZED ones, so the
helpers rest three gaps: about 6 ms (`busy2`) and 60 ms (`busy20`, `sleep20`).

`gap_regret.txt`, written after the run was read, gives the slowdown against the faster forced arm.
In the mean, 50 µs costs at most 1.0% after any gap, 40 µs 2.1%, 35 µs 4.5% and 28 µs 11.1%.

## Why this run and the one of 2026-12-26 disagree

That run had PARALLEL gain 1.19× at 26–31 µs of work; this one has it lose 11% at 29 µs. `idle/`
holds a test of that: the earlier program on six distributions and `idle_bench`, in turns in one session,
twice each, no standby. It explores; it is not a record.

- The earlier program repeats its result (1.19×), so the machine did not change.
- The pool's rest decides. Median gain over six cases, both rounds, the caller busy, one arm repeated:

  | Pool idle | 29 µs | 37.5 µs | 45 µs | 55 µs |
  |---|---|---|---|---|
  | 2 ms | 0.99 | 1.02 | 1.07 | 1.27 |
  | 6 ms | 0.89 | 0.97 | 1.02 | 1.18 |
  | 20 ms | 0.87 | 0.94 | 0.99 | 1.13 |
  | 60 ms | 0.83 | 0.91 | 0.95 | 1.05 |
  | 20 ms, caller asleep | 0.77 | 0.92 | 0.95 | 1.10 |

- At 2 ms a cell's median falls in one of two groups, about 26 or 32 µs for 29 µs of work; from 6 ms on
  only the slow one is left. So 2 ms is the edge of the cheap wake.
- Not explained in full: at 2 ms the earlier program reads 1.19× where `idle_bench` reads 0.99×, or
  1.15× with the arms in turns. The earlier program warms each cell for 150 ms and retakes
  irregular ones, keeping the steadiest, which may favour the fast group [inferred].

`idle_bench.cpp` was built by hand against the prototype's library; `model_*.csv` are the earlier
program's rows.
