# 40, 45 or 50 µs of work before AUTO goes PARALLEL, Zen 4 (2026-12-27)

`dispatch_gap_bench --figures` of `proto/dispatch-by-work` at `9eb6c027`, clang-cl, AVX-512, three
passes, screen locked. Valid: complete, clean tree, no standby, every gate quiet, and AUTO chose as each
figure says in every cell. Here the pool rests exactly the named gap, unlike in
`2026-12-27-Z-dispatch-gap/`.

`judge.txt` is the pre-set judgement: **neither 40 nor 45 µs replaces 50 µs.** Both have the milder
worst gap (rule 2), and both lose too often after 20 and 60 ms (rule 1).

Mean slowdown against the faster forced arm, cells of 41–53 µs only:

| Figure | 2 ms | 20 ms | 60 ms | 20 ms, asleep |
|---|---|---|---|---|
| 40 µs | 0.1% | 3.1% | 6.9% | 5.3% |
| 45 µs | 10.1% | 1.5% | 3.4% | 2.8% |
| 50 µs | 21.6% | 1.7% | 1.5% | 2.4% |

Every cell lies near the threshold, so these means are larger than those of the two earlier runs, which
covered a wider range of work. Do not compare them.

## What the rule does not show

Found after the run was read; `figure_tradeoff.txt` holds the numbers.

- 50 µs stayed by default. Rule 1 was not applied to it, and it would fail: at 53 µs, 11% of the cells
  lose more than 1.10× after 20 ms and 15% after 60 ms.
- After 2 ms PARALLEL gains 1.25× in the median at 41 µs already, and no cell from 41 to 48.5 µs
  loses more than 1.10×.
- No figure is best after every gap. The choice is which callers to favour.
- Gaps under 2 ms were not timed.
