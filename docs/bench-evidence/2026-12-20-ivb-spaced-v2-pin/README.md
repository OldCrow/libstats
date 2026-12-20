# spaced-v2's clock pin on I: every single-threaded cell off the throughput level

Machine I (Ivy Bridge i7-3820QM, 4C/8T, AVX without FMA, Linux, governor schedutil), build
`build-ivb-adopt` at `c94a31e` (Release, GCC 13.3, code-layout options, 0 warnings; L1
139/139). Capture smokes before I's 7c sitting (PLAN.md, runbook "7c"), not quiet (gate
`cpu:100`; Claude Desktop open):

```bash
scripts/capture_dispatcher_profile.sh --build-dir build-ivb-adopt --runs 1 --warmup 3 --gate cpu:100 --only Uniform
LIBSTATS_BENCH_VECTOR_WARM_US=0 <the same>     # warm0/, stopped by `timeout 900`
```

## Finding

`warm100/` (defaults): `clock pin (end): 3 spinners, level 1.43604 ns/step (tol 1.5%), 168
pinned cells, 336 retakes, 168 off the level after 3 tries; throughput level 0.57593 ns/step; 0
irregular ...; 336 waits for the level, 616.6 s in all, 0 timed out`. `check_run_clock.py`:
`168 off the level (100.0%)  FLAG`.

Per cell (`strategy_profile_run1.csv`, the 168 SCALAR and VECTORIZED cells):

| reference | cell / pinned level − 1 | within the 1.5% tolerance |
|---|---|---|
| latency (`RefStep_ns`) | +0.000 to +0.006, median +0.001 | 168 of 168 |
| throughput (`TputStep_ns`) | +0.028 to +0.486, median +0.030 (p10 +0.028, p90 +0.034) | 0 of 168 |

The clock is on the level in every cell; the throughput reference reads a steady 3% above
the level taken when the pin starts, so every cell is retaken twice, counted off the level, and
followed by two level waits. The level waits themselves end on level (0 timed out), so the
probe in the wait and the reference taken inside a cell disagree by about 3% on this CPU.

`warm0/` (vector warm-up off) ran at the same pace (28 cells in 15 min, against 102 s for all
84 under spaced-v1), so the 100 µs AVX warm-up is not the cause.

## Consequence

A capture under spaced-v2 on I as it stands would be FLAGGED in every run, and level waits
would add about 3.7 s per single-threaded cell (4,536 per run: about 4.6 h per run). I's 7c
sitting is stopped before any quiet run; the cause and the fix (pin code in
`tools/bench/sustained_timing.h`) are the user's call.
