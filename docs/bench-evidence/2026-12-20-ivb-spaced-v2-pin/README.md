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

## Cause: one copy of the reference loop per caller

`refStepNs()` and `tputStepNs()` were `inline`, so the compiler placed a copy of each loop in
every caller: the `ClockPin` constructor (which sets the level), `waitForLevel` (the probes),
and every distribution's `timeCellSpaced` instantiation (27 in `strategy_profile`, `objdump`).
The latency chain waits on its multiply and runs the same wherever it sits. The throughput
loop is bound by the front end, and on Ivy Bridge its speed depends on the copy: `probe/`
(`tputprobe.cpp`, the unmodified header, built `g++ -O2`, run with 3 spinners) reads the level
copy at 0.59 ns a step and the other copies at 0.42 (−28%); in one of five runs one copy read
+19%. Built against a copy of the header with both functions `noinline`, every context reads
within 0.3% of the level (`probe/noinline_spinners3.txt`), and the level varies 0.13% across
six processes. The AVX warm-up, memory traffic and the preceding work make no difference.

## Fix (uncommitted prototype at `c64d7ad`)

`tools/bench/sustained_timing.h`: both reference functions `LIBSTATS_BENCH_REF_FN`, which is
`__attribute__((noinline, aligned(64)))` under GCC and Clang and `__declspec(noinline)` under
MSVC: one copy, at a fixed alignment. `fixed/` is the same Uniform smoke rebuilt with it: 0 of
168 cells off the level, 12 retakes, 1 level wait (1.5 s), 109 s, clock check OK.

## A second fault, found with the first fixed: AUTO cells of pass-through rows

`ab_passthrough/` is `scripts/table_ab_run.sh --table kAvx --smoke` (Bernoulli only) with the
first fix. Across the two binaries the throughput levels agree (0.55811 and 0.55835, 0.04%),
but the new pass has 9 of 115 pinned cells off the level (7.8%, FLAG): exactly Bernoulli's
AUTO cells at LogPDF 4096 and 5120 and CDF 4096 to 10240, throughput +17% to +41%, latency
+3% to +8%. `table_ab_bench` decided whether an AUTO cell is single-threaded by asking the
dispatcher with the case's own row. Bernoulli's span overloads call `binomial_`'s, which
dispatch on Binomial's row (4096 in both tables), while the candidate's Bernoulli row says
LogPDF 7168 and CDF 12288; so these cells were pinned, spinners busy, while the call ran on the
pool. The old table's Bernoulli row matched Binomial's, so the old pass was clean. The same
holds for every row whose batch call passes through: Bernoulli (Binomial), ChiSquared and
Erlang (Gamma), Geometric (NegativeBinomial), Cauchy LogPDF (StudentT), InverseGamma PDF and
LogPDF (Gamma). `strategy_profile` times forced strategies only, so captures are unaffected.

Fix (uncommitted, with the first): for AUTO, `table_ab_bench` runs the call once untimed and
pins the cell only if that call woke no helper of the global pool
(`ThreadPool::getSubmittedTaskCount`), which follows whatever row the library dispatched on.

## With both fixes, not quiet

`ab_fixed/`: the same A/B smoke with both fixes, at load 2.0–2.7 (this session and the desktop
running). Both binaries build with 0 warnings; both passes pin the same 105 cells; throughput
levels 0.55762 and 0.55835 (0.13%). Off the level: new 3 (2.9%, FLAG), old 1 (1.0%), the
VECTORIZED cells at 400,000 and 500,000 (throughput +2.3% to +3.4%, latency on level), which
were on level in the first smoke. `probe/tputprobe2.cpp` (one-copy header) reads the reference
on level after an AVX read-and-write of 400,000 and 500,000 elements, so the cell's work is not
the cause; the same process later read +12% for a while with latency unchanged, a busy SMT
sibling, which is what the throughput reference is there to catch. In another run the pin took
its level while disturbed (throughput +29%) and every later sample read 22.6% below it;
`check_run_clock.py`'s cross-run level check flags such a run. Whether any off-level share is
left on a quiet machine is for the quiet capture to show: the 7c sitting stops before the A/B
on a flag, a timed-out wait or an irregular share above 2%.

## Consequence (before the fix)

A capture under spaced-v2 on I as it stands would be FLAGGED in every run, and level waits
would add about 3.7 s per single-threaded cell (4,536 per run: about 4.6 h per run). I's 7c
sitting is stopped before any quiet run; the cause and the fix (pin code in
`tools/bench/sustained_timing.h`) are the user's call.
