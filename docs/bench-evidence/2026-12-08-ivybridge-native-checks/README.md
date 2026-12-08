# I native checks, 2026-12-08

Step (3) of "Implementing the decided rule" in dev's `PLAN.md`, run by its
"Native-checks runbook" on I: Ivy Bridge i7-3820QM, 4C/8T, AVX without FMA,
Linux Mint 22.3 (kernel 7.0.0-44), GCC 13.3.0, governor `schedutil` before
and after. Prototype head `6732e4e` (library as `3e96f77`), corvus v1.2.1.
No timing here is a result; the machine ran no other build, and the one
other process was the Claude Code session that launched the script. The
1-minute load was 0.37 at the start, 2.5 at the guard (falling from the test
step) and 2.4–3.2 during the probe. Script: `i_native_checks.sh.txt`; full
log: `run.txt`.

The script copy is the one corrected after the run. As run, it counted
`BitIdentical=1` strings, which the probe's CSV never prints, so `run.txt`
reads "BitIdentical=0 rows: 0" and "BitIdentical=1 rows: 0". The copy now
counts the `BitIdentical` column by its header name; on these three
`lib_rule` files it prints `data rows: 96, BitIdentical 1: 96, not 1: 0`.
Nothing else in the script changed and nothing was rerun.

**No stop condition was met.**

| Step | Result |
|---|---|
| (a) `system_inspector --quick` | AVX, no FMA, 8 logical / 4 physical cores |
| (b) Release build, all targets | 0 warnings |
| (c) correctness, `-LE "timing\|benchmark"`, `-j 4` | 138/138 (`ctest_summary.txt`) |
| (d) identity, default (8) threads | `calls=4779 mismatched=0 hash=2bbe58c1e650ecc5`, exit 0 |
| (d) identity, `LIBSTATS_THREAD_COUNT=4` | `calls=4779 mismatched=0 hash=2bbe58c1e650ecc5`, exit 0 |
| (d) identity, `LIBSTATS_THREAD_COUNT=7` | `calls=4779 mismatched=0 hash=2bbe58c1e650ecc5`, exit 0 |
| (d) scalar control | `mismatched=1926`, exit 2 (Z: 2,142; K: 1,935; M: 1,701) |
| (e) slow-worker guard, `until-fail:10` | 10/10 pass (`guard10.log`) |
| (e) the guard binary, ten more runs | 10/10 pass, 50 trials (`fixed_guard.txt`) |
| (f) probe build, g++ `-Wall -Wextra` | 0 warnings |
| (f) `lib` rule, three passes | 96 data rows, all `BitIdentical` 1; header `T=8`, `ecpus=0` |

The hash is the same at the three thread counts and differs from the other
tiers' (Z `8b24693940573814`, K `adb0bb765d3e93d`, M `4f4cfc92e89b7c79`), as
the runbook expects.

## The guard under `schedutil` (what I adds)

The timed check is the one a ramping clock could break. It held in every
run. `ctest --repeat until-fail:10` passed ten times; it prints no numbers
on a pass, so the script then ran the binary ten times directly. In those 50
trials the slow thread ran 8,192 of 131,072 elements in 49 and 7,680 in one,
against a bound of 12,288 (3/4 of the even share of 16,384). The calls took
80.19–80.25 ms in 49 trials and 75.18 ms in one, against a bound of 120 ms
(0.75 of the 160 ms an even share costs). No failure, so no pair of numbers
to report.

The guard was not run against the even split here: K showed that on macOS
and Z on Windows, and the runbook does not ask it of I.

## The `lib` rule control (`lib_rule*.txt`)

On I every call is a P call. In all 48 `#lib` lines across the three passes,
`CallsOnE=0` and `OverOnP=0`. The runners never exceed the floor's helpers
plus one:

| Row, size | `ElementsPerHelper` | `FloorHelpers` | median / max `RunnersOnP` |
|---|---|---|---|
| Poisson 10,000 | 657 | 7 | 4–7 / 8 |
| Poisson 15,000 | 657 | 7 | 5–7 / 8 |
| LogNormal 10,000 | 1,811 | 5 | 5–6 / 6 |
| LogNormal 15,000 | 1,811 | 7 | 5 / 8 |

kAvx's floor asks for 15 and 22 helpers on Poisson and 8 on LogNormal
15,000, which the pool of 8 caps at 7. The median is 5 in most cells where
the floor allows 8 runners: the count is of threads that ran a piece, and at
these sizes the work is often claimed before every woken helper arrives.
The timings in these files are not a result.
