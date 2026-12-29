# Step 4.4 check on K, 2026-12-29

MacBookPro14,3 (i7-7820HQ, Kaby Lake, macOS 13.7.8), AppleClang 15.0.0, AVX2.
Old `ce9a9429` (before step 4.4), new `3ed57937`. 0 compiler warnings, self-tests
passed, on mains power, every gate settled. Runbook and limits: `PLAN.md`,
"4.4 check runbook".

| Files | From |
|---|---|
| `report.md`, `machine.json`, `logs/run.txt`; the `spacings` and `slowcells` CSVs and logs | the full run, five passes, 07:48–09:59 |
| `first-run/` | that run's `blocking` and `align` |
| `report-repeat.md`, `machine-repeat.json`, `logs/run-repeat.txt`; the `blocking` and `align` CSVs and logs | the repeat of those modes, 10:50–12:00 |
| `report-pinned.md` | `step44_analyze.py`, unmodified, on the clock-pinned passes of both runs. Its heading (repeat, 5 passes) comes from the repeat's `machine.json`: ignore it |
| `report-step42.md` | step 4.2's timing, three passes, 10:05–10:46: old `1b5d45f8`, new `3ed57937` |
| `bits-42.txt`, `bits-44.txt` | the bit comparisons, 2026-12-28 |
| `student-t-trace.md`, `student_t_passes.cpp`, `jumps_on_boundary.py` | C's Student-t loss, examined on K, and the test of the layout option |
| `slow_cells.py` | the slow-cell count below: `slow_cells.py . first-run` |

The full run's libraries were built just before it, so its log names no compiler;
the repeat's log does.

**Bits.** 4.4 passes: no row and no batch hash differs, 143 of 143 tests pass.
**4.2 ends in `RESULT: FAIL`: 6 of 26,884 rows moved.** All six are Gumbel batch PDF and
LogPDF of a NaN, at three parameter pairs, and only the NaN's sign changed. The
scalar results, the off-grid rows and the 17,169 hashes are the same. Accepted
[user, 2026-12-29]: the "Step 4.2 plan" excepts the sign of a NaN. Likely cause: 4.2 dropped
Gumbel's last loop, which wrote `quiet_NaN()` [read from the diff, not tested].

**New against old: the limit is met** in all reports. On the pinned passes the worst
is 1.01×. Gaussian LogPDF takes 0.35–0.66 of its old time, Gaussian PDF 0.86–0.98,
Student-t LogPDF 0.91–1.00.

**F2, blocks of 1,024: no gain over 1.10×.** Best 1.06× in the full run and 1.07×
in the repeat; 1.09× in the estimate without the calls.

**F9, short first block: fails its limits.** No row costs over 1.10× with the
output off, so there is none to cure; the head slows 26 of 72 rows by over 3%
(28 in the repeat), Uniform PDF by up to 1.20×.

**Step 4.2: the limit is met.** Worst 1.015×, Student-t LogPDF at 1,024.

**Slow cells: the limit is met, for aligned buffers.** The longest spell is 35 ms,
and 1 of 3,277 cells ran over 1.5× the median. But the test uses aligned buffers only, and
in `align` slow cells depend on the output's alignment. Cells over 1.5× their
median, both 4.4 runs together:

| Output | slow |
|---|---|
| 8 or 16 bytes off | 37 of 1,440 (2.6%), up to 3.7×; in 30 the fastest call is slow too |
| the same, with a short first block | 0 of 1,440 |
| aligned, `align` | 0 of 720 |
| aligned, `blocking` | 0 of 2,800 |

Such a cell stays slow for its whole 0.12 s, so the retake rule misses it. Whether
a 0.25 s cell can do the same is not tested. The step 5 capture aligns its
outputs (`bench_buffers.h`), so it should not be exposed. Cause unknown.

**F1, page spacings (no limit).** The effect belongs to the pass, not to the
library: at 1,024 elements, output 64 bytes past the input, the worst spacing over the
median of its pass is

| Kernel | old, passes 1–5 | new, passes 1–5 |
|---|---|---|
| Gaussian LogPDF | 1.78, 1.28, 1.08, 1.01, 2.54 | 1.37, 1.00, 1.05, 1.01, 1.01 |
| Laplace LogPDF | 2.53, 1.34, 1.27, 1.00, 4.06 | 1.11, 1.00, 1.13, 1.00, 1.00 |
| Uniform CDF | 1.66, 1.08, 1.11, 1.00, 2.33 | 1.21, 1.00, 1.14, 1.05, 1.00 |

The three kernels rise and fall together, as on Z. The new build's calmer
passes do not show a gain: Laplace and Uniform did not change in 4.4.
Half a page off, no row has a slow spacing on the pinned passes.

## Steadiness

Cells whose passes differ by more than 10%:

| Mode | Full run | Repeat | Pinned passes of both |
|---|---|---|---|
| `align`, old / new | 81% / 94% | 67% / 73% | 8% / 14% |
| `blocking`, old / new | 22% / 1% | 37% / 2% | 1% / 4% |
| `spacings`, old / new | 90% / 84% | – | 0% / 0% (full run only) |

The clock pin stood down in `align-old` 2 and 4, `align-new` 1–3, `blocking-old`
1, `spacings-old` 2 and 3, `spacings-new` 1 and 3 and `slowcells` 1 and 2 of the full
run; in `align-old` 2 and 5, `align-new` 2 and 5 and `blocking-old` 1 of the
repeat; and in `align-old` 3 of step 4.2's run. Such passes ran at a clock step up to 10%
shorter. Every verdict is the same in all reports, so `align` and `blocking` were not repeated a
third time.
