# Student-t densities: the fix, checked on C

2026-12-30, 08:41 to 10:53. MacBookPro16,1, i9-9880H (Coffee Lake), AVX2, macOS 26.7.5,
AppleClang 21.0.0. New: `c40797de` (the fix is `1d89fd0b`). C's loss and its cause:
`docs/bench-evidence/2026-12-29-C-step44/student-t-trace.md`. M's check of the same fix:
`docs/bench-evidence/2026-12-29-M-student-t/`.

**The loss is gone.** Student-t LogPDF was at 1.10× of its step 4.1 time at 1,024 elements and
1.08× at 4,096. The limit is 1.05×; no size in any pass is over 1.00×.

**Results are the same bits.** `bits.txt`, against dev's `17ecdbb2`: 38,282 rows and 17,169
batch hashes, 0 differ; 143 of 143 tests pass, 0 warnings. M's `overflow_bits.cpp`, 33,600
batches around the two limits, also gives the same output for both builds (sha256
`e19844d8d3ab…`). This is the first run of the kernel on x86.

**LogPDF against step 4.1** (`1b5d45f8`), new over old:

| Elements | median of 3 passes | range | pass 3 | clock divided out: median, worst |
|---|---|---|---|---|
| 1,024 | 0.80 | 0.71–0.82 | 0.80 | 0.80, 0.81 |
| 4,096 | 0.79 | 0.71–0.85 | 0.79 | 0.79, 0.79 |
| 16,384 | 0.76 | 0.74–0.76 | 0.76 | 0.76, 0.77 |
| 32,768 | 0.79 | 0.68–0.90 | 0.79 | 0.79, 0.80 |
| 102,400 | 0.74 | 0.66–0.84 | 0.74 | 0.74, 0.79 |
| 512,000 | 0.73 | 0.64–1.00 | 0.73 | 0.73, 0.79 |

**The run is unsteady, but not where it decides.** The clock pin stood down in 5 of 12 runs, all
in passes 1 and 2, and up to 90% of a mode's cells differ by over 10% between passes. In pass 3 it
held for all four runs. The last column divides each time by the clock step measured beside it
(`tput_step_ns`), which takes out most of the spread: the 1.00 at 512,000 becomes 0.79. 16,384
elements are from the `align` mode, the others from `blocking`.

**No other row breaks the limit.** The highest medians are Gaussian CDF's: 1.04× at 1,024 and
4,096, with the clock divided out 1.04× and 0.99×.

**Other rows against dev**, from M's `quick_rows.cpp`, median of five rounds:

| Row | 8 | 64 | 1,024 | 16,384 | 102,400 |
|---|---|---|---|---|---|
| LogPDF | 0.85 | 0.77 | 0.74 | 0.77 | 0.79 |
| PDF | 0.90 | 0.84 | 0.78 | 0.80 | 0.80 |
| Cauchy LogPDF, which calls it | 0.92 | 0.87 | 0.79 | 0.79 | 0.79 |
| LogPDF, one element at 1e200 | 0.99 | 0.99 | 1.00 | 0.99 | 1.01 |
| LogPDF at ν = 300 (scalar loop) | 1.00 | 0.99 | 1.02 | 1.00 | 0.98 |

These ran without the quiet gate, right after the timing run, at a load of about 9. Single rounds
spread by up to 15%, so the last two rows show no change and no more.

| File | What it is |
|---|---|
| `bits.txt` | summary of `scripts/sweep_ab.sh` |
| `report-41.md`, `41-*.csv`, `machine-41.json`, `logs/` | `scripts/step44_run.py --only blocking,align --passes 3` |
| `quick_rows.csv` | round, build, row, elements, ns per element |
