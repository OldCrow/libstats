# Student-t densities: the fix, checked on M

2026-12-29, 23:37 to 2026-12-30, 00:21. Apple M1, NEON, AppleClang 21.0.0. New: snapshot `39b63720`
of the uncommitted fix on dev's `17ecdbb2`; its `src/` and `include/` equal commit `1d89fd0b`'s. The causes:
`docs/bench-evidence/2026-12-29-C-step44/student-t-trace.md` and K's file of the same name.

**The change.** The densities' last pass no longer tests an infinite range, and in the same pass
notes whether every |x| is below 1e150. If so, and 1/ν is at most 1e8, x²/ν cannot overflow and the
loop that looks for overflowed elements (#159) is skipped.

**Results are the same bits.** `bits.txt`: 38,282 rows and 17,169 batch hashes, 0 differ; 143 of
143 tests pass, 0 warnings. Those batches mix in infinities and NaN, so `overflow_bits.cpp` adds
33,600 batches around the two limits, with and without such values: all identical to dev's.

**Times**, new over old, the median and the range of the passes. No cell was unsteady.

| Row | against | 1,024 | 16,384 | 102,400 |
|---|---|---|---|---|
| LogPDF | step 4.1 (`1b5d45f8`) | 0.66 | 0.63 | 0.66 |
| LogPDF | dev (`17ecdbb2`) | 0.76 | 0.76 | 0.76 |
| PDF | dev | 0.82 | 0.82 | 0.82 |
| Cauchy LogPDF, which calls it | dev | 0.82 | 0.84 | 0.82 |
| LogPDF, one element at 1e200 | dev | 1.01 | 1.02 | 1.03 |
| LogPDF at ν = 300 (scalar loop) | dev | 1.00 | 1.00 | 0.99 |

The first row and the second, but for its 16,384, are from `step44_run.py` behind the quiet gate
(`report-41.md`, `report-dev.md`). The others are from `quick_rows.cpp`, five rounds right after it,
without the gate. No other row changed by more than 1% against dev or takes over 1.02× of its 4.1 time.

**The new test fails without the guard.** `OneOverflowAmongOrdinaryElements` was run with three
defects planted, one at a time: never look for overflows; ignore a small ν; remember only the
last vector's answer. It failed on each. The older overflow test saw only the first.

**Not shown here:** C's loss. M was never slow on this row, so C must time it. The x86 kernels
compile without a warning, but have not run.
