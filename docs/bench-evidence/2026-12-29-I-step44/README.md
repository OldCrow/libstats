# Step 4.4 check on I, 2026-12-29

i7-3820QM (Ivy Bridge, AVX without FMA), Linux 7.0.0-56, GCC 13.3.0,
`intel_cpufreq` with governor `schedutil`, on mains power. Old `ce9a9429`
(before step 4.4), new `9eb7968c`, whose `src/` and `include/` are those Z, K
and C timed. 0 compiler warnings, self-tests passed, every gate (load 0.30)
settled, the clock pin never stood down. Runbook and limits: `PLAN.md`,
"4.4 check runbook".

| Files | From |
|---|---|
| `report.md`, `machine.json`, the CSVs, `logs/` | steps 4.3 to 4.4: five passes, 15:03–17:52 |
| `report-step42.md` | step 4.1 (`1b5d45f8`) to `9eb7968c`: three passes, 17:52–18:53 |
| `bits-42.txt`, `bits-44.txt` | `sweep_ab.sh` |

**Bits.** Step 4.4 passes: no row and no batch hash differs, 143 of 143 tests
pass. Step 4.2 ends in `RESULT: FAIL`: the same 6 of 26,884 rows as on K and C,
Gumbel PDF and LogPDF of a NaN, in the NaN's sign only. Accepted
[user, 2026-12-29], as on K and C. The off-grid rows and the 17,169 hashes are
the same.

**New against old: the limit is met.** The worst median is 1.00×. Gaussian
LogPDF takes 0.31–0.38 of its old time, Gaussian PDF 0.86–0.94, Student-t
LogPDF 0.91–0.96, Logistic LogPDF 0.97.

**F2, blocks of 1,024: no gain over 1.10×.** Best 1.08×, HalfNormal PDF at
512,000 elements; 1.09× in the estimate without the calls.

**F9, short first block: meets its limits**, here and in the 4.2 run. With the
output 8 or 16 bytes off, 36 of 72 rows cost over 1.10× (worst 1.32×). The head
brings 26 of them to 1.10× or less (23 in the 4.2 run) and slows no row by more
than 3%; the most is 2%. The other ten are all 8 bytes off:

| Row | off | off, with head |
|---|---|---|
| Exponential LogPDF, 4,096 / 16,384 / 102,400 | 1.30, 1.28, 1.15 | 1.32, 1.29, 1.13 |
| HalfNormal LogPDF, 4,096 / 16,384 / 102,400 | 1.29, 1.28, 1.16 | 1.32, 1.29, 1.14 |
| Uniform PDF, 4,096 / 16,384 | 1.27, 1.26 | 1.11, 1.11 |
| Gaussian LogPDF, 16,384 | 1.31 | 1.12 |
| Laplace LogPDF, 16,384 | 1.31 | 1.11 |

K and Z fail the same limits: on K no row is over 1.10× and the head slows 28 of 72 by
over 3%; on Z it slows Exponential LogPDF by 1.10–1.13×.

**Step 4.2: the limit is met.** The worst median is 1.00×, Gaussian CDF.
Student-t LogPDF, slower on C, takes 0.90–0.96 of its 4.1 time here.

**Slow cells: the limit is met.** The longest spell is 76 ms; none of 4,026
cells was slow.

**F1, page spacings (no limit).** No spacing is slow in most passes. Strays
appear at 16,384 elements, 32 bytes past the input (Gaussian LogPDF 1.17×).

**Steadiness.** At most 2.1% of a mode's cells differ by over 10% between
passes; no repeat was needed.

**One departure from the runbook.** The Claude desktop app was open from 18:12:49,
during a gate wait, to the end: nine of the 4.2 run's twelve timings
(`align-new` of pass 1 and all of passes 2 and 3). Each still began
behind the 0.30 gate. No cell is unsteady, and each pass's typical cell is within
1.7% of the median of the three. The 4.4 run was over by then.
