# The short first block (F9) on I, 2026-12-30

i7-3820QM (Ivy Bridge, AVX without FMA), Linux 7.0.0-56, GCC 13.3.0,
`intel_cpufreq` with governor `schedutil`. Old `02acb4ab` (dev), new `e1f4bd0c`
(the head built into each pass, `1cc6b59c`). Five passes, 13:18–13:59, with the
Claude desktop app closed. 0 compiler warnings, self-tests passed, every gate
(load 0.30) settled, the clock pin never stood down. Runbook and limits:
`PLAN.md`, "F9 check on I".

| Files | From |
|---|---|
| `f9-compare.txt` | the runbook's comparison of the two builds: **the result** |
| `report.md`, `machine.json`, the CSVs, `logs/` | `step44_run.py --only align --passes 5` |
| `bits.txt` | `sweep_ab.sh`, AVX |
| `double_load.cpp`, `double_load.txt` | the desk test of the cause, below |

**Do not read the verdict in `report.md`.** Its "does not meet its limits" is about
the probe's own head added on top of the built-in one, which has nothing left to
cure.

**Bits: pass.** No row and no batch hash differs (26,884 fixed rows, 11,398
off-grid rows, 17,169 hashes); 143 of 143 tests pass.

**Limits: met, with seven rows left over 1.10×.** Output 8 or 16 bytes off, against
the aligned output of the same build, medians of five passes:

| | Old | New |
|---|---|---|
| Rows over 1.10×, of 72 | 37 | 7 |
| Worst | 1.33× | 1.32× |

- *Cured:* 30 rows; none goes over the limit that was not. The probe's own head,
  on the old build in this run, cures 28 (26 on 2026-12-29).
- *Loss:* none. Over all 108 cells, aligned ones included, new over old is
  0.80–1.01×; 22 cells gain over 10%.
- *Steady:* 0 of 180 cells of either build differ by over 10% between passes.

**The seven rows** are all 8 bytes off:

| Row | Old, off | New, off | Old with the probe's head | New over old, same offset |
|---|---|---|---|---|
| Exponential LogPDF, 4,096 | 1.30 | 1.30 | 1.32 | 1.00 |
| Exponential LogPDF, 16,384 | 1.21 | 1.22 | 1.23 | 0.99 |
| Exponential LogPDF, 102,400 | 1.15 | 1.12 | 1.13 | 0.98 |
| HalfNormal LogPDF, 4,096 | 1.29 | 1.32 | 1.32 | 1.00 |
| HalfNormal LogPDF, 16,384 | 1.21 | 1.25 | 1.23 | 0.99 |
| HalfNormal LogPDF, 102,400 | 1.16 | 1.15 | 1.14 | 0.99 |
| Uniform PDF, 4,096 | 1.28 | 1.10 (1.104) | 1.11 | 0.84 |

Uniform PDF misses by 0.004 after most of its cost is gone. Exponential and
HalfNormal LogPDF gain next to nothing 8 bytes off, as with the probe's head on
2026-12-29; 16 bytes off they are cured. The cost stays at 102,400 elements, so
it is not the price of up to three single elements.

**Accepted with these seven rows** [user, 2026-12-30].

**Likely cause of the first six: the kernel loads `x` twice.** Exponential and
HalfNormal LogPDF pass `values` as both `y` and `x` to `affine` and
`square_affine`, and the compiler cannot merge the loads. Aligning the output
leaves the input 8 bytes off, and each of its loads pays for that. Why 8 bytes cost
more than 16 is not explained: loads cross cache lines equally often in both.
`double_load.cpp` copies the two loops outside the library (`double_load.txt`; a
desk run with Claude open, so indicative). Two loads give the library's numbers,
1.30–1.32×, 1.23–1.24× and 1.13–1.15×; one load gives 1.06–1.11×, and takes 3–10%
less time with the output aligned.

**Not answered:** whether the minimum of 1,024 elements, set on Z, is right here.
The probe starts at 4,096.
