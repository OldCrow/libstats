# Why Student-t LogPDF is slower than at step 4.1

Traced on C, 2026-12-29, with `student_t_trace.cpp`: one program linked to the
library at each commit, run in random order for about a minute (56 rounds for the
commits, 33 for the variants). Each call is divided by a clock loop timed just
before it, so the lost clock pin does not matter. The machine was not quiet (load
3 to 14), but the quartiles of each clock-scaled ratio in the commit run lie
within 0.01 of each other. Not a record; the ratios agree with `report-step42.md`.

**It enters in two steps, and step 4.2 costs nothing.** Ratio to `1b5d45f8`:

| Commit | 1,024 | 4,096 | 16,384 | `vector_log` alone |
|---|---|---|---|---|
| `079dc1cc` (end of step 4.2) | 1.00 | 1.00 | 1.00 | 1.00 |
| `8afc24ab` | 1.00 | 1.00 | 1.00 | 1.00 |
| `768453fa` (S4, step 4.3) | 1.02 | 1.03 | 1.03 | 1.00 |
| `ce9a9429` (before step 4.4) | 1.02 | 1.03 | 1.03 | 1.00 |
| `3ed57937` (step 4.4) | 1.07 | 1.06 | 1.03 | 1.00 |

**The cause is where one scalar loop lands in memory.** After the logarithm,
`getLogProbabilityBatchUnsafeImpl` tests every element with `kernelOverflows`
(#159), one at a time. The loop has the same instructions in all versions, at other
addresses. Variants of `3ed57937`, only `student_t.cpp` changed, ratio to `1b5d45f8`:

| Variant | 1,024 | 4,096 | 16,384 |
|---|---|---|---|
| unchanged | 1.07 | 1.06 | 1.03 |
| the loop shifted by 0, 8 or 32 bytes | 1.01 | 1.00 | 0.97–0.98 |
| shifted by 24 bytes | 1.04 | 1.03 | 1.01 |
| shifted by 16 or 48 bytes | 1.07 | 1.06 | 1.03 |
| the loop removed (wrong results; the bound) | 0.81 | 0.80 | 0.78 |
| a cheap test first, the loop only if it finds a large value | 0.86 | 0.86 | 0.84 |

The shifted variants are built with `-falign-loops=1` and `.nops` before the loop;
the library's `-falign-loops=64` does not prevent the slow placement. The jump at
`768453fa` was not shifted separately; it lies within the same range.

The last variant leaves the exact loop alone when every |x| is at most 1e150 and
1/ν at most 1e8, where x²/ν cannot overflow. NaN and larger values go through the
loop as now. It is a prototype: neither its bits nor the suite has been run. PDF
has the same loop and was not timed.
