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

**It is the JCC erratum, and AppleClang 21 ignores the option against it.** K found
the effect (`../2026-12-29-K-step44/student-t-trace.md`): on these cores a jump that
crosses or ends on a 32-byte boundary cannot come from the decoded-uop cache. K's
`jumps_on_boundary.py`, on C's builds:

| Build | in the overflow loop | 1,024 |
|---|---|---|
| `1b5d45f8`, `079dc1cc`, `8afc24ab`; shifted by 0, 8 or 32 bytes | none | 1.00–1.01 |
| `768453fa`, `ce9a9429`; shifted by 24 bytes | the second overflow test | 1.02–1.04 |
| `3ed57937` | the second overflow test | 1.07 |
| shifted by 16 or 48 bytes | the first overflow test | 1.07 |

Every slow build has such a jump in the loop and no fast one has. Which jump it is does
not explain the whole size: `3ed57937` also has `affine`'s range test, about 1.5% on K.

In `placement_probe` at `3ed57937`, 3,284 of 21,022 jumps (15.6%) are on a boundary;
an obeyed option leaves about 1%. The object of `student_t.cpp` is byte for byte the
same with and without `-mbranches-within-32B-boundaries`. So any row on C can depend on
placement, not only this one.

The last variant leaves the exact loop alone when every |x| is at most 1e150 and
1/ν at most 1e8, where x²/ν cannot overflow. NaN and larger values go through the
loop as now. It is a prototype: neither its bits nor the suite has been run. PDF
has the same loop and was not timed.

## What can be done with AppleClang 21

Prototypes, 2026-12-29; not a record. No spelling of the option works (`-malign-branch*`,
the `-mllvm` forms, a separate assembly step), and LLVM 19 to 23 ignore it for macOS
too; the cause in LLVM was not found. What AppleClang 21 does obey:

| Student-t LogPDF, ratio to `1b5d45f8` | 1,024 | 4,096 | 16,384 |
|---|---|---|---|
| as built | 1.07 | 1.06 | 1.03 |
| `-mllvm -align-all-blocks=5` | 1.06 | 1.05 | 1.02 |
| jumps padded (`pad_jumps.py`) | 1.03 | 1.01 | 0.99 |
| the cheap test before the loop, in the source | 0.86 | 0.86 | 0.84 |
| both | 0.86 | 0.86 | 0.84 |

**The source fix is enough.** Padding adds nothing to it.

`pad_jumps.py` is a compiler launcher. It compiles to assembly and puts `.p2align 5,,S`
before each jump of S bytes, which pads only a jump that would cross or end on a boundary.
In `student_t.cpp` it leaves 0 of 628 such jumps (112 before), for 1.7% more code. The
whole library builds with it without a warning; the suite was not run.

**Few rows depend on placement.** All of PDF, LogPDF and CDF of 14 distributions at 4,096
elements, padded library against the normal one, 41 rounds: the mean is 1.000 and no result
bit differs. Three rows gain over 2%: Student-t LogPDF (0.955) and PDF (0.970), Cauchy
LogPDF (0.978), which calls Student-t's. None loses over 2%. Other sizes, parameters and builds were not tried.
