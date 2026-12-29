# Student-t LogPDF on K: what C's slow address is

2026-12-29, with `student_t_passes.cpp` built in place of `placement_probe.cpp` in
each commit's tree. ν = 5. Cycles per element, the 10th percentile of short blocks,
each scaled by a multiply chain timed around it; the median of four or five rounds,
which differ by 1% at most in the whole function. The machine was not quiet: not a record. It follows C's trace,
`docs/bench-evidence/2026-12-29-C-step44/student-t-trace.md`.

**C's effect is the JCC erratum.** On these cores a jump that crosses or ends on a
32-byte boundary cannot come from the decoded-uop cache. C's shifts repeated on K,
the unchanged `3ed57937` under LLVM 23.1.8 and the overflow loop (#159) behind
`.nops`:

| Loop shifted by | loop jumps on a boundary, per element | 1,024 | 4,096 |
|---|---|---|---|
| unchanged | none | 16.02 | 16.00 |
| 1, 24 or 32 bytes | none | 16.00–16.02 | 15.99–16.04 |
| 8 bytes | the loop's end test | 16.17 | 16.18 |
| 16 or 48 bytes | both overflow tests | 17.38–17.41 | 17.21–17.22 |

So 16 and 48 bytes cost 8%; on C they were slow by about 6%.

**The option against it does nothing under LLVM 23 on macOS.** The compiler accepts
`-mbranches-within-32B-boundaries` (`cmake/CodeLayout.cmake`), but the object of
`student_t.cpp` is byte for byte the same without it. The same compiler obeys it when it
targets Linux. Jumps that cross or end on a boundary, in libstats' own code
(`jumps_on_boundary.py`):

| `3ed57937` built by | jumps on a boundary | in Student-t's overflow loop |
|---|---|---|
| AppleClang 15.0.0, K's normal build | 49 of 3,928 (1.2%) | none |
| LLVM 23.1.8 | 552 of 3,534 (15.6%) | none on the usual path, by luck |

So K's records, made with AppleClang 15, are padded. LLVM 23's loop is fast here only
because of where it landed. CMake's check does not see the fault: it asks whether the
compiler takes the option.

**Open: does AppleClang 21 on C ignore it too?** That would explain why C's unchanged
build is as slow as its 16-byte shift. Then any row on C can depend on placement, and
so can those of any later compiler on an Intel Mac. On C, on its own build:

```bash
docs/bench-evidence/2026-12-29-K-step44/jumps_on_boundary.py <build>/tools/placement_probe
```

About 1% means that the option works; about 15%, that it does not.

**No commit is slow on K under either compiler**, LLVM 23 by the luck above:

| Compiler | size | `1b5d45f8` | `079dc1cc` | `ce9a9429` | `3ed57937` |
|---|---|---|---|---|---|
| AppleClang 15.0.0 | 1,024 | – | – | 15.84 | 15.89 |
| | 4,096 | – | – | 16.03 | 15.85 |
| LLVM 23.1.8 | 1,024 | 15.78 | 15.82 | 15.77 | 16.01 |
| | 4,096 | 15.93 | 15.96 | 15.93 | 15.99 |

LLVM 23's `vector_log` takes 10.2 cycles, AppleClang 15's 10.6. What the passes leave of
the whole, about 4 cycles or a quarter, is the scalar overflow loop.

**Step 4.4 adds a little of its own at 1,024.** Its one pass before the logarithm saves
0.18 cycles; `affine` after it costs 0.48 more than the two passes it replaced, because it
tests each value against a range that is infinite here. At 4,096 the two cancel.

**Prototypes** on `3ed57937`, LLVM 23.1.8. Neither the bits nor the suite has been run:

| Variant | 1,024 | 4,096 |
|---|---|---|
| unchanged | 16.01 | 15.99 |
| `affine` without the range test | 15.61 | 15.51 |
| the same, and the overflow loop only if some \|x\| is 1e150 or more, or not a number | 12.42 | 12.37 |

The last is C's prototype plus the first: 0.79× of the time at step 4.1 (C: 0.86×). It
also takes the placement-sensitive loop out of the usual path.
