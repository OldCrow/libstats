# Why Uniform PDF is slower than at step 4.1 on M

Traced on M (Apple M1, AppleClang 21.0.0), 2026-12-29, right after the quiet run.
The machine was not quiet (1-minute load 3 to 4), so these times are not a record;
the ratios agree with `report-step42.md`.

**Step 4.2 brings the whole loss; steps 4.3 and 4.4 add none.** Time per element in
ns, median of three rounds of `uniform_commits.cpp`, one binary per commit, linked to
the libraries that `sweep_ab.sh` built:

| Commit | 4,096 | 16,384 | 102,400 |
|---|---|---|---|
| `1b5d45f8` (step 4.1) | 0.249 | 0.243 | 0.240 |
| `079dc1cc` (step 4.2) | 0.286 | 0.288 | 0.280 |
| `ce9a9429` (step 4.3) | 0.287 | 0.288 | 0.281 |
| `9eb7968c` (step 4.4) | 0.290 | 0.287 | 0.285 |

**The cause is one extra vector operation.** Before step 4.2 the compiler vectorized
Uniform's scalar loop itself; now `constantKernel` (`src/batch_kernels.inc`) does the
work. Vector operations per two elements, from the disassembly:

- old: `fcmeq`, `fcmgt`, `fcmgt`, `orr`, `bic`, `bit`: 6
- new: `fcmeq`, `fcmgt`, `mvn`, `fcmgt`, `bic`, `bsl`, `bit`: 7

AppleClang rewrites `settle`'s "below or above" as "not below and not above". M1 has
four vector pipes, so 7 against 6 predicts 1.17×; the run measured 1.18×.

`uniform_variants.cpp` tests this on copies of the loop at 16,384 elements, 61 rounds
in rotating order:

| Variant | ns | against shipped |
|---|---|---|
| as shipped | 0.283 | 1.00 |
| the `or` kept (an empty `asm` hides the mask from the compiler): 6 operations | 0.244 | **0.86** |
| two selects instead of the `or`: 7 operations | 0.282 | 1.00 |
| as shipped, eight elements per turn | 0.283 | 1.00 |

6/7 is 0.857. All variants give the same bits, NaN, infinities and both ends
included. The old loop took eight elements per turn; the last row shows that this is
not the cause.

**The same `mvn` is in 16 kernels** of `simd_neon.cpp`'s object, most of them through
`settle`. The others do more work per element, so each should gain less; none was
timed. The variant is a prototype: not built into the library, suite not run, and no
other tier looked at.

## The fix, `91e91746`

Two changes in `src/batch_kernels.inc`, for NEON only:

1. `Vec::either` hides its mask from the compiler. The `mvn` goes from the 15 kernels that
   had it through `either`; one stays, in `linearCdfKernel`, which has no such test. Uniform
   PDF then takes 0.91× of its time before the fix, still about 1.08× of step 4.1.
2. `forEach` computes the end of the vector loop first. With `i + W <= n` the compiler kept a
   second counter, two more instructions per vector, which the standalone loop above did
   not have.

`report-uniform-fix.md` (three passes, 21:38 to 21:56, one gate of 12 had to wait,
nothing suspended) against step 4.1: Uniform PDF 1.02× at 16,384 elements, 1.01× at 4,096
and 1.02× at 102,400 (raw cells); every other row 0.96× or less. All modes steady. No cell
ran on an efficiency core: `core_class.py` marks 3 of 1,920, but they ran within 3% of the
median. Bits: 0 differ, 143 of 143 tests pass. The preprocessed code of the other tiers is
unchanged.
