# Kaby Lake: kernel cost depends on where the linker places the code

**Correction, 2026-12-17 (later the same day): the AVX-state explanation below is wrong.**

- `XGETBV(1)` reports the upper YMM state (XINUSE bit 2). It read clean before every one of about
  750 timed calls, in fast and slow binaries alike (`layout/xinuse.cpp`).
- In one binary that ran slow, a `vzeroupper`, an `xgetbv` and an empty call before each timed call
  all gave the same 2.25 ns per element (`layout/modes.cpp`).
- What tracked the speed was the address of the Cauchy kernel's function: 1.6 ns at offset 48
  mod 64, 2.07–2.3 ns at offset 0, in the ten binaries timed. Adding a call or a mode branch to a
  harness moved the library's code; that, not the register state, changed the rate. One reading
  does not fit: `vzeroupper_repro none` (offset 48) once gave 5.2 ns at 16,384 and above; it was
  not seen again and is unexplained.
- Inserting 0, 16, 32 or 48 bytes of padding ahead of the library in the link
  (`layout/align_exp2.sh`) gave Cauchy PDF 1.8, 2.3, 1.8 and 2.5 ns in the Release build: the cost
  of an unchanged library depends on a 16-byte shift (`layout/cauchy_offsets_base_jcc.txt`).

Kaby Lake has the JCC erratum. Intel's microcode fix keeps the decoded-uop cache from holding a
jump that crosses or ends on a 32-byte boundary, so a hot loop's speed depends on its placement.
The compiler options `-mbranches-within-32B-boundaries` (pad jumps off those boundaries) and
`-falign-loops=64` together held Cauchy PDF at 1.64–1.73 ns at all four offsets
(`layout/cauchy_offsets_loops64.txt`). Either option alone did not.

Twelve distributions × PDF, LogPDF and CDF × 8,192 and 100,000 elements, four offsets, two
repeats, Release against Release with both options (`layout/multi*.{cpp,sh,csv}`). The offset
effect is the max/min over offsets of the best of two repeats:

| | Release | with both options |
|---|---|---|
| median offset effect | 1.056 | 1.026 |
| cases with offset effect > 1.10 (of 72) | 13 | 6 |
| largest | 1.30 (Cauchy PDF, Uniform LogPDF) | 1.21 (Weibull LogPDF, 100,000) |
| median repeat noise | 8.8% | 6.9% |

The six residual cases include compute-bound CDFs (Beta, StudentT, Poisson) where one offset ran
10–12% slower in both repeats. Their cause is not known: Highway is a prebuilt dylib that these
options do not reach, and data placement also moves with the link. The two builds ran in the same
order in every repeat (Release first), so the 5–10% lower medians with the options are not a
clean comparison.

**The six residuals, resolved (same day).** With both options the library sits at the same address
in all four padded binaries, and pads 16, 32 and 48 have byte-identical code, yet those binaries
differ by 10–12%. Whole runs shifted together, compute-bound CDFs included, so the cause is the
machine, not the code. `layout/probe3.cpp` times a reference loop before and after each call:

- The core clock moves between 3.49 and 3.89 GHz. Beta CDF held 2,610–2,670 cycles per element
  while its nanoseconds moved (`layout/probe3.csv`).
- A busy second thread on the same core slows the kernels: with all 8 logical CPUs busy, Beta CDF
  ran 1.18×, Uniform PDF 1.37× and Cauchy PDF 1.87× slower (`layout/probe3b.csv`). One round
  slowed Cauchy and Uniform in cycles while the clock read normally; that fits a sibling thread
  doing vector work, but macOS cannot pin threads, so it is not proven.
- Weibull LogPDF at pad 0 against pad 16, 8 alternating runs: medians 7.3 and 7.2 ns
  (`layout/probe2.csv`).

**corvus (same day).** Beta, StudentT, Poisson and Gamma CDF spend most of their time in corvus.
In cycles per element, three rounds, rotated order (`layout/probe4.*`):

| | Release | libstats Release, corvus padded | both padded |
|---|---|---|---|
| Beta CDF, offset effect | 1.006 | 1.000 | 1.003 |
| StudentT CDF | 1.006 | 1.005 | 1.003 |
| Poisson CDF | 1.003 | 1.002 | 1.001 |
| Gamma CDF | 1.001 | 1.002 | 1.002 |
| Cauchy PDF (control, a libstats kernel) | 1.301 | 1.363 | 1.004 |

The low minima in the middle column (Beta 2,265, Gamma 941) are reference-loop artifacts from a
clock dip to 1.68 GHz; the medians are unaffected.

The original text follows, kept for the record.

---


Found on K (i7 Kaby Lake, macOS 13.7.8, AppleClang 15) on 2026-12-17, chasing why
`table_ab_bench` and `strategy_profile` disagree on Cauchy PDF with the same inputs, parameters,
library and timer (`../2026-12-16-step7-table-ab/K/`).

Cauchy PDF, forced VECTORIZED, spaced (`--gap-us 2000`), ns per element, gated quiet runs:

| Program | 8,192 | 16,384 | 75,000 | 150,000 |
|---|---|---|---|---|
| `strategy_profile` | 1.59 | 1.59 | 1.59 | 1.65 |
| `table_ab_bench`, any flags, linked to either library build | 2.07 | 2.07 | 2.07 | 2.07 |
| `vzeroupper_repro none` | 1.62 | 5.24 | 5.41 | 5.24 |
| `vzeroupper_repro vzu` (`_mm256_zeroupper()` before each call) | 1.67 | 1.68 | 1.59 | 1.60 |
| `vzeroupper_repro header` (`displayToolHeader` first, as the profiler does) | 1.59 | 1.71 | 1.61 | 1.73 |

The kernel (`cauchyPdfBatch`, `src/cauchy.cpp`) is a plain loop in the library, compiled without
`-mavx`, so it is legacy-SSE code. A `vzeroupper` before the call restores the fast rate, so the
slow rate is the AVX–SSE transition penalty: something in the process leaves the upper halves of
the YMM registers dirty, and legacy-SSE code then runs slowly until a `vzeroupper`. The profiler
happens to run code at start-up (`get_features()`, `VectorOps::get_active_simd_level()`) after
which the state stays clean. Which code dirties it is not yet pinned down.

Build (from the repo root, after a Release build in `build-release/`):

    c++ -std=c++20 -O2 -DNDEBUG -Iinclude -Ibuild-release/generated -Itools \
      docs/bench-evidence/2026-12-17-kabylake-avx-sse-state/vzeroupper_repro.cpp \
      build-release/libstats.a build-release/_deps/corvus-build/libcorvus.a \
      -L/usr/local/lib -lhwy -lhwy_contrib -lpthread -o vzeroupper_repro
    ./vzeroupper_repro none; ./vzeroupper_repro vzu; ./vzeroupper_repro header

Run it outside the Claude Code sandbox on macOS (cache sysctls).
