# Kaby Lake: SSE-compiled kernels run 1.3–3.3× slower depending on the process's AVX state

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
