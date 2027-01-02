# tools/bench — v2.4.1 vs v2.5.0 throughput comparatives

Standalone, not part of the CMake build: each program is compiled twice
against two checkouts (the v2.4.1 tag and the corvus branch) and run back to
back, so the ratio between the two binaries survives a loaded machine even
when the absolute numbers are INDICATIVE. First results (M1 NEON, 2026-09-29)
are in `PLAN.md` Next Steps (c) and issue #156; the Zen 4 record (2026-09-30,
two Windows configurations, warmed) is
`docs/bench-evidence/2026-09-30-zen4-quiet-warm/`, with the two earlier
passes, the runner logs and the build scripts beside it; the Kaby Lake
record (2026-09-30, AVX2, quiet, one pass) is
`docs/bench-evidence/2026-09-30-kaby-quiet/`.

- `distributions_bench.cpp` — public API: batch pdf/logpdf/cdf at 1e6 under
  auto dispatch, scalar pdf/logpdf/cdf at 1e5, quantile at 1e4; ns/element,
  fastest timed block, ten distributions and a row whose results underflow; each
  row ends with its lowest and highest reference-clock step.
- `elementary_bench.cpp` — `VectorOps::vector_exp/log/cos/sin/erf` at 1e3 and
  1e6 (retired tier kernels vs corvus), with the same clock columns.
- `corvus_scaling_bench.cpp` — corvus called directly: ns/element vs span
  length 1 … 65536, to separate per-call overhead from per-element cost.
- `batch_gap_bench.cpp` — forced VECTORIZED against forced PARALLEL when
  batches are separated by serial work on the caller (0, 50 µs, 500 µs, 2 ms,
  20 ms), Poisson and Gaussian PDF at 4096 … 200000. The profiler times batches
  back to back; this shows whether its crossovers survive a gap long enough for
  the pool's workers to sleep. One binary, built against the tree under test;
  run it plain, with `--init` and with `--init --auto` (three runs, 3 to 5
  minutes each, quiet machine), because the pool state cannot be undone within
  a process. `--dist`, `--gaps` and `--sizes` choose other rows (Exponential,
  Uniform, LogNormal PDF, Gamma CDF), gaps and sizes; `--wide-gap` and
  `--fma-gap` keep a 256-bit add or FMA in the gap loop. The file's header has
  the detail.

Build (Release trees; `OLD` = a `git worktree` of `v2.4.1` with
`libstats_static` built, `NEW` = the branch checkout with its build dir):

```bash
OLD=/path/to/v2.4.1-worktree; NEW=/path/to/libstats; NB=$NEW/build-release
clang++ -std=c++20 -O2 -DNDEBUG -I$OLD/include -I$OLD/include/libstats -I$OLD/build/generated \
  distributions_bench.cpp $OLD/build/libstats.a -lpthread -o bench_v241
clang++ -std=c++20 -O2 -DNDEBUG -I$NEW/include -I$NEW/include/libstats -I$NB/generated \
  distributions_bench.cpp $NB/libstats.a $NB/_deps/corvus-build/libcorvus.a \
  -L/opt/homebrew/lib -lhwy -lhwy_contrib -lpthread -o bench_v250
./bench_v241; ./bench_v250
```

`elementary_bench.cpp` builds the same way; `corvus_scaling_bench.cpp` needs
only `-I<corvus>/include`, `libcorvus.a` and Highway. On x86 replace the
Highway `-L` with wherever `libhwy` lives (or the fetched
`_deps/highway-build`), and on Windows/MSVC use the equivalent `/I` and `.lib`
paths. Use a Release build of the branch and a quiet machine where possible;
label the run INDICATIVE otherwise.

- `pool_wake_bench.cpp` — the follow-up to `batch_gap_bench`: whether spaced
  batches cost more because the pool's workers start late or because they run
  slowly. It drives the library's pools with a fixed integer workload and
  reports, per call, each worker's start delay and its time per element.
  Runs: plain, `--init`, `--init --ws`; about two minutes each. Read the
  result with `scripts/fit_gap_model.py`, which fits the same two models to
  `batch_gap_bench` CSVs.
- `pool_trace.cpp` — a per-piece timeline of the PARALLEL path of Gamma CDF
  and LogNormal PDF (`parallelForSlices`, slice 1,024, the global pool): per
  call, which worker ran each range and when it started and ended, with
  `batch_gap_bench`'s gap and timing loop. Shows a range left waiting for a
  CPU and how late workers wake. `pool_trace_run.sh` runs the matrix of
  runbook part D (dev's `PLAN.md`) on Linux or macOS. First record:
  `docs/bench-evidence/2026-11-29-kabylake-pool-split/trace/`.
- `sched_probe.cpp` — step 5 experiment E1: one PARALLEL batch timed under
  several scheduling rules on the global pool, with no library change (more
  ranges than threads, one future each; pieces claimed from an atomic index,
  fixed or guided, with or without the caller taking part). Since the decided
  rule is in the library, `even` runs the library's job without a floor, and
  `lib` runs it as a distribution does, with the row's elements per helper: a
  `#lib` line per cell counts the calls that started on a performance and on an
  efficiency core, the threads that ran each and the helpers each woke
  (`WokenOnP`, `WokenOnE`: the difference in `ThreadPool::getSubmittedTaskCount`
  across the call), the native check of the E-cluster key on Apple silicon.
  `libq` is `lib` without the counters, for timing. `e3_z.ps1` runs step 5's
  E3 on Z (the cost of a claimed piece from 1 to 12 threads; the job against
  the even split, `ranges1`, from 50,000 to 200,000) and `e3_analyze.py <run
  dir>` prints its tables. Step 5's E4 measures the rule as it ships, at the
  default thread count: `e4_run.sh` (Linux, macOS) and `e4_z.ps1` (Z, which
  also builds the two benches with the library's flags) run `batch_gap_bench`
  with busy and sleeping gaps and three `pool_trace` cells, two rounds behind
  each machine's gate, and `e4_analyze.py <run dir> --machine K|M|I|Z` prints
  P ÷ V with the crossovers beside the even-split sitting's, the trace cells
  beside the earlier trace's, and the runbook's stop conditions.
  Each thread calls its own copy of the distribution (`SCHED_SHARED=1` shares
  one); `SCHED_TRACE=1` records who ran each piece and when. `sched_probe_run.sh`
  runs the E1 matrix on Linux or macOS, quiet and with busy-looping processes,
  with a traced pass. K's records: `docs/bench-evidence/2026-12-01-kabylake-e1-sched/`
  and `.../2026-12-01-kabylake-e1-followup/`. `SCHED_GAP=sleep` (E2 stage 0)
  makes the caller block for the gap instead of spinning (Windows: a
  high-resolution waitable timer), and every row reports `GapMode` and the
  median `GapAchievedUs`. `e2_stage0_run.sh` runs stage 0 on Linux or macOS:
  Gamma CDF, `vec`, `even`, `guided` and `guidedNC`, busy against sleeping gaps,
  with a traced pass; Z runs the same matrix through its PowerShell launcher.
  `SCHED_WAKE=batch` (E2 stage 1) wakes a B rule's helpers with one
  `submitBatch`. The suffix `J` on a B rule (E2 stage 2) makes the caller block
  until its first helper enters the job, then claim. `e2_join_run.sh` runs
  `guided`, `guidedNC` and `guidedJ` under both wakes on Linux or macOS; K's
  record: `docs/bench-evidence/2026-12-04-kabylake-e2-join/`.
  `SCHED_JOIN_US` bounds the late join's wait and `SCHED_JOIN_WAIT=cv|yield`
  picks how it waits (stage 2 runs `yield`). The floor rules (E2 stage 2): the
  suffix `/F<us>r` or `/F<us>t` on a B rule (e.g. `guidedJ/F25r`) wakes
  floor(N × cost per element ÷ F) helpers, none meaning the caller runs the
  batch alone; the cost is the row's own (`r`) or the tier's (`t`, the
  geometric mean of Poisson's and LogNormal's), both measured in the process as
  a back-to-back `vec` call of 10,000 and printed as `# cost` lines. Rows gain
  `Floor_us`, `CostSrc`, `CostNs` and `Helpers`. `e2_floor_run.sh` runs stage
  2's matrix on Linux or macOS (`JOIN_ALT=100` on K and I), `e2_floor_z.ps1`
  on Z, and `e2_floor_analyze.py <run dir>` prints its tables.
  `e2_join_by_helpers.py <stage-2 dirs>` reads those records across machines:
  `guidedJ` ÷ `guided` per round-cell, bucketed by the helpers the floor woke
  (the late join loses only with one helper). Stage 2 follow-ups:
  `SCHED_JOIN_WAIT=spin` is a bounded spin that keeps the caller's CPU, so the
  bound can fire on macOS; the floor suffix `E` (e.g. `guided/F50rE`) is the
  E-cluster key, every helper when the caller starts on an efficiency core and
  the floor otherwise, with `EKeyFrac` as the last column and `ecpus` in the
  header. `e2_followup_run.sh` runs both experiments (`PART=both|wait|ekey`) on
  M and K and `e2_followup_analyze.py <run dir>` prints their tables.
Per-cell timing (#320): `distributions_bench`, `elementary_bench` and
`dispatch_model_bench` time every cell through `sustained_timing.h`: the cell's own
work runs for 0.15 s and is discarded, then it is timed in blocks for at least
0.25 s. A cell timed for a few calls reads the CPU clock the previous cell left
behind (50–100 ms to recover after a change of threading mode on the Ivy Bridge
machine), and the fixed cell order makes that bias repeat instead of averaging
out. `LIBSTATS_BENCH_CELL_WARMUP_SECONDS` and `LIBSTATS_BENCH_CELL_SECONDS`
change the two durations. This is separate from the process-level
`LIBSTATS_BENCH_WARMUP_SECONDS` below, which covers a step that arrives seconds
into a run.

Placement: a bench fixes the placement of everything it times, code and data,
and never leaves it to the linker or the heap. `bench_buffers.h` holds a cell's
input and output at fixed relative addresses, because an output just past its
input modulo 4 KiB ran Gaussian LogPDF up to 3.4× slow. `strategy_profile` and
`dispatch_model_bench` use it, and since 2026-12-24 so do `distributions_bench` and
`elementary_bench`. Compare those two with an earlier record by their ratio
against `main`, not by absolute ns.

## Windows (Zen 4)

An MSVC build of corvus stops at AVX2 (Highway blocklists AVX-512 under
`cl.exe`), and one FetchContent tree cannot mix compilers. To measure corvus at
AVX-512 behind an MSVC libstats, build corvus as a system package with
clang-cl, which keeps the MSVC ABI:

1. From a `vcvars64` shell with the VS-bundled clang-cl on `PATH`, build and
   install Highway 1.4.0 and corvus `v1.3.0` (Ninja, Release,
   `-DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl`) to one prefix;
   Highway takes the flags the CI install-contract leg uses.
2. Configure both libstats trees with Ninja, Release, `cl`; give the branch
   `-DCMAKE_PREFIX_PATH=<prefix>`. It must report `using system corvus 1.3.0`.
3. Compile each bench with the flags and definitions of the library's own TUs
   (`build.ninja`): `/std:c++20 /O2 /Ob2 /DNDEBUG /EHsc /MD /utf-8
   /arch:AVX512 /DNOMINMAX /D_USE_MATH_DEFINES` plus the four
   `/DLIBSTATS_HAS_*=1`. Without `NOMINMAX` the headers do not compile.
   Link `stats_static.lib`, and for the branch `corvus.lib hwy.lib
   hwy_contrib.lib` from the prefix.

`corvus_scaling_bench` prints the tier corvus selected; it must read
`AVX3_ZEN4`, or the run measured the AVX2 cap.

Set `LIBSTATS_BENCH_WARMUP_SECONDS=25` for the record run on this machine: the
CPU steps down ~1.5× some 8–15 s into sustained load, and without an
in-process warm-up the step lands on different rows of the two binaries, so
ratios under ~2× cannot be read. The warm-up puts every row in the sustained
regime, which is the right one for batch numbers and ~1.5× pessimistic for a
single scalar call. Off by default; the other machines do not need it.
