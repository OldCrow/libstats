# Placement-sensitivity audit — libstats

Status: complete, read-only audit. Nothing here is fixed. Branch
`dev/v3.0.0-corvus-adoption`, HEAD `bbcc98bc`, machine Z (Zen 4, Windows,
clang-cl 23.1.7), 2026-12-20.

How to read it. "Confirmed" means read in the source or in the disassembly
of the Release objects in `build-clangcl` and `build-clangcl-avx2`.
"Measured" means a number already in PLAN.md or in a committed bundle under
`data/profiles/dispatcher/`. Everything else is an inference and says so.
**This audit timed nothing.** Every magnitude that is not marked measured
is an estimate that a probe in §4 must confirm before any change is made.

## 1. Summary

**Common mechanism.** A batch call is a chain of whole-span passes
(`VectorOps` steps and in-file loops). Its speed depends on three things
the library does not control today:

1. where the caller's two buffers sit relative to each other and to the
   library's scratch (low 12 address bits, alignment);
2. which instructions the compiler picked for the loops that live in the
   distribution TUs (decided by the build's global ISA flag, not by the
   runtime dispatcher);
3. which core's cache holds the data and the shared job state when the
   pool is involved.

The bench now fixes (1) for its own buffers, so the tables no longer see
it. Callers still do.

**Does the library or the build need to change?** Yes, probably in five
places, each behind a cheap probe:

- **F1** the first in→out pass has no defence against a caller's 4K-aliased
  buffers (library);
- **F2** VECTORIZED is not cache-blocked and PARALLEL is, so part of
  PARALLEL's measured advantage may be blocking, not threads; K's
  per-element cost doubles with size, Z's does not (library, then
  recapture);
- **F3** the conditional-store fixup loops compile to masked stores; on AMD
  with an AVX2 build each one is an 18-µop `vmaskmovpd` (library source);
- **F4** the chunked kernels' stack scratch keeps one fixed page offset
  from the caller's buffers for the whole call (library, small);
- **F6** the PARALLEL job's contended atomics share a cache line with the
  fields every slice reads (library, small).

One build decision is open: **F5**, the distribution TUs run at the
build's ISA, which is AVX-512 or AVX2 on Windows and SSE2 on GCC and
AppleClang, while the tables are keyed by the runtime SIMD level only.

Three bench findings can move crossovers (**F8**, **F9**, **F11**). The
rest affect absolute speed or cover hardware the fleet lacks.

**What was checked.** All of `src/` and `include/libstats/` on the batch,
dispatch, pool, cache and SIMD paths; `cmake/` and the top-level
`CMakeLists.txt`; `tools/strategy_profile.cpp` and `tools/bench/` headers;
the committed bundles; and disassembly of the Release objects for the four
x86 SIMD TUs, `simd_dispatch`, `thread_pool` and all distribution TUs in
both Windows builds.

**Not checked.** See §5.

## 2. Findings, most severe first

Fields: **Where**, **Mechanism**, **Affects**, **Change**, **Tables**
(can it change a winning strategy, or only speed), **Confidence**,
**Probe**.

### F1. A caller's input and output can alias at 4 KiB and the library does nothing about it

**Closed by documentation** [user, 2026-12-28]: a copy through the stack failed
its test on Z (`docs/bench-evidence/2026-12-28-Z-one-pass/`). Callers are told
in `docs/PARALLEL_BATCH_PROCESSING_GUIDE.md`, "Where the output lies relative
to the input".

- **Where.** Every first pass that reads `values` and writes `results`:
  e.g. `src/laplace.cpp:604`, `src/gaussian.cpp:954-1100`,
  `src/exponential.cpp:790-870`, the in-file loops of
  `src/uniform.cpp:951-1080`; and every fixup loop, which is a second
  `values`→`results` pass (F3). Bench side: `tools/bench/bench_buffers.h:60-61`.
- **Mechanism.** A load whose low 12 address bits match an in-flight store
  waits for that store. (**Zen 4 compares bits 0–15 of the physical address**,
  so there the period is 64 KiB and depends on which pages the caller got;
  found 2026-12-25, PLAN "Z: what F1 is"; AMD's guide 57647 §2.12 documents
  only linear bits 0–11. Read "mod 4096" below accordingly.)
  Forward iteration with the output a short distance ahead of the input (mod
  4096) hits this on every vector. Measured (PLAN,
  T1, Z): output offset 64 against 2048 slows VECTORIZED and PARALLEL by up
  to 2.9× at 16K–32K elements; SCALAR is unaffected. `63f3d747` moved the
  bench's buffers to a safe offset. The library is unchanged, so a caller
  still gets the slow case whenever the allocator hands out the wrong pair.
  Allocators do that systematically, not at random: two consecutive glibc
  `std::vector<double>` of a multiple of 512 elements land 16 bytes apart
  mod 4096; glibc `mmap`ed and macOS large blocks land at offset 0; two
  `aligned_allocator` vectors (`include/libstats/platform/simd.h:441-513`)
  tend to land a small multiple of 64 apart, which is Z's slow offset.
- **Affects.** Every tier and vendor; the hazardous window differs (Z: 64
  slow, 32 not; I: a small positive offset). The Zen 4 window is unexplained.
- **Change.** Library. Candidates, in order of cost: (a) choose the first
  pass's direction from `(out - in) & 4095`, running it backward when the
  output is a short way ahead (the `memmove` trick; inference that it works
  here); (b) with F2's blocking in place, read each block of `values` into
  an L1-resident, 64-byte-aligned stack block placed at a chosen page
  offset, then run every pass there and store once. Document the hazard for
  callers in either case.
- **Tables.** Speed only for tables captured with the fixed bench (PLAN T1:
  the ranking held). All committed bundles predate `63f3d747` (§3), so the
  current tables still carry it.
- **Confidence.** Mechanism measured on Z; library exposure confirmed by
  reading; the fix is an inference.
- **Probe.** P1 (§4), on Z, K, I and M. It shows the slow window per
  machine and whether backward iteration removes it.

### F2. VECTORIZED streams the whole span through every pass; PARALLEL blocks at 1024 elements

- **Where.** `src/gaussian.cpp:29` (`kBatchSlice = 1024`) and its use at
  `:702`, `:750`; the same constant in each distribution. VECTORIZED calls
  the multi-pass kernel once on the whole span (`src/laplace.cpp:603-622`
  is five passes). The eleven families changed by `3c2a9037` block at 512
  as a side effect (`src/batch_scratch.h:24-39`); the others do not:
  Gaussian, Exponential, Laplace, HalfNormal, Pareto, StudentT,
  TruncatedNormal, VonMises, Uniform.
- **Mechanism.** Above the L1 size each pass re-reads `results` from L2,
  above L2 from L3 or memory. PARALLEL runs all passes on a slice that is
  still in L1. Measured (committed bundles, VECTORIZED ns per element,
  median of three runs; two families that never had a per-call temporary):

  | machine | row | 4096 | 32,768 | 100,000 | 500,000 |
  |---|---|---|---|---|---|
  | K | Gaussian LogPDF | 0.46 | 0.67 | 0.76 | 0.91 |
  | K | Exponential LogPDF | 0.71 | 0.86 | 0.92 | 1.28 |
  | I | Gaussian LogPDF | (aliased) | 1.16 | 1.22 | 1.47 |
  | I | Exponential LogPDF | (aliased) | 1.52 | 1.51 | 1.87 |
  | M | Gaussian LogPDF | 0.51 | 0.51 | 0.51 | 0.68 |
  | M | Exponential LogPDF | 0.67 | 0.65 | 0.65 | 0.71 |
  | Z | Gaussian LogPDF | 0.24 | 0.22 | 0.31 | 0.25 |
  | Z | Exponential LogPDF | 0.59 | 0.50 | 0.52 | 0.52 |

  K's cost doubles from 4096 to 500,000 elements; I and M rise by a
  quarter to a third at 500,000; Z is flat. The rise is measured. That
  blocking would remove it is an inference. (Rows of the eleven families
  fixed by `3c2a9037` are no evidence either way: in these bundles they
  still allocate a temporary per call.)
- **Affects.** K (AVX2, 256 KiB L2) most; I and M at the largest sizes;
  Z not visibly. Largest where the kernel is cheap and the passes many.
- **Change.** Library: run VECTORIZED through the same slice loop as
  PARALLEL (one thread). Then recapture: the V→P crossover moves up
  wherever blocking, not threads, was PARALLEL's advantage.
- **Tables.** Yes on K, possibly I and M: it can move V→P crossovers,
  and it speeds up large single-thread batches. Probably not on Z.
- **Confidence.** Code confirmed; effect plausible.
- **Probe.** P2 (§4), on K first, then I and M; Z as the control.

### F3. Fixup loops compile to masked stores, and re-stream `values`→`results`

- **Where.** Every `if (values[i] < bound) results[i] = constant;` loop
  after the vector steps: `src/exponential.cpp:799-803`, `:831-835`,
  `:865-869`; `src/half_normal.cpp:615-617`, `:646-648`, `:678-680`;
  `src/laplace.cpp:616-622`; `src/pareto.cpp:690-692`, `:721-723`,
  `:759-761`; `src/uniform.cpp:1072-1076`; and the same shape in
  `lognormal`, `truncated_normal`, `von_mises`, `gumbel`, `logistic`,
  `weibull`, `gamma`, `beta`, `rayleigh`.
- **Mechanism.** The compiler may not invent a store, so it vectorises the
  conditional store as a masked store that runs on every vector with an
  all-zero mask. Confirmed in the objects: the AVX2 build has `vmaskmovpd`
  stores in 13 distribution TUs (30 in `exponential`, 45 in `half_normal`,
  25 in `laplace`, 25 in `von_mises`); the AVX-512 build has
  `vmovupd [mem]{k}` in 15. Costs (uops.info, store form):
  `vmaskmovpd m256` is 18 µops and 6 cycles on Zen+ to Zen 4, 3–4 µops and
  1 cycle on Intel; `vmovupd m512{k}` is 2 µops, 2 cycles on Zen 4 and 1 on
  Intel. Inference: on an AMD CPU with an AVX2 build the fixup pass costs
  about 1.5 cycles per element, comparable to the whole of Exponential
  LogPDF. The pass is also a second exposure to F1.
- **Affects.** AMD Zen with a Windows `/arch:AVX2` build (Zen 2 and Zen 3
  natively), and any build that compiles the distribution TUs with
  `-mavx2` or `-march=native`. Not K, I or M as built today: their
  distribution TUs are SSE2 or NEON, which have no masked store (inference
  from the flags; their objects were not inspected). Small on Z's AVX-512
  build.
- **Change.** Library source. Guard the pass: count the out-of-support
  elements in a read-only loop and run the fixup only when the count is
  non-zero (P3 shows the shape; it compiles to compare-and-add with no
  store). Do not rewrite the store as a select: clang 23 folds
  `store(select(c, x, load p), p)` back into a masked store (confirmed in
  the P3 object).
- **Tables.** Z's kAvx512 rows include the cheap AVX-512 form. A Windows
  AVX2 build on AMD pays the expensive form with K's table, which never saw
  it (see F5). Speed, and crossovers for that configuration.
- **Confidence.** Codegen confirmed; instruction costs from uops.info;
  end-to-end cost inferred.
- **Probe.** P3 (§4) on Z. Then `strategy_profile` on Exponential and
  HalfNormal in `build-clangcl-avx2` before and after the guard.

### F4. The chunked kernels' stack scratch keeps one page offset from the caller's buffers for the whole call

- **Where.** `src/batch_scratch.h:24-39` (`kChunk = 512`, so a chunk is
  exactly 4096 bytes); the `alignas(64) double tmp[kChunkCapacity]` sites,
  e.g. `src/gumbel.cpp:635`, `:691`, `src/lognormal.cpp:710`, `:762`,
  `:813`, `src/weibull.cpp:879`; also Beta, Gamma, Logistic, Rayleigh and
  `log_space_ops`.
- **Mechanism.** Each chunk advances `values` and `results` by 4096 bytes
  and reuses the same `tmp`, so `(tmp - values) mod 4096` and
  `(results - tmp) mod 4096` are constant for the call. A bad pair stays
  bad for every chunk. The stack's page offset is fixed per thread and
  drawn per process (ASLR). Measured (PLAN T2): Laplace with its temporary
  at each of 64 page offsets cost 4.1–4.2 units, with one offset at 8.7.
  Inference: roughly one placement in 64 per buffer pair is about 2× slow,
  and a bench process can draw it for a whole family. Measured before the
  fix, with a heap temporary (bundle `2026-12-19T04-26-44Z`, I): LogNormal
  LogPDF at 16,384 elements cost 8.3 ns in one run and 13.7 ns in the other
  two.
- **Affects.** All tiers; the eleven chunked families.
- **Change.** Library, small. Over-allocate the stack block by one page and
  start `tmp` at the offset that puts it about 2 KiB (mod 4096) from both
  `values` and `results`; or make the chunk length not a multiple of 4096
  bytes so no offset persists.
- **Tables.** Yes, by chance: one family's VECTORIZED and PARALLEL rows in
  one capture.
- **Confidence.** Code confirmed; rate and size inferred from T2.
- **Probe.** P4 (§4) on Z and I.

### F5. Distribution TUs run at the build's ISA, not the dispatched tier

- **Where.** `CMakeLists.txt:281-331` (Windows: global `/arch:AVX512`,
  `/arch:AVX2` or `/arch:AVX` on every TU unless `LIBSTATS_PORTABLE`);
  `cmake/SIMDApplication.cmake` (per-file ISA flags only for
  `simd_sse2/avx/avx2/avx512.cpp`); `cmake/CompilerFlags.cmake` (Unix
  Release is `-O3` with no `-m` flag; Windows is `/O2`). Confirmed in
  `build-clangcl/build.ninja`: `laplace.cpp.obj` is built with
  `/arch:AVX512`, and its `fabs` loop is 512-bit, unrolled ×4.
- **Mechanism.** In-file loops are not dispatched: fixups, Laplace `fabs`,
  all of Uniform, Cauchy PDF, the discrete loops. On Z they are AVX-512;
  on K, I and M builds they are SSE2 or NEON. The tables are keyed by the
  runtime SIMD level, one machine per level
  (`include/libstats/core/dispatch_thresholds.h`). A Linux AVX-512 user
  runs SSE2 loops with Z's costs; a Windows AVX2 user runs AVX2 loops (and
  F3's `vmaskmovpd`) with K's.
- **Affects.** Every x86 configuration that is not one of Z-Windows,
  K-macOS, I-Linux.
- **Change.** Build and library; a decision for the user. Options: (a)
  move the in-file loops into `VectorOps` kernels so they dispatch; (b)
  build distribution TUs at the baseline ISA on every platform; (c) keep
  it and document that a table belongs to an (OS, compiler, SIMD level)
  triple.
- **Tables.** Yes, across OS and compiler. Uniform is the clearest case:
  its whole kernel is an in-file loop.
- **Confidence.** Flags and Z codegen confirmed; Unix codegen inferred.
- **Probe.** On K and I: `objdump -d` of `uniform.cpp.o` and count `ymm`
  uses (expect none). On Z: `strategy_profile` on Uniform and Laplace in a
  `LIBSTATS_PORTABLE=ON` build against the default build.

### F6. The PARALLEL job's atomics share a cache line with what every slice reads

- **Where.** `src/thread_pool.cpp:311-375` (`SliceJob`), `:361`, `:370`,
  `:414`.
- **Mechanism.** Confirmed in the disassembly of `SliceJob::work`:
  `kernel` +0x00, `context` +0x08, `count` +0x10, `slice` +0x18, `runners`
  +0x20, `next` +0x28, `done` +0x30, `helperIn` +0x38, all in one 64-byte
  line; and the loop reloads `kernel` and `context` from the job for every
  slice (`mov rcx,[rax+8]; call [rax]`). Each claim (`lock cmpxchg` on
  `next`) and each completion (`lock xadd` on `done`) by another thread
  invalidates that line, so every slice begins with a contended read.
  Inference: 100–200 ns per slice under contention, which is of the order
  of the work in a 1024-element slice of Uniform (0.135 ns per element on
  Z) and small against Gamma.
- **Affects.** All tiers; cheap kernels most; more with more cores.
- **Change.** Library, small: copy `kernel`, `context`, `count`, `slice`
  to locals before the loop, and give `next` and `done` their own lines
  (`alignas(64)`).
- **Tables.** Yes for cheap families: it raises PARALLEL's cost, so their
  V→P crossovers sit too high.
- **Confidence.** Layout and reload confirmed; cost speculative.
- **Probe.** P5 (§4) on Z.

### F7. A scalar call costs 6–46 ns, almost all of it lock and call overhead

- **Where.** `include/libstats/core/dispatch_utils.h:198-206` (SCALAR
  calls the public scalar method per element);
  `include/libstats/core/distribution_cache.h:153-166` (`withCacheSnapshot`
  takes a `shared_lock`); `src/performance_dispatcher.cpp:19-20` (AUTO is
  SCALAR below `getMinThreshold()`: 8 on AVX tiers, 4 on SSE2 and NEON,
  fixed, not measured).
- **Mechanism.** Measured (committed bundles, SCALAR ns per element, flat
  across sizes): Z 6.2, M 17.5, I 22, K 46, the same for Gaussian LogPDF
  and for Laplace LogPDF, which has no transcendental. VECTORIZED at 64
  elements costs 1.3 (M) to 4.5 (I) ns per element for Gaussian LogPDF. Inference: the lock
  dominates (libc++ `shared_mutex` is a mutex and two condition
  variables). Two consequences. AUTO uses SCALAR for 2–7 elements where the
  batch path with one snapshot is probably cheaper. And readers of one
  shared distribution object write the same lock word, which on Windows
  shares a line with the parameters, so concurrent scalar callers contend.
- **Affects.** All platforms; macOS most.
- **Change.** Library design input, already open in AGENTS.md ("one state
  under every strategy is a v3 design input"). Options: a version-checked
  lock-free snapshot (`generation_` exists, `distribution_cache.h:35`);
  route 2–7 elements to the batch path.
- **Tables.** Not rows of 8 or more. It sets the cost of every single-value
  call.
- **Confidence.** Numbers measured; attribution to the lock inferred.
- **Probe.** P6 (§4) on K (largest effect) and Z.

### F8. The bench never charges PARALLEL for moving data between cores

- **Where.** `tools/strategy_profile.cpp:322` (inputs are redrawn only at
  or below `refill_max_`, default 16,384); the output is never read back.
- **Mechanism.** Above 16,384 elements each helper keeps its piece of the
  input in its own L2 from the previous call, and the results it wrote
  stay in its cache. A real caller writes the input and reads the output
  on its own core, so each line crosses cores twice. Inference: PARALLEL
  is under-costed from 16K to a few hundred thousand elements.
- **Affects.** All tiers; bench only.
- **Change.** Bench: redraw (or at least rewrite) inputs at every size and
  sum the output inside the timed call for every strategy.
- **Tables.** Yes: V→P crossovers may sit too low.
- **Confidence.** Code confirmed; size of effect speculative.
- **Probe.** P7 (§4) on Z.

### F9. The bench measures only 64-byte-aligned buffers; the kernels do not peel

- **Where.** `tools/bench/bench_buffers.h:32-61` (input page-aligned,
  output offset rounded down to 64); every kernel in `src/simd_avx.cpp`,
  `simd_avx2.cpp`, `simd_avx512.cpp` starts at `i = 0` with unaligned
  loads and stores.
- **Mechanism.** A `std::vector<double>` is 16-byte aligned. glibc's large
  blocks sit at page + 16, so every 512-bit access and every second 256-bit
  access splits a cache line, and one in 64 or 128 splits a page.
  Inference: 10–30% on store-heavy cheap kernels at 512 bits, less at 256,
  none at 128.
- **Affects.** AVX-512 most, then AVX and AVX2; not SSE2 or NEON.
- **Change.** Bench first (an option to offset both buffers by 16 bytes);
  library only if the probe shows a cost worth an alignment peel on the
  output.
- **Tables.** Slightly: it raises VECTORIZED's real cost, so real
  crossovers are a little lower than the tables say.
- **Measured, Z, 2026-12-25.** The output's 32-byte alignment decides it: with
  it, a misaligned input costs 3–8%; without it, up to 1.32×.
- **Confidence.** Code confirmed; cost measured on Z only.
- **Probe.** P1 with both pointers advanced by 16 bytes (one-line change),
  on Z and K.

### F10. `ThreadScratch` is a default-allocated vector

- **Where.** `src/batch_scratch.h:46-82`; users `src/cauchy.cpp:617`,
  `src/inverse_gamma.cpp:693`.
- **Mechanism.** 16-byte alignment (F9), a heap-drawn page offset against
  `values` and `results` (F1, F4), and `resize` zero-fills on growth. The
  buffer persists, so a bad offset lasts for the thread's life.
- **Affects.** All tiers; Cauchy LogPDF and InverseGamma only.
- **Change.** Library, small: allocate 64-byte aligned with a page of
  slack and choose the start as in F4.
- **Tables.** Those two families' rows, by chance.
- **Confidence.** Code confirmed; effect inferred.
- **Probe.** P4, run on Cauchy LogPDF.

### F11. Bench inputs and parameters are not representative in two rows

- **Where.** `tools/bench/profile_inputs.h:37` (Gaussian input is a sorted
  ramp from −4 to 4); `tools/strategy_profile.cpp` parameter choices
  (Gaussian(0,1), Uniform(0,1), Exponential(1), LogNormal(0,1) all take
  special-case paths).
- **Mechanism.** Gaussian CDF's tail fixup (`src/gaussian.cpp:1085-1092`)
  calls a scalar function for `w < -1`: 32% of a ramp, 8% of N(0,1) data,
  and the ramp makes the branch perfectly predictable. The standard
  parameters skip steps that general parameters run.
- **Affects.** All tiers; bench only.
- **Change.** Bench: shuffle the ramp or draw N(0,1); profile a
  non-standard parameter set as well.
- **Tables.** Gaussian CDF's cost, and any family whose special case skips
  a pass.
- **Confidence.** Code confirmed; effect inferred.
- **Probe.** `strategy_profile` on Gaussian CDF with the ramp against a
  shuffled ramp (one-line change in a scratch copy), Z.

### F12. PARALLEL allocates per batch

- **Where.** `src/thread_pool.cpp:414` (`make_shared<SliceJob>`);
  `include/libstats/platform/thread_pool.h:76`, `:201`
  (`std::deque<std::function<void()>>`).
- **Mechanism.** One job allocation per batch. The MSVC STL allocates one
  deque block per task under the queue lock and frees it on a worker;
  libstdc++ heap-allocates each copy of the task (inference from the
  capture size). Small blocks, so no F1-style placement effect; only
  allocator cost and cross-thread frees.
- **Affects.** All platforms; small.
- **Change.** Library, optional: a fixed ring of plain task records.
- **Tables.** No.
- **Confidence.** Code confirmed; cost speculative.
- **Probe.** None needed unless P5 leaves time unexplained.

### F13. Intel AVX-512 is untested

- **Where.** `include/libstats/core/dispatch_thresholds.h` (kAvx512 is Z
  only); `tools/bench/sustained_timing.h:302-314` (`vectorWarmAvx` warms
  256-bit only).
- **Mechanism.** Skylake-X-class CPUs lower frequency for 512-bit code and
  take microseconds to power the upper halves; the global `/arch:AVX512`
  (F5) puts 512-bit code in every TU, including short loops. Zen 4 has
  neither behaviour, so Z's table says nothing about them.
- **Affects.** Intel AVX-512 only.
- **Change.** None now. Record that kAvx512 is a Zen 4 table. A 512-bit
  warm step is needed before any Intel capture.
- **Tables.** Unknown for Intel.
- **Confidence.** Speculative; no machine.
- **Probe.** Needs an Intel AVX-512 machine.

### F14. `parallelBatchFit` goes parallel on dataset count alone

- **Where.** `include/libstats/core/parallel_batch_fit.h:60`, `:88`.
- **Mechanism.** Eight or more datasets go to the pool whatever their
  size, each chunk through `submit` (a `packaged_task` and a future).
  Eight datasets of ten points pay several wake-ups for microseconds of
  work.
- **Affects.** All platforms. **Change.** Library: gate on total elements.
  **Tables.** No. **Confidence.** Code confirmed. **Probe.** Time
  `parallelBatchFit` on 8 × 10 points against a serial loop, any machine.

### F15. No denormal policy

- **Where.** No FTZ, DAZ or MXCSR use anywhere in `src/` or `include/`.
- **Mechanism.** `exp` results for x below about −708 and subnormal
  products take microcode assists on Intel (about 150 cycles each); less
  on Zen and Apple. Data-dependent; the bench inputs avoid subnormals.
- **Change.** None recommended: setting FTZ/DAZ in a library changes the
  caller's results. Document it. **Tables.** No. **Confidence.**
  Confirmed absent; cost from general knowledge.

### F16. Code-layout coverage has gaps

- **Where.** `cmake/CodeLayout.cmake`.
- **Mechanism.** The JCC and loop-alignment flags cover libstats' own
  targets. They do not cover corvus or Highway (corvus#127), the tools
  (`strategy_profile.cpp.obj` has no layout flags; its reference loops use
  `aligned(64)`), header code compiled by a consumer, or MSVC, which has
  no loop alignment.
- **Change.** Build: apply the flags to the bench tools; corvus under its
  own issue. **Tables.** The reference steps, hence normalised units.
  **Confidence.** Flags confirmed.

### F17. `vector_pow_avx` re-reads its input after storing its output (correctness, not placement)

- **Where.** `src/simd_avx.cpp:461-473`.
- **Mechanism.** It breaks the AGENTS.md rule that a kernel never re-reads
  input after the store. Called in place it would test the already
  overwritten value. No distribution calls it; tests do. **Confidence.**
  Read, not run. **Probe.** Call it with `output == base` on a negative
  exponent and compare with the out-of-place result.

## 3. Checked and found clean

- **AVX↔SSE transitions.** Clang inserts `vzeroupper` before calls
  (confirmed in `laplace`); K's 2026-12-17 evidence already retracted this
  cause.
- **Loop alignment.** Hot loops in the library objects sit at 64-byte
  addresses; the layout flags work.
- **No gathers** in the AVX2 or AVX-512 kernels. NEON's table lookups are
  two scalar-indexed loads per vector from aligned tables.
- **Batch kernels do not allocate** after `3c2a9037`.
- **CPU feature queries** are one atomic load; `cpu_tier()` compares
  strings only on a legacy branch.
- **`VectorOps` dispatch** is a function-static table and one indirect
  call per step.
- **Thread-pool counters** are all written under the queue lock.
- **PARALLEL piece boundaries** are 64-element aligned; two threads share
  at most one output line per boundary, written once.
- **Store forwarding in kernels.** The AVX2 `log` store-and-reload is a
  wide store and narrower loads, which forwards.
- **First-touch page faults.** `InOut` zero-fills before timing.
- **Distribution object placement.** PLAN T3 measured no effect.
- **`sample(n)`** takes one snapshot per call, not one per element.
- **State of the tables.** All four tiers' committed bundles (`ee154c8`,
  `7a37440`, `377477cd`) predate both `63f3d747` and `3c2a9037`. PLAN
  already records the recapture as owed; nothing new.

## 4. Probes, cheapest and most decisive first

None of these was run. Run them on a quiet machine, Release only.

These are the audit's sketches. The programs that run are
`tools/bench/probes/`, driven by `scripts/probe_run.py`; `PLAN.md`, "Probe
runbook", lists the machines and where the programs differ from this text.

**P1 — offset sweep, forward and backward (F1, F9). Z, K, I, M. Minutes.**
Standalone. A slow band in `forward` that is absent in `backward` confirms
the direction fix. For F9, change `block` to `block + 16`.

```cpp
// alias_sweep.cpp - P1. out[i] = in[i] + c, forward and backward, swept over
// (out - in) mod 4096. No libstats dependency. Prints ns/element (minimum of 200 trials).
// Build (Release only):  clang-cl /O2 /std:c++17 /arch:AVX2 /EHsc alias_sweep.cpp     (Z; also /arch:AVX512)
//                        c++ -O3 -mavx2 -std=c++17 alias_sweep.cpp -o alias_sweep   (K)
//                        g++ -O3 -mavx  -std=c++17 alias_sweep.cpp -o alias_sweep   (I)
//                        c++ -O3 -std=c++17 alias_sweep.cpp -o alias_sweep          (M)
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>

#if defined(_MSC_VER)
    #define NOINLINE __declspec(noinline)
#else
    #define NOINLINE __attribute__((noinline))
#endif

NOINLINE void forward(const double* in, double* out, std::size_t n, double c) {
    for (std::size_t i = 0; i < n; ++i)
        out[i] = in[i] + c;
}
NOINLINE void backward(const double* in, double* out, std::size_t n, double c) {
    for (std::size_t i = n; i-- > 0;)
        out[i] = in[i] + c;
}

template <typename F>
double nsPerElement(F f, const double* in, double* out, std::size_t n) {
    using clk = std::chrono::steady_clock;
    double best = 1e300;
    for (int trial = 0; trial < 200; ++trial) {
        const auto t0 = clk::now();
        for (int rep = 0; rep < 64; ++rep)
            f(in, out, n, 1.0);
        const double ns = std::chrono::duration<double, std::nano>(clk::now() - t0).count();
        if (ns < best)
            best = ns;
    }
    return best / (64.0 * static_cast<double>(n));
}

int main(int argc, char** argv) {
    const std::size_t n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1024;  // L1-resident
    const std::size_t page = 4096, span = (n * 8 + page - 1) / page * page;
    auto* block = static_cast<unsigned char*>(::operator new(3 * span + 2 * page, std::align_val_t{page}));
    auto* in = reinterpret_cast<double*>(block);
    for (std::size_t i = 0; i < n; ++i)
        in[i] = static_cast<double>(i);
    static const int offsets[] = {0,    8,    16,   24,   32,   48,   64,   96,   128,  192, 256,
                                  512,  1024, 2048, 3072, 3584, 3840, 3968, 4032, 4064, 4080, 4088};
    std::printf("n=%zu\noffset  forward  backward  (ns/element)\n", n);
    for (int off : offsets) {
        auto* out = reinterpret_cast<double*>(block + span + page + off);
        for (std::size_t i = 0; i < n; ++i)
            out[i] = 0.0;  // first touch
        std::printf("%6d  %7.3f  %8.3f\n", off, nsPerElement(forward, in, out, n),
                    nsPerElement(backward, in, out, n));
    }
    ::operator delete(block, std::align_val_t{page});
    return 0;
}
```

**P3 — masked-store fixup (F3). Z; K for contrast. Minutes.** Standalone.
Both shapes compile on clang-cl 23.1.7; the guarded shape has no masked
store on its common path (confirmed in the object, not timed).

```cpp
// maskstore_probe.cpp - P3. The fixup-loop shape, written two ways. x86 only.
// Build:  clang-cl /O2 /std:c++17 /arch:AVX2 /EHsc maskstore_probe.cpp   (Z; repeat with /arch:AVX512)
//         c++ -O3 -mavx2 -std=c++17 maskstore_probe.cpp       (K)
// Confirm the codegen first:  llvm-objdump -d <obj> | grep -c vmaskmovpd   (in fixupConditional only)
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <vector>

#if defined(_MSC_VER)
    #define NOINLINE __declspec(noinline)
#else
    #define NOINLINE __attribute__((noinline))
#endif

// As the library writes it (src/exponential.cpp:799-803): a conditional store.
NOINLINE void fixupConditional(const double* values, double* results, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        if (values[i] < 0.0)
            results[i] = -std::numeric_limits<double>::infinity();
    }
}
// The candidate: count first (a read-only pass, no stores), fix up only when needed.
// A select written in source does not help: clang 23 folds store(select(c, x, load p), p)
// back into a masked store.
NOINLINE void fixupGuarded(const double* values, double* results, std::size_t n) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < n; ++i)
        bad += values[i] < 0.0 ? 1u : 0u;
    if (bad != 0)
        fixupConditional(values, results, n);
}

template <typename F>
double nsPerElement(F f, const double* v, double* r, std::size_t n) {
    using clk = std::chrono::steady_clock;
    double best = 1e300;
    for (int trial = 0; trial < 200; ++trial) {
        const auto t0 = clk::now();
        for (int rep = 0; rep < 64; ++rep)
            f(v, r, n);
        const double ns = std::chrono::duration<double, std::nano>(clk::now() - t0).count();
        if (ns < best)
            best = ns;
    }
    return best / (64.0 * static_cast<double>(n));
}

int main() {
    const std::size_t n = 1024;
    std::vector<double> values(n + 512), results(n + 512, 1.0);
    for (std::size_t i = 0; i < n; ++i)
        values[i] = 0.5 + static_cast<double>(i);  // all in support: every mask is zero
    std::printf("conditional store: %.3f ns/element\n",
                nsPerElement(fixupConditional, values.data(), results.data(), n));
    std::printf("count, then fix:   %.3f ns/element\n",
                nsPerElement(fixupGuarded, values.data(), results.data(), n));
    return 0;
}
```

**P2 — blocking (F2). K, then I and M; Z as the control.** A scratch
program that links `stats_static`, pins one thread and times, for n in
{8192, 32768, 100000, 500000}:

```cpp
stats::detail::PerformanceHint hint;
hint.strategy = stats::detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
// (a) one call
dist.getLogProbability(in, out, hint);
// (b) the same work in L1-sized blocks
for (std::size_t o = 0; o < n; o += 1024) {
    const std::size_t m = std::min<std::size_t>(1024, n - o);
    dist.getLogProbability(in.subspan(o, m), out.subspan(o, m), hint);
}
```

`in` is a `std::span<const double>` and `out` a `std::span<double>` over
`InOut` buffers (`tools/bench/bench_buffers.h`). Use Gaussian and
Exponential with general parameters. If (b) beats (a) above 32K, F2 holds.

**P4 — scratch placement (F4, F10). Z and I.** Use the existing tool,
many short processes, and look for a bimodal VECTORIZED cost:

```sh
for i in $(seq 1 60); do
  ./tools/strategy_profile -d LogNormal,Gumbel,Cauchy -s 4096,16384 \
      -S VECTORIZED -o run_$i.csv
done
```

(On Z, the PowerShell equivalent with `build-clangcl\tools\strategy_profile.exe`.
The `-d` names are those in a committed bundle's CSV.) More than one
mode across processes confirms F4. PLAN's 30-process Laplace check is the
template.

**P5 — job line sharing (F6). Z.** Patch a scratch copy of
`src/thread_pool.cpp` (locals for `kernel`/`context`/`count`/`slice`;
`alignas(64)` on `next` and `done`), build it into a second tree, and
compare PARALLEL for Uniform PDF and Gaussian LogPDF at 100,000 and
500,000 with `strategy_profile`, three alternating runs each.

**P6 — scalar cost (F7). K, Z.** In a scratch program: time AUTO against
forced VECTORIZED for n = 2…16 on one Gaussian object; then N threads
each calling `getProbability(x)` on one shared object against one object
per thread.

**P7 — cache ownership (F8). Z.**

```sh
LIBSTATS_BENCH_REFILL_MAX=500000 ./tools/strategy_profile -d Uniform,Gaussian,Gamma \
    -s 20480,51200,100000 -S VECTORIZED,PARALLEL -o refill_all.csv
./tools/strategy_profile -d Uniform,Gaussian,Gamma \
    -s 20480,51200,100000 -S VECTORIZED,PARALLEL -o refill_default.csv
```

Three alternating runs.
If PARALLEL's cost rises and VECTORIZED's does not, F8 holds. Reading the
output inside the timed call needs a scratch edit of the tool.

Order: P1 and P3 first (standalone, decisive, no library build). Then P2
on K, which decides whether the recapture should wait for a library change.
Then P4 and P5, which are small library changes if confirmed. P6 and P7
last.

## 5. Not checked

- No timing of any kind; no build of the library; no test run. The only
  compilation was the two probe files to objects (clang-cl 23.1.7,
  `/arch:AVX2` and `/arch:AVX512`), to confirm they compile and to read
  their code.
- K, I and M: their objects, allocators and timing. Statements about
  their codegen come from the CMake flags.
- Intel AVX-512: no machine.
- corvus and Highway internals (out of scope by instruction).
- `include/libstats/platform/parallel_execution.h` (used only by
  `GaussianDistribution::fit`), the SSE2 and NEON kernels line by line,
  `tools/bench/table_ab_bench.cpp` and the older benches under
  `tools/bench/` that still use plain `std::vector` buffers
  (`batch_gap_bench`, `distributions_bench`, `elementary_bench`,
  `pool_trace`, `sched_probe`, `v242_cost_bench`): if any of those feeds a
  decision, it has the pre-`63f3d747` buffer hazard.
