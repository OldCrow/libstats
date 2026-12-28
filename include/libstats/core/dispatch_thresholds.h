#pragma once

/**
 * @file dispatch_thresholds.h
 * @brief Profiling-derived constexpr lookup table for dispatch strategy thresholds
 *
 * Each threshold is the batch size at which parallel execution sustainably
 * beats VECTORIZED for a given (SIMD level, distribution, operation) triple.
 * Values are derived from Release-build profiling bundles captured on four
 * target architectures (see data/profiles/dispatcher/).
 *
 * SIZE_MAX means "never parallel" — VECTORIZED is always preferred.
 *
 * The SCALAR→VECTORIZED boundary is handled separately by SIMDPolicy::getMinThreshold()
 * and is architecture-independent within a SIMD level (typically 4–8 elements).
 */

#include "distribution_meta.h"  // kDistributionTypeCount, DistributionType ordering
#include "libstats/platform/dispatch_switch.h"
#include "libstats/platform/simd_policy.h"
#include "performance_dispatcher.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

namespace stats {
namespace detail {

/**
 * @brief Operation types for per-operation threshold resolution
 */
enum class OperationType {
    PDF,       ///< Probability density/mass function
    LOG_PDF,   ///< Log-probability density/mass function
    CDF,       ///< Cumulative distribution function
    BATCH_FIT  ///< Parallel batch parameter estimation
};

namespace dispatch_table {

/// Sentinel: VECTORIZED is always preferred over parallel strategies.
constexpr std::size_t NEVER = std::numeric_limits<std::size_t>::max();

/// Minimum datasets for parallel batch fitting (architecture-independent).
constexpr std::size_t BATCH_FIT_MIN = 8;

// ============================================================================
// Per-architecture parallel thresholds: (DistributionType, OperationType) → size
// Derived from strategy_profile Release builds captured in data/profiles/dispatcher/.
//
// Reading guide: each value is the smallest batch size at which a parallel
// strategy sustainably beats VECTORIZED up to 500K elements.
// NEVER means VECTORIZED always wins on that machine for that operation.
//
// Table layout: {pdf, log_pdf, cdf} per distribution row.
// 2026-10-14: every SIMD table re-derived from the R8 bundles (code d1adc95) by
// scripts/derive_threshold_rows.py (note above each table). The smallest value
// in any table is now 2048 (no 64-element profiler-floor rows remain), and the
// only NEVER cell left is kNeon Uniform PDF (kAvx2 Uniform CDF took 25k in 4c3a133). The
// v2.4.0 notes below describe the older tables:
// GEOMETRIC and BETA PDF/LogPDF were NEVER on all four measured tiers then
// (BEST=VECTORIZED at 2M, all runs, post-parallelForSlices repair); the June
// kAvx Beta row {128,128,256} was an inference the capped-build measurement
// corrected.
//
// Measurement resolution caveat (applies to all architectures):
//   Profiler timing resolution floors out around 0.1–0.2 µs. At batch sizes
//   below ~64 elements, many measurements read 0.0 µs regardless of strategy,
//   making the derived crossover unreliable (noise can make parallel appear to
//   win at batch=8 simply because both scalar and SIMD round to the same tick).
//   When recalibrating this table, treat any crossover derived from sizes < 64
//   as suspect and clamp the threshold upward to at least 64 rather than
//   encoding the noise artifact.
// ============================================================================

/**
 * @brief Thresholds for one distribution across the three scalar-batch operations.
 */
struct ThresholdRow {
    std::size_t pdf;
    std::size_t log_pdf;
    std::size_t cdf;
};

/**
 * @brief Empirical parallel thresholds for one SIMD architecture.
 *
 * Indexed by static_cast<std::size_t>(DistributionType); must match enum order.
 * Adding a distribution requires appending one ThresholdRow to every kXxx
 * table instance below — no switch changes needed.
 * The std::array<ThresholdRow, kDistributionTypeCount> type fixes the table
 * size to exactly kDistributionTypeCount entries. Omitted trailing rows are
 * zero-initialized ({0,0,0}), which is threshold 0 (always parallel) not NEVER;
 * always append explicit {NEVER,NEVER,NEVER} rows for unimplemented distributions.
 */
using ArchTable = std::array<ThresholdRow, kDistributionTypeCount>;

// --- NEON (Apple M1, 128-bit, 8C/8T, macOS/GCD) ---
// data/profiles/dispatcher/2026-06-30T03-46-48Z_darwin-arm64_feat-v2-architecture_sha-641bf62
// data/profiles/dispatcher/2026-06-30T04-08-19Z_darwin-arm64_feat-v2-architecture_sha-641bf62
// data/profiles/dispatcher/2026-06-30T04-30-11Z_darwin-arm64_feat-v2-architecture_sha-641bf62
//
// Three sequential --large Release-mode bundles on feat/v2-architecture (641bf62).
// Method: see scripts/PROFILING_METHOD.md (canonical; V→P = min(P,WS) < VECT;
// NEVER when best@max = VECTORIZED or SCALAR).
//
// Warm-pool artifacts in this --large run set (pool accumulates heat across
// distributions; each run is ~20 min with 60 s inter-run sleep):
//   - Gamma PDF:       {1024,512,64}; monotonic warm-pool gradient R1→R3; algorithm
//     gave 512 (lower pair); kAvx2=25k provides cross-arch anchor; override → 25000.
//   - Discrete CDF:    {750k,1M,64}; R3=64 warm-pool; upper pair {750k,1M}→1M.
//     Bimodal: 15625×. Encoded 1000000 (upper pair c/b=1.33≤10).
//   - Rayleigh LogPDF: {25k,25k,64}; R3=64 warm-pool; upper pair→25000. Bimodal: 390×.
//   - Laplace PDF:     {64,6k,6k}; R1=64 (pool still warm from preceding distributions
//     within R1 after 60 s sleep); upper pair→6144. 96×.
//   - Binomial CDF:    BEST=VECTORIZED (R1) / SCALAR (R2,R3) at 2M → NEVER.
//     Prior kNeon=64 came from fb8e8b6 standard-grid runs (cold pool); sha-641bf62
//     code changes appear to have eliminated the parallel advantage for this path.
//   - NegBinomial CDF: BEST=VECTORIZED (R2) / SCALAR (R3) at 2M → NEVER.
//   - Geometric CDF:   BEST=SCALAR all 3 runs at 2M → NEVER (delegates to NegBinomial).
//   - Beta PDF/LogPDF: BEST=VECTORIZED all 3 runs at 2M → NEVER.
//     Prior kNeon=512/256 (fb8e8b6); SIMD path now dominates up to 2M.
//
// Key changes vs prior kNeon (sha-fb8e8b6, standard-grid, 2026-06-24):
//   - Gaussian PDF:      25000 → 50000   ({25k,50k,25k} → max=50k)
//   - Exponential PDF:   50000 → 25000   ({25k,8k,25k}; hi/lo=3.0 → max=25k)
//   - Discrete PDF:      75000 → 50000   ({50k,25k,50k} → max=50k)
//   - Discrete CDF:      NEVER → 1000000 (bimodal; R3=64 warm-pool; upper pair {750k,1M}→1M)
//   - Poisson PDF:         512 → 4096    ({2k,4k,512}; hi/lo=8 → max=4096)
//   - Poisson LogPDF:     1024 → 256     ({6k,128,256}; lower pair b/a=2 → 256)
//   - Gamma PDF:         50000 → 25000   (warm-pool override from {1024,512,64}; kAvx2=25k)
//   - Gamma LogPDF:         64 → 256     ({64,256,64} → max=256)
//   - StudentT LogPDF:   50000 → 25000   ({25k,25k,25k} → 25k; consistent)
//   - StudentT CDF:        256 → 64      ({64,64,64} → 64; consistent)
//   - Beta PDF:            512 → NEVER   (BEST=VECTORIZED all 3 runs at 2M)
//   - Beta LogPDF:         256 → NEVER   (BEST=VECTORIZED all 3 runs at 2M)
//   - ChiSquared PDF:     8192 → 512     ({512,256,256} → max=512; consistent)
//   - ChiSquared LogPDF:    64 → 128     ({64,64,128} → max=128)
//   - LogNormal PDF:     25000 → 10000   ({10k,10k,6k} → max=10k)
//   - LogNormal CDF:     NEVER → 256     ({256,256,256} → 256; consistent)
//   - Pareto PDF:       100000 → 75000   ({75k,50k,25k} → max=75k)
//   - Weibull LogPDF:    75000 → 50000   ({50k,25k,50k} → max=50k)
//   - Weibull CDF:      100000 → 50000   ({50k,50k,8k} → max=50k)
//   - Rayleigh PDF:      25000 → 10000   ({10k,6k,6k} → max=10k)
//   - Rayleigh LogPDF:     128 → 25000   (bimodal {25k,25k,64}; R3 warm; upper pair→25k)
//   - VonMises LogPDF:  300000 → 500000  ({400k,400k,500k} → max=500k)
//   - Binomial CDF:         64 → NEVER   (see warm-pool note above)
//   - NegBinomial CDF:     256 → NEVER   (see warm-pool note above)
//   - Geometric CDF:     NEVER → NEVER   (confirmed; CDF BEST=SCALAR all 3 runs)
//   - Laplace PDF:       NEVER → 6144    (new; {64,6k,6k} upper pair; warm R1 discarded)
//   - Laplace LogPDF:    NEVER → 64      (new; {64,64,64} → 64)
//   - Laplace CDF:       NEVER → 256     (new; {256,256,256} → 256)
//   - Cauchy PDF:        NEVER → 25000   (new; {10k,25k,10k} → max=25k)
//   - Cauchy LogPDF:     NEVER → 50000   (new; {25k,25k,50k} → max=50k)
//   - Cauchy CDF:        NEVER → 512     (new; {64,64,512} → max=512)
// 2026-10-14: rows re-derived at the v2.5.0 head from the R8 bundle
// 2026-10-14T04-39-37Z_darwin-arm64_dev-v2.4.2_sha-d1adc95
// by scripts/derive_threshold_rows.py (PLAN.md R8, the 2026-10-14 rules; fork value 2048).
// A row marked "2026-10-14:" names its old and new values; the prose after the marker
// predates the re-derivation and describes the older measurement.
// 2026-11-22: re-derived on dev/v3.0.0-corvus-adoption (cfbb992) from
// 2026-11-22T17-20-47Z_darwin-arm64_dev-v3.0.0-corvus-adoption_sha-cfbb992; one row changed
// (Poisson LogPDF), the rest measure within one grid step or lost the table_ab A/B
// (docs/bench-evidence/2026-11-22-m1-neon-threshold-rows/).
// PROVISIONAL: the bundle and the A/B were timed before the per-cell steady-state change
// (#320, 8c55bfc), with the polling work-stealing pool alive. Whether kNeon is re-captured
// follows the batch-gap check (PLAN.md, L7).
// 2026-12-16: rows re-derived at the v3.0.0 step 7 head from the spaced bundle (gap 2000 us)
// 2026-12-19T19-21-10Z_darwin-arm64_dev-v3.0.0-corvus-adoption_sha-7a37440
// by scripts/derive_threshold_rows.py (PLAN.md step 7: margin 1.25, no rule 2 or decision sets;
// fork value 2048). A row marked "2026-12-16:" names its old and new values; the prose after the
// marker predates the re-derivation and describes the older measurement.
constexpr ArchTable kNeon = {{
    /* UNIFORM(0)            */ {500000, NEVER,
                                 16384},  // 2026-12-16: PDF NEVER→500k, LogPDF 500k→NEVER, CDF
                                          // 25k→16384. 2026-10-14: LogPDF NEVER→500k, CDF 64→25k.
    /* GAUSSIAN(1)           */ {75000, 200000, 25000},  // 2026-12-16: CDF 10k→25k. 2026-10-14: PDF
                                                         // 50k→75k, LogPDF 64→200k, CDF NEVER→10k.
    /* EXPONENTIAL(2)        */ {75000, 200000, 10000},  // 2026-12-16: CDF 25k→10k. 2026-10-14: PDF
                                                         // 25k→75k, LogPDF 64→200k.
    /* DISCRETE(3)           */ {200000, 200000, 75000},  // 2026-10-14: PDF 50k→200k, LogPDF
                                                          // 50k→200k, CDF 1000k→75k. CDF: bimodal
                                                          // {750k,1M,64}; R3 warm; upper pair→1M
    /* POISSON(4)            */ {16384, 20480, 2048},     // 2026-12-16: PDF 4096→16384, LogPDF
                                                          // 10k→20480. 2026-10-14: LogPDF 256→2048,
                                                          // CDF 256→2048.
    // 2026-11-22 (corvus adoption, cfbb992): LogPDF 2048→10k. Runs 8192/4096/10k; table_ab
    // ABAB: PARALLEL 1.3-1.8x behind VECTORIZED at 2048-4096, 1.04-1.23x behind at 8192-10k,
    // 0.6x at 25k.
    // GAMMA/BETA/LOG_NORMAL rows re-measured 2026-09-04 after the
    // parallelForSlices repair (#143): their sliced PARALLEL paths had never
    // actually forked, so the June rows were calibrated against a
    // secretly-serial parallel strategy. Values are sustained V→P crossovers
    // (parallel beats VECTORIZED at that size and every larger one — not the
    // first noise tie), max across three --large Release runs per
    // PROFILING_METHOD.md Step 3. Beta PDF/LogPDF stay NEVER: parallel loses
    // to the memory-bound SIMD kernel at every measured size, as on kAvx512.
    /* GAMMA(5)              */ {50000, 50000, 2048},  // 2026-12-16: LogPDF 25k→50k. 2026-10-14:
                                                       // LogPDF 75k→25k, CDF 4096→2048. re-measured
                                                       // post-repair
                                                       // ({25k,25k,50k}/{75k×3}/{4096,4096,2048})
    /* STUDENT_T(6)          */ {50000, 50000, 2048},  // 2026-12-16: LogPDF 25k→50k. 2026-10-14:
                                                       // CDF 64→2048.
    /* BETA(7)               */ {12288, 16384, 2048},  // 2026-12-16: PDF 8192→12288, LogPDF
                                                       // 10k→16384. 2026-10-14: CDF 4096→2048, PDF
                                                       // NEVER→8192, LogPDF NEVER→10k. PDF/LogPDF:
                                                       // BEST=VECTORIZED all 3 runs at 2M
                                                       // (post-repair); CDF {4096×3}
    /* CHI_SQUARED(8)        */ {25000, 50000, 2048},  // 2026-10-14: PDF 512→25k, LogPDF 128→50k,
                                                       // CDF 64→2048.
    /* LOG_NORMAL(9)         */ {25000, 50000, 25000},  // 2026-10-14: PDF 50k→25k. re-measured
                                                        // post-repair
                                                        // ({50k×3}/{50k×3}/{10k,10k,25k}); CDF was
                                                        // the sliced path. Prior PDF=25k
                                                        // (pylibstats sweep) superseded by the
                                                        // sustained-crossover re-measure
    /* PARETO(10)            */ {50000, 50000, 20480},  // 2026-12-16: CDF 8192→20480. 2026-10-14:
                                                        // CDF 50k→8192, PDF 75k→50k.
    /* WEIBULL(11)           */ {25000, 25000, 20480},  // 2026-12-16: CDF 8192→20480. 2026-10-14:
                                                        // CDF 50k→8192, LogPDF 50k→25k.
    /* RAYLEIGH(12)          */ {25000, 25000, 10000},  // 2026-12-16: PDF 20k→25k, CDF 25k→10k.
                                                        // PDF: 10000→20000 (pylibstats sweep:
                                                        // trough at N=10k; parallel beats
                                                        // VECTORIZED at N=15k; 20k is conservative
                                                        // safe zone). LogPDF: bimodal {25k,25k,64};
                                                        // upper pair→25k
    /* VON_MISES(13)         */ {25000, 25000, 2048},  // 2026-10-14: PDF 100k→25k, LogPDF 500k→25k,
                                                       // CDF NEVER→2048. The CDF row read NEVER
                                                       // while the batch CDF was memory-bound
                                                       // (#111); the quadrature CDF (96b157f) is
                                                       // compute-bound and measured here.
    /* BINOMIAL(14)          */ {2048, 2048, 2048},    // 2026-10-14: PDF NEVER→2048, LogPDF
                                                       // NEVER→2048, CDF NEVER→2048. CDF: prior 64
                                                       // reversed; BEST=VECTORIZED/SCALAR
    /* NEGATIVE_BINOMIAL(15) */ {2048, 7168, 2048},    // 2026-12-16: LogPDF 2048→7168. 2026-10-14:
                                                       // PDF NEVER→2048, LogPDF NEVER→2048, CDF
                                                       // NEVER→2048. CDF: prior 256 reversed;
                                                       // BEST=VECTORIZED/SCALAR
    /* GEOMETRIC(16)         */ {2048, 6144, 4096},    // 2026-12-16: LogPDF 2048→6144. 2026-10-14:
                                                       // PDF NEVER→2048, LogPDF NEVER→2048, CDF
                                                       // NEVER→4096. PDF/LogPDF VECTORIZED; CDF
                                                       // SCALAR all 3 runs
    /* LAPLACE(17)           */ {50000, 100000, 10000},  // 2026-12-16: CDF 6144→10k. 2026-10-14:
                                                         // LogPDF 64→100k, CDF 256→6144. PDF: the
                                                         // 35k trial value is superseded —
                                                         // 2026-09-04 leg measured sustained 50000
                                                         // in all 3 runs (prior ladder
                                                         // 6144→25k→30k→35k chased a
                                                         // pylibstats-sweep entry dip). LogPDF:
                                                         // floor artefact (64); CDF: consistent
    /* CAUCHY(18)            */ {100000, 300000, 6144},  // 2026-12-16: LogPDF 50k→300k, CDF
                                                         // 8192→6144. 2026-10-14: PDF 25k→100k, CDF
                                                         // 25k→8192. PDF {10k,10k,25k}→25k; LogPDF
                                                         // {25k,25k,50k}→50k. CDF: STALE 512
                                                         // (pre-#48 incomplete-beta delegation)
                                                         // → 25000, re-measured 2026-09-04
                                                         // ({25k,25k,25k} sustained, post-#48
                                                         // std::atan path) — closes #109 here
    // v2.4.0 new-kernel rows: sustained V→P crossovers measured on this
    // machine 2026-09-04 (strategy_profile --large, three runs, max across
    // runs per PROFILING_METHOD.md Step 3; "sustained" = parallel beats
    // VECTORIZED at that size and every larger one, not the first noise tie).
    /* LOGISTIC(19)          */ {25000, 25000, 50000},  // 2026-10-14: PDF 50k→25k, LogPDF 50k→25k.
    /* GUMBEL(20)            */ {50000, 50000, 50000},  // 2026-12-16: PDF 25k→50k. 2026-10-14: PDF
                                                        // 75k→25k.
    /* BERNOULLI(21)         */ {5120, 8192, 12288},    // 2026-12-16: PDF 2048→5120, LogPDF
                                                      // 6144→8192, CDF 6144→12288. 2026-10-14: PDF
                                                      // NEVER→2048, LogPDF NEVER→6144, CDF
                                                      // NEVER→6144. ← BINOMIAL(14) (pure
                                                      // pass-through:
                                                      //   dispatch runs under BINOMIAL's row)
    /* ERLANG(22)            */ {50000, 75000, 2048},  // 2026-12-16: CDF 4096→2048. ← GAMMA(5)
                                                       // (pure pass-through:
                                                       //   dispatch runs under GAMMA's row)
    /* FISHER_F(23)          */ {2048, 5120, 2048},    // 2026-12-16: LogPDF 2048→5120. 2026-10-14:
                                                     // PDF 8192→2048, LogPDF 10k→2048. own kernels;
                                                     // measured post-repair
    /* INVERSE_GAMMA(24)     */ {NEVER, 250000, 2048},   // 2026-12-16: PDF 50k→NEVER, LogPDF
                                                         // 25k→250k. 2026-10-14: LogPDF 75k→25k.
                                                         // pdf/log_pdf ← GAMMA(5) (pass-through
                                                         //   via the log path); cdf own, measured
                                                         //   ({2048×3})
    /* HALF_NORMAL(25)       */ {50000, 100000, 75000},  // 2026-12-16: PDF 100k→50k, LogPDF
                                                         // 200k→100k. 2026-10-14: CDF NEVER→75k.
                                                         // CDF: BEST=VECTORIZED all 3 runs at 2M.
                                                         //   Mechanism (2026-09-04): the parallel
                                                         //   path is per-element libm erf (~21
                                                         //   ns/elem/core on M1) while vector_erf
                                                         //   runs 2.2 ns/elem single-thread —
                                                         //   ~10× per-element; 8 cores of scalar
                                                         //   cover only 8× → 0.83× at 2M. x86
                                                         //   vector_erf is ~5× slower per elem,
                                                         //   so parallel wins there. Economics,
                                                         //   not a defect; accuracy ISA-identical.
    /* TRUNCATED_NORMAL(26)  */ {50000, 75000, 7168},  // 2026-12-16: CDF 4096→7168. 2026-10-14: CDF
                                                       // 25k→4096.
}};

// --- AVX (native since 2026-11-21: Ivy Bridge i7-3820QM, 4P/8T, Linux, GCC 13.3, the only
//          fleet silicon whose native tier is AVX; no FMA, no AVX2. Before that a capped-build
//          measurement: Kaby Lake i7-7820HQ, LIBSTATS_MAX_SIMD_TIER=AVX, macOS/GCD) ---
// History, oldest first; the 2026-11-21 note at the end describes the current values.
// data/profiles/dispatcher/2026-09-04T23-51-14Z_darwin-x86_64_dev-v2.4.0_sha-919a857
//
// First MEASURED kAvx table (2026-09-04): three --large Release runs on a quiet
// machine with AVX2/AVX512 compiled out (LIBSTATS_MAX_SIMD_TIER=AVX; tier asserted
// via system_inspector — active AVX, zero vector_*_avx2 symbols in the archive),
// replacing the June inference table (kAvx2÷2), which was derived from pre-
// parallelForSlices-repair data and carried wrong-direction Beta/FisherF rows.
// Sustained V→P crossovers, median of 3 runs, conservative (max) pick when the
// spread exceeds 2×, sub-64 artifacts clamped per the resolution caveat above.
//
// Direction sanity: measured thresholds sit mostly BELOW kAvx2's, as no-FMA
// vectorized economics predicts (slower VECTORIZED → parallel pays off sooner) —
// the old ÷2 instinct was directionally right, wrong per-row. Biggest inference
// misses the measurement corrected: Beta/FisherF PDF/LogPDF were {128,128,…}
// (parallel-loses in reality, matching every measured tier); Gaussian/Exponential
// PDF were 2–3× too high; several 64-valued rows were resolution noise.
// SSE2 delegates to kAvx; both updated together.
// 2026-10-14: rows re-derived at the v2.5.0 head from the R8 bundle
// 2026-10-13T13-58-00Z_darwin-x86_64_dev-v2.4.2_sha-d1adc95
// by scripts/derive_threshold_rows.py (PLAN.md R8, the 2026-10-14 rules; fork value 4096).
// A row marked "2026-10-14:" names its old and new values; the prose after the marker
// predates the re-derivation and describes the older measurement.
// 2026-11-21: rows re-derived at the v3.0.0 corvus-adoption head (code e890dec) from the native
// bundle 2026-11-21T21-09-06Z_linux-x86_64_dev-v3.0.0-corvus-adoption_sha-cfbb992 by
// scripts/derive_threshold_rows.py (PLAN.md R8, the 2026-10-14 rules; fork value 4096). A row
// marked "2026-11-21:" names its old and new values; the prose after the marker predates the
// re-derivation and describes the older measurement.
// 27 values changed, every one earlier than the capped Kaby Lake build's: without FMA the
// VECTORIZED kernels cost more, so PARALLEL pays off sooner. PARALLEL is behind VECTORIZED at
// the 4096 fork value on 37 of 81 rows here, so a measured 6144 is encoded as 6144, not pulled
// down to 4096 (#291). Settled by a table_ab_bench A/B, which kept three rows and moved one
// (Exponential CDF, Rayleigh CDF, InverseGamma PDF/LogPDF below):
// InverseGamma PDF 200k and LogPDF 25k stand against a profile candidate of 8192: PARALLEL is
// level or behind at 8192-10k and 7-12% ahead at 25k-100k (a serial fixup loop bounded the gain
// until 2026-12-28; the rows predate that change).
// docs/bench-evidence/2026-11-21-ivybridge-threshold-rows/.
// PROVISIONAL: sustained timing has PARALLEL erratic between 4096 and 10000 on this machine, so
// the rows moved into that zone are not confirmed; re-capture is due once strategy_profile
// warms up each cell (#320).
// 2026-12-16: rows re-derived at the v3.0.0 step 7 head from the spaced bundle (gap 2000 us)
// 2026-12-19T04-26-44Z_linux-x86_64_dev-v3.0.0-corvus-adoption_sha-ee154c8
// by scripts/derive_threshold_rows.py (PLAN.md step 7: margin 1.25, no rule 2 or decision sets;
// fork value 4096). A row marked "2026-12-16:" names its old and new values; the prose after the
// marker predates the re-derivation and describes the older measurement.
constexpr ArchTable kAvx = {{
    /* UNIFORM(0)            */ {
        150000, 75000, 25000},  // 2026-12-16: PDF 75k→150k. 2026-11-21: PDF 250k→75k, LogPDF
                                // 200k→75k. 2026-10-14: PDF NEVER→2000k, LogPDF NEVER→200k, PDF
                                // 2000k→250k. CDF: parallel sustains from 25k (all 3 runs) —
                                // differs from kAvx2=NEVER; weaker SIMD leaves room for the fork
    /* GAUSSIAN(1)           */ {25000, 100000, 7168},  // 2026-12-16: PDF 50k→25k, LogPDF 50k→100k,
                                                        // CDF 4096→7168. 2026-11-21: LogPDF
                                                        // 150k→50k.
    /* EXPONENTIAL(2)        */ {25000, 50000, 8192},   // 2026-11-21: LogPDF 100k→50k, CDF 25k→8192
                                                        // (A/B: PARALLEL 1.17-1.35x slower at 4096,
                                                        // the profile's fork-zone value; 0.77x at
                                                        // 8192).
    /* DISCRETE(3)           */ {16384, 16384, 50000},  // 2026-12-16: PDF 50k→16384, LogPDF
                                                        // 50k→16384.
    /* POISSON(4)            */ {4096, 6144, 4096},     // 2026-12-16: LogPDF 4096→6144. 2026-10-14:
                                                        // LogPDF 8192→4096. CDF {64,2048,4096}:
    // conservative 4096 (64 is resolution noise)
    /* GAMMA(5)              */ {10000, 12288, 4096},  // 2026-12-16: PDF 6144→10k, LogPDF
                                                       // 6144→12288. 2026-11-21: LogPDF 25k→6144.
                                                       // CDF {64,64,4096}: conservative 4096 (64s
                                                       // are resolution noise)
    /* STUDENT_T(6)          */ {10000, 16384, 4096},  // 2026-12-16: PDF 6144→10k, LogPDF
                                                       // 6144→16384. 2026-11-21: PDF 25k→6144,
                                                       // LogPDF 50k→6144. 2026-10-14: CDF
                                                       // NEVER→4096. CDF only sustains ≥750k and
                                                       // not in every run — not a usable threshold
    /* BETA(7)               */ {6144, 6144, 4096},  // 2026-12-16: PDF 4096→6144, LogPDF 4096→6144.
                                                     // 2026-11-21: LogPDF 25k→4096. 2026-10-14: PDF
                                                     // NEVER→4096, LogPDF NEVER→25k. PDF/LogPDF:
                                                     // parallel loses on AVX too — NEVER on all
                                                     // four measured tiers now
    /* CHI_SQUARED(8)        */ {10000, 16384, 4096},  // 2026-12-16: PDF 4096→10k, LogPDF
                                                       // 6144→16384. 2026-11-21: PDF 25k→4096,
                                                       // LogPDF 25k→6144. 2026-10-14: PDF 8192→25k.
    /* LOG_NORMAL(9)         */ {10240, 12288, 6144},  // 2026-12-16: PDF 6144→10240, LogPDF
                                                       // 8192→12288, CDF 4096→6144. 2026-11-21: PDF
                                                       // 25k→6144, LogPDF 25k→8192. 2026-10-14: CDF
                                                       // 256→4096. CDF {256,64,128}: conservative
                                                       // 256
    /* PARETO(10)            */ {10240, 20480, 6144},  // 2026-12-16: PDF 6144→10240, LogPDF
                                                       // 8192→20480, CDF 4096→6144. 2026-11-21: PDF
                                                       // 25k→6144, LogPDF 50k→8192. 2026-10-14: CDF
                                                       // 50k→4096.
    /* WEIBULL(11)           */ {6144, 7168, 6144},  // 2026-12-16: PDF 4096→6144, LogPDF 4096→7168,
                                                     // CDF 4096→6144. 2026-11-21: LogPDF 25k→4096.
                                                     // 2026-10-14: PDF 25k→4096, CDF 25k→4096.
    /* RAYLEIGH(12)          */ {8192, 16384, 8192},   // 2026-12-16: LogPDF 8192→16384. 2026-11-21:
                                                       // LogPDF 25k→8192; CDF 8192 kept (A/B:
                                                       // PARALLEL level with VECTORIZED at 4096).
                                                       // 2026-10-14: PDF 25k→8192, CDF 50k→8192.
    /* VON_MISES(13)         */ {10000, 16384, 4096},  // 2026-12-16: PDF 4096→10k, LogPDF
                                                       // 8192→16384. 2026-11-21: PDF 8192→4096,
                                                       // LogPDF 25k→8192. 2026-10-14: PDF 25k→8192,
                                                       // CDF NEVER→4096, LogPDF 50k→25k. The CDF
                                                       // read NEVER while the batch CDF was
                                                       // memory-bound (#111); the quadrature CDF
                                                       // (96b157f) is compute-bound.
    /* BINOMIAL(14)          */ {4096, 4096, 4096},    // 2026-10-14: PDF NEVER→4096, LogPDF
                                                       // NEVER→4096, CDF NEVER→4096. CDF: measured
                                                       // NEVER (June's held 128 came from kAvx512)
    /* NEGATIVE_BINOMIAL(15) */ {4096, 4096, 4096},    // 2026-10-14: PDF NEVER→4096, LogPDF
                                                       // NEVER→4096, CDF NEVER→4096. CDF: measured
                                                       // NEVER (was held 256)
    /* GEOMETRIC(16)         */ {4096, 4096, 4096},    // 2026-10-14: PDF NEVER→4096, LogPDF
                                                       // NEVER→4096, CDF NEVER→4096.
    /* LAPLACE(17)           */ {16384, 50000, 7168},  // 2026-12-16: PDF 6144→16384, CDF 4096→7168.
                                                       // 2026-11-21: PDF 25k→6144. 2026-10-14: CDF
                                                       // 10k→4096.
    /* CAUCHY(18)            */ {50000, 20480, 6144},  // 2026-12-16: LogPDF 8192→20480. 2026-11-21:
                                                       // LogPDF 50k→8192.
    // v2.4.0 rows measured in the same capped-build runs:
    /* LOGISTIC(19)          */ {7168, 10000, 16384},  // 2026-12-16: PDF 4096→7168, LogPDF
                                                       // 4096→10k, CDF 6144→16384. 2026-11-21: CDF
                                                       // 25k→6144. 2026-10-14: PDF 25k→4096, LogPDF
                                                       // 50k→4096.
    /* GUMBEL(20)            */ {10240, 16384, 12288},  // 2026-12-16: PDF 8192→10240, LogPDF
                                                        // 6144→16384, CDF 6144→12288. 2026-11-21:
                                                        // LogPDF 25k→6144, CDF 25k→6144.
                                                        // 2026-10-14: PDF 25k→8192.
    /* BERNOULLI(21)         */ {4096, 7168, 12288},    // 2026-12-16: LogPDF 4096→7168, CDF
                                                        // 4096→12288. 2026-10-14: PDF NEVER→4096,
                                                        // LogPDF NEVER→4096, CDF NEVER→4096. ←
                                                        // BINOMIAL(14) (pure pass-through:
                                                        // documentation mirror, measured NEVER)
    /* ERLANG(22)            */ {10000, 16384, 4096},   // 2026-12-16: PDF 6144→10k, LogPDF
                                                       // 6144→16384. 2026-11-21: LogPDF 25k→6144. ←
                                                       // GAMMA(5) (pure pass-through: documentation
                                                       // mirror)
    /* FISHER_F(23)          */ {4096, 4096, 4096},  // 2026-10-14: LogPDF 6144→4096. own kernels;
                                                     // measured (June's ← BETA {128,128,256}
                                                     // inference was wrong-direction)
    /* INVERSE_GAMMA(24)     */ {500000, 500000, 4096},  // 2026-12-16: PDF 200k→500k, LogPDF
                                                         // 25k→500k, CDF 2048→4096. 2026-11-21:
                                                         // PDF, LogPDF kept (A/B, note above).
                                                         // 2026-10-14: PDF 6144→200k. pdf/log_pdf ←
                                                         // GAMMA(5) (pass-through mirror); cdf is a
                                                         // live row, measured
    /* HALF_NORMAL(25)       */ {25000, 50000, 16384},   // 2026-12-16: CDF 4096→16384. 2026-11-21:
                                                         // LogPDF 100k→50k. 2026-10-14: CDF
    // 10k→4096. CDF 10000: parallel WINS on AVX
    // (slow vector_erf) — the kNeon NEVER
    // economics inverts here, see kNeon note
    /* TRUNCATED_NORMAL(26)  */ {12288, 16384, 4096},  // 2026-12-16: PDF 6144→12288, LogPDF
                                                       // 50k→16384. 2026-11-21: PDF 25k→6144.
}};

// --- AVX2+FMA (Intel Kaby Lake i7-7820HQ, 256-bit, 4P/8T, macOS/GCD) ---
// Three --large Release-mode bundles on feat/v2-architecture (sha-1b564ec):
//   data/profiles/dispatcher/2026-06-29T22-32-28Z_darwin-x86_64_feat-v2-architecture_sha-1b564ec
//   data/profiles/dispatcher/2026-06-29T23-28-13Z_darwin-x86_64_feat-v2-architecture_sha-1b564ec
//   data/profiles/dispatcher/2026-06-30T00-24-23Z_darwin-x86_64_feat-v2-architecture_sha-1b564ec
//
// Full recalibration from sha-1b564ec --large bundles (covers all 19 distributions).
// Method: see scripts/PROFILING_METHOD.md (canonical; V→P = min(P,WS) < VECT;
// NEVER when best@max = VECTORIZED or SCALAR).
//
// Warm-pool notes:
//   - Gamma PDF: {1024,64,256}; non-monotonic; algorithm → 256 (lower pair
//     b/a=4≤10); 256 is implausibly low vs kNeon=25k and kAvx512=10k;
//     override → 25000 (prior value; pending targeted standard-grid re-run).
//   - Weibull LogPDF: {10k,64,8k}; R2=64 warm-pool; upper pair {8k,10k} agree
//     → 10000.  Bimodal: 156×.  Encoded with documentation.
//   - Discrete CDF, LogNormal CDF: large drops ({1k,128,256}→1024;
//     {64,64,128}→128) appear real — consistent across all 3 runs;
//     code changes in sha-1b564ec improved these paths.
//
// Key changes vs prior kAvx2 (sha-fb8e8b6/sha-1b564ec partial encoding):
//   - Uniform CDF:          64 → 128     ({64,128,64} → max=128)
//   - Gaussian CDF:      25000 → 8192    ({8192,6144,8192} → max=8192)
//   - Exponential PDF:   50000 → 25000   ({25k,25k,10k} → max=25k)
//   - Exponential CDF:   50000 → 25000   ({25k,25k,25k} → 25k)
//   - Discrete PDF:      75000 → 50000   ({50k,50k,25k} → max=50k)
//   - Discrete LogPDF:  100000 → 50000   ({50k,50k,50k} → 50k)
//   - Discrete CDF:      25000 → 1024    ({1024,128,256} → max=1024)
//   - Poisson CDF:         128 → 256     ({256,64,64} → max=256)
//   - Gamma PDF:         25000 → 25000   (manual override; see note above)
//   - Gamma LogPDF:         64 → 512     ({512,64,128} → max=512)
//   - StudentT PDF:      50000 → 25000   ({4096,25k,10k} → max=25k)
//   - Beta PDF:            512 → 256     ({256,128,256} → max=256)
//   - Beta LogPDF:         512 → 256     ({1024,64,256}; lower pair → 256)
//   - ChiSquared PDF:    50000 → 2048    ({256,2048,256} → max=2048)
//   - ChiSquared LogPDF:    64 → 128     ({128,64,128} → max=128)
//   - LogNormal CDF:     10000 → 128     ({64,64,128} → max=128)
//   - Pareto PDF:        50000 → 25000   ({25k,25k,25k} → 25k)
//   - Pareto LogPDF:     50000 → 25000   ({10k,10k,25k} → max=25k; prior bimodal override
//   superseded)
//   - Pareto CDF:       150000 → 75000   ({75k,50k,25k} → max=75k)
//   - Weibull PDF:       75000 → 50000   ({50k,50k,25k} → max=50k)
//   - Weibull LogPDF:    50000 → 10000   ({10k,64,8k}; bimodal 156×; upper pair→10k)
//   - Weibull CDF:       75000 → 50000   ({50k,25k,25k} → max=50k)
//   - Rayleigh PDF:      50000 → 25000   ({25k,25k,10k} → max=25k)
//   - Rayleigh CDF:      75000 → 25000   ({25k,25k,25k} → 25k)
//   - VonMises LogPDF:  500000 → 400000  ({400k,250k,250k} → max=400k)
//   - VonMises CDF:        128 → 256     ({64,64,256} → max=256)
// 2026-10-14: rows re-derived at the v2.5.0 head from the R8 bundle
// 2026-10-13T13-11-55Z_darwin-x86_64_dev-v2.4.2_sha-d1adc95
// by scripts/derive_threshold_rows.py (PLAN.md R8, the 2026-10-14 rules; fork value 4096).
// A row marked "2026-10-14:" names its old and new values; the prose after the marker
// predates the re-derivation and describes the older measurement.
// 2026-12-16: rows re-derived at the v3.0.0 step 7 head from the spaced bundle (gap 2000 us)
// 2026-12-19T19-01-46Z_darwin-x86_64_dev-v3.0.0-corvus-adoption_sha-7a37440
// by scripts/derive_threshold_rows.py (PLAN.md step 7: margin 1.25, no rule 2 or decision sets;
// fork value 4096). A row marked "2026-12-16:" names its old and new values; the prose after the
// marker predates the re-derivation and describes the older measurement.
constexpr ArchTable kAvx2 = {{
    /* UNIFORM(0)            */ {
        250000, NEVER,
        25000},  // 2026-12-16: LogPDF 200k→NEVER. 2026-10-14: PDF NEVER→2000k, LogPDF NEVER→200k,
                 // PDF 2000k→250k, CDF NEVER→25k. PDF 250k and the CDF from the K table A/B
                 // (2026-10-15): PARALLEL ahead from 25k (CDF) and 200k-500k (PDF) in every pass.
    /* GAUSSIAN(1)           */ {50000, 100000, 10000},  // 2026-12-16: CDF 4096→10k. 2026-10-14:
                                                         // PDF 130k→50k, CDF 8192→4096, LogPDF
                                                         // 20k→100k. PDF: 50k→100k→130k (trough
                                                         // N=50k-75k 341M→240M; parallel first
                                                         // exceeds VECTORIZED at N=130k 368M; sweep
                                                         // 2 confirmed; see issue #50). LogPDF 100k
                                                         // from the K table A/B (2026-10-15):
                                                         // VECTORIZED 2x ahead at 25k-50k; at 100k
                                                         // K's WORK_STEALING is 2.2x ahead,
                                                         // PARALLEL about even.
    /* EXPONENTIAL(2)        */ {50000, 150000, 12288},  // 2026-12-16: LogPDF 25k→150k, CDF
                                                         // 25k→12288. 2026-10-14: PDF 120k→50k, CDF
                                                         // 100k→25k. The 120k/100k overrides (issue
                                                         // #50's 2026-06 troughs) predate the speed
                                                         // work; the K table A/B (2026-10-15)
                                                         // has PARALLEL ahead from 50k (PDF) and
                                                         // 25k (CDF), behind at 8192-10k (CDF).
                                                         // LogPDF: 64→25k (floor artefact;
                                                         // trough N=5k 117M; clean entry
                                                         // from N=25k-30k).
    /* DISCRETE(3)           */ {50000, 50000, 75000},   // 2026-12-16: CDF 25k→75k. 2026-10-14: CDF
                                                         // 1024→50k, CDF 50k→25k.
    /* POISSON(4)            */ {4096, 12288, 4096},  // 2026-12-16: LogPDF 4096→12288. 2026-10-14:
                                                      // PDF 128→4096, LogPDF 128→4096, CDF
                                                      // 256→4096.
    // GAMMA/BETA/LOG_NORMAL PDF/LogPDF (and GAMMA/BETA/LOG_NORMAL CDF) re-measured
    // 2026-09-03 post parallelForSlices repair (Kaby Lake native, 3 quiet runs,
    // sustained V→P crossovers): the June rows measured secretly-serial paths.
    /* GAMMA(5)              */ {25000, 25000, 4096},  // re-measured post-repair
    /* STUDENT_T(6)          */ {25000, 25000, 4096},  // 2026-10-14: CDF 64→4096.
    /* BETA(7)               */ {12288, 16384, 4096},  // 2026-12-16: PDF 4096→12288, LogPDF
                                                       // 8192→16384. 2026-10-14: PDF NEVER→4096,
                                                       // LogPDF NEVER→8192. PDF/LogPDF: parallel
                                                       // loses
    // post-repair (0.65–0.73× at 2M; memory-bound,
    // matches kAvx512)
    /* CHI_SQUARED(8)        */ {25000, 25000, 4096},   // 2026-10-14: PDF 2048→25k, LogPDF 128→25k,
                                                        // CDF 64→4096.
    /* LOG_NORMAL(9)         */ {25000, 50000, 10000},  // 2026-12-16: CDF 4096→10k. 2026-10-14: PDF
                                                        // 50k→25k. re-measured post-repair
    /* PARETO(10)            */ {25000, 50000, 10000},  // 2026-12-16: LogPDF 25k→50k, CDF 4096→10k.
                                                        // 2026-10-14: CDF 75k→4096.
    /* WEIBULL(11)           */ {16384, 20480, 10000},  // 2026-12-16: PDF 8192→16384, LogPDF
                                                        // 10k→20480, CDF 4096→10k. 2026-10-14: PDF
                                                        // 50k→8192, CDF 50k→4096. LogPDF: bimodal
                                                        // {10k,64,8k}→10k
    /* RAYLEIGH(12)          */ {25000, 25000, 12288},  // 2026-12-16: CDF 25k→12288. 2026-10-14:
                                                        // LogPDF 64→25k.
    /* VON_MISES(13)         */ {25000, 25000, 4096},  // 2026-10-14: PDF 200k→25k, LogPDF 400k→25k,
                                                       // CDF NEVER→4096. The CDF read NEVER while
                                                       // the batch CDF was memory-bound (#111); the
                                                       // quadrature CDF (96b157f) is compute-bound.
    /* BINOMIAL(14)          */ {4096, 4096, 4096},    // 2026-10-14: PDF NEVER→4096, LogPDF
                                                       // NEVER→4096, CDF NEVER→4096.
    /* NEGATIVE_BINOMIAL(15) */ {4096, 4096, 4096},    // 2026-10-14: PDF NEVER→4096, LogPDF
                                                       // NEVER→4096, CDF NEVER→4096.
    /* GEOMETRIC(16)         */ {4096, 4096, 4096},    // 2026-10-14: PDF NEVER→4096, LogPDF
                                                       // NEVER→4096, CDF NEVER→4096.
    /* LAPLACE(17)           */ {25000, 75000, 16384},  // 2026-12-16: LogPDF 25k→75k, CDF
                                                        // 8192→16384. 2026-10-14: PDF 64→25k, CDF
                                                        // 256→8192. LogPDF: 64→25k (floor artefact;
                                                        // trough N=5k 107M; clean entry from N=25k;
                                                        // see issue #50)
    /* CAUCHY(18)            */ {75000, 75000, 8192},   // CDF: STALE 128 (pre-#48 incomplete-beta
                                                        // delegation) → 8192, re-measured on the
                                                        // Kaby Lake leg ({8192,4096,6144}
                                                        // sustained → max, post-#48 std::atan
                                                        // path) — closes #109 here
    // v2.4.0 rows calibrated 2026-09-03 (Kaby Lake native, 3 quiet runs,
    // sustained V→P crossovers — not the validator's first-crossing heuristic).
    /* LOGISTIC(19)          */ {16384, 25000, 50000},   // 2026-12-16: PDF 4096→16384. 2026-10-14:
                                                         // PDF 100k→4096, LogPDF 100k→25k.
    /* GUMBEL(20)            */ {25000, 50000, 25000},   // 2026-10-14: CDF 100k→25k, PDF 50k→25k.
    /* BERNOULLI(21)         */ {4096, 8192, 20480},     // 2026-12-16: LogPDF 4096→8192, CDF
                                                         // 4096→20480. 2026-10-14: PDF NEVER→4096,
                                                         // LogPDF NEVER→4096, CDF NEVER→4096. ←
                                                         // BINOMIAL(14) (pure pass-through:
                                                         // documentation mirror, measured NEVER)
    /* ERLANG(22)            */ {25000, 25000, 4096},    // ← GAMMA(5) (pure pass-through:
                                                         // documentation mirror)
    /* FISHER_F(23)          */ {4096, 4096, 4096},      // 2026-10-14: PDF 1024→4096, CDF 512→4096,
                                                         // LogPDF 6144→4096. own kernels; measured
                                                         // post-repair
    /* INVERSE_GAMMA(24)     */ {400000, 400000, 4096},  // 2026-12-16: PDF 25k→400k, LogPDF
                                                         // 25k→400k, CDF 2048→4096. pdf/log_pdf ←
                                                         // GAMMA(5) (pass-through mirror); cdf is a
                                                         // live row, measured
    /* HALF_NORMAL(25)       */ {50000, 75000, 16384},   // 2026-12-16: CDF 4096→16384. 2026-10-14:
                                                         // CDF 50k→4096, PDF 75k→50k.
    /* TRUNCATED_NORMAL(26)  */ {25000, 50000, 4096},    // 2026-12-16: PDF 50k→25k.
}};

// --- AVX-512 (AMD Ryzen 7 7445HS Zen 4, 512-bit, 6P/12T, Windows/MSVC) ---
// Extended 3-run bundles (--large, 64–2M grid, sha-1b564ec):
//   data/profiles/dispatcher/2026-06-29T23-00-05Z_windows-x86_64_feat-v2-architecture_sha-1b564ec
//   data/profiles/dispatcher/2026-06-29T23-23-37Z_windows-x86_64_feat-v2-architecture_sha-1b564ec
//   data/profiles/dispatcher/2026-06-29T23-47-18Z_windows-x86_64_feat-v2-architecture_sha-1b564ec
//
// Three sequential --large Release-mode bundles on feat/v2-architecture (1b564ec).
// Method: see scripts/PROFILING_METHOD.md (canonical; min(P,WS) < VECT definition).
// Supersedes all six sha-94d522a bundles; covers Geometric, Laplace, Cauchy (new
// distributions) and resolves all prior ceiling advisories via --large grid.
//
// Bimodal overrides (per PROFILING_METHOD.md §Bimodal — use conservative threshold):
//   - Uniform PDF:     {256,1024,50000}; 195×; R1/R2 warm-pool within run; hold 50000.
//   - Gaussian LogPDF: {400k,64,64}; 6250×; R2/R3 warm-pool; override 400000 (R1 cold).
//   - Poisson LogPDF:  {64,25k,25k}; 390×; upper pair agrees → 25000 (algorithm applied;
//     unchanged from prior table).
//   - Geometric CDF:   {64,8192,256}; 128×; algorithm=256 (lower pair b/a=4≤10);
//     accepted — delegation wrapper over NegBinomial(r=1); new measurement vs prior NEVER.
//
// Ceiling advisories (--large 2M ceiling):
//   - StudentT PDF/LogPDF: 2M in all 3 runs; crossover ≤2M; encoded 2000000.
//   - Cauchy PDF: {2M,750k,300k}; hi/lo=6.67× → 2000000 (delegates StudentT(ν=1)).
//   - Pareto CDF: {2M,NEVER,2M}; 2-finite hi/lo=1 → 2000000.
//   - Weibull CDF: {750k,2M,1.5M} → 2000000.
//
// Key changes vs prior kAvx512 (sha-94d522a):
//   - Exponential LogPDF: NEVER    → 400000   (prior bimodal override superseded;
//     all 3 large runs: BEST=WS/PAR at {250k,400k,250k}; real crossover confirmed)
//   - StudentT PDF:       NEVER    → 2000000  (crossover emerges at 2M in large runs)
//   - StudentT LogPDF:    NEVER    → 2000000  ({2M,2M,1.5M} → max)
//   - StudentT CDF:         256    → NEVER    (BEST=VECTORIZED in 2/3 large runs)
//   - Pareto CDF:         NEVER    → 2000000  (crossover at 2M in 2/3 large runs)
//   - Pareto LogPDF:    1000000    → 1500000  ({1M,1.5M,1.5M} → max)
//   - Weibull CDF:      1500000    → 2000000  ({750k,2M,1.5M} → max)
//   - Uniform PDF:        50000    → 50000    (bimodal override; see note above)
//   - Uniform CDF:          256    → 128      ({64,128,1024} → 128)
//   - Gaussian LogPDF: 1000000     → 400000   (bimodal override; see note above)
//   - Gaussian CDF:       50000    → 25000    ({25k,256,25k}; upper pair → 25000)
//   - Exponential PDF:   500000    → 250000   ({100k,250k,200k} → max)
//   - Exponential CDF:   300000    → 250000   ({250k,200k,250k} → max)
//   - Discrete PDF:      200000    → 150000   (algorithm gave 512; held — profiling-order
//     warm-pool artifact: PDF phase runs before LogPDF phase within each bundle;
//     LogPDF in same runs reads {150k,75k,100k}; aligning PDF with LogPDF)
//   - Discrete LogPDF:   200000    → 150000   ({150k,75k,100k} → max)
//   - Discrete CDF:       75000    → NEVER    ({128,2048,75k} mutually incoherent)
//   - Poisson PDF:          8192   → 512      ({64,64,512}; prior bimodal superseded)
//   - Poisson CDF:          2048   → 256      ({128,128,256}; prior bimodal superseded)
//   - Gamma PDF:          150000   → 10000    ({1024,10k,1024} → max)
//   - Gamma LogPDF:       150000   → 256      ({64,64,256} → max)
//   - ChiSquared PDF:     150000   → 1024     ({512,1024,512} → max)
//   - ChiSquared LogPDF:  150000   → 2048     ({2048,512,256} → max)
//   - LogNormal CDF:       50000   → 2048     ({128,2048,2048}; upper pair → 2048)
//   - Beta PDF:              256   → 2048     ({2048,512,256} → max)
//   - Beta LogPDF:           128   → 512      ({6144,512,64}; lower pair b/a=8 → 512)
//   - Beta CDF:             6144   → 8192     ({8192,2048,6144} → max)
//   - VonMises PDF:        50000   → 25000    ({25k,10k,25k} → max)
//   - VonMises LogPDF:    100000   → 75000    ({25k,75k,75k} → max)
//   - VonMises CDF:           64   → 128      ({128,64,64} → max)
//   - NegBinomial CDF:      2048   → 512      ({64,6144,512}; lower pair b/a=8 → 512)
//   - Geometric PDF/LogPDF: NEVER  → NEVER    (BEST=VECTORIZED all 3 runs)
//   - Geometric CDF:        NEVER  → 512      (new; 6-run set with NegBinomial CDF:
//     combined {64,6144,512,64,8192,256}; R2 cold-pool cluster {6144,8192} vs R1/R3
//     warm cluster {64,64,256,512}; max of warm cluster = 512 = NegBinomial alg result)
//   - Laplace PDF:          NEVER  → 64       (new; {64,64,64}; warm-pool floor confirmed)
//   - Laplace LogPDF:       NEVER  → 64       (new; same)
//   - Laplace CDF:          NEVER  → 1024     (new; {128,1024,2048}; lower pair → 1024)
//   - Cauchy PDF:           NEVER  → 2000000  (new; {2M,750k,300k} → max)
//   - Cauchy LogPDF:        NEVER  → 750000   (new; {250k,750k,400k} → max)
//   - Cauchy CDF:           NEVER  → NEVER    (new; 6-run set with StudentT CDF:
//     combined {64,NEVER,NEVER,NEVER,64,256}; 50/50 finite/NEVER split with
//     anti-correlated pool state — conservative = NEVER)
//
// AMD Precision Boost 2 / TDP interaction with multi-distribution sweeps:
//   The Zen4 Ryzen 7 7445HS boosts to ~4.5-5.0 GHz for short workloads and steps
//   down to a TDP-limited sustained frequency (~3.0-3.5 GHz) once package power
//   (PPT) budget is exhausted under sustained 100% CPU load. This is a power
//   constraint, not thermal: CPU temperature during benchmark runs was measured at
//   ≤50°C (far below the ~90°C throttle threshold), but CPU utilisation pinned to
//   100% repeatedly, exhausting the PPT budget. PB2 frequency reduction is abrupt
//   and non-deterministic in timing, so whichever distribution happens to be
//   measured when PB2 steps down receives anomalously low throughput.
//   This was investigated for Gaussian PDF/LogPDF (observed cliff at N=90k in a
//   loaded run) and Exponential PDF (shallow valley at N=40-50k).
//   Targeted sweeps on an idle machine (overnight sleep, single open session) show:
//     Gaussian PDF    N=90k: 658M/s  (loaded run: 186M/s)  — no cliff
//     Gaussian LogPDF N=90k: 1.7G/s  (loaded run: 212M/s)  — no cliff
//     Exponential PDF N=90k: 539M/s  — no sustained valley
//   Random per-run dips at different N values (75k, 95k, 110k etc.) within a
//   single sweep confirm non-deterministic PB2 step-down, not dispatch effects.
//   Conclusion: Gaussian PDF/LogPDF thresholds (1M/400k) and Exponential PDF
//   threshold (250k) are correct; no changes required. Confirmed 2026-07-04.
//   Mitigation for future sweeps: use targeted single-distribution --sizes runs
//   rather than full-suite runs to keep sustained CPU load below PPT threshold.
// 2026-10-14: rows re-derived at the v2.5.0 head from the R8 bundle
// 2026-10-14T02-41-05Z_windows-x86_64_dev-v2.4.2_sha-df78931
// by scripts/derive_threshold_rows.py (PLAN.md R8, the 2026-10-14 rules; fork value 8192).
// A row marked "2026-10-14:" names its old and new values; the prose after the marker
// predates the re-derivation and describes the older measurement.
// 2026-12-16: rows re-derived at the v3.0.0 step 7 head from the spaced bundle (gap 2000 us)
// 2026-12-20T11-42-15Z_windows-x86_64_dev-v3.0.0-corvus-adoption_sha-377477cd
// by scripts/derive_threshold_rows.py (PLAN.md step 7: margin 1.25, no rule 2 or decision sets;
// fork value 8192). A row marked "2026-12-16:" names its old and new values; the prose after the
// marker predates the re-derivation and describes the older measurement.
constexpr ArchTable kAvx512 = {{
    /* UNIFORM(0)            */ {
        500000, NEVER, 100000},  // 2026-12-16: PDF 300k→500k, LogPDF 300k→NEVER. 2026-10-14: PDF
                                 // NEVER→300k, LogPDF NEVER→300k, CDF NEVER→100k. PDF/LogPDF: NEVER
                                 // (trivial SIMD path; parallel never recovers to SIMD throughput
                                 // in 1k-100k sweep; see issue #50). CDF: 128→50k→NEVER (50k still
                                 // too early: 960M at N=45k drops to 463M at N=50k and does not
                                 // recover within measured range)
    /* GAUSSIAN(1)           */ {50000, 250000, 12288},  // 2026-12-16: LogPDF 150k→250k, CDF
                                                         // 8192→12288. 2026-10-14: CDF 25k→8192,
                                                         // PDF 1000k→50k, LogPDF 400k→150k. LogPDF
                                                         // bimodal override; CDF: 50k→25k.
                                                         // PDF/LogPDF thresholds confirmed correct
                                                         // via cold-machine targeted sweep
                                                         // (2026-07-04): N=90k cliff in loaded runs
                                                         // is AMD Precision Boost expiry, not
                                                         // dispatch — see section header note
                                                         // above.
    /* EXPONENTIAL(2)        */ {50000, 100000, 25000},  // 2026-10-14: CDF 250k→25k, PDF 250k→50k,
                                                         // LogPDF 400k→100k. LogPDF: NEVER→400k;
                                                         // PDF/CDF reduced. PDF threshold confirmed
                                                         // correct via cold-machine sweep
                                                         // (2026-07-04): shallow N=40-50k valley
                                                         // in loaded runs is Precision Boost
                                                         // expiry — see above.
    /* DISCRETE(3)           */ {150000, 250000, 300000},  // 2026-12-16: LogPDF 150k→250k, CDF
                                                           // 200k→300k. 2026-10-14: CDF NEVER→200k.
                                                           // PDF: held 150000 (512 was
                                                           // profiling-order warm-pool; aligns with
                                                           // LogPDF same runs); CDF: 75k→NEVER
    /* POISSON(4)            */ {8192, 8192, 8192},  // 2026-10-14: PDF 512→8192, LogPDF 25k→8192,
                                                     // CDF 256→8192. PDF: 8192→512; CDF: 2048→256
    // GAMMA/BETA/LOG_NORMAL PDF/LogPDF (and LOG_NORMAL CDF) re-measured
    // 2026-09-03 after the parallelForSlices repair: their sliced PARALLEL
    // paths had never actually forked (the chunk-count/element-threshold
    // unit mismatch), so the previous rows were calibrated against a
    // secretly-serial parallel strategy. Values are sustained V→P
    // crossovers on this machine. Beta PDF/LogPDF go NEVER deliberately:
    // with the fork repaired, parallel LOSES to the memory-bound SIMD
    // kernel at every measured size (0.80–0.87× at 2M) — the old 2048/512
    // rows would now dispatch batches to a strictly slower strategy.
    /* GAMMA(5)              */ {25000, 50000, 8192},  // 2026-12-16: LogPDF 25k→50k, CDF 6144→8192.
                                                       // 2026-10-14: LogPDF 75k→25k. re-measured
                                                       // post-repair
    /* STUDENT_T(6)          */ {25000, 25000, 8192},  // 2026-10-14: CDF NEVER→8192, PDF 2000k→25k,
                                                       // LogPDF 2000k→25k. PDF/LogPDF: NEVER→2M;
                                                       // CDF: 256→NEVER
    /* BETA(7)               */ {16384, 32768, 8192},  // 2026-12-16: PDF 8192→16384, LogPDF
                                                       // 8192→32768. 2026-10-14: PDF 25k→8192,
                                                       // LogPDF 25k→8192, PDF NEVER→25k, LogPDF
                                                       // NEVER→25k. PDF/LogPDF: parallel loses
                                                       // post-repair
    /* CHI_SQUARED(8)        */ {25000, 50000, 8192},  // 2026-12-16: LogPDF 25k→50k. 2026-10-14:
                                                       // PDF 1024→25k, LogPDF 2048→25k, CDF
                                                       // 128→8192. PDF: 150k→1024; LogPDF:
                                                       // 150k→2048
    /* LOG_NORMAL(9)         */ {25000, 50000, 16384},  // 2026-12-16: CDF 6144→16384. 2026-10-14:
                                                        // PDF 150k→25k, LogPDF 100k→50k.
                                                        // re-measured post-repair
    /* PARETO(10)            */ {50000, 50000, 12288},  // 2026-12-16: PDF 25k→50k, CDF 8192→12288.
                                                        // 2026-10-14: CDF 25k→8192, CDF 2000k→25k,
                                                        // PDF 2000k→25k, LogPDF 1500k→50k. LogPDF:
                                                        // 1M→1.5M; CDF: NEVER→2M
    /* WEIBULL(11)           */ {16384, 25000, 16384},  // 2026-12-16: PDF 8192→16384, CDF
                                                        // 8192→16384. 2026-10-14: PDF 150k→8192,
                                                        // LogPDF 150k→25k, CDF 2000k→8192.
                                                        // CDF: 1.5M→2M
    /* RAYLEIGH(12)          */ {25000, 50000, 25000},  // 2026-12-16: LogPDF 25k→50k. 2026-10-14:
                                                        // CDF 300k→25k, PDF 150k→25k, LogPDF
                                                        // 150k→25k. unchanged
    /* VON_MISES(13)         */ {25000, 25000, 8192},   // 2026-10-14: LogPDF 75k→25k, CDF 25k→8192.
                                                        // PDF: 50k→25k; LogPDF: 100k→75k. CDF
                                                        // measured on Zen 4 at d1adc95, after the
                                                        // quadrature CDF (96b157f) closed #111.
    /* BINOMIAL(14)          */ {8192, 8192, 8192},     // 2026-10-14: PDF NEVER→8192, CDF 128→8192,
                                                        // LogPDF NEVER→8192. unchanged
    /* NEGATIVE_BINOMIAL(15) */ {8192, 8192, 8192},     // 2026-10-14: CDF 512→8192, PDF NEVER→8192,
                                                        // LogPDF NEVER→8192. CDF: 2048→512
    /* GEOMETRIC(16)         */ {8192, 8192, 8192},     // 2026-10-14: PDF NEVER→8192, LogPDF
                                                        // NEVER→8192, CDF 512→8192. new: PDF/LogPDF
    // NEVER; CDF 512 (6-run set with NegBinomial;
    // max of lower cluster)
    /* LAPLACE(17)           */ {35000, 100000, 25000},  // 2026-12-16: LogPDF 50k→100k, CDF
                                                         // 20k→25k. PDF: 64→25k→35k (mild N=25k dip
                                                         // 233M→184M; recovers by N=30k; 35k clears
                                                         // it). LogPDF: 64→25k→50k (severe N=25k
                                                         // dip 433M→170M; only amortises at
                                                         // N=45-50k; see issue #50). CDF: 1024→20k
                                                         // (minor; threshold fires at N=20k but
                                                         // overhead amortises by N=30k)
    /* CAUCHY(18)            */ {25000, 75000, 25000},  // 2026-12-16: CDF 8192→25k. 2026-10-14: CDF
                                                        // 25k→8192, CDF NEVER→25k, PDF 2000k→25k,
                                                        // LogPDF 750k→75k. new: PDF 2M; LogPDF
                                                        // 750k; CDF NEVER // STALE CDF column:
                                                        // measured against the pre-#48
    // StudentT delegation (incomplete beta); #48
    // made it one std::atan per element.
    // Re-profile
    // (#109). (6-run set with StudentT CDF;
    // 50/50 split → conservative)
    // v2.4.0 scaffolding (#54–#57): PROVISIONAL — NEVER until profiled;
    // delegation wrappers copy their delegate's row on this arch.
    // v2.4.0 new-kernel rows: sustained V→P crossovers measured on this
    // machine 2026-09-03 (strategy_profile --large, two runs, larger value
    // kept where they differed; "sustained" = parallel beats VECTORIZED at
    // that size and every larger one, not the first noise tie).
    /* LOGISTIC(19)          */ {25000, 25000, 50000},  // 2026-10-14: PDF 75k→25k, LogPDF 50k→25k,
                                                        // LogPDF 25k→25k.
    /* GUMBEL(20)            */ {25000, 50000, 50000},  // 2026-12-16: CDF 25k→50k. 2026-10-14: CDF
                                                        // 50k→25k, CDF 25k→25k.
    /* BERNOULLI(21)         */ {8192, 8192, 32768},  // 2026-12-16: CDF 8192→32768. 2026-10-14: CDF
                                                      // 128→8192, PDF NEVER→8192, LogPDF
                                                      // NEVER→8192. ← BINOMIAL(14) (pure
                                                      // pass-through:
                                                      //   dispatch runs under BINOMIAL's row)
    /* ERLANG(22)            */ {25000, 32768, 8192},   // 2026-12-16: LogPDF 75k→32768, CDF
                                                        // 6144→8192. ← GAMMA(5) (pure pass-through:
                                                        //   dispatch runs under GAMMA's row)
    /* FISHER_F(23)          */ {8192, 8192, 8192},     // 2026-10-14: CDF 4096→8192. own kernels;
                                                        // measured post-repair
    /* INVERSE_GAMMA(24)     */ {NEVER, 300000, 8192},  // 2026-12-16: PDF 25k→NEVER, LogPDF
                                                        // 200k→300k. 2026-10-14: LogPDF 75k→200k,
                                                        // CDF 2048→8192. pdf/log_pdf ← GAMMA(5)
                                                        // (pass-through
                                                        //   via the log path); cdf own, measured
    /* HALF_NORMAL(25)       */ {50000, 100000, 25000},  // 2026-12-16: CDF 8192→25k. 2026-10-14:
                                                         // PDF 150k→50k, LogPDF 400k→100k, CDF
                                                         // 50k→8192.
    /* TRUNCATED_NORMAL(26)  */ {50000, 50000, 8192},    // 2026-12-16: PDF 25k→50k. 2026-10-14:
                                                       // LogPDF 50k→50k, PDF 75k→25k, CDF 25k→8192,
                                                       // LogPDF 75k→50k.
}};

/**
 * @brief Single shared implementation: look up (dist, op) in one ArchTable.
 *
 * Replaces four structurally identical 35-CCN functions. Only the data
 * (kNeon / kAvx / kAvx2 / kAvx512) differs between architectures.
 */
constexpr std::size_t parallelThresholdFromTable(const ArchTable& table, DistributionType dist,
                                                 OperationType op) noexcept {
    if (op == OperationType::BATCH_FIT)
        return BATCH_FIT_MIN;
    const auto idx = static_cast<std::size_t>(dist);
    if (idx >= table.size())
        return NEVER;
    const ThresholdRow& row = table[idx];
    switch (op) {
        case OperationType::PDF:
            return row.pdf;
        case OperationType::LOG_PDF:
            return row.log_pdf;
        case OperationType::CDF:
            return row.cdf;
        default:
            return NEVER;
    }
}

// Per-architecture wrappers — thin delegation to the shared implementation.
constexpr std::size_t neon_parallel_threshold(DistributionType dist, OperationType op) {
    return parallelThresholdFromTable(kNeon, dist, op);
}
constexpr std::size_t avx_parallel_threshold(DistributionType dist, OperationType op) {
    return parallelThresholdFromTable(kAvx, dist, op);
}
constexpr std::size_t avx2_parallel_threshold(DistributionType dist, OperationType op) {
    return parallelThresholdFromTable(kAvx2, dist, op);
}
constexpr std::size_t avx512_parallel_threshold(DistributionType dist, OperationType op) {
    return parallelThresholdFromTable(kAvx512, dist, op);
}

// --- SSE2 fallback: shares AVX thresholds (similar 128-bit SIMD width) ---
constexpr std::size_t sse2_parallel_threshold(DistributionType dist, OperationType op) {
    return avx_parallel_threshold(dist, op);
}

// --- No SIMD: per-compute-complexity parallel thresholds ---
// VECTORIZED is a plain scalar loop; parallel wins when threading overhead is
// small relative to per-element compute cost.  Three tiers (unprofiled —
// principled placeholders based on approximate per-element cost analysis):
//
//   T1 — 2048: iterative/special-function distributions.  Per-element cost
//     ~1000–10000 ns (incomplete beta, lgamma, digamma).  Threading overhead
//     (~500 µs / 8 cores) amortises at ~500 elements; 2048 is conservative.
//     Distributions: Beta, StudentT, ChiSquared, Gamma, Poisson, Binomial,
//     NegBinomial, VonMises (sin pipeline; CDF by fixed-cost quadrature in kappa(1 - cos)).
//
//   T2 — 8192: elementary transcendental distributions.  Per-element cost
//     ~20–50 ns (exp, log, erf).  Amortises at ~80000 elements; 8192 is within
//     the L2 cache range for double-precision two-array operations (L1d boundary
//     is at N ≈ 2048 = 32KB ÷ 16B; L2→L3 boundary is at N ≈ 16384 = 256KB ÷ 16B).
//     8192 is therefore a conservative lower bound, set below the true amortisation
//     point (~80k elements) but in a well-cached regime (L2-resident).
//     Distributions: Gaussian, Exponential, LogNormal, Weibull, Rayleigh, Pareto.
//
//   T3 — 16384: arithmetic/bandwidth-limited distributions.  Per-element cost
//     ~2–5 ns.  The true parallel amortisation point is ~800k+ elements; 16384 is
//     a placeholder only.  Note: 16384 sits at the L2→L3 cache boundary (two-array
//     footprint = 256KB = L2 capacity), which compounds dispatch overhead with a
//     cache-tier transition — the same failure mode seen on kAvx512 Uniform (issue
//     #50).  On SIMD-capable hardware the Uniform and Discrete rows start at 25k or
//     later, or are NEVER, for this reason.  T3 may belong later or at NEVER for
//     no-SIMD builds too; update if strategy_profile on no-SIMD hardware confirms.
//     Distributions: Uniform, Discrete.
//
// GEOMETRIC: T1 (delegates to NegBinomial — lgamma + incomplete beta).
// LAPLACE: T2 (elementary transcendental: fabs + exp).
// CAUCHY: PDF/LogPDF T1 (StudentT delegation); CDF T2 since #48 (closed-form atan).
// The CDF entry below is a stale T1 placeholder — re-profile.
// Re-profile with strategy_profile on an actual no-SIMD build to replace these
// placeholders with measured values.
constexpr ArchTable kNone = {{
    /* UNIFORM(0)            */ {16384, 16384, 16384},  // T3: trivial arithmetic
    /* GAUSSIAN(1)           */ {8192, 8192, 8192},     // T2: exp + erf
    /* EXPONENTIAL(2)        */ {8192, 8192, 8192},     // T2: exp/log
    /* DISCRETE(3)           */ {16384, 16384, 16384},  // T3: table lookup
    /* POISSON(4)            */ {2048, 2048, 2048},     // T1: lgamma
    /* GAMMA(5)              */ {2048, 2048, 2048},     // T1: lgamma + exp
    /* STUDENT_T(6)          */ {2048, 2048, 2048},     // T1: incomplete beta
    /* BETA(7)               */ {2048, 2048, 2048},     // T1: iterative incomplete beta
    /* CHI_SQUARED(8)        */ {2048, 2048, 2048},     // T1: delegates to Gamma
    /* LOG_NORMAL(9)         */ {8192, 8192, 8192},     // T2: log + exp
    /* PARETO(10)            */ {8192, 8192, 8192},     // T2: log + exp pipeline
    /* WEIBULL(11)           */ {8192, 8192, 8192},     // T2: log + exp
    /* RAYLEIGH(12)          */ {8192, 8192, 8192},     // T2: x² + log
    /* VON_MISES(13)         */ {2048, 2048, 2048},     // T1: sin; CDF quadrature in kappa(1 - cos)
    /* BINOMIAL(14)          */ {2048, 2048, 2048},     // T1: lgamma + incomplete beta
    /* NEGATIVE_BINOMIAL(15) */ {2048, 2048, 2048},     // T1: lgamma + digamma/trigamma
    /* GEOMETRIC(16)         */ {2048, 2048, 2048},     // T1: delegates to NegBinomial
    /* LAPLACE(17)           */ {8192, 8192, 8192},     // T2: fabs + exp
    /* CAUCHY(18)            */ {2048, 2048, 2048},     // T1: PDF/LogPDF delegate to StudentT; CDF
                                                        // column stale since #48
    // v2.4.0 scaffolding (#54–#57): tier assignment by per-element cost class.
    /* LOGISTIC(19)          */ {8192, 8192, 8192},  // T2: exp pipeline
    /* GUMBEL(20)            */ {8192, 8192, 8192},  // T2: double-exp pipeline
    /* BERNOULLI(21)         */ {2048, 2048, 2048},  // T1: delegates to Binomial
    /* ERLANG(22)            */ {2048, 2048, 2048},  // T1: delegates to Gamma
    /* FISHER_F(23)          */ {2048, 2048, 2048},  // T1: incomplete beta via Beta
    /* INVERSE_GAMMA(24)     */ {2048, 2048, 2048},  // T1: delegates to Gamma
    /* HALF_NORMAL(25)       */ {8192, 8192, 8192},  // T2: exp + erf
    /* TRUNCATED_NORMAL(26)  */ {8192, 8192, 8192},  // T2: exp + erf (Gaussian pipeline)
}};
constexpr std::size_t none_parallel_threshold(DistributionType dist, OperationType op) {
    return parallelThresholdFromTable(kNone, dist, op);
}

// ============================================================================
// The work floor of a PARALLEL batch (v3.0.0; dev's PLAN.md, "E2 decided").
//
// A batch wakes one helper per kWakeFloorNs of work: count x cost / floor helpers,
// at most one per logical CPU less the caller, and with none the caller runs the
// batch alone as VECTORIZED does (ParallelUtils::parallelForSlices). The floor is
// the price of waking a thread and belongs to the operating system's scheduler;
// the cost per element is the row's on the tier (ISA and core), so it sits here
// beside the crossovers.
//
// kWakeFloorNs: 25 us on every platform. macOS (Kaby Lake and M1) and Linux (Ivy
// Bridge reads 1.080 of the best rule at 10 us against 1.101 at 25; 25 wakes fewer
// helpers on the Linux machines not measured) chose it in E2; Windows moved from
// 10 us to 25 in E4 (dev's PLAN.md, 2026-12-10). A misjudged floor costs time,
// never correctness: 2-11% on a cheap row's worst state on macOS and Linux, but
// on Windows (Zen 4) 10 us costs 40-60% after a long idle gap (LogNormal PDF
// 10,000 after a 20 ms gap reads 1.39-1.61 of VECTORIZED at 10 us, 1.00-1.13 at
// 25; docs/bench-evidence/2026-12-09-zen4-e4-chain/).
//
// Row costs are VECTORIZED ns per element, from each tier's step 7 spaced bundle
// (strategy_profile --gap-us 2000, the regime the floor sizes helpers for): the
// median over the three runs and the sizes 10,000-100,000
// (scripts/derive_row_costs.py). A cost of 0 means no floor (every helper);
// always give a new row a cost.
// ============================================================================

constexpr double kWakeFloorNs = 25000.0;

/**
 * @brief VECTORIZED cost per element, in ns, of one distribution's three batch operations.
 */
struct RowCost {
    double pdf;
    double log_pdf;
    double cdf;
};

/// Indexed as ArchTable is: static_cast<std::size_t>(DistributionType).
using RowCostTable = std::array<RowCost, kDistributionTypeCount>;

// data/profiles/dispatcher/2026-12-19T19-21-10Z_darwin-arm64_dev-v3.0.0-corvus-adoption_sha-7a37440
// (3 runs, sizes 10000-100000, gap 2000 us; scripts/derive_row_costs.py)
constexpr RowCostTable kNeonCost = {{
    /* UNIFORM(0)               */ {0.24, 0.24, 4.33},
    /* GAUSSIAN(1)              */ {1.45, 0.521, 5.54},
    /* EXPONENTIAL(2)           */ {1.6, 0.648, 7.14},
    /* DISCRETE(3)              */ {0.628, 0.629, 1.56},
    /* POISSON(4)               */ {9.17, 5.83, 294},
    /* GAMMA(5)                 */ {3.87, 2.96, 292},
    /* STUDENT_T(6)             */ {4.2, 3.25, 93},
    /* BETA(7)                  */ {10.1, 8.8, 718},
    /* CHI_SQUARED(8)           */ {3.93, 2.96, 272},
    /* LOG_NORMAL(9)            */ {3.92, 2.95, 5.95},
    /* PARETO(10)               */ {3.1, 2.15, 7.13},
    /* WEIBULL(11)              */ {6.27, 5.31, 6.61},
    /* RAYLEIGH(12)             */ {4.94, 3.99, 7.36},
    /* VON_MISES(13)            */ {5.27, 3.81, 133},
    /* BINOMIAL(14)             */ {54.9, 46.3, 750},
    /* NEGATIVE_BINOMIAL(15)    */ {38.4, 18.5, 750},
    /* GEOMETRIC(16)            */ {40.4, 22.1, 20.7},
    /* LAPLACE(17)              */ {2.74, 1.28, 6.99},
    /* CAUCHY(18)               */ {1.29, 4.22, 12.9},
    /* LOGISTIC(19)             */ {5.37, 4.42, 2.66},
    /* GUMBEL(20)               */ {3.56, 2.66, 3.22},
    /* BERNOULLI(21)            */ {20.8, 12.3, 5.02},
    /* ERLANG(22)               */ {3.92, 2.96, 272},
    /* FISHER_F(23)             */ {39.3, 23.1, 1004},
    /* INVERSE_GAMMA(24)        */ {12.2, 9.15, 270},
    /* HALF_NORMAL(25)          */ {1.78, 0.831, 1.87},
    /* TRUNCATED_NORMAL(26)     */ {3.41, 2.33, 17.6},
}};

// data/profiles/dispatcher/2026-12-19T04-26-44Z_linux-x86_64_dev-v3.0.0-corvus-adoption_sha-ee154c8
// (3 runs, sizes 10000-100000, gap 2000 us; scripts/derive_row_costs.py)
constexpr RowCostTable kAvxCost = {{
    /* UNIFORM(0)               */ {0.861, 1.09, 5.61},
    /* GAUSSIAN(1)              */ {4.94, 1.22, 19.6},
    /* EXPONENTIAL(2)           */ {5.43, 1.52, 15.1},
    /* DISCRETE(3)              */ {6.47, 6.3, 4.76},
    /* POISSON(4)               */ {33.7, 20.1, 856},
    /* GAMMA(5)                 */ {13, 9.04, 778},
    /* STUDENT_T(6)             */ {13.1, 8.91, 218},
    /* BETA(7)                  */ {20.8, 15.6, 1787},
    /* CHI_SQUARED(8)           */ {13, 9.14, 755},
    /* LOG_NORMAL(9)            */ {12.4, 8.51, 19},
    /* PARETO(10)               */ {10.7, 6.82, 23.9},
    /* WEIBULL(11)              */ {17.1, 13.3, 23.8},
    /* RAYLEIGH(12)             */ {12.4, 8.59, 15.8},
    /* VON_MISES(13)            */ {12.6, 7.6, 375},
    /* BINOMIAL(14)             */ {153, 136, 2149},
    /* NEGATIVE_BINOMIAL(15)    */ {66.4, 57.3, 2077},
    /* GEOMETRIC(16)            */ {53.5, 41, 32},
    /* LAPLACE(17)              */ {8.1, 3.07, 14.9},
    /* CAUCHY(18)               */ {3.8, 11.2, 22},
    /* LOGISTIC(19)             */ {17.4, 13.4, 10.2},
    /* GUMBEL(20)               */ {11.8, 7.86, 10.8},
    /* BERNOULLI(21)            */ {28.7, 17.2, 9.21},
    /* ERLANG(22)               */ {13, 9.07, 754},
    /* FISHER_F(23)             */ {60.5, 47.3, 2834},
    /* INVERSE_GAMMA(24)        */ {65.2, 56, 754},
    /* HALF_NORMAL(25)          */ {5.86, 1.95, 9.12},
    /* TRUNCATED_NORMAL(26)     */ {10, 6.03, 37.7},
}};

// data/profiles/dispatcher/2026-12-19T19-01-46Z_darwin-x86_64_dev-v3.0.0-corvus-adoption_sha-7a37440
// (3 runs, sizes 10000-100000, gap 2000 us; scripts/derive_row_costs.py)
constexpr RowCostTable kAvx2Cost = {{
    /* UNIFORM(0)               */ {0.496, 0.554, 5.69},
    /* GAUSSIAN(1)              */ {2.73, 0.602, 16.3},
    /* EXPONENTIAL(2)           */ {2.94, 0.825, 12.7},
    /* DISCRETE(3)              */ {2, 2.72, 2.36},
    /* POISSON(4)               */ {24.2, 13.4, 354},
    /* GAMMA(5)                 */ {7.48, 5.27, 321},
    /* STUDENT_T(6)             */ {7.01, 4.83, 129},
    /* BETA(7)                  */ {12.1, 9.7, 750},
    /* CHI_SQUARED(8)           */ {7.51, 5.28, 291},
    /* LOG_NORMAL(9)            */ {6.82, 4.67, 14.8},
    /* PARETO(10)               */ {5.86, 3.73, 16.1},
    /* WEIBULL(11)              */ {9.22, 7.08, 15.5},
    /* RAYLEIGH(12)             */ {6.79, 4.68, 13},
    /* VON_MISES(13)            */ {7.19, 4.28, 242},
    /* BINOMIAL(14)             */ {117, 99.3, 782},
    /* NEGATIVE_BINOMIAL(15)    */ {55.2, 40.5, 758},
    /* GEOMETRIC(16)            */ {47.5, 38.6, 24.5},
    /* LAPLACE(17)              */ {4.8, 1.87, 10.6},
    /* CAUCHY(18)               */ {1.84, 6.28, 14.6},
    /* LOGISTIC(19)             */ {9.58, 7.43, 4.52},
    /* GUMBEL(20)               */ {6.53, 4.32, 6.07},
    /* BERNOULLI(21)            */ {25.6, 18.1, 7.72},
    /* ERLANG(22)               */ {7.49, 5.29, 292},
    /* FISHER_F(23)             */ {45, 36.4, 1074},
    /* INVERSE_GAMMA(24)        */ {29.6, 23.8, 329},
    /* HALF_NORMAL(25)          */ {3.08, 0.976, 7.81},
    /* TRUNCATED_NORMAL(26)     */ {6.15, 4.02, 36.4},
}};

// data/profiles/dispatcher/2026-12-20T11-42-15Z_windows-x86_64_dev-v3.0.0-corvus-adoption_sha-377477cd
// (3 runs, sizes 10000-100000, gap 2000 us; scripts/derive_row_costs.py)
constexpr RowCostTable kAvx512Cost = {{
    /* UNIFORM(0)               */ {0.147, 0.143, 0.368},
    /* GAUSSIAN(1)              */ {0.92, 0.235, 6.61},
    /* EXPONENTIAL(2)           */ {0.969, 0.283, 6.4},
    /* DISCRETE(3)              */ {0.307, 0.265, 0.238},
    /* POISSON(4)               */ {12.9, 6.52, 128},
    /* GAMMA(5)                 */ {2.09, 1.38, 104},
    /* STUDENT_T(6)             */ {2.82, 2.14, 79.1},
    /* BETA(7)                  */ {4.76, 2.52, 251},
    /* CHI_SQUARED(8)           */ {2.08, 1.39, 99.2},
    /* LOG_NORMAL(9)            */ {2.13, 1.45, 4.54},
    /* PARETO(10)               */ {1.73, 1.04, 5.33},
    /* WEIBULL(11)              */ {4.1, 2.28, 4.04},
    /* RAYLEIGH(12)             */ {2.15, 1.45, 6.33},
    /* VON_MISES(13)            */ {2.39, 1.59, 120},
    /* BINOMIAL(14)             */ {51.4, 41.6, 248},
    /* NEGATIVE_BINOMIAL(15)    */ {26, 20.1, 248},
    /* GEOMETRIC(16)            */ {28.1, 24, 10.5},
    /* LAPLACE(17)              */ {1.4, 0.577, 7.44},
    /* CAUCHY(18)               */ {1.73, 2.96, 13},
    /* LOGISTIC(19)             */ {2.86, 2.17, 1.32},
    /* GUMBEL(20)               */ {2.15, 1.45, 1.95},
    /* BERNOULLI(21)            */ {14.6, 11.9, 5.05},
    /* ERLANG(22)               */ {2.07, 1.38, 99},
    /* FISHER_F(23)             */ {25.9, 22, 368},
    /* INVERSE_GAMMA(24)        */ {10.8, 8.07, 116},
    /* HALF_NORMAL(25)          */ {1.08, 0.384, 1.94},
    /* TRUNCATED_NORMAL(26)     */ {1.48, 0.79, 18.1},
}};

// ============================================================================
// Dispatch by work (#353, #307).
//
// AUTO goes parallel when count x cost per element reaches kParallelWorkNs, whatever the
// distribution. Seven rows have a second cost: at large parameters their kernels take another
// code path (Stirling's form, or the scalar loop), dearer or cheaper and flat from there on.
// ============================================================================

/// The costs of one row's large-parameter path.
struct LargeCost {
    DistributionType dist;
    RowCost cost;
};
using LargeCostTable = std::array<LargeCost, 7>;

// docs/bench-evidence/2026-12-26-M-probes/ (params, 5 passes)
constexpr LargeCostTable kNeonLargeCost = {{
    {DistributionType::POISSON, {25, 18.3, 187}},
    {DistributionType::GAMMA, {9.72, 8.76, 190}},
    {DistributionType::STUDENT_T, {7.82, 4.47, 99.1}},
    {DistributionType::BETA, {12.1, 11.2, 867}},
    {DistributionType::NEGATIVE_BINOMIAL, {60.9, 46.3, 1.4e+03}},
    {DistributionType::FISHER_F, {51.8, 34, 1.45e+03}},
    {DistributionType::INVERSE_GAMMA, {18.5, 14.6, 229}},
}};

// docs/bench-evidence/2026-12-26-I-probes/ (params, 5 passes)
constexpr LargeCostTable kAvxLargeCost = {{
    {DistributionType::POISSON, {76.3, 67, 572}},
    {DistributionType::GAMMA, {44.6, 40.6, 591}},
    {DistributionType::STUDENT_T, {29.2, 11.1, 278}},
    {DistributionType::BETA, {42.5, 38.7, 2.52e+03}},
    {DistributionType::NEGATIVE_BINOMIAL, {168, 145, 4.5e+03}},
    {DistributionType::FISHER_F, {129, 117, 4.64e+03}},
    {DistributionType::INVERSE_GAMMA, {131, 121, 722}},
}};

// docs/bench-evidence/2026-12-25-K-probes/ (params, 5 passes)
constexpr LargeCostTable kAvx2LargeCost = {{
    {DistributionType::POISSON, {51.9, 40, 166}},
    {DistributionType::GAMMA, {21.3, 19.1, 173}},
    {DistributionType::STUDENT_T, {17.8, 8.75, 168}},
    {DistributionType::BETA, {31.4, 29.3, 839}},
    {DistributionType::NEGATIVE_BINOMIAL, {114, 94.4, 1.33e+03}},
    {DistributionType::FISHER_F, {92.2, 79.8, 1.39e+03}},
    {DistributionType::INVERSE_GAMMA, {47.1, 41.1, 252}},
}};

// docs/bench-evidence/2026-12-25-Z-probes/ (params, 10 passes)
constexpr LargeCostTable kAvx512LargeCost = {{
    {DistributionType::POISSON, {20.9, 18.3, 52.3}},
    {DistributionType::GAMMA, {4.38, 3.7, 54.3}},
    {DistributionType::STUDENT_T, {9.53, 5.07, 91.9}},
    {DistributionType::BETA, {8.18, 7.37, 267}},
    {DistributionType::NEGATIVE_BINOMIAL, {50.1, 40.3, 474}},
    {DistributionType::FISHER_F, {39.6, 37.4, 504}},
    {DistributionType::INVERSE_GAMMA, {13.4, 10.7, 86}},
}};

/// Cost per element of (dist, op) on the large-parameter path; 0 when the row has none.
constexpr double largeCostFromTable(const LargeCostTable& table, DistributionType dist,
                                    OperationType op) noexcept {
    for (const LargeCost& row : table) {
        if (row.dist == dist)
            return op == OperationType::PDF       ? row.cost.pdf
                   : op == OperationType::LOG_PDF ? row.cost.log_pdf
                   : op == OperationType::CDF     ? row.cost.cdf
                                                  : 0.0;
    }
    return 0.0;
}

/// Cost per element of (dist, op) in one table; 0 for BATCH_FIT and unknown rows.
constexpr double rowCostFromTable(const RowCostTable& table, DistributionType dist,
                                  OperationType op) noexcept {
    const auto idx = static_cast<std::size_t>(dist);
    if (idx >= table.size())
        return 0.0;
    const RowCost& row = table[idx];
    switch (op) {
        case OperationType::PDF:
            return row.pdf;
        case OperationType::LOG_PDF:
            return row.log_pdf;
        case OperationType::CDF:
            return row.cdf;
        default:
            return 0.0;
    }
}

}  // namespace dispatch_table

/**
 * @brief Look up the parallel threshold for a given SIMD level, distribution, and operation.
 *
 * Returns the batch size at which parallel execution sustainably beats VECTORIZED.
 * Returns SIZE_MAX if VECTORIZED is always preferred.
 *
 * @param level  Runtime SIMD level from SIMDPolicy
 * @param dist   Distribution type
 * @param op     Operation type (PDF, LOG_PDF, CDF, BATCH_FIT)
 * @return Minimum batch size for parallel execution
 */
constexpr std::size_t getParallelThreshold(arch::simd::SIMDPolicy::Level level,
                                           DistributionType dist, OperationType op) {
    switch (level) {
        case arch::simd::SIMDPolicy::Level::NEON:
            return dispatch_table::neon_parallel_threshold(dist, op);
        case arch::simd::SIMDPolicy::Level::AVX512:
            return dispatch_table::avx512_parallel_threshold(dist, op);
        case arch::simd::SIMDPolicy::Level::AVX2:
            return dispatch_table::avx2_parallel_threshold(dist, op);
        case arch::simd::SIMDPolicy::Level::AVX:
            return dispatch_table::avx_parallel_threshold(dist, op);
        case arch::simd::SIMDPolicy::Level::SSE2:
            return dispatch_table::sse2_parallel_threshold(dist, op);
        case arch::simd::SIMDPolicy::Level::None:
        default:
            return dispatch_table::none_parallel_threshold(dist, op);
    }
}

/**
 * @brief Cost per element, in ns, of (dist, op) on a SIMD level; 0 when there is none.
 *
 * SSE2 and the no-SIMD level take kAvx's costs, the lowest tier measured: their
 * real costs are higher, so the floor wakes fewer helpers than it could, the safe
 * side.
 */
constexpr double getRowCostNs(arch::simd::SIMDPolicy::Level level, DistributionType dist,
                              OperationType op) noexcept {
    switch (level) {
        case arch::simd::SIMDPolicy::Level::NEON:
            return dispatch_table::rowCostFromTable(dispatch_table::kNeonCost, dist, op);
        case arch::simd::SIMDPolicy::Level::AVX512:
            return dispatch_table::rowCostFromTable(dispatch_table::kAvx512Cost, dist, op);
        case arch::simd::SIMDPolicy::Level::AVX2:
            return dispatch_table::rowCostFromTable(dispatch_table::kAvx2Cost, dist, op);
        case arch::simd::SIMDPolicy::Level::AVX:
        case arch::simd::SIMDPolicy::Level::SSE2:
        case arch::simd::SIMDPolicy::Level::None:
        default:
            return dispatch_table::rowCostFromTable(dispatch_table::kAvxCost, dist, op);
    }
}

/**
 * @brief The elements of (dist, op) that pay for waking one helper on a SIMD level.
 *
 * kWakeFloorNs over the row's cost, at least 1; 0 (no floor) when the row has no
 * cost. A PARALLEL batch passes it to ParallelUtils::parallelForSlices.
 */
constexpr std::size_t elementsPerHelper(arch::simd::SIMDPolicy::Level level, DistributionType dist,
                                        OperationType op) noexcept {
    const double cost = getRowCostNs(level, dist, op);
    if (!(cost > 0.0))
        return 0;
    const double elements = dispatch_table::kWakeFloorNs / cost;
    return elements < 1.0 ? std::size_t{1} : static_cast<std::size_t>(elements);
}

/// The same on the level this process runs at.
inline std::size_t elementsPerHelper(DistributionType dist, OperationType op) noexcept {
    return elementsPerHelper(arch::simd::SIMDPolicy::getBestLevel(), dist, op);
}

// ── Dispatch by work ──────────────────────────────────────────────

/// Which row prices a batch, and whether its parameters take the row's large-parameter path.
struct CostKey {
    DistributionType row;
    bool large = false;
};

/// A distribution whose cost depends on its parameters says so with costKey(op); every other
/// one is priced by its own row.
template <class D>
[[nodiscard]] CostKey costKeyOf(const D& dist, OperationType op) noexcept {
    if constexpr (requires { dist.costKey(op); })
        return dist.costKey(op);
    else
        return CostKey{D::kDistributionType};
}

/// Cost per element, in ns, of the path `key` names on a SIMD level.
constexpr double getPathCostNs(arch::simd::SIMDPolicy::Level level, CostKey key,
                               OperationType op) noexcept {
    using Level = arch::simd::SIMDPolicy::Level;
    if (key.large) {
        const auto& table = level == Level::NEON     ? dispatch_table::kNeonLargeCost
                            : level == Level::AVX512 ? dispatch_table::kAvx512LargeCost
                            : level == Level::AVX2   ? dispatch_table::kAvx2LargeCost
                                                     : dispatch_table::kAvxLargeCost;
        if (const double cost = dispatch_table::largeCostFromTable(table, key.row, op); cost > 0.0)
            return cost;
    }
    return getRowCostNs(level, key.row, op);
}

/// The work, in ns, from which AUTO goes parallel. Per tier, for the machine that measured it.
/// AVX-512 (Zen 4) 40 us: docs/bench-evidence/2026-12-27-Z-dispatch-figure/. The longer the pool
/// has rested, the more work a wake needs: about 30 us after 2 ms, 50 after 60. NEON 65, AVX2 115
/// and AVX 95 are provisional, from older captures at a 2 ms rest.
constexpr double kParallelWorkNs(arch::simd::SIMDPolicy::Level level) noexcept {
    using Level = arch::simd::SIMDPolicy::Level;
    return level == Level::NEON     ? 65000.0
           : level == Level::AVX512 ? 40000.0
           : level == Level::AVX2   ? 115000.0
                                    : 95000.0;
}

/// elementsPerHelper for one batch of `dist`: by work, at its path's cost; by table, at its row's.
template <class D>
[[nodiscard]] std::size_t elementsPerHelperOf(const D& dist, OperationType op) noexcept {
    const auto level = arch::simd::SIMDPolicy::getBestLevel();
    const CostKey key = costKeyOf(dist, op);
    if (!dispatchByWork())
        return elementsPerHelper(level, key.row, op);
    const double cost = getPathCostNs(level, key, op);
    if (!(cost > 0.0))
        return 0;
    return std::max<std::size_t>(1, static_cast<std::size_t>(dispatch_table::kWakeFloorNs / cost));
}

}  // namespace detail
}  // namespace stats
