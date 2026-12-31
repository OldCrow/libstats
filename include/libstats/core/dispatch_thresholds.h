#pragma once

/**
 * @file dispatch_thresholds.h
 * @brief What AUTO and the pool decide by: each batch's cost per element, and two figures of work
 *
 * AUTO goes parallel when count x cost per element reaches kParallelWorkNs; a PARALLEL batch
 * wakes one helper per kWakeFloorNs of work. The costs are per (SIMD level, distribution,
 * operation), from Release-build captures on four machines (see data/profiles/dispatcher/).
 * AUTO never picks SCALAR.
 */

#include "distribution_meta.h"  // kDistributionTypeCount, DistributionType ordering
#include "libstats/platform/simd_policy.h"
#include "performance_dispatcher.h"

#include <algorithm>
#include <array>
#include <cstddef>

namespace stats {
namespace detail {

/**
 * @brief Operation types, which the costs are given for
 */
enum class OperationType {
    PDF,       ///< Probability density/mass function
    LOG_PDF,   ///< Log-probability density/mass function
    CDF,       ///< Cumulative distribution function
    BATCH_FIT  ///< Parallel batch parameter estimation
};

namespace dispatch_table {

/// Minimum datasets for parallel batch fitting (architecture-independent).
constexpr std::size_t BATCH_FIT_MIN = 8;

// ============================================================================
// The work floor of a PARALLEL batch (v3.0.0; dev's PLAN.md, "E2 decided").
//
// A batch wakes one helper per kWakeFloorNs of work: count x cost / floor helpers,
// at most one per logical CPU less the caller, and with none the caller runs the
// batch alone as VECTORIZED does (ParallelUtils::parallelForSlices). The floor is
// the price of waking a thread and belongs to the operating system's scheduler;
// the cost per element is the row's on the tier (ISA and core), so it sits here.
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

/// Indexed by static_cast<std::size_t>(DistributionType), so rows follow the enum's order. A new
/// distribution appends one row to every table below: an omitted row is all 0, no floor.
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

/// elementsPerHelper for one batch of `dist`, at its path's cost.
template <class D>
[[nodiscard]] std::size_t elementsPerHelperOf(const D& dist, OperationType op) noexcept {
    const auto level = arch::simd::SIMDPolicy::getBestLevel();
    const double cost = getPathCostNs(level, costKeyOf(dist, op), op);
    if (!(cost > 0.0))
        return 0;
    return std::max<std::size_t>(1, static_cast<std::size_t>(dispatch_table::kWakeFloorNs / cost));
}

}  // namespace detail
}  // namespace stats
