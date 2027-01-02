/**
 * @file strategy_profile.cpp
 * @brief Canonical forced-strategy profiler for dispatcher threshold tuning
 *
 * Profiles forced SCALAR, VECTORIZED and PARALLEL execution
 * across all dispatcher-supported distributions, core batch operations, and a
 * representative batch-size sweep. The output is intended to be the canonical
 * raw dataset for tuning dispatcher thresholds.
 *
 * Timing (#320): every cell first runs its own work for 0.15 s, then is timed
 * for at least 0.25 s in blocks, and reports the median block per call
 * (tools/bench/sustained_timing.h). A cell timed for a handful of calls reads
 * the CPU clock the previous cell left behind — after a parallel section the
 * calling core runs slow for 50-100 ms — so the earlier "3 warm-up calls,
 * median of 7" method made a cell's reading depend on its neighbours.
 *
 * Spaced capture (--spaced, --gap-us N): after every call the calling thread
 * does N microseconds of serial work (2000 with --spaced) and only the time
 * inside the call is counted. Back to back, the thread pool's workers never
 * sleep between parallel sections; a caller that does anything else between
 * batches meets sleeping workers, and the V->P crossover moves up, by more
 * than an order of magnitude on some machines. v3.0.0's thresholds are set for
 * that caller, so its tables are captured in this mode.
 */

#include "bench/bench_buffers.h"
#include "bench/profile_inputs.h"
#include "bench/sustained_timing.h"
#include "libstats/distributions/beta.h"
#include "libstats/distributions/binomial.h"
#include "libstats/distributions/cauchy.h"
#include "libstats/distributions/chi_squared.h"
#include "libstats/distributions/discrete.h"
#include "libstats/distributions/exponential.h"
#include "libstats/distributions/gamma.h"
#include "libstats/distributions/gaussian.h"
#include "libstats/distributions/geometric.h"
#include "libstats/distributions/laplace.h"
#include "libstats/distributions/lognormal.h"
#include "libstats/distributions/negative_binomial.h"
#include "libstats/distributions/pareto.h"
#include "libstats/distributions/poisson.h"
#include "libstats/distributions/rayleigh.h"
#include "libstats/distributions/student_t.h"
#include "libstats/distributions/uniform.h"
#include "libstats/distributions/von_mises.h"
#include "libstats/distributions/weibull.h"
#include "libstats/platform/cpu_detection.h"
#include "tool_utils.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <vector>

using namespace stats;
using namespace stats::detail;
using namespace std::chrono;

namespace {

constexpr int DEFAULT_RNG_SEED = 42;
// The capture scripts copy the method from the log's "Timing method:" line into a bundle's
// metadata: change the name here whenever a cell's meaning changes.
constexpr const char* TIMING_METHOD = "sustained-v1";
constexpr const char* SPACED_TIMING_METHOD = "spaced-v3";

/// The clock pin's default spinner count: every other physical core on x86-64, where the
/// turbo limit is set by the active-core count (sustained_timing.h); off elsewhere until
/// measured there. LIBSTATS_BENCH_PIN_SPINNERS overrides it.
unsigned defaultPinSpinners() {
#if defined(__x86_64__) || defined(_M_X64)
    const unsigned physical = stats::arch::get_physical_core_count();
    return physical > 1 ? physical - 1 : 0;
#else
    return 0;
#endif
}
constexpr double DEFAULT_SPACED_GAP_US = 2000.0;  // --spaced; the accepted "conservative" gap
constexpr const char* RESULTS_CSV_FILENAME = "strategy_profile_results.csv";

enum class ProfileOperation { PDF, LOG_PDF, CDF };

struct StrategyProfileResult {
    std::string distribution;
    std::string operation;
    std::size_t batch_size;
    Strategy strategy;
    double median_time_us;
    double min_time_us;
    double mean_time_us;  // total timed time over total calls: the sustained cost
    std::size_t blocks;
    double ref_step_ns;   // the cell's reference-clock sample (sustained_timing.h)
    double tput_step_ns;  // the cell's throughput-reference sample (sustained_timing.h)
    int tries;            // times the cell was taken (ClockPin::time)
    bool irregular;       // median still over 1.10x the fastest call after the last try
    bool coarse;          // under 20 clock steps: MedianTime_us is a mean
};

std::string operation_to_string(ProfileOperation operation) {
    switch (operation) {
        case ProfileOperation::PDF:
            return "PDF";
        case ProfileOperation::LOG_PDF:
            return "LogPDF";
        case ProfileOperation::CDF:
            return "CDF";
        default:
            return "Unknown";
    }
}

constexpr std::array<ProfileOperation, 3> OPERATIONS = {
    ProfileOperation::PDF, ProfileOperation::LOG_PDF, ProfileOperation::CDF};

// REGISTRATION: list every Strategy value here.
// The executeStrategy() switch in dispatch_utils.h has no default, so the
// compiler enforces completeness there — but this array is invisible to the
// compiler.  When a new strategy (e.g. GPU_ACCELERATED, NUMA) is added:
//   1. Add it to this array so the profiler measures it.
//   2. Add a PerformanceHint::PreferredStrategy mapping in mapHintToStrategy()
//      (dispatch_utils.h) if forced-strategy profiling is needed.
constexpr std::array<Strategy, 3> STRATEGIES = {Strategy::SCALAR, Strategy::VECTORIZED,
                                                Strategy::PARALLEL};

}  // namespace

class StrategyProfiler {
   public:
    StrategyProfiler(bool include_large, std::vector<std::size_t> sizes,
                     std::vector<std::string> only, std::vector<std::string> strategies,
                     double gap_us)
        : gen_(DEFAULT_RNG_SEED),
          refill_gen_(DEFAULT_RNG_SEED + 1),
          refill_max_(bench_timing::refillMaxFromEnv()),
          only_(std::move(only)),
          strategies_(std::move(strategies)),
          budget_(bench_timing::cellBudgetFromEnv()),
          gap_us_(gap_us) {
        // The spaced gap's vector warm-up needs AVX (sustained_timing.h); off elsewhere.
        bench_timing::enableVectorWarm(stats::arch::supports_avx());
        if (sizes.empty()) {
            initialize_batch_sizes(include_large);
        } else {
            batch_sizes_ = std::move(sizes);
        }
    }

    void run(const std::string& output_csv_path) {
        stats::detail::detail::displayToolHeader(
            "Strategy Profile", "Forced-strategy timing profiler for dispatcher threshold tuning");

        std::cout << "Batch sizes:";
        for (auto size : batch_sizes_) {
            std::cout << " " << size;
        }
        std::cout << "\n";
        if (gap_us_ > 0.0) {
            std::cout << "Timing method: " << SPACED_TIMING_METHOD << " (per cell: a call, then "
                      << gap_us_ << " us of serial work on the calling thread, repeated; "
                      << budget_.warmup_s << " s of the pattern unmeasured, then at least "
                      << budget_.timed_s << " s; median call, gaps not counted)\n";
            bench_timing::reportGap(stdout, gap_us_, true);
            std::cout << "\n";
        } else {
            std::cout << "Timing method: " << TIMING_METHOD << " (per cell: " << budget_.warmup_s
                      << " s warm-up of the cell's own work, then at least " << budget_.timed_s
                      << " s timed; median block per call)\n\n";
        }

        // The clock pin (sustained_timing.h): the other physical cores busy during SCALAR and
        // VECTORIZED cells, parked for PARALLEL ones. Joined before the summary. The pool is
        // created first: the pin holds this thread on one CPU during single-threaded cells, and
        // on Linux a thread created then would inherit that affinity.
        [[maybe_unused]] auto& pool = stats::ParallelUtils::getGlobalThreadPool();
        pin_ = std::make_unique<bench_timing::ClockPin>(
            bench_timing::pinSpinnersFromEnv(defaultPinSpinners()));
        pin_->report(stdout, "start");
        profile_all_distributions();
        pin_->report(stdout, "end");
        pin_.reset();
        print_summary();
        save_results(output_csv_path);
    }

   private:
    std::mt19937 gen_;
    // Fresh inputs in each spaced gap (sustained_timing.h): a second stream, so the first input
    // of every cell, drawn from gen_, stays the same whatever the retakes draw.
    std::mt19937 refill_gen_;
    std::size_t refill_max_;
    std::vector<StrategyProfileResult> results_;
    std::vector<std::size_t> batch_sizes_;
    std::vector<std::string> only_;        // empty = every distribution
    std::vector<std::string> strategies_;  // empty = every strategy (CSV names)
    bench_timing::CellBudget budget_;
    double gap_us_;  // 0 = back to back (sustained-v1); > 0 = spaced capture
    // Set for the profiling pass only. A pointer, so the const timing methods can drive it.
    std::unique_ptr<bench_timing::ClockPin> pin_;

    void initialize_batch_sizes(bool include_large) {
        // Standard grid: powers-of-2 to L1/L2 cache boundary (8 doubles per
        // cache line; L1 boundary ~4-8 KiB on all target CPUs), then
        // geometrically spaced large-batch points to resolve where PARALLEL
        // overtakes.  Sizes < 64 are excluded: timing resolution (~0.1-0.2 µs)
        // is too coarse to distinguish strategies at those batch sizes.
        //
        // From 3072 to 32768 the grid steps by whole kBatchSlice (1024) slices:
        // that is where most V→P crossovers fall on a 4-core machine, and a
        // parallel batch costs ceil(slices / threads) slice-times (#323), so a
        // crossover read between 4096 and 8192 or 10000 and 25000 could sit
        // anywhere in a 2x range. 10000 stays as the one size in that band
        // that is not a whole number of slices.
        batch_sizes_ = {// Cache-line-aligned small sizes (8 doubles = 1 cache line)
                        64, 128, 256, 512, 1024, 2048,
                        // Whole slices: 3 to 8, then 10, 12, 16, 20 and 32.
                        3072, 4096, 5120, 6144, 7168, 8192, 10000, 10240, 12288, 16384, 20480,
                        // Medium/large: geometric coverage up to the 500k ceiling.
                        25000, 32768, 50000, 75000, 100000, 150000, 200000, 250000, 300000, 400000,
                        500000};

        if (include_large) {
            // Extended range for resolving crossovers that hit the 500k ceiling.
            // Use --large when any standard run reports V→P = 500000.
            batch_sizes_.push_back(750000);
            batch_sizes_.push_back(1000000);
            batch_sizes_.push_back(1500000);
            batch_sizes_.push_back(2000000);
        }
    }

    void profile_all_distributions() {
        profile_uniform_distribution();
        profile_gaussian_distribution();
        profile_exponential_distribution();
        profile_discrete_distribution();
        profile_poisson_distribution();
        profile_gamma_distribution();
        profile_student_t_distribution();
        profile_beta_distribution();
        profile_chi_squared_distribution();
        profile_lognormal_distribution();
        profile_pareto_distribution();
        profile_weibull_distribution();
        profile_rayleigh_distribution();
        profile_von_mises_distribution();
        profile_binomial_distribution();
        profile_negative_binomial_distribution();
        profile_geometric_distribution();
        profile_laplace_distribution();
        profile_cauchy_distribution();
        profile_logistic_distribution();
        profile_gumbel_distribution();
        profile_half_normal_distribution();
        profile_truncated_normal_distribution();
        profile_bernoulli_distribution();
        profile_erlang_distribution();
        profile_fisher_f_distribution();
        profile_inverse_gamma_distribution();
    }

    template <typename Distribution, typename Generator>
    void profile_distribution(const std::string& distribution_name,
                              const Distribution& distribution, Generator&& generator) {
        if (!only_.empty() &&
            std::find(only_.begin(), only_.end(), distribution_name) == only_.end()) {
            return;
        }
        stats::detail::detail::subsectionHeader(distribution_name + " Strategy Profile");

        for (auto batch_size : batch_sizes_) {
            std::cout << "  Profiling batch size " << batch_size << "..." << std::flush;

            const auto input_values = generator(batch_size);
            std::optional<profile_inputs::Rotation> rotation;
            if (gap_us_ > 0.0 && batch_size <= refill_max_)
                rotation.emplace(distribution_name, batch_size, refill_gen_);

            for (auto operation : OPERATIONS) {
                for (auto strategy : STRATEGIES) {
                    if (!strategies_.empty() && std::find(strategies_.begin(), strategies_.end(),
                                                          stats::detail::detail::strategyToString(
                                                              strategy)) == strategies_.end()) {
                        continue;
                    }
                    const bench_timing::CellTiming timing = benchmark_strategy(
                        distribution, input_values, rotation, operation, strategy);

                    results_.push_back({distribution_name, operation_to_string(operation),
                                        batch_size, strategy, timing.median_ns / 1000.0,
                                        timing.min_ns / 1000.0, timing.mean_ns / 1000.0,
                                        timing.blocks, timing.ref_step_ns, timing.tput_step_ns,
                                        timing.tries, timing.irregular, timing.coarse});
                }
            }

            std::cout << " ✓\n";
        }
        std::cout << "\n";
    }

    template <typename Distribution>
    bench_timing::CellTiming benchmark_strategy(const Distribution& distribution,
                                                const std::vector<double>& input_values,
                                                std::optional<profile_inputs::Rotation>& rotation,
                                                ProfileOperation operation,
                                                Strategy strategy) const {
        // One block, the output half a page past the input's page offset (bench_buffers.h): two
        // heap vectors let the allocator decide 4K aliasing, per process.
        bench_buffers::InOut buffers(input_values.size());
        const std::span<double> inputs = buffers.in();
        std::copy(input_values.begin(), input_values.end(), inputs.begin());
        std::span<const double> input_span(inputs);
        std::span<double> output_span = buffers.out();

        const auto call = [&] {
            perform_operation(distribution, input_span, output_span, operation, strategy);
        };
        // The next input set, written in place: the predictor cannot learn the inputs, and the
        // calling core has written them (profile_inputs.h).
        const auto refill = [&] {
            if (rotation)
                rotation->next(inputs);
        };
        const auto time_cell = [&] {
            return gap_us_ > 0.0 ? bench_timing::timeCellSpaced(call, gap_us_, budget_, refill)
                                 : bench_timing::timeCell(call, budget_);
        };
        // PARALLEL cells are taken once and flagged: retakes rescued few (sustained_timing.h).
        return pin_ ? pin_->time(strategy != Strategy::PARALLEL, time_cell, 1) : time_cell();
    }

    template <typename Distribution>
    void perform_operation(const Distribution& distribution, std::span<const double> input_values,
                           std::span<double> output_values, ProfileOperation operation,
                           Strategy strategy) const {
        // Map Strategy -> PerformanceHint::PreferredStrategy (TOOL-1)
        PerformanceHint hint;
        switch (strategy) {
            case Strategy::SCALAR:
                hint.strategy = PerformanceHint::PreferredStrategy::FORCE_SCALAR;
                break;
            case Strategy::VECTORIZED:
                hint.strategy = PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
                break;
            case Strategy::PARALLEL:
                hint.strategy = PerformanceHint::PreferredStrategy::FORCE_PARALLEL;
                break;
        }
        switch (operation) {
            case ProfileOperation::PDF:
                distribution.getProbability(input_values, output_values, hint);
                break;
            case ProfileOperation::LOG_PDF:
                distribution.getLogProbability(input_values, output_values, hint);
                break;
            case ProfileOperation::CDF:
                distribution.getCumulativeProbability(input_values, output_values, hint);
                break;
        }
    }

    void profile_uniform_distribution() {
        const auto uniform = stats::UniformDistribution::create(0.0, 1.0).unwrap();
        profile_distribution("Uniform", uniform, [this](std::size_t count) {
            return profile_inputs::make("Uniform", count, gen_);
        });
    }

    void profile_gaussian_distribution() {
        const auto gaussian = stats::GaussianDistribution::create(profile_inputs::kGaussianMean,
                                                                  profile_inputs::kGaussianSigma)
                                  .unwrap();
        profile_distribution("Gaussian", gaussian, [this](std::size_t count) {
            return profile_inputs::make("Gaussian", count, gen_);
        });
    }

    void profile_exponential_distribution() {
        const auto exponential = stats::ExponentialDistribution::create(1.0).unwrap();
        profile_distribution("Exponential", exponential, [this](std::size_t count) {
            return profile_inputs::make("Exponential", count, gen_);
        });
    }

    void profile_discrete_distribution() {
        const auto discrete = stats::DiscreteDistribution::create(0, 10).unwrap();
        profile_distribution("Discrete", discrete, [this](std::size_t count) {
            return profile_inputs::make("Discrete", count, gen_);
        });
    }

    void profile_poisson_distribution() {
        const auto poisson = stats::PoissonDistribution::create(3.5).unwrap();
        profile_distribution("Poisson", poisson, [this](std::size_t count) {
            return profile_inputs::make("Poisson", count, gen_);
        });
    }

    void profile_gamma_distribution() {
        const auto gamma = stats::GammaDistribution::create(2.0, 1.0).unwrap();
        profile_distribution("Gamma", gamma, [this](std::size_t count) {
            return profile_inputs::make("Gamma", count, gen_);
        });
    }

    void profile_student_t_distribution() {
        const auto student_t = stats::StudentTDistribution::create(5.0).unwrap();
        profile_distribution("StudentT", student_t, [this](std::size_t count) {
            return profile_inputs::make("StudentT", count, gen_);
        });
    }

    void profile_beta_distribution() {
        const auto beta = stats::BetaDistribution::create(2.0, 5.0).unwrap();
        profile_distribution("Beta", beta, [this](std::size_t count) {
            return profile_inputs::make("Beta", count, gen_);
        });
    }

    void profile_chi_squared_distribution() {
        const auto chi_squared = stats::ChiSquaredDistribution::create(4.0).unwrap();
        profile_distribution("ChiSquared", chi_squared, [this](std::size_t count) {
            return profile_inputs::make("ChiSquared", count, gen_);
        });
    }

    void profile_lognormal_distribution() {
        const auto lognormal = stats::LogNormalDistribution::create(ZERO_DOUBLE, ONE).unwrap();
        profile_distribution("LogNormal", lognormal, [this](std::size_t count) {
            return profile_inputs::make("LogNormal", count, gen_);
        });
    }

    void profile_pareto_distribution() {
        // Pareto(scale=1, alpha=2): sample via inverse CDF X = scale / U^(1/alpha)
        const auto pareto = stats::ParetoDistribution::create(ONE, TWO).unwrap();
        profile_distribution("Pareto", pareto, [this](std::size_t count) {
            return profile_inputs::make("Pareto", count, gen_);
        });
    }

    void profile_weibull_distribution() {
        const auto weibull = stats::WeibullDistribution::create(TWO, ONE).unwrap();
        profile_distribution("Weibull", weibull, [this](std::size_t count) {
            return profile_inputs::make("Weibull", count, gen_);
        });
    }

    void profile_rayleigh_distribution() {
        // Rayleigh(sigma=1): magnitude of 2D standard normal
        const auto rayleigh = stats::RayleighDistribution::create(ONE).unwrap();
        profile_distribution("Rayleigh", rayleigh, [this](std::size_t count) {
            return profile_inputs::make("Rayleigh", count, gen_);
        });
    }

    void profile_von_mises_distribution() {
        const auto von_mises = stats::VonMisesDistribution::create(ZERO_DOUBLE, TWO).unwrap();
        profile_distribution("VonMises", von_mises, [this](std::size_t count) {
            return profile_inputs::make("VonMises", count, gen_);
        });
    }

    void profile_binomial_distribution() {
        const auto binomial = stats::BinomialDistribution::create(20, HALF).unwrap();
        profile_distribution("Binomial", binomial, [this](std::size_t count) {
            return profile_inputs::make("Binomial", count, gen_);
        });
    }

    void profile_negative_binomial_distribution() {
        const auto neg_binom = stats::NegativeBinomialDistribution::create(5.0, HALF).unwrap();
        profile_distribution("NegBinomial", neg_binom, [this](std::size_t count) {
            return profile_inputs::make("NegBinomial", count, gen_);
        });
    }

    void profile_geometric_distribution() {
        // Geometric(p=0.5) delegates to NegBinomial(r=1, p=0.5).
        // Inputs: non-negative integers (failure counts).
        const auto geometric = stats::GeometricDistribution::create(HALF).unwrap();
        profile_distribution("Geometric", geometric, [this](std::size_t count) {
            return profile_inputs::make("Geometric", count, gen_);
        });
    }

    void profile_laplace_distribution() {
        // Laplace(mu=0, b=1): standard double-exponential, full real line.
        const auto laplace = stats::LaplaceDistribution::create(ZERO_DOUBLE, ONE).unwrap();
        profile_distribution("Laplace", laplace, [this](std::size_t count) {
            return profile_inputs::make("Laplace", count, gen_);
        });
    }

    void profile_cauchy_distribution() {
        // Cauchy(x0=0, gamma=1): standard Cauchy, delegates to StudentT(nu=1).
        // Inputs: full real line; heavy tails — use wide uniform range.
        const auto cauchy = stats::CauchyDistribution::create(ZERO_DOUBLE, ONE).unwrap();
        profile_distribution("Cauchy", cauchy, [this](std::size_t count) {
            return profile_inputs::make("Cauchy", count, gen_);
        });
    }

    // v2.4.0 distributions — all eight, matching the existing convention
    // (Chi-squared, Geometric, and Cauchy above are delegation wrappers and
    // have always been profiled): wrappers carry real end-to-end cost, and
    // each has its own cost row. scripts/derive_row_costs.py finds the rows by
    // these names.

    void profile_logistic_distribution() {
        // Logistic(mu=0, s=1): full real line, ~99.99% of mass within ±10s.
        const auto logistic = stats::LogisticDistribution::create(ZERO_DOUBLE, ONE).unwrap();
        profile_distribution("Logistic", logistic, [this](std::size_t count) {
            return profile_inputs::make("Logistic", count, gen_);
        });
    }

    void profile_gumbel_distribution() {
        // Gumbel(mu=0, beta=1): right-skewed; cover the left wall and the
        // heavy right tail.
        const auto gumbel = stats::GumbelDistribution::create(ZERO_DOUBLE, ONE).unwrap();
        profile_distribution("Gumbel", gumbel, [this](std::size_t count) {
            return profile_inputs::make("Gumbel", count, gen_);
        });
    }

    void profile_half_normal_distribution() {
        // HalfNormal(sigma=1): support [0, inf), mass below ~4 sigma.
        const auto half_normal = stats::HalfNormalDistribution::create(ONE).unwrap();
        profile_distribution("HalfNormal", half_normal, [this](std::size_t count) {
            return profile_inputs::make("HalfNormal", count, gen_);
        });
    }

    void profile_truncated_normal_distribution() {
        // TruncatedNormal(0, 1, -2, 2): straddling window — the CDF batch
        // path runs the vector_erf chain with per-lane fixups. Inputs reach
        // slightly past both bounds so the bound-clamp lanes are exercised,
        // matching the Uniform profile's out-of-support convention.
        const auto truncated =
            stats::TruncatedNormalDistribution::create(ZERO_DOUBLE, ONE, -2.0, 2.0).unwrap();
        profile_distribution("TruncatedNormal", truncated, [this](std::size_t count) {
            return profile_inputs::make("TruncatedNormal", count, gen_);
        });
    }

    void profile_bernoulli_distribution() {
        // Bernoulli(p=0.5): delegates to Binomial(n=1); lattice inputs {0, 1}.
        const auto bernoulli = stats::BernoulliDistribution::create(HALF).unwrap();
        profile_distribution("Bernoulli", bernoulli, [this](std::size_t count) {
            return profile_inputs::make("Bernoulli", count, gen_);
        });
    }

    void profile_erlang_distribution() {
        // Erlang(k=2, lambda=1): pure pass-through over Gamma(2, 1) — same
        // instance as the Gamma profile above, so the wrapper's overhead is
        // directly readable by comparing the two sections.
        const auto erlang = stats::ErlangDistribution::create(2, ONE).unwrap();
        profile_distribution("Erlang", erlang, [this](std::size_t count) {
            return profile_inputs::make("Erlang", count, gen_);
        });
    }

    void profile_fisher_f_distribution() {
        // F(d1=5, d2=10): support (0, inf), mass below ~5 at these dof.
        const auto fisher_f = stats::FDistribution::create(5.0, 10.0).unwrap();
        profile_distribution("FisherF", fisher_f, [this](std::size_t count) {
            return profile_inputs::make("FisherF", count, gen_);
        });
    }

    void profile_inverse_gamma_distribution() {
        // InverseGamma(alpha=3, beta=2): support (0, inf), mode at 0.5,
        // mass concentrated below ~4.
        const auto inverse_gamma = stats::InverseGammaDistribution::create(3.0, 2.0).unwrap();
        profile_distribution("InverseGamma", inverse_gamma, [this](std::size_t count) {
            return profile_inputs::make("InverseGamma", count, gen_);
        });
    }

    void print_summary() const {
        stats::detail::detail::sectionHeader("Best Strategy Summary");

        using SummaryKey = std::tuple<std::string, std::string, std::size_t>;
        std::map<SummaryKey, std::vector<const StrategyProfileResult*>> grouped_results;
        for (const auto& result : results_) {
            grouped_results[{result.distribution, result.operation, result.batch_size}].push_back(
                &result);
        }

        stats::detail::detail::ColumnFormatter formatter({14, 10, 10, 16, 14});
        std::cout << formatter.formatRow(
                         {"Distribution", "Operation", "Size", "Best Strategy", "Time (μs)"})
                  << "\n";
        std::cout << formatter.getSeparator() << "\n";

        for (const auto& [key, result_group] : grouped_results) {
            const auto* best_result = *std::min_element(
                result_group.begin(), result_group.end(),
                [](const StrategyProfileResult* left, const StrategyProfileResult* right) {
                    return left->median_time_us < right->median_time_us;
                });

            std::cout << formatter.formatRow(
                             {std::get<0>(key), std::get<1>(key), std::to_string(std::get<2>(key)),
                              stats::detail::detail::strategyToDisplayString(best_result->strategy),
                              stats::detail::detail::formatDouble(best_result->median_time_us, 2)})
                      << "\n";
        }

        std::cout << "\n";
        print_crossover_summary(grouped_results);
    }

    void print_crossover_summary(
        const std::map<std::tuple<std::string, std::string, std::size_t>,
                       std::vector<const StrategyProfileResult*>>& grouped_results) const {
        stats::detail::detail::sectionHeader("Crossover Summary");

        using GroupKey = std::pair<std::string, std::string>;
        std::map<GroupKey, std::map<std::size_t, std::map<Strategy, double>>> timings_by_group;

        for (const auto& [key, result_group] : grouped_results) {
            const GroupKey group_key{std::get<0>(key), std::get<1>(key)};
            auto& size_timings = timings_by_group[group_key][std::get<2>(key)];
            for (const auto* result : result_group) {
                size_timings[result->strategy] = result->median_time_us;
            }
        }

        stats::detail::detail::ColumnFormatter formatter({14, 10, 16, 16});
        std::cout << formatter.formatRow({"Distribution", "Operation", "S→V", "V→P"}) << "\n";
        std::cout << formatter.getSeparator() << "\n";

        for (const auto& [group_key, size_map] : timings_by_group) {
            const auto scalar_to_vectorized =
                find_first_crossover(size_map, Strategy::SCALAR, Strategy::VECTORIZED);
            const auto vectorized_to_parallel =
                find_first_crossover(size_map, Strategy::VECTORIZED, Strategy::PARALLEL);

            std::cout << formatter.formatRow({group_key.first, group_key.second,
                                              timed(Strategy::SCALAR, Strategy::VECTORIZED)
                                                  ? crossover_to_string(scalar_to_vectorized)
                                                  : "not timed",
                                              timed(Strategy::VECTORIZED, Strategy::PARALLEL)
                                                  ? crossover_to_string(vectorized_to_parallel)
                                                  : "not timed"})
                      << "\n";
        }

        std::cout << "\n";
    }

    /// Both strategies are in this run: without one there is no crossover to report.
    bool timed(Strategy a, Strategy b) const {
        const auto has = [this](Strategy s) {
            return strategies_.empty() ||
                   std::find(strategies_.begin(), strategies_.end(),
                             stats::detail::detail::strategyToString(s)) != strategies_.end();
        };
        return has(a) && has(b);
    }

    static std::optional<std::size_t> find_first_crossover(
        const std::map<std::size_t, std::map<Strategy, double>>& size_map, Strategy slower_strategy,
        Strategy faster_strategy) {
        for (const auto& [batch_size, timings] : size_map) {
            const auto slower_it = timings.find(slower_strategy);
            const auto faster_it = timings.find(faster_strategy);
            if (slower_it == timings.end() || faster_it == timings.end()) {
                continue;
            }
            if (faster_it->second < slower_it->second) {
                return batch_size;
            }
        }
        return std::nullopt;
    }

    static std::string crossover_to_string(const std::optional<std::size_t>& crossover) {
        return crossover.has_value() ? std::to_string(*crossover) : "never";
    }

    void save_results(const std::string& output_csv_path) const {
        std::ofstream csv_file(output_csv_path);
        // The first five columns are the format every reader knows (the
        // scripts, by name); the rest are appended and optional.
        // Gap_us is the serial work between calls: 0 for a back-to-back capture. RefStep_ns is the
        // cell's reference-clock sample, for comparing runs on one machine
        // (scripts/check_run_clock.py), and TputStep_ns its throughput reference, which a busy
        // SMT sibling slows (sustained_timing.h). Tries, Irregular and Coarse (spaced-v3): how
        // often the cell was taken, whether its spread stayed wide, and whether its median was too
        // few clock steps to use. All appended, so positional readers are unaffected.
        csv_file << "Distribution,Operation,BatchSize,Strategy,MedianTime_us,MinTime_us,"
                    "MeanTime_us,Blocks,Gap_us,RefStep_ns,TputStep_ns,Tries,Irregular,Coarse\n";
        csv_file << std::fixed << std::setprecision(6);

        for (const auto& result : results_) {
            csv_file << result.distribution << "," << result.operation << "," << result.batch_size
                     << "," << stats::detail::detail::strategyToString(result.strategy) << ","
                     << result.median_time_us << "," << result.min_time_us << ","
                     << result.mean_time_us << "," << result.blocks << ","
                     << static_cast<long long>(gap_us_) << "," << result.ref_step_ns << ","
                     << result.tput_step_ns << "," << result.tries << ","
                     << (result.irregular ? 1 : 0) << "," << (result.coarse ? 1 : 0) << "\n";
        }

        std::cout << "Results saved to " << output_csv_path << "\n";
    }
};

void print_usage(const char* program_name) {
    std::cout << "Usage: " << program_name << " [OPTIONS]\n";
    std::cout << "\nOptions:\n";
    std::cout << "  -l, --large              Include 750K, 1M, 1.5M, and 2M batch sizes\n";
    std::cout << "  -o, --output-csv PATH    Write CSV results to PATH\n";
    std::cout << "  -s, --sizes N[,N...]     Profile these batch sizes instead of the grid\n";
    std::cout << "  -d, --only NAME[,NAME..] Profile only these distributions (CSV names)\n";
    std::cout << "  -S, --strategies S[,S..] Profile only these strategies (CSV names, e.g.\n";
    std::cout << "                           VECTORIZED,PARALLEL)\n";
    std::cout
        << "  -g, --spaced             Spaced capture: 2000 us of serial work on the calling\n";
    std::cout << "                           thread after every call, so pool workers sleep\n";
    std::cout
        << "      --gap-us N           Spaced capture with a gap of N microseconds (0 = off)\n";
    std::cout << "\nPer-cell timing (seconds, environment): LIBSTATS_BENCH_CELL_WARMUP_SECONDS\n";
    std::cout << "(default 0.15), LIBSTATS_BENCH_CELL_SECONDS (default 0.25)\n";
    std::cout << "  -h, --help               Show this help message\n";
    std::cout << "\nDefault output file: " << RESULTS_CSV_FILENAME << "\n";
}

int main(int argc, char* argv[]) {
    bool include_large = false;
    std::string output_csv_path = RESULTS_CSV_FILENAME;
    std::vector<std::size_t> sizes;
    std::vector<std::string> only;
    std::vector<std::string> strategies;
    double gap_us = 0.0;
    const auto split = [](const std::string& list) {
        std::vector<std::string> parts;
        std::size_t begin = 0;
        while (begin <= list.size()) {
            const std::size_t comma = std::min(list.find(',', begin), list.size());
            if (comma > begin) {
                parts.push_back(list.substr(begin, comma - begin));
            }
            begin = comma + 1;
        }
        return parts;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-l" || arg == "--large") {
            include_large = true;
        } else if (arg == "-g" || arg == "--spaced") {
            gap_us = DEFAULT_SPACED_GAP_US;
        } else if (arg == "--gap-us") {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << arg << "\n";
                return 1;
            }
            constexpr unsigned long long kMaxGapUs = 10000000ULL;
            char* end = nullptr;
            const unsigned long long value = std::strtoull(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0' || value > kMaxGapUs) {
                std::cerr << "Bad gap (whole microseconds, at most 10000000): " << argv[i] << "\n";
                return 1;
            }
            gap_us = static_cast<double>(value);
        } else if (arg == "-o" || arg == "--output-csv") {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << arg << "\n";
                return 1;
            }
            output_csv_path = argv[++i];
        } else if (arg == "-s" || arg == "--sizes" || arg == "-d" || arg == "--only" ||
                   arg == "-S" || arg == "--strategies") {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << arg << "\n";
                return 1;
            }
            const auto parts = split(argv[++i]);
            if (arg == "-d" || arg == "--only") {
                only = parts;
                continue;
            }
            if (arg == "-S" || arg == "--strategies") {
                strategies = parts;
                continue;
            }
            for (const auto& part : parts) {
                char* end = nullptr;
                const unsigned long long value = std::strtoull(part.c_str(), &end, 10);
                if (end == part.c_str() || *end != '\0' || value == 0) {
                    std::cerr << "Bad batch size: " << part << "\n";
                    return 1;
                }
                sizes.push_back(static_cast<std::size_t>(value));
            }
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    return stats::detail::detail::runTool("Strategy Profile", [&]() {
        StrategyProfiler profiler(include_large, sizes, only, strategies, gap_us);
        profiler.run(output_csv_path);
    });
}
