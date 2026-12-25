// table_ab_bench: AUTO against forced VECTORIZED and PARALLEL for every distribution's batch
// pdf/logpdf/cdf at sizes straddling the dispatch-table thresholds. Built against two trees that
// differ only in dispatch_thresholds.h, run back to back, it shows per (distribution, op, n)
// whether AUTO under each table reaches the best forced strategy (PLAN.md R8, the 2026-10-14 row
// proposal). Parameters follow tools/strategy_profile.cpp, and the inputs are its own generators
// (profile_inputs.h, drawn per size), so each cell is the workload the tables were derived from.
//
// Timing (#320): each cell runs its own work for 0.15 s, then is timed for at least 0.25 s.
// Back to back (--gap-us 0, the default) it is timed in blocks and reports the fastest block
// (sustained_timing.h). Spaced (--gap-us N > 0, v3.0.0's regime: 2000, as the capture script
// passes to strategy_profile) each call is followed by N us of serial work on the calling thread,
// only the call is timed, and the median call is reported, as strategy_profile reports it.
// Single-threaded cells (forced vectorized, and AUTO where this binary's table keeps the call on
// one thread) run under the clock pin, as strategy_profile's do; its counts go to stderr.
//
// Sizes: strategy_profile's 28-size grid (64 to 500,000; --large adds 750k to 2M), so every value
// a derivation can propose is a timed size. --only NAME[,NAME...] runs those cases (the CSV names
// below); each case draws its inputs from its own seeded stream, so they do not depend on it.
//
// Build (T = a tree with build-release/libstats.a; corvus fetched, Highway from the system):
//   clang++ -std=c++20 -O2 -DNDEBUG -I$T/include -I$T/build-release/generated -Itools \
//     tools/bench/table_ab_bench.cpp $T/build-release/libstats.a \
//     $T/build-release/_deps/corvus-build/libcorvus.a -L<libhwy dir> -lhwy -lhwy_contrib \
//     -lpthread -o table_ab_<tag>
// scripts/table_ab_run.sh builds both binaries this way.
// Run: table_ab_old --gap-us 2000 > old.csv; table_ab_new --gap-us 2000 > new.csv
// (columns case,op,n,strategy,ns_per_element,gap_us,ref_step_ns,tput_step_ns;
// scripts/table_ab_judge.py reads them).
#include "bench_buffers.h"
#include "libstats/core/dispatch_thresholds.h"
#include "libstats/core/performance_dispatcher.h"
#include "libstats/distributions/bernoulli.h"
#include "libstats/distributions/beta.h"
#include "libstats/distributions/binomial.h"
#include "libstats/distributions/cauchy.h"
#include "libstats/distributions/chi_squared.h"
#include "libstats/distributions/discrete.h"
#include "libstats/distributions/erlang.h"
#include "libstats/distributions/exponential.h"
#include "libstats/distributions/fisher_f.h"
#include "libstats/distributions/gamma.h"
#include "libstats/distributions/gaussian.h"
#include "libstats/distributions/geometric.h"
#include "libstats/distributions/gumbel.h"
#include "libstats/distributions/half_normal.h"
#include "libstats/distributions/inverse_gamma.h"
#include "libstats/distributions/laplace.h"
#include "libstats/distributions/logistic.h"
#include "libstats/distributions/lognormal.h"
#include "libstats/distributions/negative_binomial.h"
#include "libstats/distributions/pareto.h"
#include "libstats/distributions/poisson.h"
#include "libstats/distributions/rayleigh.h"
#include "libstats/distributions/student_t.h"
#include "libstats/distributions/truncated_normal.h"
#include "libstats/distributions/uniform.h"
#include "libstats/distributions/von_mises.h"
#include "libstats/distributions/weibull.h"
#include "libstats/libstats.h"  // initialize_performance_systems
#include "libstats/platform/cpu_detection.h"
#include "libstats/platform/thread_pool.h"  // ParallelUtils::getGlobalThreadPool
#include "profile_inputs.h"
#include "sustained_timing.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace {

using Strategy = stats::detail::PerformanceHint::PreferredStrategy;

volatile double sink = 0.0;
// tools/strategy_profile.cpp's grid (initialize_batch_sizes), and its --large extension.
std::vector<std::size_t> gSizes = {64,     128,    256,    512,    1024,   2048,   3072,
                                   4096,   5120,   6144,   7168,   8192,   10000,  10240,
                                   12288,  16384,  20480,  25000,  32768,  50000,  75000,
                                   100000, 150000, 200000, 250000, 300000, 400000, 500000};
constexpr std::size_t kLargeSizes[] = {750000, 1000000, 1500000, 2000000};
constexpr unsigned kSeed = 42;  // strategy_profile's DEFAULT_RNG_SEED

double gGapUs = 0.0;
double gRefStepNs = 0.0;   // the last cell's reference-clock sample (sustained_timing.h)
double gTputStepNs = 0.0;  // and its throughput-reference sample
std::set<std::string> gOnly;
std::set<std::string> gKnown;  // every case name, to refuse an --only name that matches none

// The clock pin (sustained_timing.h), alive for the whole run: the other physical cores busy
// during single-threaded cells, parked for parallel ones.
std::unique_ptr<bench_timing::ClockPin> gPin;

/// As strategy_profile's: every other physical core on x86-64, off elsewhere.
unsigned defaultPinSpinners() {
#if defined(__x86_64__) || defined(_M_X64)
    const unsigned physical = stats::arch::get_physical_core_count();
    return physical > 1 ? physical - 1 : 0;
#else
    return 0;
#endif
}

/// Whether a cell runs on the calling thread alone: a forced strategy says so; for AUTO, one
/// untimed call shows it, by whether it woke any helper of the global pool. Asking the
/// dispatcher with the case's own row was wrong for the rows that pass through to another
/// (Bernoulli to Binomial, ChiSquared and Erlang to Gamma, ...): their batch call dispatches on
/// the other row, so a cell pinned as single-threaded ran on the pool beside busy spinners
/// (I, 2026-12-20, docs/bench-evidence/2026-12-20-ivb-spaced-v2-pin).
template <class F>
bool singleThreaded(Strategy s, F&& call) {
    if (s == Strategy::FORCE_PARALLEL)
        return false;
    if (s != Strategy::AUTO)
        return true;
    const stats::ThreadPool& pool = stats::ParallelUtils::getGlobalThreadPool();
    const std::size_t before = pool.getSubmittedTaskCount();
    call();
    return pool.getSubmittedTaskCount() == before;
}

template <class F, class G>
double nsPer(std::size_t n, bool single_threaded, F&& f, G&& refill) {
    const auto time_cell = [&] {
        return gGapUs > 0.0 ? bench_timing::timeCellSpaced(
                                  f, gGapUs, bench_timing::cellBudgetFromEnv(), refill)
                            : bench_timing::timeCell(f);
    };
    const bench_timing::CellTiming t = gPin->time(single_threaded, time_cell);
    gRefStepNs = t.ref_step_ns;
    gTputStepNs = t.tput_step_ns;
    return (gGapUs > 0.0 ? t.median_ns : t.min_ns) / static_cast<double>(n);
}

void row(const char* name, const char* op, std::size_t n, const char* strategy, double ns) {
    std::printf("%s,%s,%zu,%s,%.4f,%.0f,%.5f,%.5f\n", name, op, n, strategy, ns, gGapUs, gRefStepNs,
                gTputStepNs);
    std::fflush(stdout);
}

struct Forced {
    const char* name;
    Strategy strategy;
};
constexpr Forced kStrategies[] = {{"auto", Strategy::AUTO},
                                  {"vectorized", Strategy::FORCE_VECTORIZED},
                                  {"parallel", Strategy::FORCE_PARALLEL}};

// As strategy_profile's profile_distribution: inputs drawn per size by the profiler's own
// generator (profile_inputs.h), then per op, per strategy, a fresh output of n values. In a
// spaced run each gap brings the next input set from a second stream, as the profiler does.
template <class D>
void bench(const char* name, const D& d) {
    gKnown.insert(name);
    if (!gOnly.empty() && gOnly.count(name) == 0)
        return;
    std::mt19937 gen(kSeed);  // the profiler's seed; one stream per case, so --only changes nothing
    std::mt19937 refill_gen(kSeed + 1);
    const std::size_t refill_max = bench_timing::refillMaxFromEnv();
    for (std::size_t n : gSizes) {
        const std::vector<double> drawn = profile_inputs::make(name, n, gen);
        std::optional<profile_inputs::Rotation> rotation;
        if (gGapUs > 0.0 && n <= refill_max)
            rotation.emplace(name, n, refill_gen);
        for (const char* op : {"pdf", "logpdf", "cdf"}) {
            for (const Forced& f : kStrategies) {
                // One block, the output half a page past the input's page offset
                // (bench_buffers.h): two heap vectors let the allocator decide 4K aliasing.
                bench_buffers::InOut buffers(n);
                const std::span<double> x = buffers.in();
                std::copy(drawn.begin(), drawn.end(), x.begin());
                const std::span<const double> xs(x);
                const auto refill = [&] {
                    if (rotation)
                        rotation->next(x);
                };
                const stats::detail::PerformanceHint hint{f.strategy, std::nullopt};
                const std::span<double> y = buffers.out();
                const std::span<double> ys(y);
                const char o = op[0] == 'p' ? 'p' : op[0] == 'l' ? 'l' : 'c';
                const auto call = [&] {
                    if (o == 'p')
                        d.getProbability(xs, ys, hint);
                    else if (o == 'l')
                        d.getLogProbability(xs, ys, hint);
                    else
                        d.getCumulativeProbability(xs, ys, hint);
                    sink = sink + y[n / 2];
                };
                const bool single = singleThreaded(f.strategy, call);
                row(name, op, n, f.name, nsPer(n, single, call, refill));
            }
        }
    }
}

/// A hash of every strategy the linked library's dispatcher picks, over all distributions and
/// batch operations and sizes 1.6% apart up to 4M: two programs whose tables differ in effect
/// print different values. The A/B stops when old and new agree, whatever the headers say.
std::uint64_t dispatchFingerprint() {
    using stats::detail::DistributionType;
    using stats::detail::OperationType;
    const stats::detail::PerformanceDispatcher dispatcher;
    const auto& system = stats::detail::SystemCapabilities::current();
    std::uint64_t h = 0xcbf29ce484222325ULL;  // FNV-1a
    for (int d = 0; d <= static_cast<int>(DistributionType::TRUNCATED_NORMAL); ++d)
        for (const OperationType op :
             {OperationType::PDF, OperationType::LOG_PDF, OperationType::CDF})
            for (std::size_t n = 1; n <= 4000000; n += 1 + n / 64)
                h = (h ^ static_cast<std::uint64_t>(dispatcher.selectStrategy(
                             n, static_cast<DistributionType>(d), op, system))) *
                    0x100000001b3ULL;
    return h;
}

}  // namespace

int usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s [--gap-us N] [--large] [--only NAME[,NAME...]] [--fingerprint]\n"
                 "  --gap-us N  serial work after each call, whole us (0 = back to back, default;\n"
                 "              2000 = v3.0.0's spaced regime)\n"
                 "  --large     add 750k, 1M, 1.5M and 2M to the 28-size grid\n"
                 "  --only      run only these cases (CSV names, e.g. Gaussian,LogNormal)\n"
                 "  --fingerprint  print a hash of the library's dispatch choices and stop\n",
                 argv0);
    return 2;
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--fingerprint") {
            std::printf("%016llx\n", static_cast<unsigned long long>(dispatchFingerprint()));
            return 0;
        }
        if (arg == "--large") {
            gSizes.insert(gSizes.end(), std::begin(kLargeSizes), std::end(kLargeSizes));
        } else if (arg == "--gap-us" && i + 1 < argc) {
            char* end = nullptr;
            const long v = std::strtol(argv[++i], &end, 10);
            if (*end != '\0' || v < 0 || v > 10000000)
                return usage(argv[0]);
            gGapUs = static_cast<double>(v);
        } else if (arg == "--only" && i + 1 < argc) {
            std::string list = argv[++i];
            for (std::size_t pos = 0; pos <= list.size();) {
                const std::size_t comma = std::min(list.find(',', pos), list.size());
                if (comma > pos)
                    gOnly.insert(list.substr(pos, comma - pos));
                pos = comma + 1;
            }
        } else {
            return usage(argv[0]);
        }
    }
    // As strategy_profile (tool_utils.h runTool): the global pool starts before any timing.
    stats::initialize_performance_systems();
    bench_timing::enableVectorWarm(stats::arch::supports_avx());
    bench_timing::reportGap(stderr, gGapUs, true);
    gPin = std::make_unique<bench_timing::ClockPin>(
        bench_timing::pinSpinnersFromEnv(defaultPinSpinners()));
    gPin->report(stderr, "start");
    std::printf("case,op,n,strategy,ns_per_element,gap_us,ref_step_ns,tput_step_ns\n");
    bench("Uniform", stats::UniformDistribution::create(0.0, 1.0).unwrap());
    bench("Gaussian", stats::GaussianDistribution::create(0.0, 1.0).unwrap());
    bench("Exponential", stats::ExponentialDistribution::create(1.0).unwrap());
    bench("Discrete", stats::DiscreteDistribution::create(0, 10).unwrap());
    bench("Poisson", stats::PoissonDistribution::create(3.5).unwrap());
    bench("Gamma", stats::GammaDistribution::create(2.0, 1.0).unwrap());
    bench("StudentT", stats::StudentTDistribution::create(5.0).unwrap());
    bench("Beta", stats::BetaDistribution::create(2.0, 5.0).unwrap());
    bench("ChiSquared", stats::ChiSquaredDistribution::create(4.0).unwrap());
    bench("LogNormal", stats::LogNormalDistribution::create(0.0, 1.0).unwrap());
    bench("Pareto", stats::ParetoDistribution::create(1.0, 2.0).unwrap());
    bench("Weibull", stats::WeibullDistribution::create(2.0, 1.0).unwrap());
    bench("Rayleigh", stats::RayleighDistribution::create(1.0).unwrap());
    bench("VonMises", stats::VonMisesDistribution::create(0.0, 2.0).unwrap());
    bench("Binomial", stats::BinomialDistribution::create(20, 0.5).unwrap());
    bench("NegBinomial", stats::NegativeBinomialDistribution::create(5.0, 0.5).unwrap());
    bench("Geometric", stats::GeometricDistribution::create(0.5).unwrap());
    bench("Laplace", stats::LaplaceDistribution::create(0.0, 1.0).unwrap());
    bench("Cauchy", stats::CauchyDistribution::create(0.0, 1.0).unwrap());
    bench("Logistic", stats::LogisticDistribution::create(0.0, 1.0).unwrap());
    bench("Gumbel", stats::GumbelDistribution::create(0.0, 1.0).unwrap());
    bench("HalfNormal", stats::HalfNormalDistribution::create(1.0).unwrap());
    bench("TruncatedNormal",
          stats::TruncatedNormalDistribution::create(0.0, 1.0, -2.0, 2.0).unwrap());
    bench("Bernoulli", stats::BernoulliDistribution::create(0.5).unwrap());
    bench("Erlang", stats::ErlangDistribution::create(2, 1.0).unwrap());
    bench("FisherF", stats::FDistribution::create(5.0, 10.0).unwrap());
    bench("InverseGamma", stats::InverseGammaDistribution::create(3.0, 2.0).unwrap());
    gPin->report(stderr, "end");
    gPin.reset();
    for (const std::string& name : gOnly) {
        if (gKnown.count(name) == 0) {
            std::fprintf(stderr, "--only: no case named %s\n", name.c_str());
            return 2;
        }
    }
    return sink == 12345.678 ? 1 : 0;
}
