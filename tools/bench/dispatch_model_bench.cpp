// dispatch_model_bench: PROTOTYPE (proto/dispatch-by-work). Does AUTO choose better by work
// (count x cost per element against one figure) than by the crossover table?
//
// One program holds both rules and switches between them per cell (dispatch_switch.h), so both are
// timed in one process on the same buffers. Four arms per (case, op, n):
//   vectorized   forced
//   parallel     forced, by work: no element gate, helpers at the cost of the batch's path
//   auto-table   AUTO by the table derived from Z's spaced bundle, with today's element gate
//   auto-work    AUTO by work
// `helpers` is what one untimed call woke; 0 means the call stayed on one thread.
//
// Timing is spaced-v3 (sustained_timing.h): a 2 ms gap of serial work, new inputs in each gap, the
// median call. The profiled parameters take the profiler's inputs; the others draw from the
// distribution itself, as a caller's data would. --round N turns the arm order, so that no arm
// always follows the same one.
#define LIBSTATS_FULL_INTERFACE
#include "bench_buffers.h"
#include "libstats/libstats.h"
#include "libstats/platform/cpu_detection.h"
#include "libstats/platform/dispatch_switch.h"
#include "libstats/platform/thread_pool.h"
#include "profile_inputs.h"
#include "sustained_timing.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using Hint = stats::detail::PerformanceHint;
using Preferred = Hint::PreferredStrategy;
using In = std::span<const double>;
using Out = std::span<double>;

constexpr double kGapUs = 2000.0;
constexpr std::size_t kPool = 524288;  // distinct inputs, cycled through
constexpr std::size_t kDrawn = 65536;  // quantile calls behind an "own" pool
std::vector<std::size_t> gSizes = {128,   512,   1024,  2048,  3072,   4096,   6144,  8192,
                                   12288, 16384, 25000, 50000, 100000, 200000, 400000};
std::set<std::string> gOnly;
unsigned gRound = 0;
volatile double sink = 0.0;
std::unique_ptr<bench_timing::ClockPin> gPin;

struct Arm {
    const char* name;
    Preferred strategy;
    bool by_work;
};
constexpr Arm kArms[] = {{"vectorized", Preferred::FORCE_VECTORIZED, true},
                         {"parallel", Preferred::FORCE_PARALLEL, true},
                         {"auto-table", Preferred::AUTO, false},
                         {"auto-work", Preferred::AUTO, true}};
constexpr std::size_t kArmCount = std::size(kArms);

unsigned spinners() {
#if defined(__x86_64__) || defined(_M_X64)
    const unsigned physical = stats::arch::get_physical_core_count();
    return physical > 1 ? physical - 1 : 0;
#else
    return 0;
#endif
}

template <class R>
void bench(const char* name, const char* params, bool profiled, const R& result) {
    if (!gOnly.empty() && gOnly.count(name) == 0)
        return;
    const auto& d = result.unwrap();
    std::mt19937 gen(42);
    std::vector<double> pool;
    if (profiled) {
        pool = profile_inputs::make(name, kPool, gen);
    } else {
        std::uniform_real_distribution<double> u(0.001, 0.999);
        std::vector<double> drawn(kDrawn);
        for (double& v : drawn)
            v = d.getQuantile(u(gen));
        std::uniform_int_distribution<std::size_t> pick(0, kDrawn - 1);
        pool.resize(kPool);
        for (double& v : pool)
            v = drawn[pick(gen)];
    }
    stats::ThreadPool& threads = stats::ParallelUtils::getGlobalThreadPool();
    for (const std::size_t n : gSizes)
        for (const char* op : {"PDF", "LogPDF", "CDF"})
            for (std::size_t k = 0; k < kArmCount; ++k) {
                const Arm& arm = kArms[(k + gRound) % kArmCount];
                stats::detail::setDispatchByWork(arm.by_work);
                bench_buffers::InOut buffers(n);
                const Out x = buffers.in();
                const Out y = buffers.out();
                std::size_t at = 0;
                const auto refill = [&] {
                    if (at + n > kPool)
                        at = 0;
                    std::copy_n(pool.begin() + static_cast<std::ptrdiff_t>(at), n, x.begin());
                    at += n;
                };
                refill();
                const Hint hint{arm.strategy, std::nullopt};
                const auto call = [&] {
                    if (op[0] == 'P')
                        d.getProbability(In(x), y, hint);
                    else if (op[0] == 'L')
                        d.getLogProbability(In(x), y, hint);
                    else
                        d.getCumulativeProbability(In(x), y, hint);
                    sink = sink + y[n / 2];
                };
                const std::size_t before = threads.getSubmittedTaskCount();
                call();
                const std::size_t helpers = threads.getSubmittedTaskCount() - before;
                const auto t = gPin->time(helpers == 0, [&] {
                    return bench_timing::timeCellSpaced(call, kGapUs,
                                                        bench_timing::cellBudgetFromEnv(), refill);
                });
                std::printf("%s,%s,%s,%zu,%s,%zu,%.2f,%.2f,%.5f,%.5f\n", name, params, op, n,
                            arm.name, helpers, t.median_ns, t.min_ns, t.ref_step_ns,
                            t.tput_step_ns);
                std::fflush(stdout);
            }
}

std::vector<std::string> split(const std::string& list) {
    std::vector<std::string> out;
    for (std::size_t pos = 0; pos <= list.size();) {
        const std::size_t comma = std::min(list.find(',', pos), list.size());
        if (comma > pos)
            out.push_back(list.substr(pos, comma - pos));
        pos = comma + 1;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (i + 1 < argc && arg == "--round") {
            gRound = static_cast<unsigned>(std::strtoul(argv[++i], nullptr, 10));
        } else if (i + 1 < argc && arg == "--only") {
            for (const std::string& name : split(argv[++i]))
                gOnly.insert(name);
        } else if (i + 1 < argc && arg == "--sizes") {
            gSizes.clear();
            for (const std::string& n : split(argv[++i]))
                gSizes.push_back(std::strtoul(n.c_str(), nullptr, 10));
        } else {
            std::fprintf(stderr, "usage: %s [--round N] [--only NAME[,NAME]] [--sizes N[,N]]\n",
                         argv[0]);
            return 2;
        }
    }
    for (const std::size_t n : gSizes)
        if (n < 2 || n > kPool)
            return 2;
    stats::initialize_performance_systems();
    bench_timing::enableVectorWarm(stats::arch::supports_avx());
    bench_timing::reportGap(stderr, kGapUs, true);
    gPin = std::make_unique<bench_timing::ClockPin>(bench_timing::pinSpinnersFromEnv(spinners()));
    gPin->report(stderr, "start");
    std::printf("case,params,op,n,arm,helpers,ns,min_ns,ref_step_ns,tput_step_ns\n");

    using namespace stats;
    // The profiler's parameters (table_ab_bench.cpp).
    bench("Uniform", "profiled", true, UniformDistribution::create(0.0, 1.0));
    bench("Gaussian", "profiled", true, GaussianDistribution::create(0.0, 1.0));
    bench("Exponential", "profiled", true, ExponentialDistribution::create(1.0));
    bench("Discrete", "profiled", true, DiscreteDistribution::create(0, 10));
    bench("Poisson", "profiled", true, PoissonDistribution::create(3.5));
    bench("Gamma", "profiled", true, GammaDistribution::create(2.0, 1.0));
    bench("StudentT", "profiled", true, StudentTDistribution::create(5.0));
    bench("Beta", "profiled", true, BetaDistribution::create(2.0, 5.0));
    bench("ChiSquared", "profiled", true, ChiSquaredDistribution::create(4.0));
    bench("LogNormal", "profiled", true, LogNormalDistribution::create(0.0, 1.0));
    bench("Pareto", "profiled", true, ParetoDistribution::create(1.0, 2.0));
    bench("Weibull", "profiled", true, WeibullDistribution::create(2.0, 1.0));
    bench("Rayleigh", "profiled", true, RayleighDistribution::create(1.0));
    bench("VonMises", "profiled", true, VonMisesDistribution::create(0.0, 2.0));
    bench("Binomial", "profiled", true, BinomialDistribution::create(20, 0.5));
    bench("NegBinomial", "profiled", true, NegativeBinomialDistribution::create(5.0, 0.5));
    bench("Geometric", "profiled", true, GeometricDistribution::create(0.5));
    bench("Laplace", "profiled", true, LaplaceDistribution::create(0.0, 1.0));
    bench("Cauchy", "profiled", true, CauchyDistribution::create(0.0, 1.0));
    bench("Logistic", "profiled", true, LogisticDistribution::create(0.0, 1.0));
    bench("Gumbel", "profiled", true, GumbelDistribution::create(0.0, 1.0));
    bench("HalfNormal", "profiled", true, HalfNormalDistribution::create(1.0));
    bench("TruncatedNormal", "profiled", true,
          TruncatedNormalDistribution::create(0.0, 1.0, -2.0, 2.0));
    bench("Bernoulli", "profiled", true, BernoulliDistribution::create(0.5));
    bench("Erlang", "profiled", true, ErlangDistribution::create(2, 1.0));
    bench("FisherF", "profiled", true, FDistribution::create(5.0, 10.0));
    bench("InverseGamma", "profiled", true, InverseGammaDistribution::create(3.0, 2.0));
    // Parameters whose cost the profiled row gets wrong (#353), and three away from the points
    // the second costs were measured at, on either side of the switch.
    bench("Gamma", "100;1", false, GammaDistribution::create(100.0, 1.0));
    bench("Gamma", "15;1", false, GammaDistribution::create(15.0, 1.0));
    bench("Gamma", "30;1", false, GammaDistribution::create(30.0, 1.0));
    bench("ChiSquared", "200", false, ChiSquaredDistribution::create(200.0));
    bench("Beta", "50;50", false, BetaDistribution::create(50.0, 50.0));
    bench("StudentT", "100", false, StudentTDistribution::create(100.0));
    bench("FisherF", "100;200", false, FDistribution::create(100.0, 200.0));
    bench("InverseGamma", "50;60", false, InverseGammaDistribution::create(50.0, 60.0));
    bench("Poisson", "50", false, PoissonDistribution::create(50.0));
    bench("Binomial", "1;0.5", false, BinomialDistribution::create(1, 0.5));
    bench("Binomial", "5;0.5", false, BinomialDistribution::create(5, 0.5));
    bench("NegBinomial", "1;0.5", false, NegativeBinomialDistribution::create(1.0, 0.5));
    bench("NegBinomial", "100;0.5", false, NegativeBinomialDistribution::create(100.0, 0.5));
    bench("Geometric", "0.01", false, GeometricDistribution::create(0.01));
    gPin->report(stderr, "end");
    gPin.reset();
    return 0;
}
