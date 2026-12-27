// dispatch_gap_bench: PROTOTYPE (proto/dispatch-by-work). From how much work does PARALLEL pay when
// the pool has been idle for long? dispatch_model_bench leaves 2 ms between calls; waking a thread
// costs more after 20 ms, on Windows most of all (docs/bench-evidence/2026-12-09-zen4-e4-chain).
//
// Each cell is one (case, op) at the size whose work, count x the compiled cost, is a given number
// of microseconds. Three arms take turns call by call, so a drift of the clock meets all of them:
//   vectorized   forced
//   parallel     forced, by work: no element gate, helpers at the cost of the batch's path
//   control      vectorized again; its ratio to the first is the cell's noise
// Three gaps go between the calls: busy2 and busy20 (the caller works for 2 or 20 ms, as in
// sustained_timing.h, vector work last) and sleep20 (the caller sleeps, so its core cools too).
// No clock pin: spinners on the other cores would keep the package awake, which is what this
// measures. Inputs are fresh before every call. Prints the median call of each arm.
#define LIBSTATS_FULL_INTERFACE
#include "bench_buffers.h"
#include "libstats/core/dispatch_thresholds.h"
#include "libstats/libstats.h"
#include "libstats/platform/cpu_detection.h"
#include "libstats/platform/dispatch_switch.h"
#include "libstats/platform/simd_policy.h"
#include "libstats/platform/thread_pool.h"
#include "profile_inputs.h"
#include "sustained_timing.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using Hint = stats::detail::PerformanceHint;
using Preferred = Hint::PreferredStrategy;
using Op = stats::detail::OperationType;

// Between the candidate figures (28, 30, 35 us) and on either side.
constexpr double kWorksUs[] = {29.0, 32.5, 37.5, 45.0, 55.0, 75.0};
constexpr std::size_t kPool = 524288;
constexpr int kWarmCycles = 4;
int gCycles = 40;
unsigned gRound = 0;
volatile double sink = 0.0;

struct Gap {
    const char* name;
    double us;
    bool sleeps;
};
constexpr Gap kGaps[] = {
    {"busy2", 2000.0, false}, {"busy20", 20000.0, false}, {"sleep20", 20000.0, true}};

void wait(const Gap& gap) {
    if (gap.sleeps) {
        std::this_thread::sleep_for(std::chrono::microseconds(static_cast<long long>(gap.us)));
        return;
    }
    bench_timing::busyGap(gap.us - bench_timing::vectorWarmUs());
    bench_timing::vectorWarm(bench_timing::vectorWarmUs());
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template <class R>
void bench(const char* name, const char* params, const R& result,
           std::initializer_list<const char*> ops) {
    const auto& d = result.unwrap();
    std::mt19937 gen(42);
    std::vector<double> pool;
    if (std::string_view(params) == "profiled") {
        pool = profile_inputs::make(name, kPool, gen);
    } else {
        std::uniform_real_distribution<double> u(0.001, 0.999);
        pool.resize(kPool);
        for (std::size_t i = 0; i < kPool; ++i)
            pool[i] = i < 65536 ? d.getQuantile(u(gen)) : pool[gen() % 65536];
    }
    stats::ThreadPool& threads = stats::ParallelUtils::getGlobalThreadPool();
    const auto level = stats::arch::simd::SIMDPolicy::getBestLevel();
    for (const std::string_view op : ops) {
        const Op type = op == "PDF" ? Op::PDF : op == "LogPDF" ? Op::LOG_PDF : Op::CDF;
        const double cost =
            stats::detail::getPathCostNs(level, stats::detail::costKeyOf(d, type), type);
        for (const double work : kWorksUs) {
            // Rounded up, so the batch never falls below the work it stands for.
            const auto n = static_cast<std::size_t>(std::ceil(work * 1000.0 / cost));
            if (n > kPool)
                continue;
            bench_buffers::InOut buffers(n);
            const std::span<double> x = buffers.in();
            const std::span<double> y = buffers.out();
            std::size_t at = 0;
            const auto refill = [&] {
                if (at + n > kPool)
                    at = 0;
                std::copy_n(pool.begin() + static_cast<std::ptrdiff_t>(at), n, x.begin());
                at += n;
            };
            const auto call = [&](Preferred strategy) {
                const Hint hint{strategy, std::nullopt};
                const std::span<const double> in(x);
                const double t0 = bench_timing::nowNs();
                if (type == Op::PDF)
                    d.getProbability(in, y, hint);
                else if (type == Op::LOG_PDF)
                    d.getLogProbability(in, y, hint);
                else
                    d.getCumulativeProbability(in, y, hint);
                const double ns = bench_timing::nowNs() - t0;
                sink = sink + y[n / 2];
                return ns;
            };
            refill();
            const std::size_t before = threads.getSubmittedTaskCount();
            call(Preferred::FORCE_PARALLEL);
            const std::size_t helpers = threads.getSubmittedTaskCount() - before;
            for (std::size_t g = 0; g < std::size(kGaps); ++g) {
                const Gap& gap = kGaps[(g + gRound) % std::size(kGaps)];
                std::array<std::vector<double>, 3> ns;  // vectorized, parallel, control
                for (int c = -kWarmCycles; c < gCycles; ++c)
                    for (std::size_t k = 0; k < 3; ++k) {
                        // Forwards, then backwards: each serial arm follows PARALLEL equally often.
                        const std::size_t arm = (c & 1) != 0 ? 2 - k : k;
                        refill();
                        wait(gap);
                        const double t = call(arm == 1 ? Preferred::FORCE_PARALLEL
                                                       : Preferred::FORCE_VECTORIZED);
                        if (c >= 0)
                            ns[arm].push_back(t);
                    }
                std::printf("%s,%s,%s,%.1f,%zu,%zu,%s,%.1f,%.1f,%.1f\n", name, params, op.data(),
                            work, n, helpers, gap.name, median(ns[0]), median(ns[1]),
                            median(ns[2]));
                std::fflush(stdout);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (i + 1 < argc && arg == "--round") {
            gRound = static_cast<unsigned>(std::strtoul(argv[++i], nullptr, 10));
        } else if (i + 1 < argc && arg == "--cycles") {
            gCycles = std::max(1, std::atoi(argv[++i]));
        } else {
            std::fprintf(stderr, "usage: %s [--round N] [--cycles N]\n", argv[0]);
            return 2;
        }
    }
    stats::initialize_performance_systems();
    stats::detail::setDispatchByWork(true);
    bench_timing::enableVectorWarm(stats::arch::supports_avx());
    std::printf("case,params,op,work_us,n,helpers,gap,vectorized_ns,parallel_ns,control_ns\n");

    using namespace stats;
    bench("Gaussian", "profiled", GaussianDistribution::create(0.0, 1.0), {"PDF", "LogPDF", "CDF"});
    bench("Exponential", "profiled", ExponentialDistribution::create(1.0), {"LogPDF", "CDF"});
    bench("LogNormal", "profiled", LogNormalDistribution::create(0.0, 1.0),
          {"PDF", "LogPDF", "CDF"});
    bench("Weibull", "profiled", WeibullDistribution::create(2.0, 1.0), {"PDF"});
    bench("Rayleigh", "profiled", RayleighDistribution::create(1.0), {"CDF"});
    bench("Laplace", "profiled", LaplaceDistribution::create(0.0, 1.0), {"CDF"});
    bench("Cauchy", "profiled", CauchyDistribution::create(0.0, 1.0), {"PDF", "CDF"});
    bench("Logistic", "profiled", LogisticDistribution::create(0.0, 1.0), {"PDF"});
    bench("VonMises", "profiled", VonMisesDistribution::create(0.0, 2.0), {"PDF"});
    bench("TruncatedNormal", "profiled", TruncatedNormalDistribution::create(0.0, 1.0, -2.0, 2.0),
          {"CDF"});
    bench("Gamma", "profiled", GammaDistribution::create(2.0, 1.0), {"PDF", "CDF"});
    bench("StudentT", "profiled", StudentTDistribution::create(5.0), {"LogPDF", "CDF"});
    bench("Beta", "profiled", BetaDistribution::create(2.0, 5.0), {"PDF"});
    bench("FisherF", "profiled", FDistribution::create(5.0, 10.0), {"PDF"});
    bench("Poisson", "profiled", PoissonDistribution::create(3.5), {"PDF", "LogPDF"});
    bench("Binomial", "profiled", BinomialDistribution::create(20, 0.5), {"PDF"});
    bench("NegBinomial", "profiled", NegativeBinomialDistribution::create(5.0, 0.5), {"LogPDF"});
    bench("Bernoulli", "profiled", BernoulliDistribution::create(0.5), {"PDF"});
    bench("Geometric", "profiled", GeometricDistribution::create(0.5), {"PDF"});
    bench("Gamma", "100;1", GammaDistribution::create(100.0, 1.0), {"PDF"});
    return 0;
}
