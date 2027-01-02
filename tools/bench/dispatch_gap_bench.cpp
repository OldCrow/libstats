// dispatch_gap_bench: from how much work does PARALLEL pay when the pool has been idle for long? It
// measures the work figure of the tier it runs on (kParallelWorkNs); scripts/dispatch_gap_run.py
// runs it and scripts/dispatch_figure_judge.py picks the figure. dispatch_model_bench leaves 2 ms
// between calls; waking a thread costs more after 20 ms, on Windows most of all
// (docs/bench-evidence/2026-12-09-zen4-e4-chain).
//
// The candidates are six figures around a centre, by default the tier's present figure; --centre US
// sets another. Each cell is one (case, op) at the size whose work, count x the compiled cost, lies
// between two candidates or beyond the last. So enter the tier's costs before this run.
//
// The gaps are true: each strategy runs in blocks of its own, V P P V V P P V, so the pool rests
// one gap between PARALLEL calls, not three. busy2, busy20 and busy60: the caller works for 2, 20
// or 60 ms, as in sustained_timing.h, vector work last. sleep20: the caller sleeps, so its core
// cools too. The control is half of the VECTORIZED blocks; its ratio to the other half is the
// noise.
//
// Every timed call also reads its whole output, as a caller does: after PARALLEL part of it sits in
// other cores' caches, and that is a price of going parallel (F8).
//
// A column autoW holds the helpers AUTO wakes under figure W (us), through the library's own
// choice. No clock pin: spinners on the other cores would keep the package awake, which is what
// this measures. Inputs are fresh before every call. Prints the median call of each arm.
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

// Candidate figures over the centre, and how far beyond the outer ones a cell lies.
constexpr double kFactors[] = {0.70, 0.85, 1.00, 1.20, 1.45, 1.75};
constexpr double kBeyond = 1.09;
std::vector<double> gFiguresUs;  // whole microseconds, ascending
std::vector<double> gWorksUs;    // one below, one between each two figures, one above
std::vector<std::string> gOnly;
constexpr std::size_t kPool = 524288;
int gCycles = 1000;  // at most this many calls of each kind in a block
unsigned gRound = 0;
volatile double sink = 0.0;

struct Gap {
    const char* name;
    double us;
    bool sleeps;
};

// A block: `warm` untimed calls, then `calls` timed ones. After 2 ms gaps the pool takes many calls
// to settle (100 ms here); after longer ones each call starts from rest.
struct BlockGap {
    Gap gap;
    int warm;
    int calls;
};
constexpr BlockGap kBlockGaps[] = {{{"busy2", 2000.0, false}, 50, 25},
                                   {{"busy20", 20000.0, false}, 2, 10},
                                   {{"busy60", 60000.0, false}, 1, 8},
                                   {{"sleep20", 20000.0, true}, 2, 10}};
constexpr int kBlockArms[] = {0, 1, 1, 2, 2, 1, 1, 0};  // vectorized, parallel, control

void wait(const Gap& gap) {
    if (gap.sleeps) {
        std::this_thread::sleep_for(std::chrono::microseconds(static_cast<long long>(gap.us)));
        return;
    }
    bench_timing::busyGap(gap.us - bench_timing::vectorWarmUs());
    bench_timing::vectorWarm(bench_timing::vectorWarmUs());
}

// Sums `y` in four lanes, so the read costs a fraction of the cheapest kernel.
double readAll(std::span<const double> y) {
    double s[4] = {};
    for (std::size_t i = 0; i + 4 <= y.size(); i += 4)
        for (std::size_t k = 0; k < 4; ++k)
            s[k] += y[i + k];
    return s[0] + s[1] + s[2] + s[3];
}

void setFigures(double centre_us) {
    for (const double f : kFactors)
        gFiguresUs.push_back(std::round(centre_us * f));
    gWorksUs.push_back(gFiguresUs.front() / kBeyond);
    for (std::size_t i = 1; i < gFiguresUs.size(); ++i)
        gWorksUs.push_back(std::sqrt(gFiguresUs[i - 1] * gFiguresUs[i]));
    gWorksUs.push_back(gFiguresUs.back() * kBeyond);
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template <class R>
void bench(const char* name, const char* params, const R& result,
           std::initializer_list<const char*> ops) {
    if (!gOnly.empty() && std::find(gOnly.begin(), gOnly.end(), name) == gOnly.end())
        return;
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
        for (const double work : gWorksUs) {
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
                const Hint hint{strategy};
                const std::span<const double> in(x);
                const double t0 = bench_timing::nowNs();
                if (type == Op::PDF)
                    d.getProbability(in, y, hint);
                else if (type == Op::LOG_PDF)
                    d.getLogProbability(in, y, hint);
                else
                    d.getCumulativeProbability(in, y, hint);
                sink = readAll(y);
                return bench_timing::nowNs() - t0;
            };
            refill();
            const std::size_t before = threads.getSubmittedTaskCount();
            call(Preferred::FORCE_PARALLEL);
            const std::size_t helpers = threads.getSubmittedTaskCount() - before;
            std::vector<std::size_t> woken;
            for (const double figure : gFiguresUs) {
                stats::detail::setWorkFigureOverrideNs(figure * 1000.0);
                const std::size_t from = threads.getSubmittedTaskCount();
                call(Preferred::AUTO);
                woken.push_back(threads.getSubmittedTaskCount() - from);
            }
            stats::detail::setWorkFigureOverrideNs(0.0);
            for (std::size_t g = 0; g < std::size(kBlockGaps); ++g) {
                const BlockGap& b = kBlockGaps[(g + gRound) % std::size(kBlockGaps)];
                std::array<std::vector<double>, 3> ns;
                for (const int arm : kBlockArms)
                    for (int c = -std::min(b.warm, gCycles); c < std::min(b.calls, gCycles); ++c) {
                        refill();
                        wait(b.gap);
                        const double t = call(arm == 1 ? Preferred::FORCE_PARALLEL
                                                       : Preferred::FORCE_VECTORIZED);
                        if (c >= 0)
                            ns[static_cast<std::size_t>(arm)].push_back(t);
                    }
                std::printf("%s,%s,%s,%.2f,%zu,%zu,", name, params, op.data(), work, n, helpers);
                for (const std::size_t w : woken)
                    std::printf("%zu,", w);
                std::printf("%s,%.1f,%.1f,%.1f\n", b.gap.name, median(ns[0]), median(ns[1]),
                            median(ns[2]));
                std::fflush(stdout);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    double centre_us = 0.0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (i + 1 < argc && arg == "--round") {
            gRound = static_cast<unsigned>(std::strtoul(argv[++i], nullptr, 10));
        } else if (i + 1 < argc && arg == "--cycles") {
            gCycles = std::max(1, std::atoi(argv[++i]));
        } else if (i + 1 < argc && arg == "--centre") {
            centre_us = std::strtod(argv[++i], nullptr);
        } else if (i + 1 < argc && arg == "--only") {
            gOnly.emplace_back(argv[++i]);
        } else {
            std::fprintf(stderr,
                         "usage: %s [--round N] [--cycles N] [--centre US] [--only NAME]...\n",
                         argv[0]);
            return 2;
        }
    }
    stats::initialize_performance_systems();
    bench_timing::enableVectorWarm(stats::arch::supports_avx());
    const auto level = stats::arch::simd::SIMDPolicy::getBestLevel();
    setFigures(centre_us > 0.0 ? centre_us : stats::detail::kParallelWorkNs(level) / 1000.0);
    std::printf("case,params,op,work_us,n,helpers,");
    for (const double figure : gFiguresUs)
        std::printf("auto%.0f,", figure);
    std::printf("gap,vectorized_ns,parallel_ns,control_ns\n");

    using namespace stats;
    bench(
        "Gaussian", "profiled",
        GaussianDistribution::create(profile_inputs::kGaussianMean, profile_inputs::kGaussianSigma),
        {"PDF", "LogPDF", "CDF"});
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
