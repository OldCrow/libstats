// table_ab_bench: AUTO against forced VECTORIZED and PARALLEL for every distribution's batch
// pdf/logpdf/cdf at sizes straddling the dispatch-table thresholds. Built against two trees that
// differ only in dispatch_thresholds.h, run back to back, it shows per (distribution, op, n)
// whether AUTO under each table reaches the best forced strategy (PLAN.md R8, the 2026-10-14 row
// proposal). Parameters and input ranges follow tools/strategy_profile.cpp, so the rows map onto
// the R8 bundles.
//
// Timing (#320): each cell runs its own work for 0.15 s, then is timed for at least 0.25 s.
// Back to back (--gap-us 0, the default) it is timed in blocks and reports the fastest block
// (sustained_timing.h). Spaced (--gap-us N > 0, v3.0.0's regime: 2000, as the capture script
// passes to strategy_profile) each call is followed by N us of serial work on the calling thread,
// only the call is timed, and the median call is reported, as strategy_profile reports it.
//
// Sizes: strategy_profile's 28-size grid (64 to 500,000; --large adds 750k to 2M), so every value
// a derivation can propose is a timed size. --only NAME[,NAME...] runs those cases (the CSV names
// below); the inputs do not depend on it or on --large.
//
// Build (T = a tree with build-release/libstats.a; corvus fetched, Highway from the system):
//   clang++ -std=c++20 -O2 -DNDEBUG -I$T/include -I$T/build-release/generated -Itools \
//     tools/bench/table_ab_bench.cpp $T/build-release/libstats.a \
//     $T/build-release/_deps/corvus-build/libcorvus.a -L<libhwy dir> -lhwy -lhwy_contrib \
//     -lpthread -o table_ab_<tag>
// scripts/table_ab_run.sh builds both binaries this way.
// Run: table_ab_old --gap-us 2000 > old.csv; table_ab_new --gap-us 2000 > new.csv
// (columns case,op,n,strategy,ns_per_element,gap_us; scripts/table_ab_judge.py reads them).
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
#include "sustained_timing.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace {

using Strategy = stats::detail::PerformanceHint::PreferredStrategy;

volatile double sink = 0.0;
constexpr double kPi = 3.14159265358979323846;
// tools/strategy_profile.cpp's grid (initialize_batch_sizes), and its --large extension.
std::vector<std::size_t> gSizes = {64,     128,    256,    512,    1024,   2048,   3072,
                                   4096,   5120,   6144,   7168,   8192,   10000,  10240,
                                   12288,  16384,  20480,  25000,  32768,  50000,  75000,
                                   100000, 150000, 200000, 250000, 300000, 400000, 500000};
constexpr std::size_t kLargeSizes[] = {750000, 1000000, 1500000, 2000000};
constexpr std::size_t kInputLength = 2000000;  // the largest size; inputs never depend on flags

double gGapUs = 0.0;
std::set<std::string> gOnly;
std::set<std::string> gKnown;  // every case name, to refuse an --only name that matches none

template <class F>
double nsPer(std::size_t n, F&& f) {
    const double ns = gGapUs > 0.0 ? bench_timing::timeCellSpaced(f, gGapUs).median_ns
                                   : bench_timing::timeCell(f).min_ns;
    return ns / static_cast<double>(n);
}

void row(const char* name, const char* op, std::size_t n, const char* strategy, double ns) {
    std::printf("%s,%s,%zu,%s,%.2f,%.0f\n", name, op, n, strategy, ns, gGapUs);
    std::fflush(stdout);
}

struct Forced {
    const char* name;
    Strategy strategy;
};
constexpr Forced kStrategies[] = {{"auto", Strategy::AUTO},
                                  {"vectorized", Strategy::FORCE_VECTORIZED},
                                  {"parallel", Strategy::FORCE_PARALLEL}};

std::mt19937_64 rng(42);

std::vector<double> uniformInputs(double lo, double hi, bool integer) {
    std::uniform_real_distribution<double> u(lo, hi);
    std::vector<double> x(kInputLength);
    for (auto& v : x)
        v = integer ? std::round(u(rng)) : u(rng);
    return x;
}

template <class D>
void bench(const char* name, const D& d, const std::vector<double>& x) {
    gKnown.insert(name);
    if (!gOnly.empty() && gOnly.count(name) == 0)
        return;
    std::vector<double> y(x.size());
    for (std::size_t n : gSizes) {
        const std::span<const double> xs(x.data(), n);
        const std::span<double> ys(y.data(), n);
        for (const Forced& f : kStrategies) {
            const stats::detail::PerformanceHint hint{f.strategy, std::nullopt};
            row(name, "pdf", n, f.name, nsPer(n, [&] {
                    d.getProbability(xs, ys, hint);
                    sink = sink + y[n / 2];
                }));
            row(name, "logpdf", n, f.name, nsPer(n, [&] {
                    d.getLogProbability(xs, ys, hint);
                    sink = sink + y[n / 2];
                }));
            row(name, "cdf", n, f.name, nsPer(n, [&] {
                    d.getCumulativeProbability(xs, ys, hint);
                    sink = sink + y[n / 2];
                }));
        }
    }
}

}  // namespace

int usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s [--gap-us N] [--large] [--only NAME[,NAME...]]\n"
                 "  --gap-us N  serial work after each call, whole us (0 = back to back, default;\n"
                 "              2000 = v3.0.0's spaced regime)\n"
                 "  --large     add 750k, 1M, 1.5M and 2M to the 28-size grid\n"
                 "  --only      run only these cases (CSV names, e.g. Gaussian,LogNormal)\n",
                 argv0);
    return 2;
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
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
    std::printf("case,op,n,strategy,ns_per_element,gap_us\n");
    bench("Uniform", stats::UniformDistribution::create(0.0, 1.0).unwrap(),
          uniformInputs(-0.5, 1.5, false));
    bench("Gaussian", stats::GaussianDistribution::create(0.0, 1.0).unwrap(),
          uniformInputs(-4.0, 4.0, false));
    bench("Exponential", stats::ExponentialDistribution::create(1.0).unwrap(),
          uniformInputs(0.0, 6.0, false));
    bench("Discrete", stats::DiscreteDistribution::create(0, 10).unwrap(),
          uniformInputs(0.0, 10.0, true));
    bench("Poisson", stats::PoissonDistribution::create(3.5).unwrap(),
          uniformInputs(0.0, 12.0, true));
    bench("Gamma", stats::GammaDistribution::create(2.0, 1.0).unwrap(),
          uniformInputs(0.05, 8.0, false));
    bench("StudentT", stats::StudentTDistribution::create(5.0).unwrap(),
          uniformInputs(-6.0, 6.0, false));
    bench("Beta", stats::BetaDistribution::create(2.0, 5.0).unwrap(),
          uniformInputs(-0.1, 1.1, false));
    bench("ChiSquared", stats::ChiSquaredDistribution::create(4.0).unwrap(),
          uniformInputs(0.05, 14.0, false));
    bench("LogNormal", stats::LogNormalDistribution::create(0.0, 1.0).unwrap(),
          uniformInputs(0.05, 8.0, false));
    bench("Pareto", stats::ParetoDistribution::create(1.0, 2.0).unwrap(),
          uniformInputs(1.0, 10.0, false));
    bench("Weibull", stats::WeibullDistribution::create(2.0, 1.0).unwrap(),
          uniformInputs(0.0, 3.0, false));
    bench("Rayleigh", stats::RayleighDistribution::create(1.0).unwrap(),
          uniformInputs(0.0, 4.0, false));
    bench("VonMises", stats::VonMisesDistribution::create(0.0, 2.0).unwrap(),
          uniformInputs(-kPi, kPi, false));
    bench("Binomial", stats::BinomialDistribution::create(20, 0.5).unwrap(),
          uniformInputs(0.0, 20.0, true));
    bench("NegBinomial", stats::NegativeBinomialDistribution::create(5.0, 0.5).unwrap(),
          uniformInputs(0.0, 25.0, true));
    bench("Geometric", stats::GeometricDistribution::create(0.5).unwrap(),
          uniformInputs(0.0, 10.0, true));
    bench("Laplace", stats::LaplaceDistribution::create(0.0, 1.0).unwrap(),
          uniformInputs(-5.0, 5.0, false));
    bench("Cauchy", stats::CauchyDistribution::create(0.0, 1.0).unwrap(),
          uniformInputs(-10.0, 10.0, false));
    bench("Logistic", stats::LogisticDistribution::create(0.0, 1.0).unwrap(),
          uniformInputs(-10.0, 10.0, false));
    bench("Gumbel", stats::GumbelDistribution::create(0.0, 1.0).unwrap(),
          uniformInputs(-3.0, 10.0, false));
    bench("HalfNormal", stats::HalfNormalDistribution::create(1.0).unwrap(),
          uniformInputs(0.0, 4.0, false));
    bench("TruncatedNormal",
          stats::TruncatedNormalDistribution::create(0.0, 1.0, -2.0, 2.0).unwrap(),
          uniformInputs(-2.5, 2.5, false));
    bench("Bernoulli", stats::BernoulliDistribution::create(0.5).unwrap(),
          uniformInputs(0.0, 1.0, true));
    bench("Erlang", stats::ErlangDistribution::create(2, 1.0).unwrap(),
          uniformInputs(0.05, 8.0, false));
    bench("FisherF", stats::FDistribution::create(5.0, 10.0).unwrap(),
          uniformInputs(0.0, 5.0, false));
    bench("InverseGamma", stats::InverseGammaDistribution::create(3.0, 2.0).unwrap(),
          uniformInputs(0.05, 4.0, false));
    for (const std::string& name : gOnly) {
        if (gKnown.count(name) == 0) {
            std::fprintf(stderr, "--only: no case named %s\n", name.c_str());
            return 2;
        }
    }
    return sink == 12345.678 ? 1 : 0;
}
