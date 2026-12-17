#include "libstats/distributions/beta.h"
#include "libstats/distributions/cauchy.h"
#include "libstats/distributions/exponential.h"
#include "libstats/distributions/gamma.h"
#include "libstats/distributions/gaussian.h"
#include "libstats/distributions/laplace.h"
#include "libstats/distributions/logistic.h"
#include "libstats/distributions/lognormal.h"
#include "libstats/distributions/poisson.h"
#include "libstats/distributions/student_t.h"
#include "libstats/distributions/uniform.h"
#include "libstats/distributions/weibull.h"
#include "bench/profile_inputs.h"
#include "bench/sustained_timing.h"
#include <cstdio>
using H = stats::detail::PerformanceHint;
template <class D> void run(const char* name, const D& d) {
    std::mt19937 gen(42);
    for (std::size_t n : {8192ul, 100000ul}) {
        const auto x = profile_inputs::make(name, n, gen);
        std::vector<double> y(n);
        const H h{H::PreferredStrategy::FORCE_VECTORIZED, std::nullopt};
        const std::span<const double> xs(x); const std::span<double> ys(y);
        auto p = bench_timing::timeCellSpaced([&] { d.getProbability(xs, ys, h); }, 2000.0).median_ns / n;
        auto l = bench_timing::timeCellSpaced([&] { d.getLogProbability(xs, ys, h); }, 2000.0).median_ns / n;
        auto c = bench_timing::timeCellSpaced([&] { d.getCumulativeProbability(xs, ys, h); }, 2000.0).median_ns / n;
        std::printf("%s,%zu,%.3f,%.3f,%.3f\n", name, n, p, l, c);
    }
}
int main() {
    run("Uniform", stats::UniformDistribution::create(0.0, 1.0).unwrap());
    run("Gaussian", stats::GaussianDistribution::create(0.0, 1.0).unwrap());
    run("Exponential", stats::ExponentialDistribution::create(1.0).unwrap());
    run("Poisson", stats::PoissonDistribution::create(3.5).unwrap());
    run("Gamma", stats::GammaDistribution::create(2.0, 1.0).unwrap());
    run("LogNormal", stats::LogNormalDistribution::create(0.0, 1.0).unwrap());
    run("Weibull", stats::WeibullDistribution::create(2.0, 1.0).unwrap());
    run("Cauchy", stats::CauchyDistribution::create(0.0, 1.0).unwrap());
    run("Logistic", stats::LogisticDistribution::create(0.0, 1.0).unwrap());
    run("Laplace", stats::LaplaceDistribution::create(0.0, 1.0).unwrap());
    run("Beta", stats::BetaDistribution::create(2.0, 5.0).unwrap());
    run("StudentT", stats::StudentTDistribution::create(5.0).unwrap());
}
