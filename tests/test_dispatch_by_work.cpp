// AUTO goes parallel by count x cost per element, at the cost of the code path the parameters take,
// with no element gate.
#define LIBSTATS_FULL_INTERFACE
#include "libstats/core/dispatch_thresholds.h"
#include "libstats/libstats.h"
#include "libstats/platform/dispatch_switch.h"
#include "libstats/platform/thread_pool.h"

#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include <random>
#include <span>
#include <string>
#include <vector>

using namespace stats;
using detail::DistributionType;
using detail::OperationType;
using Preferred = detail::PerformanceHint::PreferredStrategy;

namespace {

const auto kLevel = arch::simd::SIMDPolicy::getBestLevel();

class DispatchByWork : public ::testing::Test {
   protected:
    void SetUp() override {
        before_ = detail::dispatchByWork();
        detail::setDispatchByWork(true);
    }
    void TearDown() override {
        detail::setDispatchByWork(before_);
        detail::setWorkFigureOverrideNs(0.0);
    }
    bool before_ = true;
};

template <class D>
void expectKey(const D& d, OperationType op, DistributionType row, bool large, const char* what) {
    const detail::CostKey key = detail::costKeyOf(d, op);
    EXPECT_EQ(key.row, row) << what;
    EXPECT_EQ(key.large, large) << what;
}

/// Helpers one batch wakes.
template <class D>
std::size_t helpersFor(const D& d, std::size_t n, Preferred strategy) {
    std::vector<double> x(n, 1.0), y(n);
    ThreadPool& pool = ParallelUtils::getGlobalThreadPool();
    const std::size_t before = pool.getSubmittedTaskCount();
    d.getCumulativeProbability(std::span<const double>(x), std::span<double>(y),
                               detail::PerformanceHint{strategy, std::nullopt});
    return pool.getSubmittedTaskCount() - before;
}

/// PARALLEL gives VECTORIZED's bits at sizes on both sides of the element gate it no longer has.
template <class D>
void expectSameBits(const D& d, const std::string& what) {
    std::mt19937 gen(7);
    for (const std::size_t n : {512u, 1000u, 1537u, 4095u, 8191u, 8193u}) {
        std::vector<double> x(n), a(n), b(n);
        for (double& v : x)
            v = d.sample(gen);
        const std::span<const double> in(x);
        const detail::PerformanceHint vec{Preferred::FORCE_VECTORIZED, std::nullopt};
        for (const Preferred s : {Preferred::FORCE_PARALLEL, Preferred::AUTO}) {
            const detail::PerformanceHint hint{s, std::nullopt};
            d.getProbability(in, std::span<double>(a), vec);
            d.getProbability(in, std::span<double>(b), hint);
            EXPECT_EQ(0, std::memcmp(a.data(), b.data(), n * sizeof(double)))
                << what << " pdf " << n;
            d.getLogProbability(in, std::span<double>(a), vec);
            d.getLogProbability(in, std::span<double>(b), hint);
            EXPECT_EQ(0, std::memcmp(a.data(), b.data(), n * sizeof(double)))
                << what << " logpdf " << n;
            d.getCumulativeProbability(in, std::span<double>(a), vec);
            d.getCumulativeProbability(in, std::span<double>(b), hint);
            EXPECT_EQ(0, std::memcmp(a.data(), b.data(), n * sizeof(double)))
                << what << " cdf " << n;
        }
    }
}

}  // namespace

TEST_F(DispatchByWork, ParametersPickTheCostPath) {
    const auto pdf = OperationType::PDF;
    const auto cdf = OperationType::CDF;
    using T = DistributionType;
    // Gamma's and Beta's densities change kernel at the Stirling switch, their CDFs at 20 (#314).
    expectKey(GammaDistribution::create(7.9, 1.0).unwrap(), pdf, T::GAMMA, false, "gamma 7.9");
    expectKey(GammaDistribution::create(8.0, 1.0).unwrap(), pdf, T::GAMMA, true, "gamma 8");
    expectKey(GammaDistribution::create(19.9, 1.0).unwrap(), cdf, T::GAMMA, false, "gamma 19.9");
    expectKey(GammaDistribution::create(20.0, 1.0).unwrap(), cdf, T::GAMMA, true, "gamma 20");
    expectKey(BetaDistribution::create(50.0, 4.0).unwrap(), pdf, T::BETA, false, "beta 50,4");
    expectKey(BetaDistribution::create(50.0, 5.0).unwrap(), pdf, T::BETA, true, "beta 50,5");
    expectKey(BetaDistribution::create(50.0, 19.0).unwrap(), cdf, T::BETA, false, "beta 50,19");
    expectKey(BetaDistribution::create(50.0, 20.0).unwrap(), cdf, T::BETA, true, "beta 50,20");
    expectKey(PoissonDistribution::create(19.5).unwrap(), pdf, T::POISSON, false, "poisson 19.5");
    expectKey(PoissonDistribution::create(20.0).unwrap(), pdf, T::POISSON, true, "poisson 20");
    expectKey(StudentTDistribution::create(31.0).unwrap(), pdf, T::STUDENT_T, false, "t 31");
    expectKey(StudentTDistribution::create(31.5).unwrap(), pdf, T::STUDENT_T, true, "t 31.5");
    expectKey(FDistribution::create(12.0, 10.0).unwrap(), pdf, T::FISHER_F, false, "f 12,10");
    expectKey(FDistribution::create(20.0, 16.0).unwrap(), pdf, T::FISHER_F, true, "f 20,16");
    expectKey(FDistribution::create(40.0, 39.0).unwrap(), cdf, T::FISHER_F, false, "f 40,39");
    expectKey(FDistribution::create(40.0, 40.0).unwrap(), cdf, T::FISHER_F, true, "f 40,40");
    expectKey(InverseGammaDistribution::create(8.0, 2.0).unwrap(), pdf, T::INVERSE_GAMMA, true,
              "inverse gamma 8");
    expectKey(InverseGammaDistribution::create(8.0, 2.0).unwrap(), cdf, T::INVERSE_GAMMA, false,
              "inverse gamma 8 cdf");
    expectKey(InverseGammaDistribution::create(20.0, 2.0).unwrap(), cdf, T::INVERSE_GAMMA, true,
              "inverse gamma 20");
    expectKey(BinomialDistribution::create(1, 0.5).unwrap(), cdf, T::BERNOULLI, false, "n 1 cdf");
    expectKey(BinomialDistribution::create(2, 0.5).unwrap(), cdf, T::BINOMIAL, false, "n 2 cdf");
    expectKey(BinomialDistribution::create(19, 0.5).unwrap(), pdf, T::BERNOULLI, false, "n 19");
    expectKey(BinomialDistribution::create(20, 0.5).unwrap(), pdf, T::BINOMIAL, false, "n 20");
    expectKey(NegativeBinomialDistribution::create(1.0, 0.5).unwrap(), cdf, T::GEOMETRIC, false,
              "r 1");
    expectKey(NegativeBinomialDistribution::create(20.0, 0.5).unwrap(), pdf, T::NEGATIVE_BINOMIAL,
              true, "r 20");
    expectKey(GaussianDistribution::create(0.0, 1.0).unwrap(), pdf, T::GAUSSIAN, false, "gaussian");
}

TEST_F(DispatchByWork, EveryRowAndPathHasACost) {
    for (std::size_t i = 0; i < detail::kDistributionTypeCount; ++i)
        for (const auto op : {OperationType::PDF, OperationType::LOG_PDF, OperationType::CDF})
            for (const bool large : {false, true})
                EXPECT_GT(
                    detail::getPathCostNs(kLevel, {static_cast<DistributionType>(i), large}, op),
                    0.0)
                    << i;
}

TEST_F(DispatchByWork, ChoosesParallelFromTheWorkFigure) {
    const detail::PerformanceDispatcher dispatcher;
    const auto& system = detail::SystemCapabilities::current();
    for (const bool large : {false, true}) {
        const detail::CostKey key{DistributionType::GAMMA, large};
        const double cost = detail::getPathCostNs(kLevel, key, OperationType::LOG_PDF);
        const auto n =
            static_cast<std::size_t>(std::ceil(detail::kParallelWorkNs(kLevel) / cost)) + 1;
        EXPECT_EQ(dispatcher.selectByWork(n, key, OperationType::LOG_PDF, system),
                  detail::Strategy::PARALLEL);
        EXPECT_EQ(dispatcher.selectByWork(n - 2, key, OperationType::LOG_PDF, system),
                  detail::Strategy::VECTORIZED);
    }
}

TEST_F(DispatchByWork, TheOverrideMovesTheWorkFigure) {
    const detail::PerformanceDispatcher dispatcher;
    const auto& system = detail::SystemCapabilities::current();
    const detail::CostKey key{DistributionType::GAMMA, false};
    const double cost = detail::getPathCostNs(kLevel, key, OperationType::LOG_PDF);
    const auto n =
        static_cast<std::size_t>(std::ceil(0.9 * detail::kParallelWorkNs(kLevel) / cost));
    const auto choice = [&] {
        return dispatcher.selectByWork(n, key, OperationType::LOG_PDF, system);
    };
    EXPECT_EQ(choice(), detail::Strategy::VECTORIZED);
    detail::setWorkFigureOverrideNs(0.8 * detail::kParallelWorkNs(kLevel));
    EXPECT_EQ(choice(), detail::Strategy::PARALLEL);
    detail::setWorkFigureOverrideNs(0.0);
    EXPECT_EQ(choice(), detail::Strategy::VECTORIZED);
}

TEST_F(DispatchByWork, DearBatchBelowTheElementGateWakesHelpers) {
    if (ThreadPool::getOptimalThreadCount() < 2)
        GTEST_SKIP() << "one thread";
    const auto gamma = GammaDistribution::create(2.0, 1.0).unwrap();
    const std::size_t n = 1408;
    ASSERT_LT(n, arch::get_min_elements_for_parallel());
    EXPECT_GT(helpersFor(gamma, n, Preferred::AUTO), 0u);
    EXPECT_GT(helpersFor(gamma, n, Preferred::FORCE_PARALLEL), 0u);
    // By table the gate still holds.
    detail::setDispatchByWork(false);
    EXPECT_EQ(helpersFor(gamma, n, Preferred::AUTO), 0u);
    EXPECT_EQ(helpersFor(gamma, n, Preferred::FORCE_PARALLEL), 0u);
    // A cheap batch of the same size stays on the caller by work too.
    detail::setDispatchByWork(true);
    EXPECT_EQ(helpersFor(UniformDistribution::create(0.0, 2.0).unwrap(), n, Preferred::AUTO), 0u);
}

TEST_F(DispatchByWork, ParallelGivesTheVectorizedBitsAtEverySize) {
    expectSameBits(GammaDistribution::create(2.0, 1.0).unwrap(), "gamma 2");
    expectSameBits(GammaDistribution::create(100.0, 1.0).unwrap(), "gamma 100");
    expectSameBits(BetaDistribution::create(50.0, 50.0).unwrap(), "beta 50,50");
    expectSameBits(StudentTDistribution::create(100.0).unwrap(), "t 100");
    expectSameBits(FDistribution::create(100.0, 200.0).unwrap(), "f 100,200");
    expectSameBits(InverseGammaDistribution::create(50.0, 60.0).unwrap(), "inverse gamma 50");
    expectSameBits(PoissonDistribution::create(50.0).unwrap(), "poisson 50");
    expectSameBits(BinomialDistribution::create(1, 0.5).unwrap(), "binomial 1");
    expectSameBits(NegativeBinomialDistribution::create(100.0, 0.5).unwrap(), "nb 100");
    expectSameBits(GeometricDistribution::create(0.5).unwrap(), "geometric");
}
