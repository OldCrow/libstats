/**
 * @file test_parameter_updates.cpp
 * @brief Every setter's value is what the getters return next, and a getter read while another
 *        thread sets parameters returns a value some call set.
 */
#include "libstats/distributions/binomial.h"
#include "libstats/distributions/discrete.h"
#include "libstats/distributions/exponential.h"
#include "libstats/distributions/gaussian.h"
#include "libstats/distributions/poisson.h"

#include <atomic>
#include <gtest/gtest.h>
#include <thread>
#include <vector>

using namespace stats;

TEST(ParameterUpdates, Gaussian) {
    auto d = GaussianDistribution::create(1.0, 1.0).unwrap();
    d.setMean(5.0);
    EXPECT_EQ(d.getMean(), 5.0);
    EXPECT_EQ(d.getStandardDeviation(), 1.0);
    d.setStandardDeviation(2.0);
    EXPECT_EQ(d.getMean(), 5.0);
    EXPECT_EQ(d.getStandardDeviation(), 2.0);
    d.setParameters(10.0, 3.0);
    EXPECT_EQ(d.getMean(), 10.0);
    EXPECT_EQ(d.getStandardDeviation(), 3.0);
}

TEST(ParameterUpdates, Exponential) {
    auto d = ExponentialDistribution::create(1.0).unwrap();
    d.setLambda(2.5);
    EXPECT_EQ(d.getLambda(), 2.5);
    ASSERT_TRUE(d.trySetLambda(4.0).isOk());
    EXPECT_EQ(d.getLambda(), 4.0);
    ASSERT_TRUE(d.trySetParameters(5.0).isOk());
    EXPECT_EQ(d.getLambda(), 5.0);
}

TEST(ParameterUpdates, Poisson) {
    auto d = PoissonDistribution::create(2.0).unwrap();
    d.setLambda(4.0);
    EXPECT_EQ(d.getLambda(), 4.0);
    ASSERT_TRUE(d.trySetLambda(6.0).isOk());
    EXPECT_EQ(d.getLambda(), 6.0);
    ASSERT_TRUE(d.trySetParameters(8.0).isOk());
    EXPECT_EQ(d.getLambda(), 8.0);
}

TEST(ParameterUpdates, Discrete) {
    auto d = DiscreteDistribution::create(1, 5).unwrap();
    d.setLowerBound(0);
    EXPECT_EQ(d.getLowerBound(), 0);
    EXPECT_EQ(d.getUpperBound(), 5);
    d.setUpperBound(10);
    EXPECT_EQ(d.getLowerBound(), 0);
    EXPECT_EQ(d.getUpperBound(), 10);
    d.setBounds(2, 8);
    EXPECT_EQ(d.getLowerBound(), 2);
    EXPECT_EQ(d.getUpperBound(), 8);
    ASSERT_TRUE(d.trySetParameters(1, 6).isOk());
    EXPECT_EQ(d.getLowerBound(), 1);
    EXPECT_EQ(d.getUpperBound(), 6);
}

TEST(ParameterUpdates, Binomial) {
    auto d = BinomialDistribution::create(5, 0.3).unwrap();
    d.setN(20);
    EXPECT_EQ(d.getN(), 20);
    EXPECT_EQ(d.getP(), 0.3);
    d.setP(0.7);
    EXPECT_EQ(d.getN(), 20);
    EXPECT_EQ(d.getP(), 0.7);
    d.setParameters(8, 0.5);
    EXPECT_EQ(d.getN(), 8);
    EXPECT_EQ(d.getP(), 0.5);
    ASSERT_TRUE(d.trySetParameters(15, 0.6).isOk());
    EXPECT_EQ(d.getN(), 15);
    EXPECT_EQ(d.getP(), 0.6);
}

namespace {
// One writer alternates λ between 1 and `other`; three readers must see only those two values.
// A getter that loses its lock fails here only under ThreadSanitizer (CI runs it): an aligned
// double does not tear on the machines we test.
template <class D>
void checkReadsDuringUpdates(D& dist, double other) {
    std::atomic<bool> stop{false};
    std::atomic<bool> foreign{false};
    std::thread writer([&] {
        for (int i = 0; !stop.load(std::memory_order_relaxed); ++i)
            dist.setLambda((i & 1) != 0 ? other : 1.0);
    });
    std::vector<std::thread> readers;
    for (int t = 0; t < 3; ++t) {
        readers.emplace_back([&] {
            for (int i = 0; i < 20000; ++i) {
                const double v = dist.getLambda();
                if (v != 1.0 && v != other)
                    foreign.store(true, std::memory_order_relaxed);
            }
        });
    }
    for (auto& r : readers)
        r.join();
    stop.store(true);
    writer.join();
    EXPECT_FALSE(foreign.load()) << "a getter returned a value no setter was given";
}
}  // namespace

TEST(ParameterUpdates, PoissonReadsDuringUpdates) {
    auto dist = PoissonDistribution::create(1.0).unwrap();
    checkReadsDuringUpdates(dist, 5.0);
}

TEST(ParameterUpdates, ExponentialReadsDuringUpdates) {
    auto dist = ExponentialDistribution::create(1.0).unwrap();
    checkReadsDuringUpdates(dist, 4.0);
}
