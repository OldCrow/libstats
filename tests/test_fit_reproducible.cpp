// fit() returns the same bits for the same data on every machine, build and thread count (#283).
//
// Each row holds the mean and standard deviation from a replay of src/sample_moments.h in plain
// IEEE doubles (Python), and the exact values, rounded once. The first two are compared bit for
// bit, so a change of partition, order or contraction fails here on the machine that has it.

#include "libstats/distributions/gaussian.h"
#include "libstats/distributions/lognormal.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

namespace {

struct Row {
    std::size_t n;
    double offset, scale;
    double mean, sd;            // fit()'s bits
    double exactMean, exactSd;  // correctly rounded
};

constexpr Row kRows[] = {
    {7, 1000000.0, 1.0, 0x1.e84812b33949fp+19, 0x1.4ec1335bd3a3bp-2, 0x1.e84812b33949fp+19,
     0x1.4ec1335bd3a3bp-2},
    {1000, 1000000.0, 1.0, 0x1.e8481055bc155p+19, 0x1.2f7357afd367dp-2, 0x1.e8481055bc155p+19,
     0x1.2f7357afd367dp-2},
    {5000, 1000000.0, 1.0, 0x1.e8481040c26c8p+19, 0x1.2757320185392p-2, 0x1.e8481040c26c8p+19,
     0x1.2757320185392p-2},
    {100000, 1000000.0, 1.0, 0x1.e8481001b05b4p+19, 0x1.274730a095e58p-2, 0x1.e8481001b05b4p+19,
     0x1.274730a095e57p-2},
    {100000, -3.0, 8.0, 0x1.006c16cf67cb0p+0, 0x1.274730a095911p+1, 0x1.006c16cf67cb0p+0,
     0x1.274730a095911p+1},
};

// offset + scale·u, u uniform on [0, 1) from SplitMix64: the same doubles on every platform.
std::vector<double> sample(const Row& row) {
    std::uint64_t state = 283;
    std::vector<double> x(row.n);
    for (double& v : x) {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15u);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
        z ^= z >> 31;
        v = row.offset + row.scale * (static_cast<double>(z >> 11) * 0x1p-53);
    }
    return x;
}

TEST(FitReproducible, GaussianBitsAreTheSameEverywhere) {
    for (const Row& row : kRows) {
        stats::GaussianDistribution dist;
        dist.fit(sample(row));
        EXPECT_EQ(std::bit_cast<std::uint64_t>(dist.getMean()),
                  std::bit_cast<std::uint64_t>(row.mean))
            << "n = " << row.n << ", offset " << row.offset;
        EXPECT_EQ(std::bit_cast<std::uint64_t>(dist.getStandardDeviation()),
                  std::bit_cast<std::uint64_t>(row.sd))
            << "n = " << row.n << ", offset " << row.offset;
    }
}

TEST(FitReproducible, GaussianIsWithinFourUlpOfExact) {
    for (const Row& row : kRows) {
        stats::GaussianDistribution dist;
        dist.fit(sample(row));
        EXPECT_NEAR(dist.getMean(), row.exactMean, std::ldexp(std::fabs(row.exactMean), -50))
            << "n = " << row.n;
        EXPECT_NEAR(dist.getStandardDeviation(), row.exactSd, std::ldexp(row.exactSd, -50))
            << "n = " << row.n;
    }
}

// A mean that rounds would leave a spread the size of the rounding error, and fit() would accept
// it once the values are large.
TEST(FitReproducible, ConstantDataHasNoSpread) {
    for (const double value : {0.1, 1e6 / 3.0, 1e15 / 7.0, -1e200 / 3.0}) {
        for (const std::size_t n : {std::size_t{3}, std::size_t{1000}, std::size_t{100000}}) {
            stats::GaussianDistribution dist;
            EXPECT_THROW(dist.fit(std::vector<double>(n, value)), std::invalid_argument)
                << value << " x " << n;
        }
    }
}

TEST(FitReproducible, FirstValueIsAnOutlier) {
    std::vector<double> x(4097, 1.0);
    for (std::size_t i = 0; i < x.size(); i += 2)
        x[i] = 3.0;
    x[0] = 1e9;
    // 2048 threes, 2048 ones and 1e9.
    const double mean = (1e9 + 8192.0) / 4097.0;
    stats::GaussianDistribution dist;
    dist.fit(x);
    EXPECT_NEAR(dist.getMean(), mean, std::ldexp(mean, -50));
}

TEST(FitReproducible, LogNormalIsTheGaussianFitOfTheLogs) {
    const std::vector<double> x = sample({5000, 1.0, 8.0, 0, 0, 0, 0});
    std::vector<double> logs;
    for (const double v : x)
        logs.push_back(std::log(v));
    stats::GaussianDistribution gaussian;
    gaussian.fit(logs);
    stats::LogNormalDistribution lognormal;
    lognormal.fit(x);
    EXPECT_EQ(lognormal.getMu(), gaussian.getMean());
    EXPECT_EQ(lognormal.getSigma(), gaussian.getStandardDeviation());
}

}  // namespace
