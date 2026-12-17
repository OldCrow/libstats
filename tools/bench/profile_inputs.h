// Input generators for the dispatcher capture (tools/strategy_profile.cpp) and the table A/B
// (tools/bench/table_ab_bench.cpp). One source, so the A/B times the workload the tables were
// derived from: the input values set a row's per-element cost, and with it its crossover
// (step 7, K's first A/B: Exponential CDF cost 12 ns on the profiler's exp(1) draws and 5.9 ns on
// the bench's old uniform [0, 6]). The bodies are the profiler's own generators, moved here
// unchanged; each draws `count` values from `gen` in the profiler's order.
#pragma once

#include "libstats/core/math_constants.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace profile_inputs {

inline std::vector<double> make(std::string_view name, std::size_t count, std::mt19937& gen) {
    using namespace stats::detail;
    if (name == "Uniform") {
        std::vector<double> values(count);
        std::uniform_real_distribution<double> dist(-0.5, 1.5);
        for (auto& value : values) {
            value = dist(gen);
        }
        return values;
    }
    if (name == "Gaussian") {
        std::vector<double> values(count);
        const double denominator =
            static_cast<double>(std::max<std::size_t>(1, count > 0 ? count - 1 : 0));
        for (std::size_t i = 0; i < count; ++i) {
            values[i] = -4.0 + 8.0 * static_cast<double>(i) / denominator;
        }
        return values;
    }
    if (name == "Exponential") {
        std::vector<double> values(count);
        std::exponential_distribution<double> dist(1.0);
        for (auto& value : values) {
            value = dist(gen);
        }
        return values;
    }
    if (name == "Discrete") {
        std::vector<double> values(count);
        std::uniform_int_distribution<int> dist(0, 10);
        for (auto& value : values) {
            value = static_cast<double>(dist(gen));
        }
        return values;
    }
    if (name == "Poisson") {
        std::vector<double> values(count);
        std::poisson_distribution<int> dist(3);
        for (auto& value : values) {
            value = static_cast<double>(dist(gen));
        }
        return values;
    }
    if (name == "Gamma") {
        std::vector<double> values(count);
        std::gamma_distribution<double> dist(1.5, 2.0);
        for (auto& value : values) {
            value = dist(gen);
        }
        return values;
    }
    if (name == "StudentT") {
        std::vector<double> values(count);
        std::student_t_distribution<double> dist(5.0);
        for (auto& value : values) {
            value = dist(gen);
        }
        return values;
    }
    if (name == "Beta") {
        std::vector<double> values(count);
        std::uniform_real_distribution<double> dist(-0.1, 1.1);
        for (auto& value : values) {
            value = dist(gen);
        }
        return values;
    }
    if (name == "ChiSquared") {
        std::vector<double> values(count);
        std::chi_squared_distribution<double> dist(4.0);
        for (auto& value : values) {
            value = dist(gen);
        }
        return values;
    }
    if (name == "LogNormal") {
        std::vector<double> values(count);
        std::lognormal_distribution<double> dist(ZERO_DOUBLE, ONE);
        for (auto& value : values) {
            value = dist(gen);
        }
        return values;
    }
    if (name == "Pareto") {
        std::vector<double> values(count);
        std::uniform_real_distribution<double> unif(ZERO_DOUBLE, ONE);
        for (auto& value : values) {
            value = ONE / std::sqrt(unif(gen));  // scale=1, alpha=2
        }
        return values;
    }
    if (name == "Weibull") {
        std::vector<double> values(count);
        std::weibull_distribution<double> dist(TWO, ONE);
        for (auto& value : values) {
            value = dist(gen);
        }
        return values;
    }
    if (name == "Rayleigh") {
        std::vector<double> values(count);
        std::normal_distribution<double> norm(ZERO_DOUBLE, ONE);
        for (auto& value : values) {
            const double x = norm(gen);
            const double y = norm(gen);
            value = std::sqrt(x * x + y * y);
        }
        return values;
    }
    if (name == "VonMises") {
        std::vector<double> values(count);
        std::uniform_real_distribution<double> dist(-PI, PI);
        for (auto& value : values) {
            value = dist(gen);
        }
        return values;
    }
    if (name == "Binomial") {
        std::vector<double> values(count);
        std::binomial_distribution<int> dist(20, HALF);
        for (auto& value : values) {
            value = static_cast<double>(dist(gen));
        }
        return values;
    }
    if (name == "NegBinomial") {
        std::vector<double> values(count);
        std::negative_binomial_distribution<int> dist(5, HALF);
        for (auto& value : values) {
            value = static_cast<double>(dist(gen));
        }
        return values;
    }
    if (name == "Geometric") {
        std::vector<double> values(count);
        std::geometric_distribution<int> dist(HALF);
        for (auto& value : values) {
            value = static_cast<double>(dist(gen));
        }
        return values;
    }
    if (name == "Laplace") {
        std::vector<double> values(count);
        std::uniform_real_distribution<double> dist(-5.0, 5.0);
        for (auto& value : values)
            value = dist(gen);
        return values;
    }
    if (name == "Cauchy") {
        std::vector<double> values(count);
        std::uniform_real_distribution<double> dist(-10.0, 10.0);
        for (auto& value : values)
            value = dist(gen);
        return values;
    }
    if (name == "Logistic") {
        std::vector<double> values(count);
        std::uniform_real_distribution<double> dist(-10.0, 10.0);
        for (auto& value : values)
            value = dist(gen);
        return values;
    }
    if (name == "Gumbel") {
        std::vector<double> values(count);
        std::uniform_real_distribution<double> dist(-3.0, 10.0);
        for (auto& value : values)
            value = dist(gen);
        return values;
    }
    if (name == "HalfNormal") {
        std::vector<double> values(count);
        std::uniform_real_distribution<double> dist(0.0, 4.0);
        for (auto& value : values)
            value = dist(gen);
        return values;
    }
    if (name == "TruncatedNormal") {
        std::vector<double> values(count);
        std::uniform_real_distribution<double> dist(-2.5, 2.5);
        for (auto& value : values)
            value = dist(gen);
        return values;
    }
    if (name == "Bernoulli") {
        std::vector<double> values(count);
        std::uniform_int_distribution<int> dist(0, 1);
        for (auto& value : values)
            value = static_cast<double>(dist(gen));
        return values;
    }
    if (name == "Erlang") {
        std::vector<double> values(count);
        std::gamma_distribution<double> dist(2.0, 1.0);
        for (auto& value : values)
            value = dist(gen);
        return values;
    }
    if (name == "FisherF") {
        std::vector<double> values(count);
        std::uniform_real_distribution<double> dist(0.0, 5.0);
        for (auto& value : values)
            value = dist(gen);
        return values;
    }
    if (name == "InverseGamma") {
        std::vector<double> values(count);
        std::uniform_real_distribution<double> dist(0.05, 4.0);
        for (auto& value : values)
            value = dist(gen);
        return values;
    }
    throw std::invalid_argument("profile_inputs::make: no generator for " + std::string(name));
}

}  // namespace profile_inputs
