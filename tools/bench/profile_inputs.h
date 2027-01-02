// Input generators for the dispatcher capture (tools/strategy_profile.cpp) and the check of AUTO
// (tools/bench/dispatch_model_bench.cpp). One source, so the check times the workload the costs
// were derived from: the input values set a row's per-element cost (step 7, K's first A/B:
// Exponential CDF cost 12 ns on the profiler's exp(1) draws and 5.9 ns on the bench's old uniform
// [0, 6]). Each generator draws `count` values from `gen`.
//
// Gaussian draws from N(0, 1) since 2026-12-25. Until then it was a sorted ramp from -4 to 4, the
// same on every call: CDF read 6.6 ns on it against 3.7 on N(0, 1), because its scalar tail pass
// took 32% of the ramp against 8% of a normal sample (docs/PERFORMANCE_MEASUREMENT_AUDIT.md, M2).
// Since 2027-01-01 the row is Gaussian(0.7, 1.9) and so are its draws: general parameters cost up
// to 1.34x the standard ones, which take a shorter path, and a caller's are rarely standard (F11).
//
// Rotation supplies the fresh inputs for the gap between timed calls.
#pragma once

#include "libstats/core/math_constants.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace profile_inputs {

// The Gaussian every user of these inputs times.
inline constexpr double kGaussianMean = 0.7;
inline constexpr double kGaussianSigma = 1.9;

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
        std::normal_distribution<double> dist(kGaussianMean, kGaussianSigma);
        for (auto& value : values) {
            value = dist(gen);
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

/// Input sets of `n` values, drawn once and copied into the timed buffer in turn, so that a branch
/// predictor cannot learn a cell's inputs and the caller's core has written them, as a real
/// caller's has. Drawing afresh in every gap would not fit the gap at large sizes: spaced-v2
/// therefore never redrew above 16,384 values, and Zen 4 learned the repeated set (at 20,480,
/// Bernoulli CDF 1.3 ns against 5.3; the audit's M3).
///
/// kDistinct values in all, at least two sets. Zen 4 learns 4 sets of 1,024 values and not 64; at
/// one repeated set of 65,536 values, 3 of 81 batches still read up to 13% cheap.
class Rotation {
   public:
    static constexpr std::size_t kDistinct = 262144;

    Rotation(std::string_view name, std::size_t n, std::mt19937& gen)
        : n_(n), sets_(std::max<std::size_t>(2, (kDistinct + n - 1) / n)) {
        values_.reserve(n_ * sets_);
        for (std::size_t s = 0; s < sets_; ++s) {
            const std::vector<double> set = make(name, n_, gen);
            values_.insert(values_.end(), set.begin(), set.end());
        }
    }

    /// Copies the next set into `out`, which holds n values.
    void next(std::span<double> out) {
        const auto from = values_.begin() + static_cast<std::ptrdiff_t>(at_ * n_);
        std::copy(from, from + static_cast<std::ptrdiff_t>(n_), out.begin());
        at_ = (at_ + 1) % sets_;
    }

   private:
    std::size_t n_;
    std::size_t sets_;
    std::size_t at_ = 0;
    std::vector<double> values_;
};

}  // namespace profile_inputs
