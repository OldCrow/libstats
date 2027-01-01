#pragma once

// Gamma variates for the samplers built on them, accurate at every shape.
//
// The standard library's sampler loses accuracy at large shapes: its acceptance test subtracts
// terms of the size of the shape. With Microsoft's, Beta(1e17, 1e17) samples had 2.6 times the
// right variance. From kLargeGammaShape the variate is d·(1 + z/(3√d))³, d = shape − 1/3: the
// Marsaglia–Tsang proposal, whose rejection probability is below 1e-10 there.

#include <cmath>
#include <random>

namespace stats::detail {

inline constexpr double kLargeGammaShape = 0x1p30;

// A Gamma(shape, 1) variate, for shape ≥ kLargeGammaShape.
template <class Rng>
[[nodiscard]] double largeGamma(Rng& rng, std::normal_distribution<double>& normal, double shape) {
    const double d = shape - 1.0 / 3.0;
    const double v = 1.0 + normal(rng) / (3.0 * std::sqrt(d));
    return d * (v * v * v);
}

// Gamma(shape, scale): std::gamma_distribution, and its stream, below kLargeGammaShape.
class GammaVariate {
   public:
    GammaVariate(double shape, double scale) : shape_(shape), scale_(scale), gamma_(shape, scale) {}

    template <class Rng>
    double operator()(Rng& rng) {
        return shape_ < kLargeGammaShape ? gamma_(rng) : scale_ * largeGamma(rng, normal_, shape_);
    }

   private:
    double shape_;
    double scale_;
    std::gamma_distribution<double> gamma_;
    std::normal_distribution<double> normal_{0.0, 1.0};
};

}  // namespace stats::detail
