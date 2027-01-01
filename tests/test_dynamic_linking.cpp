/**
 * @file test_dynamic_linking.cpp
 * @brief The shared library: exported calls return the right values from across its boundary.
 *
 * Linked against libstats_shared. A missing export fails the link or the start; this checks what
 * comes back: scalar calls, a batch on the library's thread pool, and an exception that crosses
 * the boundary. Values: mpmath.
 */

#include "libstats/distributions/gaussian.h"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
int failures = 0;

void expectRel(const char* what, double got, double want) {
    if (!(std::fabs(got - want) <= 1e-15 * std::fabs(want))) {  // a NaN fails
        std::cerr << "FAILED: " << what << " = " << got << ", want " << want << "\n";
        ++failures;
    }
}
}  // namespace

int main() {
    std::cout.precision(17);
    std::cerr.precision(17);
    const auto d = stats::GaussianDistribution::create(1.0, 2.0).unwrap();
    expectRel("mean", d.getMean(), 1.0);
    expectRel("variance", d.getVariance(), 4.0);
    expectRel("pdf(1)", d.getProbability(1.0), 0.19947114020071633897);
    expectRel("cdf(-1)", d.getCumulativeProbability(-1.0), 0.15865525393145705142);

    constexpr std::size_t kCount = 50000;
    std::vector<double> x(kCount), batch(kCount);
    for (std::size_t i = 0; i < kCount; ++i)
        x[i] = -7.0 + 16.0 * static_cast<double>(i) / kCount;
    stats::PerformanceHint hint;
    hint.strategy = stats::PerformanceHint::PreferredStrategy::FORCE_PARALLEL;
    d.getProbability(std::span<const double>(x), std::span<double>(batch), hint);
    for (std::size_t i = 0; i < kCount && failures < 10; ++i)
        if (!(std::fabs(batch[i] - d.getProbability(x[i])) <= 1e-14 * batch[i])) {
            std::cerr << "FAILED: parallel pdf, element " << i << "\n";
            ++failures;
        }

    bool caught = false;
    try {
        stats::GaussianDistribution bad(0.0, -1.0);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    if (!caught) {
        std::cerr << "FAILED: a negative sigma did not throw std::invalid_argument\n";
        ++failures;
    }

    std::cout << (failures == 0 ? "PASSED\n" : "FAILED\n");
    return failures == 0 ? 0 : 1;
}
