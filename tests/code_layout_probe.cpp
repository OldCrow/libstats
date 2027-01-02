// Code-layout probe for the guard test_code_layout (see code_layout_guard.cpp).
//
// Times a set of cheap VECTORIZED kernels and prints, per kernel, the median cost per element in
// reference units: each sample's time divided by the time of one step of a dependent 64-bit LCG
// timed just before and after it. The ratio cancels the core clock, which on a laptop moves by 10%
// or more within a minute (docs/bench-evidence/2026-12-17-kabylake-avx-sse-state/).
//
// Output: one line per kernel, "name value".

#include "../tools/bench/bench_buffers.h"
#include "libstats/distributions/cauchy.h"
#include "libstats/distributions/exponential.h"
#include "libstats/distributions/gaussian.h"
#include "libstats/distributions/laplace.h"
#include "libstats/distributions/uniform.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <vector>

extern "C" void libstats_layout_pad();

namespace {

using Clock = std::chrono::steady_clock;
using Hint = stats::detail::PerformanceHint;

constexpr std::size_t kCount = 8192;
constexpr int kWarmCalls = 31;
// A sample times kRepeat calls together. Windows' steady_clock ticks every 100 ns, and one call of
// a cheap kernel takes about 1000 on Zen 4: timed singly, one tick was 10% of the reading, and the
// guard's 8% bar failed 4 of 8 quiet runs (docs/TEST_TIMING_AUDIT.md).
constexpr int kRepeat = 16;
constexpr int kSamples = 51;
constexpr int kRefSteps = 160000;

volatile std::uint64_t g_sink = 0;

double nsSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
}

// Nanoseconds per step of a dependent LCG chain (a multiply and an add per step): a fixed number
// of cycles per step, so its time tracks the clock. One copy, not one inlined into each measure()
// instantiation: a copy's speed can depend on its address (tools/bench/sustained_timing.h).
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, aligned(64)))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
double refStepNs() {
    std::uint64_t a = g_sink + 1;
    const auto t0 = Clock::now();
    for (int i = 0; i < kRefSteps; ++i) {
        a = a * 6364136223846793005ULL + 1442695040888963407ULL;
    }
    const double ns = nsSince(t0);
    g_sink = a;
    return ns / kRefSteps;
}

template <class Call>
void measure(const char* name, Call call) {
    for (int i = 0; i < kWarmCalls; ++i) {
        call();
    }
    std::vector<double> units;
    units.reserve(kSamples);
    for (int i = 0; i < kSamples; ++i) {
        const double ref0 = refStepNs();
        const auto t0 = Clock::now();
        for (int j = 0; j < kRepeat; ++j) {
            call();
        }
        const double ns = nsSince(t0);
        const double ref = 0.5 * (ref0 + refStepNs());
        units.push_back(ns / ref / (kRepeat * static_cast<double>(kCount)));
    }
    std::nth_element(units.begin(), units.begin() + kSamples / 2, units.end());
    std::printf("%s %.6f\n", name, units[kSamples / 2]);
}

}  // namespace

int main() {
    libstats_layout_pad();

    // Each input with its own output, half a page past the input's page offset
    // (tools/bench/bench_buffers.h): heap vectors let the allocator decide 4K aliasing per
    // process, which on Z (Zen 4) made this probe's kernels bimodal from run to run.
    bench_buffers::InOut ub(kCount), wb(kCount), pb(kCount);
    const std::span<double> unit = ub.in(), wide = wb.in(), positive = pb.in();
    std::uint64_t s = 42;
    for (std::size_t i = 0; i < kCount; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const double u = static_cast<double>(s >> 11) * 0x1.0p-53;  // [0, 1)
        unit[i] = u;
        wide[i] = 20.0 * u - 10.0;
        positive[i] = 5.0 * u;
    }
    const std::span<double> yu = ub.out(), yw = wb.out(), yp = pb.out();
    const Hint vec{Hint::PreferredStrategy::FORCE_VECTORIZED};

    const auto cauchy = stats::CauchyDistribution::create(0.0, 1.0).unwrap();
    const auto uniform = stats::UniformDistribution::create(0.0, 1.0).unwrap();
    const auto expo = stats::ExponentialDistribution::create(1.0).unwrap();
    const auto gauss = stats::GaussianDistribution::create(0.0, 1.0).unwrap();
    const auto laplace = stats::LaplaceDistribution::create(0.0, 1.0).unwrap();
    const std::span<const double> u(unit), w(wide), p(positive);

    measure("cauchy_pdf", [&] { cauchy.getProbability(w, yw, vec); });
    measure("uniform_pdf", [&] { uniform.getProbability(u, yu, vec); });
    measure("uniform_logpdf", [&] { uniform.getLogProbability(u, yu, vec); });
    measure("uniform_cdf", [&] { uniform.getCumulativeProbability(u, yu, vec); });
    measure("exponential_logpdf", [&] { expo.getLogProbability(p, yp, vec); });
    measure("gaussian_logpdf", [&] { gauss.getLogProbability(w, yw, vec); });
    measure("laplace_logpdf", [&] { laplace.getLogProbability(w, yw, vec); });

    return 0;
}
