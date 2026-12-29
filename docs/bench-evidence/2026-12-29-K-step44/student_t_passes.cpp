// Student-t LogPDF, whole and by pass. Prints cycles per element (3-cycle imul chain as the clock).
#include "libstats/distributions/student_t.h"
#include "libstats/platform/simd.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <functional>
#include <new>
#include <random>
#include <vector>
#if __has_include("../../../src/batch_kernels.h")
    #include "../../../src/batch_kernels.h"
    #define HAVE_KERNELS 1
#endif
using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }
static double cycleNs() {
    volatile std::uint64_t seed = 3; std::uint64_t v = seed;
    const auto t = Clock::now();
    for (int i = 0; i < 40000; ++i) { v *= 0x9E3779B97F4A7C15ull; __asm__("" : "+r"(v)); }
    const double s = secs(t); seed = v; return s * 1e9 / (40000 * 3.0);
}
int main(int argc, char** argv) {
    const double total = argc > 1 ? std::atof(argv[1]) : 3.0;
    using namespace stats;
    using V = arch::simd::VectorOps;
    auto made = StudentTDistribution::create(5.0);
    const auto& d = made.unwrap();
    detail::PerformanceHint h; h.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
    for (const std::size_t n : {std::size_t{1024}, std::size_t{4096}}) {
        const std::size_t span = n * 8, page = 4096;
        auto* b = static_cast<char*>(::operator new(3 * (span + 4 * page), std::align_val_t{page}));
        double* x = reinterpret_cast<double*>(b);
        double* y = reinterpret_cast<double*>(b + span + 2 * page + page / 2);
        double* w = reinterpret_cast<double*>(b + 2 * (span + 2 * page) + page / 4 * 3);
        std::mt19937 gen(42); std::uniform_real_distribution<double> u(0.001, 0.999);
        for (std::size_t i = 0; i < n; ++i) { x[i] = d.getQuantile(u(gen)); w[i] = 1.0 + x[i] * x[i] * 0.2; y[i] = 0; }
        std::vector<std::pair<const char*, std::function<void()>>> arms = {
            {"whole", [&] { d.getLogProbability(std::span<const double>(x, n), std::span<double>(y, n), h); }},
            {"log", [&] { V::vector_log(w, y, n); }},
            {"pre-3pass", [&] { V::vector_multiply(x, x, y, n); V::scalar_multiply(y, 0.2, y, n); V::scalar_add(y, 1.0, y, n); }},
            {"post-2pass", [&] { V::scalar_multiply(w, -3.0, y, n); V::scalar_add(y, -0.97, y, n); }},
#if HAVE_KERNELS
    #ifdef HAVE_SSA
            {"pre-merged", [&] { detail::batchKernels().shift_square_affine(x, y, n, -0.0, 0.2, 1.0); }},
    #endif
            {"post-affine", [&] { detail::batchKernels().affine(w, x, y, n, -3.0, -0.97, detail::kAnywhere); }},
#endif
        };
        std::vector<std::vector<double>> cyc(arms.size());
        const auto start = Clock::now();
        while (secs(start) < total)
            for (std::size_t a = 0; a < arms.size(); ++a) {
                const int reps = static_cast<int>(400000 / n);
                for (int i = 0; i < 20; ++i) arms[a].second();
                const double c0 = cycleNs();
                const auto t = Clock::now();
                for (int i = 0; i < reps; ++i) arms[a].second();
                const double ns = secs(t) * 1e9 / (double(reps) * n);
                const double c1 = cycleNs();
                if (std::fabs(c0 / c1 - 1) < 0.01) cyc[a].push_back(ns / (0.5 * (c0 + c1)));
            }
        for (std::size_t a = 0; a < arms.size(); ++a) {
            auto& c = cyc[a]; std::sort(c.begin(), c.end());
            if (c.empty()) { std::printf("%zu %s none\n", n, arms[a].first); continue; }
            std::printf("%zu %s %.3f %.3f %zu\n", n, arms[a].first, c[c.size() / 10], c[c.size() / 2], c.size());
        }
    }
}
