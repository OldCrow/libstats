// Student-t LogPDF (nu 5) and vector_log alone, against a fixed clock loop. One line per size.
#include "libstats/distributions/student_t.h"
#include "libstats/platform/simd.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <span>
#include <vector>
using Clock = std::chrono::steady_clock;
static double now() {
    return std::chrono::duration<double, std::nano>(Clock::now().time_since_epoch()).count();
}
static double clockStep() {  // dependent multiplies: 4 cycles each
    double x = 1.0000001;
    const double m = 0.99999999;
    const double t = now();
    for (int i = 0; i < 2000; ++i) {
        x *= m;
        asm volatile("" : "+x"(x));
    }
    return (now() - t) / 2000;
}
int main() {
    auto made = stats::StudentTDistribution::create(5.0);
    auto d = std::move(made).unwrap();
    stats::detail::PerformanceHint h;
    h.strategy = stats::detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
    char* raw = static_cast<char*>(std::aligned_alloc(4096, 1 << 20));
    for (double t0 = now(); now() - t0 < 1e8;)
        clockStep();
    for (std::size_t n : {1024u, 4096u, 16384u}) {
        double* in = reinterpret_cast<double*>(raw);
        const std::size_t bytes = (n * 8 + 4095) / 4096 * 4096;
        double* out = reinterpret_cast<double*>(raw + bytes + 2048);
        double* mid = reinterpret_cast<double*>(raw + 2 * (bytes + 4096));
        std::mt19937 g(42);
        std::student_t_distribution<double> dist(5);
        for (std::size_t i = 0; i < n; ++i) {
            in[i] = dist(g);
            mid[i] = 1 + in[i] * in[i] / 5;
        }
        std::vector<double> full, log, fn, ln;
        for (int r = 0; r < 100 + int(2000000 / n); ++r) {
            double c = clockStep();
            double t = now();
            d.getLogProbability(std::span<const double>(in, n), std::span<double>(out, n), h);
            double a = (now() - t) / n;
            full.push_back(a);
            fn.push_back(a / c);
            c = clockStep();
            t = now();
            stats::arch::simd::VectorOps::vector_log(mid, out, n);
            a = (now() - t) / n;
            log.push_back(a);
            ln.push_back(a / c);
        }
        auto med = [](std::vector<double>& v) {
            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
            return v[v.size() / 2];
        };
        auto lo = [](std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); };
        std::printf("%zu %.4f %.4f %.4f %.4f %.4f %.4f\n", n, med(full), lo(full), med(fn),
                    med(log), lo(log), med(ln));
    }
}
