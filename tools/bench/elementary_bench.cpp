// VectorOps::vector_exp/log/cos/sin/erf at 1e3 and 1e6 elements, ns/element.
//
// Timing (#320): each cell runs its own work for 0.15 s, then is timed for at least 0.25 s in
// blocks, and reports the fastest block (sustained_timing.h). The earlier minimum of nine calls
// put the whole n = 1000 row inside the cold start of the process: it read 0.72x between two
// binaries whose kernels were the same.
//
// Buffers: each input has its own output at the placement bench_buffers.h fixes. Until 2026-12-24
// all three were separate heap vectors, so a ratio against an earlier record is comparable, but
// its absolute ns are not.
//
// Each row ends with the lowest and highest reference-clock step of its cells (ref_step_ns): rows,
// or two binaries, whose steps differ ran at different clock speeds.
#include "bench_buffers.h"
#include "libstats/platform/simd.h"
#include "sustained_timing.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
using clk = std::chrono::steady_clock;
static double sink;
static double ref_low = 0.0, ref_high = 0.0;  // the reference-clock steps of the current row
template <class F>
double ns_per(std::size_t n, F&& f) {
    const bench_timing::CellTiming t = bench_timing::timeCell(f);
    ref_low = ref_low == 0.0 ? t.ref_step_ns : std::min(ref_low, t.ref_step_ns);
    ref_high = std::max(ref_high, t.ref_step_ns);
    return t.min_ns / static_cast<double>(n);
}
// LIBSTATS_BENCH_WARMUP_SECONDS=N: spin N seconds before the first measurement, so every row is
// taken in the sustained-frequency regime. Off by default. Needed on the Zen 4 box, where boost
// steps down ~1.5x some 8-15 s into a run and lands on different rows of the two binaries.
static void warmup() {
    const std::string s = bench_timing::envValue("LIBSTATS_BENCH_WARMUP_SECONDS");
    const double secs = s.empty() ? 0.0 : std::atof(s.c_str());
    if (secs <= 0.0)
        return;
    volatile double x = 1.0;
    const auto end = clk::now() + std::chrono::duration<double>(secs);
    while (clk::now() < end)
        for (int i = 0; i < 1000; ++i)
            x = x * 1.0000001 + 1e-9;
    std::printf("(warm-up %.0f s)\n", secs);
}
int main() {
    warmup();
    using V = stats::arch::simd::VectorOps;
    std::mt19937_64 rng(3);
    std::uniform_real_distribution<double> u(0.05, 20.0), ue(-3.0, 3.0);
    for (std::size_t n : {std::size_t(1000), std::size_t(1000000)}) {
        bench_buffers::InOut wide(n), narrow(n);  // inputs in [0.05, 20] and [-3, 3]
        for (auto& v : wide.in())
            v = u(rng);
        for (auto& v : narrow.in())
            v = ue(rng);
        const double* x = wide.in().data();
        const double* xe = narrow.in().data();
        double* y = wide.out().data();
        double* ye = narrow.out().data();
        ref_low = ref_high = 0.0;
        std::printf("n=%-8zu exp %6.3f  log %6.3f  cos %6.3f  sin %6.3f  erf %6.3f", n,
                    ns_per(n,
                           [&] {
                               V::vector_exp(xe, ye, n);
                               sink += ye[n / 2];
                           }),
                    ns_per(n,
                           [&] {
                               V::vector_log(x, y, n);
                               sink += y[n / 2];
                           }),
                    ns_per(n,
                           [&] {
                               V::vector_cos(x, y, n);
                               sink += y[n / 2];
                           }),
                    ns_per(n,
                           [&] {
                               V::vector_sin(x, y, n);
                               sink += y[n / 2];
                           }),
                    ns_per(n, [&] {
                        V::vector_erf(xe, ye, n);
                        sink += ye[n / 2];
                    }));
        std::printf("  ref %.4f to %.4f\n", ref_low, ref_high);
    }
    std::printf("(sink %g)\n", sink);
}
