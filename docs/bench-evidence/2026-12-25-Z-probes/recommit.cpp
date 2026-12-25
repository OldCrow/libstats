// Windows: is a slow buffer pair slow because of its virtual addresses or its physical pages?
// Each of 12 input/output pairs keeps its addresses while its pages are given back and taken anew
// (decommit, commit) between five trials; each trial is timed twice. Uniform PDF, VECTORIZED,
// calling thread on one CPU, a decoy filled before each call as in P7. Medians, ns per element.
#include "libstats/distributions/uniform.h"
#include <windows.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using clk = std::chrono::steady_clock;
int main(int argc, char** argv) {
    SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED);
    SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << 8);
    const std::size_t n = argc > 1 ? std::atoi(argv[1]) : 51200;
    const std::size_t span = (n * 8 + 4095) / 4096 * 4096, each = 2 * span + 3 * 4096;
    constexpr int kPairs = 12, kTrials = 5, kCalls = 301;
    auto u = std::move(stats::UniformDistribution::create(-1.3, 2.9)).unwrap();
    stats::detail::PerformanceHint h;
    h.strategy = stats::detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
    std::vector<double> fresh(n), t(kCalls);
    std::mt19937 g(42);
    std::uniform_real_distribution<double> d(-1.3, 2.9);
    for (double& x : fresh) x = d(g);
    auto* decoy = static_cast<double*>(VirtualAlloc(nullptr, n * 8, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    std::vector<char*> p(kPairs);
    for (auto& x : p) x = static_cast<char*>(VirtualAlloc(nullptr, each, MEM_RESERVE, PAGE_READWRITE));
    std::vector<std::vector<double>> v(kPairs);
    for (int trial = 0; trial < kTrials; ++trial) {
        for (char* x : p) {
            VirtualAlloc(x, each, MEM_COMMIT, PAGE_READWRITE);
            std::memset(x, 0, each);
            std::memcpy(x, fresh.data(), n * 8);
        }
        for (int again = 0; again < 2; ++again)
            for (int i = 0; i < kPairs; ++i) {
                const std::span<const double> in{reinterpret_cast<double*>(p[i]), n};
                const std::span<double> out{reinterpret_cast<double*>(p[i] + span + 4096 + 2048), n};
                for (double& x : t) {
                    std::memcpy(decoy, fresh.data(), n * 8);
                    const auto a = clk::now();
                    u.getProbability(in, out, h);
                    x = std::chrono::duration<double, std::nano>(clk::now() - a).count() / double(n);
                }
                std::nth_element(t.begin(), t.begin() + kCalls / 2, t.end());
                v[i].push_back(t[kCalls / 2]);
            }
        for (char* x : p) VirtualFree(x, each, MEM_DECOMMIT);
    }
    std::printf("n %zu; per pair: trial a/b, ...\n", n);
    for (int i = 0; i < kPairs; ++i) {
        std::printf("  %p:", static_cast<void*>(p[i]));
        for (int k = 0; k < kTrials; ++k) std::printf("  %.3f/%.3f", v[i][2 * k], v[i][2 * k + 1]);
        std::puts("");
    }
}
