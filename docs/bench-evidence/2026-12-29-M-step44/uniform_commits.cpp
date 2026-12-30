// Times Uniform(0.4, 3.1) batch PDF, VECTORIZED, one library per binary. Prints ns per element.
#include "libstats/distributions/uniform.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <pthread.h>
#include <random>
#include <span>
#include <vector>
#include <algorithm>
int main() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    auto d = stats::UniformDistribution(0.4, 3.1);
    stats::detail::PerformanceHint h;
    h.strategy = stats::detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
    for (std::size_t n : {4096, 16384, 102400}) {
        std::vector<double> x(n), r(n);
        std::mt19937_64 g(1); std::uniform_real_distribution<double> u(0.0, 3.5);
        for (auto& v : x) v = u(g);
        const int reps = int(20000000 / n);
        std::vector<double> t;
        for (int k = 0; k < 9; ++k) {
            auto a = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) d.getProbability(std::span<const double>(x), std::span<double>(r), h);
            auto b = std::chrono::steady_clock::now();
            t.push_back(std::chrono::duration<double, std::nano>(b - a).count() / double(reps) / double(n));
        }
        std::sort(t.begin(), t.end());
        std::printf("%zu %.4f\n", n, t[4]);
    }
}
