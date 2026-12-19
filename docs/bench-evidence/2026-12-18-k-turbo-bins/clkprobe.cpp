// Standalone clock-state probe for K. The main thread times the same
// dependent xorshift-multiply chain as tools/bench/sustained_timing.h
// (4096 steps) back to back for --seconds, while --spinners threads busy-loop.
// --duty-ms N makes each spinner run N ms of every 100 ms instead of always.
// Prints one CSV row per sample (t_ms,ns_per_step) to --out, and a summary.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static volatile std::uint64_t g_sink;
static std::atomic<bool> g_stop{false};

static double refStepNs() {
    using C = std::chrono::steady_clock;
    std::uint64_t a = g_sink | 1;
    auto t0 = C::now();
    for (int i = 0; i < 4096; ++i) a = (a ^ (a >> 29)) * 0xbf58476d1ce4e5b9ULL;
    auto t1 = C::now();
    g_sink = a;
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / 4096.0;
}

static void spinner(int duty_ms) {
    using C = std::chrono::steady_clock;
    std::uint64_t a = 12345;
    while (!g_stop.load(std::memory_order_relaxed)) {
        if (duty_ms <= 0) {
            for (int i = 0; i < 100000; ++i) a = a * 6364136223846793005ULL + 1;
        } else {
            auto end = C::now() + std::chrono::milliseconds(duty_ms);
            while (C::now() < end) a = a * 6364136223846793005ULL + 1;
            std::this_thread::sleep_for(std::chrono::milliseconds(100 - duty_ms));
        }
    }
    g_sink = a;
}

int main(int argc, char** argv) {
    int spinners = 0, duty = 0;
    double seconds = 10;
    const char* out = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--spinners")) spinners = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--seconds")) seconds = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--duty-ms")) duty = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--out")) out = argv[++i];
    }
    std::vector<std::thread> th;
    for (int i = 0; i < spinners; ++i) th.emplace_back(spinner, duty);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));  // let spinners settle

    using C = std::chrono::steady_clock;
    std::vector<std::pair<double, double>> s;
    s.reserve(static_cast<size_t>(seconds * 200000));
    auto t0 = C::now();
    for (;;) {
        double v = refStepNs();
        double t = std::chrono::duration<double, std::milli>(C::now() - t0).count();
        s.emplace_back(t, v);
        if (t > seconds * 1000) break;
    }
    g_stop = true;
    for (auto& t : th) t.join();

    if (out) {
        FILE* f = std::fopen(out, "w");
        std::fprintf(f, "t_ms,ns_per_step\n");
        for (auto& p : s) std::fprintf(f, "%.3f,%.5f\n", p.first, p.second);
        std::fclose(f);
    }
    // Level shares: ns/step -> GHz assuming the 3.9 GHz level is the fastest.
    std::vector<double> v;
    for (auto& p : s) v.push_back(p.second);
    std::vector<double> sorted = v;
    std::sort(sorted.begin(), sorted.end());
    double p1 = sorted[sorted.size() / 100];
    const double edges[] = {1.33, 1.385, 1.425, 1.455, 1.5};
    const char* names[] = {"3.9", "3.7", "3.6", "3.5", "3.4", "out"};
    long cnt[6] = {};
    for (double x : v) {
        int k = 0;
        while (k < 5 && x >= edges[k]) ++k;
        ++cnt[k];
    }
    std::printf("spinners=%d duty=%d samples=%zu p1=%.4f median=%.4f |", spinners, duty, v.size(), p1,
                sorted[sorted.size() / 2]);
    for (int k = 0; k < 6; ++k) std::printf(" %s:%.3f", names[k], double(cnt[k]) / v.size());
    std::printf("\n");
    return 0;
}
