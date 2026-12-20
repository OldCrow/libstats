// test_code_layout: libstats' kernel costs must not depend on where the linker places the library.
//
// On Skylake-family Intel CPUs (the JCC erratum) a hot loop's speed depends on its position within
// 32- and 64-byte blocks. Without cmake/CodeLayout.cmake's options, Cauchy PDF took 1.30x as many
// cycles at some link offsets as at others on K (Kaby Lake); with them, 1.004x
// (docs/bench-evidence/2026-12-17-kabylake-avx-sse-state/).
//
// Usage: test_code_layout <probe_pad0> <probe_pad16> <probe_pad32> <probe_pad48>
// Each probe (code_layout_probe.cpp) is the same program linked with a different pad ahead of the
// static library. This driver runs them in rotating order for kRounds rounds, takes each kernel's
// minimum per pad over the rounds, and fails if any kernel's largest minimum exceeds its smallest
// by more than kMaxRatio. The minimum, because interference (a busy sibling hyperthread, a clock
// dip inside a call) only adds time and can last through several of a 2-second test's rounds, while
// a placement effect is present in every round. On x86-64 it guards cmake/CodeLayout.cmake's
// options; on AArch64, where none are applied, it checks that none are needed.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#ifdef _WIN32
    #define popen _popen
    #define pclose _pclose
#endif

namespace {

constexpr int kRounds = 9;
constexpr double kMaxRatio = 1.08;

bool runProbe(const std::string& exe, std::map<std::string, double>& out) {
    FILE* pipe = popen(("\"" + exe + "\"").c_str(), "r");
    if (pipe == nullptr) {
        return false;
    }
    // One "name value" pair a line. fgets and strtod, not fscanf: the MSVC CRT deprecates the
    // scanf family under clang-cl, and the build is warning-free.
    char line[256];
    while (std::fgets(line, sizeof line, pipe) != nullptr) {
        const std::string s(line);
        const std::size_t sp = s.find(' ');
        if (sp == 0 || sp == std::string::npos) {
            break;
        }
        char* end = nullptr;
        const double value = std::strtod(s.c_str() + sp + 1, &end);
        if (end == s.c_str() + sp + 1) {
            break;
        }
        out[s.substr(0, sp)] = value;
    }
    return pclose(pipe) == 0 && !out.empty();
}

double minimum(const std::vector<double>& v) {
    return *std::min_element(v.begin(), v.end());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <probe> <probe> [...]\n", argv[0]);
        return 2;
    }
    const std::vector<std::string> probes(argv + 1, argv + argc);
    const std::size_t n = probes.size();

    // samples[kernel][probe] = one value per round
    std::map<std::string, std::vector<std::vector<double>>> samples;
    for (int round = 0; round < kRounds; ++round) {
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t i = (k + static_cast<std::size_t>(round)) % n;  // rotate the order
            std::map<std::string, double> result;
            if (!runProbe(probes[i], result)) {
                std::fprintf(stderr, "FAIL: probe %s did not run\n", probes[i].c_str());
                return 1;
            }
            for (const auto& [kernel, value] : result) {
                auto& per = samples[kernel];
                per.resize(n);
                per[i].push_back(value);
            }
        }
    }

    bool ok = true;
    std::printf("%-20s", "kernel");
    for (std::size_t i = 0; i < n; ++i) {
        std::printf(" %10s", ("probe" + std::to_string(i)).c_str());
    }
    std::printf(" %8s\n", "max/min");
    for (const auto& [kernel, per] : samples) {
        std::vector<double> mins;
        for (const auto& v : per) {
            if (v.size() != static_cast<std::size_t>(kRounds)) {
                std::fprintf(stderr, "FAIL: %s missing from some probe runs\n", kernel.c_str());
                return 1;
            }
            mins.push_back(minimum(v));
        }
        const auto [lo, hi] = std::minmax_element(mins.begin(), mins.end());
        const double ratio = *hi / *lo;
        std::printf("%-20s", kernel.c_str());
        for (const double m : mins) {
            std::printf(" %10.4f", m);
        }
        std::printf(" %8.3f%s\n", ratio, ratio > kMaxRatio ? "  FAIL" : "");
        ok = ok && ratio <= kMaxRatio;
    }
    if (!ok) {
        std::printf(
            "FAIL: a kernel's cost depends on link placement by more than %.0f%%; are "
            "cmake/CodeLayout.cmake's options applied (LIBSTATS_STABLE_CODE_LAYOUT)?\n",
            (kMaxRatio - 1.0) * 100.0);
        return 1;
    }
    std::printf("PASS: every kernel within %.0f%% across link offsets\n",
                (kMaxRatio - 1.0) * 100.0);
    return 0;
}
