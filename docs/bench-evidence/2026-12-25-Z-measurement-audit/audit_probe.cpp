// Tests behind the performance-measurement audit (Z, Windows). Public batch API only.
//   inputs : VECTORIZED cost with one input set repeated, against 64 sets, at sizes the spaced
//            capture never redraws (> 16,384); and Gaussian's ramp against drawn inputs.
//   cores  : the same cells held on each physical core in turn.
//   trim   : steady cost before and after the working set is trimmed (rule 4).
// Every arm copies its input into the same buffer before each call, untimed, so the caches hold
// the same thing in every arm.
#include "bench/bench_buffers.h"
#include "bench/profile_inputs.h"
#include "bench/sustained_timing.h"
#include "libstats/libstats.h"
#include "libstats/distributions/bernoulli.h"
#include "libstats/distributions/beta.h"
#include "libstats/distributions/binomial.h"
#include "libstats/distributions/cauchy.h"
#include "libstats/distributions/chi_squared.h"
#include "libstats/distributions/discrete.h"
#include "libstats/distributions/erlang.h"
#include "libstats/distributions/exponential.h"
#include "libstats/distributions/fisher_f.h"
#include "libstats/distributions/gamma.h"
#include "libstats/distributions/gaussian.h"
#include "libstats/distributions/geometric.h"
#include "libstats/distributions/gumbel.h"
#include "libstats/distributions/half_normal.h"
#include "libstats/distributions/inverse_gamma.h"
#include "libstats/distributions/laplace.h"
#include "libstats/distributions/logistic.h"
#include "libstats/distributions/lognormal.h"
#include "libstats/distributions/negative_binomial.h"
#include "libstats/distributions/pareto.h"
#include "libstats/distributions/poisson.h"
#include "libstats/distributions/rayleigh.h"
#include "libstats/distributions/student_t.h"
#include "libstats/distributions/truncated_normal.h"
#include "libstats/distributions/uniform.h"
#include "libstats/distributions/von_mises.h"
#include "libstats/distributions/weibull.h"
#include <memory>
#include <random>
#include <span>

#include <functional>
#include <psapi.h>
#pragma comment(lib, "psapi")

using Hint = stats::detail::PerformanceHint;
using Batch = std::function<void(std::span<const double>, std::span<double>)>;
struct Case {
    std::string name, op;
    Batch f;
};
static std::vector<Case> cases;
static const Hint kV{Hint::PreferredStrategy::FORCE_VECTORIZED, std::nullopt};

template <class D>
void add(const char* name, D d) {
    auto p = std::make_shared<D>(std::move(d));
    cases.push_back({name, "PDF", [p](auto x, auto y) { p->getProbability(x, y, kV); }});
    cases.push_back({name, "LogPDF", [p](auto x, auto y) { p->getLogProbability(x, y, kV); }});
    cases.push_back({name, "CDF", [p](auto x, auto y) { p->getCumulativeProbability(x, y, kV); }});
}

static double nowNs() {
    return std::chrono::duration<double, std::nano>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static double medianCall(const Batch& f, bench_buffers::InOut& b,
                         const std::vector<std::vector<double>>& sets, std::size_t distinct,
                         int calls) {
    std::vector<double> t;
    for (int i = 0; i < calls + 8; ++i) {
        // Always read a different source block, so both arms stream the same bytes.
        const auto& src = sets[static_cast<std::size_t>(i) % sets.size()];
        std::copy(src.begin(), src.end(), b.in().begin());
        if (distinct == 1)
            std::copy(sets[0].begin(), sets[0].end(), b.in().begin());
        const double a = nowNs();
        f(b.in(), b.out());
        const double e = nowNs();
        if (i >= 8)
            t.push_back(e - a);
    }
    return bench_timing::medianOf(t);
}

static unsigned bestCpu() {
    const auto cpus = bench_timing::placementCpus();
    std::size_t pick = 0;
    for (std::size_t i = 1; i < cpus.size(); ++i)
        if (cpus[i].rank >= cpus[pick].rank)
            pick = i;
    return cpus[pick].cpu;
}

static void inputs() {
    bench_timing::pinThisThread(bestCpu(), nullptr);
    std::printf("round,case,op,n,arm,ns\n");
    for (const std::size_t n : {std::size_t{20480}, std::size_t{65536}}) {
        std::string last;
        std::vector<std::vector<double>> sets;
        bench_buffers::InOut b(n);
        for (const Case& c : cases) {
            if (c.name != last) {
                std::mt19937 gen(42);
                sets.clear();
                for (int i = 0; i < 64; ++i)
                    sets.push_back(profile_inputs::make(c.name, n, gen));
                last = c.name;
            }
            std::vector<std::vector<double>> shuffled, normal;
            if (c.name == "Gaussian") {
                std::mt19937 g(7);
                std::normal_distribution<double> nd;
                for (int i = 0; i < 64; ++i) {
                    shuffled.push_back(sets[0]);
                    std::shuffle(shuffled.back().begin(), shuffled.back().end(), g);
                    std::vector<double> v(n);
                    for (double& x : v)
                        x = nd(g);
                    normal.push_back(std::move(v));
                }
            }
            for (int round = 0; round < 3; ++round) {
                const auto put = [&](const char* arm, double ns) {
                    std::printf("%d,%s,%s,%zu,%s,%.4f\n", round, c.name.c_str(), c.op.c_str(), n,
                                arm, ns / static_cast<double>(n));
                };
                put("one", medianCall(c.f, b, sets, 1, 32));
                put("fresh", medianCall(c.f, b, sets, 64, 32));
                if (!normal.empty()) {
                    put("shuffled", medianCall(c.f, b, shuffled, 64, 32));
                    put("normal", medianCall(c.f, b, normal, 64, 32));
                }
            }
            std::fflush(stdout);
        }
    }
}

static void cores() {
    std::printf("round,cpu,rank,case,op,n,ns,ref,tput\n");
    constexpr std::size_t n = 10000;
    for (int round = 0; round < 3; ++round)
        for (const auto& cpu : bench_timing::placementCpus()) {
            bench_timing::SavedAffinity saved;
            bench_timing::pinThisThread(cpu.cpu, &saved);
            bench_timing::busyGap(100000.0);
            for (const Case& c : cases) {
                if (!((c.name == "Gaussian" && c.op != "CDF") ||
                      (c.name == "Exponential" && c.op == "CDF") ||
                      (c.name == "Gamma" && c.op == "CDF") || (c.name == "Beta" && c.op == "PDF")))
                    continue;
                std::mt19937 gen(42);
                bench_buffers::InOut b(n);
                const auto x = profile_inputs::make(c.name, n, gen);
                std::copy(x.begin(), x.end(), b.in().begin());
                const auto t = bench_timing::timeCell([&] { c.f(b.in(), b.out()); },
                                                      {0.03, 0.1, 0.0005, 7});
                std::printf("%d,%u,%ld,%s,%s,%zu,%.4f,%.4f,%.4f\n", round, cpu.cpu, cpu.rank,
                            c.name.c_str(), c.op.c_str(), n, t.median_ns / n, t.ref_step_ns,
                            t.tput_step_ns);
            }
            bench_timing::restoreThisThread(saved);
        }
    // Where does an unheld caller run? 2,000 samples, 1 ms of work each.
    unsigned seen[64] = {};
    for (int i = 0; i < 2000; ++i) {
        bench_timing::busyGap(1000.0);
        ++seen[GetCurrentProcessorNumber() % 64];
    }
    for (unsigned i = 0; i < 64; ++i)
        if (seen[i])
            std::fprintf(stderr, "unheld caller on cpu %u: %u of 2000\n", i, seen[i]);
}

static void trim() {
    bench_timing::pinThisThread(bestCpu(), nullptr);
    std::printf("case,op,n,before,first_us,after,again\n");
    constexpr std::size_t n = 256;
    for (const Case& c : cases) {
        std::mt19937 gen(42);
        bench_buffers::InOut b(n);
        const auto x = profile_inputs::make(c.name, n, gen);
        std::copy(x.begin(), x.end(), b.in().begin());
        const auto steady = [&] {
            return bench_timing::timeCell([&] { c.f(b.in(), b.out()); },
                                          {0.02, 0.05, 0.0002, 7})
                       .median_ns /
                   n;
        };
        const double before = steady();
        EmptyWorkingSet(GetCurrentProcess());
        const double a = nowNs();
        c.f(b.in(), b.out());
        const double first = nowNs() - a;
        const double after = steady();
        EmptyWorkingSet(GetCurrentProcess());
        const double again = steady();
        std::printf("%s,%s,%zu,%.4f,%.1f,%.4f,%.4f\n", c.name.c_str(), c.op.c_str(), n, before,
                    first / 1000.0, after, again);
        std::fflush(stdout);
    }
}

// One case in its own process, nothing trimmed: steady cost, then again after every page of the
// program's read-only data has been read once.
static void fresh(const std::string& name, const std::string& op) {
    bench_timing::pinThisThread(bestCpu(), nullptr);
    constexpr std::size_t n = 256;
    for (const Case& c : cases) {
        if (c.name != name || c.op != op)
            continue;
        std::mt19937 gen(42);
        bench_buffers::InOut b(n);
        const auto x = profile_inputs::make(c.name, n, gen);
        std::copy(x.begin(), x.end(), b.in().begin());
        const auto steady = [&] {
            return bench_timing::timeCell([&] { c.f(b.in(), b.out()); }, {0.02, 0.05, 0.0002, 7}).median_ns / n;
        };
        const double before = steady();
        const auto* base = reinterpret_cast<const unsigned char*>(GetModuleHandleW(nullptr));
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + reinterpret_cast<const IMAGE_DOS_HEADER*>(base)->e_lfanew);
        volatile unsigned char sink = 0;
        // one section at a time, so the section that matters is named
        const auto* sec = IMAGE_FIRST_SECTION(nt);
        std::printf("%s,%s,%.3f", name.c_str(), op.c_str(), before);
        for (unsigned i = 0; i < nt->FileHeader.NumberOfSections; ++i) {
            for (DWORD at = 0; at < sec[i].Misc.VirtualSize; at += 4096)
                sink = base[sec[i].VirtualAddress + at];
            std::printf(",%.8s=%.3f", reinterpret_cast<const char*>(sec[i].Name), steady());
        }
        std::printf("\n");
    }
}

// Trim, confirm slow, then read one page at a time until the cost falls: names the page.
static void page(const std::string& name, const std::string& op) {
    bench_timing::pinThisThread(bestCpu(), nullptr);
    constexpr std::size_t n = 256;
    for (const Case& c : cases) {
        if (c.name != name || c.op != op)
            continue;
        std::mt19937 gen(42);
        bench_buffers::InOut b(n);
        const auto x = profile_inputs::make(c.name, n, gen);
        std::copy(x.begin(), x.end(), b.in().begin());
        const auto quick = [&] {
            double best = 1e9;
            for (int k = 0; k < 200; ++k) {
                const double a = nowNs();
                for (int j = 0; j < 4; ++j) c.f(b.in(), b.out());
                best = std::min(best, (nowNs() - a) / (4.0 * n));
            }
            return best;
        };
        for (int i = 0; i < 2000; ++i) c.f(b.in(), b.out());
        const double before = quick();
        EmptyWorkingSet(GetCurrentProcess());
        double last = quick();
        std::printf("%s,%s,before=%.3f,trimmed=%.3f", name.c_str(), op.c_str(), before, last);
        const auto* base = reinterpret_cast<const unsigned char*>(GetModuleHandleW(nullptr));
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + reinterpret_cast<const IMAGE_DOS_HEADER*>(base)->e_lfanew);
        const auto* sec = IMAGE_FIRST_SECTION(nt);
        volatile unsigned char sink = 0;
        for (unsigned i = 0; i < nt->FileHeader.NumberOfSections; ++i)
            for (DWORD at = 0; at < sec[i].Misc.VirtualSize && last > 1.1 * before; at += 4096) {
                sink = base[sec[i].VirtualAddress + at];
                const double now = quick();
                if (now < 0.9 * last) {
                    std::printf(",rva=%lx:%.3f->%.3f", sec[i].VirtualAddress + at, last, now);
                    last = now;
                }
            }
        std::printf(",end=%.3f\n", last);
    }
}

int main(int argc, char** argv) {
    SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED);
    PROCESS_POWER_THROTTLING_STATE s{1, 1, 0};
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &s, sizeof(s));
    using namespace stats;
    add("Uniform", UniformDistribution::create(0.0, 1.0).unwrap());
    add("Gaussian", GaussianDistribution::create(0.0, 1.0).unwrap());
    add("Exponential", ExponentialDistribution::create(1.0).unwrap());
    add("Discrete", DiscreteDistribution::create(0, 10).unwrap());
    add("Poisson", PoissonDistribution::create(3.5).unwrap());
    add("Gamma", GammaDistribution::create(2.0, 1.0).unwrap());
    add("StudentT", StudentTDistribution::create(5.0).unwrap());
    add("Beta", BetaDistribution::create(2.0, 5.0).unwrap());
    add("ChiSquared", ChiSquaredDistribution::create(4.0).unwrap());
    add("LogNormal", LogNormalDistribution::create(0.0, 1.0).unwrap());
    add("Pareto", ParetoDistribution::create(1.0, 2.0).unwrap());
    add("Weibull", WeibullDistribution::create(2.0, 1.0).unwrap());
    add("Rayleigh", RayleighDistribution::create(1.0).unwrap());
    add("VonMises", VonMisesDistribution::create(0.0, 2.0).unwrap());
    add("Binomial", BinomialDistribution::create(20, 0.5).unwrap());
    add("NegBinomial", NegativeBinomialDistribution::create(5.0, 0.5).unwrap());
    add("Geometric", GeometricDistribution::create(0.5).unwrap());
    add("Laplace", LaplaceDistribution::create(0.0, 1.0).unwrap());
    add("Cauchy", CauchyDistribution::create(0.0, 1.0).unwrap());
    add("Logistic", LogisticDistribution::create(0.0, 1.0).unwrap());
    add("Gumbel", GumbelDistribution::create(0.0, 1.0).unwrap());
    add("HalfNormal", HalfNormalDistribution::create(1.0).unwrap());
    add("TruncatedNormal", TruncatedNormalDistribution::create(0.0, 1.0, -2.0, 2.0).unwrap());
    add("Bernoulli", BernoulliDistribution::create(0.5).unwrap());
    add("Erlang", ErlangDistribution::create(2, 1.0).unwrap());
    add("FisherF", FDistribution::create(5.0, 10.0).unwrap());
    add("InverseGamma", InverseGammaDistribution::create(3.0, 2.0).unwrap());
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "inputs")
        inputs();
    else if (mode == "cores")
        cores();
    else if (mode == "trim")
        trim();
    else if (mode == "page" && argc > 3)
        page(argv[2], argv[3]);
    else if (mode == "fresh" && argc > 3)
        fresh(argv[2], argv[3]);
    else
        return 2;
    return 0;
}
