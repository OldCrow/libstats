// The timing probes of "Way ahead to v3.0.0", step 2 (PLAN.md; docs/PLACEMENT_SENSITIVITY_AUDIT.md,
// section 4; issue #353). One mode per question; scripts/probe_run.py runs them all behind a quiet
// gate and scripts/probe_analyze.py reads the result. Numbers from any other run are not records.
//
//   alias      P1  How slow is a batch whose output sits a little past its input modulo 4 KiB, and
//                  does walking backward, or going through a stack block, avoid it? Bare loops per
//                  SIMD tier, and three library kernels. With both buffers 0 and 16 bytes past a
//                  64-byte line (F9).
//   pages      P1  The same question for the worst of 32 page spacings, at 1,024 to 32,768
//   elements.
//                  On Zen 4 the slowdown needs one page spacing in sixteen, and which one differs
//                  between allocations; alias, with one spacing, misses it.
//   blocking   P2  Is one VECTORIZED call over a long span slower than the same work in blocks of
//                  1,024 or 512 elements?
//   fixup      P3  What does the separate edge pass cost against a guarded one and against edges
//                  settled in the same pass (F3, #361)? Inputs all inside, or half outside, in
//                  random or sorted order.
//   scratch    P4  Does a kernel with an internal scratch buffer have slow positions of the
//                  caller's buffers relative to it? Both buffers move together through a page.
//   pool       P5  PARALLEL cost of cheap kernels; run from two builds, with and without
//                  slicejob_layout.patch.
//   ownership  P7  Does PARALLEL look cheaper when the caller never rewrites its input or reads
//                  its output between batches (F8)?
//   params    #353 Per-element VECTORIZED cost across parameters, against the parameters and
//                  inputs the dispatch tables are derived from.
//   spacings  4.4  Every one of 32 page spacings timed by itself, where pages keeps the slowest: is
//                  the same spacing slow in each pass? On the system's own page size.
//   align     4.4  What does an output 8 or 16 bytes off a 32-byte boundary cost, and does a short
//                  first call, after which the output is aligned, win it back (F9)?
//   alignshort  4.4  As align, from 256 to 2,048 elements: is the library's own limit right?
//   slowcells 4.4  How long does a slow spell last on K? One bare loop, timed without a break
//                  and in cells of 0.12, 0.25 and 0.4 s, on one pair of buffers and on fresh ones.
//   self-test      Checks the probe itself: every variant of a loop returns the same bits, and
//                  buffers land where the mode says. Times nothing.
//
// Usage: placement_probe MODE [--round N]   CSV on stdout, notes on stderr. Odd rounds take the
// arms in reverse order. LIBSTATS_BENCH_CELL_* and LIBSTATS_BENCH_PIN_SPINNERS as everywhere.
#include "bench/profile_inputs.h"
#include "bench/sustained_timing.h"
#include "libstats/distributions/bernoulli.h"
#include "libstats/distributions/beta.h"
#include "libstats/distributions/binomial.h"
#include "libstats/distributions/cauchy.h"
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
#include "libstats/distributions/student_t.h"
#include "libstats/distributions/truncated_normal.h"
#include "libstats/distributions/uniform.h"
#include "libstats/distributions/von_mises.h"
#include "libstats/distributions/weibull.h"
#include "libstats/platform/cpu_detection.h"
#include "libstats/platform/simd_policy.h"
#include "libstats/platform/thread_pool.h"
#include "probe_loops.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef _WIN32
    #include <unistd.h>
#endif

namespace {

using Hint = stats::detail::PerformanceHint;
using In = std::span<const double>;
using Out = std::span<double>;

volatile double g_sink = 0.0;  // keeps the reads of "consumed" alive

constexpr std::size_t kPage = 4096;
constexpr double kSpacedGapUs = 2000.0;  // the gap the tables are captured with

Hint forced(Hint::PreferredStrategy s) {
    Hint h;
    h.strategy = s;
    return h;
}
const Hint kVectorized = forced(Hint::PreferredStrategy::FORCE_VECTORIZED);
const Hint kParallel = forced(Hint::PreferredStrategy::FORCE_PARALLEL);

/// An input and an output of n doubles at chosen page offsets: the input `shift` bytes past a page
/// boundary, the output `gap` bytes past the input's page offset.
class Buffers {
   public:
    Buffers(std::size_t n, std::size_t shift, std::size_t gap) : n_(n) {
        const std::size_t span = (n * sizeof(double) + kPage - 1) / kPage * kPage;
        in_at_ = shift;
        out_at_ = span + 2 * kPage + shift + gap;
        const std::size_t bytes = out_at_ + span + kPage;
        block_ = static_cast<std::byte*>(::operator new(bytes, std::align_val_t{kPage}));
        std::memset(block_, 0, bytes);  // first touch
    }
    ~Buffers() { ::operator delete(block_, std::align_val_t{kPage}); }
    Buffers(const Buffers&) = delete;
    Buffers& operator=(const Buffers&) = delete;

    Out in() const { return {static_cast<double*>(static_cast<void*>(block_ + in_at_)), n_}; }
    Out out() const { return {static_cast<double*>(static_cast<void*>(block_ + out_at_)), n_}; }

   private:
    std::size_t n_;
    std::size_t in_at_ = 0;
    std::size_t out_at_ = 0;
    std::byte* block_ = nullptr;
};

/// One distribution at one parameter point.
struct Case {
    std::string name;
    std::string params;
    std::function<void(In, Out, const Hint&)> pdf, logpdf, cdf;
    std::function<double(double)> quantile;

    const std::function<void(In, Out, const Hint&)>& op(const std::string& which) const {
        return which == "PDF" ? pdf : which == "LogPDF" ? logpdf : cdf;
    }
};

template <class R>
Case makeCase(std::string name, std::string params, R result) {
    using D = std::remove_cvref_t<decltype(result.unwrap())>;
    const auto d = std::make_shared<const D>(std::move(result.unwrap()));
    return {std::move(name),
            std::move(params),
            [d](In x, Out y, const Hint& h) { d->getProbability(x, y, h); },
            [d](In x, Out y, const Hint& h) { d->getLogProbability(x, y, h); },
            [d](In x, Out y, const Hint& h) { d->getCumulativeProbability(x, y, h); },
            [d](double p) { return d->getQuantile(p); }};
}

/// Draws from the distribution itself, by inversion: the inputs a caller of it would have.
void fillFromQuantiles(const Case& c, Out x, std::mt19937& gen) {
    std::uniform_real_distribution<double> u(0.001, 0.999);
    for (double& v : x)
        v = c.quantile(u(gen));
}

unsigned defaultSpinners() {
#if defined(__x86_64__) || defined(_M_X64)
    const unsigned physical = stats::arch::get_physical_core_count();
    return physical > 1 ? physical - 1 : 0;
#else
    return 0;
#endif
}

class Probe {
   public:
    Probe(std::string mode, int round) : mode_(std::move(mode)), reversed_(round % 2 != 0) {
        bench_timing::enableVectorWarm(stats::arch::supports_avx());
        // The pool before the pin: on Linux a thread created later would inherit its affinity.
        [[maybe_unused]] auto& pool = stats::ParallelUtils::getGlobalThreadPool();
        pin_ = std::make_unique<bench_timing::ClockPin>(
            bench_timing::pinSpinnersFromEnv(defaultSpinners()));
        pin_->report(stderr, "start");
        std::printf("probe,case,params,op,n,arm,x,ns,min_ns,ref_step_ns,tput_step_ns\n");
    }
    ~Probe() { pin_->report(stderr, "end"); }
    Probe(const Probe&) = delete;
    Probe& operator=(const Probe&) = delete;

    struct Arm {
        std::string name;
        long x;
        std::function<bench_timing::CellTiming()> time;
        bool single_threaded = true;
    };

    /// Times the arms of one comparison next to each other, in reverse order on odd rounds.
    void compare(const std::string& name, const std::string& params, const std::string& op,
                 std::size_t n, std::vector<Arm> arms) {
        if (reversed_)
            std::reverse(arms.begin(), arms.end());
        for (const Arm& a : arms) {
            const bench_timing::CellTiming t = pin_->time(a.single_threaded, a.time);
            const double per = static_cast<double>(n);
            std::printf("%s,%s,%s,%s,%zu,%s,%ld,%.5f,%.5f,%.5f,%.5f\n", mode_.c_str(), name.c_str(),
                        params.c_str(), op.c_str(), n, a.name.c_str(), a.x, t.median_ns / per,
                        t.min_ns / per, t.ref_step_ns, t.tput_step_ns);
        }
        std::fflush(stdout);
    }

   private:
    std::string mode_;
    bool reversed_;
    std::unique_ptr<bench_timing::ClockPin> pin_;
};

/// The default budget scaled down: these modes have hundreds of cells of an L1-sized batch.
bench_timing::CellBudget shortBudget(double factor) {
    bench_timing::CellBudget b = bench_timing::cellBudgetFromEnv();
    b.warmup_s *= factor;
    b.timed_s *= factor;
    return b;
}

std::vector<const probe::Loops*> supportedLoops() {
    std::vector<const probe::Loops*> v{&probe::loops_base};
#ifdef PROBE_X86_TIERS
    if (stats::arch::supports_avx())
        v.push_back(&probe::loops_avx);
    if (stats::arch::supports_avx2())
        v.push_back(&probe::loops_avx2);
    if (stats::arch::supports_avx512())
        v.push_back(&probe::loops_avx512);
#endif
    return v;
}

// Cases with general parameters: the standard ones take special paths (F11).
Case gaussian() {
    return makeCase("Gaussian", "0.7;1.9", stats::GaussianDistribution::create(0.7, 1.9));
}
Case uniform() {
    return makeCase("Uniform", "0.4;3.1", stats::UniformDistribution::create(0.4, 3.1));
}
Case laplace() {
    return makeCase("Laplace", "0.7;1.3", stats::LaplaceDistribution::create(0.7, 1.3));
}
Case exponential() {
    return makeCase("Exponential", "1.7", stats::ExponentialDistribution::create(1.7));
}
Case lognormal() {
    return makeCase("LogNormal", "0.3;0.8", stats::LogNormalDistribution::create(0.3, 0.8));
}

// Offsets within half a page of an alias. Each is timed together with the offset half a page
// further on (kPage / 2), which crosses cache lines the same way but cannot alias: near against far
// is the alias alone, and far against far is the misalignment alone.
constexpr long kNearGaps[] = {0,   8,   16,  24,  32,   48,   64,   80,   96,  128,
                              192, 256, 384, 512, 1024, 4000, 4032, 4064, 4080};

std::vector<long> aliasGaps() {
    std::vector<long> gaps;
    for (const long gap : kNearGaps) {
        gaps.push_back(gap);
        gaps.push_back((gap + static_cast<long>(kPage) / 2) % static_cast<long>(kPage));
    }
    return gaps;
}

void runAlias(Probe& p) {
    const auto budget = shortBudget(0.12);
    constexpr std::size_t n = 1024;  // both buffers in L1
    for (const long shift : {0L, 16L}) {
        const std::string params = "shift" + std::to_string(shift);
        for (const probe::Loops* l : supportedLoops())
            for (const auto& [name, fn] :
                 {std::pair{"forward", l->forward}, std::pair{"backward", l->backward},
                  std::pair{"buffered", l->buffered}}) {
                std::vector<Probe::Arm> arms;
                for (const long gap : aliasGaps()) {
                    const auto b = std::make_shared<Buffers>(n, static_cast<std::size_t>(shift),
                                                             static_cast<std::size_t>(gap));
                    std::iota(b->in().begin(), b->in().end(), 0.0);
                    const auto f = fn;
                    arms.push_back({name, gap, [b, f, budget] {
                                        return bench_timing::timeCell(
                                            [&] { f(b->in().data(), b->out().data(), n); }, budget);
                                    }});
                }
                p.compare(std::string("loop-") + l->tier, params, "add", n, std::move(arms));
            }
        for (const auto& [c, op] : {std::pair{gaussian(), "LogPDF"}, std::pair{laplace(), "LogPDF"},
                                    std::pair{uniform(), "CDF"}}) {
            std::mt19937 gen(42);
            std::vector<double> x(n);
            fillFromQuantiles(c, x, gen);
            std::vector<Probe::Arm> arms;
            for (const long gap : aliasGaps()) {
                const auto b = std::make_shared<Buffers>(n, static_cast<std::size_t>(shift),
                                                         static_cast<std::size_t>(gap));
                std::copy(x.begin(), x.end(), b->in().begin());
                const auto f = c.op(op);
                arms.push_back({"library", gap, [b, f, budget] {
                                    return bench_timing::timeCell(
                                        [&] { f(b->in(), b->out(), kVectorized); }, budget);
                                }});
            }
            p.compare(c.name, params, op, n, std::move(arms));
        }
    }
}

using Kernel = std::function<void(const double*, double*, std::size_t)>;

/// An input, and an output that can start any of 32 whole pages further on. Zen 4 slows only some
/// page pairs, a set that repeats every 16 pages in some blocks and is irregular in others
/// (consistent with a match on physical address bits 0-15, which a program cannot see).
class PageSweep {
   public:
    static constexpr std::size_t kSpacings = 32;

    PageSweep(std::size_t n, std::size_t shift, std::size_t gap)
        : n_(n),
          shift_(shift),
          gap_(gap),
          first_out_((n * sizeof(double) + kPage - 1) / kPage * kPage + kPage),
          block_(n + (first_out_ + (kSpacings + 2) * kPage) / sizeof(double), 0, 0) {}

    double* in() const { return at(shift_); }
    /// The output at the gap, or half a page from it, where it cannot alias.
    double* out(bool control) const {
        const std::size_t offset = control ? (gap_ + kPage / 2) % kPage : gap_;
        return at(first_out_ + spacing_ * kPage + shift_ + offset);
    }

    /// Keeps the spacing at which the kernel is slowest. A quick screen, taken before the cell is
    /// timed, so that the timed value is not the one it was chosen by.
    void chooseWorst(const Kernel& f) {
        using Clock = std::chrono::steady_clock;
        const std::size_t calls = 1 + 8192 / n_;
        std::array<double, kSpacings> best;
        best.fill(std::numeric_limits<double>::max());
        for (int round = 0; round < 7; ++round)
            for (spacing_ = 0; spacing_ < kSpacings; ++spacing_) {
                f(in(), out(false), n_);
                const auto start = Clock::now();
                for (std::size_t c = 0; c < calls; ++c)
                    f(in(), out(false), n_);
                const std::chrono::duration<double> took = Clock::now() - start;
                best[spacing_] = std::min(best[spacing_], took.count());
            }
        spacing_ =
            static_cast<std::size_t>(std::max_element(best.begin(), best.end()) - best.begin());
    }

   private:
    double* at(std::size_t bytes) const { return block_.in().data() + bytes / sizeof(double); }

    std::size_t n_;
    std::size_t shift_;
    std::size_t gap_;
    std::size_t first_out_;
    std::size_t spacing_ = 0;
    Buffers block_;
};

void runPages(Probe& p) {
    const auto budget = shortBudget(0.12);
    const probe::Loops* const native = supportedLoops().back();
    for (const std::size_t n : {std::size_t{1024}, std::size_t{16384}, std::size_t{32768}})
        for (const std::size_t shift : {std::size_t{0}, std::size_t{16}}) {
            const std::string params = "shift" + std::to_string(shift);
            const auto measure = [&](const std::string& name, const std::string& op,
                                     const std::string& arm, const std::vector<double>& x,
                                     const Kernel& f) {
                std::vector<Probe::Arm> arms;
                for (const std::size_t gap : {0, 16, 32, 64, 96, 128, 256, 1024, 4032}) {
                    const auto b = std::make_shared<PageSweep>(n, shift, gap);
                    std::copy(x.begin(), x.end(), b->in());
                    b->chooseWorst(f);
                    for (const bool control : {false, true})
                        arms.push_back({control ? arm + "-control" : arm, static_cast<long>(gap),
                                        [b, f, n, control, budget] {
                                            return bench_timing::timeCell(
                                                [&] { f(b->in(), b->out(control), n); }, budget);
                                        }});
                }
                p.compare(name, params, op, n, std::move(arms));
            };
            std::vector<double> x(n);
            std::iota(x.begin(), x.end(), 0.0);
            const std::string loop = std::string("loop-") + native->tier;
            measure(loop, "add", "forward", x, native->forward);
            measure(loop, "add", "backward", x, native->backward);
            measure(loop, "add", "buffered", x, native->buffered);
            for (const auto& [c, op] :
                 {std::pair{gaussian(), "LogPDF"}, std::pair{laplace(), "LogPDF"},
                  std::pair{uniform(), "CDF"}}) {
                std::mt19937 gen(42);
                fillFromQuantiles(c, x, gen);
                const auto batch = c.op(op);
                measure(c.name, op, "library", x,
                        [batch](const double* in, double* out, std::size_t m) {
                            batch({in, m}, {out, m}, kVectorized);
                        });
            }
        }
}

void runBlocking(Probe& p) {
    const std::vector<std::pair<Case, std::string>> cases = {
        {gaussian(), "PDF"},
        {gaussian(), "LogPDF"},
        {gaussian(), "CDF"},
        {exponential(), "LogPDF"},
        {laplace(), "LogPDF"},
        {uniform(), "CDF"},
        {makeCase("HalfNormal", "1.7", stats::HalfNormalDistribution::create(1.7)), "PDF"},
        {makeCase("Pareto", "1.3;2.4", stats::ParetoDistribution::create(1.3, 2.4)), "LogPDF"},
        {makeCase("StudentT", "5", stats::StudentTDistribution::create(5.0)), "LogPDF"},
        // Already works in blocks of 512 (src/batch_scratch.h): the control, which must not move.
        {lognormal(), "LogPDF"},
    };
    for (const auto& [c, op] : cases)
        for (const std::size_t n : {std::size_t{1024}, std::size_t{4096}, std::size_t{32768},
                                    std::size_t{102400}, std::size_t{512000}}) {
            const auto b = std::make_shared<Buffers>(n, 0, kPage / 2);
            std::mt19937 gen(42);
            fillFromQuantiles(c, b->in(), gen);
            const auto f = c.op(op);
            std::vector<Probe::Arm> arms;
            for (const std::size_t block : {n, std::size_t{1024}, std::size_t{512}}) {
                arms.push_back(
                    {block == n ? "whole" : "blocked", static_cast<long>(block), [b, f, n, block] {
                         return bench_timing::timeCell([&] {
                             const In x = b->in();
                             const Out y = b->out();
                             for (std::size_t o = 0; o < n; o += block)
                                 f(x.subspan(o, block), y.subspan(o, block), kVectorized);
                         });
                     }});
            }
            if (n == 1024)  // the block of 1,024 is the whole call
                arms.erase(arms.begin() + 1);
            p.compare(c.name, c.params, op, n, std::move(arms));
        }
}

std::size_t systemPage() {
#ifdef _WIN32
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return info.dwPageSize;
#else
    return static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
#endif
}

void runSpacings(Probe& p) {
    const auto budget = shortBudget(0.12);
    const std::size_t page = systemPage();
    for (const std::size_t n : {std::size_t{1024}, std::size_t{16384}})
        for (const auto& [c, op] : {std::pair{gaussian(), "LogPDF"}, std::pair{laplace(), "LogPDF"},
                                    std::pair{uniform(), "CDF"}}) {
            const std::size_t bytes = n * sizeof(double);
            const std::size_t first_out = (bytes + page - 1) / page * page + page;
            // One block for every gap and spacing, so that they differ in nothing else. The input
            // starts a system page.
            const auto b = std::make_shared<Buffers>(
                (first_out + (PageSweep::kSpacings + 2) * page + bytes + page) / sizeof(double), 0,
                0);
            const auto at = reinterpret_cast<std::uintptr_t>(b->in().data());
            double* const in = b->in().data() + (page - at % page) % page / sizeof(double);
            std::mt19937 gen(42);
            fillFromQuantiles(c, {in, n}, gen);
            const auto f = c.op(op);
            for (const std::size_t gap : {std::size_t{32}, std::size_t{64}, std::size_t{96},
                                          std::size_t{128}, kPage / 2 + 64}) {
                std::vector<Probe::Arm> arms;
                for (std::size_t s = 0; s < PageSweep::kSpacings; ++s) {
                    double* const out = in + (first_out + s * page + gap) / sizeof(double);
                    arms.push_back({"library", static_cast<long>(s), [b, f, in, out, n, budget] {
                                        return bench_timing::timeCell(
                                            [&] { f({in, n}, {out, n}, kVectorized); }, budget);
                                    }});
                }
                p.compare(c.name, "gap" + std::to_string(gap), op, n, std::move(arms));
            }
        }
}

/// Elements before the first 32-byte boundary at or after p.
std::size_t alignedHead(const double* p) {
    return (32 - reinterpret_cast<std::uintptr_t>(p) % 32) % 32 / sizeof(double);
}

void alignCells(Probe& p, std::initializer_list<std::size_t> sizes) {
    const auto budget = shortBudget(0.4);
    const std::vector<std::pair<Case, std::string>> cases = {
        {gaussian(), "PDF"},
        {gaussian(), "LogPDF"},
        {gaussian(), "CDF"},
        {exponential(), "PDF"},
        {exponential(), "LogPDF"},
        {laplace(), "LogPDF"},
        {uniform(), "PDF"},
        {uniform(), "CDF"},
        {lognormal(), "LogPDF"},
        {makeCase("HalfNormal", "1.7", stats::HalfNormalDistribution::create(1.7)), "LogPDF"},
        {makeCase("Logistic", "0.4;1.3", stats::LogisticDistribution::create(0.4, 1.3)), "LogPDF"},
        {makeCase("StudentT", "5", stats::StudentTDistribution::create(5.0)), "LogPDF"},
    };
    for (const auto& [c, op] : cases)
        for (const std::size_t n : sizes) {
            const auto f = c.op(op);
            std::vector<Probe::Arm> arms;
            for (const long off : {0L, 8L, 16L}) {
                const auto b =
                    std::make_shared<Buffers>(n, 0, kPage / 2 + static_cast<std::size_t>(off));
                std::mt19937 gen(42);
                fillFromQuantiles(c, b->in(), gen);
                arms.push_back({"whole", off, [b, f, budget] {
                                    return bench_timing::timeCell(
                                        [&] { f(b->in(), b->out(), kVectorized); }, budget);
                                }});
                if (off == 0)
                    continue;
                arms.push_back({"head", off, [b, f, budget] {
                                    return bench_timing::timeCell(
                                        [&] {
                                            const std::size_t h = alignedHead(b->out().data());
                                            f(b->in().first(h), b->out().first(h), kVectorized);
                                            f(b->in().subspan(h), b->out().subspan(h), kVectorized);
                                        },
                                        budget);
                                }});
            }
            p.compare(c.name, c.params, op, n, std::move(arms));
        }
}

void runAlign(Probe& p) {
    alignCells(p, {4096, 16384, 102400});
}

/// Around kAlignedHeadMin (1,024), below which the AVX kernels take no head.
void runAlignShort(Probe& p) {
    alignCells(p, {256, 512, 1024, 2048});
}

/// The row "trace-all": x blocks of about 1 ms, their median, and in min_ns the calls per block.
/// Rows of "trace": each block over 1.2 times that median; x is its start in microseconds. The
/// others are left out: all 60,000 blocks would be 4 MB per pass. Rows of "fixed" and "fresh": one
/// cell each; x is its start in milliseconds.
void runSlowCells(Probe& p) {
    using Clock = std::chrono::steady_clock;
    constexpr std::size_t n = 1024;
    // 1 by default; a smoke run's shorter cells shrink everything alike.
    const double scale = bench_timing::cellBudgetFromEnv().timed_s / 0.25;
    const probe::Loops* const l = supportedLoops().back();
    const std::string name = std::string("loop-") + l->tier;
    const auto since = [](Clock::time_point t) {
        return std::chrono::duration<double>(Clock::now() - t).count();
    };
    const auto fresh = [&] {
        auto b = std::make_shared<Buffers>(n, 0, kPage / 2);
        std::iota(b->in().begin(), b->in().end(), 0.0);
        return b;
    };
    const auto fixed = fresh();
    const auto call = [&](const Buffers& b) { l->forward(b.in().data(), b.out().data(), n); };

    const auto warm = Clock::now();
    while (since(warm) < 0.5 * scale)
        call(*fixed);
    std::size_t calls = 1;
    for (double took = 0.0; took < 0.001;) {
        calls *= 2;
        const auto t = Clock::now();
        for (std::size_t i = 0; i < calls; ++i)
            call(*fixed);
        took = since(t);
    }
    struct Block {
        double at, ns;
    };
    std::vector<Block> trace;
    trace.reserve(200000);
    for (const auto start = Clock::now(); since(start) < 60.0 * scale;) {
        const double at = since(start);
        for (std::size_t i = 0; i < calls; ++i)
            call(*fixed);
        trace.push_back({at, (since(start) - at) * 1e9 / static_cast<double>(calls)});
    }
    std::vector<double> sorted;
    for (const Block& b : trace)
        sorted.push_back(b.ns);
    std::nth_element(sorted.begin(), sorted.begin() + static_cast<long>(sorted.size() / 2),
                     sorted.end());
    const double median = sorted[sorted.size() / 2];
    std::printf("slowcells,%s,block,add,%zu,trace-all,%zu,%.5f,%zu,0,0\n", name.c_str(), n,
                trace.size(), median / n, calls);
    for (const Block& b : trace)
        if (b.ns > 1.2 * median)
            std::printf("slowcells,%s,block,add,%zu,trace,%.0f,%.5f,%.5f,0,0\n", name.c_str(), n,
                        b.at * 1e6, b.ns / n, b.ns / n);

    for (const double seconds : {0.12, 0.25, 0.4})
        for (const bool renew : {false, true}) {
            bench_timing::CellBudget budget;
            budget.warmup_s = 0.0;
            budget.timed_s = seconds * scale;
            for (const auto start = Clock::now(); since(start) < 30.0 * scale;) {
                const auto b = renew ? fresh() : fixed;
                const long at = std::lround(since(start) * 1e3);
                p.compare(name, "cell" + std::to_string(std::lround(seconds * 1000)), "add", n,
                          {{renew ? "fresh" : "fixed", at,
                            [&] { return bench_timing::timeCell([&] { call(*b); }, budget); }}});
            }
        }
}

/// 32 inputs of 1,024 elements, used in turn, so that the branch predictor cannot learn one.
struct FixupInputs {
    static constexpr std::size_t kN = 1024;
    static constexpr std::size_t kSets = 32;
    Buffers buffers{kN * kSets, 0, kPage / 2};
    std::size_t next = 0;

    explicit FixupInputs(const std::string& kind) {
        std::mt19937 gen(42);
        const bool inside = kind == "inside";
        std::uniform_real_distribution<double> u(inside ? 0.01 : -0.5, inside ? 0.99 : 1.5);
        for (double& v : buffers.in())
            v = u(gen);
        if (kind == "half-sorted")
            for (std::size_t s = 0; s < kSets; ++s) {
                const Out set = buffers.in().subspan(s * kN, kN);
                std::sort(set.begin(), set.end());
            }
    }
};

void runFixup(Probe& p) {
    const auto budget = shortBudget(0.4);
    constexpr std::size_t n = FixupInputs::kN;
    static const probe::Edges edges{0.0, 1.0};
    for (const char* kind : {"inside", "half-random", "half-sorted"}) {
        const auto data = std::make_shared<FixupInputs>(kind);
        for (const probe::Loops* l : supportedLoops()) {
            std::vector<Probe::Arm> arms;
            for (const auto& [name, fn] :
                 {std::pair{"interior", l->interior}, std::pair{"conditional", l->conditional},
                  std::pair{"guarded", l->guarded}, std::pair{"one-pass", l->one_pass}}) {
                const auto f = fn;
                arms.push_back({name, 0, [data, f, budget] {
                                    return bench_timing::timeCell(
                                        [&] {
                                            const std::size_t at =
                                                n * (data->next++ % FixupInputs::kSets);
                                            f(data->buffers.in().data() + at,
                                              data->buffers.out().data() + at, n, edges);
                                        },
                                        budget);
                                }});
            }
            p.compare(std::string("loop-") + l->tier, kind, "clamp", n, std::move(arms));
        }
        const Case c = makeCase("Uniform", "0;1", stats::UniformDistribution::create(0.0, 1.0));
        const Case g =
            makeCase("Uniform", "0;1.0000001", stats::UniformDistribution::create(0.0, 1.0000001));
        std::vector<Probe::Arm> arms;
        for (const auto& [name, f] :
             {std::pair{"library-unit", c.cdf}, std::pair{"library", g.cdf}})
            arms.push_back({name, 0, [data, f = f, budget] {
                                return bench_timing::timeCell(
                                    [&] {
                                        const std::size_t at =
                                            n * (data->next++ % FixupInputs::kSets);
                                        f(data->buffers.in().subspan(at, n),
                                          data->buffers.out().subspan(at, n), kVectorized);
                                    },
                                    budget);
                            }});
        p.compare("Uniform", kind, "CDF", n, std::move(arms));
    }
}

void runScratch(Probe& p) {
    const auto budget = shortBudget(0.12);
    constexpr std::size_t n = 4096;
    const std::vector<std::pair<Case, std::string>> cases = {
        {lognormal(), "LogPDF"},  // a stack block of 512 per chunk
        {lognormal(), "CDF"},
        {makeCase("Gumbel", "0.3;1.4", stats::GumbelDistribution::create(0.3, 1.4)), "LogPDF"},
        {makeCase("Weibull", "1.6;2.1", stats::WeibullDistribution::create(1.6, 2.1)), "PDF"},
        {makeCase("Logistic", "0.3;1.4", stats::LogisticDistribution::create(0.3, 1.4)), "LogPDF"},
        {makeCase("Gamma", "2.7;1.3", stats::GammaDistribution::create(2.7, 1.3)), "LogPDF"},
        // A per-thread heap buffer (ThreadScratch).
        {makeCase("Cauchy", "0.3;1.4", stats::CauchyDistribution::create(0.3, 1.4)), "LogPDF"},
        // No scratch: the control, which must be flat.
        {gaussian(), "LogPDF"},
    };
    for (const auto& [c, op] : cases) {
        std::mt19937 gen(42);
        std::vector<double> x(n);
        fillFromQuantiles(c, x, gen);
        const auto f = c.op(op);
        std::vector<Probe::Arm> arms;
        for (long shift = 0; shift < static_cast<long>(kPage); shift += 64) {
            const auto b = std::make_shared<Buffers>(n, static_cast<std::size_t>(shift), kPage / 2);
            std::copy(x.begin(), x.end(), b->in().begin());
            arms.push_back({"shift", shift, [b, f, budget] {
                                return bench_timing::timeCell(
                                    [&] { f(b->in(), b->out(), kVectorized); }, budget);
                            }});
        }
        p.compare(c.name, c.params, op, n, std::move(arms));
    }
}

void runPool(Probe& p) {
    for (const auto& [c, op] : {std::pair{uniform(), "PDF"}, std::pair{gaussian(), "LogPDF"},
                                std::pair{exponential(), "PDF"}})
        for (const std::size_t n : {std::size_t{32768}, std::size_t{102400}, std::size_t{512000}}) {
            const auto b = std::make_shared<Buffers>(n, 0, kPage / 2);
            std::mt19937 gen(42);
            fillFromQuantiles(c, b->in(), gen);
            const auto f = c.op(op);
            const auto call = [b, f] { f(b->in(), b->out(), kParallel); };
            p.compare(
                c.name, c.params, op, n,
                {{"back-to-back", 0, [call] { return bench_timing::timeCell(call); }, false},
                 {"spaced", static_cast<long>(kSpacedGapUs),
                  [call] { return bench_timing::timeCellSpaced(call, kSpacedGapUs); }, false}});
        }
}

void runOwnership(Probe& p) {
    for (const auto& [c, op] : {std::pair{uniform(), "PDF"}, std::pair{gaussian(), "LogPDF"},
                                std::pair{lognormal(), "CDF"}})
        for (const std::size_t n :
             {std::size_t{20480}, std::size_t{51200}, std::size_t{102400}, std::size_t{256000}}) {
            const auto b = std::make_shared<Buffers>(n, 0, kPage / 2);
            const auto decoy = std::make_shared<Buffers>(n, 0, kPage / 2);
            const auto fresh = std::make_shared<std::vector<double>>(n);
            std::mt19937 gen(42);
            fillFromQuantiles(c, *fresh, gen);
            std::copy(fresh->begin(), fresh->end(), b->in().begin());
            const auto f = c.op(op);
            std::vector<Probe::Arm> arms;
            for (const bool parallel : {false, true})
                // kept: the caller writes as much, but elsewhere, so the helpers keep the input.
                // rewritten: the caller writes the input. consumed: it also reads the output,
                // inside the timed call.
                for (const char* arm : {"kept", "rewritten", "consumed"}) {
                    const bool rewrite = std::strcmp(arm, "kept") != 0;
                    const bool consume = std::strcmp(arm, "consumed") == 0;
                    const Hint hint = parallel ? kParallel : kVectorized;
                    arms.push_back({std::string(parallel ? "P-" : "V-") + arm, 0,
                                    [b, decoy, fresh, f, hint, rewrite, consume] {
                                        const auto call = [&] {
                                            f(b->in(), b->out(), hint);
                                            if (consume) {
                                                double s[4] = {};
                                                const Out y = b->out();
                                                for (std::size_t i = 0; i + 4 <= y.size(); i += 4)
                                                    for (std::size_t k = 0; k < 4; ++k)
                                                        s[k] += y[i + k];
                                                g_sink = s[0] + s[1] + s[2] + s[3];
                                            }
                                        };
                                        const auto between = [&] {
                                            const Out to = rewrite ? b->in() : decoy->in();
                                            std::memcpy(to.data(), fresh->data(), to.size_bytes());
                                        };
                                        return bench_timing::timeCellSpaced(
                                            call, kSpacedGapUs, bench_timing::cellBudgetFromEnv(),
                                            between);
                                    },
                                    !parallel});
                }
            p.compare(c.name, c.params, op, n, std::move(arms));
        }
}

void runParams(Probe& p) {
    using namespace stats;
    // The first case of each family is the one the tables are profiled at (strategy_profile.cpp),
    // with the profiler's inputs under the arm "profiled". "own" inputs are the distribution's.
    struct Family {
        const char* profiler_name;
        std::vector<Case> cases;
    };
    std::vector<Family> families;
    families.push_back({"Gamma", {makeCase("Gamma", "2;1", GammaDistribution::create(2.0, 1.0))}});
    for (const auto& [a, text] : {std::pair{0.5, "0.5;1"}, std::pair{10.0, "10;1"},
                                  std::pair{100.0, "100;1"}, std::pair{1e4, "1e4;1"}})
        families.back().cases.push_back(makeCase("Gamma", text, GammaDistribution::create(a, 1.0)));
    families.push_back({"Beta", {makeCase("Beta", "2;5", BetaDistribution::create(2.0, 5.0))}});
    for (const auto& [ab, text] :
         {std::pair{std::pair{0.5, 0.5}, "0.5;0.5"}, std::pair{std::pair{50.0, 50.0}, "50;50"},
          std::pair{std::pair{1000.0, 2000.0}, "1000;2000"}})
        families.back().cases.push_back(
            makeCase("Beta", text, BetaDistribution::create(ab.first, ab.second)));
    families.push_back(
        {"StudentT", {makeCase("StudentT", "5", StudentTDistribution::create(5.0))}});
    for (const auto& [nu, text] : {std::pair{1.0, "1"}, std::pair{30.0, "30"},
                                   std::pair{100.0, "100"}, std::pair{1e4, "1e4"}})
        families.back().cases.push_back(
            makeCase("StudentT", text, StudentTDistribution::create(nu)));
    families.push_back(
        {"FisherF", {makeCase("FisherF", "5;10", FDistribution::create(5.0, 10.0))}});
    families.back().cases.push_back(
        makeCase("FisherF", "100;200", FDistribution::create(100.0, 200.0)));
    families.push_back(
        {"InverseGamma",
         {makeCase("InverseGamma", "3;2", InverseGammaDistribution::create(3.0, 2.0))}});
    families.back().cases.push_back(
        makeCase("InverseGamma", "50;60", InverseGammaDistribution::create(50.0, 60.0)));
    families.push_back({"Poisson", {makeCase("Poisson", "3.5", PoissonDistribution::create(3.5))}});
    for (const auto& [l, text] :
         {std::pair{0.5, "0.5"}, std::pair{50.0, "50"}, std::pair{5000.0, "5000"}})
        families.back().cases.push_back(makeCase("Poisson", text, PoissonDistribution::create(l)));
    families.push_back(
        {"Binomial", {makeCase("Binomial", "20;0.5", BinomialDistribution::create(20, 0.5))}});
    for (const auto& [k, text] :
         {std::pair{1, "1;0.5"}, std::pair{2, "2;0.5"}, std::pair{5, "5;0.5"},
          std::pair{200, "200;0.5"}, std::pair{10000, "10000;0.5"}})
        families.back().cases.push_back(
            makeCase("Binomial", text, BinomialDistribution::create(k, 0.5)));
    families.push_back(
        {"NegBinomial",
         {makeCase("NegBinomial", "5;0.5", NegativeBinomialDistribution::create(5.0, 0.5))}});
    for (const auto& [r, text] :
         {std::pair{1.0, "1;0.5"}, std::pair{1.5, "1.5;0.5"}, std::pair{100.0, "100;0.5"}})
        families.back().cases.push_back(
            makeCase("NegBinomial", text, NegativeBinomialDistribution::create(r, 0.5)));
    families.push_back(
        {"Bernoulli", {makeCase("Bernoulli", "0.5", BernoulliDistribution::create(0.5))}});
    families.push_back(
        {"Geometric", {makeCase("Geometric", "0.5", GeometricDistribution::create(0.5))}});
    families.back().cases.push_back(
        makeCase("Geometric", "0.01", GeometricDistribution::create(0.01)));
    families.push_back(
        {"VonMises", {makeCase("VonMises", "0;2", VonMisesDistribution::create(0.0, 2.0))}});
    for (const auto& [k, text] :
         {std::pair{0.1, "0;0.1"}, std::pair{50.0, "0;50"}, std::pair{1000.0, "0;1000"}})
        families.back().cases.push_back(
            makeCase("VonMises", text, VonMisesDistribution::create(0.0, k)));
    // Standard parameters skip steps that general ones run (F11).
    families.push_back(
        {"Gaussian", {makeCase("Gaussian", "0;1", GaussianDistribution::create(0.0, 1.0))}});
    families.back().cases.push_back(gaussian());
    families.push_back(
        {"Uniform", {makeCase("Uniform", "0;1", UniformDistribution::create(0, 1))}});
    families.back().cases.push_back(uniform());
    families.push_back(
        {"Exponential", {makeCase("Exponential", "1", ExponentialDistribution::create(1.0))}});
    families.back().cases.push_back(exponential());
    families.push_back(
        {"LogNormal", {makeCase("LogNormal", "0;1", LogNormalDistribution::create(0.0, 1.0))}});
    families.back().cases.push_back(lognormal());
    families.push_back(
        {"Weibull", {makeCase("Weibull", "2;1", WeibullDistribution::create(2.0, 1.0))}});
    for (const auto& [k, text] : {std::pair{1.0, "1;1"}, std::pair{1.6, "1.6;1"}})
        families.back().cases.push_back(
            makeCase("Weibull", text, WeibullDistribution::create(k, 1)));
    families.push_back({"TruncatedNormal",
                        {makeCase("TruncatedNormal", "0;1;-2;2",
                                  TruncatedNormalDistribution::create(0.0, 1.0, -2.0, 2.0))}});
    families.back().cases.push_back(makeCase(
        "TruncatedNormal", "0;1;4;6", TruncatedNormalDistribution::create(0.0, 1.0, 4.0, 6.0)));

    constexpr std::size_t n = 4096;
    // Input sets used in turn. Zen 4's branch predictor learns 4 of them (Bernoulli CDF 1.3 ns
    // against 5.3 with 64; TruncatedNormal CDF 9.3 against 18.5, 2026-12-25).
    constexpr std::size_t kSets = 64;
    const auto budget = shortBudget(0.4);
    for (const Family& family : families)
        for (std::size_t i = 0; i < family.cases.size(); ++i) {
            const Case& c = family.cases[i];
            for (const bool profiled : {true, false}) {
                if (profiled && i != 0)
                    continue;
                const auto b = std::make_shared<Buffers>(n * kSets, 0, kPage / 2);
                std::mt19937 gen(42);
                if (profiled) {
                    for (std::size_t s = 0; s < kSets; ++s) {
                        const auto x = profile_inputs::make(family.profiler_name, n, gen);
                        std::copy(x.begin(), x.end(), b->in().subspan(s * n, n).begin());
                    }
                } else {
                    fillFromQuantiles(c, b->in(), gen);
                }
                const auto next = std::make_shared<std::size_t>(0);
                for (const char* op : {"PDF", "LogPDF", "CDF"}) {
                    const auto f = c.op(op);
                    p.compare(c.name, c.params, op, n,
                              {{profiled ? "profiled" : "own", 0, [b, f, next, budget] {
                                    return bench_timing::timeCell(
                                        [&] {
                                            const std::size_t at = n * ((*next)++ % kSets);
                                            f(b->in().subspan(at, n), b->out().first(n),
                                              kVectorized);
                                        },
                                        budget);
                                }}});
                }
            }
        }
}

int selfTest() {
    int failures = 0;
    const auto check = [&](bool ok, const std::string& what) {
        failures += ok ? 0 : 1;
        std::fprintf(stderr, "%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    };
    constexpr std::size_t n = 1024;
    const probe::Edges e{0.0, 1.0};
    for (const probe::Loops* l : supportedLoops()) {
        const std::string tier = l->tier;
        bool walks = true;
        for (const long gap : aliasGaps()) {
            const Buffers a(n, 16, static_cast<std::size_t>(gap)), b(n, 16, 64), c(n, 0, 64);
            std::iota(a.in().begin(), a.in().end(), 0.25);
            std::copy(a.in().begin(), a.in().end(), c.in().begin());
            l->forward(a.in().data(), a.out().data(), n);
            l->backward(a.in().data(), b.out().data(), n);
            l->buffered(a.in().data(), c.out().data(), n);
            const std::size_t bytes = n * sizeof(double);
            walks = walks && a.out()[n - 1] == static_cast<double>(n) + 0.25 &&
                    std::memcmp(a.out().data(), b.out().data(), bytes) == 0 &&
                    std::memcmp(a.out().data(), c.out().data(), bytes) == 0;
            const auto page = [](const double* q) {
                return static_cast<long>(reinterpret_cast<std::uintptr_t>(q) % kPage);
            };
            const long distance = page(a.out().data()) - page(a.in().data());
            walks = walks && page(a.in().data()) == 16 &&
                    (distance + static_cast<long>(kPage)) % static_cast<long>(kPage) == gap;
        }
        check(walks, tier + ": walks agree, and the output sits at every requested offset");
        for (const char* kind : {"inside", "half-random", "half-sorted"}) {
            const FixupInputs x(kind);
            const double* const v = x.buffers.in().data();
            std::vector<double> in(v, v + n);
            in[3] = std::numeric_limits<double>::quiet_NaN();
            in[5] = e.lo;
            in[7] = e.hi;
            in[9] = -std::numeric_limits<double>::infinity();
            in[11] = std::numeric_limits<double>::infinity();
            std::vector<double> two(n), guard(n), one(n), plain(n);
            l->conditional(in.data(), two.data(), n, e);
            l->guarded(in.data(), guard.data(), n, e);
            l->one_pass(in.data(), one.data(), n, e);
            l->interior(in.data(), plain.data(), n, e);
            const std::size_t bytes = n * sizeof(double);
            check(std::memcmp(two.data(), guard.data(), bytes) == 0 &&
                      std::memcmp(two.data(), one.data(), bytes) == 0 &&
                      std::memcmp(two.data(), plain.data(), bytes) != 0 && two[9] == 0.0 &&
                      two[11] == 1.0,
                  tier + ": edge variants agree bit for bit, " + kind);
        }
    }
    bool heads = true;
    for (const std::size_t off :
         {std::size_t{0}, std::size_t{8}, std::size_t{16}, std::size_t{24}}) {
        const Buffers b(n, 0, kPage / 2 + off);
        const std::size_t h = alignedHead(b.out().data());
        heads = heads && h == (32 - off) % 32 / sizeof(double) &&
                reinterpret_cast<std::uintptr_t>(b.out().data() + h) % 32 == 0;
    }
    check(heads, "the short first call ends on a 32-byte boundary");
    return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<std::pair<std::string, void (*)(Probe&)>> modes = {
        {"alias", runAlias},         {"pages", runPages},           {"blocking", runBlocking},
        {"fixup", runFixup},         {"scratch", runScratch},       {"pool", runPool},
        {"ownership", runOwnership}, {"params", runParams},         {"spacings", runSpacings},
        {"align", runAlign},         {"alignshort", runAlignShort}, {"slowcells", runSlowCells}};
    const std::string mode = argc > 1 ? argv[1] : "";
    const int round = argc > 3 && std::string(argv[2]) == "--round" ? std::atoi(argv[3]) : 0;
    std::fprintf(stderr, "placement_probe %s round %d, tier %s\n", mode.c_str(), round,
                 stats::arch::simd::SIMDPolicy::getLevelString().c_str());
    if (mode == "self-test")
        return selfTest();
    for (const auto& [name, run] : modes)
        if (mode == name) {
            Probe p(mode, round);
            run(p);
            return 0;
        }
    std::fprintf(stderr,
                 "usage: placement_probe alias|pages|blocking|fixup|scratch|pool|ownership|"
                 "params|spacings|align|alignshort|slowcells|self-test [--round N]\n");
    return 1;
}
