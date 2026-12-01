// sched_probe: step 5 experiment E1 (dev's PLAN.md). Times one PARALLEL batch under several
// scheduling rules, on the library's global pool, without changing the library:
//
//   vec       one public batch call, FORCE_VECTORIZED (the baseline)
//   even      ParallelUtils::parallelForSlices: min(T, N/64) even ranges, one per pool task (today)
//   rangesK   approach A: min(K*T, N/64) even ranges, one pool task each, the caller waits
//   (K=2,4,8) claim4    approach B, fixed: min(4T, N/64) even pieces claimed from an atomic index
//   by the
//             caller and up to T-1 woken workers
//   guided    approach B, guided: the same claimers; each claim takes max(256, remaining/(2T))
//             elements, rounded down to 64, the remainder folded into a claim that would leave
//             less than 64
//   guidedNC  guided without the caller: up to T workers claim, the caller waits
//
// Every piece is handed to the kernel in calls of 1,024 elements, the remainder folded into the
// last (detail::forEachSliceOfRange), as the library does; a guided piece below 1,024 is one call.
// In B the caller waits for the claimed pieces to finish, not for every woken worker to start:
// a worker that wakes after the last claim finds nothing and returns.
//
// usage: LIBSTATS_THREAD_COUNT=T sched_probe <rows> <sizes> <gaps_us> <schedules>
//   rows: GammaCDF, LogNormal, Poisson (comma-separated); sizes, gaps and schedules
//   comma-separated.
// Per cell (row, size, gap, schedule; the schedules interleaved within each gap): 0.4 s warm-up,
// then at least 1 s and 20 calls timed with the busy gap after each, as batch_gap_bench. Prints
// the median, 10th and 90th percentile call in ns per element, and whether the output matched
// the vec output bit for bit.
#include "libstats/distributions/gamma.h"
#include "libstats/distributions/lognormal.h"
#include "libstats/distributions/poisson.h"
#include "libstats/libstats.h"
#include "libstats/platform/slice_ranges.h"
#include "libstats/platform/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <span>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;
using Hint = stats::detail::PerformanceHint;
using Kernel = std::function<void(std::size_t, std::size_t)>;

namespace {
double nsSince(clk::time_point t) {
    return std::chrono::duration<double, std::nano>(clk::now() - t).count();
}

void gap(double us) {
    if (us <= 0)
        return;
    const auto t0 = clk::now();
    while (std::chrono::duration<double, std::micro>(clk::now() - t0).count() < us) {
    }
}

double quantile(std::vector<double> v, double q) {
    const std::size_t k = static_cast<std::size_t>(q * static_cast<double>(v.size() - 1) + 0.5);
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
    return v[k];
}

std::vector<std::string> split(const char* s) {
    std::vector<std::string> out;
    std::string cur;
    for (; *s; ++s) {
        if (*s == ',') {
            out.push_back(cur);
            cur.clear();
        } else {
            cur += *s;
        }
    }
    if (!cur.empty())
        out.push_back(cur);
    return out;
}

constexpr std::size_t kSlice = 1024;
constexpr std::size_t kAlign = stats::detail::kSliceRangeAlign;

// Approach A: `ranges` even ranges, one pool task each; the caller waits on the futures.
void runRanges(std::size_t n, std::size_t ranges, const Kernel& k) {
    auto& pool = stats::ParallelUtils::getGlobalThreadPool();
    std::vector<std::future<void>> fs;
    fs.reserve(ranges);
    for (std::size_t r = 0; r < ranges; ++r) {
        fs.push_back(pool.submit([&k, n, ranges, r] {
            const auto range = stats::detail::sliceRange(n, ranges, r);
            stats::detail::forEachSliceOfRange(range.begin, range.end, kSlice, k);
        }));
    }
    for (auto& f : fs)
        f.get();
}

// Approach B: pieces claimed from a shared job. The job is shared with the woken workers, so a
// worker that wakes after the call has returned still finds it alive, claims nothing and leaves.
struct Job {
    const Kernel* kernel = nullptr;
    std::size_t n = 0, threads = 0, fixedPieces = 0;  // fixedPieces 0: guided
    std::atomic<std::size_t> next{0};                 // fixed: next piece; guided: next element
    std::atomic<std::size_t> doneElems{0};            // the call is complete when this reaches n
    std::mutex m;
    std::condition_variable cv;

    // Claim [b, e); false once nothing is left.
    bool claim(std::size_t& b, std::size_t& e) {
        if (fixedPieces) {
            const std::size_t p = next.fetch_add(1, std::memory_order_relaxed);
            if (p >= fixedPieces)
                return false;
            const auto r = stats::detail::sliceRange(n, fixedPieces, p);
            b = r.begin;
            e = r.end;
            return true;
        }
        std::size_t cur = next.load(std::memory_order_relaxed);
        for (;;) {
            if (cur >= n)
                return false;
            const std::size_t rem = n - cur;
            std::size_t take = std::max<std::size_t>(256, rem / (2 * threads)) / kAlign * kAlign;
            if (rem - std::min(take, rem) < kAlign)
                take = rem;
            if (next.compare_exchange_weak(cur, cur + take, std::memory_order_relaxed)) {
                b = cur;
                e = cur + take;
                return true;
            }
        }
    }

    void work() {
        std::size_t b, e;
        while (claim(b, e)) {
            stats::detail::forEachSliceOfRange(b, e, kSlice, *kernel);
            if (doneElems.fetch_add(e - b, std::memory_order_acq_rel) + (e - b) == n) {
                std::lock_guard<std::mutex> lk(m);
                cv.notify_all();
            }
        }
    }

    void waitAll() {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [this] { return doneElems.load(std::memory_order_acquire) == n; });
    }
};

void runClaim(std::size_t n, std::size_t threads, std::size_t fixedPieces, bool callerJoins,
              const Kernel& k) {
    auto job = std::make_shared<Job>();
    job->kernel = &k;
    job->n = n;
    job->threads = threads;
    job->fixedPieces = fixedPieces;
    // Upper bound on pieces, so no more workers are woken than there are pieces.
    const std::size_t maxPieces = fixedPieces ? fixedPieces : std::max<std::size_t>(1, n / 256);
    const std::size_t runners = std::min(threads, maxPieces);
    const std::size_t helpers = callerJoins ? runners - 1 : runners;
    auto& pool = stats::ParallelUtils::getGlobalThreadPool();
    for (std::size_t h = 0; h < helpers; ++h)
        pool.submitVoid([job] { job->work(); });
    if (callerJoins)
        job->work();
    job->waitAll();
    // Kernel lifetime: a late worker touches only `next`, never the kernel, once claims are gone.
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s <rows> <sizes> <gaps_us> <schedules>\n", argv[0]);
        return 2;
    }
    const auto rows = split(argv[1]);
    std::vector<std::size_t> sizes;
    for (const auto& s : split(argv[2]))
        sizes.push_back(std::strtoul(s.c_str(), nullptr, 10));
    std::vector<double> gaps;
    for (const auto& s : split(argv[3]))
        gaps.push_back(std::strtod(s.c_str(), nullptr));
    const auto scheds = split(argv[4]);

    const std::size_t T = stats::ThreadPool::getOptimalThreadCount();
    const std::size_t max_n = *std::max_element(sizes.begin(), sizes.end());
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> counts(0.0, 12.0), positives(0.05, 5.0);
    std::vector<double> x_counts(max_n), x_pos(max_n), ys(max_n), ref(max_n);
    for (auto& v : x_counts)
        v = std::round(counts(rng));
    for (auto& v : x_pos)
        v = positives(rng);

    const auto poisson = stats::PoissonDistribution::create(3.5).unwrap();
    const auto lognormal = stats::LogNormalDistribution::create(0.0, 1.0).unwrap();
    const auto gamma = stats::GammaDistribution::create(2.0, 1.0).unwrap();
    const Hint vecHint{Hint::PreferredStrategy::FORCE_VECTORIZED, std::nullopt};

    std::printf("# sched_probe T=%zu threads_env=%s\n", T,
                std::getenv("LIBSTATS_THREAD_COUNT") ? std::getenv("LIBSTATS_THREAD_COUNT") : "-");
    std::printf("Row,Size,Gap_us,Threads,Schedule,MedianNsPerElement,P10,P90,Calls,BitIdentical\n");

    for (const auto& row : rows) {
        const std::vector<double>& xs = row == "Poisson" ? x_counts : x_pos;
        const Kernel kernel = [&](std::size_t start, std::size_t len) {
            std::span<const double> in(xs.data() + start, len);
            std::span<double> out(ys.data() + start, len);
            if (row == "GammaCDF")
                gamma.getCumulativeProbability(in, out, vecHint);
            else if (row == "LogNormal")
                lognormal.getProbability(in, out, vecHint);
            else
                poisson.getProbability(in, out, vecHint);
        };
        for (std::size_t n : sizes) {
            kernel(0, n);
            std::copy(ys.begin(), ys.begin() + static_cast<std::ptrdiff_t>(n), ref.begin());
            const std::size_t blocks = std::max<std::size_t>(1, n / kAlign);
            for (double g : gaps) {
                for (const auto& s : scheds) {
                    std::function<void()> call;
                    if (s == "vec")
                        call = [&] { kernel(0, n); };
                    else if (s == "even")
                        call = [&] { stats::ParallelUtils::parallelForSlices(n, kSlice, kernel); };
                    else if (s.rfind("ranges", 0) == 0) {
                        const std::size_t k = std::strtoul(s.c_str() + 6, nullptr, 10);
                        const std::size_t r = std::min(k * T, blocks);
                        call = [&, r] { runRanges(n, r, kernel); };
                    } else if (s == "claim4") {
                        const std::size_t p = std::min(4 * T, blocks);
                        call = [&, p] { runClaim(n, T, p, true, kernel); };
                    } else if (s == "guided")
                        call = [&] { runClaim(n, T, 0, true, kernel); };
                    else if (s == "guidedNC")
                        call = [&] { runClaim(n, T, 0, false, kernel); };
                    else {
                        std::fprintf(stderr, "unknown schedule %s\n", s.c_str());
                        return 2;
                    }
                    std::fill(ys.begin(), ys.begin() + static_cast<std::ptrdiff_t>(n), -1.0);
                    for (const auto t0 = clk::now(); nsSince(t0) < 0.4e9;) {
                        call();
                        gap(g);
                    }
                    const bool same = std::memcmp(ys.data(), ref.data(), n * sizeof(double)) == 0;
                    std::vector<double> ns;
                    for (const auto t0 = clk::now(); nsSince(t0) < 1.0e9 || ns.size() < 20;) {
                        const auto a = clk::now();
                        call();
                        ns.push_back(nsSince(a) / static_cast<double>(n));
                        gap(g);
                    }
                    std::printf("%s,%zu,%.0f,%zu,%s,%.3f,%.3f,%.3f,%zu,%d\n", row.c_str(), n, g, T,
                                s.c_str(), quantile(ns, 0.5), quantile(ns, 0.1), quantile(ns, 0.9),
                                ns.size(), same ? 1 : 0);
                    std::fflush(stdout);
                }
            }
        }
    }
}
