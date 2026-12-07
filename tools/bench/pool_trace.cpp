// pool_trace: per-piece timeline of a PARALLEL batch on the pool prototype (first run on K,
// docs/bench-evidence/2026-11-29-kabylake-pool-split/trace/; runbook part D in dev's PLAN.md).
// Reproduces the PARALLEL lambda of Gamma CDF / LogNormal PDF (ParallelUtils::parallelForSlices,
// slice 1024, on the global pool) but each piece calls the public batch with FORCE_VECTORIZED and
// records which worker ran it and when. Timing and gap loop as batch_gap_bench (0.4 s warm, >= 1 s
// and 20 calls timed, busy gap on the calling thread).
//
// usage: LIBSTATS_THREAD_COUNT=n pool_trace <GammaCDF|LogNormal> <size> <gap_us,...>
// One line per gap: median call ns/element, plus medians over the timed calls of: workers used,
// most pieces on one worker, first and last piece start, last piece end (us after the call starts),
// mean piece ns/element, and busy fraction = sum of piece time / (workers used * call time).
#include "libstats/distributions/gamma.h"
#include "libstats/distributions/lognormal.h"
#include "libstats/libstats.h"
#include "libstats/platform/thread_pool.h"
#include "sustained_timing.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <span>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;
using Hint = stats::detail::PerformanceHint;

namespace {
std::atomic<int> g_next_worker{0};
thread_local int t_worker = -1;
int workerIndex() {
    if (t_worker < 0)
        t_worker = g_next_worker.fetch_add(1);
    return t_worker;
}

struct Piece {
    int worker;
    double start_ns, end_ns;
    std::size_t len;
};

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

double median(std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <GammaCDF|LogNormal> <size> <gap_us,...>\n", argv[0]);
        return 2;
    }
    const std::string row = argv[1];
    const std::size_t n = std::strtoul(argv[2], nullptr, 10);
    std::vector<double> gaps;
    // Split on commas, skipping empty fields as strtok did (the CRT deprecates strtok).
    const std::string gapArg = argv[3];
    for (std::size_t pos = 0; pos <= gapArg.size();) {
        std::size_t comma = gapArg.find(',', pos);
        if (comma == std::string::npos)
            comma = gapArg.size();
        if (comma > pos)
            gaps.push_back(std::strtod(gapArg.substr(pos, comma - pos).c_str(), nullptr));
        pos = comma + 1;
    }

    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> positives(0.05, 5.0);
    std::vector<double> xs(n), ys(n);
    for (auto& v : xs)
        v = positives(rng);

    const auto gamma = stats::GammaDistribution::create(2.0, 1.0).unwrap();
    const auto lognormal = stats::LogNormalDistribution::create(0.0, 1.0).unwrap();
    const Hint vec{Hint::PreferredStrategy::FORCE_VECTORIZED, std::nullopt};
    const bool is_gamma = row == "GammaCDF";

    std::vector<Piece> pieces(1024);
    std::atomic<std::size_t> np{0};
    clk::time_point call_t0;

    auto call = [&] {
        np.store(0, std::memory_order_relaxed);
        call_t0 = clk::now();
        stats::ParallelUtils::parallelForSlices(n, 1024, [&](std::size_t start, std::size_t len) {
            const double s = nsSince(call_t0);
            std::span<const double> in(xs.data() + start, len);
            std::span<double> out(ys.data() + start, len);
            if (is_gamma)
                gamma.getCumulativeProbability(in, out, vec);
            else
                lognormal.getProbability(in, out, vec);
            const double e = nsSince(call_t0);
            pieces[np.fetch_add(1, std::memory_order_relaxed)] = {workerIndex(), s, e, len};
        });
    };

    const std::string threadsEnv = bench_timing::envValue("LIBSTATS_THREAD_COUNT");
    std::printf("# pool_trace %s n=%zu threads_env=%s\n", row.c_str(), n,
                threadsEnv.empty() ? "-" : threadsEnv.c_str());
    std::printf(
        "Row,Size,Gap_us,CallNsPerElement,Workers,MaxPiecesPerWorker,FirstStartUs,"
        "LastStartUs,LastEndUs,PieceNsPerElement,BusyFraction,DistinctWorkersEver\n");
    for (double g : gaps) {
        for (const auto t0 = clk::now(); nsSince(t0) < 0.4e9;) {
            call();
            gap(g);
        }
        std::vector<double> call_ns, workers, maxper, first, last, lastend, piece_ns, busy;
        std::vector<std::vector<double>> rank_start(64), rank_end(64);
        for (const auto t0 = clk::now(); nsSince(t0) < 1.0e9 || call_ns.size() < 20;) {
            const auto a = clk::now();
            call();
            const double c = nsSince(a);
            call_ns.push_back(c);
            const std::size_t k = np.load();
            std::vector<int> per(64, 0);
            double f = 1e18, l = 0, le = 0, sum = 0;
            std::size_t elems = 0;
            for (std::size_t i = 0; i < k; ++i) {
                const Piece& p = pieces[i];
                per[p.worker % 64]++;
                f = std::min(f, p.start_ns);
                l = std::max(l, p.start_ns);
                le = std::max(le, p.end_ns);
                sum += p.end_ns - p.start_ns;
                elems += p.len;
            }
            {
                std::vector<double> ws(64, 1e18), we(64, 0);
                for (std::size_t i = 0; i < k; ++i) {
                    ws[pieces[i].worker % 64] =
                        std::min(ws[pieces[i].worker % 64], pieces[i].start_ns);
                    we[pieces[i].worker % 64] =
                        std::max(we[pieces[i].worker % 64], pieces[i].end_ns);
                }
                std::vector<std::pair<double, double>> se;
                for (int w = 0; w < 64; ++w)
                    if (ws[w] < 1e17)
                        se.emplace_back(ws[w], we[w]);
                std::sort(se.begin(), se.end());
                for (std::size_t r = 0; r < se.size(); ++r) {
                    rank_start[r].push_back(se[r].first / 1e3);
                    rank_end[r].push_back(se[r].second / 1e3);
                }
            }
            const int used = static_cast<int>(
                std::count_if(per.begin(), per.end(), [](int x) { return x > 0; }));
            workers.push_back(used);
            maxper.push_back(*std::max_element(per.begin(), per.end()));
            first.push_back(f / 1e3);
            last.push_back(l / 1e3);
            lastend.push_back(le / 1e3);
            piece_ns.push_back(sum / static_cast<double>(elems));
            busy.push_back(sum / (used * c));
            gap(g);
        }
        std::printf("%s,%zu,%.0f,%.3f,%.0f,%.0f,%.1f,%.1f,%.1f,%.3f,%.3f,%d\n", row.c_str(), n, g,
                    median(call_ns) / static_cast<double>(n), median(workers), median(maxper),
                    median(first), median(last), median(lastend), median(piece_ns), median(busy),
                    g_next_worker.load());
        std::printf("#   worker start/end us by start rank:");
        for (int r = 0; r < 64 && !rank_start[r].empty(); ++r)
            std::printf(" %.0f/%.0f", median(rank_start[r]), median(rank_end[r]));
        std::printf("\n");
        std::fflush(stdout);
    }
}
