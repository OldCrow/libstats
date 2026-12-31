// sustained_timing.h: per-cell timing that is independent of what ran before the cell (#320).
//
// Standalone on purpose (standard library only): tools/strategy_profile.cpp and the tools/bench
// programs include it, and the bench programs are compiled by hand against other trees' headers.
//
// The problem it solves. A core's clock takes 50-100 ms to recover after a change of threading
// mode (Linux schedutil on Ivy Bridge: 2.1-2.8 GHz against 3.5 after a parallel section, during
// which the calling thread sleeps), and a new process starts cold the same way. A cell timed for
// a few calls inside that window reads whatever the previous cell left behind, and because the
// order of cells is fixed, repeating the run reproduces the bias instead of averaging it away.
//
// The method. Each cell first runs its own work for a fixed time (warm-up, discarded), so the
// machine is in that cell's steady state, then is timed for a minimum duration in blocks:
//   - warm-up: call f() until `warmup_s` has passed (at least once);
//   - block size: enough calls that one block lasts about `block_s`, so the clock read costs
//     nothing against the block even for a 64-element batch;
//   - timed: blocks until `timed_s` has passed and at least `min_blocks` blocks are in.
// A call longer than the budgets is still timed `min_blocks` times, after one warm-up call.
//
// timeCellSpaced is the second method: the same cell with serial work between calls, for callers
// whose batches do not arrive back to back. See its comment.
//
// The reference clock (Standards PERFORMANCE-MEASUREMENT.md, rule 10). Each cell also records
// ref_step_ns: the time of one step of a dependent xorshift-multiply chain, a fixed number of
// cycles, so it tracks the calling core's clock. A laptop's clock moves 10% or more between minutes
// (K, Kaby Lake: 3.49 against 3.89 GHz, 2026-12-17), which a cell's ns cannot show apart from a
// slower library. Spaced cells sample it at the start of every gap; back-to-back cells before and
// after their timed blocks (five samples each, median). Compare it within one machine only: steps
// cost different cycles on different cores.
//
// The clock pin (ClockPin, below). A single-threaded cell's clock follows the turbo limit for the
// number of active cores, and background wakeups change that number about 1,000 times a second
// (K: 3.9/3.7/3.6/3.5 GHz for 1/2/3/4 active cores; docs/bench-evidence/2026-12-18-k-turbo-bins).
// The state flickers below a millisecond, so no per-cell correction can track it. The pin holds
// the other physical cores busy during single-threaded cells, so every cell runs at the all-core
// limit, the clock a PARALLEL cell runs at; it parks them for multi-threaded cells. With every
// physical core busy, a background wakeup must share a core (SMT), sometimes the measuring
// thread's, which the latency reference cannot see; a throughput reference (tputStepNs) can. A
// pinned cell with either reference off its pinned level is retaken. Where the spinners make the
// clock flap instead of holding it, the pin stands down at start and says so (ClockPin's
// constructor).
//
// Core placement. While a pinned cell runs, the measuring thread is held on one logical CPU of
// the fastest core class and each spinner on a logical CPU of another physical core
// (placementCpus, below). Unplaced, the scheduler moved the measuring thread between core classes:
// Z (Ryzen 7 7445HS, Windows) has two cores, Windows's scheduling class 1, that run both
// references 1.4-1.5x faster than its other four, which is the "flapping clock" the stand-down was
// written for (2026-12-21). On I (Ivy Bridge) the throughput level read 1.45x slow with the
// latency level normal, a spinner on its SMT sibling. Multi-threaded cells run with the caller's
// own affinity restored. macOS has no hard affinity, so there the pin runs unplaced.
//
// Slow-call episodes. In spaced timing on K, 15-20% of calls run 1.3-3x slow, in episodes of up
// to about 100 ms, with or without the pin; the throughput reference rises during many of them,
// so something shares the measuring core, cause unknown (2026-12-18). When an episode covers
// most of a cell, its median moves and its minimum does not: a single-threaded cell whose median
// exceeds its minimum by more than 10% is retaken, pin or no pin. Multi-threaded cells are retaken
// and counted by the same test since 2026-12-25: they are compared with the single-threaded ones,
// and 43-65% of them had a median more than 10% above their minimum. strategy_profile takes them
// once and only flags them: on Z two more tries rescued 229 of 905 irregular cells and took about
// 13 of a run's 70 minutes (2026-12-31).
//
// The clock's step. steady_clock ticks every 100 ns on Windows and about 42 ns on Apple silicon. A
// spaced cell times one call, so a small batch read a few ticks, and one throughput-reference
// sample on Z lasts 11 ticks: one tick is 9% of it, against the pin's 1.5% tolerance. nowNs()
// therefore reads the CPU's cycle counter on Windows x64. Where a cell's median is still under
// kCoarseSteps steps, it reports the mean of the middle half of its calls, which resolves less
// than a step, and CellTiming::coarse says so.
//
// What a spaced gap holds (2026-12-19; docs/bench-evidence/2026-12-19-k-spaced-cell-bimodality).
// After about 0.7 ms with no 256-bit instruction, Skylake-family cores power down the upper half
// of the vector unit, and the next AVX call runs up to 2.6x slow while it powers up (K: Gaussian
// PDF 1024 from 2.6 to 6.8 us). The caller's next 256-bit code pays that whatever dispatch
// picks, and real serial work usually holds the lanes up, so the gap ends with vector work
// (vectorWarm) and cells measure a warm unit. Second, a fixed input repeated call after call
// lets the branch predictor learn its branches (Uniform CDF 4096: 5.4 us learned, 22.9 us after
// a gap), so callers pass `between`, run untimed at the start of each gap, to draw fresh inputs.
//
// Environment (seconds, for quick smoke runs or longer windows):
//   LIBSTATS_BENCH_CELL_WARMUP_SECONDS (default 0.15), LIBSTATS_BENCH_CELL_SECONDS (default 0.25).
//   LIBSTATS_BENCH_VECTOR_WARM_US: vector work at the end of each spaced gap (default 100; 0 =
//   off). It runs only after the caller's enableVectorWarm(true), on a host with AVX.
//   LIBSTATS_BENCH_REFILL_MAX: the largest batch whose inputs change in each gap (default: no
//   limit; 16384 until 2026-12-25; 0 = off, to measure repeated inputs on purpose).
//   LIBSTATS_BENCH_PIN_SPINNERS: spinner threads for the clock pin (0 = off; default: the
//   caller's choice, see pinSpinnersFromEnv).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef _WIN32_WINNT
        #define _WIN32_WINNT 0x0A00  // GetSystemCpuSetInformation (MinGW defaults lower)
    #endif
    #include <cstring>
    #include <windows.h>
    #if defined(_MSC_VER) && defined(_M_X64)
        #include <intrin.h>
        #define LIBSTATS_BENCH_HAS_TSC 1
    #endif
#elif defined(__linux__)
    #include <pthread.h>
    #include <sched.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
    #include <immintrin.h>
    #define LIBSTATS_BENCH_HAS_VECTOR_WARM 1
    #if defined(__GNUC__) || defined(__clang__)
        #define LIBSTATS_BENCH_TARGET_AVX __attribute__((target("avx")))
    #else
        #define LIBSTATS_BENCH_TARGET_AVX
    #endif
#endif

// One copy of each reference function, at a fixed alignment. Inlined, every caller got its own
// copy of the loop at its own address, and the throughput loop's speed depends on that placement
// (I, Ivy Bridge: 0.42 against 0.59 ns per step for two copies of the same loop; 2026-12-20,
// docs/bench-evidence/2026-12-20-ivb-spaced-v2-pin). The level, the level-wait probes and every
// cell must time the same code, and the A/B's two binaries the same placement.
#if defined(__GNUC__) || defined(__clang__)
    #define LIBSTATS_BENCH_REF_FN __attribute__((noinline, aligned(64)))
#elif defined(_MSC_VER)
    #define LIBSTATS_BENCH_REF_FN __declspec(noinline)
#else
    #define LIBSTATS_BENCH_REF_FN
#endif

namespace bench_timing {

/// An environment variable's value, empty when unset. The Windows CRT deprecates std::getenv, and
/// these programs are compiled without _CRT_SECURE_NO_WARNINGS, so clang-cl warned on it.
inline std::string envValue(const char* name) {
#ifdef _WIN32
    char* buf = nullptr;
    std::size_t len = 0;
    std::string value;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr)
        value = buf;
    std::free(buf);
    return value;
#else
    const char* s = std::getenv(name);
    return s ? s : "";
#endif
}

struct CellBudget {
    double warmup_s = 0.15;   // this cell's own work, discarded
    double timed_s = 0.25;    // minimum timed duration
    double block_s = 0.0005;  // target length of one timed block
    std::size_t min_blocks = 7;
};

/// The default budget, with the two durations overridable from the environment.
inline CellBudget cellBudgetFromEnv() {
    CellBudget b;
    if (const std::string s = envValue("LIBSTATS_BENCH_CELL_WARMUP_SECONDS"); !s.empty()) {
        const double v = std::atof(s.c_str());
        if (v >= 0.0)
            b.warmup_s = v;
    }
    if (const std::string s = envValue("LIBSTATS_BENCH_CELL_SECONDS"); !s.empty()) {
        const double v = std::atof(s.c_str());
        if (v >= 0.0)
            b.timed_s = v;
    }
    return b;
}

#ifdef LIBSTATS_BENCH_HAS_TSC
/// Nanoseconds per time-stamp-counter tick, or 0 when the counter does not run at a constant rate
/// (CPUID 80000007H, EDX bit 8). Calibrated once against steady_clock over 50 ms: 2 parts in 10^6.
inline double tscNsPerTick() {
    static const double ns = [] {
        int r[4] = {};
        __cpuid(r, static_cast<int>(0x80000000U));
        if (static_cast<unsigned>(r[0]) < 0x80000007U)
            return 0.0;
        __cpuid(r, static_cast<int>(0x80000007U));
        if ((r[3] & (1 << 8)) == 0)
            return 0.0;
        using clk = std::chrono::steady_clock;
        const auto t0 = clk::now();
        const unsigned __int64 c0 = __rdtsc();
        auto t1 = t0;
        while (t1 - t0 < std::chrono::milliseconds(50))
            t1 = clk::now();
        const unsigned __int64 c1 = __rdtsc();
        return std::chrono::duration<double, std::nano>(t1 - t0).count() /
               static_cast<double>(c1 - c0);
    }();
    return ns;
}
#endif

/// Nanoseconds on the finest clock at hand; only differences mean anything (see the file comment).
inline double nowNs() {
#ifdef LIBSTATS_BENCH_HAS_TSC
    if (const double per_tick = tscNsPerTick(); per_tick > 0.0) {
        _mm_lfence();  // earlier work has finished, and later work has not begun
        const unsigned __int64 c = __rdtsc();
        _mm_lfence();
        return static_cast<double>(c) * per_tick;
    }
#endif
    return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

/// The smallest step nowNs() takes, the cost of reading it included.
inline double clockStepNs() {
    static const double step = [] {
        double best = 1e9;
        for (int i = 0; i < 1000; ++i) {
            const double a = nowNs();
            double b = nowNs();
            while (b <= a)
                b = nowNs();
            best = (std::min)(best, b - a);
        }
        return best;
    }();
    return step;
}

/// Below this many clock steps a median is too coarse to use (see the file comment).
inline constexpr double kCoarseSteps = 20.0;

/// Per-call times in nanoseconds over the timed blocks.
struct CellTiming {
    double median_ns = 0.0;     // median block
    double min_ns = 0.0;        // fastest block
    double mean_ns = 0.0;       // total timed time over total calls: the sustained cost
    std::size_t calls = 0;      // timed calls
    std::size_t blocks = 0;     // timed blocks
    double ref_step_ns = 0.0;   // median reference-clock sample: ns per step (see the file comment)
    double tput_step_ns = 0.0;  // median throughput-reference sample: ns per step (see tputStepNs)
    bool coarse = false;        // median under kCoarseSteps clock steps: median_ns is a mean
    int tries = 1;              // times the pin took the cell (ClockPin::time)
    bool irregular = false;     // still irregular after the last try (ClockPin::regular)
};

/// Reference-clock steps per sample: about 6 us at 3.5 GHz, long against the clock read.
inline constexpr int kRefSteps = 4096;

/// One reference-clock sample: ns per step of a dependent xorshift-multiply chain (shift, xor,
/// 64-bit multiply: about 5 cycles). Not an LCG: a compiler steps an affine recurrence several at
/// a time (AppleClang 15 ran one at half a cycle a step), which a nonlinear step prevents.
LIBSTATS_BENCH_REF_FN inline double refStepNs() {
    static volatile std::uint64_t sink = 0;
    std::uint64_t a = sink | 1;
    const double t0 = nowNs();
    for (int i = 0; i < kRefSteps; ++i)
        a = (a ^ (a >> 29)) * 0xbf58476d1ce4e5b9ULL;
    const double ns = nowNs() - t0;
    sink = a;
    return ns / kRefSteps;
}

/// One throughput-reference sample: ns per step of four independent chains of the same step,
/// kRefSteps steps in all. The latency chain above waits on its own multiply, so a second thread
/// on the same physical core (SMT) barely slows it (K: 1.441 against 1.444 ns); four chains keep
/// the multiplier busy, so a busy sibling slows them 1.4x (2026-12-18). The clock pin retakes a
/// cell when either reference is off its level.
LIBSTATS_BENCH_REF_FN inline double tputStepNs() {
    static volatile std::uint64_t sink = 0;
    std::uint64_t a = sink | 1, b = a + 2, c = a + 4, d = a + 6;
    const double t0 = nowNs();
    for (int i = 0; i < kRefSteps / 4; ++i) {
        a = (a ^ (a >> 29)) * 0xbf58476d1ce4e5b9ULL;
        b = (b ^ (b >> 29)) * 0xbf58476d1ce4e5b9ULL;
        c = (c ^ (c >> 29)) * 0xbf58476d1ce4e5b9ULL;
        d = (d ^ (d >> 29)) * 0xbf58476d1ce4e5b9ULL;
    }
    const double ns = nowNs() - t0;
    sink = a ^ b ^ c ^ d;
    return ns / kRefSteps;
}

inline double medianOf(std::vector<double>& v) {
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    return v[v.size() / 2];
}

template <class F>
CellTiming timeCell(F&& f, const CellBudget& budget = cellBudgetFromEnv()) {
    using clk = std::chrono::steady_clock;
    const auto seconds = [](clk::duration d) { return std::chrono::duration<double>(d).count(); };

    // Warm-up: this cell's own work, so the cores' clocks and the pool are in its steady state.
    std::size_t warm_calls = 0;
    const auto w0 = clk::now();
    double warm_elapsed = 0.0;
    do {
        f();
        ++warm_calls;
        warm_elapsed = seconds(clk::now() - w0);
    } while (warm_elapsed < budget.warmup_s);

    // The warm-up's late calls are the fair estimate, but its mean is good enough to size a
    // block: a block a little short or long changes nothing in the statistics below.
    const double est_call_s = warm_elapsed / static_cast<double>(warm_calls);
    std::size_t reps = 1;
    if (est_call_s > 0.0 && est_call_s < budget.block_s)
        reps = static_cast<std::size_t>(budget.block_s / est_call_s) + 1;

    // Five samples before the timed blocks and five after: one 5 us sample can catch an interrupt.
    std::vector<double> ref_ns, tput_ns;
    for (int i = 0; i < 5; ++i) {
        ref_ns.push_back(refStepNs());
        tput_ns.push_back(tputStepNs());
    }
    std::vector<double> block_ns;
    block_ns.reserve(1024);
    double total_s = 0.0;
    while (block_ns.size() < budget.min_blocks || total_s < budget.timed_s) {
        const auto t0 = clk::now();
        for (std::size_t i = 0; i < reps; ++i)
            f();
        const double s = seconds(clk::now() - t0);
        total_s += s;
        block_ns.push_back(s * 1e9 / static_cast<double>(reps));
    }
    for (int i = 0; i < 5; ++i) {
        ref_ns.push_back(refStepNs());
        tput_ns.push_back(tputStepNs());
    }

    CellTiming out;
    out.ref_step_ns = medianOf(ref_ns);
    out.tput_step_ns = medianOf(tput_ns);
    out.blocks = block_ns.size();
    out.calls = out.blocks * reps;
    out.mean_ns = total_s * 1e9 / static_cast<double>(out.calls);
    out.min_ns = *std::min_element(block_ns.begin(), block_ns.end());
    std::nth_element(block_ns.begin(),
                     block_ns.begin() + static_cast<std::ptrdiff_t>(out.blocks / 2),
                     block_ns.end());
    out.median_ns = block_ns[out.blocks / 2];
    return out;
}

/// Serial work on the calling thread for `gap_us` microseconds: a loop that reads the clock, as
/// tools/bench/batch_gap_bench.cpp does. The caller stays busy, so its core's clock stays up;
/// the pool's workers have nothing to do and go to sleep.
inline void busyGap(double gap_us) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    while (std::chrono::duration<double, std::micro>(clk::now() - t0).count() < gap_us) {
    }
}

/// A non-negative number from the environment, or `fallback` when unset or invalid.
inline double envNumber(const char* name, double fallback) {
    if (const std::string s = envValue(name); !s.empty()) {
        const double v = std::atof(s.c_str());
        if (v >= 0.0)
            return v;
    }
    return fallback;
}

/// The largest batch whose inputs a caller changes in each spaced gap (see the file comment).
inline constexpr double kRefillNoLimit = 1e15;
inline std::size_t refillMaxFromEnv() {
    return static_cast<std::size_t>(envNumber("LIBSTATS_BENCH_REFILL_MAX", kRefillNoLimit));
}

/// Set by the caller from the library's CPU detection; the warm-up needs AVX.
inline bool& vectorWarmEnabled() {
    static bool enabled = false;
    return enabled;
}
inline void enableVectorWarm(bool host_has_avx) {
    vectorWarmEnabled() = host_has_avx;
}

/// Microseconds of vector work at the end of each spaced gap: 0 when not enabled.
inline double vectorWarmUs() {
    static const double us = envNumber("LIBSTATS_BENCH_VECTOR_WARM_US", 100.0);
    return vectorWarmEnabled() ? us : 0.0;
}

#ifdef LIBSTATS_BENCH_HAS_VECTOR_WARM
/// `us` microseconds of 256-bit multiply-add on four independent chains: AVX only, so Ivy
/// Bridge runs it too. Brings the vector unit's upper lanes up before the next timed call.
LIBSTATS_BENCH_TARGET_AVX inline void vectorWarmAvx(double us) {
    using clk = std::chrono::steady_clock;
    static volatile double sink = 0.0;
    const auto end = clk::now() + std::chrono::nanoseconds(static_cast<long long>(us * 1000.0));
    const __m256d m = _mm256_set1_pd(0.9999999);
    const __m256d k = _mm256_set1_pd(1e-7);
    __m256d a = _mm256_set1_pd(sink + 1.0), b = a, c = a, d = a;
    while (clk::now() < end) {
        for (int i = 0; i < 64; ++i) {
            a = _mm256_add_pd(_mm256_mul_pd(a, m), k);
            b = _mm256_add_pd(_mm256_mul_pd(b, m), k);
            c = _mm256_add_pd(_mm256_mul_pd(c, m), k);
            d = _mm256_add_pd(_mm256_mul_pd(d, m), k);
        }
    }
    double out[4];
    _mm256_storeu_pd(out, _mm256_add_pd(_mm256_add_pd(a, b), _mm256_add_pd(c, d)));
    sink = out[0];
}
#endif

inline void vectorWarm(double us) {
#ifdef LIBSTATS_BENCH_HAS_VECTOR_WARM
    if (us > 0.0)
        vectorWarmAvx(us);
#else
    (void)us;
#endif
}

/// One line for a run's log: what the spaced gap holds.
inline void reportGap(std::FILE* out, double gap_us, bool refills) {
    if (gap_us <= 0.0)
        return;
    const std::size_t limit = refillMaxFromEnv();
    const std::string fresh = !refills || limit == 0 ? "off"
                              : limit >= static_cast<std::size_t>(kRefillNoLimit)
                                  ? "at every size"
                                  : "up to n = " + std::to_string(limit);
    std::fprintf(out,
                 "spaced gap: %.0f us; vector warm-up %.0f us; fresh inputs %s; clock step %.1f "
                 "ns\n",
                 gap_us, vectorWarmUs(), fresh.c_str(), clockStepNs());
}

/// The default `between` for timeCellSpaced: nothing.
struct NoGapWork {
    void operator()() const {}
};

/// Spaced timing: one call, then `gap_us` of serial work on the calling thread, repeated. Only
/// the time inside the call is counted, one call per block. The pattern runs for `warmup_s`
/// unmeasured, then for at least `timed_s` and kSpacedMinCalls calls; both budgets are wall time
/// of the pattern, gaps included, so a cell costs about what a back-to-back cell costs.
///
/// What it measures that timeCell cannot: back to back, the pool's workers never sleep between
/// parallel sections. With a gap they do, and a parallel batch then pays for waking them and for
/// whatever clock their cores dropped to (PLAN.md, "Pool wake-up and batch spacing").
///
/// Each gap runs, in order: the reference samples, `between` (untimed: fresh inputs), serial
/// work, then vectorWarmUs() of vector work, so the next call finds the vector unit powered up.
/// The gap's total length is `gap_us` unless `between` alone takes longer.
template <class F, class G = NoGapWork>
CellTiming timeCellSpaced(F&& f, double gap_us, const CellBudget& budget = cellBudgetFromEnv(),
                          G&& between = G{}) {
    using clk = std::chrono::steady_clock;
    constexpr std::size_t kSpacedMinCalls = 20;
    const auto seconds = [](clk::duration d) { return std::chrono::duration<double>(d).count(); };
    const double warm_us = (std::min)(vectorWarmUs(), gap_us / 2.0);
    const auto rest_of_gap = [&](clk::time_point g) {
        between();
        busyGap(gap_us - warm_us -
                std::chrono::duration<double, std::micro>(clk::now() - g).count());
        vectorWarm(warm_us);
    };

    const auto w0 = clk::now();
    do {
        f();
        rest_of_gap(clk::now());
    } while (seconds(clk::now() - w0) < budget.warmup_s);

    std::vector<double> call_ns;
    call_ns.reserve(1024);
    std::vector<double> ref_ns, tput_ns;
    ref_ns.reserve(1024);
    tput_ns.reserve(1024);
    double total_ns = 0.0;
    for (const auto t0 = clk::now();
         call_ns.size() < kSpacedMinCalls || seconds(clk::now() - t0) < budget.timed_s;) {
        const double a = nowNs();
        f();
        const double ns = nowNs() - a;
        total_ns += ns;
        call_ns.push_back(ns);
        // The gap's first few us sample the references; the gap's length is unchanged.
        const auto g = clk::now();
        ref_ns.push_back(refStepNs());
        tput_ns.push_back(tputStepNs());
        rest_of_gap(g);
    }

    CellTiming out;
    out.blocks = call_ns.size();
    out.calls = out.blocks;
    out.mean_ns = total_ns / static_cast<double>(out.calls);
    out.min_ns = *std::min_element(call_ns.begin(), call_ns.end());
    std::nth_element(call_ns.begin(), call_ns.begin() + static_cast<std::ptrdiff_t>(out.blocks / 2),
                     call_ns.end());
    out.median_ns = call_ns[out.blocks / 2];
    if (out.median_ns < kCoarseSteps * clockStepNs()) {
        out.coarse = true;
        std::sort(call_ns.begin(), call_ns.end());
        const std::size_t lo = out.blocks / 4, hi = out.blocks - lo;
        double sum = 0.0;
        for (std::size_t i = lo; i < hi; ++i)
            sum += call_ns[i];
        out.median_ns = sum / static_cast<double>(hi - lo);
    }
    out.ref_step_ns = medianOf(ref_ns);
    out.tput_step_ns = medianOf(tput_ns);
    return out;
}

/// Spinner count for the clock pin: LIBSTATS_BENCH_PIN_SPINNERS when set, else `fallback`.
inline unsigned pinSpinnersFromEnv(unsigned fallback) {
    if (const std::string s = envValue("LIBSTATS_BENCH_PIN_SPINNERS"); !s.empty()) {
        const long v = std::atol(s.c_str());
        if (v >= 0 && v <= 256)
            return static_cast<unsigned>(v);
    }
    return fallback;
}

/// One logical CPU of a physical core, and the core's rank: higher is the faster core class.
struct PlacementCpu {
    unsigned cpu;
    long rank;
};

/// One logical CPU per physical core the process may run on, in the OS's order, each with its
/// core's rank: the clock pin's placement. Windows ranks by the CPU set's scheduling class, then
/// efficiency class; Linux by acpi_cppc/highest_perf, else cpufreq/cpuinfo_max_freq. Empty where
/// the topology is unknown or affinity is not hard (macOS), or on Windows with more than one
/// processor group.
inline std::vector<PlacementCpu> placementCpus() {
    std::vector<PlacementCpu> out;
#if defined(_WIN32) && _WIN32_WINNT >= 0x0A00
    if (GetActiveProcessorGroupCount() != 1)
        return out;
    DWORD_PTR process_mask = 0, system_mask = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask))
        return out;
    ULONG len = 0;
    GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0);
    std::vector<std::uint64_t> buf(len / sizeof(std::uint64_t) + 1);  // 8-byte aligned
    if (len == 0 || !GetSystemCpuSetInformation(
                        static_cast<SYSTEM_CPU_SET_INFORMATION*>(static_cast<void*>(buf.data())),
                        len, &len, GetCurrentProcess(), 0))
        return out;
    const auto* bytes = static_cast<const unsigned char*>(static_cast<const void*>(buf.data()));
    std::vector<unsigned> cores_seen;
    for (ULONG at = 0; at < len;) {
        SYSTEM_CPU_SET_INFORMATION entry{};
        std::memcpy(&entry, bytes + at, (std::min)(sizeof(entry), std::size_t{len - at}));
        const auto* e = &entry;
        if (e->Size == 0)
            break;
        at += e->Size;
        if (e->Type != CpuSetInformation)
            continue;
        const unsigned cpu = e->CpuSet.LogicalProcessorIndex;
        if (cpu >= 8 * sizeof(DWORD_PTR) || !(process_mask & (DWORD_PTR{1} << cpu)))
            continue;
        const unsigned core = e->CpuSet.CoreIndex;
        if (std::find(cores_seen.begin(), cores_seen.end(), core) != cores_seen.end())
            continue;
        cores_seen.push_back(core);
        out.push_back({cpu, 256L * e->CpuSet.SchedulingClass + e->CpuSet.EfficiencyClass});
    }
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0)
        return out;
    std::vector<std::pair<long, long>> seen;  // (package, core) already placed
    for (unsigned cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &set))
            continue;
        const auto read = [cpu](const char* leaf) {
            const std::string path =
                "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/" + leaf;
            long v = -1;
            if (std::FILE* f = std::fopen(path.c_str(), "r")) {
                if (std::fscanf(f, "%ld", &v) != 1)
                    v = -1;
                std::fclose(f);
            }
            return v;
        };
        const std::pair<long, long> key{read("topology/physical_package_id"),
                                        read("topology/core_id")};
        if (key.first < 0 || key.second < 0)
            return {};
        if (std::find(seen.begin(), seen.end(), key) == seen.end()) {
            seen.push_back(key);
            long rank = read("acpi_cppc/highest_perf");
            if (rank < 0)
                rank = read("cpufreq/cpuinfo_max_freq");
            out.push_back({cpu, rank < 0 ? 0 : rank});
        }
    }
#endif
    return out;
}

/// The calling thread's affinity, saved by pinThisThread for restoreThisThread.
struct SavedAffinity {
#if defined(_WIN32)
    DWORD_PTR mask = 0;
#elif defined(__linux__)
    cpu_set_t set{};
#endif
    bool valid = false;
};

/// Holds the calling thread on logical CPU `cpu`; saves its affinity in `saved` when given.
inline bool pinThisThread(unsigned cpu, SavedAffinity* saved) {
#if defined(_WIN32)
    const DWORD_PTR prev = SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu);
    if (prev == 0)
        return false;
    if (saved) {
        saved->mask = prev;
        saved->valid = true;
    }
    return true;
#elif defined(__linux__)
    if (saved) {
        CPU_ZERO(&saved->set);
        saved->valid = pthread_getaffinity_np(pthread_self(), sizeof(saved->set), &saved->set) == 0;
        if (!saved->valid)
            return false;
    }
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(cpu, &one);
    return pthread_setaffinity_np(pthread_self(), sizeof(one), &one) == 0;
#else
    (void)cpu;
    (void)saved;
    return false;
#endif
}

inline void restoreThisThread(const SavedAffinity& saved) {
    if (!saved.valid)
        return;
#if defined(_WIN32)
    SetThreadAffinityMask(GetCurrentThread(), saved.mask);
#elif defined(__linux__)
    pthread_setaffinity_np(pthread_self(), sizeof(saved.set), &saved.set);
#endif
}

/// Holds `spinners` threads busy while single-threaded cells are timed, so the calling core runs
/// at the all-core turbo limit (see the file comment). The destructor stops and joins them, so
/// no spinner outlives the pin, whatever path leaves the scope. With 0 spinners, or once stood
/// down, it still places the measuring thread for single-threaded cells.
class ClockPin {
   public:
    /// `tol`: the relative distance from the pinned reference within which a cell's reference
    /// counts as on the level. K's turbo levels are 2.8% apart at the bottom (3.5 against 3.6).
    explicit ClockPin(unsigned spinners, double tol = 0.015)
        : tol_(tol), requested_(spinners), owner_(std::this_thread::get_id()) {
        // Placement: the measuring thread on the last core of the highest rank (the first core
        // takes most interrupts on Windows), spinners round-robin on the others. Z's cores 0 and
        // 4 (scheduling class 1) run the references 1.4-1.5x faster than its other four.
        {
            const std::vector<PlacementCpu> cpus = placementCpus();
            if (cpus.size() >= 2) {
                std::size_t pick = 0;
                for (std::size_t i = 1; i < cpus.size(); ++i)
                    if (cpus[i].rank >= cpus[pick].rank)
                        pick = i;
                timed_cpu_ = cpus[pick].cpu;
                timed_rank_ = cpus[pick].rank;
                for (std::size_t i = 0; i < cpus.size(); ++i) {
                    if (i == pick)
                        continue;
                    spinner_cpus_.push_back(cpus[i].cpu);
                    slower_cores_ += cpus[i].rank < timed_rank_ ? 1 : 0;
                }
                placed_ = true;
            }
        }
        try {
            for (unsigned i = 0; i < spinners; ++i)
                threads_.emplace_back([this, i] {
                    if (placed_)
                        pinThisThread(spinner_cpus_[i % spinner_cpus_.size()], nullptr);
                    run();
                });
        } catch (...) {
            stopAndJoin();  // the destructor does not run for a constructor that throws
            throw;
        }
        waitParked(spinners);
        if (spinners == 0)
            return;
        hold(true);
        // The pinned level: kLevelGroups medians of 5 samples, 1 ms apart, after 200 ms to settle.
        busyGap(200000.0);
        std::vector<double> ref, tput, ref_groups, tput_groups;
        for (int g = 0; g < kLevelGroups; ++g) {
            std::vector<double> r, t;
            for (int i = 0; i < 5; ++i) {
                r.push_back(refStepNs());
                t.push_back(tputStepNs());
                busyGap(1000.0);
            }
            ref.insert(ref.end(), r.begin(), r.end());
            tput.insert(tput.end(), t.begin(), t.end());
            ref_groups.push_back(medianOf(r));
            tput_groups.push_back(medianOf(t));
        }
        reference_ns_ = medianOf(ref);
        tput_reference_ns_ = medianOf(tput);
        // Stand down where the spinners do not hold the clock. On Z (Ryzen 7 7445HS, 6 cores,
        // 5 spinners) the held clock flaps between two levels 1.5x apart within a second, while
        // parked it holds within 1% (2026-12-20); the level waits then chase a level that keeps
        // moving (a Uniform and Gaussian smoke: 13-18 of 18 cells off the level, 870-1340 s of
        // waits, against 7-16 s pin off). A pin that cannot hold a level only costs time.
        CellTiming g;
        std::size_t off = 0;
        for (std::size_t i = 0; i < ref_groups.size(); ++i) {
            g.ref_step_ns = ref_groups[i];
            g.tput_step_ns = tput_groups[i];
            off += onLevel(g) ? 0 : 1;
        }
        held_off_share_ = static_cast<double>(off) / static_cast<double>(ref_groups.size());
        if (held_off_share_ > kMaxHeldOffShare)
            standDown();
    }
    ~ClockPin() {
        stopAndJoin();
        unpinCaller();
    }
    ClockPin(const ClockPin&) = delete;
    ClockPin& operator=(const ClockPin&) = delete;

    /// The level check at start: kLevelGroups medians of 5 samples with the spinners held. More
    /// than kMaxHeldOffShare of them off the level and the pin stands down (spinners joined,
    /// cells timed as with 0 spinners), and report() says so.
    static constexpr int kLevelGroups = 200;
    static constexpr double kMaxHeldOffShare = 0.10;

    bool active() const { return !threads_.empty(); }
    bool placed() const { return placed_; }
    bool stoodDown() const { return stood_down_; }
    double heldOffShare() const { return held_off_share_; }
    unsigned spinners() const { return static_cast<unsigned>(threads_.size()); }
    double referenceNs() const { return reference_ns_; }
    double tputReferenceNs() const { return tput_reference_ns_; }
    std::size_t retakes() const { return retakes_; }
    std::size_t offLevel() const { return off_level_; }
    std::size_t irregular() const { return irregular_; }
    std::size_t levelWaits() const { return level_waits_; }
    std::size_t levelWaitTimeouts() const { return level_wait_timeouts_; }
    double levelWaitSeconds() const { return level_wait_s_; }
    std::size_t pinnedCells() const { return pinned_cells_; }
    std::size_t multiIrregular() const { return multi_irregular_; }

    /// Spinners busy (true) or parked (false). Returns once every spinner is in that state.
    /// The measuring thread is placed (held, true) or given back its own affinity (false)
    /// whether or not spinners run: placement outlives a stand-down.
    void hold(bool on) {
        if (on)
            pinCaller();
        if (active()) {
            {
                std::lock_guard<std::mutex> lk(m_);
                spin_.store(on, std::memory_order_relaxed);
            }
            cv_.notify_all();
            waitParked(on ? 0 : spinners());
        }
        if (!on)
            unpinCaller();
    }

    /// Both references within `tol` of their pinned levels: the latency one sees the clock, the
    /// throughput one also a busy SMT sibling.
    bool onLevel(const CellTiming& t) const {
        const auto within = [&](double v, double level) {
            return v >= level * (1.0 - tol_) && v <= level * (1.0 + tol_);
        };
        return within(t.ref_step_ns, reference_ns_) && within(t.tput_step_ns, tput_reference_ns_);
    }

    /// Times one cell with `time()` (a call that returns CellTiming). A single-threaded cell runs
    /// pinned and is retaken, up to kMaxTries in all, while a reference is off its level or the
    /// cell is irregular (regular(), below); this applies with 0 spinners too, the level check
    /// aside. Before retaking an off-level try, it waits for the level (waitForLevel), so the
    /// retake does not land in the same disturbance. A cell still failing is counted in
    /// offLevel() or irregular(). A multi-threaded cell runs with the spinners parked and is
    /// retaken by the same regularity test, up to `multi_tries` in all; the most regular try is
    /// kept, flagged and counted (multiIrregular()).
    static constexpr int kMaxTries = 3;
    template <class TimeFn>
    CellTiming time(bool single_threaded, TimeFn&& time_cell, int multi_tries = kMaxTries) {
        hold(single_threaded);  // places the measuring thread; spinners too when active
        if (!single_threaded) {
            ++multi_cells_;
            CellTiming most_regular;
            for (int attempt = 1; attempt <= multi_tries; ++attempt) {
                multi_retakes_ += attempt > 1 ? 1 : 0;
                CellTiming t = time_cell();
                t.tries = attempt;
                if (regular(t))
                    return t;
                if (attempt == 1 || irregularity(t) < irregularity(most_regular))
                    most_regular = t;
            }
            ++multi_irregular_;
            most_regular.tries = multi_tries;
            most_regular.irregular = true;
            return most_regular;
        }
        ++pinned_cells_;
        // Keep the first clean try; failing that, the most regular try on the level, else the
        // most regular try.
        CellTiming best;
        bool best_on = false;
        for (int attempt = 1; attempt <= kMaxTries; ++attempt) {
            if (attempt > 1)
                ++retakes_;
            CellTiming t = time_cell();
            t.tries = attempt;
            const bool on = !active() || onLevel(t);
            if (on && regular(t))
                return t;
            if (attempt == 1 || (on && !best_on) ||
                (on == best_on && irregularity(t) < irregularity(best))) {
                best = t;
                best_on = on;
            }
            if (!on && attempt < kMaxTries)
                waitForLevel();
        }
        if (!best_on)
            ++off_level_;
        else
            ++irregular_;
        best.tries = kMaxTries;
        best.irregular = !regular(best);
        return best;
    }

    /// Median call within kMaxRegularity of the fastest, or within kRegularityFloorNs of it: a
    /// slow-call episode covering most of the cell's calls (see the file comment) moves the median
    /// and leaves the minimum. The floor keeps calls of a few hundred ns, whose spread is mostly
    /// the clock read and cache state, from counting as irregular (K, 2026-12-19: an assumption
    /// under test, not a measured bound).
    static constexpr double kMaxRegularity = 1.10;
    static constexpr double kRegularityFloorNs = 200.0;
    static double irregularity(const CellTiming& t) {
        return t.min_ns > 0.0 ? t.median_ns / t.min_ns : 1.0;
    }
    static bool regular(const CellTiming& t) {
        return irregularity(t) <= kMaxRegularity || t.median_ns - t.min_ns <= kRegularityFloorNs;
    }

    /// Waits, with the spinners held, until kLevelRun polls in a row find both references on
    /// level: a poll every kLevelPollUs, each the median of 5 samples, for at most kLevelWaitS.
    /// Without spinners it returns at once. A disturbance of a minute outlasts back-to-back
    /// retakes; waiting it out costs nothing on a quiet machine.
    static constexpr double kLevelPollUs = 500000.0;
    static constexpr int kLevelRun = 3;
    static constexpr double kLevelWaitS = 60.0;
    void waitForLevel() {
        if (!active())
            return;
        ++level_waits_;
        const auto start = std::chrono::steady_clock::now();
        const auto waited_s = [&] {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        };
        int run = 0;
        while (run < kLevelRun) {
            if (waited_s() >= kLevelWaitS) {
                ++level_wait_timeouts_;
                // A level the clock does not return to within a minute is not a level: the start
                // check can pass while the clock happens to sit still (Z: 1 run in 12, which then
                // ran 1.5x slow for 1,067 s), so the first timed-out wait also stands the pin down.
                level_wait_s_ += waited_s();
                stood_down_after_cells_ = pinned_cells_;
                standDown();
                return;
            }
            busyGap(kLevelPollUs);
            std::vector<double> ref, tput;
            for (int i = 0; i < 5; ++i) {
                ref.push_back(refStepNs());
                tput.push_back(tputStepNs());
            }
            CellTiming probe;
            probe.ref_step_ns = medianOf(ref);
            probe.tput_step_ns = medianOf(tput);
            run = onLevel(probe) ? run + 1 : 0;
        }
        level_wait_s_ += waited_s();
    }

    /// One line for a log: spinners, the pinned level, and the retake counts.
    void report(std::FILE* f, const char* when) const {
        {
            if (placed_)
                std::fprintf(f,
                             "pin placement (%s): measuring thread on CPU %u (rank %ld), %u "
                             "spinners on %zu other physical cores, %u of them of a lower rank\n",
                             when, timed_cpu_, timed_rank_, requested_, spinner_cpus_.size(),
                             slower_cores_);
            else
                std::fprintf(f, "pin placement (%s): none (no core topology or no hard affinity)\n",
                             when);
        }
        if (!active()) {
            if (stood_down_ && stood_down_after_cells_ > 0)
                std::fprintf(f,
                             "clock pin (%s): stood down after %zu pinned cells, a level wait "
                             "timed out (%.0f s; level %.5f ns/step, tol %.1f%%): the spinners do "
                             "not hold this clock\n",
                             when, stood_down_after_cells_, kLevelWaitS, reference_ns_,
                             tol_ * 100.0);
            else if (stood_down_)
                std::fprintf(f,
                             "clock pin (%s): stood down, %.0f%% of held level samples off the "
                             "level (%.5f ns/step, tol %.1f%%; limit %.0f%%): the spinners do not "
                             "hold this clock\n",
                             when, held_off_share_ * 100.0, reference_ns_, tol_ * 100.0,
                             kMaxHeldOffShare * 100.0);
            std::fprintf(f,
                         "clock pin (%s): off; %zu single-threaded cells, %zu retakes, %zu "
                         "irregular after 3 tries (median/min > %.2f and median - min > %.0f "
                         "ns)\n",
                         when, pinned_cells_, retakes_, irregular_, kMaxRegularity,
                         kRegularityFloorNs);
        } else {
            std::fprintf(f,
                         "clock pin (%s): %u spinners, level %.5f ns/step (tol %.1f%%), %zu "
                         "pinned cells, %zu retakes, %zu off the level after 3 tries; "
                         "throughput level %.5f ns/step; %zu irregular after 3 tries "
                         "(median/min > %.2f and median - min > %.0f ns); %zu waits for the "
                         "level, %.1f s in all, %zu timed out (%.0f s)\n",
                         when, spinners(), reference_ns_, tol_ * 100.0, pinned_cells_, retakes_,
                         off_level_, tput_reference_ns_, irregular_, kMaxRegularity,
                         kRegularityFloorNs, level_waits_, level_wait_s_, level_wait_timeouts_,
                         kLevelWaitS);
        }
        std::fprintf(f,
                     "multi-threaded cells (%s): %zu cells, %zu retakes, %zu irregular after "
                     "the last try (same test)\n",
                     when, multi_cells_, multi_retakes_, multi_irregular_);
        std::fflush(f);
    }

   private:
    void standDown() {
        stopAndJoin();
        threads_.clear();
        stood_down_ = true;
    }

    // The caller is held only while spinners run, and only from the thread that made the pin.
    void pinCaller() {
        if (placed_ && !caller_pinned_ && std::this_thread::get_id() == owner_)
            caller_pinned_ = pinThisThread(timed_cpu_, &caller_saved_);
    }
    void unpinCaller() {
        if (caller_pinned_ && std::this_thread::get_id() == owner_) {
            restoreThisThread(caller_saved_);
            caller_pinned_ = false;
        }
    }

    void stopAndJoin() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
            spin_.store(false, std::memory_order_relaxed);
        }
        cv_.notify_all();
        for (std::thread& t : threads_)
            t.join();
    }

    void waitParked(unsigned n) {
        std::unique_lock<std::mutex> lk(m_);
        parked_cv_.wait(lk, [&] { return parked_ == n; });
    }

    void run() {
        // The reference clock's own step: a nonlinear chain no compiler can collapse.
        std::uint64_t a = 0x9e3779b97f4a7c15ULL;
        for (;;) {
            if (!spin_.load(std::memory_order_relaxed)) {
                std::unique_lock<std::mutex> lk(m_);
                ++parked_;
                parked_cv_.notify_all();
                cv_.wait(lk, [&] { return stop_ || spin_.load(std::memory_order_relaxed); });
                --parked_;
                parked_cv_.notify_all();
                if (stop_)
                    break;
            }
            for (int i = 0; i < 4096; ++i)  // about 5 us between checks
                a = (a ^ (a >> 29)) * 0xbf58476d1ce4e5b9ULL;
        }
        sink_.store(a, std::memory_order_relaxed);
    }

    double tol_;
    unsigned requested_ = 0;
    std::thread::id owner_;
    bool placed_ = false;
    unsigned timed_cpu_ = 0;
    long timed_rank_ = 0;
    unsigned slower_cores_ = 0;
    std::vector<unsigned> spinner_cpus_;
    bool caller_pinned_ = false;
    SavedAffinity caller_saved_;
    bool stood_down_ = false;
    std::size_t stood_down_after_cells_ = 0;  // 0: at start, by the level check
    double held_off_share_ = 0.0;
    double reference_ns_ = 0.0;
    double tput_reference_ns_ = 0.0;
    std::size_t retakes_ = 0, off_level_ = 0, irregular_ = 0, pinned_cells_ = 0;
    std::size_t multi_cells_ = 0, multi_retakes_ = 0, multi_irregular_ = 0;
    std::size_t level_waits_ = 0, level_wait_timeouts_ = 0;
    double level_wait_s_ = 0.0;
    std::vector<std::thread> threads_;
    std::mutex m_;
    std::condition_variable cv_, parked_cv_;
    std::atomic<bool> spin_{false};
    bool stop_ = false;
    unsigned parked_ = 0;
    std::atomic<std::uint64_t> sink_{0};
};

}  // namespace bench_timing
