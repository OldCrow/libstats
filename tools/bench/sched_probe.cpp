// sched_probe: step 5 experiment E1 (dev's PLAN.md). Times one PARALLEL batch under several
// scheduling rules, on the library's global pool, without changing the library:
//
//   vec      one public batch call, FORCE_VECTORIZED (the baseline)
//   even     ParallelUtils::parallelForSlices without a floor. Through E2 that was min(T, N/64)
//            even ranges, one pool task each; since the decided rule is in the library it is the
//            library's job (guided pieces, the late join on its full wake), and the name is kept
//            only so the run scripts still parse
//   rangesK  approach A: min(K*T, N/64) even ranges, one pool task each; the caller waits
//   claimK   approach B, fixed: min(K*T, N/64) even pieces claimed from an atomic index by the
//            caller and up to T-1 woken workers
//   guidedD  approach B, guided: the same claimers; a claim takes max(256, remaining/(D*T))
//            elements, rounded down to 64, the remainder folded into a claim that would leave
//            less than 64; `guided` is guided2
//   lib      the library as a distribution calls it: ParallelUtils::parallelForSlices with the
//            row's elements per helper (detail::elementsPerHelper for the tier in use), so the
//            work floor, the E-cluster key and the late join all apply; see "The lib rule" below
//   libq     lib without its counters: the same call and nothing else, for timing (E3)
//   ...NC    suffix on a B rule: no caller; up to T workers claim and the caller waits
//   ...J     suffix on a B rule (E2 stage 2): the caller wakes its T-1 helpers, blocks until the
//            first of them enters the job, then claims with them (a caller that keeps its CPU
//            delays the woken workers on macOS; K's 2026-12-04 re-check)
//
// Every piece is handed to the kernel in calls of 1,024 elements, the remainder folded into the
// last (detail::forEachSliceOfRange), as the library does; a guided piece below 1,024 is one
// call. In B the caller waits for the claimed pieces to finish, not for every woken worker to
// start: a worker that wakes after the last claim finds nothing and returns.
//
// usage: LIBSTATS_THREAD_COUNT=T sched_probe <rows> <sizes> <gaps_us> <schedules>
//   rows from GammaCDF, LogNormal, Poisson; every argument comma-separated.
// Per cell (row, size, gap, schedule; the schedules interleaved within each gap): 0.4 s warm-up,
// then at least 1 s and 20 calls timed with the busy gap after each, as batch_gap_bench. Prints
// the median, 10th and 90th percentile call in ns per element, and whether the output matched
// the vec output bit for bit.
//
// SCHED_TRACE=1 (B rules only) also records who ran each piece (the caller is runner 0) and
// when, and after each cell prints a `#trace` line of medians over the timed calls: the caller's
// submit loop (us from the call's start to its first claim or its wait), the caller's share of
// the elements, the caller's and the workers' ns per element inside pieces, the first and last
// worker start, the last piece end, the longest piece (us) and the runners used. Two clock reads
// per piece: a trace run is not a timing record.
//
// Each thread calls its own copy of the distribution, so pieces do not contend on one object's
// shared_mutex (the library's PARALLEL path takes it once per batch). SCHED_SHARED=1 uses one
// object for every thread, as K's first E1 run did.
//
// SCHED_GAP=sleep (E2 stage 0): the caller blocks for the gap instead of spinning; see gap().
// Every row then also reports GapMode and GapAchievedUs, the median gap measured (columns after
// BitIdentical, so readers keyed on column names are unaffected).
//
// SCHED_WAKE=loop|batch (E2 stage 1): how a B rule wakes its helpers. loop (the default, E1's
// wake): one ThreadPool::submitVoid per helper, a queue lock, a push and a notify each. batch: one
// ThreadPool::submitBatch for all of them, one lock and one wake. Rows report it in a Wake column
// after GapAchievedUs. chain (E4 follow-up, dev's PLAN.md, "Best-practice review of the pool",
// gap 1): the caller submits one task; each helper, before it claims, submits the next with
// submitVoid while helpers remain to be woken and elements remain to be claimed, so the caller
// pays for one wake at any helper count.
//
// SCHED_LATE_CLAIM=<pct> (E4 follow-up; floor rules only, 0 or unset: off): a helper that arrives
// when fewer than pct% of a floor's worth of elements (floor / cost per element) remain unclaimed
// claims nothing and leaves; once it has claimed, it claims to the end. The caller never declines.
// Rows report it in a LateClaimPct column after EKeyFrac.
//
// SCHED_WAKE_EACH_MAX=<n> (E4 helper sweep): sets the global pool's submitBatch cut-off
// (ThreadPool::setBatchWakeEachMax): batches of up to n copies get one notify_one each, larger
// ones one notify_all. Unset: the library's default. It changes SCHED_WAKE=batch rules and the
// lib rule, whose batches go through submitBatch. Rows report the pool's value in a WakeEachMax
// column after LateClaimPct.
//
// Floor rules (E2 stage 2): the suffix /F<us><r|t>[E] on a B rule, e.g. guidedJ/F25r (F > 0; the
// rule without a suffix is floor 0, every helper). The rule wakes
// floor(N x cost per element / F) helpers, at most T-1 (T for an NC rule), and the call runs on
// that many runners (helpers, plus the caller unless NC), the guided divisor counting only them;
// with no helper the caller runs the batch alone, one kernel call over [0, N), as vec does. The
// cost per element is r, the row's own, or t, the tier's: one constant for every row, the
// geometric mean of Poisson's and LogNormal's. Both are measured once per process, before the
// cells, as a vec call of 10,000 elements back to back (a busy gap of 0, whatever SCHED_GAP says;
// 0.4 s warm-up, then the median of at least 0.5 s and 20 calls), and printed as `# cost` lines.
// The time since the previous call is not a rule input: it is the cell's gap (GapAchievedUs).
// Every row reports Floor_us (0: no floor), CostSrc (-, row or tier), CostNs and Helpers (pool
// tasks woken: 0 for vec and a caller-alone call; -1 for even and rangesK, not computed), as
// columns after Wake.
//
// The E-cluster key (E2 stage 2 follow-up): a trailing E on the floor suffix, e.g. guided/F50rE,
// makes the rule read the caller's CPU at each call's start (pthread_cpu_number_np) and, when it
// is an efficiency core (below hw.perflevel1.logicalcpu), wake every helper as floor 0 does
// instead of the floor's count; on a performance core the floor applies. On M after a sleeping
// gap the whole process sits on the E cluster and a floor on the busy cost wakes 8x too few
// helpers, while a busy gap of the same length leaves the caller on P: the time since the
// previous call cannot tell the two apart, the caller's cluster can. Where the machine has no
// efficiency cores (Intel Macs, Linux, Windows) the key never fires and the schedule is the plain
// floor: a control. Every row reports EKeyFrac, the fraction of its timed calls in which the key
// fired (0 without the key), as the last column; the header line reports ecpus.
//
// The lib rule (the native check of the library's E-cluster key, on M): each call reads the
// caller's cluster at its start, as the library does a moment later, and counts the threads that
// ran a kernel call (one atomic OR per kernel call: a check, not a timing record). EKeyFrac is
// the fraction of timed calls that started on an efficiency core; Helpers is the floor's count,
// min(T-1, N/256-1, N / elements per helper). After the cell a `#lib` line gives the elements per
// helper, the floor's helpers, and for the calls that started on a performance core and on an
// efficiency core: how many, and the median and largest number of runners; OverOnP counts the
// performance-core calls with more runners than the floor's helpers plus one. The key works if
// OverOnP is 0, or a handful (the probe's read and the library's are two reads, and the caller
// can change cluster between them), and calls that start on an efficiency core have more runners
// than that (up to T). Without efficiency cores every call is a performance-core call and
// OverOnP must be 0: a control. The runners are the threads that got a piece; after a sleep on
// Apple silicon only the efficiency cluster is awake, so they stop at its size whatever was
// woken. WokenOnP and WokenOnE are therefore the helpers each call queued (the difference in
// ThreadPool::getSubmittedTaskCount across it), as median and largest, with the smallest for
// efficiency-core calls: under the key every one of them must read T-1.
//
// SCHED_CPU=1 (macOS on Apple silicon only; implies SCHED_TRACE) also reads the CPU number
// (pthread_cpu_number_np) at each piece's start and end and at each call's start; a vec call is
// one piece run by the caller (E2 stage 2's guard on M's vec bimodality: the cluster a vec call
// starts on). After each B or vec cell it prints a `#cpu` line: medians over the timed calls of
// the elements run on efficiency cores
// (CPUs below hw.perflevel1.logicalcpu; by the piece's start CPU), the caller's own elements on
// them, the pieces that changed CPU and that changed cluster between start and end, the ns per
// element of pieces on each cluster, and the efficiency-core runners; and the fraction of calls
// that started on an efficiency core and whose last-ending piece ran on one. Separate lines, so
// `#trace` readers are unaffected.
//
// Scheduling levers on macOS (Apple silicon; refused elsewhere), for the E-cluster placement E2
// stage 0 found on M after a sleeping gap:
//   SCHED_WORKER_QOS=interactive|initiated|default|utility: each pool worker sets its own QoS
//     class the first time it runs a piece (unset: the pool's, QOS_CLASS_DEFAULT on macOS 27).
//   SCHED_CALLER_QOS=...: the calling thread's QoS class (unset: a CLI main thread's,
//     USER_INTERACTIVE).
//   SCHED_WORKGROUP=1: the caller and each worker join one os_workgroup_parallel.
// The header and a closing `# qos` line report what was asked and what each thread reads back.
#include "libstats/core/dispatch_thresholds.h"
#include "libstats/distributions/gamma.h"
#include "libstats/distributions/lognormal.h"
#include "libstats/distributions/poisson.h"
#include "libstats/libstats.h"
#include "libstats/platform/slice_ranges.h"
#include "libstats/platform/thread_pool.h"
#include "sustained_timing.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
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
#include <thread>
#include <vector>

#if defined(__APPLE__) && defined(__aarch64__)
    #include <os/workgroup.h>
    #include <pthread.h>
    #include <pthread/qos.h>
    #include <sys/sysctl.h>
    #define SCHED_HAS_CPU 1
#endif
#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
#endif

using clk = std::chrono::steady_clock;
using Hint = stats::detail::PerformanceHint;
using Kernel = std::function<void(std::size_t, std::size_t)>;

namespace {

using bench_timing::envValue;

double nsSince(clk::time_point t) {
    return std::chrono::duration<double, std::nano>(clk::now() - t).count();
}

// The gap after each call (E2 stage 0, dev's PLAN.md). SCHED_GAP=busy (the default, E1's gap):
// the caller spins, so its core stays busy through the gap. SCHED_GAP=sleep: the caller blocks,
// as a caller that sleeps between batches does. On Windows a plain sleep lasts to the next timer
// tick (15.6 ms), so the probe waits on a high-resolution waitable timer instead (Sleep() if the
// timer cannot be created); elsewhere std::this_thread::sleep_for. gap() returns the gap achieved,
// in us, which the CSV reports, since a sleep can overshoot.
bool g_sleepGap = false;

// SCHED_WAKE=batch: a B rule wakes its helpers with one submitBatch (see the file header).
bool g_batchWake = false;
// SCHED_WAKE=chain: each helper wakes the next (see the file header).
bool g_chainWake = false;
// SCHED_LATE_CLAIM=<pct>: see the file header; 0 is off.
long g_lateClaimPct = 0;

// SCHED_JOIN_US=<us>: the bound on a J rule's wait for its first worker (unset: unbounded).
// SCHED_JOIN_WAIT=cv|yield|spin: how the caller waits (default cv). See Job::waitFirstWorker.
long g_joinUs = -1;
enum class JoinWait { cv, yield, spin };
JoinWait g_joinWait = JoinWait::cv;
// SCHED_JOIN_HOLD=1: hold every helper at the job's door until the caller's bounded wait ends, so
// the bound fires on every call and JoinWaitUs measures the wait the mechanism achieves. Needs
// SCHED_JOIN_US. A check of the wait, not a schedule: its timings are not a result.
bool g_joinHold = false;

#ifdef _WIN32
HANDLE hiresTimer() {
    static HANDLE h = CreateWaitableTimerExW(
        nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    return h;
}
#endif

void sleepFor(double us) {
#ifdef _WIN32
    if (HANDLE h = hiresTimer()) {
        LARGE_INTEGER due;
        due.QuadPart = -static_cast<LONGLONG>(us * 10.0);  // relative, in 100 ns units
        if (SetWaitableTimer(h, &due, 0, nullptr, nullptr, FALSE)) {
            WaitForSingleObject(h, INFINITE);
            return;
        }
    }
    Sleep(static_cast<DWORD>(std::ceil(us / 1000.0)));
#else
    std::this_thread::sleep_for(std::chrono::duration<double, std::micro>(us));
#endif
}

double gap(double us) {
    if (us <= 0)
        return 0;
    const auto t0 = clk::now();
    if (g_sleepGap) {
        sleepFor(us);
    } else {
        while (std::chrono::duration<double, std::micro>(clk::now() - t0).count() < us) {
        }
    }
    return std::chrono::duration<double, std::micro>(clk::now() - t0).count();
}

double meanOf(const std::vector<double>& v) {
    double t = 0;
    for (double x : v)
        t += x;
    return v.empty() ? 0.0 : t / static_cast<double>(v.size());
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

// The CPU the calling thread runs on, -1 where SCHED_CPU is unsupported or off.
bool g_cpuTag = false;
int g_eCpus = 0;  // CPUs [0, g_eCpus) are the efficiency cores; 0 where there are none
int cpuNow() {
#ifdef SCHED_HAS_CPU
    std::size_t c = 0;
    if (g_cpuTag && pthread_cpu_number_np(&c) == 0)
        return static_cast<int>(c);
#endif
    return -1;
}
// The E-cluster key's read: is the calling thread on an efficiency core now? Independent of
// SCHED_CPU, so a timed cell pays only this read.
bool callerOnE() {
#ifdef SCHED_HAS_CPU
    std::size_t c = 0;
    if (g_eCpus > 0 && pthread_cpu_number_np(&c) == 0)
        return static_cast<int>(c) < g_eCpus;
#endif
    return false;
}
// One spin iteration of SCHED_JOIN_WAIT=spin: a pause hint, so a hyperthread sibling or the
// memory system is not hammered, without giving up the CPU.
void cpuRelax() {
#if defined(_MSC_VER)
    YieldProcessor();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

struct Piece {
    int runner;
    double start_ns, end_ns;
    std::size_t len;
    int cpu0 = -1, cpu1 = -1;  // SCHED_CPU: the CPU at the piece's start and end
};
struct Trace {
    clk::time_point t0;
    double submit_ns = 0;
    double join_ns = 0;         // J: the caller's wait for its first worker, this call
    bool join_timeout = false;  // J: the bound (SCHED_JOIN_US) ended that wait
    int callCpu = -1;           // SCHED_CPU: the caller's CPU at the call's start
    std::vector<Piece> pieces;
    std::atomic<std::size_t> np{0};
};
std::atomic<int> g_next_runner{1};
thread_local int t_runner = -1;
#ifdef SCHED_HAS_CPU
qos_class_t g_workerQos = QOS_CLASS_UNSPECIFIED;  // UNSPECIFIED: leave the pool's
os_workgroup_t g_workgroup = nullptr;
std::atomic<int> g_wgFailures{0};
std::mutex g_qosMutex;
std::vector<qos_class_t> g_workerQosSeen;  // read back by each worker after its setup
const char* qosName(qos_class_t q) {
    switch (q) {
        case QOS_CLASS_USER_INTERACTIVE:
            return "interactive";
        case QOS_CLASS_USER_INITIATED:
            return "initiated";
        case QOS_CLASS_DEFAULT:
            return "default";
        case QOS_CLASS_UTILITY:
            return "utility";
        case QOS_CLASS_BACKGROUND:
            return "background";
        case QOS_CLASS_UNSPECIFIED:
            return "unspecified";
    }
    return "?";
}
bool parseQos(const char* v, qos_class_t& q) {
    for (qos_class_t c : {QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_USER_INITIATED, QOS_CLASS_DEFAULT,
                          QOS_CLASS_UTILITY}) {
        if (std::strcmp(v, qosName(c)) == 0) {
            q = c;
            return true;
        }
    }
    return false;
}
// Joins g_workgroup until the thread exits: a thread that exits while joined traps in
// libdispatch (SIGTRAP), so each thread's membership leaves in a thread_local destructor.
struct WorkgroupMembership {
    os_workgroup_join_token_s token{};
    bool joined = false;
    ~WorkgroupMembership() {
        if (joined)
            os_workgroup_leave(g_workgroup, &token);
    }
};
void joinWorkgroup() {
    if (!g_workgroup)
        return;
    thread_local WorkgroupMembership m;
    if (m.joined)
        return;
    if (os_workgroup_join(g_workgroup, &m.token) == 0)
        m.joined = true;
    else
        g_wgFailures.fetch_add(1);
}
#endif

int workerRunner() {
    if (t_runner < 0) {
        t_runner = g_next_runner.fetch_add(1);
#ifdef SCHED_HAS_CPU
        if (g_workerQos != QOS_CLASS_UNSPECIFIED)
            pthread_set_qos_class_self_np(g_workerQos, 0);
        joinWorkgroup();
        std::lock_guard<std::mutex> lk(g_qosMutex);
        g_workerQosSeen.push_back(qos_class_self());
#endif
    }
    return t_runner;
}
constexpr std::size_t kAlign = stats::detail::kSliceRangeAlign;

// The lib rule: while set, every kernel call ORs its runner into g_libRunners.
std::atomic<bool> g_libTrack{false};
std::atomic<std::uint64_t> g_libRunners{0};
int bitCount(std::uint64_t v) {
    int c = 0;
    for (; v; v &= v - 1)
        ++c;
    return c;
}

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
    std::size_t guideDiv = 2;
    Trace* trace = nullptr;
    std::atomic<std::size_t> next{0};       // fixed: next piece; guided: next element
    std::atomic<std::size_t> doneElems{0};  // the call is complete when this reaches n
    std::atomic<bool> workerIn{false};      // J: a worker has entered the job
    std::atomic<bool> held{false};          // SCHED_JOIN_HOLD: helpers wait while set
    std::atomic<std::size_t> chainLeft{0};  // SCHED_WAKE=chain: helpers still to wake
    std::size_t lateMin = 0;                // SCHED_LATE_CLAIM: a helper's arrival minimum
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
            std::size_t take =
                std::max<std::size_t>(256, rem / (guideDiv * threads)) / kAlign * kAlign;
            if (rem - std::min(take, rem) < kAlign)
                take = rem;
            if (next.compare_exchange_weak(cur, cur + take, std::memory_order_relaxed)) {
                b = cur;
                e = cur + take;
                return true;
            }
        }
    }

    void work(int runner) {
        while (runner != 0 && held.load(std::memory_order_acquire))
            std::this_thread::yield();
        if (runner != 0 && !workerIn.exchange(true, std::memory_order_acq_rel)) {
            std::lock_guard<std::mutex> lk(m);
            cv.notify_all();
        }
        if (runner != 0 && lateMin > 0 &&
            n - std::min(n, next.load(std::memory_order_relaxed)) < lateMin)
            return;
        std::size_t b, e;
        while (claim(b, e)) {
            const int c0 = trace ? cpuNow() : -1;
            const double s = trace ? nsSince(trace->t0) : 0;
            stats::detail::forEachSliceOfRange(b, e, kSlice, *kernel);
            if (trace) {
                const double t1 = nsSince(trace->t0);
                trace->pieces[trace->np.fetch_add(1, std::memory_order_relaxed)] = {
                    runner, s, t1, e - b, c0, cpuNow()};
            }
            if (doneElems.fetch_add(e - b, std::memory_order_acq_rel) + (e - b) == n) {
                std::lock_guard<std::mutex> lk(m);
                cv.notify_all();
            }
        }
    }

    // J: wait until a worker has entered the job. SCHED_JOIN_US bounds the wait (unset:
    // unbounded, E2's late join as run, always on the condition variable); SCHED_JOIN_WAIT picks
    // the mechanism: cv, a timed condition-variable wait (MSVC times it in whole milliseconds);
    // yield, a loop of std::this_thread::yield until a worker enters or the bound passes; or
    // spin, the same loop without giving up the CPU (cpuRelax between reads), so the caller can
    // read the clock and the bound is real on macOS too, where a thread that has yielded is not
    // run again until a piece ends (K's and M's stage 2). Records the wait achieved and whether
    // the bound ended it.
    void waitFirstWorker() {
        const auto t = clk::now();
        bool timedOut = false;
        const auto entered = [this] { return workerIn.load(std::memory_order_acquire); };
        if (g_joinUs < 0) {
            std::unique_lock<std::mutex> lk(m);
            cv.wait(lk, entered);
        } else if (g_joinWait != JoinWait::cv) {
            const auto deadline = t + std::chrono::microseconds(g_joinUs);
            if (g_joinWait == JoinWait::yield) {
                while (!entered() && clk::now() < deadline)
                    std::this_thread::yield();
            } else {
                while (!entered() && clk::now() < deadline)
                    cpuRelax();
            }
            timedOut = !entered();
        } else {
            std::unique_lock<std::mutex> lk(m);
            timedOut = !cv.wait_for(lk, std::chrono::microseconds(g_joinUs), entered);
        }
        if (trace) {
            trace->join_ns = nsSince(t);
            trace->join_timeout = timedOut;
        }
    }

    void waitAll() {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [this] { return doneElems.load(std::memory_order_acquire) == n; });
    }
};

// SCHED_WAKE=chain: one helper's task. It wakes the next helper, if one is still to be woken and
// elements are still unclaimed, before it works.
void chainTask(const std::shared_ptr<Job>& job) {
    if (job->next.load(std::memory_order_relaxed) < job->n &&
        job->chainLeft.fetch_sub(1, std::memory_order_acq_rel) > 1) {
        stats::ParallelUtils::getGlobalThreadPool().submitVoid([job] { chainTask(job); });
    }
    job->work(workerRunner());
}

void runClaim(std::size_t n, std::size_t threads, std::size_t fixedPieces, std::size_t guideDiv,
              bool callerJoins, bool joinLate, const Kernel& k, Trace* trace,
              std::size_t lateMin = 0) {
    auto job = std::make_shared<Job>();
    job->guideDiv = guideDiv;
    job->trace = trace;
    if (trace) {
        trace->np.store(0, std::memory_order_relaxed);
        trace->join_ns = 0;
        trace->join_timeout = false;
        trace->callCpu = cpuNow();
        trace->t0 = clk::now();
    }
    job->kernel = &k;
    job->n = n;
    job->threads = threads;
    job->fixedPieces = fixedPieces;
    job->lateMin = lateMin;
    job->held.store(g_joinHold && callerJoins && joinLate, std::memory_order_relaxed);
    // Upper bound on pieces, so no more workers are woken than there are pieces.
    const std::size_t maxPieces = fixedPieces ? fixedPieces : std::max<std::size_t>(1, n / 256);
    const std::size_t runners = std::min(threads, maxPieces);
    const std::size_t helpers = callerJoins ? runners - 1 : runners;
    auto& pool = stats::ParallelUtils::getGlobalThreadPool();
    if (g_chainWake) {
        if (helpers > 0) {
            job->chainLeft.store(helpers, std::memory_order_relaxed);
            pool.submitVoid([job] { chainTask(job); });
        }
    } else if (g_batchWake) {
        pool.submitBatch(helpers, [job] { job->work(workerRunner()); });
    } else {
        for (std::size_t h = 0; h < helpers; ++h)
            pool.submitVoid([job] { job->work(workerRunner()); });
    }
    if (trace)
        trace->submit_ns = nsSince(trace->t0);
    if (callerJoins) {
        if (joinLate && helpers > 0)
            job->waitFirstWorker();
        job->held.store(false, std::memory_order_release);
        job->work(0);
    }
    job->waitAll();
    // Kernel lifetime: a late worker touches only `next`, never the kernel, once claims are gone.
}

// The caller alone, one kernel call over [0, n): vec, and a floor rule that wakes no helper. With
// a trace, recorded as one piece of runner 0.
void runAlone(std::size_t n, const Kernel& k, Trace* trace) {
    if (!trace) {
        k(0, n);
        return;
    }
    trace->np.store(0, std::memory_order_relaxed);
    trace->join_ns = 0;
    trace->join_timeout = false;
    trace->submit_ns = 0;
    trace->callCpu = cpuNow();
    trace->t0 = clk::now();
    k(0, n);
    trace->pieces[0] = {0, 0.0, nsSince(trace->t0), n, trace->callCpu, cpuNow()};
    trace->np.store(1, std::memory_order_relaxed);
}

// A schedule: a rule name, and for a B rule an optional floor suffix /F<us><r|t>[E].
struct Schedule {
    std::string rule;
    long floorUs = 0;   // 0: no floor
    char costSrc = 0;   // 'r' (the row's cost) or 't' (the tier's); 0 without a floor
    bool eKey = false;  // E: every helper when the caller starts on an efficiency core
};
bool parseSchedule(const std::string& s, Schedule& out) {
    const auto slash = s.find('/');
    out.rule = s.substr(0, slash);
    if (slash == std::string::npos)
        return true;
    std::string f = s.substr(slash + 1);
    if (f.size() > 1 && f.back() == 'E') {
        out.eKey = true;
        f.pop_back();
    }
    if (f.size() < 3 || f[0] != 'F' || (f.back() != 'r' && f.back() != 't'))
        return false;
    char* end = nullptr;
    const long us = std::strtol(f.c_str() + 1, &end, 10);
    if (end != f.c_str() + f.size() - 1 || us <= 0)
        return false;
    out.floorUs = us;
    out.costSrc = f.back();
    return true;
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
    std::vector<Schedule> parsed(scheds.size());
    bool anyFloor = false;
    for (std::size_t i = 0; i < scheds.size(); ++i) {
        if (!parseSchedule(scheds[i], parsed[i])) {
            std::fprintf(stderr, "bad floor in schedule %s (want /F<us>r or /F<us>t, E)\n",
                         scheds[i].c_str());
            return 2;
        }
        if (parsed[i].floorUs > 0 && parsed[i].rule.rfind("claim", 0) != 0 &&
            parsed[i].rule.rfind("guided", 0) != 0) {
            std::fprintf(stderr, "a floor needs a B rule: %s\n", scheds[i].c_str());
            return 2;
        }
        anyFloor = anyFloor || parsed[i].floorUs > 0;
    }
    constexpr std::size_t kCostN = 10000;  // the cost calibration's size (floor rules)
    const std::size_t max_n =
        std::max(*std::max_element(sizes.begin(), sizes.end()), anyFloor ? kCostN : 0);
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
    // One copy per thread: the public batch call takes the distribution's shared_mutex, which the
    // library's PARALLEL path takes once per batch, not per piece. With one shared object, small
    // pieces on many threads measure that lock's contention. SCHED_SHARED=1 restores the single
    // object (K's first E1 run, 2026-12-01).
    const bool sharedDist = envValue("SCHED_SHARED") == "1";
    t_runner = 0;  // the calling thread
    const std::string wqEnv = envValue("SCHED_WORKER_QOS");
    const std::string cqEnv = envValue("SCHED_CALLER_QOS");
    const bool wantWg = envValue("SCHED_WORKGROUP") == "1";
#ifdef SCHED_HAS_CPU
    if (!wqEnv.empty() && !parseQos(wqEnv.c_str(), g_workerQos)) {
        std::fprintf(stderr,
                     "SCHED_WORKER_QOS must be interactive, initiated, default or "
                     "utility, not %s\n",
                     wqEnv.c_str());
        return 2;
    }
    qos_class_t callerQos = QOS_CLASS_UNSPECIFIED;
    if (!cqEnv.empty()) {
        if (!parseQos(cqEnv.c_str(), callerQos)) {
            std::fprintf(stderr,
                         "SCHED_CALLER_QOS must be interactive, initiated, default or "
                         "utility, not %s\n",
                         cqEnv.c_str());
            return 2;
        }
        pthread_set_qos_class_self_np(callerQos, 0);
    }
    if (wantWg) {
        os_workgroup_attr_s attr = OS_WORKGROUP_ATTR_INITIALIZER_DEFAULT;
        g_workgroup = os_workgroup_parallel_create("sched_probe", &attr);
        if (!g_workgroup) {
            std::fprintf(stderr, "os_workgroup_parallel_create failed\n");
            return 2;
        }
        joinWorkgroup();
    }
#else
    if (!wqEnv.empty() || !cqEnv.empty() || wantWg) {
        std::fprintf(stderr,
                     "SCHED_WORKER_QOS, SCHED_CALLER_QOS and SCHED_WORKGROUP need macOS "
                     "on Apple silicon\n");
        return 2;
    }
#endif
    const std::vector<stats::PoissonDistribution> poissons(128, poisson);
    const std::vector<stats::LogNormalDistribution> lognormals(128, lognormal);
    const std::vector<stats::GammaDistribution> gammas(128, gamma);
    const Hint vecHint{Hint::PreferredStrategy::FORCE_VECTORIZED, std::nullopt};
    const std::string gapEnv = envValue("SCHED_GAP");
    if (gapEnv == "sleep") {
        g_sleepGap = true;
    } else if (!gapEnv.empty() && gapEnv != "busy") {
        std::fprintf(stderr, "SCHED_GAP must be busy or sleep, not %s\n", gapEnv.c_str());
        return 2;
    }
    const std::string wakeEnv = envValue("SCHED_WAKE");
    if (wakeEnv == "batch") {
        g_batchWake = true;
    } else if (wakeEnv == "chain") {
        g_chainWake = true;
    } else if (!wakeEnv.empty() && wakeEnv != "loop") {
        std::fprintf(stderr, "SCHED_WAKE must be loop, batch or chain, not %s\n", wakeEnv.c_str());
        return 2;
    }
    const std::string eachEnv = envValue("SCHED_WAKE_EACH_MAX");
    if (!eachEnv.empty()) {
        char* end = nullptr;
        const long each = std::strtol(eachEnv.c_str(), &end, 10);
        if (*end != '\0' || each < 0) {
            std::fprintf(stderr, "SCHED_WAKE_EACH_MAX must be a whole number, not %s\n",
                         eachEnv.c_str());
            return 2;
        }
        stats::ParallelUtils::getGlobalThreadPool().setBatchWakeEachMax(
            static_cast<std::size_t>(each));
    }
    const std::string lateEnv = envValue("SCHED_LATE_CLAIM");
    if (!lateEnv.empty()) {
        char* end = nullptr;
        g_lateClaimPct = std::strtol(lateEnv.c_str(), &end, 10);
        if (*end != '\0' || g_lateClaimPct < 0) {
            std::fprintf(stderr, "SCHED_LATE_CLAIM must be a whole percentage, not %s\n",
                         lateEnv.c_str());
            return 2;
        }
    }
    const std::string joinUsEnv = envValue("SCHED_JOIN_US");
    if (!joinUsEnv.empty()) {
        char* end = nullptr;
        const long v = std::strtol(joinUsEnv.c_str(), &end, 10);
        if (*end != '\0' || v < 0) {
            std::fprintf(stderr, "SCHED_JOIN_US must be a whole number of us, not %s\n",
                         joinUsEnv.c_str());
            return 2;
        }
        g_joinUs = v;
    }
    const std::string joinWaitEnv = envValue("SCHED_JOIN_WAIT");
    if (joinWaitEnv == "yield") {
        g_joinWait = JoinWait::yield;
    } else if (joinWaitEnv == "spin") {
        g_joinWait = JoinWait::spin;
    } else if (!joinWaitEnv.empty() && joinWaitEnv != "cv") {
        std::fprintf(stderr, "SCHED_JOIN_WAIT must be cv, yield or spin, not %s\n",
                     joinWaitEnv.c_str());
        return 2;
    }
    const char* joinWaitName =
        g_joinUs < 0
            ? "unbounded"
            : (g_joinWait == JoinWait::yield ? "yield"
                                             : (g_joinWait == JoinWait::spin ? "spin" : "cv"));
    g_joinHold = envValue("SCHED_JOIN_HOLD") == "1";
    if (g_joinHold && g_joinUs < 0) {
        std::fprintf(stderr,
                     "SCHED_JOIN_HOLD=1 needs SCHED_JOIN_US: an unbounded wait would hang\n");
        return 2;
    }

#ifdef SCHED_HAS_CPU
    std::printf("# qos worker_asked=%s caller_asked=%s caller_reads=%s workgroup=%d\n",
                qosName(g_workerQos), cqEnv.empty() ? "-" : cqEnv.c_str(),
                qosName(qos_class_self()), wantWg ? 1 : 0);
#endif
#ifdef SCHED_HAS_CPU
    {
        std::size_t len = sizeof(g_eCpus);
        if (sysctlbyname("hw.perflevel1.logicalcpu", &g_eCpus, &len, nullptr, 0) != 0)
            g_eCpus = 0;
    }
#endif
    const std::string threadsEnv = envValue("LIBSTATS_THREAD_COUNT");
    std::printf(
        "# sched_probe T=%zu shared_dist=%d threads_env=%s gap=%s wake=%s join_us=%ld "
        "join_wait=%s join_hold=%d ecpus=%d\n",
        T, sharedDist ? 1 : 0, threadsEnv.empty() ? "-" : threadsEnv.c_str(),
        g_sleepGap ? "sleep" : "busy", g_batchWake ? "batch" : "loop", g_joinUs, joinWaitName,
        g_joinHold ? 1 : 0, g_eCpus);

    const auto makeKernel = [&](const std::string& row) -> Kernel {
        const double* xs = (row == "Poisson" ? x_counts : x_pos).data();
        return [&, row, xs](std::size_t start, std::size_t len) {
            const std::size_t d = sharedDist ? 0 : static_cast<std::size_t>(workerRunner()) % 128;
            if (g_libTrack.load(std::memory_order_relaxed))
                g_libRunners.fetch_or(std::uint64_t{1} << (workerRunner() % 64),
                                      std::memory_order_relaxed);
            std::span<const double> in(xs + start, len);
            std::span<double> out(ys.data() + start, len);
            if (row == "GammaCDF")
                gammas[d].getCumulativeProbability(in, out, vecHint);
            else if (row == "LogNormal")
                lognormals[d].getProbability(in, out, vecHint);
            else
                poissons[d].getProbability(in, out, vecHint);
        };
    };

    // Floor rules: each row's vec cost per element, back to back, and the tier's (see the header).
    std::vector<std::pair<std::string, double>> rowCost;
    double tierCost = 0;
    if (anyFloor) {
        const auto vecCost = [&](const Kernel& k) {
            for (const auto t0 = clk::now(); nsSince(t0) < 0.4e9;)
                k(0, kCostN);
            std::vector<double> v;
            for (const auto t0 = clk::now(); nsSince(t0) < 0.5e9 || v.size() < 20;) {
                const auto a = clk::now();
                k(0, kCostN);
                v.push_back(nsSince(a) / static_cast<double>(kCostN));
            }
            return quantile(v, 0.5);
        };
        std::vector<std::string> costRows{"Poisson", "LogNormal"};
        for (const auto& r : rows)
            if (std::find(costRows.begin(), costRows.end(), r) == costRows.end())
                costRows.push_back(r);
        for (const auto& r : costRows) {
            rowCost.emplace_back(r, vecCost(makeKernel(r)));
            std::printf("# cost row=%s n=%zu ns_per_element=%.3f\n", r.c_str(), kCostN,
                        rowCost.back().second);
        }
        tierCost = std::sqrt(rowCost[0].second * rowCost[1].second);
        std::printf("# cost tier=geomean(Poisson,LogNormal) ns_per_element=%.3f\n", tierCost);
    }
    const auto costOf = [&](const std::string& row) {
        for (const auto& rc : rowCost)
            if (rc.first == row)
                return rc.second;
        return 0.0;
    };

    std::printf(
        "Row,Size,Gap_us,Threads,Schedule,MedianNsPerElement,P10,P90,Calls,BitIdentical,GapMode,"
        "GapAchievedUs,Wake,Floor_us,CostSrc,CostNs,Helpers,EKeyFrac,LateClaimPct,WakeEachMax\n");
    g_cpuTag = envValue("SCHED_CPU") == "1";
    const int eCpus = g_eCpus;
    if (g_cpuTag && eCpus <= 0) {
        std::fprintf(stderr, "SCHED_CPU=1 needs macOS on Apple silicon with efficiency cores\n");
        return 2;
    }
    const bool tracing = g_cpuTag || envValue("SCHED_TRACE") == "1";
    Trace trace;
    trace.pieces.resize(max_n / kAlign + 64);
    if (tracing)
        std::printf(
            "#trace,Row,Size,Gap_us,Threads,Schedule,SubmitUs,CallerShare,CallerPieceNs,"
            "WorkerPieceNs,FirstWorkerStartUs,LastWorkerStartUs,LastEndUs,LongestPieceUs,"
            "Runners,JoinWaitUs,JoinTimeoutFrac,JoinWaitP90Us,JoinWaitMaxUs\n");
    if (g_cpuTag)
        std::printf(
            "#cpu,Row,Size,Gap_us,Threads,Schedule,ECpus,ElemsOnE,CallerElemsOnE,"
            "PiecesMovedCpu,PiecesMovedCluster,PNsPerElem,ENsPerElem,ERunners,"
            "CallStartOnE,LastEndOnE\n");

    for (const auto& row : rows) {
        const Kernel kernel = makeKernel(row);
        for (std::size_t n : sizes) {
            kernel(0, n);
            std::copy(ys.begin(), ys.begin() + static_cast<std::ptrdiff_t>(n), ref.begin());
            const std::size_t blocks = std::max<std::size_t>(1, n / kAlign);
            for (double g : gaps) {
                for (std::size_t si = 0; si < scheds.size(); ++si) {
                    const std::string& s = scheds[si];
                    const Schedule& sc = parsed[si];
                    const std::string& rule = sc.rule;
                    std::function<void()> call;
                    bool isB = false;
                    long helpersOut = 0;  // the Helpers column
                    double costNs = 0;
                    std::size_t lateMin = 0;    // SCHED_LATE_CLAIM, in elements
                    std::size_t eKeyCalls = 0;  // E key: calls in which it fired (timed loop)
                    const bool eKey = sc.eKey && sc.floorUs > 0 && eCpus > 0;
                    const bool isLib = rule == "lib";
                    std::size_t libPerHelper = 0;
                    std::vector<double> libRunP, libRunE;    // runners per timed call, by start
                    std::vector<double> libWokeP, libWokeE;  // helpers woken per timed call
                    if (rule == "vec") {
                        // Traced only for SCHED_CPU (the cluster a vec call starts on).
                        call = [&] { runAlone(n, kernel, g_cpuTag ? &trace : nullptr); };
                    } else if (rule == "even") {
                        helpersOut = -1;
                        call = [&] { stats::ParallelUtils::parallelForSlices(n, kSlice, kernel); };
                    } else if (isLib || rule == "libq") {
                        using stats::detail::DistributionType;
                        using stats::detail::OperationType;
                        libPerHelper = row == "GammaCDF"
                                           ? stats::detail::elementsPerHelper(
                                                 DistributionType::GAMMA, OperationType::CDF)
                                           : stats::detail::elementsPerHelper(
                                                 row == "LogNormal" ? DistributionType::LOG_NORMAL
                                                                    : DistributionType::POISSON,
                                                 OperationType::PDF);
                        const std::size_t all = std::min(T, std::max<std::size_t>(1, n / 256)) - 1;
                        helpersOut =
                            static_cast<long>(libPerHelper ? std::min(all, n / libPerHelper) : all);
                        if (!isLib)
                            call = [&] {
                                stats::ParallelUtils::parallelForSlices(n, kSlice, libPerHelper,
                                                                        kernel);
                            };
                        else
                            call = [&] {
                                const bool onE = callerOnE();
                                g_libRunners.store(0, std::memory_order_relaxed);
                                auto& pool = stats::ParallelUtils::getGlobalThreadPool();
                                const std::size_t queued = pool.getSubmittedTaskCount();
                                stats::ParallelUtils::parallelForSlices(n, kSlice, libPerHelper,
                                                                        kernel);
                                (onE ? libWokeE : libWokeP)
                                    .push_back(
                                        static_cast<double>(pool.getSubmittedTaskCount() - queued));
                                (onE ? libRunE : libRunP)
                                    .push_back(static_cast<double>(
                                        bitCount(g_libRunners.load(std::memory_order_relaxed))));
                            };
                    } else if (rule.rfind("ranges", 0) == 0) {
                        helpersOut = -1;
                        const std::size_t k = std::strtoul(rule.c_str() + 6, nullptr, 10);
                        const std::size_t r = std::min(k * T, blocks);
                        call = [&, r] { runRanges(n, r, kernel); };
                    } else if (rule.rfind("claim", 0) == 0 || rule.rfind("guided", 0) == 0) {
                        const bool joins =
                            !(rule.size() > 2 && rule.compare(rule.size() - 2, 2, "NC") == 0);
                        const bool late = rule.back() == 'J';
                        const bool guided = rule.rfind("guided", 0) == 0;
                        const std::size_t k =
                            std::strtoul(rule.c_str() + (guided ? 6 : 5), nullptr, 10);
                        if (!guided && k == 0) {
                            std::fprintf(stderr, "bad schedule %s\n", s.c_str());
                            return 2;
                        }
                        const std::size_t div = guided && k ? k : 2;
                        // The runners: T, or under a floor its helpers plus the caller (unless
                        // NC); runClaim caps them at the pieces available.
                        std::size_t threads = T;
                        if (sc.floorUs > 0) {
                            costNs = sc.costSrc == 'r' ? costOf(row) : tierCost;
                            const double want = std::floor(static_cast<double>(n) * costNs /
                                                           (static_cast<double>(sc.floorUs) * 1e3));
                            const std::size_t cap = joins ? T - 1 : T;
                            const std::size_t h = want >= static_cast<double>(cap)
                                                      ? cap
                                                      : static_cast<std::size_t>(want);
                            threads = h == 0 ? 0 : (joins ? h + 1 : h);
                            if (g_lateClaimPct > 0 && costNs > 0)
                                lateMin = static_cast<std::size_t>(
                                    static_cast<double>(sc.floorUs) * 1e3 *
                                    static_cast<double>(g_lateClaimPct) / 100.0 / costNs);
                        }
                        const std::size_t p = guided ? 0 : std::min(k * threads, blocks);
                        isB = true;
                        if (threads != 0) {
                            const std::size_t maxPieces = p ? p : std::max<std::size_t>(1, n / 256);
                            const std::size_t runners = std::min(threads, maxPieces);
                            helpersOut = static_cast<long>(joins ? runners - 1 : runners);
                        }
                        if (eKey) {
                            // The key's full wake: floor 0's runners, as the rule without a floor.
                            const std::size_t pFull = guided ? 0 : std::min(k * T, blocks);
                            call = [&, p, pFull, div, joins, late, threads, T, lateMin] {
                                std::size_t th = threads, pcs = p;
                                if (callerOnE()) {
                                    th = T;
                                    pcs = pFull;
                                    ++eKeyCalls;
                                }
                                if (th == 0)
                                    runAlone(n, kernel, tracing ? &trace : nullptr);
                                else
                                    runClaim(n, th, pcs, div, joins, late, kernel,
                                             tracing ? &trace : nullptr, lateMin);
                            };
                        } else if (threads == 0) {
                            call = [&] { runAlone(n, kernel, tracing ? &trace : nullptr); };
                        } else {
                            call = [&, p, div, joins, late, threads, lateMin] {
                                runClaim(n, threads, p, div, joins, late, kernel,
                                         tracing ? &trace : nullptr, lateMin);
                            };
                        }
                    } else {
                        std::fprintf(stderr, "unknown schedule %s\n", s.c_str());
                        return 2;
                    }
                    const bool traced = (tracing && isB) || (g_cpuTag && rule == "vec");
                    std::fill(ys.begin(), ys.begin() + static_cast<std::ptrdiff_t>(n), -1.0);
                    g_libTrack.store(isLib, std::memory_order_relaxed);
                    for (const auto t0 = clk::now(); nsSince(t0) < 0.4e9;) {
                        call();
                        gap(g);
                    }
                    const bool same = std::memcmp(ys.data(), ref.data(), n * sizeof(double)) == 0;
                    std::vector<double> ns;
                    std::vector<double> gapsDone;
                    std::vector<std::vector<double>> tr(11);
                    std::vector<std::vector<double>> cu(9);  // SCHED_CPU, per call
                    eKeyCalls = 0;
                    libRunP.clear();
                    libRunE.clear();
                    libWokeP.clear();
                    libWokeE.clear();
                    for (const auto t0 = clk::now(); nsSince(t0) < 1.0e9 || ns.size() < 20;) {
                        const auto a = clk::now();
                        call();
                        ns.push_back(nsSince(a) / static_cast<double>(n));
                        if (traced) {
                            const std::size_t np = trace.np.load();
                            double cE = 0, cNs = 0, wE = 0, wNs = 0, first = 1e18, last = 0,
                                   lastEnd = 0, longest = 0;
                            std::vector<int> used;
                            for (std::size_t i = 0; i < np; ++i) {
                                const Piece& pc = trace.pieces[i];
                                const double d = pc.end_ns - pc.start_ns;
                                (pc.runner == 0 ? cE : wE) += static_cast<double>(pc.len);
                                (pc.runner == 0 ? cNs : wNs) += d;
                                lastEnd = std::max(lastEnd, pc.end_ns);
                                longest = std::max(longest, d);
                                if (pc.runner != 0) {
                                    first = std::min(first, pc.start_ns);
                                    last = std::max(last, pc.start_ns);
                                }
                                if (std::find(used.begin(), used.end(), pc.runner) == used.end())
                                    used.push_back(pc.runner);
                            }
                            tr[0].push_back(trace.submit_ns / 1e3);
                            tr[1].push_back(cE / static_cast<double>(n));
                            tr[2].push_back(cE > 0 ? cNs / cE : 0);
                            tr[3].push_back(wE > 0 ? wNs / wE : 0);
                            tr[4].push_back(first < 1e17 ? first / 1e3 : 0);
                            tr[5].push_back(last / 1e3);
                            tr[6].push_back(lastEnd / 1e3);
                            tr[7].push_back(longest / 1e3);
                            tr[8].push_back(static_cast<double>(used.size()));
                            tr[9].push_back(trace.join_ns / 1e3);
                            tr[10].push_back(trace.join_timeout ? 1.0 : 0.0);
                            if (g_cpuTag) {
                                const auto onE = [eCpus](int c) { return c >= 0 && c < eCpus; };
                                double eE = 0, cEonE = 0, moved = 0, movedCl = 0, pE = 0, pNs = 0,
                                       eNs = 0, eEl = 0, endAt = -1;
                                bool lastOnE = false;
                                std::vector<int> eRun;
                                for (std::size_t i = 0; i < np; ++i) {
                                    const Piece& pc = trace.pieces[i];
                                    const double len = static_cast<double>(pc.len);
                                    const double d = pc.end_ns - pc.start_ns;
                                    const bool e0 = onE(pc.cpu0);
                                    if (e0) {
                                        eE += len;
                                        eEl += len;
                                        eNs += d;
                                        if (pc.runner == 0)
                                            cEonE += len;
                                        if (std::find(eRun.begin(), eRun.end(), pc.runner) ==
                                            eRun.end())
                                            eRun.push_back(pc.runner);
                                    } else {
                                        pE += len;
                                        pNs += d;
                                    }
                                    moved += pc.cpu0 != pc.cpu1 ? 1 : 0;
                                    movedCl += e0 != onE(pc.cpu1) ? 1 : 0;
                                    if (pc.end_ns > endAt) {
                                        endAt = pc.end_ns;
                                        lastOnE = onE(pc.cpu1);
                                    }
                                }
                                const double pieces = np ? static_cast<double>(np) : 1;
                                cu[0].push_back(eE / static_cast<double>(n));
                                cu[1].push_back(cE > 0 ? cEonE / cE : 0);
                                cu[2].push_back(moved / pieces);
                                cu[3].push_back(movedCl / pieces);
                                if (pE > 0)
                                    cu[4].push_back(pNs / pE);
                                if (eEl > 0)
                                    cu[5].push_back(eNs / eEl);
                                cu[6].push_back(static_cast<double>(eRun.size()));
                                cu[7].push_back(onE(trace.callCpu) ? 1 : 0);
                                cu[8].push_back(lastOnE ? 1 : 0);
                            }
                        }
                        gapsDone.push_back(gap(g));
                    }
                    g_libTrack.store(false, std::memory_order_relaxed);
                    if (isLib)
                        eKeyCalls = libRunE.size();
                    std::printf(
                        "%s,%zu,%.0f,%zu,%s,%.3f,%.3f,%.3f,%zu,%d,%s,%.1f,%s,%ld,%s,%.3f,%ld,"
                        "%.3f,%ld,%zu\n",
                        row.c_str(), n, g, T, s.c_str(), quantile(ns, 0.5), quantile(ns, 0.1),
                        quantile(ns, 0.9), ns.size(), same ? 1 : 0, g_sleepGap ? "sleep" : "busy",
                        quantile(gapsDone, 0.5),
                        g_chainWake ? "chain" : (g_batchWake ? "batch" : "loop"), sc.floorUs,
                        sc.costSrc == 'r' ? "row" : (sc.costSrc == 't' ? "tier" : "-"), costNs,
                        helpersOut,
                        ns.empty()
                            ? 0.0
                            : static_cast<double>(eKeyCalls) / static_cast<double>(ns.size()),
                        sc.floorUs > 0 ? g_lateClaimPct : 0L,
                        stats::ParallelUtils::getGlobalThreadPool().getBatchWakeEachMax());
                    if (isLib) {
                        const auto med = [](const std::vector<double>& v) {
                            return v.empty() ? 0.0 : quantile(v, 0.5);
                        };
                        const auto top = [](const std::vector<double>& v) {
                            return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end());
                        };
                        const auto overOnP = std::count_if(
                            libRunP.begin(), libRunP.end(),
                            [&](double r) { return r > static_cast<double>(helpersOut + 1); });
                        std::printf(
                            "#lib,%s,%zu,%.0f,%zu,%s,ElementsPerHelper=%zu,FloorHelpers=%ld,"
                            "CallsOnP=%zu,RunnersOnP=%.0f,MaxRunnersOnP=%.0f,OverOnP=%lld,CallsOnE="
                            "%zu,"
                            "RunnersOnE=%.0f,MaxRunnersOnE=%.0f,WokenOnP=%.0f,MaxWokenOnP=%.0f,"
                            "WokenOnE=%.0f,MinWokenOnE=%.0f,MaxWokenOnE=%.0f\n",
                            row.c_str(), n, g, T, g_sleepGap ? "sleep" : "busy", libPerHelper,
                            helpersOut, libRunP.size(), med(libRunP), top(libRunP),
                            static_cast<long long>(overOnP), libRunE.size(), med(libRunE),
                            top(libRunE), med(libWokeP), top(libWokeP), med(libWokeE),
                            libWokeE.empty() ? 0.0
                                             : *std::min_element(libWokeE.begin(), libWokeE.end()),
                            top(libWokeE));
                    }
                    if (tracing && isB)
                        std::printf(
                            "#trace,%s,%zu,%.0f,%zu,%s,%.1f,%.3f,%.1f,%.1f,%.1f,%.1f,%.1f,"
                            "%.1f,%.0f,%.1f,%.3f,%.1f,%.1f\n",
                            row.c_str(), n, g, T, s.c_str(), quantile(tr[0], 0.5),
                            quantile(tr[1], 0.5), quantile(tr[2], 0.5), quantile(tr[3], 0.5),
                            quantile(tr[4], 0.5), quantile(tr[5], 0.5), quantile(tr[6], 0.5),
                            quantile(tr[7], 0.5), quantile(tr[8], 0.5), quantile(tr[9], 0.5),
                            meanOf(tr[10]), quantile(tr[9], 0.9), quantile(tr[9], 1.0));
                    if (g_cpuTag && traced) {
                        const auto med = [&](std::size_t i) {
                            return cu[i].empty() ? 0.0 : quantile(cu[i], 0.5);
                        };
                        const auto mean = [&](std::size_t i) {
                            double t = 0;
                            for (double v : cu[i])
                                t += v;
                            return cu[i].empty() ? 0.0 : t / static_cast<double>(cu[i].size());
                        };
                        std::printf(
                            "#cpu,%s,%zu,%.0f,%zu,%s,%d,%.3f,%.3f,%.3f,%.3f,%.1f,%.1f,%.0f,"
                            "%.3f,%.3f\n",
                            row.c_str(), n, g, T, s.c_str(), eCpus, med(0), med(1), med(2), med(3),
                            med(4), med(5), med(6), mean(7), mean(8));
                    }
                    std::fflush(stdout);
                }
            }
        }
    }
#ifdef SCHED_HAS_CPU
    {
        std::lock_guard<std::mutex> lk(g_qosMutex);
        std::printf("# qos end caller_reads=%s workers=%zu worker_reads=",
                    qosName(qos_class_self()), g_workerQosSeen.size());
        for (std::size_t i = 0; i < g_workerQosSeen.size(); ++i)
            std::printf("%s%s", i ? "|" : "", qosName(g_workerQosSeen[i]));
        std::printf(" workgroup_join_failures=%d\n", g_wgFailures.load());
        std::fflush(stdout);
    }
#endif
}
