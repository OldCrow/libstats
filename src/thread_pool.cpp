#include "libstats/platform/thread_pool.h"

#include "libstats/common/cpu_detection_fwd.h"         // Use lightweight forward declarations
#include "libstats/common/distribution_impl_common.h"  // SIMD + parallel (AQ-7)
#include "libstats/common/platform_constants_fwd.h"    // Use lightweight forward declarations
#include "libstats/core/math_constants.h"
#include "libstats/core/statistical_constants.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>

// Platform-specific includes (conditionally accepted when properly guarded)
#ifdef __APPLE__
    #include <mach/mach.h>
    #include <mach/thread_policy.h>
    #include <pthread.h>
    #include <sys/sysctl.h>
    #include <sys/types.h>
#elif defined(__linux__)
    #include <fstream>
    #include <pthread.h>
    #include <sched.h>
    #include <sys/sysinfo.h>
    #include <unistd.h>
#elif defined(_WIN32)
    #include <intrin.h>
    #include <windows.h>
#endif

using namespace stats;
using namespace stats::detail;
using namespace stats::arch::parallel;

namespace stats {

namespace {

/// Set for the life of a pool worker thread (ThreadPool::onWorkerThread).
thread_local bool t_poolWorker = false;

/// Names the calling thread libstats-w<index> for debuggers, profilers and traces. Linux allows
/// 15 characters, so the name is cut there (index 99999 still fits); a failure only leaves the
/// thread unnamed.
void nameThisThread(std::size_t index) {
    char name[32];  // room for any size_t, so GCC's -Wformat-truncation has nothing to flag
    std::snprintf(name, sizeof(name), "libstats-w%zu", index);
    name[15] = '\0';
#if defined(_WIN32)
    wchar_t wide[16];
    std::size_t i = 0;
    for (; name[i] != '\0' && i + 1 < sizeof(wide) / sizeof(wide[0]); ++i) {
        wide[i] = static_cast<wchar_t>(name[i]);
    }
    wide[i] = L'\0';
    SetThreadDescription(GetCurrentThread(), wide);
#elif defined(__APPLE__)
    pthread_setname_np(name);
#elif defined(__linux__)
    pthread_setname_np(pthread_self(), name);
#endif
}
}  // namespace

//========== ThreadPool Implementation ==========

ThreadPool::ThreadPool(std::size_t numThreads) : stop_(false), activeTasks_(0) {
    if (numThreads == 0) {
        numThreads = getOptimalThreadCount();
    }

    workers_.reserve(numThreads);
    for (std::size_t i = 0; i < numThreads; ++i) {
        workers_.emplace_back([this, i] {
            nameThisThread(i);
            workerLoop();
        });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::unique_lock<std::mutex> lock(queueMutex_);
        stop_ = true;
    }

    condition_.notify_all();

    for (std::thread& worker : workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

void ThreadPool::submitVoid(Task task) {
    {
        std::unique_lock<std::mutex> lock(queueMutex_);

        if (stop_) {
            throw std::runtime_error("Cannot submit task to stopped ThreadPool");
        }

        tasks_.emplace_back(std::move(task));
        submitLocks_.fetch_add(1, std::memory_order_relaxed);
        submittedTasks_.fetch_add(1, std::memory_order_relaxed);
    }

    condition_.notify_one();
}

void ThreadPool::submitBatch(std::size_t n, const Task& task) {
    if (n == 0) {
        return;
    }
    {
        std::unique_lock<std::mutex> lock(queueMutex_);

        if (stop_) {
            throw std::runtime_error("Cannot submit task to stopped ThreadPool");
        }

        // All or nothing: the lock is held throughout, so no worker has seen a copy;
        // if a push throws, take back the ones already queued (pop_back does not
        // throw). Without this a ParallelUtils batch whose caller unwound would leave
        // helpers that call its kernel through a dead context.
        std::size_t queued = 0;
        try {
            for (; queued < n; ++queued) {
                tasks_.push_back(task);
            }
        } catch (...) {
            for (; queued > 0; --queued) {
                tasks_.pop_back();
            }
            throw;
        }
        submitLocks_.fetch_add(1, std::memory_order_relaxed);
        submittedTasks_.fetch_add(n, std::memory_order_relaxed);
    }

    // The wake (see the header): a notify_one per copy up to the cut-off, so no more
    // workers wake than there are copies; above it one notify_all, whose cost to the
    // caller does not grow with n. Workers beyond n that wake find the queue empty and
    // wait again.
    if (n <= wakeEachMax_.load(std::memory_order_relaxed) || n == 1) {
        for (std::size_t i = 0; i < n; ++i) {
            condition_.notify_one();
        }
    } else {
        condition_.notify_all();
    }
}

std::size_t ThreadPool::getPendingTasks() const {
    std::lock_guard<std::mutex> lock(queueMutex_);
    return tasks_.size();
}

void ThreadPool::waitForAll() {
    std::unique_lock<std::mutex> lock(queueMutex_);
    finished_.wait(lock, [this] { return tasks_.empty() && activeTasks_.load() == 0; });
}

bool ThreadPool::onWorkerThread() noexcept {
    return t_poolWorker;
}

void ThreadPool::workerLoop() {
    t_poolWorker = true;
    while (true) {
        Task task;

        {
            std::unique_lock<std::mutex> lock(queueMutex_);
            condition_.wait(lock, [this] { return stop_ || !tasks_.empty(); });

            if (stop_ && tasks_.empty()) {
                return;
            }

            task = std::move(tasks_.front());
            tasks_.pop_front();
            activeTasks_++;
        }

        try {
            task();
        } catch (const std::exception& e) {
            std::cerr << "Exception in thread pool task: " << e.what() << std::endl;
        } catch (...) {
            std::cerr << "Unknown exception in thread pool task" << std::endl;
        }

        {
            std::unique_lock<std::mutex> lock(queueMutex_);
            activeTasks_--;
            if (tasks_.empty() && activeTasks_.load() == 0) {
                finished_.notify_all();
            }
        }
    }
}

namespace {

/// LIBSTATS_THREAD_COUNT as a thread count, 0 when unset or not a count in [1, 1024].
/// _dupenv_s on Windows: its CRT deprecates std::getenv, and the build is warning-free.
std::size_t threadCountFromEnvironment() noexcept {
    constexpr std::size_t kMaxThreads = 1024;
#ifdef _WIN32
    char* buffer = nullptr;
    std::size_t length = 0;
    if (_dupenv_s(&buffer, &length, "LIBSTATS_THREAD_COUNT") != 0 || buffer == nullptr) {
        std::free(buffer);
        return 0;
    }
    const char* const text = buffer;
#else
    const char* const text = std::getenv("LIBSTATS_THREAD_COUNT");
    if (text == nullptr)
        return 0;
#endif
    std::size_t value = 0;
    bool valid = *text != '\0';
    for (const char* c = text; valid && *c != '\0'; ++c) {
        valid = *c >= '0' && *c <= '9';
        if (valid) {
            value = value * 10 + static_cast<std::size_t>(*c - '0');
            valid = value <= kMaxThreads;
        }
    }
#ifdef _WIN32
    std::free(buffer);
#endif
    return valid && value >= 1 ? value : 0;
}

/// The logical CPUs in the process's affinity mask, or 0 where it cannot be read.
std::size_t processCpuCount() noexcept {
#if defined(_WIN32)
    if (GetActiveProcessorGroupCount() != 1) {
        return 0;
    }
    DWORD_PTR processMask = 0;
    DWORD_PTR systemMask = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &processMask, &systemMask)) {
        return 0;
    }
    std::size_t n = 0;
    for (; processMask != 0; processMask &= processMask - 1) {
        ++n;
    }
    return n;
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) {
        return 0;
    }
    return static_cast<std::size_t>(CPU_COUNT(&set));
#else
    return 0;  // macOS has no hard affinity
#endif
}

std::size_t computeOptimalThreadCount() noexcept {
    // Measurement override (v3.0.0 pool work): the fleet compares physical against logical
    // core counts with it. Read once, here; the global pool and every slice count follow.
    if (const std::size_t forced = threadCountFromEnvironment(); forced != 0) {
        return forced;
    }

    // One thread per logical CPU (the pool design's E1, 2026-12-01): with pieces claimed from
    // one job, the hyperthread siblings add throughput on every measured machine. Until v3.0.0
    // this was the physical core count where the CPU has simultaneous multithreading.
    std::size_t threadCount = std::thread::hardware_concurrency();
    // Never more threads than CPUs this process may run on (start /affinity, taskset, a cpuset):
    // hardware_concurrency() counts the machine on Windows and with libc++, and an oversubscribed
    // pool makes every helper wake and join contend (docs/SIMD_THREADING_AUDIT.md S13). Windows
    // with more than one processor group, and CPU quotas without a mask, are not covered.
    if (const std::size_t allowed = processCpuCount(); allowed != 0 && allowed < threadCount) {
        threadCount = allowed;
    }
    return threadCount == detail::ZERO_INT ? std::size_t{detail::FOUR_INT} : threadCount;
}

}  // namespace

std::size_t ThreadPool::getOptimalThreadCount() noexcept {
    // Computed once. ParallelUtils sizes every parallel loop with this, and glibc's
    // std::thread::hardware_concurrency() reads a file under /sys on each call: about 10 us per
    // batch on the Ivy Bridge machine, a quarter of a 4096-element parallel batch. The global
    // pool is sized from the same value at its creation, so a later change in the CPUs available
    // to the process was never followed by the pool either.
    static const std::size_t count = computeOptimalThreadCount();
    return count;
}

//========== ParallelUtils Implementation ==========

ThreadPool& ParallelUtils::getGlobalThreadPool() {
    static ThreadPool globalPool;
    return globalPool;
}

namespace {

using JobClock = std::chrono::steady_clock;

/// A guided claim is at least this many elements (unless it is the batch's tail).
constexpr std::size_t kMinPiece = 256;
/// A claim takes remaining / (kGuideDivisor x runners).
constexpr std::size_t kGuideDivisor = 2;
/// The bound on the caller's wait for its first helper. Measured first starts are 5-10 us, and
/// 15-59 us in the slow cases (dev's PLAN.md, "Decided: the late join as the base").
constexpr std::chrono::microseconds kJoinBound{50};

/// The E-cluster key: is the calling thread on an efficiency core of Apple silicon now? After a
/// sleeping gap macOS runs the whole process there, and a floor sized on the performance cores'
/// cost wakes too few helpers; a busy gap of the same length leaves the caller on a performance
/// core, so the time since the last call cannot tell the two apart. Always false elsewhere.
bool callerOnEfficiencyCore() noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    // hw.perflevel1 is the efficiency level; its CPUs are numbered first, [0, count).
    static const std::size_t efficiencyCpus = [] {
        int n = 0;
        std::size_t len = sizeof(n);
        if (sysctlbyname("hw.perflevel1.logicalcpu", &n, &len, nullptr, 0) != 0 || n < 0)
            return std::size_t{0};
        return static_cast<std::size_t>(n);
    }();
    std::size_t cpu = 0;
    return efficiencyCpus > 0 && pthread_cpu_number_np(&cpu) == 0 && cpu < efficiencyCpus;
#else
    return false;
#endif
}

/// One batch: pieces of [0, count) claimed from `next` by the caller and its helpers. Shared with
/// the helpers' pool tasks, so one that wakes after the call has returned finds the job alive,
/// claims nothing and leaves; by then it touches only `next`, never the kernel or its context.
struct SliceJob {
    using Kernel = void (*)(void*, std::size_t, std::size_t);

    Kernel kernel;
    void* context;
    std::size_t count;
    std::size_t slice;
    std::size_t runners;  // the caller and the helpers woken

    std::atomic<std::size_t> next{0};   // the first unclaimed element
    std::atomic<std::size_t> done{0};   // elements whose piece has ended
    std::atomic<bool> helperIn{false};  // a helper has entered the job
    std::mutex mutex;
    std::condition_variable finished;  // done == count
    std::exception_ptr error;          // of the lowest-starting piece that threw (mutex)
    std::size_t errorAt = 0;           // that piece's start (mutex)

    SliceJob(Kernel k, void* ctx, std::size_t n, std::size_t s, std::size_t r) noexcept
        : kernel(k), context(ctx), count(n), slice(s), runners(r) {}

    /// Claim the piece [begin, end); false once every element is claimed.
    bool claim(std::size_t& begin, std::size_t& end) noexcept {
        std::size_t cur = next.load(std::memory_order_relaxed);
        for (;;) {
            if (cur >= count)
                return false;
            const std::size_t remaining = count - cur;
            std::size_t take = std::max(kMinPiece, remaining / (kGuideDivisor * runners)) /
                               detail::kSliceRangeAlign * detail::kSliceRangeAlign;
            if (remaining - std::min(take, remaining) < detail::kSliceRangeAlign)
                take = remaining;
            if (next.compare_exchange_weak(cur, cur + take, std::memory_order_relaxed)) {
                begin = cur;
                end = cur + take;
                return true;
            }
        }
    }

    /// Claim and run pieces until none is left. A piece that throws records its exception if it
    /// starts below the one recorded, and skips its own remaining calls only.
    void work(bool helper) {
        if (helper)
            helperIn.store(true, std::memory_order_release);
        std::size_t begin = 0;
        std::size_t end = 0;
        while (claim(begin, end)) {
            try {
                detail::forEachSliceOfRange(
                    begin, end, slice,
                    [this](std::size_t start, std::size_t len) { kernel(context, start, len); });
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex);
                if (!error || begin < errorAt) {
                    error = std::current_exception();
                    errorAt = begin;
                }
            }
            const std::size_t length = end - begin;
            if (done.fetch_add(length, std::memory_order_acq_rel) + length == count) {
                std::lock_guard<std::mutex> lock(mutex);
                finished.notify_all();
            }
        }
    }

    /// The late join: yield until a helper has entered the job or kJoinBound has passed. A yield
    /// loop, not a timed condition-variable wait, which lasts a timer tick (15.6 ms) on Windows.
    void waitForFirstHelper() const {
        const auto deadline = JobClock::now() + kJoinBound;
        while (!helperIn.load(std::memory_order_acquire) && JobClock::now() < deadline)
            std::this_thread::yield();
    }

    /// Wait for every claimed piece, then rethrow the recorded exception, if any. A piece records
    /// its exception before it counts as done, so none can arrive after the wait.
    void waitForAllThenRethrow() {
        std::unique_lock<std::mutex> lock(mutex);
        finished.wait(lock, [this] { return done.load(std::memory_order_acquire) == count; });
        if (error)
            std::rethrow_exception(error);
    }
};

}  // namespace

namespace detail {
namespace {
std::atomic<bool>& dispatchByWorkFlag() noexcept {
    static std::atomic<bool> flag = [] {
#ifdef _WIN32
        char* buffer = nullptr;
        std::size_t length = 0;
        const bool table = _dupenv_s(&buffer, &length, "LIBSTATS_DISPATCH") == 0 &&
                           buffer != nullptr && std::string_view(buffer) == "table";
        std::free(buffer);
#else
        const char* const value = std::getenv("LIBSTATS_DISPATCH");
        const bool table = value != nullptr && std::string_view(value) == "table";
#endif
        return !table;
    }();
    return flag;
}
std::atomic<double> workFigureOverride{0.0};
}  // namespace
bool dispatchByWork() noexcept {
    return dispatchByWorkFlag().load(std::memory_order_relaxed);
}
void setDispatchByWork(bool on) noexcept {
    dispatchByWorkFlag().store(on, std::memory_order_relaxed);
}
double workFigureOverrideNs() noexcept {
    return workFigureOverride.load(std::memory_order_relaxed);
}
void setWorkFigureOverrideNs(double ns) noexcept {
    workFigureOverride.store(ns, std::memory_order_relaxed);
}
}  // namespace detail

void ParallelUtils::runSliceJob(std::size_t count, std::size_t slice, std::size_t elementsPerHelper,
                                SliceKernel kernel, void* context) {
    const std::size_t threads = ThreadPool::getOptimalThreadCount();
    // No more runners than pieces: a runner beyond that would wake to find nothing.
    const std::size_t pieces = std::max<std::size_t>(1, count / kMinPiece);
    const std::size_t allHelpers = std::min(threads, pieces) - 1;

    const bool onEfficiencyCore = callerOnEfficiencyCore();
    std::size_t helpers = allHelpers;
    if (elementsPerHelper != 0 && !onEfficiencyCore)
        helpers = std::min(allHelpers, count / elementsPerHelper);

    if (helpers == 0) {
        kernel(context, 0, count);  // the caller alone: one call, as VECTORIZED makes
        return;
    }

    auto job = std::make_shared<SliceJob>(kernel, context, count, slice, helpers + 1);
    getGlobalThreadPool().submitBatch(helpers, [job] { job->work(true); });

    // The late join, only on a full wake: with fewer helpers the floor has judged the batch
    // small, and the caller's own start is worth more than the workers' undisturbed one.
    const bool fullWake = helpers == threads - 1;
    if (fullWake && !onEfficiencyCore && !ThreadPool::onWorkerThread())
        job->waitForFirstHelper();

    job->work(false);
    job->waitForAllThenRethrow();
}

}  // namespace stats
