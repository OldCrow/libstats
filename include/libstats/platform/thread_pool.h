#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

// Platform headers needed for template implementations
#include "dispatch_switch.h"
#include "simd.h"
#include "slice_ranges.h"

// Level 1 infrastructure
#include "libstats/core/math_utils.h"

// Portable function-return-type deduction — canonical definition in internal/type_traits.h.
#include "internal/type_traits.h"

namespace stats {

/**
 * @brief The thread pool behind every PARALLEL batch
 *
 * A fixed set of worker threads, one queue under one mutex, and a condition
 * variable: idle workers sleep and use no CPU. The global pool
 * (ParallelUtils::getGlobalThreadPool()) has one worker per logical CPU unless
 * LIBSTATS_THREAD_COUNT says otherwise. Batches reach it through
 * ParallelUtils::parallelForSlices, which runs the work as one shared job:
 * the caller and the helpers it wakes claim guided pieces, so a slow or late
 * worker does not set the call's time. Workers are named libstats-wN.
 *
 * On Windows, a pool thread holds a reference on the module of its thread
 * procedure, so once a pool has started its DLL stays loaded until the
 * process exits.
 *
 * @example Basic usage:
 * @code
 * ThreadPool pool;
 *
 * // Submit a statistical computation task
 * auto future = pool.submit([]() {
 *     std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0};
 *     return std::accumulate(data.begin(), data.end(), 0.0) / data.size();
 * });
 *
 * double mean = future.get();
 * @endcode
 *
 * @example SIMD-aware parallel processing:
 * @code
 * std::vector<double> input(10000);
 * std::vector<double> output(10000);
 *
 * // Parallel transform with SIMD optimization
 * ParallelUtils::parallelTransform(input.data(), output.data(), input.size(),
 *     [](const double* in, double* out, std::size_t size) {
 *         // This function will be called with SIMD-aligned chunks
 *         simd::VectorOps::vector_log(in, out, size);
 *     });
 * @endcode
 */
class ThreadPool {
   public:
    /// Task function type
    using Task = std::function<void()>;

    /// Constructor with specified number of threads
    /// @param numThreads Number of worker threads (0 = auto-detect)
    explicit ThreadPool(std::size_t numThreads = 0);

    /// Destructor - waits for all tasks to complete
    ~ThreadPool();

    /// Submit a task for execution
    /// @param task Task to execute
    /// @return Future that will contain the result
    template <typename F, typename... Args>
    auto submit(F&& task, Args&&... args) -> std::future<result_of_t<F, Args...>> {
        using ReturnType = result_of_t<F, Args...>;

        auto taskPtr = std::make_shared<std::packaged_task<ReturnType()>>(
            std::bind(std::forward<F>(task), std::forward<Args>(args)...));

        std::future<ReturnType> result = taskPtr->get_future();

        {
            std::unique_lock<std::mutex> lock(queueMutex_);

            // Don't allow enqueueing after stopping the pool
            if (stop_) {
                throw std::runtime_error("Cannot submit task to stopped ThreadPool");
            }

            tasks_.emplace_back([taskPtr]() { (*taskPtr)(); });
            submitLocks_.fetch_add(1, std::memory_order_relaxed);
            submittedTasks_.fetch_add(1, std::memory_order_relaxed);
        }

        condition_.notify_one();
        return result;
    }

    /// Submit a task without return value
    /// @param task Task to execute
    void submitVoid(Task task);

    /// Submit `n` copies of one task in one operation: one queue lock for all of
    /// them (step 5, E2 stage 1, dev's PLAN.md), where `n` submitVoid calls take a
    /// lock, a push and a notify each. The wake depends on `n`: up to
    /// getBatchWakeEachMax() copies get one notify_one each, after the lock, so only
    /// as many workers wake as there are copies; a larger batch gets one notify_all.
    /// One notify_all wakes every idle worker and holds the caller longest when only
    /// a few are needed; a notify_one per copy costs the caller about 2 us each
    /// (dev's PLAN.md, "Traced on Z" under the E4 runbook).
    ///
    /// All or nothing: after the pool has stopped it throws std::runtime_error and
    /// queues none; if queueing a copy throws (std::bad_alloc), the copies already
    /// queued are removed before the exception leaves, so none runs. `n == 0` does
    /// nothing. The copies run in FIFO order relative to other submissions, as
    /// submitVoid's do, and contiguously: no task another thread submits lands
    /// between them in the queue. A copy that throws is reported as any task is and
    /// does not stop the others.
    void submitBatch(std::size_t n, const Task& task);

    /// The default of getBatchWakeEachMax(): see submitBatch. Set by the
    /// helper-count sweep on Z (2026-12-10, dev's PLAN.md, E4): up to 4 copies a
    /// notify_one each is no worse than notify_all after any gap; at 5 it is mixed,
    /// and from 6 it loses with no gap.
    static constexpr std::size_t kDefaultBatchWakeEachMax = 4;

    /// The largest batch submitBatch wakes with one notify_one per copy; a larger
    /// one gets one notify_all. For benchmarks that compare the two wakes
    /// (tools/bench/sched_probe's SCHED_WAKE_EACH_MAX); 0 gives every batch of two
    /// or more one notify_all, as before the E4 change.
    void setBatchWakeEachMax(std::size_t n) noexcept {
        wakeEachMax_.store(n, std::memory_order_relaxed);
    }
    std::size_t getBatchWakeEachMax() const noexcept {
        return wakeEachMax_.load(std::memory_order_relaxed);
    }

    /// Queue-lock acquisitions made by submit, submitVoid and submitBatch since the
    /// pool was built (one per call). A statistic for tests: it shows a batch costs
    /// one lock where a loop of submitVoid costs one per task.
    std::size_t getSubmitLockCount() const noexcept {
        return submitLocks_.load(std::memory_order_relaxed);
    }

    /// Tasks queued by submit, submitVoid and submitBatch since the pool was built
    /// (submitBatch counts n). A statistic for tests and probes: the difference
    /// across a ParallelUtils::parallelForSlices call on a pool no one else is
    /// using is the helpers that call woke.
    std::size_t getSubmittedTaskCount() const noexcept {
        return submittedTasks_.load(std::memory_order_relaxed);
    }

    /// Get number of worker threads
    /// @return Number of threads in the pool
    std::size_t getNumThreads() const noexcept { return workers_.size(); }

    /// Get number of pending tasks
    /// @return Number of tasks waiting to be executed
    std::size_t getPendingTasks() const;

    /// Wait for all current tasks to complete
    void waitForAll();

    /// True on a worker thread of any ThreadPool. A batch called from one joins
    /// its job at once and never waits for a helper (ParallelUtils::parallelForSlices).
    static bool onWorkerThread() noexcept;

    /// Get optimal number of threads for this system
    /// @return Recommended thread count: one per logical CPU
    ///         (hardware_concurrency(); 4 where that reads 0). Since v3.0.0;
    ///         before, physical cores where the CPU has simultaneous
    ///         multithreading.
    ///
    /// Computed once per process. The environment variable
    /// LIBSTATS_THREAD_COUNT (an integer from 1 to 1024), read at that first
    /// call, replaces the value; anything else is ignored. It exists for the
    /// v3.0.0 thread-count measurements and sizes the global pool and
    /// ParallelUtils' task counts. It is not a tuning interface and may go.
    static std::size_t getOptimalThreadCount() noexcept;

   private:
    /// Worker threads
    std::vector<std::thread> workers_;

    /// Task queue: FIFO, a deque so that submitBatch can take back its own copies
    std::deque<Task> tasks_;

    /// Synchronization primitives
    mutable std::mutex queueMutex_;
    std::condition_variable condition_;
    std::condition_variable finished_;

    /// Stop flag and active task counter with C++20 atomic enhancements
    std::atomic<bool> stop_;
    std::atomic<std::size_t> activeTasks_;

    /// Queue-lock acquisitions by the submit functions (getSubmitLockCount)
    std::atomic<std::size_t> submitLocks_{0};

    /// Tasks queued by the submit functions (getSubmittedTaskCount)
    std::atomic<std::size_t> submittedTasks_{0};

    /// submitBatch's wake cut-off (getBatchWakeEachMax)
    std::atomic<std::size_t> wakeEachMax_{kDefaultBatchWakeEachMax};

    /// Worker thread function
    void workerLoop();
};

/**
 * @brief Parallel execution utilities optimized for statistical algorithms
 *
 * This class provides high-level parallel execution patterns specifically
 * designed for statistical computing workloads. It integrates with all
 * levels of the libstats infrastructure:
 *
 * **Performance Features:**
 * - Automatic work distribution based on CPU characteristics
 * - SIMD-aware chunking for optimal vectorization
 * - Cache-conscious grain size calculation
 * - Runtime CPU feature detection for optimization
 *
 * **Safety Features:**
 * - Numerical stability checks using detail::* functions
 * - Bounds checking for array operations
 * - Finite value validation for statistical computations
 *
 * **Integration Features:**
 * - Uses arch::* for optimal thresholds
 * - Leverages simd::* for vectorization opportunities
 * - Employs error_handling.h for robust error management
 * - Integrates with cpu_detection.h for runtime optimization
 *
 * @example Parallel statistical computation:
 * @code
 * std::vector<double> data(100000);
 * // ... fill data ...
 *
 * // Parallel mean calculation
 * double sum = ParallelUtils::parallelReduce(0, data.size(), 0.0,
 *     [&](std::size_t i) { return data[i]; },
 *     [](double a, double b) { return a + b; });
 * double mean = sum / data.size();
 * @endcode
 *
 * @example SIMD-aware parallel transform:
 * @code
 * std::vector<double> input(50000);
 * std::vector<double> output(50000);
 *
 * ParallelUtils::parallelTransform(input.data(), output.data(), input.size(),
 *     [](const double* in, double* out, std::size_t size) {
 *         // Automatically uses SIMD when beneficial
 *         for (std::size_t i = 0; i < size; ++i) {
 *             out[i] = detail::safe_log(in[i]);
 *         }
 *     });
 * @endcode
 */
class ParallelUtils {
   public:
    /// Parallel for loop execution with Level 0-2 integration
    /// @param start Start index (inclusive)
    /// @param end End index (exclusive)
    /// @param task Function to execute for each index
    /// @param grainSize Minimum work per thread (0 = auto-detect)
    ///
    /// @par Exception contract (#118)
    /// If @p task throws, the exception is propagated to the caller. Every
    /// chunk is waited on first, so no chunk is still executing when the
    /// exception leaves this function — the chunk lambdas capture @p task by
    /// reference, and unwinding the caller's frame while they still run is a
    /// use-after-free. When several chunks throw, the first in chunk-submission
    /// order (i.e. ascending index) is rethrown and the rest are discarded.
    /// Below the parallel threshold the loop runs inline and the exception
    /// propagates directly; the contract is the same on both branches.
    template <typename Func>
    static void parallelFor(std::size_t start, std::size_t end, Func&& task,
                            std::size_t grainSize = 0) {
        const std::size_t range = end - start;
        if (range == 0)
            return;

        // Use constants from Level 0 for optimal thresholds. NOTE: this gate
        // is denominated in RANGE ITEMS. Callers iterating pre-chunked slices
        // must not pass a slice COUNT here — that compares slices against an
        // element threshold and silently serializes (the v2.4.0 profiling
        // finding); they use parallelForSlices below instead.
        const std::size_t minParallelSize = arch::get_min_elements_for_parallel();
        if (range < minParallelSize) {
            // Execute sequentially for small ranges
            for (std::size_t i = start; i < end; ++i) {
                task(i);
            }
            return;
        }

        parallelForUngated(start, end, std::forward<Func>(task), grainSize);
    }

    /// Slice-parallel loop over `count` ELEMENTS: task(start, len) receives
    /// contiguous [start, start+len) slices of `slice` elements (the last up
    /// to 2·slice − 1; see below), so each parallel task runs a SIMD batch
    /// kernel on its slice instead of a per-index scalar body.
    ///
    /// The serial-fallback gate here is denominated in ELEMENTS (`count`),
    /// unlike parallelFor's range gate. The sliced batch paths of
    /// Beta/Gamma/LogNormal/FisherF/InverseGamma originally passed their
    /// slice count as a parallelFor range, which compared ~count/1024 slices
    /// against MIN_ELEMENTS_FOR_PARALLEL and silently serialized every batch
    /// below ~8.4M elements on AVX-512 (found by the v2.4.0 Zen 4 threshold
    /// profiling: forced-PARALLEL timings identical to VECTORIZED at every
    /// size). Below the gate the whole range is handed to task as ONE slice,
    /// preserving the single SIMD-pipeline call of the old serial branches.
    ///
    /// One job per batch (v3.0.0, the pool design's step 5). The caller and up
    /// to T − 1 pool workers (T = ThreadPool::getOptimalThreadCount()) claim
    /// pieces from one atomic index until none is left. A claim takes
    /// max(256, remaining / (2 × runners)) elements, rounded down to a block
    /// of detail::kSliceRangeAlign (64), a remainder below one block folded
    /// in; so pieces shrink as the batch runs out and a slow or late thread
    /// holds one piece, not a fixed share. Each piece is handed to `task` in
    /// calls of `slice`, its remainder folded into the last (#191): a call
    /// starts on a block, is below 2·slice long, is never below 64 elements,
    /// and the only sub-vector tail is the one ending at `count`, as in a
    /// single VECTORIZED call.
    ///
    /// `elementsPerHelper` is the work floor: the elements that pay for waking
    /// one helper (detail::elementsPerHelper in dispatch_thresholds.h, the
    /// operating system's wake floor over the row's cost per element). The
    /// call wakes min(T − 1, count / elementsPerHelper) helpers in one
    /// ThreadPool::submitBatch; with none, the caller makes one call,
    /// task(0, count). 0 means no floor: every helper.
    ///
    /// The caller always takes part. When the call wakes all T − 1 helpers it
    /// first yields until one of them enters the job, for at most 50 µs (a
    /// caller that keeps its CPU delays the workers it has just woken);
    /// otherwise it starts at once. It also starts at once on a pool worker
    /// thread, so a nested batch never waits for helpers that may not come,
    /// and on an efficiency core of Apple silicon, where it wakes every
    /// helper whatever the floor.
    ///
    /// Exception contract (#118): every claimed piece is waited for, then the
    /// exception of the lowest-starting piece that threw is rethrown, which is
    /// the one thrown for the lowest element that throws, whatever the piece
    /// boundaries. A piece that throws skips its own remaining calls; every
    /// other piece still runs. Below the gate the exception propagates
    /// directly.
    template <typename Func>
    static void parallelForSlices(std::size_t count, std::size_t slice,
                                  std::size_t elementsPerHelper, Func&& task) {
        if (count == 0)
            return;
        if (slice == 0)
            slice = 1;
        // By work, a batch with a priced row has no fixed element gate: the work floor decides.
        const bool gated = elementsPerHelper == 0 || !detail::dispatchByWork();
        if (gated && count < arch::get_min_elements_for_parallel()) {
            task(std::size_t{0}, count);
            return;
        }
        using Kernel = std::remove_reference_t<Func>;
        runSliceJob(
            count, slice, elementsPerHelper,
            [](void* context, std::size_t start, std::size_t len) {
                (*static_cast<Kernel*>(context))(start, len);
            },
            const_cast<void*>(static_cast<const void*>(std::addressof(task))));
    }

    /// The same without a work floor: every helper is woken.
    template <typename Func>
    static void parallelForSlices(std::size_t count, std::size_t slice, Func&& task) {
        parallelForSlices(count, slice, std::size_t{0}, std::forward<Func>(task));
    }

   private:
    /// parallelForSlices' kernel with its type erased: kernel(context, start, len).
    using SliceKernel = void (*)(void* context, std::size_t start, std::size_t len);

    /// The job behind parallelForSlices (thread_pool.cpp): wakes the helpers,
    /// joins, waits for every claimed piece and rethrows per #118.
    static void runSliceJob(std::size_t count, std::size_t slice, std::size_t elementsPerHelper,
                            SliceKernel kernel, void* context);

    /// The parallel body of parallelFor: grain sizing, submission, the
    /// wait-all-then-harvest exception contract (#118). The serial-fallback
    /// gate lives in the public wrapper.
    template <typename Func>
    static void parallelForUngated(std::size_t start, std::size_t end, Func&& task,
                                   std::size_t grainSize) {
        const std::size_t range = end - start;

        // Calculate optimal grain size using Level 0 constants
        const std::size_t actualGrainSize =
            (grainSize == 0) ? arch::get_default_grain_size() : grainSize;
        const std::size_t numThreads = ThreadPool::getOptimalThreadCount();
        const std::size_t optimalGrainSize = std::max(actualGrainSize, range / (numThreads * 4));

        // On a pool worker, run serially: blocking a worker on futures that only other workers
        // can run deadlocks once every worker waits that way (docs/SIMD_THREADING_AUDIT.md S3).
        if (ThreadPool::onWorkerThread()) {
            for (std::size_t j = start; j < end; ++j)
                task(j);
            return;
        }

        // Parallel execution with Level 0-2 infrastructure
        ThreadPool& pool = getGlobalThreadPool();
        std::vector<std::future<void>> futures;
        futures.reserve((range + optimalGrainSize - 1) / optimalGrainSize);

        for (std::size_t i = start; i < end; i += optimalGrainSize) {
            const std::size_t chunkEnd = std::min(i + optimalGrainSize, end);

            auto future = pool.submit([&task, i, chunkEnd]() {
                for (std::size_t j = i; j < chunkEnd; ++j) {
                    task(j);
                }
            });

            futures.push_back(std::move(future));
        }

        waitAllThenRethrowFirst(futures);
    }

    /// The wait-all-then-harvest exception contract shared by every primitive
    /// here (#118, #127). Waits for every chunk to finish before touching any
    /// result: harvesting with get() in a single loop would rethrow out of the
    /// caller's frame while the remaining chunks still hold their by-reference
    /// captures of the caller's callables and data. Once all chunks are done it
    /// is safe to unwind, so harvest in submission order and rethrow the first
    /// exception; the rest are discarded.
    static void harvestInto(std::future<void>& future, std::nullptr_t) { future.get(); }

    template <typename T>
    static void harvestInto(std::future<T>& future, std::vector<T>* results) {
        results->push_back(future.get());
    }

    template <typename T, typename Sink>
    static void waitAllThenHarvest(std::vector<std::future<T>>& futures, Sink sink) {
        for (auto& future : futures) {
            future.wait();
        }

        std::exception_ptr firstException;
        for (auto& future : futures) {
            try {
                harvestInto(future, sink);
            } catch (...) {
                if (!firstException) {
                    firstException = std::current_exception();
                }
            }
        }

        if (firstException) {
            std::rethrow_exception(firstException);
        }
    }

    static void waitAllThenRethrowFirst(std::vector<std::future<void>>& futures) {
        waitAllThenHarvest(futures, nullptr);
    }

    /// Value-returning form: the partial results in submission order. Reached
    /// only when no chunk threw, so the vector is always complete.
    template <typename T>
    static std::vector<T> waitAllThenCollect(std::vector<std::future<T>>& futures) {
        std::vector<T> results;
        results.reserve(futures.size());
        waitAllThenHarvest(futures, &results);
        return results;
    }

   public:
    /// Parallel reduction operation
    /// @param start Start index (inclusive)
    /// @param end End index (exclusive)
    /// @param init Initial value for reduction
    /// @param task Function to compute value for each index
    /// @param reduce Function to combine two values
    /// @param grainSize Minimum work per thread
    /// @return Reduced result
    ///
    /// @par Exception contract (#127)
    /// Identical to parallelFor (#118): if @p task or @p reduce throws inside a
    /// chunk, every chunk is waited on before the first exception in
    /// chunk-submission order is rethrown, and the combine step does not run.
    template <typename T, typename TaskFunc, typename ReduceFunc>
    static T parallelReduce(std::size_t start, std::size_t end, T init, TaskFunc&& task,
                            ReduceFunc&& reduce, std::size_t grainSize = 1) {
        const std::size_t range = end - start;
        if (range == 0)
            return init;

        const std::size_t numThreads = ThreadPool::getOptimalThreadCount();
        const std::size_t actualGrainSize = std::max(grainSize, range / (numThreads * 4));

        if (range <= actualGrainSize) {
            // Execute sequentially for small ranges
            T result = init;
            for (std::size_t i = start; i < end; ++i) {
                result = reduce(result, task(i));
            }
            return result;
        }

        // On a pool worker, the same chunks in order on this thread, so the result has the same
        // bits as the parallel path without blocking a worker on other workers (S3, as above).
        if (ThreadPool::onWorkerThread()) {
            T finalResult = init;
            for (std::size_t i = start; i < end; i += actualGrainSize) {
                const std::size_t chunkEnd = std::min(i + actualGrainSize, end);
                T localResult = init;
                for (std::size_t j = i; j < chunkEnd; ++j)
                    localResult = reduce(localResult, task(j));
                finalResult = reduce(finalResult, std::move(localResult));
            }
            return finalResult;
        }

        // Parallel execution
        ThreadPool& pool = getGlobalThreadPool();
        std::vector<std::future<T>> futures;

        for (std::size_t i = start; i < end; i += actualGrainSize) {
            const std::size_t chunkEnd = std::min(i + actualGrainSize, end);

            auto future = pool.submit([&task, &reduce, i, chunkEnd, init]() {
                T localResult = init;
                for (std::size_t j = i; j < chunkEnd; ++j) {
                    localResult = reduce(localResult, task(j));
                }
                return localResult;
            });

            futures.push_back(std::move(future));
        }

        // Combine partial results — only after every chunk has finished (#127)
        T finalResult = init;
        for (auto& partial : waitAllThenCollect(futures)) {
            finalResult = reduce(finalResult, std::move(partial));
        }

        return finalResult;
    }

    /// Get the global thread pool instance
    /// @return Reference to singleton thread pool
    static ThreadPool& getGlobalThreadPool();

    /// SIMD-aware parallel transform operation
    /// @param input Input data array
    /// @param output Output data array
    /// @param size Number of elements to process
    /// @param func Function to apply to each element/chunk
    /// @param grainSize Minimum work per thread (0 = auto-detect)
    template <typename T, typename Func>
    static void parallelTransform(const T* input, T* output, std::size_t size, Func&& func,
                                  std::size_t grainSize = 0) {
        // size is a std::size_t: it is always finite; casting to double to call
        // check_finite() was semantically wrong and lost precision above 2^53.
        // A simple empty-range guard is the correct check here.
        if (size == 0)
            return;

        const std::size_t minParallelSize = arch::get_min_elements_for_parallel();
        if (size < minParallelSize) {
            // Execute sequentially for small arrays
            func(input, output, size);
            return;
        }

        // Calculate SIMD-aware grain size
        const std::size_t simdWidth = arch::simd::double_vector_width();
        const std::size_t baseGrainSize =
            (grainSize == 0) ? arch::get_default_grain_size() : grainSize;

        // Align grain size to SIMD width for optimal performance
        const std::size_t alignedGrainSize =
            ((baseGrainSize + simdWidth - 1) / simdWidth) * simdWidth;

        // One call per chunk. A parallelFor over element indices called func on a whole chunk
        // from every index, so each element was computed up to a grain's worth of times, by
        // tasks writing overlapping output ranges concurrently.
        parallelForSlices(size, alignedGrainSize, [&](std::size_t start, std::size_t len) {
            func(input + start, output + start, len);
        });
    }

    /// SIMD-aware parallel sum operation (foundation for statistical operations)
    /// @param data Input data span
    /// @param grainSize Minimum work per thread (0 = auto-detect)
    /// @return Sum of all elements
    template <typename T>
    static T parallelSum(std::span<const T> data, std::size_t grainSize = 0) {
        if (data.empty()) {
            return T{0};
        }

        const std::size_t size = data.size();
        const std::size_t minParallelSize = arch::get_min_elements_for_distribution_parallel();

        if (size < minParallelSize) {
            // Sequential sum for small arrays
            T sum = T{0};
            for (const auto& value : data) {
                sum += value;
            }
            return sum;
        }

        // Use parallel reduce for large arrays
        return parallelReduce(
            0, size, T{0}, [&data](std::size_t i) { return data[i]; },
            [](T a, T b) { return a + b; }, grainSize);
    }

    /// SIMD-aware parallel mean calculation
    /// @param data Input data span
    /// @param grainSize Minimum work per thread (0 = auto-detect)
    /// @return Mean of all elements
    template <typename T>
    static double parallelMean(std::span<const T> data, std::size_t grainSize = 0) {
        if (data.empty()) {
            return 0.0;
        }

        const T sum = parallelSum(data, grainSize);
        return static_cast<double>(sum) / static_cast<double>(data.size());
    }

    /// SIMD-aware parallel variance calculation
    /// @param data Input data span
    /// @param mean Pre-calculated mean (optional, will calculate if not provided)
    /// @param grainSize Minimum work per thread (0 = auto-detect)
    /// @return Variance of all elements
    template <typename T>
    static double parallelVariance(std::span<const T> data,
                                   std::optional<double> mean = std::nullopt,
                                   std::size_t grainSize = 0) {
        if (data.empty()) {
            return 0.0;
        }

        const double actualMean = mean.value_or(parallelMean(data, grainSize));

        const std::size_t size = data.size();
        const std::size_t minParallelSize = arch::get_min_elements_for_distribution_parallel();

        if (size < minParallelSize) {
            // Sequential variance for small arrays
            double sumSquaredDiffs = 0.0;
            for (const auto& value : data) {
                const double diff = static_cast<double>(value) - actualMean;
                sumSquaredDiffs += diff * diff;
            }
            return sumSquaredDiffs / static_cast<double>(size);
        }

        // Parallel variance calculation
        const double sumSquaredDiffs = parallelReduce(
            0, size, 0.0,
            [&data, actualMean](std::size_t i) {
                const double diff = static_cast<double>(data[i]) - actualMean;
                return diff * diff;
            },
            [](double a, double b) { return a + b; }, grainSize);

        return sumSquaredDiffs / static_cast<double>(size);
    }

    /// SIMD-aware parallel statistical operation with proper aggregation
    /// @param data Input data span
    /// @param operation Statistical operation to perform on chunks
    /// @param combiner Function to combine partial results
    /// @param grainSize Minimum work per thread (0 = auto-detect)
    /// @return Result of the statistical operation
    ///
    /// @par Exception contract (#127)
    /// Identical to parallelFor (#118): every chunk is waited on before the
    /// first exception in chunk-submission order is rethrown, and the
    /// combiner does not run.
    template <typename T, typename Op, typename Combiner>
    static auto parallelStatOperation(std::span<const T> data, Op&& operation, Combiner&& combiner,
                                      std::size_t grainSize = 0) -> decltype(operation(data)) {
        if (data.empty()) {
            return operation(data.subspan(0, 0));  // Handle empty case
        }

        const std::size_t size = data.size();
        const std::size_t minParallelSize = arch::get_min_elements_for_distribution_parallel();

        if (size < minParallelSize) {
            return operation(data);
        }

        // Use SIMD-aware chunking
        const std::size_t simdWidth = arch::simd::double_vector_width();
        const std::size_t baseGrainSize =
            (grainSize == 0) ? arch::get_default_grain_size() : grainSize;
        const std::size_t alignedGrainSize =
            ((baseGrainSize + simdWidth - 1) / simdWidth) * simdWidth;

        // On a pool worker, the same chunks in order on this thread (S3, as in parallelReduce).
        if (ThreadPool::onWorkerThread()) {
            auto result = operation(data.subspan(0, std::min(alignedGrainSize, size)));
            for (std::size_t i = alignedGrainSize; i < size; i += alignedGrainSize) {
                const std::size_t chunkEnd = std::min(i + alignedGrainSize, size);
                result = combiner(result, operation(data.subspan(i, chunkEnd - i)));
            }
            return result;
        }

        // Parallel execution with proper reduction
        ThreadPool& pool = getGlobalThreadPool();
        std::vector<std::future<decltype(operation(data))>> futures;

        for (std::size_t i = 0; i < size; i += alignedGrainSize) {
            const std::size_t chunkEnd = std::min(i + alignedGrainSize, size);
            auto chunk = data.subspan(i, chunkEnd - i);

            auto future = pool.submit([&operation, chunk]() { return operation(chunk); });

            futures.push_back(std::move(future));
        }

        // Collect all partial results — only after every chunk has finished (#127)
        auto partialResults = waitAllThenCollect(futures);

        // Combine results using provided combiner
        auto result = partialResults[0];
        for (std::size_t i = 1; i < partialResults.size(); ++i) {
            result = combiner(result, partialResults[i]);
        }

        return result;
    }
};

}  // namespace stats
