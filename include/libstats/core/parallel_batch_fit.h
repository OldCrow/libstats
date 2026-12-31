#pragma once

/**
 * @file core/parallel_batch_fit.h
 * @brief Generic parallel batch-fitting helper for all distributions.
 *
 * detail::batchFitParallel<DistT>(datasets, results) handles all thread-pool
 * submission, failure recording, serial fallback, and error
 * wrapping. Every distribution's static parallelBatchFit delegates here,
 * keeping only the type-specific results parameter at the call site.
 *
 * This replaces the duplicate implementations previously found in Gaussian,
 * Exponential, Uniform, Discrete, Poisson, and Gamma, and provides the
 * standard implementation for Chi-squared, Student's t, and Beta.
 */

#include "libstats/core/dispatch_thresholds.h"
#include "libstats/core/distribution_concepts.h"
#include "libstats/platform/thread_pool.h"

#include <cstddef>
#include <exception>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace stats {
namespace detail {

/// The failed fits of one batch: how many, and what the one with the lowest index said.
class BatchFitFailures {
   public:
    /// Fits one dataset; records an exception instead of letting it out.
    template <typename DistT>
    void fit(DistT& result, const std::vector<double>& data, std::size_t index) {
        try {
            result.fit(data);
        } catch (const std::exception& e) {
            record(index, e.what());
        } catch (...) {
            record(index, "unknown error");
        }
    }

    /// Call it once no other thread can still record.
    void throwIfAny(std::size_t num_datasets) const {
        if (count_ > 0)
            throw std::runtime_error("Batch fit: " + std::to_string(count_) + " of " +
                                     std::to_string(num_datasets) +
                                     " datasets failed; the first is dataset " +
                                     std::to_string(first_) + ": " + message_);
    }

   private:
    void record(std::size_t index, const char* what) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (count_++ > 0 && index > first_)
            return;
        first_ = index;
        try {
            message_ = what;
        } catch (...) {  // no memory for the text: the count and the index still stand
            message_.clear();
        }
    }

    std::mutex mutex_;
    std::size_t count_ = 0;
    std::size_t first_ = 0;
    std::string message_;
};

/**
 * @brief Fit multiple independent datasets to the same distribution type in parallel.
 *
 * For @p num_datasets >= dispatch_table::BATCH_FIT_MIN: submits chunks to the
 * global ThreadPool, with a serial fallback on pool failure. For smaller
 * counts: runs serially.
 *
 * @tparam DistT  Distribution type satisfying concepts::FittableDistribution.
 * @param datasets Input: one dataset per distribution fit.
 * @param results  In/out: resized to datasets.size() if needed; each element
 *                 receives the parameters fitted to the corresponding dataset.
 *
 * @note If the pool cannot be acquired or a submission fails, the calling
 *       thread fits the datasets that no queued task has, after those tasks
 *       finish. Each dataset is fitted once (#181).
 *
 * @throws std::runtime_error after every dataset has been tried, if any fit
 *         threw. The message gives the number of failures and the index and
 *         reason of the first. The other results hold their fits; a failed one
 *         holds what it held before.
 */
template <concepts::FittableDistribution DistT>
void batchFitParallel(const std::vector<std::vector<double>>& datasets,
                      std::vector<DistT>& results) {
    if (datasets.empty()) {
        results.clear();
        return;
    }
    if (results.size() != datasets.size()) {
        results.resize(datasets.size());
    }

    const std::size_t num_datasets = datasets.size();

    // From a pool worker the serial branch runs: waiting there on futures only other workers can
    // run deadlocks once every worker waits (docs/SIMD_THREADING_AUDIT.md S3).
    if (num_datasets >= dispatch_table::BATCH_FIT_MIN && !ThreadPool::onWorkerThread()) {
        // One mutex per DistT instantiation — serialises pool-pointer acquisition
        // across concurrent callers without blocking unrelated distribution types.
        static std::mutex pool_access_mutex;

        BatchFitFailures failures;

        // The tasks refer to the variables above and to `results`, so every one that was queued is
        // waited for before anything below runs or this call returns.
        std::vector<std::future<void>> futures;
        std::size_t num_queued = 0;  // datasets [0, num_queued) belong to a task

        try {
            ThreadPool* pool_ptr = nullptr;
            {
                std::lock_guard<std::mutex> pool_lock(pool_access_mutex);
                pool_ptr = &ParallelUtils::getGlobalThreadPool();
            }

            const std::size_t grain_size = std::max(std::size_t{1}, num_datasets / 8);
            const std::size_t num_chunks = (num_datasets + grain_size - 1) / grain_size;

            futures.reserve(num_chunks);

            for (std::size_t i = 0; i < num_datasets; i += grain_size) {
                const std::size_t chunk_start = i;
                const std::size_t chunk_end = std::min(i + grain_size, num_datasets);

                futures.push_back(
                    pool_ptr->submit([&datasets, &results, &failures, chunk_start, chunk_end]() {
                        for (std::size_t j = chunk_start; j < chunk_end; ++j)
                            failures.fit(results[j], datasets[j], j);
                    }));
                num_queued = chunk_end;
            }
        } catch (...) {
            // The pool or a submission failed: the loop below fits what no task has.
        }

        for (auto& future : futures) {
            future.wait();
        }
        for (std::size_t i = num_queued; i < num_datasets; ++i)
            failures.fit(results[i], datasets[i], i);
        failures.throwIfAny(num_datasets);
    } else {
        BatchFitFailures failures;
        for (std::size_t i = 0; i < num_datasets; ++i)
            failures.fit(results[i], datasets[i], i);
        failures.throwIfAny(num_datasets);
    }
}

}  // namespace detail
}  // namespace stats
