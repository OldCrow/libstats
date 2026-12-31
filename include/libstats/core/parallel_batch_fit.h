#pragma once

/**
 * @file core/parallel_batch_fit.h
 * @brief Generic parallel batch-fitting helper for all distributions.
 *
 * detail::batchFitParallel<DistT>(datasets, results) handles all thread-pool
 * submission, per-chunk error recording, serial fallback, and serial error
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

#include <atomic>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace stats {
namespace detail {

/**
 * @brief Fit multiple independent datasets to the same distribution type in parallel.
 *
 * For @p num_datasets >= dispatch_table::BATCH_FIT_MIN: submits chunks to the
 * global ThreadPool with full error recording and a serial fallback on pool
 * failure. For smaller counts: runs serially with per-dataset error wrapping.
 *
 * @tparam DistT  Distribution type satisfying concepts::FittableDistribution.
 * @param datasets Input: one dataset per distribution fit.
 * @param results  In/out: resized to datasets.size() if needed; each element
 *                 receives the parameters fitted to the corresponding dataset.
 *
 * @note If the pool cannot be acquired or a submission fails, the calling
 *       thread fits the datasets that no queued task has, after those tasks
 *       finish. Each dataset is fitted once (#181). A fit that throws inside a
 *       task is reported once every task has finished.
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

        std::atomic<bool> has_error{false};
        std::mutex error_mutex;
        std::string error_message;

        // The tasks refer to the variables above and to `results`, so every one that was queued is
        // waited for before anything below runs or this call returns.
        std::vector<std::future<void>> futures;
        std::size_t num_queued = 0;  // datasets [0, num_queued) belong to a task
        std::string submit_error;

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

                futures.push_back(pool_ptr->submit([&datasets, &results, chunk_start, chunk_end,
                                                    &has_error, &error_mutex, &error_message]() {
                    try {
                        for (std::size_t j = chunk_start; j < chunk_end; ++j) {
                            results[j].fit(datasets[j]);
                        }
                    } catch (const std::exception& e) {
                        std::lock_guard<std::mutex> lk(error_mutex);
                        if (!has_error.load()) {
                            error_message = "Parallel batch fit error in chunk [" +
                                            std::to_string(chunk_start) + ", " +
                                            std::to_string(chunk_end) + "): " + e.what();
                            has_error.store(true, std::memory_order_release);
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(error_mutex);
                        if (!has_error.load()) {
                            error_message = "Unknown error in parallel batch fit chunk [" +
                                            std::to_string(chunk_start) + ", " +
                                            std::to_string(chunk_end) + ")";
                            has_error.store(true, std::memory_order_release);
                        }
                    }
                }));
                num_queued = chunk_end;
            }
        } catch (const std::exception& e) {
            submit_error = e.what();
        } catch (...) {
            submit_error = "unknown error";
        }

        for (auto& future : futures) {
            future.wait();
        }
        if (has_error.load()) {
            throw std::runtime_error("Parallel batch fitting failed: " + error_message);
        }

        // The pool or a submission failed: fit here the datasets that no task has.
        for (std::size_t i = num_queued; i < num_datasets; ++i) {
            try {
                results[i].fit(datasets[i]);
            } catch (const std::exception& fit_error) {
                throw std::runtime_error("Serial fallback failed for dataset " + std::to_string(i) +
                                         ": " + fit_error.what() + " (pool error: " + submit_error +
                                         ")");
            }
        }
    } else {
        // Below parallel threshold: run serially with per-dataset error wrapping.
        for (std::size_t i = 0; i < num_datasets; ++i) {
            try {
                results[i].fit(datasets[i]);
            } catch (const std::exception& e) {
                throw std::runtime_error("Serial batch fit failed for dataset " +
                                         std::to_string(i) + ": " + e.what());
            }
        }
    }
}

}  // namespace detail
}  // namespace stats
