#define LIBSTATS_ENABLE_GTEST_INTEGRATION
#ifdef _MSC_VER
    #pragma warning(push)
    #pragma warning(disable : 4996)  // Suppress MSVC static analysis VRC003 warnings for GTest
#endif

#include "include/tests.h"
#include "libstats/distributions/uniform.h"
#include "libstats/stats/analysis/analysis.h"

// Standard library includes
#include "include/enhanced_test_suite.h"

#include <algorithm>  // for std::sort, std::min, std::max
#include <chrono>
#include <cmath>  // for std::log, std::isfinite, std::abs
#include <cmath>
#include <gtest/gtest.h>
#include <iostream>  // for std::cout, std::endl
#include <numeric>
#include <random>  // for std::mt19937, std::uniform_real_distribution
#include <random>
#include <span>
#include <thread>
#include <utility>  // for std::move, std::pair
#include <vector>   // for std::vector
#include <vector>

using namespace std;
using namespace stats;
using namespace stats::tests;

namespace stats {

//==============================================================================
// TEST FIXTURE FOR UNIFORM ENHANCED METHODS
//==============================================================================

class UniformEnhancedTest : public ::testing::Test {
   protected:
    void SetUp() override {
        // Generate synthetic uniform data for testing
        std::mt19937 rng(42);
        std::uniform_real_distribution<double> uniform_gen(test_a_, test_b_);

        uniform_data_.clear();
        uniform_data_.reserve(100);
        for (int i = 0; i < 100; ++i) {
            uniform_data_.push_back(uniform_gen(rng));
        }

        // Generate obviously non-uniform data (normal)
        non_uniform_data_.clear();
        non_uniform_data_.reserve(100);
        std::normal_distribution<double> normal_gen(0.0, 1.0);
        for (int i = 0; i < 100; ++i) {
            non_uniform_data_.push_back(normal_gen(rng));
        }

        auto result = stats::UniformDistribution::create(test_a_, test_b_);
        if (result.isOk()) {
            test_distribution_ = std::move(result).unwrap();
        };
    }

    const double test_a_ = 2.0;
    const double test_b_ = 8.0;
    std::vector<double> uniform_data_;
    std::vector<double> non_uniform_data_;
    UniformDistribution test_distribution_;
};

//==============================================================================
// BASIC FUNCTIONALITY TESTS
//==============================================================================

TEST_F(UniformEnhancedTest, BasicEnhancedFunctionality) {
    // Test standard uniform distribution properties
    auto stdUniform = stats::UniformDistribution::create(0.0, 1.0).unwrap();

    EXPECT_DOUBLE_EQ(stdUniform.getLowerBound(), 0.0);
    EXPECT_DOUBLE_EQ(stdUniform.getUpperBound(), 1.0);
    EXPECT_DOUBLE_EQ(stdUniform.getMean(), 0.5);
    EXPECT_NEAR(stdUniform.getVariance(), 1.0 / 12.0, 1e-10);
    EXPECT_DOUBLE_EQ(stdUniform.getSkewness(), 0.0);
    EXPECT_DOUBLE_EQ(stdUniform.getKurtosis(), -1.2);

    // Test known PDF/CDF values
    double pdf_at_mid = stdUniform.getProbability(0.5);
    double cdf_at_mid = stdUniform.getCumulativeProbability(0.5);

    EXPECT_DOUBLE_EQ(pdf_at_mid, 1.0);  // PDF is constant at 1/(b-a) = 1
    EXPECT_DOUBLE_EQ(cdf_at_mid, 0.5);  // CDF at midpoint

    // Test custom distribution
    auto custom = stats::UniformDistribution::create(-2.0, 4.0).unwrap();
    EXPECT_DOUBLE_EQ(custom.getLowerBound(), -2.0);
    EXPECT_DOUBLE_EQ(custom.getUpperBound(), 4.0);
    EXPECT_DOUBLE_EQ(custom.getMean(), 1.0);
    EXPECT_NEAR(custom.getVariance(), 36.0 / 12.0, 1e-10);
}

//==============================================================================
// GOODNESS-OF-FIT TESTS
//==============================================================================

TEST_F(UniformEnhancedTest, GoodnessOfFitTests) {
    std::cout << "\n=== Goodness-of-Fit Tests ===\n";

    // Kolmogorov-Smirnov test with uniform data
    auto [ks_stat_uniform, ks_p_uniform, ks_reject_uniform] =
        stats::analysis::kolmogorovSmirnovTest(uniform_data_, test_distribution_, 0.05);

    EXPECT_GE(ks_stat_uniform, 0.0);
    EXPECT_LE(ks_stat_uniform, 1.0);
    EXPECT_GE(ks_p_uniform, 0.0);
    EXPECT_LE(ks_p_uniform, 1.0);
    EXPECT_TRUE(std::isfinite(ks_stat_uniform));
    EXPECT_TRUE(std::isfinite(ks_p_uniform));

    std::cout << "  KS test (uniform data): D=" << ks_stat_uniform << ", p=" << ks_p_uniform
              << ", reject=" << ks_reject_uniform << "\n";

    // Kolmogorov-Smirnov test with non-uniform data (should reject)
    auto [ks_stat_non_uniform, ks_p_non_uniform, ks_reject_non_uniform] =
        stats::analysis::kolmogorovSmirnovTest(non_uniform_data_, test_distribution_, 0.05);

    EXPECT_TRUE(ks_reject_non_uniform);  // Should reject uniform distribution for normal data
    EXPECT_LT(ks_p_non_uniform, ks_p_uniform);  // Non-uniform data should have lower p-value

    std::cout << "  KS test (non-uniform data): D=" << ks_stat_non_uniform
              << ", p=" << ks_p_non_uniform << ", reject=" << ks_reject_non_uniform << "\n";

    // Anderson-Darling test
    auto [ad_stat_uniform, ad_p_uniform, ad_reject_uniform] =
        stats::analysis::andersonDarlingTest(uniform_data_, test_distribution_, 0.05);
    auto [ad_stat_non_uniform, ad_p_non_uniform, ad_reject_non_uniform] =
        stats::analysis::andersonDarlingTest(non_uniform_data_, test_distribution_, 0.05);

    EXPECT_GE(ad_stat_uniform, 0.0);
    EXPECT_GE(ad_p_uniform, 0.0);
    EXPECT_LE(ad_p_uniform, 1.0);
    EXPECT_TRUE(ad_reject_non_uniform);  // Should reject uniform for non-uniform data

    std::cout << "  AD test (uniform data): A²=" << ad_stat_uniform << ", p=" << ad_p_uniform
              << ", reject=" << ad_reject_uniform << "\n";
    std::cout << "  AD test (non-uniform data): A²=" << ad_stat_non_uniform
              << ", p=" << ad_p_non_uniform << ", reject=" << ad_reject_non_uniform << "\n";
}

//==============================================================================
// INFORMATION CRITERIA TESTS
//==============================================================================

TEST_F(UniformEnhancedTest, InformationCriteriaTests) {
    std::cout << "\n=== Information Criteria Tests ===\n";

    // Fit distribution to data
    auto fitted_dist = stats::UniformDistribution::create().unwrap();
    fitted_dist.fit(uniform_data_);

    auto [aic, bic, aicc, log_likelihood] =
        stats::analysis::informationCriteria(uniform_data_, fitted_dist);

    // Basic validity checks
    EXPECT_LE(log_likelihood, 0.0);  // Log-likelihood should be negative
    EXPECT_GT(aic, 0.0);             // AIC is typically positive
    EXPECT_GT(bic, 0.0);             // BIC is typically positive
    EXPECT_GT(aicc, 0.0);            // AICc is typically positive
    EXPECT_GE(aicc, aic);            // AICc should be >= AIC (correction term is positive)

    // For moderate sample sizes, BIC typically penalizes more than AIC
    EXPECT_GT(bic, aic);

    // Check for finite values
    EXPECT_TRUE(std::isfinite(aic));
    EXPECT_TRUE(std::isfinite(bic));
    EXPECT_TRUE(std::isfinite(aicc));
    EXPECT_TRUE(std::isfinite(log_likelihood));

    std::cout << "  AIC: " << aic << ", BIC: " << bic << ", AICc: " << aicc << "\n";
    std::cout << "  Log-likelihood: " << log_likelihood << "\n";
}

//==============================================================================
// BOOTSTRAP METHODS TESTS
//==============================================================================

TEST_F(UniformEnhancedTest, BootstrapMethods) {
    std::cout << "\n=== Bootstrap Methods ===\n";

    // Bootstrap mean confidence interval
    auto [mean_lower, mean_upper] = stats::analysis::bootstrapMeanCI<stats::UniformDistribution>(
        uniform_data_, 0.95, 1000, 456);

    // Check that confidence interval is reasonable
    EXPECT_LT(mean_lower, mean_upper);

    // Check for finite values
    EXPECT_TRUE(std::isfinite(mean_lower));
    EXPECT_TRUE(std::isfinite(mean_upper));

    std::cout << "  Mean 95% CI: [" << mean_lower << ", " << mean_upper << "]\n";
    // K-fold cross-validation
    auto cv_results =
        stats::analysis::kFoldCrossValidation<stats::UniformDistribution>(uniform_data_, 5, 42);
    EXPECT_EQ(cv_results.size(), 5u);

    for (const double log_likelihood : cv_results) {
        // Uniform log-likelihood can be -inf when test data falls outside fitted [a,b] support;
        // -inf is mathematically correct in that case, so only check non-positive.
        EXPECT_LE(log_likelihood, 0.0);
    }

    std::cout << "  K-fold CV completed with " << cv_results.size() << " folds\n";

    // Leave-one-out cross-validation on smaller dataset
    std::vector<double> small_uniform_data(uniform_data_.begin(), uniform_data_.begin() + 20);
    const auto loocv_log_likelihood =
        stats::analysis::leaveOneOutCrossValidation<stats::UniformDistribution>(
            small_uniform_data);  // Mean absolute error should be non-negative // RMSE should be
                                  // non-negative // RMSE should be >= MAE
    // LOOCV log-likelihood can be -inf for Uniform when test datum is outside [a,b].
    EXPECT_LE(loocv_log_likelihood, 0.0);
}

//==============================================================================
// SIMD AND PARALLEL BATCH IMPLEMENTATIONS WITH FULSOME COMPARISONS
//==============================================================================

// Correctness half of SIMDAndParallelBatchImplementations (timing-labelled, so not run in
// CI's correctness set): same distribution, inputs, strategies and tolerance.
TEST_F(UniformEnhancedTest, BatchStrategiesMatchScalar) {
    auto dist = stats::UniformDistribution::create(0.0, 1.0).unwrap();

    for (size_t batch_size : {size_t(5000), size_t(50000)}) {
        std::vector<double> test_values(batch_size);
        std::mt19937 gen(42);
        std::uniform_real_distribution<> dis(-0.5, 1.5);  // In and out of [0,1]
        for (size_t i = 0; i < batch_size; ++i) {
            test_values[i] = dis(gen);
        }

        std::vector<double> expected(batch_size);
        for (size_t i = 0; i < batch_size; ++i) {
            expected[i] = dist.getProbability(test_values[i]);
        }

        const std::span<const double> input_span(test_values);
        const std::pair<const char*, detail::PerformanceHint::PreferredStrategy> kStrategies[] = {
            {"SIMD", detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED},
            {"Parallel", detail::PerformanceHint::PreferredStrategy::FORCE_PARALLEL},
            {"Max-throughput", detail::PerformanceHint::PreferredStrategy::MAXIMIZE_THROUGHPUT},
        };
        for (const auto& [name, strategy] : kStrategies) {
            std::vector<double> out(batch_size);
            detail::PerformanceHint hint;
            hint.strategy = strategy;
            dist.getProbability(input_span, std::span<double>(out), hint);
            // Same sample as the timing case: the first 100 elements.
            const size_t verification_samples = std::min(batch_size, size_t(100));
            for (size_t i = 0; i < verification_samples; ++i) {
                EXPECT_NEAR(out[i], expected[i], 1e-12) << name << " result mismatch at index " << i
                                                        << " for batch size " << batch_size;
            }
        }
    }
}

TEST_F(UniformEnhancedTest, SIMDAndParallelBatchImplementations) {
    auto stdUniform = stats::UniformDistribution::create(0.0, 1.0).unwrap();

    std::cout << "\n=== SIMD and Parallel Batch Implementations ===\n";

    // Test multiple batch sizes to show scaling behavior
    std::vector<size_t> batch_sizes = {5000, 50000};

    for (size_t batch_size : batch_sizes) {
        std::cout << "\n--- Batch Size: " << batch_size << " elements ---\n";

        // Generate test data (mixture of in-support and out-of-support values)
        std::vector<double> test_values(batch_size);
        std::vector<double> results(batch_size);

        std::mt19937 gen(42);
        std::uniform_real_distribution<> dis(-0.5, 1.5);  // Mix of values in/out of [0,1]
        for (size_t i = 0; i < batch_size; ++i) {
            test_values[i] = dis(gen);
        }

        // Minimum over kTimingRepetitions interleaved rounds: the gates below compare
        // steady-state costs under the same machine state (#129).
        constexpr int kTimingRepetitions = 15;
        using stats::tests::validators::interleavedMinElapsedMicros;

        // 1. Sequential individual calls (baseline)
        const auto run_sequential = [&] {
            for (size_t i = 0; i < batch_size; ++i) {
                results[i] = stdUniform.getProbability(test_values[i]);
            }
        };

        // 2. SIMD batch operations
        std::vector<double> simd_results(batch_size);
        std::span<const double> input_span(test_values);
        detail::PerformanceHint simd_hint;
        simd_hint.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
        const auto run_simd = [&] {
            stdUniform.getProbability(input_span, std::span<double>(simd_results), simd_hint);
        };

        // 3. Parallel batch operations
        std::vector<double> parallel_results(batch_size);
        std::span<double> output_span(parallel_results);
        detail::PerformanceHint parallel_hint;
        parallel_hint.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_PARALLEL;
        const auto run_parallel = [&] {
            stdUniform.getProbability(input_span, output_span, parallel_hint);
        };

        // 4. MAXIMIZE_THROUGHPUT (PARALLEL since v3.0.0)
        std::vector<double> max_throughput_results(batch_size);
        std::span<double> ws_output_span(max_throughput_results);
        detail::PerformanceHint ws_hint;
        ws_hint.strategy = detail::PerformanceHint::PreferredStrategy::MAXIMIZE_THROUGHPUT;
        const auto run_max_throughput = [&] {
            stdUniform.getProbability(input_span, ws_output_span, ws_hint);
        };
        const auto [sequential_time, simd_time, parallel_time, max_throughput_time] =
            interleavedMinElapsedMicros(kTimingRepetitions, run_sequential, run_simd, run_parallel,
                                        run_max_throughput);

        // Calculate speedups
        double simd_speedup = sequential_time / simd_time;
        double parallel_speedup = sequential_time / parallel_time;
        double ws_speedup = sequential_time / max_throughput_time;

        std::cout << "  Sequential: " << sequential_time << "μs (baseline)\n";
        std::cout << "  Vectorized: " << simd_time << "μs (" << simd_speedup << "x speedup)\n";
        std::cout << "  Parallel: " << parallel_time << "μs (" << parallel_speedup
                  << "x speedup)\n";
        std::cout << "  Max Throughput: " << max_throughput_time << "μs (" << ws_speedup
                  << "x speedup)\n";

        // Verify correctness across all methods (sample verification)
        size_t verification_samples = std::min(batch_size, size_t(100));
        for (size_t i = 0; i < verification_samples; ++i) {
            double expected = results[i];
            EXPECT_NEAR(simd_results[i], expected, 1e-12)
                << "SIMD result mismatch at index " << i << " for batch size " << batch_size;
            EXPECT_NEAR(parallel_results[i], expected, 1e-12)
                << "Parallel result mismatch at index " << i << " for batch size " << batch_size;
            EXPECT_NEAR(max_throughput_results[i], expected, 1e-12)
                << "Max-throughput result mismatch at index " << i << " for batch size "
                << batch_size;
        }

        // Architecture-aware performance expectations using adaptive validation.
        // Uniform's batch path is not a SIMD kernel: it is an amortised scalar loop with a
        // data-dependent in-support branch (the branchless form needs the deferred
        // vector_blend primitive). Its speedup over per-element calls is real but below the
        // SIMD expectation — 2.1-2.4x at 50000 mixed in/out-of-support points on Zen 4,
        // against 1.89x unscaled — so the expectation is scaled down for it (#129).
        constexpr double kCheapPdfMargin = 0.8;
        double simd_threshold =
            kCheapPdfMargin *
            stats::tests::validators::getSIMDValidationThreshold(batch_size, false);
        EXPECT_GT(simd_speedup, simd_threshold)
            << "SIMD speedup " << simd_speedup << "x should exceed adaptive threshold "
            << simd_threshold << "x for batch size " << batch_size;

        if (std::thread::hardware_concurrency() > 1) {
            // Use adaptive parallel threshold for Uniform (simple complexity)
            double parallel_threshold =
                stats::tests::validators::getParallelValidationThreshold(batch_size, false);
            EXPECT_GT(parallel_speedup, parallel_threshold)
                << "Parallel speedup " << parallel_speedup << "x should exceed adaptive threshold "
                << parallel_threshold << "x for batch size " << batch_size;
        }
    }
}

//==============================================================================
// CACHING SPEEDUP VERIFICATION TESTS
//==============================================================================

TEST_F(UniformEnhancedTest, CachingSpeedupVerification) {
    std::cout << "\n=== Caching Speedup Verification ===\n";

    auto uniform_dist = stats::UniformDistribution::create(0.0, 1.0).unwrap();

    // First call - cache miss
    auto start = std::chrono::high_resolution_clock::now();
    double mean_first = uniform_dist.getMean();
    double var_first = uniform_dist.getVariance();
    double skew_first = uniform_dist.getSkewness();
    double kurt_first = uniform_dist.getKurtosis();
    auto end = std::chrono::high_resolution_clock::now();
    auto first_time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    // Second call - cache hit
    start = std::chrono::high_resolution_clock::now();
    double mean_second = uniform_dist.getMean();
    double var_second = uniform_dist.getVariance();
    double skew_second = uniform_dist.getSkewness();
    double kurt_second = uniform_dist.getKurtosis();
    end = std::chrono::high_resolution_clock::now();
    auto second_time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    double cache_speedup = static_cast<double>(first_time) / static_cast<double>(second_time);

    std::cout << "  First getter calls (cache miss): " << first_time << "ns\n";
    std::cout << "  Second getter calls (cache hit): " << second_time << "ns\n";
    std::cout << "  Cache speedup: " << cache_speedup << "x\n";

    // Verify correctness
    EXPECT_EQ(mean_first, mean_second);
    EXPECT_EQ(var_first, var_second);
    EXPECT_EQ(skew_first, skew_second);
    EXPECT_EQ(kurt_first, kurt_second);

    // No speedup assertion (#168): both intervals are a few tens of nanoseconds, below
    // the clock's resolution on Windows, so the ratio reads 0, inf or NaN. The equality
    // checks above and the invalidation check below are what this test verifies.

    // Test cache invalidation by modifying the distribution's parameters
    uniform_dist.setBounds(0.5, 1.5);  // This should invalidate the cache

    start = std::chrono::high_resolution_clock::now();
    double mean_after_change = uniform_dist.getMean();
    end = std::chrono::high_resolution_clock::now();
    auto after_change_time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    EXPECT_EQ(mean_after_change, 1.0);  // Mean of uniform(0.5,1.5) is (0.5+1.5)/2 = 1
    std::cout << "  After parameter change: " << after_change_time << "ns\n";

    // Test cache functionality: verify that cache invalidation worked correctly
    // (the new parameter value is returned, proving cache was invalidated)
}

//==============================================================================
// AUTO-DISPATCH STRATEGY TESTING
//==============================================================================

TEST_F(UniformEnhancedTest, AutoDispatchAssessment) {
    auto uniform_dist = stats::UniformDistribution::create(0.0, 1.0).unwrap();

    // Test data for different batch sizes to trigger different strategies
    std::vector<size_t> batch_sizes = {5, 50, 500, 5000, 50000};
    std::vector<std::string> expected_strategies = {"VECTORIZED", "VECTORIZED", "VECTORIZED",
                                                    "VECTORIZED", "PARALLEL"};

    std::cout << "\n=== Auto-Dispatch Assessment (Uniform) ===\n";

    for (size_t i = 0; i < batch_sizes.size(); ++i) {
        size_t batch_size = batch_sizes[i];
        std::string expected_strategy = expected_strategies[i];

        // Generate test data
        std::vector<double> test_values(batch_size);
        std::vector<double> auto_pdf_results(batch_size);
        std::vector<double> auto_logpdf_results(batch_size);
        std::vector<double> auto_cdf_results(batch_size);

        std::mt19937 gen(42 + static_cast<unsigned int>(i));
        std::uniform_real_distribution<> dis(-0.5, 1.5);
        for (size_t j = 0; j < batch_size; ++j) {
            test_values[j] = dis(gen);
        }

        // Test smart auto-dispatch methods (if available)
        auto start = std::chrono::high_resolution_clock::now();
        if constexpr (requires {
                          uniform_dist.getProbability(std::span<const double>(test_values),
                                                      std::span<double>(auto_pdf_results));
                      }) {
            uniform_dist.getProbability(std::span<const double>(test_values),
                                        std::span<double>(auto_pdf_results));
        } else {
        }
        auto end = std::chrono::high_resolution_clock::now();
        auto auto_pdf_time =
            std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

        start = std::chrono::high_resolution_clock::now();
        if constexpr (requires {
                          uniform_dist.getLogProbability(std::span<const double>(test_values),
                                                         std::span<double>(auto_logpdf_results));
                      }) {
            uniform_dist.getLogProbability(std::span<const double>(test_values),
                                           std::span<double>(auto_logpdf_results));
        } else {
        }
        end = std::chrono::high_resolution_clock::now();
        auto auto_logpdf_time =
            std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

        start = std::chrono::high_resolution_clock::now();
        if constexpr (requires {
                          uniform_dist.getCumulativeProbability(
                              std::span<const double>(test_values),
                              std::span<double>(auto_cdf_results));
                      }) {
            uniform_dist.getCumulativeProbability(std::span<const double>(test_values),
                                                  std::span<double>(auto_cdf_results));
        } else {
        }
        end = std::chrono::high_resolution_clock::now();
        auto auto_cdf_time =
            std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

        // Reference: per-element scalar calls
        std::vector<double> trad_pdf_results(batch_size);
        std::vector<double> trad_logpdf_results(batch_size);
        std::vector<double> trad_cdf_results(batch_size);
        for (size_t j = 0; j < batch_size; ++j) {
            trad_pdf_results[j] = uniform_dist.getProbability(test_values[j]);
            trad_logpdf_results[j] = uniform_dist.getLogProbability(test_values[j]);
            trad_cdf_results[j] = uniform_dist.getCumulativeProbability(test_values[j]);
        }

        // Verify correctness
        bool pdf_correct = true, logpdf_correct = true, cdf_correct = true;

        for (size_t j = 0; j < batch_size; ++j) {
            if (std::abs(auto_pdf_results[j] - trad_pdf_results[j]) > 1e-10) {
                pdf_correct = false;
            }
            // Handle log probability comparisons carefully for infinities
            if (std::isfinite(auto_logpdf_results[j]) && std::isfinite(trad_logpdf_results[j])) {
                if (std::abs(auto_logpdf_results[j] - trad_logpdf_results[j]) > 1e-10) {
                    logpdf_correct = false;
                }
            } else if (auto_logpdf_results[j] != trad_logpdf_results[j]) {
                logpdf_correct = false;
            }
            if (std::abs(auto_cdf_results[j] - trad_cdf_results[j]) > 1e-10) {
                cdf_correct = false;
            }
        }

        std::cout << "Batch size: " << batch_size << ", Expected strategy: " << expected_strategy
                  << "\n";
        std::cout << "  PDF: " << auto_pdf_time << "μs, Correct: " << (pdf_correct ? "✅" : "❌")
                  << "\n";
        std::cout << "  LogPDF: " << auto_logpdf_time
                  << "μs, Correct: " << (logpdf_correct ? "✅" : "❌") << "\n";
        std::cout << "  CDF: " << auto_cdf_time << "μs, Correct: " << (cdf_correct ? "✅" : "❌")
                  << "\n";

        EXPECT_TRUE(pdf_correct)
            << "PDF auto-dispatch results should match traditional for batch size " << batch_size;
        EXPECT_TRUE(logpdf_correct)
            << "LogPDF auto-dispatch results should match traditional for batch size "
            << batch_size;
        EXPECT_TRUE(cdf_correct)
            << "CDF auto-dispatch results should match traditional for batch size " << batch_size;
    }

    std::cout << "\n=== Auto-Dispatch Assessment Completed (Uniform) ===\n";
}

//==============================================================================
// PARALLEL BATCH OPERATIONS AND BENCHMARKING
//==============================================================================

TEST_F(UniformEnhancedTest, ParallelBatchPerformanceBenchmark) {
    auto stdUniform = stats::UniformDistribution::create(0.0, 1.0).unwrap();
    constexpr size_t BENCHMARK_SIZE = 50000;

    // Generate test data
    std::vector<double> test_values(BENCHMARK_SIZE);
    std::vector<double> pdf_results(BENCHMARK_SIZE);
    std::vector<double> log_pdf_results(BENCHMARK_SIZE);
    std::vector<double> cdf_results(BENCHMARK_SIZE);

    std::mt19937 gen(42);
    std::uniform_real_distribution<> dis(-0.5, 1.5);
    for (size_t i = 0; i < BENCHMARK_SIZE; ++i) {
        test_values[i] = dis(gen);
    }

    fixtures::BenchmarkFormatter::printBenchmarkHeader("Uniform Distribution", BENCHMARK_SIZE);

    std::vector<fixtures::BenchmarkResult> benchmark_results;

    // For each operation type (PDF, LogPDF, CDF)
    std::vector<std::string> operations = {"PDF", "LogPDF", "CDF"};

    for (const auto& op : operations) {
        fixtures::BenchmarkResult result;
        result.operation_name = op;

        // 1. Baseline (SCALAR strategy)
        auto start = std::chrono::high_resolution_clock::now();
        if (op == "PDF") {
            for (size_t i = 0; i < BENCHMARK_SIZE; ++i)
                pdf_results[i] = stdUniform.getProbability(test_values[i]);
        } else if (op == "LogPDF") {
            for (size_t i = 0; i < BENCHMARK_SIZE; ++i)
                log_pdf_results[i] = stdUniform.getLogProbability(test_values[i]);
        } else if (op == "CDF") {
            for (size_t i = 0; i < BENCHMARK_SIZE; ++i)
                cdf_results[i] = stdUniform.getCumulativeProbability(test_values[i]);
        }
        auto end = std::chrono::high_resolution_clock::now();
        result.baseline_time_us = static_cast<long>(
            std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());

        // 2. SIMD Batch operations
        {
            detail::PerformanceHint h;
            h.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
            start = std::chrono::high_resolution_clock::now();
            if (op == "PDF") {
                stdUniform.getProbability(std::span<const double>(test_values),
                                          std::span<double>(pdf_results), h);
            } else if (op == "LogPDF") {
                stdUniform.getLogProbability(std::span<const double>(test_values),
                                             std::span<double>(log_pdf_results), h);
            } else if (op == "CDF") {
                stdUniform.getCumulativeProbability(std::span<const double>(test_values),
                                                    std::span<double>(cdf_results), h);
            }
            end = std::chrono::high_resolution_clock::now();
        }
        result.vectorized_time_us = static_cast<long>(
            std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());

        // 3. Parallel Batch Operations (PARALLEL strategy)
        std::span<const double> input_span(test_values);
        {
            detail::PerformanceHint h;
            h.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_PARALLEL;
            if (op == "PDF") {
                std::span<double> output_span(pdf_results);
                start = std::chrono::high_resolution_clock::now();
                stdUniform.getProbability(input_span, output_span, h);
                end = std::chrono::high_resolution_clock::now();
            } else if (op == "LogPDF") {
                std::span<double> log_output_span(log_pdf_results);
                start = std::chrono::high_resolution_clock::now();
                stdUniform.getLogProbability(input_span, log_output_span, h);
                end = std::chrono::high_resolution_clock::now();
            } else if (op == "CDF") {
                std::span<double> cdf_output_span(cdf_results);
                start = std::chrono::high_resolution_clock::now();
                stdUniform.getCumulativeProbability(input_span, cdf_output_span, h);
                end = std::chrono::high_resolution_clock::now();
            }
        }
        result.parallel_time_us = static_cast<long>(
            std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());

        // 4. MAXIMIZE_THROUGHPUT (PARALLEL since v3.0.0)
        {
            detail::PerformanceHint h;
            h.strategy = detail::PerformanceHint::PreferredStrategy::MAXIMIZE_THROUGHPUT;
            if (op == "PDF") {
                std::span<double> output_span(pdf_results);
                start = std::chrono::high_resolution_clock::now();
                stdUniform.getProbability(input_span, output_span, h);
                end = std::chrono::high_resolution_clock::now();
            } else if (op == "LogPDF") {
                std::span<double> log_output_span(log_pdf_results);
                start = std::chrono::high_resolution_clock::now();
                stdUniform.getLogProbability(input_span, log_output_span, h);
                end = std::chrono::high_resolution_clock::now();
            } else if (op == "CDF") {
                std::span<double> cdf_output_span(cdf_results);
                start = std::chrono::high_resolution_clock::now();
                stdUniform.getCumulativeProbability(input_span, cdf_output_span, h);
                end = std::chrono::high_resolution_clock::now();
            }
        }
        result.max_throughput_time_us = static_cast<long>(
            std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());

        // Calculate speedups relative to baseline
        result.vectorized_speedup = result.baseline_time_us > 0
                                        ? static_cast<double>(result.baseline_time_us) /
                                              static_cast<double>(result.vectorized_time_us)
                                        : 0.0;
        result.parallel_speedup = result.baseline_time_us > 0
                                      ? static_cast<double>(result.baseline_time_us) /
                                            static_cast<double>(result.parallel_time_us)
                                      : 0.0;
        result.max_throughput_speedup = result.baseline_time_us > 0
                                            ? static_cast<double>(result.baseline_time_us) /
                                                  static_cast<double>(result.max_throughput_time_us)
                                            : 0.0;

        benchmark_results.push_back(result);

        // Verify correctness
        if (op == "PDF") {
            fixtures::StatisticalTestUtils::verifyBatchCorrectness(stdUniform, test_values,
                                                                   pdf_results, "PDF");
        } else if (op == "LogPDF") {
            fixtures::StatisticalTestUtils::verifyBatchCorrectness(stdUniform, test_values,
                                                                   log_pdf_results, "LogPDF");
        } else if (op == "CDF") {
            fixtures::StatisticalTestUtils::verifyBatchCorrectness(stdUniform, test_values,
                                                                   cdf_results, "CDF");
        }
    }

    // Print standardized benchmark results
    fixtures::BenchmarkFormatter::printBenchmarkResults(benchmark_results);
    fixtures::BenchmarkFormatter::printPerformanceAnalysis(benchmark_results);
}

//==============================================================================
// PARALLEL BATCH FITTING TESTS
//==============================================================================

TEST_F(UniformEnhancedTest, ParallelBatchFittingTests) {
    std::cout << "\n=== Parallel Batch Fitting Tests ===\n";

    // Create multiple datasets for batch fitting
    std::vector<std::vector<double>> datasets;
    std::vector<UniformDistribution> expected_distributions;

    std::mt19937 rng(42);

    // Generate 6 datasets with known parameters
    std::vector<std::pair<double, double>> true_params = {{0.0, 1.0},  {-2.0, 2.0}, {5.0, 10.0},
                                                          {-1.0, 3.0}, {0.5, 1.5},  {-5.0, 5.0}};

    for (const auto& [a, b] : true_params) {
        std::vector<double> dataset;
        dataset.reserve(1000);

        std::uniform_real_distribution<double> gen(a, b);
        for (int i = 0; i < 1000; ++i) {
            dataset.push_back(gen(rng));
        }

        datasets.push_back(std::move(dataset));
        expected_distributions.push_back(UniformDistribution::create(a, b).unwrap());
    }

    std::cout << "  Generated " << datasets.size() << " datasets with known parameters\n";

    // Test 1: Basic parallel batch fitting correctness
    std::vector<UniformDistribution> batch_results(datasets.size());

    auto start = std::chrono::high_resolution_clock::now();
    UniformDistribution::parallelBatchFit(datasets, batch_results);
    auto end = std::chrono::high_resolution_clock::now();
    auto parallel_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

    // Verify correctness by comparing with individual fits
    for (size_t i = 0; i < datasets.size(); ++i) {
        UniformDistribution individual_fit;
        individual_fit.fit(datasets[i]);

        // Parameters should match within tolerance
        EXPECT_NEAR(batch_results[i].getLowerBound(), individual_fit.getLowerBound(), 1e-10)
            << "Batch fit lower bound mismatch for dataset " << i;
        EXPECT_NEAR(batch_results[i].getUpperBound(), individual_fit.getUpperBound(), 1e-10)
            << "Batch fit upper bound mismatch for dataset " << i;

        // Should be reasonably close to true parameters
        double expected_a = true_params[i].first;
        double expected_b = true_params[i].second;
        [[maybe_unused]] double n = static_cast<double>(datasets[i].size());

        // For uniform distribution, the sample range should be close to true range
        // Allow some tolerance for sample variation
        double range_tolerance = (expected_b - expected_a) * 0.1;  // 10% tolerance

        EXPECT_NEAR(batch_results[i].getLowerBound(), expected_a, range_tolerance)
            << "Fitted lower bound too far from true value for dataset " << i;
        EXPECT_NEAR(batch_results[i].getUpperBound(), expected_b, range_tolerance)
            << "Fitted upper bound too far from true value for dataset " << i;
    }

    std::cout << "  ✓ Parallel batch fitting correctness verified\n";

    // Test 2: Performance comparison with sequential batch fitting
    std::vector<UniformDistribution> sequential_results(datasets.size());

    start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < datasets.size(); ++i) {
        sequential_results[i].fit(datasets[i]);
    }
    end = std::chrono::high_resolution_clock::now();
    auto sequential_time =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

    double speedup = sequential_time > 0
                         ? static_cast<double>(sequential_time) / static_cast<double>(parallel_time)
                         : 1.0;

    std::cout << "  Parallel batch fitting: " << parallel_time << "μs\n";
    std::cout << "  Sequential individual fits: " << sequential_time << "μs\n";
    std::cout << "  Speedup: " << speedup << "x\n";

    // Verify sequential and parallel results match
    for (size_t i = 0; i < datasets.size(); ++i) {
        EXPECT_NEAR(batch_results[i].getLowerBound(), sequential_results[i].getLowerBound(), 1e-12)
            << "Sequential vs parallel lower bound mismatch for dataset " << i;
        EXPECT_NEAR(batch_results[i].getUpperBound(), sequential_results[i].getUpperBound(), 1e-12)
            << "Sequential vs parallel upper bound mismatch for dataset " << i;
    }

    // Test 3: Edge cases
    std::cout << "  Testing edge cases...\n";

    // Empty datasets vector
    std::vector<std::vector<double>> empty_datasets;
    std::vector<UniformDistribution> empty_results;
    UniformDistribution::parallelBatchFit(empty_datasets, empty_results);
    EXPECT_TRUE(empty_results.empty());

    // Single dataset
    std::vector<std::vector<double>> single_dataset = {datasets[0]};
    std::vector<UniformDistribution> single_result(1);
    UniformDistribution::parallelBatchFit(single_dataset, single_result);
    EXPECT_NEAR(single_result[0].getLowerBound(), batch_results[0].getLowerBound(), 1e-12);
    EXPECT_NEAR(single_result[0].getUpperBound(), batch_results[0].getUpperBound(), 1e-12);

    // Results vector auto-sizing
    std::vector<UniformDistribution> auto_sized_results;
    UniformDistribution::parallelBatchFit(datasets, auto_sized_results);
    EXPECT_EQ(auto_sized_results.size(), datasets.size());

    std::cout << "  ✓ Edge cases handled correctly\n";

    // Test 4: Thread safety with concurrent calls
    std::cout << "  Testing thread safety...\n";

    const int num_threads = 4;
    std::vector<std::thread> threads;
    std::vector<std::vector<UniformDistribution>> concurrent_results(num_threads);

    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            concurrent_results[static_cast<size_t>(t)].resize(datasets.size());
            UniformDistribution::parallelBatchFit(datasets,
                                                  concurrent_results[static_cast<size_t>(t)]);
        });
    }

    for (auto& thread : threads) {
        thread.join();
    }

    // Verify all concurrent results match
    for (int t = 0; t < num_threads; ++t) {
        for (size_t i = 0; i < datasets.size(); ++i) {
            EXPECT_NEAR(concurrent_results[static_cast<size_t>(t)][i].getLowerBound(),
                        batch_results[i].getLowerBound(), 1e-10)
                << "Thread " << t << " lower bound result mismatch for dataset " << i;
            EXPECT_NEAR(concurrent_results[static_cast<size_t>(t)][i].getUpperBound(),
                        batch_results[i].getUpperBound(), 1e-10)
                << "Thread " << t << " upper bound result mismatch for dataset " << i;
        }
    }

    std::cout << "  ✓ Thread safety verified\n";
}

//==============================================================================
// NUMERICAL STABILITY AND EDGE CASES
//==============================================================================

TEST_F(UniformEnhancedTest, NumericalStabilityAndEdgeCases) {
    auto uniform = stats::UniformDistribution::create(0.0, 1.0).unwrap();

    fixtures::EdgeCaseTester<UniformDistribution>::testExtremeValues(uniform, "Uniform");
    fixtures::EdgeCaseTester<UniformDistribution>::testEmptyBatchOperations(uniform, "Uniform");
}

// The p-value was 2·min(T, 2 − T) of the statistic itself: up to 2, and above 0.05 for every kind
// of data, so the test never rejected.
TEST_F(UniformEnhancedTest, UniformityTestRejectsAtItsLevel) {
    std::mt19937 rng(2027);
    std::uniform_real_distribution<double> uniform(-3.0, 8.0);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (const std::size_t n : {3u, 4u, 5u, 10u, 100u}) {
        constexpr int kSamples = 10000;
        int rejected = 0, rejected_low = 0;
        for (int i = 0; i < kSamples; ++i) {
            std::vector<double> x(n);
            for (double& v : x)
                v = uniform(rng);
            const auto [t, p, valid] = UniformDistribution::uniformityTest(x, 0.05);
            ASSERT_TRUE(p >= 0.0 && p <= 1.0) << p;
            ASSERT_EQ(valid, p > 0.05);
            rejected += !valid;
            rejected_low += p <= 0.3;
        }
        // At n = 4 the p-value is approximate: 0.068 and 0.272 in 200,000 samples
        const double slack = n == 4 ? 2.5 : 1.0;
        EXPECT_NEAR(rejected / double(kSamples), 0.05, slack * 0.011) << "n = " << n;
        EXPECT_NEAR(rejected_low / double(kSamples), 0.3, slack * 0.022) << "n = " << n;
    }
    int normal_rejected = 0, clumped_rejected = 0;
    for (int i = 0; i < 200; ++i) {
        std::vector<double> x(200), y(200);
        for (double& v : x)
            v = normal(rng);
        for (double& v : y)
            v = std::pow((uniform(rng) + 3.0) / 11.0, 4);
        normal_rejected += !std::get<2>(UniformDistribution::uniformityTest(x, 0.05));
        clumped_rejected += !std::get<2>(UniformDistribution::uniformityTest(y, 0.05));
    }
    EXPECT_GE(normal_rejected, 190);
    EXPECT_GE(clumped_rejected, 100);
}

TEST_F(UniformEnhancedTest, UniformityTestEdges) {
    // Exact at n = 3: S − 1/2 = (2/3)·w² with w uniform on [−1/2, 1/2], so P(S ≤ s) = 2|w|.
    const auto [t, p, valid] = UniformDistribution::uniformityTest({0.0, 1.0, 0.6}, 0.05);
    EXPECT_NEAR(t, 6.0 * (0.5 + 2.0 / 3.0 * 0.01), 1e-14);
    EXPECT_NEAR(p, 0.4, 1e-13);
    EXPECT_TRUE(valid);

    // The units do not matter, up to a range past the largest double.
    std::vector<double> x = {-1.0, -0.4, 0.1, 0.15, 0.7, 1.0};
    const double p1 = std::get<1>(UniformDistribution::uniformityTest(x));
    for (const double unit : {0x1p-1000, 0x1p1023}) {
        std::vector<double> y = x;
        for (double& v : y)
            v *= unit;
        EXPECT_NEAR(std::get<1>(UniformDistribution::uniformityTest(y)), p1, 1e-12) << unit;
    }

    EXPECT_THROW((void)UniformDistribution::uniformityTest({1.0, 2.0}), std::invalid_argument);
    EXPECT_FALSE(std::get<2>(UniformDistribution::uniformityTest({2.0, 2.0, 2.0})));
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(std::isnan(std::get<1>(UniformDistribution::uniformityTest({nan, 1.0, 2.0, 3.0}))));
    EXPECT_EQ(std::get<1>(UniformDistribution::uniformityTest(
                  {1.0, 2.0, std::numeric_limits<double>::infinity()})),
              0.0);
}

}  // namespace stats

#ifdef _MSC_VER
    #pragma warning(pop)
#endif

//==============================================================================
// DistTraits specialization for stats::UniformDistribution
//==============================================================================
template <>
struct stats::tests::DistTraits<stats::UniformDistribution> : stats::tests::DistTraitsDefaults {
    static stats::UniformDistribution make() {
        return stats::UniformDistribution::create(0.0, 1.0).unwrap();
    }
    static std::vector<double> domain() { return {0.05, 0.25, 0.5, 0.75, 0.95}; }
    static double batch_lo() { return 0.0; }
    static double batch_hi() { return 1.0; }
    static std::vector<std::function<bool()>> invalid_creators() {
        return {
            [] { return stats::UniformDistribution::create(5.0, 2.0).isError(); },
            [] { return stats::UniformDistribution::create(1.0, 1.0).isError(); },
        };
    }
};

INSTANTIATE_TYPED_TEST_SUITE_P(Uniform, DistributionEnhancedTest,
                               ::testing::Types<stats::UniformDistribution>);
