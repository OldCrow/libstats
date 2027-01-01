#define LIBSTATS_ENABLE_GTEST_INTEGRATION
#ifdef _MSC_VER
    #pragma warning(push)
    #pragma warning(disable : 4996)  // Suppress MSVC static analysis VRC003 warnings for GTest
#endif

#include "include/tests.h"
#include "libstats/distributions/discrete.h"
#include "libstats/stats/analysis/analysis.h"

// Standard library includes
#include "include/enhanced_test_suite.h"

#include <algorithm>  // for std::sort, std::min, std::max
#include <cmath>      // for std::log, std::isfinite, std::abs
#include <gtest/gtest.h>
#include <iostream>  // for std::cout, std::endl
#include <random>    // for std::mt19937, std::uniform_int_distribution
#include <utility>   // for std::move, std::pair
#include <vector>    // for std::vector

using namespace std;
using namespace stats;
using namespace stats::tests;

namespace stats {

//==============================================================================
// TEST FIXTURE FOR DISCRETE ENHANCED METHODS
//==============================================================================

class DiscreteEnhancedTest : public ::testing::Test {
   protected:
    void SetUp() override {
        // Generate synthetic discrete data for testing
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> discrete_gen(test_lower_, test_upper_);

        discrete_data_.clear();
        discrete_data_.reserve(100);
        for (int i = 0; i < 100; ++i) {
            discrete_data_.push_back(static_cast<double>(discrete_gen(rng)));
        }

        // Generate obviously non-discrete data
        non_uniform_data_.clear();
        non_uniform_data_.reserve(100);
        for (int i = 0; i < 100; ++i) {
            non_uniform_data_.push_back(static_cast<double>(i % 3 + 1));  // Pattern: 1,2,3,1,2,3...
        }

        auto result = stats::DiscreteDistribution::create(test_lower_, test_upper_);
        if (result.isOk()) {
            test_distribution_ = std::move(result).unwrap();
        };
    }

    const int test_lower_ = 1;
    const int test_upper_ = 6;
    std::vector<double> discrete_data_;
    std::vector<double> non_uniform_data_;
    DiscreteDistribution test_distribution_;
};

//==============================================================================
// BASIC ENHANCED FUNCTIONALITY TESTS
//==============================================================================

TEST_F(DiscreteEnhancedTest, BasicEnhancedFunctionality) {
    // Test standard six-sided die
    auto dice = stats::DiscreteDistribution::create(1, 6).unwrap();

    EXPECT_EQ(dice.getLowerBound(), 1);
    EXPECT_EQ(dice.getUpperBound(), 6);
    EXPECT_EQ(dice.getRange(), 6);
    EXPECT_DOUBLE_EQ(dice.getMean(), 3.5);
    EXPECT_NEAR(dice.getVariance(), 35.0 / 12.0, 1e-10);  // (6-1)(6-1+2)/12 = 5*7/12
    EXPECT_DOUBLE_EQ(dice.getSkewness(), 0.0);
    EXPECT_NEAR(dice.getKurtosis(), -222.0 / 175.0, 1e-10);  // exact: -6(n²+1)/5(n²-1), n=6

    // Test known PMF/CDF values
    double pmf_at_3 = dice.getProbability(3.0);
    double cdf_at_3 = dice.getCumulativeProbability(3.0);

    EXPECT_NEAR(pmf_at_3, 1.0 / 6.0, 1e-10);
    EXPECT_NEAR(cdf_at_3, 3.0 / 6.0, 1e-10);

    // Test binary distribution
    auto binary = stats::DiscreteDistribution::create(0, 1).unwrap();
    EXPECT_DOUBLE_EQ(binary.getMean(), 0.5);
    EXPECT_DOUBLE_EQ(binary.getVariance(), 0.25);  // (1-0)(1-0+2)/12 = 1*3/12 = 0.25
    EXPECT_NEAR(binary.getCumulativeProbability(0.5), 0.5, 1e-10);  // P(X<=0.5)=P(X=0)=0.5

    // Test discrete-specific properties
    EXPECT_TRUE(dice.isInSupport(3.0));
    EXPECT_FALSE(dice.isInSupport(3.5));  // Non-integers not in discrete support
    EXPECT_TRUE(dice.isDiscrete());
    EXPECT_EQ(dice.getDistributionName(), "Discrete");

    // Entropy: H[a,b] = log(b - a + 1) nats exactly
    EXPECT_DOUBLE_EQ(dice.getEntropy(), std::log(6.0));    // [1,6]: log(6)
    EXPECT_DOUBLE_EQ(binary.getEntropy(), std::log(2.0));  // [0,1]: log(2)
    auto degenerate = stats::DiscreteDistribution::create(3, 3).unwrap();
    EXPECT_DOUBLE_EQ(degenerate.getEntropy(), 0.0);  // [3,3]: log(1) = 0
    // Entropy monotone: wider support → higher entropy
    auto d10 = stats::DiscreteDistribution::create(1, 10).unwrap();
    EXPECT_GT(d10.getEntropy(), dice.getEntropy());  // [1,10] > [1,6]
    EXPECT_TRUE(std::isfinite(dice.getEntropy()));
}

//==============================================================================
// GOODNESS-OF-FIT TESTS
//==============================================================================

TEST_F(DiscreteEnhancedTest, GoodnessOfFitTests) {
    std::cout << "\n=== Goodness-of-Fit Tests ===\n";

    // KS test removed (MC-12): stats::analysis::kolmogorovSmirnovTest requires
    // ContinuousDistribution. Use chi-square GOF for discrete distributions instead.

    // Chi-square test (correct test for discrete distributions)
    auto [chi_stat_uniform, chi_p_uniform, chi_reject_uniform] =
        DiscreteDistribution::chiSquaredGoodnessOfFitTest(discrete_data_, test_distribution_, 0.05);
    auto [chi_stat_non_uniform, chi_p_non_uniform, chi_reject_non_uniform] =
        DiscreteDistribution::chiSquaredGoodnessOfFitTest(non_uniform_data_, test_distribution_,
                                                          0.05);

    EXPECT_GE(chi_stat_uniform, 0.0);
    EXPECT_GE(chi_p_uniform, 0.0);
    EXPECT_LE(chi_p_uniform, 1.0);
    EXPECT_TRUE(chi_reject_non_uniform);  // Should reject uniformity for non-uniform data

    std::cout << "  Chi-square test (uniform data): χ²=" << chi_stat_uniform
              << ", p=" << chi_p_uniform << ", reject=" << chi_reject_uniform << "\n";
    std::cout << "  Chi-square test (non-uniform data): χ²=" << chi_stat_non_uniform
              << ", p=" << chi_p_non_uniform << ", reject=" << chi_reject_non_uniform << "\n";
}

//==============================================================================
// INFORMATION CRITERIA TESTS
//==============================================================================

TEST_F(DiscreteEnhancedTest, InformationCriteriaTests) {
    std::cout << "\n=== Information Criteria Tests ===\n";

    // Fit distribution to the data
    DiscreteDistribution fitted_dist;
    fitted_dist.fit(discrete_data_);

    auto [aic, bic, aicc, log_likelihood] =
        stats::analysis::informationCriteria(discrete_data_, fitted_dist);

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

TEST_F(DiscreteEnhancedTest, BootstrapMethods) {
    std::cout << "\n=== Bootstrap Methods ===\n";

    // Bootstrap parameter confidence intervals
    auto [lower_ci, upper_ci] =
        stats::analysis::bootstrapMeanVarianceCI<stats::DiscreteDistribution>(discrete_data_, 0.95,
                                                                              1000, 456);

    // Check that confidence intervals are reasonable
    EXPECT_LE(lower_ci.first,
              lower_ci.second);  // Bootstrap CI may be degenerate for discrete params
    EXPECT_LE(upper_ci.first, upper_ci.second);

    // Parameter CIs should be finite and make statistical sense
    // Note: For discrete uniform bounds, the true parameter 'a' could be below the sample minimum
    // and 'b' could be above the sample maximum - this is statistically correct!
    EXPECT_GE(lower_ci.first, -10.0);  // Reasonable lower bound for parameter 'a'
    EXPECT_LE(lower_ci.second, 10.0);  // Reasonable upper bound for parameter 'a'
    EXPECT_GE(upper_ci.first, 0.0);  // Parameter 'b' should be at least as large as sample minimum
    EXPECT_LE(upper_ci.second, 20.0);  // Reasonable upper bound for parameter 'b'

    // Check for finite values
    EXPECT_TRUE(std::isfinite(lower_ci.first));
    EXPECT_TRUE(std::isfinite(lower_ci.second));
    EXPECT_TRUE(std::isfinite(upper_ci.first));
    EXPECT_TRUE(std::isfinite(upper_ci.second));

    std::cout << "  Lower bound 95% CI: [" << lower_ci.first << ", " << lower_ci.second << "]\n";
    std::cout << "  Upper bound 95% CI: [" << upper_ci.first << ", " << upper_ci.second << "]\n";

    // K-fold cross-validation
    auto cv_results =
        stats::analysis::kFoldCrossValidation<stats::DiscreteDistribution>(discrete_data_, 5, 42);
    EXPECT_EQ(cv_results.size(), 5u);

    for (const double log_likelihood : cv_results) {
        EXPECT_LE(log_likelihood, 0.0);  // Log-likelihood should be negative
        EXPECT_TRUE(std::isfinite(log_likelihood));
    }

    std::cout << "  K-fold CV completed with " << cv_results.size() << " folds\n";

    // Leave-one-out cross-validation (using smaller dataset)
    std::vector<double> small_discrete_data(discrete_data_.begin(), discrete_data_.begin() + 20);
    const auto loo_log_likelihood =
        stats::analysis::leaveOneOutCrossValidation<stats::DiscreteDistribution>(
            small_discrete_data);  // Mean absolute error should be non-negative // RMSE should be
                                   // non-negative
    EXPECT_LE(loo_log_likelihood,
              0.0);  // Total log-likelihood should be negative // RMSE should be >= MAE

    EXPECT_TRUE(std::isfinite(loo_log_likelihood));
}

//==============================================================================
// SIMD AND PARALLEL BATCH IMPLEMENTATIONS WITH FULSOME COMPARISONS
//==============================================================================

// Correctness half of SIMDAndParallelBatchImplementations (timing-labelled, so not run in
// CI's correctness set): same distribution, inputs, strategies and tolerance.
TEST_F(DiscreteEnhancedTest, BatchStrategiesMatchScalar) {
    auto dist = stats::DiscreteDistribution::create(1, 6).unwrap();

    for (size_t batch_size : {size_t(5000), size_t(50000)}) {
        std::vector<double> test_values(batch_size);
        std::mt19937 gen(42);
        std::uniform_int_distribution<> dis(1, 6);
        for (size_t i = 0; i < batch_size; ++i) {
            test_values[i] = static_cast<double>(dis(gen));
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

TEST_F(DiscreteEnhancedTest, SIMDAndParallelBatchImplementations) {
    auto stdDiscrete = stats::DiscreteDistribution::create(1, 6).unwrap();

    std::cout << "\n=== SIMD and Parallel Batch Implementations ===\n";

    // Test multiple batch sizes to show scaling behavior
    std::vector<size_t> batch_sizes = {5000, 50000};

    for (size_t batch_size : batch_sizes) {
        std::cout << "\n--- Batch Size: " << batch_size << " elements ---\n";

        // Generate test data (discrete values for Discrete distribution)
        std::vector<double> test_values(batch_size);
        std::vector<double> results(batch_size);

        std::mt19937 gen(42);
        std::uniform_int_distribution<> dis(1, 6);  // Discrete values for uniform discrete
        for (size_t i = 0; i < batch_size; ++i) {
            test_values[i] = static_cast<double>(dis(gen));
        }

        // Minimum over kTimingRepetitions interleaved rounds: the gates below compare
        // steady-state costs under the same machine state (#129).
        constexpr int kTimingRepetitions = 15;
        using stats::tests::validators::interleavedMinElapsedMicros;

        // 1. Sequential individual calls (baseline)
        const auto run_sequential = [&] {
            for (size_t i = 0; i < batch_size; ++i) {
                results[i] = stdDiscrete.getProbability(test_values[i]);
            }
        };

        // 2. SIMD batch operations
        std::vector<double> simd_results(batch_size);
        std::span<const double> input_span(test_values);
        detail::PerformanceHint simd_hint;
        simd_hint.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
        const auto run_simd = [&] {
            stdDiscrete.getProbability(input_span, std::span<double>(simd_results), simd_hint);
        };

        // 3. Parallel batch operations
        std::vector<double> parallel_results(batch_size);
        std::span<double> output_span(parallel_results);
        detail::PerformanceHint parallel_hint;
        parallel_hint.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_PARALLEL;
        const auto run_parallel = [&] {
            stdDiscrete.getProbability(input_span, output_span, parallel_hint);
        };

        // 4. MAXIMIZE_THROUGHPUT (PARALLEL since v3.0.0)
        std::vector<double> max_throughput_results(batch_size);
        std::span<double> ws_output_span(max_throughput_results);
        detail::PerformanceHint ws_hint;
        ws_hint.strategy = detail::PerformanceHint::PreferredStrategy::MAXIMIZE_THROUGHPUT;
        const auto run_max_throughput = [&] {
            stdDiscrete.getProbability(input_span, ws_output_span, ws_hint);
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

        // Architecture-aware performance expectations using adaptive validation
        // Discrete is a simple distribution (trivial per-element cost)
        double simd_threshold =
            stats::tests::validators::getSIMDValidationThreshold(batch_size, false);
        EXPECT_GT(simd_speedup, simd_threshold)
            << "SIMD speedup " << simd_speedup << "x should exceed adaptive threshold "
            << simd_threshold << "x for batch size " << batch_size;

        if (std::thread::hardware_concurrency() > 1) {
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

// Correctness half of CachingSpeedupVerification (timing-labelled): cached values repeat
// exactly and parameter changes invalidate the cache.
TEST_F(DiscreteEnhancedTest, CachedMomentsConsistentAndInvalidated) {
    auto discrete_dist = stats::DiscreteDistribution::create(1, 6).unwrap();

    double mean_first = discrete_dist.getMean();
    double var_first = discrete_dist.getVariance();
    double skew_first = discrete_dist.getSkewness();
    double kurt_first = discrete_dist.getKurtosis();

    EXPECT_EQ(mean_first, discrete_dist.getMean());
    EXPECT_EQ(var_first, discrete_dist.getVariance());
    EXPECT_EQ(skew_first, discrete_dist.getSkewness());
    EXPECT_EQ(kurt_first, discrete_dist.getKurtosis());

    discrete_dist.setBounds(2, 8);            // This should invalidate the cache
    EXPECT_EQ(discrete_dist.getMean(), 5.0);  // Mean of uniform(2,8) is (2+8)/2 = 5
}

TEST_F(DiscreteEnhancedTest, CachingSpeedupVerification) {
    std::cout << "\n=== Caching Speedup Verification ===\n";

    auto discrete_dist = stats::DiscreteDistribution::create(1, 6).unwrap();

    // First call - cache miss
    auto start = std::chrono::high_resolution_clock::now();
    double mean_first = discrete_dist.getMean();
    double var_first = discrete_dist.getVariance();
    double skew_first = discrete_dist.getSkewness();
    double kurt_first = discrete_dist.getKurtosis();
    auto end = std::chrono::high_resolution_clock::now();
    auto first_time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    // Second call - cache hit
    start = std::chrono::high_resolution_clock::now();
    double mean_second = discrete_dist.getMean();
    double var_second = discrete_dist.getVariance();
    double skew_second = discrete_dist.getSkewness();
    double kurt_second = discrete_dist.getKurtosis();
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

    // Cache behavior depends on build mode:
    // - In debug builds: cache typically provides speedup due to expensive calculations
    // - In release builds: cache may be slower due to optimization making calculations trivial
    // We just verify that both calls produce the same correct results and complete in reasonable
    // time
    // No ratio assertion (#168): both intervals sit below the clock's resolution on
    // Windows, so the ratio reads 0, inf or NaN. The absolute bounds below stay.
    EXPECT_LT(first_time, 100000) << "First access should complete in under 100μs";
    EXPECT_LT(second_time, 100000) << "Second access should complete in under 100μs";

    // Test cache invalidation by modifying the distribution's parameters
    discrete_dist.setBounds(2, 8);  // This should invalidate the cache

    start = std::chrono::high_resolution_clock::now();
    double mean_after_change = discrete_dist.getMean();
    end = std::chrono::high_resolution_clock::now();
    auto after_change_time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    EXPECT_EQ(mean_after_change, 5.0);  // Mean of uniform(2,8) is (2+8)/2 = 5
    std::cout << "  After parameter change: " << after_change_time << "ns\n";

    // Test cache functionality: verify that cache invalidation worked correctly
    // (the new parameter value is returned, proving cache was invalidated)
}

//==============================================================================
// AUTO-DISPATCH STRATEGY TESTING
//==============================================================================

TEST_F(DiscreteEnhancedTest, AutoDispatchAssessment) {
    auto discrete_dist = stats::DiscreteDistribution::create(1, 6).unwrap();

    // Test data for different batch sizes to trigger different strategies
    std::vector<size_t> batch_sizes = {5, 50, 500, 5000, 50000};
    std::vector<std::string> expected_strategies = {"VECTORIZED", "VECTORIZED", "VECTORIZED",
                                                    "VECTORIZED", "PARALLEL"};

    std::cout << "\n=== Auto-Dispatch Assessment (Discrete) ===\n";

    for (size_t i = 0; i < batch_sizes.size(); ++i) {
        size_t batch_size = batch_sizes[i];
        std::string expected_strategy = expected_strategies[i];

        // Generate test data
        std::vector<double> test_values(batch_size);
        std::vector<double> auto_pmf_results(batch_size);
        std::vector<double> auto_logpmf_results(batch_size);
        std::vector<double> auto_cdf_results(batch_size);

        std::mt19937 gen(42 + static_cast<unsigned int>(i));
        std::uniform_int_distribution<> dis(1, 6);
        for (size_t j = 0; j < batch_size; ++j) {
            test_values[j] = static_cast<double>(dis(gen));
        }

        // Test smart auto-dispatch methods (if available)
        auto start = std::chrono::high_resolution_clock::now();
        if constexpr (requires {
                          discrete_dist.getProbability(std::span<const double>(test_values),
                                                       std::span<double>(auto_pmf_results));
                      }) {
            discrete_dist.getProbability(std::span<const double>(test_values),
                                         std::span<double>(auto_pmf_results));
        } else {
        }
        auto end = std::chrono::high_resolution_clock::now();
        auto auto_pmf_time =
            std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

        start = std::chrono::high_resolution_clock::now();
        if constexpr (requires {
                          discrete_dist.getLogProbability(std::span<const double>(test_values),
                                                          std::span<double>(auto_logpmf_results));
                      }) {
            discrete_dist.getLogProbability(std::span<const double>(test_values),
                                            std::span<double>(auto_logpmf_results));
        } else {
        }
        end = std::chrono::high_resolution_clock::now();
        auto auto_logpmf_time =
            std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

        start = std::chrono::high_resolution_clock::now();
        if constexpr (requires {
                          discrete_dist.getCumulativeProbability(
                              std::span<const double>(test_values),
                              std::span<double>(auto_cdf_results));
                      }) {
            discrete_dist.getCumulativeProbability(std::span<const double>(test_values),
                                                   std::span<double>(auto_cdf_results));
        } else {
        }
        end = std::chrono::high_resolution_clock::now();
        auto auto_cdf_time =
            std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

        // Reference: per-element scalar calls
        std::vector<double> trad_pmf_results(batch_size);
        std::vector<double> trad_logpmf_results(batch_size);
        std::vector<double> trad_cdf_results(batch_size);
        for (size_t j = 0; j < batch_size; ++j) {
            trad_pmf_results[j] = discrete_dist.getProbability(test_values[j]);
            trad_logpmf_results[j] = discrete_dist.getLogProbability(test_values[j]);
            trad_cdf_results[j] = discrete_dist.getCumulativeProbability(test_values[j]);
        }

        // Verify correctness
        bool pmf_correct = true, logpmf_correct = true, cdf_correct = true;

        for (size_t j = 0; j < batch_size; ++j) {
            if (std::abs(auto_pmf_results[j] - trad_pmf_results[j]) > 1e-10) {
                pmf_correct = false;
            }
            if (std::abs(auto_logpmf_results[j] - trad_logpmf_results[j]) > 1e-10) {
                logpmf_correct = false;
            }
            if (std::abs(auto_cdf_results[j] - trad_cdf_results[j]) > 1e-10) {
                cdf_correct = false;
            }
        }

        std::cout << "Batch size: " << batch_size << ", Expected strategy: " << expected_strategy
                  << "\n";
        std::cout << "  PMF: " << auto_pmf_time << "μs, Correct: " << (pmf_correct ? "✅" : "❌")
                  << "\n";
        std::cout << "  LogPMF: " << auto_logpmf_time
                  << "μs, Correct: " << (logpmf_correct ? "✅" : "❌") << "\n";
        std::cout << "  CDF: " << auto_cdf_time << "μs, Correct: " << (cdf_correct ? "✅" : "❌")
                  << "\n";

        EXPECT_TRUE(pmf_correct)
            << "PMF auto-dispatch results should match traditional for batch size " << batch_size;
        EXPECT_TRUE(logpmf_correct)
            << "LogPMF auto-dispatch results should match traditional for batch size "
            << batch_size;
        EXPECT_TRUE(cdf_correct)
            << "CDF auto-dispatch results should match traditional for batch size " << batch_size;
    }

    std::cout << "\n=== Auto-Dispatch Assessment Completed (Discrete) ===\n";
}

//==============================================================================
// PARALLEL BATCH OPERATIONS AND BENCHMARKING
//==============================================================================

TEST_F(DiscreteEnhancedTest, ParallelBatchPerformanceBenchmark) {
    auto dice = stats::DiscreteDistribution::create(1, 6).unwrap();
    constexpr size_t BENCHMARK_SIZE = 50000;

    // Generate test data
    std::vector<double> test_values(BENCHMARK_SIZE);
    std::vector<double> pmf_results(BENCHMARK_SIZE);
    std::vector<double> log_pmf_results(BENCHMARK_SIZE);
    std::vector<double> cdf_results(BENCHMARK_SIZE);

    std::mt19937 gen(42);
    std::uniform_int_distribution<> dis(1, 6);
    for (size_t i = 0; i < BENCHMARK_SIZE; ++i) {
        test_values[i] = static_cast<double>(dis(gen));
    }

    fixtures::BenchmarkFormatter::printBenchmarkHeader("Discrete Distribution", BENCHMARK_SIZE);

    std::vector<fixtures::BenchmarkResult> benchmark_results;

    // For each operation type (PMF, LogPMF, CDF)
    std::vector<std::string> operations = {"PMF", "LogPMF", "CDF"};

    for (const auto& op : operations) {
        fixtures::BenchmarkResult result;
        result.operation_name = op;

        // 1. Baseline (SCALAR strategy)
        auto start = std::chrono::high_resolution_clock::now();
        if (op == "PMF") {
            for (size_t i = 0; i < BENCHMARK_SIZE; ++i)
                pmf_results[i] = dice.getProbability(test_values[i]);
        } else if (op == "LogPMF") {
            for (size_t i = 0; i < BENCHMARK_SIZE; ++i)
                log_pmf_results[i] = dice.getLogProbability(test_values[i]);
        } else if (op == "CDF") {
            for (size_t i = 0; i < BENCHMARK_SIZE; ++i)
                cdf_results[i] = dice.getCumulativeProbability(test_values[i]);
        }
        auto end = std::chrono::high_resolution_clock::now();
        result.baseline_time_us = static_cast<long>(
            std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());

        // 2. SIMD Batch operations
        {
            detail::PerformanceHint h;
            h.strategy = detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
            start = std::chrono::high_resolution_clock::now();
            if (op == "PMF") {
                dice.getProbability(std::span<const double>(test_values),
                                    std::span<double>(pmf_results), h);
            } else if (op == "LogPMF") {
                dice.getLogProbability(std::span<const double>(test_values),
                                       std::span<double>(log_pmf_results), h);
            } else if (op == "CDF") {
                dice.getCumulativeProbability(std::span<const double>(test_values),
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
            if (op == "PMF") {
                std::span<double> output_span(pmf_results);
                start = std::chrono::high_resolution_clock::now();
                dice.getProbability(input_span, output_span, h);
                end = std::chrono::high_resolution_clock::now();
            } else if (op == "LogPMF") {
                std::span<double> log_output_span(log_pmf_results);
                start = std::chrono::high_resolution_clock::now();
                dice.getLogProbability(input_span, log_output_span, h);
                end = std::chrono::high_resolution_clock::now();
            } else if (op == "CDF") {
                std::span<double> cdf_output_span(cdf_results);
                start = std::chrono::high_resolution_clock::now();
                dice.getCumulativeProbability(input_span, cdf_output_span, h);
                end = std::chrono::high_resolution_clock::now();
            }
        }
        result.parallel_time_us = static_cast<long>(
            std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());

        // 4. MAXIMIZE_THROUGHPUT (PARALLEL since v3.0.0)
        {
            detail::PerformanceHint h;
            h.strategy = detail::PerformanceHint::PreferredStrategy::MAXIMIZE_THROUGHPUT;
            if (op == "PMF") {
                std::span<double> output_span(pmf_results);
                start = std::chrono::high_resolution_clock::now();
                dice.getProbability(input_span, output_span, h);
                end = std::chrono::high_resolution_clock::now();
            } else if (op == "LogPMF") {
                std::span<double> log_output_span(log_pmf_results);
                start = std::chrono::high_resolution_clock::now();
                dice.getLogProbability(input_span, log_output_span, h);
                end = std::chrono::high_resolution_clock::now();
            } else if (op == "CDF") {
                std::span<double> cdf_output_span(cdf_results);
                start = std::chrono::high_resolution_clock::now();
                dice.getCumulativeProbability(input_span, cdf_output_span, h);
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
        if (op == "PMF") {
            fixtures::StatisticalTestUtils::verifyBatchCorrectness(dice, test_values, pmf_results,
                                                                   "PMF");
        } else if (op == "LogPMF") {
            fixtures::StatisticalTestUtils::verifyBatchCorrectness(dice, test_values,
                                                                   log_pmf_results, "LogPMF");
        } else if (op == "CDF") {
            fixtures::StatisticalTestUtils::verifyBatchCorrectness(dice, test_values, cdf_results,
                                                                   "CDF");
        }
    }

    // Print standardized benchmark results
    fixtures::BenchmarkFormatter::printBenchmarkResults(benchmark_results);
    fixtures::BenchmarkFormatter::printPerformanceAnalysis(benchmark_results);
}

//==============================================================================
// PARALLEL BATCH FITTING TESTS
//==============================================================================

TEST_F(DiscreteEnhancedTest, ParallelBatchFittingTests) {
    std::cout << "\n=== Parallel Batch Fitting Tests ===\n";

    // Create multiple datasets for batch fitting (convert to double for interface)
    std::vector<std::vector<double>> datasets;

    std::mt19937 rng(42);

    // Generate 6 datasets with different discrete value distributions
    std::vector<std::vector<int>> value_sets = {
        {1, 2, 3, 4},          // Simple consecutive values
        {0, 5, 10},            // Sparse values
        {-2, -1, 0, 1, 2},     // Values around zero
        {10, 20, 30, 40, 50},  // Large values
        {1, 3, 7, 15},         // Non-uniform spacing
        {0, 1}                 // Binary case
    };

    std::vector<std::vector<double>> probability_sets = {
        {0.1, 0.2, 0.3, 0.4},         // Simple probabilities
        {0.5, 0.3, 0.2},              // Decreasing probabilities
        {0.1, 0.15, 0.5, 0.15, 0.1},  // Peaked in middle
        {0.2, 0.2, 0.2, 0.2, 0.2},    // Uniform probabilities
        {0.4, 0.3, 0.2, 0.1},         // Decreasing
        {0.7, 0.3}                    // Binary
    };

    for (size_t set_idx = 0; set_idx < value_sets.size(); ++set_idx) {
        const auto& values = value_sets[set_idx];
        const auto& probabilities = probability_sets[set_idx];

        // Create a discrete distribution for data generation
        std::discrete_distribution<int> gen(probabilities.begin(), probabilities.end());

        std::vector<double> dataset;
        dataset.reserve(1000);

        for (int i = 0; i < 1000; ++i) {
            int outcome_index = gen(rng);
            dataset.push_back(static_cast<double>(values[static_cast<size_t>(outcome_index)]));
        }

        datasets.push_back(std::move(dataset));
    }

    std::cout << "  Generated " << datasets.size()
              << " datasets with different discrete distributions\n";

    // Test 1: Basic parallel batch fitting correctness
    std::vector<DiscreteDistribution> batch_results(datasets.size());

    auto start = std::chrono::high_resolution_clock::now();
    DiscreteDistribution::parallelBatchFit(datasets, batch_results);
    auto end = std::chrono::high_resolution_clock::now();
    auto parallel_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

    // Verify correctness by comparing with individual fits
    for (size_t i = 0; i < datasets.size(); ++i) {
        DiscreteDistribution individual_fit;
        individual_fit.fit(datasets[i]);

        // Get the bounds instead of support (DiscreteDistribution uses bounds)
        int batch_lower = static_cast<int>(batch_results[i].getSupportLowerBound());
        int batch_upper = static_cast<int>(batch_results[i].getSupportUpperBound());
        int individual_lower = static_cast<int>(individual_fit.getSupportLowerBound());
        int individual_upper = static_cast<int>(individual_fit.getSupportUpperBound());

        // Bounds should match
        EXPECT_EQ(batch_lower, individual_lower)
            << "Batch fit lower bound mismatch for dataset " << i;
        EXPECT_EQ(batch_upper, individual_upper)
            << "Batch fit upper bound mismatch for dataset " << i;

        // Probabilities should match within tolerance for each value in support
        for (int value = batch_lower; value <= batch_upper; ++value) {
            EXPECT_NEAR(batch_results[i].getProbability(value),
                        individual_fit.getProbability(value), 1e-10)
                << "Batch fit probability mismatch for dataset " << i << " at value " << value;
        }
    }

    std::cout << "  ✓ Parallel batch fitting correctness verified\n";

    // Test 2: Performance comparison with sequential batch fitting
    std::vector<DiscreteDistribution> sequential_results(datasets.size());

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
        int batch_lower = static_cast<int>(batch_results[i].getSupportLowerBound());
        int batch_upper = static_cast<int>(batch_results[i].getSupportUpperBound());
        int sequential_lower = static_cast<int>(sequential_results[i].getSupportLowerBound());
        int sequential_upper = static_cast<int>(sequential_results[i].getSupportUpperBound());

        EXPECT_EQ(batch_lower, sequential_lower)
            << "Sequential vs parallel lower bound mismatch for dataset " << i;
        EXPECT_EQ(batch_upper, sequential_upper)
            << "Sequential vs parallel upper bound mismatch for dataset " << i;

        for (int value = batch_lower; value <= batch_upper; ++value) {
            EXPECT_NEAR(batch_results[i].getProbability(value),
                        sequential_results[i].getProbability(value), 1e-12)
                << "Sequential vs parallel probability mismatch for dataset " << i << " at value "
                << value;
        }
    }

    // Test 3: Edge cases
    std::cout << "  Testing edge cases...\n";

    // Empty datasets vector
    std::vector<std::vector<double>> empty_datasets;
    std::vector<DiscreteDistribution> empty_results;
    DiscreteDistribution::parallelBatchFit(empty_datasets, empty_results);
    EXPECT_TRUE(empty_results.empty());

    // Single dataset
    std::vector<std::vector<double>> single_dataset = {datasets[0]};
    std::vector<DiscreteDistribution> single_result(1);
    DiscreteDistribution::parallelBatchFit(single_dataset, single_result);

    int batch_lower = static_cast<int>(batch_results[0].getSupportLowerBound());
    int batch_upper = static_cast<int>(batch_results[0].getSupportUpperBound());
    int single_lower = static_cast<int>(single_result[0].getSupportLowerBound());
    int single_upper = static_cast<int>(single_result[0].getSupportUpperBound());
    EXPECT_EQ(batch_lower, single_lower);
    EXPECT_EQ(batch_upper, single_upper);
    for (int value = batch_lower; value <= batch_upper; ++value) {
        EXPECT_NEAR(single_result[0].getProbability(value), batch_results[0].getProbability(value),
                    1e-12)
            << "Single dataset result mismatch at value " << value;
    }

    // Results vector auto-sizing
    std::vector<DiscreteDistribution> auto_sized_results;
    DiscreteDistribution::parallelBatchFit(datasets, auto_sized_results);
    EXPECT_EQ(auto_sized_results.size(), datasets.size());

    std::cout << "  ✓ Edge cases handled correctly\n";

    // Test 4: Thread safety with concurrent calls
    std::cout << "  Testing thread safety...\n";

    const int num_threads = 4;
    std::vector<std::thread> threads;
    std::vector<std::vector<DiscreteDistribution>> concurrent_results(num_threads);

    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            concurrent_results[static_cast<size_t>(t)].resize(datasets.size());
            DiscreteDistribution::parallelBatchFit(datasets,
                                                   concurrent_results[static_cast<size_t>(t)]);
        });
    }

    for (auto& thread : threads) {
        thread.join();
    }

    // Verify all concurrent results match
    for (int t = 0; t < num_threads; ++t) {
        for (size_t i = 0; i < datasets.size(); ++i) {
            int thread_lower = static_cast<int>(
                concurrent_results[static_cast<size_t>(t)][i].getSupportLowerBound());
            int thread_upper = static_cast<int>(
                concurrent_results[static_cast<size_t>(t)][i].getSupportUpperBound());
            int expected_lower = static_cast<int>(batch_results[i].getSupportLowerBound());
            int expected_upper = static_cast<int>(batch_results[i].getSupportUpperBound());

            EXPECT_EQ(thread_lower, expected_lower)
                << "Thread " << t << " lower bound mismatch for dataset " << i;
            EXPECT_EQ(thread_upper, expected_upper)
                << "Thread " << t << " upper bound mismatch for dataset " << i;

            for (int value = expected_lower; value <= expected_upper; ++value) {
                EXPECT_NEAR(concurrent_results[static_cast<size_t>(t)][i].getProbability(value),
                            batch_results[i].getProbability(value), 1e-10)
                    << "Thread " << t << " probability mismatch for dataset " << i << " at value "
                    << value;
            }
        }
    }

    std::cout << "  ✓ Thread safety verified\n";
}

//==============================================================================
// NUMERICAL STABILITY AND EDGE CASES
//==============================================================================

TEST_F(DiscreteEnhancedTest, NumericalStabilityAndEdgeCases) {
    auto dice = stats::DiscreteDistribution::create(1, 6).unwrap();

    fixtures::EdgeCaseTester<DiscreteDistribution>::testExtremeValues(dice, "Discrete");
    fixtures::EdgeCaseTester<DiscreteDistribution>::testEmptyBatchOperations(dice, "Discrete");
}

// A value the distribution cannot give is evidence against it; a NaN leaves the answer unknown.
// Both were dropped before counting, so half the data outside the support gave p = 1.
TEST_F(DiscreteEnhancedTest, ChiSquaredCountsEveryObservation) {
    const auto die = DiscreteDistribution::create(1, 6).unwrap();
    std::vector<double> fair;
    for (int i = 0; i < 60; ++i)
        fair.push_back(1 + i % 6);
    const auto with = [&](double x) {
        std::vector<double> data = fair;
        data.push_back(x);
        return data;
    };
    const auto gof = [&](const std::vector<double>& data) {
        return DiscreteDistribution::chiSquaredGoodnessOfFitTest(data, die, 0.05);
    };
    const auto uniformity = [](const std::vector<double>& data) {
        return DiscreteDistribution::discreteUniformityTest(data, 0.05);
    };
    constexpr double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    EXPECT_EQ(gof(fair), std::make_tuple(0.0, 1.0, false));
    EXPECT_EQ(uniformity(fair), std::make_tuple(0.0, 1.0, false));
    // Eleven 1s, ten of each other face: 5 (1/6)^2 + (5/6)^2 over 61/6.
    EXPECT_NEAR(std::get<0>(gof(with(1.0))), 5.0 / 61.0, 1e-14);
    EXPECT_NEAR(std::get<0>(uniformity(with(1.0))), 5.0 / 61.0, 1e-14);

    for (double outside : {0.0, 7.0, 1e10, inf, -inf})
        EXPECT_EQ(gof(with(outside)), std::make_tuple(inf, 0.0, true)) << outside;
    for (double noInt : {1e10, inf, -inf})
        EXPECT_EQ(uniformity(with(noInt)), std::make_tuple(inf, 0.0, true)) << noInt;
    for (const auto& [chi2, p, reject] : {gof(with(nan)), uniformity(with(nan))}) {
        EXPECT_TRUE(std::isnan(chi2));
        EXPECT_TRUE(std::isnan(p));
        EXPECT_FALSE(reject);
    }
    // Values are rounded, as the probability function rounds them.
    EXPECT_EQ(gof(with(1.25)), gof(with(1.0)));
    EXPECT_EQ(uniformity(with(1.25)), uniformity(with(1.0)));
}

TEST_F(DiscreteEnhancedTest, AllOutcomes) {
    EXPECT_EQ(DiscreteDistribution::create(-2, 2).unwrap().getAllOutcomes(),
              (std::vector<int>{-2, -1, 0, 1, 2}));
    // Refused above a million; the class itself refuses ranges that overflow int.
    EXPECT_THROW((void)DiscreteDistribution::create(0, 1000000).unwrap().getAllOutcomes(),
                 std::runtime_error);
    EXPECT_THROW((void)DiscreteDistribution::create(0, 2147483646).unwrap().getAllOutcomes(),
                 std::runtime_error);
    EXPECT_TRUE(DiscreteDistribution::create(-2147483647, 2147483646).isError());
}

}  // namespace stats

#ifdef _MSC_VER
    #pragma warning(pop)
#endif

//==============================================================================
// DistTraits specialization for stats::DiscreteDistribution
//==============================================================================
template <>
struct stats::tests::DistTraits<stats::DiscreteDistribution> : stats::tests::DistTraitsDefaults {
    static stats::DiscreteDistribution make() {
        return stats::DiscreteDistribution::create(1, 6).unwrap();
    }
    static std::vector<double> domain() { return {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}; }
    static double batch_lo() { return 1.0; }
    static double batch_hi() { return 6.5; }
    static constexpr bool is_discrete = true;
    static std::vector<std::function<bool()>> invalid_creators() {
        return {
            [] { return stats::DiscreteDistribution::create(5, 3).isError(); },
        };
    }
};

INSTANTIATE_TYPED_TEST_SUITE_P(Discrete, DistributionEnhancedTest,
                               ::testing::Types<stats::DiscreteDistribution>);
