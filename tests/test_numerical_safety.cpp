// Comprehensive Numerical Safety Test Suite
// Consolidates tests for core/safety.h and core/log_space_ops.h
// Provides unified testing of all numerical safety mechanisms

#include "libstats/core/constants.h"
#include "libstats/core/log_space_ops.h"
#include "libstats/core/math_utils.h"
#include "libstats/core/safety.h"

// Standard library includes
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace stats;
using namespace stats::detail;
using namespace std;

// Test configuration
;

// Test statistics
struct TestStats {
    void record(bool success, const std::string& test_name) { EXPECT_TRUE(success) << test_name; }
    void print_summary([[maybe_unused]] const std::string& category) {}
};

// Helper functions
template <typename T>
bool approx_equal(T a, T b, T epsilon = 1e-10) {
    if (std::isnan(a) && std::isnan(b))
        return true;
    if (std::isinf(a) && std::isinf(b))
        return (a > 0) == (b > 0);
    return std::abs(a - b) < epsilon;
}

// Reference implementations for validation
double reference_log_sum_exp(double log_a, double log_b) {
    if (std::isinf(log_a) && log_a < 0)
        return log_b;
    if (std::isinf(log_b) && log_b < 0)
        return log_a;

    double max_val = std::max(log_a, log_b);
    return max_val + std::log(std::exp(log_a - max_val) + std::exp(log_b - max_val));
}

//==============================================================================
// SCALAR SAFETY FUNCTION TESTS
//==============================================================================

void test_scalar_safety() {
    cout << "\n=== Testing Scalar Safety Functions ===" << endl;
    TestStats stats;

    // Test safe_log
    {
        stats.record(approx_equal(safe_log(1.0), 0.0, 1e-10), "safe_log(1.0) == 0.0");
        stats.record(approx_equal(safe_log(2.718281828), 1.0, 1e-6), "safe_log(e) == 1.0");
        stats.record(safe_log(10.0) > 0.0, "safe_log(10.0) > 0.0");
        stats.record(safe_log(0.0) == MIN_LOG_PROBABILITY,
                     "safe_log(0.0) returns MIN_LOG_PROBABILITY");
        stats.record(safe_log(-1.0) == MIN_LOG_PROBABILITY,
                     "safe_log(-1.0) returns MIN_LOG_PROBABILITY");
        stats.record(isnan(safe_log(numeric_limits<double>::quiet_NaN())), "safe_log(NaN) is NaN");
        // N-1 fix: safe_log(+inf) now returns +inf (correct) not DBL_MAX.
        stats.record(std::isinf(safe_log(numeric_limits<double>::infinity())) &&
                         safe_log(numeric_limits<double>::infinity()) > 0,
                     "safe_log(inf) returns +inf");
    }

    // Test safe_exp
    {
        stats.record(approx_equal(safe_exp(0.0), 1.0, 1e-10), "safe_exp(0.0) == 1.0");
        stats.record(approx_equal(safe_exp(1.0), 2.718281828, 1e-6), "safe_exp(1.0) == e");
        stats.record(safe_exp(2.0) > 0.0, "safe_exp(2.0) > 0.0");
        stats.record(isnan(safe_exp(numeric_limits<double>::quiet_NaN())), "safe_exp(NaN) is NaN");
        // N-2 fix: safe_exp underflow now returns 0.0 (correct IEEE 754) not MIN_PROBABILITY.
        stats.record(safe_exp(-1000.0) == 0.0,
                     "safe_exp(-1000.0) returns 0.0 (correct IEEE 754 underflow)");
        stats.record(safe_exp(800.0) == numeric_limits<double>::max(),
                     "safe_exp(800.0) returns max()");
    }

    // Test safe_sqrt
    {
        stats.record(approx_equal(safe_sqrt(0.0), 0.0, 1e-10), "safe_sqrt(0.0) == 0.0");
        stats.record(approx_equal(safe_sqrt(1.0), 1.0, 1e-10), "safe_sqrt(1.0) == 1.0");
        stats.record(approx_equal(safe_sqrt(4.0), 2.0, 1e-10), "safe_sqrt(4.0) == 2.0");
        stats.record(approx_equal(safe_sqrt(9.0), 3.0, 1e-10), "safe_sqrt(9.0) == 3.0");
        stats.record(safe_sqrt(-1.0) == 0.0, "safe_sqrt(-1.0) returns 0.0");
        stats.record(isnan(safe_sqrt(numeric_limits<double>::quiet_NaN())),
                     "safe_sqrt(NaN) is NaN");
        stats.record(safe_sqrt(numeric_limits<double>::infinity()) == numeric_limits<double>::max(),
                     "safe_sqrt(inf) returns max()");
    }

    // Test clamp_probability
    {
        stats.record(approx_equal(clamp_probability(0.5), 0.5, 1e-10),
                     "clamp_probability(0.5) == 0.5");
        stats.record(clamp_probability(0.0) == MIN_PROBABILITY,
                     "clamp_probability(0.0) == MIN_PROBABILITY");
        stats.record(clamp_probability(1.0) == MAX_PROBABILITY,
                     "clamp_probability(1.0) == MAX_PROBABILITY");
        stats.record(clamp_probability(-0.5) == MIN_PROBABILITY,
                     "clamp_probability(-0.5) clamps to MIN");
        stats.record(clamp_probability(1.5) == MAX_PROBABILITY,
                     "clamp_probability(1.5) clamps to MAX");
        stats.record(isnan(clamp_probability(numeric_limits<double>::quiet_NaN())),
                     "clamp_probability(NaN) is NaN");
    }

    // Test clamp_log_probability
    {
        stats.record(approx_equal(clamp_log_probability(-0.5), -0.5, 1e-10),
                     "clamp_log_probability(-0.5) == -0.5");
        stats.record(approx_equal(clamp_log_probability(0.0), MAX_LOG_PROBABILITY, 1e-10),
                     "clamp_log_probability(0.0) == MAX_LOG_PROBABILITY");
        stats.record(clamp_log_probability(0.5) == MAX_LOG_PROBABILITY,
                     "clamp_log_probability(0.5) clamps to MAX");
        stats.record(clamp_log_probability(-1000.0) == -1000.0,
                     "clamp_log_probability(-1000.0) unchanged");
        stats.record(clamp_log_probability(MIN_LOG_PROBABILITY - 1.0) == MIN_LOG_PROBABILITY,
                     "clamp_log_probability underflow clamps to MIN");
    }

    stats.print_summary("Scalar Safety");
}

//==============================================================================
// VECTORIZED SAFETY FUNCTION TESTS
//==============================================================================

void test_vector_safety() {
    cout << "\n=== Testing Vectorized Safety Functions ===" << endl;
    TestStats stats;

    // Test threshold functions
    {
        stats.record(vectorized_safety_threshold() > 0, "vectorized_safety_threshold() > 0");
        stats.record(vectorized_safety_threshold() == 32, "vectorized_safety_threshold() == 32");
        stats.record(!should_use_vectorized_safety(10),
                     "should_use_vectorized_safety(10) == false");
        stats.record(should_use_vectorized_safety(100),
                     "should_use_vectorized_safety(100) == true");
    }

    // Test vector_safe_log
    {
        vector<double> input = {1.0, 2.718281828, 0.0, -1.0, numeric_limits<double>::quiet_NaN()};
        vector<double> output(input.size());

        vector_safe_log(input, output);

        stats.record(approx_equal(output[0], 0.0, 1e-10), "vector_safe_log[0] == 0.0");
        stats.record(approx_equal(output[1], 1.0, 1e-6), "vector_safe_log[1] == 1.0");
        stats.record(output[2] == MIN_LOG_PROBABILITY, "vector_safe_log handles 0.0");
        stats.record(output[3] == MIN_LOG_PROBABILITY, "vector_safe_log handles negative");
        stats.record(isnan(output[4]), "vector_safe_log handles NaN");
    }

    // Test vector_safe_exp
    {
        vector<double> input = {0.0, 1.0, -1000.0, 800.0, numeric_limits<double>::quiet_NaN()};
        vector<double> output(input.size());

        vector_safe_exp(input, output);

        stats.record(approx_equal(output[0], 1.0, 1e-10), "vector_safe_exp[0] == 1.0");
        stats.record(approx_equal(output[1], 2.718281828, 1e-6), "vector_safe_exp[1] == e");
        // N-2 fix: underflow returns 0.0, not MIN_PROBABILITY.
        stats.record(output[2] == 0.0, "vector_safe_exp handles underflow (0.0)");
        stats.record(output[3] == numeric_limits<double>::max(),
                     "vector_safe_exp handles overflow");
        stats.record(isnan(output[4]), "vector_safe_exp handles NaN");
    }

    // Test vector_safe_sqrt
    {
        vector<double> input = {0.0, 1.0, 4.0, 9.0, -1.0, numeric_limits<double>::quiet_NaN()};
        vector<double> output(input.size());

        vector_safe_sqrt(input, output);

        stats.record(approx_equal(output[0], 0.0, 1e-10), "vector_safe_sqrt[0] == 0.0");
        stats.record(approx_equal(output[1], 1.0, 1e-10), "vector_safe_sqrt[1] == 1.0");
        stats.record(approx_equal(output[2], 2.0, 1e-10), "vector_safe_sqrt[2] == 2.0");
        stats.record(approx_equal(output[3], 3.0, 1e-10), "vector_safe_sqrt[3] == 3.0");
        stats.record(output[4] == 0.0, "vector_safe_sqrt handles negative");
        stats.record(isnan(output[5]), "vector_safe_sqrt handles NaN");
    }

    // Test large array consistency
    if (false) {
        cout << "  Testing large array consistency..." << endl;
    }
    {
        const size_t size = 1000;
        vector<double> input(size);
        vector<double> vec_output(size);

        // Fill with random values
        mt19937 rng(42);
        uniform_real_distribution<> dist(-100, 100);
        for (auto& val : input)
            val = dist(rng);

        // Test vector_safe_log consistency
        vector_safe_log(input, vec_output);
        bool consistent = true;
        for (size_t i = 0; i < size; ++i) {
            if (!approx_equal(vec_output[i], safe_log(input[i]), 1e-10)) {
                consistent = false;
                break;
            }
        }
        stats.record(consistent, "vector_safe_log consistent with scalar (1000 elements)");

        // Test vector_safe_exp consistency
        vector_safe_exp(input, vec_output);
        consistent = true;
        for (size_t i = 0; i < size; ++i) {
            if (!approx_equal(vec_output[i], safe_exp(input[i]), 1e-10)) {
                consistent = false;
                break;
            }
        }
        stats.record(consistent, "vector_safe_exp consistent with scalar (1000 elements)");
    }

    stats.print_summary("Vectorized Safety");
}

//==============================================================================
// LOG-SPACE OPERATIONS TESTS
//==============================================================================

void test_log_space_operations() {
    cout << "\n=== Testing Log-Space Operations ===" << endl;
    TestStats stats;

    // Test basic logSumExp
    {
        double result = LogSpaceOps::logSumExp(log(2.0), log(3.0));
        double expected = log(5.0);
        stats.record(approx_equal(result, expected, 1e-9), "logSumExp(log(2), log(3)) == log(5)");

        result = LogSpaceOps::logSumExp(LogSpaceOps::LOG_ZERO, log(5.0));
        expected = log(5.0);
        stats.record(approx_equal(result, expected), "logSumExp(LOG_ZERO, log(5)) == log(5)");

        result = LogSpaceOps::logSumExp(LogSpaceOps::LOG_ZERO, LogSpaceOps::LOG_ZERO);
        stats.record(result == LogSpaceOps::LOG_ZERO, "logSumExp(LOG_ZERO, LOG_ZERO) == LOG_ZERO");
    }

    // Test logSumExpArray
    {
        vector<double> log_values = {log(1.0), log(2.0), log(3.0)};
        double result = LogSpaceOps::logSumExpArray(log_values.data(), log_values.size());
        double expected = log(6.0);
        stats.record(approx_equal(result, expected, 1e-9),
                     "logSumExpArray([log(1), log(2), log(3)]) == log(6)");

        // Test with LOG_ZERO values
        log_values = {LogSpaceOps::LOG_ZERO, log(5.0), LogSpaceOps::LOG_ZERO, log(3.0)};
        result = LogSpaceOps::logSumExpArray(log_values.data(), log_values.size());
        expected = log(8.0);
        stats.record(approx_equal(result, expected, 1e-9), "logSumExpArray with LOG_ZERO values");

        // Test empty array
        result = LogSpaceOps::logSumExpArray(nullptr, 0);
        stats.record(result == LogSpaceOps::LOG_ZERO, "logSumExpArray handles empty array");
    }

    // Test helper functions
    {
        stats.record(LogSpaceOps::isLogZero(LogSpaceOps::LOG_ZERO), "isLogZero(LOG_ZERO) == true");
        stats.record(!LogSpaceOps::isLogZero(numeric_limits<double>::quiet_NaN()),
                     "isLogZero(NaN) == false");
        stats.record(!LogSpaceOps::isLogZero(0.0), "isLogZero(0.0) == false");

        double pos_result = LogSpaceOps::safeLog(2.718281828);
        double zero_result = LogSpaceOps::safeLog(0.0);
        double neg_result = LogSpaceOps::safeLog(-1.0);

        stats.record(approx_equal(pos_result, 1.0, 1e-6), "safeLog(e) ≈ 1.0");
        stats.record(zero_result == LogSpaceOps::LOG_ZERO, "safeLog(0.0) == LOG_ZERO");
        stats.record(neg_result == LogSpaceOps::LOG_ZERO, "safeLog(-1.0) == LOG_ZERO");
    }

    // Test matrix operations
    {
        vector<double> prob_matrix = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
        vector<double> log_matrix(6);

        LogSpaceOps::precomputeLogMatrix(prob_matrix.data(), log_matrix.data(), 2, 3);

        bool correct = true;
        for (size_t i = 0; i < 6; ++i) {
            if (!approx_equal(log_matrix[i], log(prob_matrix[i]), 1e-10)) {
                correct = false;
                break;
            }
        }
        stats.record(correct, "precomputeLogMatrix correctness");

        // Test matrix-vector multiply
        vector<double> log_mat = {log(0.3), log(0.7), log(0.6), log(0.4)};
        vector<double> log_vec = {log(0.2), log(0.8)};
        vector<double> result(2);

        LogSpaceOps::logMatrixVectorMultiply(log_mat.data(), log_vec.data(), result.data(), 2, 2);

        // Expected: result[0] = log(0.3*0.2 + 0.7*0.8) = log(0.62)
        //           result[1] = log(0.6*0.2 + 0.4*0.8) = log(0.44)
        vector<double> expected = {log(0.62), log(0.44)};
        correct = true;
        for (size_t i = 0; i < 2; ++i) {
            if (!approx_equal(result[i], expected[i], 1e-9)) {
                correct = false;
                break;
            }
        }
        stats.record(correct, "logMatrixVectorMultiply correctness");
    }

    stats.print_summary("Log-Space Operations");
}

//==============================================================================
// EDGE CASES TESTS
//==============================================================================

void test_edge_cases() {
    cout << "\n=== Testing Edge Cases ===" << endl;
    TestStats stats;

    // Test extreme values in safety functions
    {
        double inf = numeric_limits<double>::infinity();
        double ninf = -numeric_limits<double>::infinity();
        double nan = numeric_limits<double>::quiet_NaN();
        double max_val = numeric_limits<double>::max();
        double denorm = numeric_limits<double>::denorm_min();

        // safe_log edge cases
        // N-1 fix: safe_log(+inf) returns +inf, not DBL_MAX.
        stats.record(std::isinf(safe_log(inf)) && safe_log(inf) > 0, "safe_log(inf) == +inf");
        stats.record(safe_log(ninf) == MIN_LOG_PROBABILITY, "safe_log(-inf) == MIN_LOG");
        stats.record(isnan(safe_log(nan)), "safe_log(NaN) is NaN");
        stats.record(safe_log(denorm) < 0, "safe_log(denorm) < 0");

        // safe_exp edge cases
        stats.record(safe_exp(inf) == max_val, "safe_exp(inf) == max");
        // N-2 fix: underflow returns 0.0, not MIN_PROBABILITY.
        stats.record(safe_exp(ninf) == 0.0, "safe_exp(-inf) == 0.0 (IEEE 754 underflow)");
        stats.record(isnan(safe_exp(nan)), "safe_exp(NaN) is NaN");

        // safe_sqrt edge cases
        stats.record(safe_sqrt(inf) == max_val, "safe_sqrt(inf) == max");
        stats.record(safe_sqrt(ninf) == 0.0, "safe_sqrt(-inf) == 0");
        stats.record(isnan(safe_sqrt(nan)), "safe_sqrt(NaN) is NaN");
    }

    // Test log-space edge cases
    {
        double large_val = 100.0;
        double small_val = -100.0;
        double result = LogSpaceOps::logSumExp(large_val, small_val);
        stats.record(approx_equal(result, large_val, 1e-10), "logSumExp with large difference");

        result = LogSpaceOps::logSumExp(numeric_limits<double>::quiet_NaN(), log(5.0));
        stats.record(isnan(result), "logSumExp(NaN, log(5)) is NaN");

        result = LogSpaceOps::logSumExp(numeric_limits<double>::infinity(), log(5.0));
        stats.record(isinf(result) && result > 0, "logSumExp handles positive infinity");

        vector<double> all_zeros(10, LogSpaceOps::LOG_ZERO);
        result = LogSpaceOps::logSumExpArray(all_zeros.data(), all_zeros.size());
        stats.record(result == LogSpaceOps::LOG_ZERO, "logSumExpArray with all LOG_ZERO");
    }

    // Test boundary conditions
    {
        // Test clamping at exact boundaries
        stats.record(clamp_probability(MIN_PROBABILITY) == MIN_PROBABILITY,
                     "clamp_probability at MIN boundary");
        stats.record(clamp_probability(MAX_PROBABILITY) == MAX_PROBABILITY,
                     "clamp_probability at MAX boundary");
        stats.record(clamp_log_probability(MIN_LOG_PROBABILITY) == MIN_LOG_PROBABILITY,
                     "clamp_log_probability at MIN boundary");
        stats.record(clamp_log_probability(MAX_LOG_PROBABILITY) == MAX_LOG_PROBABILITY,
                     "clamp_log_probability at MAX boundary");
    }

    stats.print_summary("Edge Cases");
}

//==============================================================================
// PRECISION, SPECIAL VALUES, LARGE ARRAYS
//==============================================================================

void test_precision() {
    mt19937 rng(42);
    uniform_real_distribution<> dist(-50, 10);
    for (int i = 0; i < 1000; ++i) {
        const double a = dist(rng);
        const double b = dist(rng);
        EXPECT_NEAR(LogSpaceOps::logSumExp(a, b), reference_log_sum_exp(a, b), 1e-13)
            << a << ", " << b;
    }
    // In range the safe functions are the plain ones.
    for (double v : {1e-300, 0.5, 1.0, 2.0, M_E, 10.0, 1e300}) {
        EXPECT_EQ(safe_log(v), std::log(v)) << v;
        EXPECT_EQ(safe_sqrt(v), std::sqrt(v)) << v;
    }
    for (double v : {-700.0, -1.0, 0.0, 0.5, 2.0, 699.0})
        EXPECT_EQ(safe_exp(v), std::exp(v)) << v;
}

bool same_or_both_nan(double a, double b) {
    return a == b || (isnan(a) && isnan(b));
}

// A NaN stays a NaN; the helpers clamp everything else.
void test_helpers_propagate_nan() {
    const double nan = numeric_limits<double>::quiet_NaN();
    const double inf = numeric_limits<double>::infinity();
    EXPECT_TRUE(isnan(safe_log(nan)));
    EXPECT_TRUE(isnan(safe_exp(nan)));
    EXPECT_TRUE(isnan(safe_sqrt(nan)));
    EXPECT_TRUE(isnan(clamp_probability(nan)));
    EXPECT_TRUE(isnan(clamp_log_probability(nan)));
    EXPECT_FALSE(LogSpaceOps::isLogZero(nan));

    EXPECT_EQ(safe_log(0.0), MIN_LOG_PROBABILITY);
    EXPECT_EQ(safe_log(-1.0), MIN_LOG_PROBABILITY);
    EXPECT_EQ(safe_exp(-inf), 0.0);
    EXPECT_EQ(safe_exp(inf), numeric_limits<double>::max());
    EXPECT_EQ(safe_sqrt(-1.0), 0.0);
    EXPECT_EQ(clamp_probability(-inf), MIN_PROBABILITY);
    EXPECT_EQ(clamp_probability(inf), MAX_PROBABILITY);
    EXPECT_EQ(clamp_log_probability(-inf), MIN_LOG_PROBABILITY);
    EXPECT_EQ(clamp_log_probability(inf), MAX_LOG_PROBABILITY);

    // The NaN at each place: the largest element is found by comparing, which a NaN defeats.
    for (size_t at = 0; at < 5; ++at) {
        vector<double> v = {-1.0, -2.0, -0.5, -3.0, -1.5};
        const vector<double> weights(5, -1.0);
        v[at] = nan;
        EXPECT_TRUE(isnan(log_sum_exp(v))) << at << ": " << log_sum_exp(v);
        EXPECT_TRUE(isnan(log_weighted_average(v, weights))) << at;
        EXPECT_TRUE(isnan(log_weighted_average(weights, v))) << at;
    }
    EXPECT_EQ(log_sum_exp(vector<double>(3, -inf)), MIN_LOG_PROBABILITY);

    EXPECT_TRUE(isnan(clamp_safe(nan, 1.0, 2.0)));
    EXPECT_EQ(clamp_safe(0.0, 1.0, 2.0), 1.0);
    EXPECT_EQ(clamp_safe(inf, 1.0, 2.0), 2.0);
    EXPECT_TRUE(isnan(safe_divide(1.0, nan, 7.0)));
    EXPECT_TRUE(isnan(safe_divide(nan, 0.0, 7.0)));
    EXPECT_EQ(safe_divide(1.0, 0.0, 7.0), 7.0);
    EXPECT_EQ(safe_divide(1.0, 4.0, 7.0), 0.25);

    // Two equal infinities: their difference is NaN, their log-sum is not.
    EXPECT_EQ(log_sum_exp(-inf, -inf), -inf);
    EXPECT_EQ(log_sum_exp(inf, inf), inf);
    EXPECT_EQ(log_sum_exp(-inf, 0.5), 0.5);
    EXPECT_EQ(log_sum_exp(inf, -inf), inf);
    EXPECT_DOUBLE_EQ(log_sum_exp(0.5, 0.5), 0.5 + LN2);
    EXPECT_TRUE(isnan(log_sum_exp(nan, 0.5)) && isnan(log_sum_exp(0.5, nan)));
}

// The edge values at every position of an array long enough for the vector path, where the small
// arrays above never go. The vector functions must give what their scalar forms give.
void test_special_values_in_long_arrays() {
    const double inf = numeric_limits<double>::infinity();
    const double nan = numeric_limits<double>::quiet_NaN();
    const vector<double> special = {0.0,
                                    -0.0,
                                    -1.0,
                                    nan,
                                    inf,
                                    -inf,
                                    numeric_limits<double>::max(),
                                    -numeric_limits<double>::max()};
    const size_t size = vectorized_safety_threshold() + 5;
    for (double edge : special) {
        for (size_t at = 0; at < size; ++at) {
            vector<double> in(size, 0.75), out(size);
            in[at] = edge;
            vector_safe_log(in, out);
            EXPECT_TRUE(same_or_both_nan(out[at], safe_log(edge)))
                << "log of " << edge << " at " << at;
            vector_safe_exp(in, out);
            EXPECT_TRUE(same_or_both_nan(out[at], safe_exp(edge)))
                << "exp of " << edge << " at " << at;
            vector_safe_sqrt(in, out);
            EXPECT_TRUE(same_or_both_nan(out[at], safe_sqrt(edge)))
                << "sqrt of " << edge << " at " << at;
            vector_clamp_probability(in, out);
            EXPECT_TRUE(same_or_both_nan(out[at], clamp_probability(edge)))
                << "clamp of " << edge << " at " << at;
            vector_clamp_log_probability(in, out);
            EXPECT_TRUE(same_or_both_nan(out[at], clamp_log_probability(edge)))
                << "log clamp of " << edge;
        }
    }

    // log of a probability matrix: 0, and a negative entry, are log-zero on both paths.
    vector<double> prob(40, 0.25), log_matrix(40);
    prob[3] = 0.0;
    prob[21] = -0.5;
    LogSpaceOps::precomputeLogMatrix(prob.data(), log_matrix.data(), 5, 8);
    for (size_t i = 0; i < prob.size(); ++i) {
        if (i == 3 || i == 21)
            EXPECT_EQ(log_matrix[i], LogSpaceOps::LOG_ZERO) << i;
        else
            EXPECT_NEAR(log_matrix[i], std::log(0.25), 1e-15) << i;
    }
}

// The pair, the array and both matrix forms are one sum, so they agree on the special values: a NaN
// gives NaN, and +inf wins over everything else.
void test_log_sums_agree_on_special_values() {
    const double inf = numeric_limits<double>::infinity();
    const double nan = numeric_limits<double>::quiet_NaN();
    const auto same = [](double a, double b) { return a == b || (isnan(a) && isnan(b)); };
    for (double a : {nan, inf, -inf, 0.5}) {
        for (double b : {nan, inf, -inf, 0.5}) {
            const double want = isnan(a) || isnan(b)   ? nan
                                : a == inf || b == inf ? inf
                                : a == -inf            ? b
                                : b == -inf            ? a
                                                       : 0.5 + LN2;
            const double pair[2] = {a, b};
            const double zero[2] = {0.0, 0.0};
            double row = 0.0, column = 0.0;
            LogSpaceOps::logMatrixVectorMultiply(pair, zero, &row, 1, 2);
            LogSpaceOps::logMatrixVectorMultiplyTransposed(pair, zero, &column, 2, 1);
            EXPECT_TRUE(same(LogSpaceOps::logSumExp(a, b), want)) << a << ", " << b;
            EXPECT_TRUE(same(LogSpaceOps::logSumExpArray(pair, 2), want)) << a << ", " << b;
            EXPECT_TRUE(same(row, want)) << a << ", " << b << ": " << row;
            EXPECT_TRUE(same(column, want)) << a << ", " << b << ": " << column;
        }
    }
}

// Zero and below are log-zero, a NaN stays a NaN, at every size (scalar and vector path) and in
// place.
void test_log_matrix_special_values() {
    const double inf = numeric_limits<double>::infinity();
    const double nan = numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(isnan(LogSpaceOps::safeLog(nan)));
    EXPECT_EQ(LogSpaceOps::safeLog(inf), inf);
    const double values[] = {0.25, nan, 0.0, -0.5, 1.0, -0.0, inf};
    for (size_t n : {1, 2, 3, 5, 7, 8, 9, 16, 31, 40, 1000, 1027}) {
        vector<double> prob(n), separate(n);
        for (size_t i = 0; i < n; ++i)
            prob[i] = values[(i + n) % 7];
        vector<double> in_place = prob;
        LogSpaceOps::precomputeLogMatrix(prob.data(), separate.data(), 1, n);
        LogSpaceOps::precomputeLogMatrix(in_place.data(), in_place.data(), 1, n);
        for (size_t i = 0; i < n; ++i) {
            for (double got : {separate[i], in_place[i]}) {
                if (isnan(prob[i]))
                    EXPECT_TRUE(isnan(got)) << "size " << n << ", at " << i << ": " << got;
                else if (prob[i] <= 0.0)
                    EXPECT_EQ(got, LogSpaceOps::LOG_ZERO) << "size " << n << ", at " << i;
                else
                    EXPECT_DOUBLE_EQ(got, std::log(prob[i])) << "size " << n << ", at " << i;
            }
        }
    }
}

void test_large_arrays() {
    mt19937 rng(42);
    uniform_real_distribution<> dist(-5, 5);
    for (size_t size : {size_t{255}, size_t{1000}, size_t{10000}, size_t{100000}}) {
        vector<double> v(size);
        double sum = 0.0;
        for (auto& x : v) {
            x = dist(rng);
            sum += std::exp(x);  // no overflow: the plain sum is the reference
        }
        EXPECT_NEAR(LogSpaceOps::logSumExpArray(v.data(), size), std::log(sum), 1e-12) << size;
    }
}

//==============================================================================
// TEST CASES
//==============================================================================

TEST(NumericalSafety, ScalarSafety) {
    test_scalar_safety();
}
TEST(NumericalSafety, VectorSafety) {
    test_vector_safety();
}
TEST(NumericalSafety, LogSpaceOperations) {
    test_log_space_operations();
}
TEST(NumericalSafety, EdgeCases) {
    test_edge_cases();
}
TEST(NumericalSafety, Precision) {
    test_precision();
}
TEST(NumericalSafety, SpecialValuesInLongArrays) {
    test_special_values_in_long_arrays();
}
TEST(NumericalSafety, LogSumsAgreeOnSpecialValues) {
    test_log_sums_agree_on_special_values();
}
TEST(NumericalSafety, LogMatrixSpecialValues) {
    test_log_matrix_special_values();
}
TEST(NumericalSafety, HelpersPropagateNaN) {
    test_helpers_propagate_nan();
}
TEST(NumericalSafety, LargeArrays) {
    test_large_arrays();
}
