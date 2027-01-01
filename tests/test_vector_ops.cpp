/**
 * @file test_vector_ops.cpp
 * @brief The dispatched VectorOps entry points against scalar references, at every tail length.
 *
 * Each size from 0 to 67 covers every whole-vector and tail split of every tier, and each call
 * starts one element past an aligned address and must leave the elements around its output alone.
 * The arithmetic operations round once, so they must match bit for bit. The tests it replaces
 * (test_simd_comprehensive) printed FAILED and exited 0.
 *
 * Elsewhere: cos and sin in test_trig_ulp_gates, log1p and expm1 in test_vector_log1p and
 * test_vector_expm1, and the edge values of exp and log in test_batch_math_regressions.
 */

#include "libstats/platform/simd.h"

#include <cmath>
#include <cstddef>
#include <functional>
#include <gtest/gtest.h>
#include <string>
#include <vector>

namespace {
using stats::arch::simd::VectorOps;

std::vector<std::size_t> sizes() {
    std::vector<std::size_t> s;
    for (std::size_t n = 0; n <= 67; ++n)
        s.push_back(n);
    s.insert(s.end(), {100, 255, 256, 257, 1000, 1027});
    return s;
}

constexpr double kGuard = -12345.678;

// Runs `op(out, n)` on a guarded buffer and compares out[i] with want(i), to `tol` relative.
void check(const std::string& name, std::size_t n, double tol,
           const std::function<void(double*, std::size_t)>& op,
           const std::function<double(std::size_t)>& want) {
    std::vector<double> buffer(n + 9, kGuard);
    op(buffer.data() + 1, n);
    EXPECT_EQ(buffer[0], kGuard) << name << " wrote before its output, size " << n;
    for (std::size_t i = n + 1; i < buffer.size(); ++i)
        ASSERT_EQ(buffer[i], kGuard) << name << " wrote past its output, size " << n;
    for (std::size_t i = 0; i < n; ++i) {
        const double w = want(i);
        // Written so that a NaN fails.
        ASSERT_TRUE(std::fabs(buffer[i + 1] - w) <= tol * std::fabs(w))
            << name << ", size " << n << ", element " << i << ": " << buffer[i + 1] << ", want "
            << w;
    }
}

// Inexact sums and products of both signs: x[0] is the element before the operand.
std::vector<double> operand(std::size_t n, double scale, double shift) {
    std::vector<double> v(n + 1);
    for (std::size_t i = 0; i <= n; ++i)
        v[i] = scale * std::sin(1.7 * static_cast<double>(i) + shift);
    return v;
}
}  // namespace

TEST(VectorOps, ArithmeticIsExact) {
    const double k = 3.14159;
    for (std::size_t n : sizes()) {
        const auto av = operand(n, 1e3, 0.3);
        const auto bv = operand(n, 0.7, 1.1);
        const double* a = av.data() + 1;
        const double* b = bv.data() + 1;
        check(
            "vector_add", n, 0.0,
            [&](double* r, std::size_t m) { VectorOps::vector_add(a, b, r, m); },
            [&](std::size_t i) { return a[i] + b[i]; });
        check(
            "vector_subtract", n, 0.0,
            [&](double* r, std::size_t m) { VectorOps::vector_subtract(a, b, r, m); },
            [&](std::size_t i) { return a[i] - b[i]; });
        check(
            "vector_multiply", n, 0.0,
            [&](double* r, std::size_t m) { VectorOps::vector_multiply(a, b, r, m); },
            [&](std::size_t i) { return a[i] * b[i]; });
        check(
            "scalar_multiply", n, 0.0,
            [&](double* r, std::size_t m) { VectorOps::scalar_multiply(a, k, r, m); },
            [&](std::size_t i) { return a[i] * k; });
        check(
            "scalar_add", n, 0.0,
            [&](double* r, std::size_t m) { VectorOps::scalar_add(a, k, r, m); },
            [&](std::size_t i) { return a[i] + k; });
    }
}

TEST(VectorOps, DotProduct) {
    // Small integers: every partial sum is exact, whatever order the tier adds in.
    for (std::size_t n : sizes()) {
        std::vector<double> a(n + 1), b(n + 1);
        double want = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            a[i + 1] = static_cast<double>(i % 11) - 3.0;
            b[i + 1] = static_cast<double>(i % 7) + 1.0;
            want += a[i + 1] * b[i + 1];
        }
        EXPECT_EQ(VectorOps::dot_product(a.data() + 1, b.data() + 1, n), want) << "size " << n;
    }
}

TEST(VectorOps, ElementaryFunctions) {
    // A few ulp: libm's own error is in the reference. The kernels' ulp bounds have their own
    // gates.
    const double tol = 1e-15;
    for (std::size_t n : sizes()) {
        const auto x = operand(n, 20.0, 0.3);
        std::vector<double> pos(n + 1);
        for (std::size_t i = 0; i <= n; ++i)
            pos[i] = 1.5 + std::fabs(x[i]);  // away from log's zero at 1
        const double* v = x.data() + 1;
        const double* p = pos.data() + 1;
        check(
            "vector_exp", n, tol, [&](double* r, std::size_t m) { VectorOps::vector_exp(v, r, m); },
            [&](std::size_t i) { return std::exp(v[i]); });
        check(
            "vector_log", n, tol, [&](double* r, std::size_t m) { VectorOps::vector_log(p, r, m); },
            [&](std::size_t i) { return std::log(p[i]); });
        check(
            "vector_pow", n, tol,
            [&](double* r, std::size_t m) { VectorOps::vector_pow(p, 2.5, r, m); },
            [&](std::size_t i) { return std::pow(p[i], 2.5); });
        check(
            "vector_pow_elementwise", n, tol,
            [&](double* r, std::size_t m) { VectorOps::vector_pow_elementwise(p, v, r, m); },
            [&](std::size_t i) { return std::pow(p[i], v[i]); });
    }
}

TEST(VectorOps, ErfOverEveryRegion) {
    // [-8, 8] in 10,001 steps, plus both sides of the places where erf changes approximation.
    std::vector<double> x(1, 0.0);
    for (int i = -5000; i <= 5000; ++i)
        x.push_back(i * 0.0016);
    for (double edge : {0.84375, 1.25, 1 / 0.35, 6.0})
        for (double sign : {-1.0, 1.0})
            for (double d : {-1e-4, 0.0, 1e-4})
                x.push_back(sign * (edge + d));
    const double* v = x.data() + 1;
    check(
        "vector_erf", x.size() - 1, 1e-15,
        [&](double* r, std::size_t m) { VectorOps::vector_erf(v, r, m); },
        [&](std::size_t i) { return std::erf(v[i]); });
}
