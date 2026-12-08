#include "libstats/distributions/cauchy.h"

#include "libstats/common/distribution_impl_common.h"  // SIMD + parallel (AQ-7)
#include "libstats/core/dispatch_utils.h"
#include "libstats/core/math_utils.h"
#include "libstats/core/parallel_batch_fit.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace stats {

//==============================================================================
// 1. CONSTRUCTORS AND DESTRUCTOR
//==============================================================================

// Validate x0 and gamma before constructing; throws before any member is built.
static double requireFiniteX0(double x0) {
    if (!std::isfinite(x0)) {
        throw std::invalid_argument("Location parameter x0 must be a finite number");
    }
    return x0;
}
static double requirePositiveGamma(double gamma) {
    auto v = validateCauchyParameters(detail::ZERO_DOUBLE, gamma);
    if (v.isError())
        throw std::invalid_argument(v.message());
    return gamma;
}

CauchyDistribution::CauchyDistribution(double x0, double gamma)
    : DistributionBase(), x0_(requireFiniteX0(x0)), gamma_(requirePositiveGamma(gamma)) {
    updateCacheUnsafe();
}

CauchyDistribution::CauchyDistribution(const CauchyDistribution& other) : DistributionBase(other) {
    std::shared_lock<std::shared_mutex> lock(other.cache_mutex_);
    x0_ = other.x0_;
    gamma_ = other.gamma_;
    inv_gamma_ = other.inv_gamma_;
    log_gamma_ = other.log_gamma_;
    atomicX0_.store(x0_, std::memory_order_release);
    atomicGamma_.store(gamma_, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
}

CauchyDistribution& CauchyDistribution::operator=(const CauchyDistribution& other) {
    if (this != &other) {
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        x0_ = other.x0_;
        gamma_ = other.gamma_;
        inv_gamma_ = other.inv_gamma_;
        log_gamma_ = other.log_gamma_;
        cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        atomicX0_.store(x0_, std::memory_order_release);
        atomicGamma_.store(gamma_, std::memory_order_release);
    }
    return *this;
}

CauchyDistribution::CauchyDistribution(CauchyDistribution&& other) noexcept
    : DistributionBase(std::move(other)) {
    x0_ = other.x0_;
    gamma_ = other.gamma_;
    inv_gamma_ = other.inv_gamma_;
    log_gamma_ = other.log_gamma_;
    other.x0_ = detail::ZERO_DOUBLE;
    other.gamma_ = detail::ONE;
    other.cache_valid_ = false;
    other.cacheValidAtomic_.store(false, std::memory_order_release);
    atomicX0_.store(x0_, std::memory_order_release);
    atomicGamma_.store(gamma_, std::memory_order_release);
}

CauchyDistribution& CauchyDistribution::operator=(CauchyDistribution&& other) noexcept {
    if (this != &other) {
        // Both locks, as copy-assignment takes, in std::lock order; the source is written, so
        // exclusively (#184).
        std::unique_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
        std::unique_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
        std::lock(lock1, lock2);
        x0_ = other.x0_;
        gamma_ = other.gamma_;
        inv_gamma_ = other.inv_gamma_;
        log_gamma_ = other.log_gamma_;
        other.x0_ = detail::ZERO_DOUBLE;
        other.gamma_ = detail::ONE;

        cache_valid_ = false;
        other.cache_valid_ = false;
        cacheValidAtomic_.store(false, std::memory_order_release);
        other.cacheValidAtomic_.store(false, std::memory_order_release);
        atomicX0_.store(x0_, std::memory_order_release);
        atomicGamma_.store(gamma_, std::memory_order_release);
    }
    return *this;
}

//==============================================================================
// 2. PRIVATE FACTORY METHODS
//==============================================================================

CauchyDistribution CauchyDistribution::createUnchecked(double x0, double gamma) noexcept {
    return CauchyDistribution(x0, gamma, true);
}

CauchyDistribution::CauchyDistribution(double x0, double gamma, bool /*bypassValidation*/) noexcept
    : DistributionBase(), x0_(x0), gamma_(gamma) {
    updateCacheUnsafe();
}

//==============================================================================
// 3. PARAMETER SETTERS
//==============================================================================

void CauchyDistribution::setX0(double x0) {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(x0, gamma_);
    x0_ = x0;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void CauchyDistribution::setGamma(double gamma) {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    validateParameters(x0_, gamma);
    gamma_ = gamma;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

void CauchyDistribution::setParameters(double x0, double gamma) {
    validateParameters(x0, gamma);
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    x0_ = x0;
    gamma_ = gamma;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

//==============================================================================
// 4. RESULT-BASED SETTERS
//==============================================================================

VoidResult CauchyDistribution::trySetX0(double x0) noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateCauchyParameters(x0, gamma_);
    if (v.isError())
        return v;
    x0_ = x0;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult CauchyDistribution::trySetGamma(double gamma) noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto v = validateCauchyParameters(x0_, gamma);
    if (v.isError())
        return v;
    gamma_ = gamma;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult CauchyDistribution::trySetParameters(double x0, double gamma) noexcept {
    auto v = validateCauchyParameters(x0, gamma);
    if (v.isError())
        return v;
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    x0_ = x0;
    gamma_ = gamma;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
    return VoidResult::ok({});
}

VoidResult CauchyDistribution::validateCurrentParameters() const noexcept {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    return validateCauchyParameters(x0_, gamma_);
}

//==============================================================================
// 5. CORE PROBABILITY METHODS
//==============================================================================

namespace {
// Cauchy CDF closed form on the standardized argument z = (x − x₀)/γ (#48):
//   F(z) = 1/2 + atan(z)/π.
// For z < 0 that form cancels — atan(z)/π → −1/2 as F → 0 — capping the
// lower tail's relative accuracy at ~ulp(1/2)/F. The identity
// atan(z) = −π/2 − atan(1/z) (z < 0) rewrites it as
//   F(z) = atan(−1/z)/π,
// which is cancellation-free: full relative accuracy down to the smallest
// tails. Either branch performs three roundings (divide or add, atan,
// multiply), ~2 ULP total. Exact at ±0 (F = 1/2) and ±∞ (F = 0, 1);
// NaN propagates through atan.
[[nodiscard]] inline double cauchy_cdf_standardized(double z) noexcept {
    if (z < detail::ZERO_DOUBLE)
        return std::atan(-detail::ONE / z) * detail::INV_PI;
    return detail::HALF + std::atan(z) * detail::INV_PI;
}

// Cauchy density on z = (x − x₀)/γ with c = 1/(πγ): c/(1 + z²), and (c/|z|)/|z| once z² nears
// overflow. Every intermediate stays a normal double down to a subnormal density, which is
// rounded once. The Student-t(1) delegate formed exp(ln c' − log1p(z²)) and then scaled by
// 1/γ: a density below DBL_MIN·γ passed through a subnormal intermediate and lost its low bits
// (Cauchy(0, 1e-6) at x = −3.18e153: 3.141763e-314 for 3.141593e-314, 5.4e-5 relative), and
// the exponential carried |ln f|·ε relative error everywhere.
[[nodiscard]] inline double cauchy_pdf_standardized(double z, double c) noexcept {
    const double az = std::fabs(z);
    if (az > 1e150)
        return (c / az) / az;
    return c / (detail::ONE + z * z);
}

// z = (x − x₀)·(1/γ). Where x − x₀ overflows (a finite x and x₀ of opposite sign near ±DBL_MAX)
// the halves are differenced, exact there, so that a z within range keeps its value
// (Cauchy(−1e308, 1e308) at 1e308: z = 2, which read +inf and gave a density of 0 and a CDF of 1).
[[nodiscard]] inline double cauchy_standardize(double x, double x0, double ig) noexcept {
    const double d = x - x0;
    if (std::isfinite(d) || !std::isfinite(x))
        return d * ig;
    return (detail::HALF * x - detail::HALF * x0) * ig * detail::TWO;
}

// Past z's overflow (a finite x with |x − x₀| > DBL_MAX·γ, which needs γ < 1) the density is
// γ/(π·d²) to a relative 1/z² < 1e-616, d = x − x₀; it read 0, and the log density −inf
// (Cauchy(0, 1e-300) at 1e10: 3.18e-321 and −737.8). With γ ≥ DBL_MIN it is below 4.5e-310,
// subnormal, so it is formed scaled by 2^1000, where every intermediate is normal wherever the
// result is not 0, and rounded once by the final ldexp. Where d overflows as well the density is
// below 1/(π·DBL_MAX²) = 0.
constexpr int kCauchyDensityScale = 1000;

[[nodiscard]] double cauchy_pdf_past_overflow(double x, double x0, double gamma) noexcept {
    const double ad = std::fabs(x - x0);
    if (!std::isfinite(ad))
        return detail::ZERO_DOUBLE;
    const double q = std::ldexp(gamma, kCauchyDensityScale) / ad;
    return std::ldexp(detail::INV_PI * q / ad, -kCauchyDensityScale);
}

// The log density there: −log π + log γ − 2·log|d|, with log|d| from the halves where d itself
// overflows. The dropped −log1p(1/z²) is below 1e-616.
[[nodiscard]] double cauchy_log_pdf_past_overflow(double x, double x0, double log_gamma) noexcept {
    const double ad = std::fabs(x - x0);
    const double log_d =
        std::isfinite(ad) ? std::log(ad)
                          : std::log(std::fabs(detail::HALF * x - detail::HALF * x0)) + detail::LN2;
    return log_gamma - detail::LN_PI - detail::TWO * log_d;
}
}  // namespace

double CauchyDistribution::getProbability(double x) const {
    if (std::isnan(x))
        return std::numeric_limits<double>::quiet_NaN();

    double x0, ig, g;
    withCacheSnapshot([&] {
        x0 = x0_;
        ig = inv_gamma_;
        g = gamma_;
    });
    const double z = cauchy_standardize(x, x0, ig);
    if (!std::isfinite(z) && std::isfinite(x))
        return cauchy_pdf_past_overflow(x, x0, g);
    return cauchy_pdf_standardized(z, ig * detail::INV_PI);
}

double CauchyDistribution::getLogProbability(double x) const {
    if (std::isnan(x))
        return std::numeric_limits<double>::quiet_NaN();

    double x0, ig, lg;
    withCacheSnapshot([&] {
        x0 = x0_;
        ig = inv_gamma_;
        lg = log_gamma_;
    });
    const double z = cauchy_standardize(x, x0, ig);
    if (!std::isfinite(z) && std::isfinite(x))
        return cauchy_log_pdf_past_overflow(x, x0, lg);
    return student_t_.getLogProbability(z) - lg;
}

double CauchyDistribution::getCumulativeProbability(double x) const {
    if (std::isnan(x))
        return std::numeric_limits<double>::quiet_NaN();

    double x0, ig;
    withCacheSnapshot([&] {
        x0 = x0_;
        ig = inv_gamma_;
    });
    // Closed form — one atan, no delegation. Previously routed through
    // StudentT(1)'s regularized incomplete-beta path (#48).
    return cauchy_cdf_standardized(cauchy_standardize(x, x0, ig));
}

double CauchyDistribution::getSurvival(double x) const {
    // S(z) = F(−z) by symmetry: atan(1/z)/π past x₀, never 0.5 − atan(z)/π, which cancels to 0
    // once atan(z) rounds to π/2.
    if (std::isnan(x))
        return std::numeric_limits<double>::quiet_NaN();

    double x0, ig;
    withCacheSnapshot([&] {
        x0 = x0_;
        ig = inv_gamma_;
    });
    return cauchy_cdf_standardized(-cauchy_standardize(x, x0, ig));
}

double CauchyDistribution::getQuantile(double p) const {
    if (std::isnan(p))
        return std::numeric_limits<double>::quiet_NaN();  // NaN in, NaN out (AR D3)
    if (p < detail::ZERO_DOUBLE || p > detail::ONE)
        throw std::invalid_argument("Probability must be in [0, 1]");
    if (p == detail::ZERO_DOUBLE)
        return -std::numeric_limits<double>::infinity();
    if (p == detail::ONE)
        return std::numeric_limits<double>::infinity();

    double x0, g;
    withCacheSnapshot([&] {
        x0 = x0_;
        g = gamma_;
    });
    // tan(π(p − ½)) only where p − ½ is exact (p in [¼, ¾]). In the tails p − ½ rounds a small p
    // away (−½ at p = 1e-300, giving −1.6e16·γ for −3.2e299·γ), so take cot(π·q) on the smaller
    // tail q, which 1 − p forms exactly for p ≥ ½.
    if (p >= 0.25 && p <= 0.75)
        return x0 + g * std::tan(detail::PI * (p - detail::HALF));
    const double q = p < detail::HALF ? p : detail::ONE - p;
    // Below q = 1e-9, cot(π·q) is 1/(π·q) to 3e-18, so the tail is γ/(π·q), formed with no
    // intermediate that can overflow or go subnormal where the result does not (#316): 1/tan(π·q)
    // overflows below q ≈ 1.8e-309 although γ/(π·q) is finite for γ < 1, and π·q itself keeps
    // only a few bits for a subnormal q. γ/q first; where that would overflow, γ/π first, which
    // is then a normal number. The guard tests the operands (AGENTS.md, overflow-guard rule).
    if (q < 1e-9) {
        const double tail = g < std::numeric_limits<double>::max() * q ? (g / q) * detail::INV_PI
                                                                       : (g * detail::INV_PI) / q;
        return p < detail::HALF ? x0 - tail : x0 + tail;
    }
    const double cot = detail::ONE / std::tan(detail::PI * q);
    return p < detail::HALF ? x0 - g * cot : x0 + g * cot;
}

double CauchyDistribution::sample(std::mt19937& rng) const {
    double x0, g;
    withCacheSnapshot([&] {
        x0 = x0_;
        g = gamma_;
    });
    return x0 + g * student_t_.sample(rng);
}

std::vector<double> CauchyDistribution::sample(std::mt19937& rng, size_t n) const {
    std::vector<double> samples;
    samples.reserve(n);

    double x0, g;
    withCacheSnapshot([&] {
        x0 = x0_;
        g = gamma_;
    });
    auto z_samples = student_t_.sample(rng, n);
    for (double z : z_samples)
        samples.push_back(x0 + g * z);
    return samples;
}

//==============================================================================
// 6. DISTRIBUTION MANAGEMENT
//==============================================================================

void CauchyDistribution::fit(const std::vector<double>& values) {
    if (values.empty())
        throw std::invalid_argument("Data vector cannot be empty");

    for (double v : values) {
        if (!std::isfinite(v))
            throw std::invalid_argument("All values must be finite for Cauchy MLE");
    }

    const std::size_t n = values.size();
    const double nd = static_cast<double>(n);

    // Step 1: Sort for quantile-based initial estimates.
    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());

    // Step 2: Median → initial x₀ seed.
    double x0_hat;
    if (n % 2 == 1) {
        x0_hat = sorted[n / 2];
    } else {
        x0_hat = (sorted[n / 2 - 1] + sorted[n / 2]) * detail::HALF;
    }

    // Step 3: IQR/2 → initial γ seed (robust scale estimate).
    double gamma_hat;
    if (n >= 4) {
        const double q1 = sorted[n / 4];
        const double q3 = sorted[(3 * n) / 4];
        gamma_hat = std::max(detail::HIGH_PRECISION_TOLERANCE, (q3 - q1) / detail::TWO);
    } else {
        gamma_hat = detail::ONE;
    }

    // Step 4: Fisher-scoring iterations.
    // Score equations:
    //   ∂L/∂x₀ = Σᵢ 2dᵢ/sᵢ          where dᵢ = xᵢ-x₀, sᵢ = γ²+dᵢ²
    //   ∂L/∂γ  = Σᵢ (-1/γ + 2dᵢ²/(γ·sᵢ))
    // Expected Fisher info (per obs): I(x₀) = I(γ) = 1/(2γ²)
    // Step: Δθ = 2γ² · (1/n) · ∂L/∂θ
    constexpr int MAX_ITER = 20;
    constexpr double CONV_TOL = 1e-10;

    for (int iter = 0; iter < MAX_ITER; ++iter) {
        double score_x0 = detail::ZERO_DOUBLE;
        double score_g = detail::ZERO_DOUBLE;
        const double g2 = gamma_hat * gamma_hat;
        for (double x : values) {
            const double d = x - x0_hat;
            const double s = g2 + d * d;
            score_x0 += detail::TWO * d / s;
            score_g += -detail::ONE / gamma_hat + detail::TWO * d * d / (gamma_hat * s);
        }

        const double scale = detail::TWO * g2 / nd;  // = 2γ²/n = I⁻¹
        const double dx0 = scale * score_x0;
        const double dg = scale * score_g;

        x0_hat += dx0;
        gamma_hat = std::max(detail::HIGH_PRECISION_TOLERANCE, gamma_hat + dg);

        if (!std::isfinite(x0_hat) || !std::isfinite(gamma_hat))
            break;

        if (std::fabs(dx0) < CONV_TOL * (detail::ONE + std::fabs(x0_hat)) &&
            std::fabs(dg) < CONV_TOL * gamma_hat)
            break;
    }

    // Guard against non-finite output (fallback to seeds).
    if (!std::isfinite(x0_hat))
        x0_hat = (n % 2 == 1) ? sorted[n / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) * detail::HALF;
    if (!std::isfinite(gamma_hat) || gamma_hat <= detail::ZERO_DOUBLE)
        gamma_hat = detail::ONE;

    setParameters(x0_hat, gamma_hat);
}

void CauchyDistribution::parallelBatchFit(const std::vector<std::vector<double>>& datasets,
                                          std::vector<CauchyDistribution>& results) {
    detail::batchFitParallel(datasets, results);
}

void CauchyDistribution::reset() noexcept {
    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    x0_ = detail::ZERO_DOUBLE;
    gamma_ = detail::ONE;
    cache_valid_ = false;
    cacheValidAtomic_.store(false, std::memory_order_release);
    atomicParamsValid_.store(false, std::memory_order_release);
    updateCacheUnsafe();
}

std::string CauchyDistribution::toString() const {
    std::shared_lock<std::shared_mutex> lock(cache_mutex_);
    std::ostringstream oss;
    oss << std::setprecision(std::numeric_limits<double>::max_digits10);
    oss << "CauchyDistribution(x0=" << x0_ << ",gamma=" << gamma_ << ")";
    return oss.str();
}

//==============================================================================
// 12. DISTRIBUTION-SPECIFIC UTILITY METHODS
//==============================================================================

double CauchyDistribution::getEntropy() const {
    double g;
    withCacheSnapshot([&] { g = gamma_; });
    return std::log(detail::FOUR_PI * g);
}

//==============================================================================
// 12b. LOCK-FREE ATOMIC GETTERS
//==============================================================================

double CauchyDistribution::getX0Atomic() const noexcept {
    if (atomicParamsValid_.load(std::memory_order_acquire))
        return atomicX0_.load(std::memory_order_acquire);
    return getX0();
}

double CauchyDistribution::getGammaAtomic() const noexcept {
    if (atomicParamsValid_.load(std::memory_order_acquire))
        return atomicGamma_.load(std::memory_order_acquire);
    return getGamma();
}

namespace {
// PARALLEL and WORK_STEALING run the batch kernel over slices of this many elements (#191).
constexpr std::size_t kBatchSlice = 1024;

// Closed-form density over [vals, vals + count); the VECTORIZED kernel and the scalar method's
// expression, so every strategy is bit-identical to getProbability.
void cauchyPdfBatch(const double* vals, double* res, std::size_t count, double x0, double ig,
                    double gamma) noexcept {
    const double c = ig * detail::INV_PI;
    for (std::size_t i = 0; i < count; ++i) {
        const double z = cauchy_standardize(vals[i], x0, ig);
        res[i] = !std::isfinite(z) && std::isfinite(vals[i])
                     ? cauchy_pdf_past_overflow(vals[i], x0, gamma)
                     : cauchy_pdf_standardized(z, c);
    }
}

// Standardized closed-form CDF over [vals, vals + count); the VECTORIZED kernel.
void cauchyCdfBatch(const double* vals, double* res, std::size_t count, double x0,
                    double ig) noexcept {
    for (std::size_t i = 0; i < count; ++i)
        res[i] = cauchy_cdf_standardized(cauchy_standardize(vals[i], x0, ig));
}
}  // namespace

//==============================================================================
// 13. SMART BATCH OPERATIONS
// LogPDF: transform z[i] = (x[i] − x₀)/γ, delegate to StudentT(1)'s
// auto-dispatch batch, then shift the output by −logγ.
// PDF and CDF: closed forms via autoDispatch, no delegation (#48; the PDF so
// that a subnormal density is rounded once).
//==============================================================================

void CauchyDistribution::getProbability(std::span<const double> values, std::span<double> results,
                                        const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::PDF,
        [](const CauchyDistribution& dist, double value) { return dist.getProbability(value); },
        [](const CauchyDistribution& dist, const double* vals, double* res, std::size_t count) {
            double x0, ig, g;
            dist.withCacheSnapshot([&] {
                x0 = dist.x0_;
                ig = dist.inv_gamma_;
                g = dist.gamma_;
            });
            cauchyPdfBatch(vals, res, count, x0, ig, g);
        },
        [](const CauchyDistribution& dist, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;

            double x0, ig, g;
            dist.withCacheSnapshot([&] {
                x0 = dist.x0_;
                ig = dist.inv_gamma_;
                g = dist.gamma_;
            });

            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::PDF),
                [&](std::size_t start, std::size_t len) {
                    cauchyPdfBatch(vals.data() + start, res.data() + start, len, x0, ig, g);
                });
        },
        [](const CauchyDistribution& dist, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;

            double x0, ig, g;
            dist.withCacheSnapshot([&] {
                x0 = dist.x0_;
                ig = dist.inv_gamma_;
                g = dist.gamma_;
            });

            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                cauchyPdfBatch(vals.data() + start, res.data() + start, len, x0, ig, g);
            });
        });
}

void CauchyDistribution::getLogProbability(std::span<const double> values,
                                           std::span<double> results,
                                           const detail::PerformanceHint& hint) const {
    const std::size_t n = values.size();
    // Size check before the empty return, and the overlap assert on the caller's spans: the
    // delegate below sees the scratch buffer z, never values (AR D5).
    if (n != results.size())
        throw std::invalid_argument("Input and output spans must have the same size");
    LIBSTATS_ASSERT_NO_OVERLAP(values.data(), results.data(), n, "CauchyDistribution batch");
    if (n == 0)
        return;

    double x0, ig, lg;
    withCacheSnapshot([&] {
        x0 = x0_;
        ig = inv_gamma_;
        lg = log_gamma_;
    });

    std::vector<double, arch::simd::aligned_allocator<double>> z(n);
    using VectorOps = arch::simd::VectorOps;
    VectorOps::scalar_add(values.data(), -x0, z.data(), n);
    VectorOps::scalar_multiply(z.data(), ig, z.data(), n);

    student_t_.getLogProbability(std::span<const double>(z.data(), n), results, hint);

    // LogPDF_Cauchy(x) = LogPDF_StudentT(1)(z) - log(gamma)
    VectorOps::scalar_add(results.data(), -lg, results.data(), n);

    // A finite x whose z overflowed, there or only in x − x₀: the scalar path's value. Re-reading
    // values after results is written is what the non-overlap contract permits (#112).
    for (std::size_t i = 0; i < n; ++i) {
        if (std::isfinite(z[i]) || !std::isfinite(values[i]))
            continue;
        const double zi = cauchy_standardize(values[i], x0, ig);
        results[i] = std::isfinite(zi) ? student_t_.getLogProbability(zi) - lg
                                       : cauchy_log_pdf_past_overflow(values[i], x0, lg);
    }
}

// Batch CDF does not delegate to StudentT(1) either:
// the closed form (#48) is one atan per element, so delegation would trade
// it for the regularized incomplete-beta iteration. No vector_atan SIMD
// primitive exists yet, so the VECTORIZED strategy runs the same scalar
// loop; PARALLEL/WORK_STEALING split it across threads.
void CauchyDistribution::getCumulativeProbability(std::span<const double> values,
                                                  std::span<double> results,
                                                  const detail::PerformanceHint& hint) const {
    detail::DispatchUtils::autoDispatch(
        *this, values, results, hint, detail::OperationType::CDF,
        [](const CauchyDistribution& dist, double value) {
            return dist.getCumulativeProbability(value);
        },
        [](const CauchyDistribution& dist, const double* vals, double* res, std::size_t count) {
            double x0, ig;
            dist.withCacheSnapshot([&] {
                x0 = dist.x0_;
                ig = dist.inv_gamma_;
            });
            cauchyCdfBatch(vals, res, count, x0, ig);
        },
        [](const CauchyDistribution& dist, std::span<const double> vals, std::span<double> res) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;

            double x0, ig;
            dist.withCacheSnapshot([&] {
                x0 = dist.x0_;
                ig = dist.inv_gamma_;
            });

            ParallelUtils::parallelForSlices(
                count, kBatchSlice,
                detail::elementsPerHelper(kDistributionType, detail::OperationType::CDF),
                [&](std::size_t start, std::size_t len) {
                    cauchyCdfBatch(vals.data() + start, res.data() + start, len, x0, ig);
                });
        },
        [](const CauchyDistribution& dist, std::span<const double> vals, std::span<double> res,
           WorkStealingPool& pool) {
            if (vals.size() != res.size())
                throw std::invalid_argument("Input and output spans must have the same size");
            const std::size_t count = vals.size();
            if (count == 0)
                return;

            double x0, ig;
            dist.withCacheSnapshot([&] {
                x0 = dist.x0_;
                ig = dist.inv_gamma_;
            });

            pool.parallelForSlices(count, kBatchSlice, [&](std::size_t start, std::size_t len) {
                cauchyCdfBatch(vals.data() + start, res.data() + start, len, x0, ig);
            });
        });
}

//==============================================================================
// 15. COMPARISON OPERATORS
//==============================================================================

bool CauchyDistribution::operator==(const CauchyDistribution& other) const {
    if (this == &other)
        return true;
    std::shared_lock<std::shared_mutex> lock1(cache_mutex_, std::defer_lock);
    std::shared_lock<std::shared_mutex> lock2(other.cache_mutex_, std::defer_lock);
    std::lock(lock1, lock2);
    return std::fabs(x0_ - other.x0_) <= detail::DEFAULT_TOLERANCE &&
           std::fabs(gamma_ - other.gamma_) <= detail::DEFAULT_TOLERANCE;
}

bool CauchyDistribution::operator!=(const CauchyDistribution& other) const {
    return !(*this == other);
}

//==============================================================================
// 16. STREAM OPERATORS
//==============================================================================

std::ostream& operator<<(std::ostream& os, const CauchyDistribution& dist) {
    return os << dist.toString();
}

std::istream& operator>>(std::istream& is, CauchyDistribution& dist) {
    std::string token;
    double x0, gamma;

    is >> token;
    if (!token.starts_with("CauchyDistribution(")) {
        is.setstate(std::ios::failbit);
        return is;
    }

    const size_t x0_pos = token.find("x0=");
    const size_t gamma_pos = token.find(",gamma=");
    const size_t close = token.find(")", gamma_pos != std::string::npos ? gamma_pos : 0);

    if (x0_pos == std::string::npos || gamma_pos == std::string::npos ||
        close == std::string::npos) {
        is.setstate(std::ios::failbit);
        return is;
    }

    try {
        x0 = detail::parse_double(token.substr(x0_pos + 3, gamma_pos - x0_pos - 3));
        gamma = detail::parse_double(token.substr(gamma_pos + 7, close - gamma_pos - 7));
    } catch (...) {
        is.setstate(std::ios::failbit);
        return is;
    }

    auto result = dist.trySetParameters(x0, gamma);
    if (result.isError())
        is.setstate(std::ios::failbit);
    return is;
}

//==============================================================================
// 20. PRIVATE CACHE MANAGEMENT
//==============================================================================

void CauchyDistribution::updateCacheUnsafe() const noexcept {
    inv_gamma_ = detail::ONE / gamma_;
    log_gamma_ = std::log(gamma_);

    cache_valid_ = true;
    cacheValidAtomic_.store(true, std::memory_order_release);
    atomicX0_.store(x0_, std::memory_order_release);
    atomicGamma_.store(gamma_, std::memory_order_release);
    atomicParamsValid_.store(true, std::memory_order_release);
}

}  // namespace stats
