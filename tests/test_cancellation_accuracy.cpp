// Values that libstats forms from nearly equal terms, against mpmath.
//
// The special functions are accurate to the last digits, but the difference of two of them has only
// the digits that do not cancel. Written out directly, the Weibull variance was negative at shape
// 1e13, the LogNormal skewness 0 at sigma 1e-8, the Beta entropy 4e-3 off at 1e13, and one
// point 8.3 sigma above a Gaussian made the Anderson-Darling statistic infinite. Each row is a
// value whose direct formula cancels, over parameters from ordinary to extreme. References:
// scripts/gen_cancellation_vectors.py.
#define LIBSTATS_FULL_INTERFACE
#include "libstats/core/math_utils.h"
#include "libstats/libstats.h"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

namespace {

enum class Kind {
    LogMinusDigamma,
    TrigammaMinusInverse,
    DigammaStep,
    UnitGammaEntropy,
    LogRatioDeficit,
    WeibullVariance,
    WeibullSkewness,
    WeibullKurtosis,
    LogNormalSkewness,
    LogNormalKurtosis,
    BetaEntropy,
    FEntropy,
    StudentTEntropy,
    InverseGammaEntropy,
    GammaFitShape,
    InverseGammaFitShape,
    BetaFitAlpha,
    BetaFitBeta,
    NegativeBinomialFitR,
    VonMisesFitKappa,
    FFitD1,
    FFitD2,
    AndersonDarling,
};

struct Row {
    Kind kind;
    double p, q, reference, tolerance;
};

const Row kRows[] = {
#include "cancellation_vectors.inc"
};

// scale·(1 + z·2^-m), exact in double for the m used
std::vector<double> dyadicData(double m, double scale) {
    std::vector<double> x;
    for (double z : {-3.0, -1.0, 0.0, 1.0, 4.0})
        x.push_back(scale * (1.0 + std::ldexp(z, -static_cast<int>(m))));
    return x;
}

template <typename Distribution>
Distribution fitted(Distribution d, const std::vector<double>& x) {
    d.fit(x);
    return d;
}

double evaluate(const Row& r) {
    using namespace stats;
    switch (r.kind) {
        case Kind::LogMinusDigamma:
            return detail::log_minus_digamma(r.p);
        case Kind::TrigammaMinusInverse:
            return detail::trigamma_minus_inverse(r.p);
        case Kind::DigammaStep:
            return detail::digamma_step(r.p, r.q);
        case Kind::UnitGammaEntropy:
            return detail::unit_gamma_entropy(r.p);
        case Kind::LogRatioDeficit:
            return detail::log_ratio_deficit(r.p, r.q);
        case Kind::WeibullVariance:
            return WeibullDistribution(r.p, r.q).getVariance();
        case Kind::WeibullSkewness:
            return WeibullDistribution(r.p, r.q).getSkewness();
        case Kind::WeibullKurtosis:
            return WeibullDistribution(r.p, r.q).getKurtosis();
        case Kind::LogNormalSkewness:
            return LogNormalDistribution(r.p, r.q).getSkewness();
        case Kind::LogNormalKurtosis:
            return LogNormalDistribution(r.p, r.q).getKurtosis();
        case Kind::BetaEntropy:
            return BetaDistribution(r.p, r.q).getEntropy();
        case Kind::FEntropy:
            return FDistribution(r.p, r.q).getEntropy();
        case Kind::StudentTEntropy:
            return StudentTDistribution(r.p).getEntropy();
        case Kind::InverseGammaEntropy:
            return InverseGammaDistribution(r.p, r.q).getEntropy();
        case Kind::GammaFitShape:
            return fitted(GammaDistribution(1.0, 1.0), dyadicData(r.p, 1.0)).getAlpha();
        case Kind::InverseGammaFitShape:
            return fitted(InverseGammaDistribution(2.0, 1.0), dyadicData(r.p, 1.0)).getAlpha();
        case Kind::BetaFitAlpha:
            return fitted(BetaDistribution(1.0, 1.0), dyadicData(r.p, 0.25)).getAlpha();
        case Kind::BetaFitBeta:
            return fitted(BetaDistribution(1.0, 1.0), dyadicData(r.p, 0.25)).getBeta();
        case Kind::NegativeBinomialFitR:
            return fitted(NegativeBinomialDistribution(1.0, 0.5), {r.p - r.q, r.p + r.q}).getR();
        case Kind::VonMisesFitKappa: {
            std::vector<double> x;
            for (double z : {-2.0, -1.0, 0.0, 1.0, 2.0})
                x.push_back(std::ldexp(z, -static_cast<int>(r.p)));
            return fitted(VonMisesDistribution(0.0, 1.0), x).getKappa();
        }
        case Kind::FFitD1:
        case Kind::FFitD2: {
            const FDistribution f =
                fitted(FDistribution(1.0, 1.0),
                       {0.46487636943947175, 3.9462388300119251, 1.7987150867619823});
            return r.kind == Kind::FFitD1 ? f.getD1() : f.getD2();
        }
        case Kind::AndersonDarling: {
            std::vector<double> x = {-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, r.p};
            for (double& v : x)
                v *= r.q;
            return detail::calculate_ad_statistic(x, GaussianDistribution(0.0, 1.0));
        }
    }
    return std::numeric_limits<double>::quiet_NaN();
}

TEST(CancellationAccuracy, MatchesReference) {
    for (const Row& r : kRows) {
        const double got = evaluate(r);
        const double error = std::fabs(got - r.reference) / std::fabs(r.reference);
        // Not EXPECT_LE alone: a NaN or infinite result must fail too.
        EXPECT_TRUE(std::isfinite(got) && (got == r.reference || error <= r.tolerance))
            << "kind " << static_cast<int>(r.kind) << " (" << r.p << ", " << r.q << "): got " << got
            << ", reference " << r.reference << ", relative error " << error;
    }
}

}  // namespace
