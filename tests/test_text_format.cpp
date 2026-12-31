// The text of the distributions (#220): one format in all 27 classes, which reads back exactly,
// and readers that take the v2 text and stop after the ')'.

#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"

#include <clocale>
#include <gtest/gtest.h>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

using namespace stats;

constexpr double kInf = std::numeric_limits<double>::infinity();

template <class D>
std::string text(const D& d) {
    std::ostringstream os;
    os << d;
    EXPECT_EQ(os.str(), d.toString());
    return os.str();
}

// `v3` is what D writes; `v2` is what v2.5.0 wrote for the same object.
template <class D>
void check(const D& d, const std::string& v3, const std::string& v2) {
    EXPECT_EQ(text(d), v3);
    for (const char c : v3)
        EXPECT_TRUE(c >= ' ' && c <= '~') << v3 << " is not ASCII";

    for (const std::string& in : {v3, v2, "  \n\t" + v3}) {
        D read;
        std::istringstream is(in);
        is >> read;
        EXPECT_FALSE(is.fail()) << in;
        EXPECT_EQ(text(read), v3) << in;
    }

    // Two on one line, then something else: each read takes its own text and no more. Unfixed:
    // five classes took the whole line, and others the text up to the next blank.
    D first, second;
    std::string word;
    std::istringstream is(v3 + v2 + ";tail 7");
    is >> first >> second >> word;
    EXPECT_EQ(text(first), v3) << v3;
    EXPECT_EQ(text(second), v3) << v3;
    EXPECT_EQ(word, ";tail") << v3;

    // Damaged text sets failbit, throws nothing and leaves the object alone.
    const std::size_t equals = v3.find('=');
    for (const std::string& bad :
         {std::string(), std::string("x"), v3.substr(0, v3.size() - 1), "x" + v3,
          v3.substr(0, equals) + v3.substr(equals + 1), v3.substr(0, equals + 1) + "z)",
          v3.substr(0, v3.size() - 1) + "1x)", v3.substr(0, v3.size() - 1) + ", q=1)",
          v3.substr(0, v3.find('(')) + "()", std::string(100000, 'a')}) {
        D kept = d;
        std::istringstream in(bad);
        EXPECT_NO_THROW(in >> kept) << bad.substr(0, 80);
        EXPECT_TRUE(in.fail()) << bad.substr(0, 80);
        EXPECT_EQ(text(kept), v3) << bad.substr(0, 80);
    }
}

TEST(TextFormat, OneFormatInAll27) {
    check(BernoulliDistribution(0.25), "BernoulliDistribution(p=0.25)",
          "BernoulliDistribution(p=0.25)");
    check(BetaDistribution(2.5, 3.0), "BetaDistribution(alpha=2.5, beta=3)",
          "BetaDistribution(alpha=2.5, beta=3)");
    check(BinomialDistribution(2147483647, 0.5), "BinomialDistribution(n=2147483647, p=0.5)",
          "BinomialDistribution(n=2147483647,p=0.5)");
    check(CauchyDistribution(-1.5, 2.0), "CauchyDistribution(x0=-1.5, gamma=2)",
          "CauchyDistribution(x0=-1.5,gamma=2)");
    check(ChiSquaredDistribution(4.5), "ChiSquaredDistribution(k=4.5)",
          "ChiSquaredDistribution(k=4.5)");
    check(DiscreteDistribution(-3, 6), "DiscreteDistribution(a=-3, b=6)",
          "DiscreteUniform(a=-3, b=6)");
    check(ErlangDistribution(3, 0.5), "ErlangDistribution(k=3, lambda=0.5)",
          "ErlangDistribution(k=3,lambda=0.5)");
    check(ExponentialDistribution(1.0 / 3.0), "ExponentialDistribution(lambda=0.33333333333333331)",
          "ExponentialDistribution(lambda=0.33333333333333331)");
    check(FDistribution(5.0, 7.5), "FDistribution(d1=5, d2=7.5)", "FDistribution(d1=5,d2=7.5)");
    check(GammaDistribution(2.0, 0.25), "GammaDistribution(alpha=2, beta=0.25)",
          "GammaDistribution(alpha=2, beta=0.25)");
    check(GaussianDistribution(-1.0, 1e-100), "GaussianDistribution(mean=-1, stddev=1e-100)",
          "GaussianDistribution(mean=-1, stddev=1e-100)");
    check(GeometricDistribution(0.75), "GeometricDistribution(p=0.75)",
          "GeometricDistribution(p=0.75)");
    check(GumbelDistribution(1.5, 2.5), "GumbelDistribution(mu=1.5, beta=2.5)",
          "GumbelDistribution(mu=1.5,beta=2.5)");
    check(HalfNormalDistribution(2.5), "HalfNormalDistribution(sigma=2.5)",
          "HalfNormalDistribution(sigma=2.5)");
    check(InverseGammaDistribution(3.0, 2.5), "InverseGammaDistribution(alpha=3, beta=2.5)",
          "InverseGammaDistribution(alpha=3,beta=2.5)");
    check(LaplaceDistribution(0.5, 2.0), "LaplaceDistribution(mu=0.5, b=2)",
          "LaplaceDistribution(mu=0.5,b=2)");
    check(LogisticDistribution(0.5, 2.0), "LogisticDistribution(mu=0.5, s=2)",
          "LogisticDistribution(mu=0.5,s=2)");
    check(LogNormalDistribution(0.5, 1.5), "LogNormalDistribution(mu=0.5, sigma=1.5)",
          "LogNormalDistribution(mu=0.5,sigma=1.5)");
    check(NegativeBinomialDistribution(3.5, 0.5), "NegativeBinomialDistribution(r=3.5, p=0.5)",
          "NegativeBinomialDistribution(r=3.5,p=0.5)");
    check(ParetoDistribution(3.0, 1.5), "ParetoDistribution(scale=3, alpha=1.5)",
          "ParetoDistribution(scale=3,alpha=1.5)");
    check(PoissonDistribution(3.5), "PoissonDistribution(lambda=3.5)", "Poisson(\xCE\xBB=3.5)");
    check(RayleighDistribution(2.5), "RayleighDistribution(sigma=2.5)",
          "RayleighDistribution(sigma=2.5)");
    check(StudentTDistribution(5.5), "StudentTDistribution(nu=5.5)",
          "StudentTDistribution(nu=5.5)");
    check(TruncatedNormalDistribution(0.5, 1.5, -kInf, 2.0),
          "TruncatedNormalDistribution(mu=0.5, sigma=1.5, a=-inf, b=2)",
          "TruncatedNormalDistribution(mu=0.5, sigma=1.5, a=-inf, b=2)");
    check(UniformDistribution(-1.0, 3.5), "UniformDistribution(a=-1, b=3.5)",
          "UniformDistribution(a=-1, b=3.5)");
    check(VonMisesDistribution(0.5, 2.5), "VonMisesDistribution(mu=0.5, kappa=2.5)",
          "VonMisesDistribution(mu=0.5,kappa=2.5)");
    check(WeibullDistribution(1.5, 3.0), "WeibullDistribution(shape=1.5, scale=3)",
          "WeibullDistribution(shape=1.5,scale=3)");
}

TEST(TextFormat, CountsMustBeWholeInts) {
    for (const char* bad :
         {"BinomialDistribution(n=2.5, p=0.5)", "BinomialDistribution(n=1e10, p=0.5)",
          "BinomialDistribution(n=nan, p=0.5)"}) {
        BinomialDistribution d(7, 0.5);
        std::istringstream is(bad);
        is >> d;
        EXPECT_TRUE(is.fail()) << bad;
        EXPECT_EQ(d.getN(), 7) << bad;
    }
    DiscreteDistribution d(1, 6);
    std::istringstream is("DiscreteDistribution(a=0.5, b=6)");
    is >> d;
    EXPECT_TRUE(is.fail());
    EXPECT_EQ(d.getLowerBound(), 1);
}

// Unfixed: with a decimal comma in force, "mean=0,5" was written and did not read back.
TEST(TextFormat, DoesNotDependOnTheLocale) {
    const std::locale before;
    const std::string beforeC = std::setlocale(LC_ALL, nullptr);
    bool found = false;
    for (const char* name : {"de_DE.UTF-8", "de-DE", "de_DE.utf8", "de_DE", "German"}) {
        try {
            std::locale::global(std::locale(name));
        } catch (const std::runtime_error&) {
            continue;
        }
        found = std::setlocale(LC_ALL, name) != nullptr;
        if (found)
            break;
    }
    if (found) {
        const GaussianDistribution d(0.5, 1234.25);
        EXPECT_EQ(text(d), "GaussianDistribution(mean=0.5, stddev=1234.25)");
        GaussianDistribution read;
        std::istringstream is(text(d));
        is >> read;
        EXPECT_FALSE(is.fail());
        EXPECT_EQ(read.getMean(), 0.5);
        EXPECT_EQ(read.getStandardDeviation(), 1234.25);
    }
    std::locale::global(before);
    std::setlocale(LC_ALL, beforeC.c_str());
    if (!found)
        GTEST_SKIP() << "no locale with a decimal comma is installed";
}

}  // namespace
