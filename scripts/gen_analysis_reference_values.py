#!/usr/bin/env python3
"""Generate tests/analysis_reference_values.inc: data sets and reference values for the statistics in
stats::analysis, logSumExpArray, the sample moments and erf/erfc (tests/test_analysis_reference.cpp).

Each value is computed here from the published definition with mpmath (50 digits), from the exact
doubles of the data, and where SciPy has the same statistic it is checked against SciPy. Nothing is
taken from libstats. Usage: python scripts/gen_analysis_reference_values.py
"""
import pathlib

import numpy as np
import scipy.stats as st
from mpmath import mp, mpf

mp.dps = 50
OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "analysis_reference_values.inc"
values, arrays = [], []


def emit(name, v, check=None, rel=1e-9):
    if check is not None:
        assert abs(mpf(v) - mpf(float(check))) <= rel * max(abs(mpf(v)), mpf(1e-300)), (name, v, check)
    values.append((name, float(v)))


def array(name, xs):
    arrays.append((name, [float(x) for x in xs]))
    return [mpf(float(x)) for x in xs]


# --- distribution functions -------------------------------------------------------------------
def phi(z):
    return mp.ncdf(z)


def zq(p):
    return mp.sqrt(2) * mp.erfinv(2 * p - 1)


def t_two_sided(t, df):  # P(|T| > |t|)
    return mp.betainc(df / 2, mpf(1) / 2, 0, df / (df + t * t), regularized=True)


def chi2_sf(x, df):
    return mp.gammainc(mpf(df) / 2, mpf(x) / 2, mp.inf, regularized=True)


def solve(f, x0):
    return mp.findroot(f, mpf(x0))


def tq(p, df):  # upper quantile, p > 1/2
    return solve(lambda t: 1 - t_two_sided(t, df) / 2 - p, st.t.ppf(float(p), float(df)))


def chi2q(p, df):
    return solve(lambda x: 1 - chi2_sf(x, df) - p, st.chi2.ppf(float(p), float(df)))


def mean(x):
    return mp.fsum(x) / len(x)


def ss(x):
    m = mean(x)
    return mp.fsum([(v - m) ** 2 for v in x])


def var(x):
    return ss(x) / (len(x) - 1)


def F(x):
    return [float(v) for v in x]


# --- data -------------------------------------------------------------------------------------
A = array("kA", [4.9, 5.6, 3.1, 7.2, 6.05, 5.3, 4.4, 8.8, 5.0, 6.7, 2.5, 5.85])
B = array("kB", [5.4, 6.9, 4.1, 7.1, 6.6, 7.75, 4.0, 9.9, 5.2])
P = array("kPaired", [5.1, 5.2, 3.6, 7.9, 6.0, 6.1, 4.3, 9.6, 5.5, 6.9, 3.3, 5.8])
L = array("kLong", [round(5 + 2 * np.sin(1.7 * i) + 0.05 * (i % 11), 3) for i in range(40)])
E = array("kPositive", [0.31, 1.7, 0.05, 2.9, 0.88, 4.6, 1.1, 0.42, 3.3, 0.19, 7.4, 1.25, 0.67, 2.1, 5.2])
C = array("kCounts", [2, 0, 3, 1, 4, 2, 2, 5, 0, 1, 3, 2, 1, 6, 2, 0, 3, 4, 1, 2, 3, 1, 0, 2, 7, 1, 3, 2, 4, 1])
U = array("kDice", [1, 3, 0, 5, 2, 4, 4, 1, 0, 3, 5, 5, 2, 0, 1, 3, 4, 5, 5, 2, 1, 0, 3, 5, 4, 2, 5, 1, 3, 5, 0, 4, 5, 5, 2, 1])
R = array("kOutliers", [4.8, 5.1, 5.3, 4.6, 5.0, 5.2, 4.9, 5.4, 4.7, 5.05, 9.7, 12.0, -3.0])
# One value between 2c and 3c of the Hampel fit at c = 1.7, an even number of values.
H = array("kFarOutlier", [round(5 + 0.5 * np.sin(2.1 * i), 3) for i in range(31)] + [7.0])
V = array("kLarge", [103.1, 98.4, 101.7, 99.9, 97.2, 102.6, 100.3, 96.8, 104.0, 100.9])

# --- moments ----------------------------------------------------------------------------------
n = len(A)
mA, m2, m3, m4 = mean(A), ss(A) / n, None, None
m3 = mp.fsum([(x - mA) ** 3 for x in A]) / n
m4 = mp.fsum([(x - mA) ** 4 for x in A]) / n
emit("kMean", mA, np.mean(F(A)))
emit("kVariance", var(A), np.var(F(A), ddof=1))
emit("kSkewness", m3 / m2 ** 1.5, st.skew(F(A)))
emit("kExcessKurtosis", m4 / m2**2 - 3, st.kurtosis(F(A)))
arrays.append(("kCentralMoments", [float(mp.fsum([(x - mA) ** k for x in A]) / n) for k in range(1, 7)]))
arrays.append(("kRawMoments", [float(mp.fsum([x**k for x in A]) / n) for k in range(1, 7)]))
emit("kPopulationSd", mp.sqrt(m2), np.std(F(A)))
# Hosking's second L-moment from the sample Gini mean difference: l2 = mean |xi - xj| / 2.
l2 = mp.fsum([abs(a - b) for i, a in enumerate(A) for b in A[:i]]) / (n * (n - 1) / 2) / 2
emit("kLMomentSigma", l2 * mp.sqrt(mp.pi))

# --- normality --------------------------------------------------------------------------------
# Royston (1995), algorithm AS R94: the weights, W and the normal approximation of log(1 - W).
def poly(c, x):
    return mp.fsum([mpf(a) * x**i for i, a in enumerate(c)])


def shapiro(D):
    nn, s = len(D), sorted(D)
    m = [zq((mpf(i) - mpf(3) / 8) / (nn + mpf(1) / 4)) for i in range(1, nn + 1)]
    mm, x = mp.fsum([v * v for v in m]), 1 / mp.sqrt(nn)
    if nn == 3:
        a = [-mp.sqrt(mpf(1) / 2), mpf(0), mp.sqrt(mpf(1) / 2)]
    else:
        an = m[-1] / mp.sqrt(mm) + poly(("0", "0.221157", "-0.147981", "-2.07119", "4.434685", "-2.706056"), x)
        ends = [an]
        if nn > 5:
            ends.append(m[-2] / mp.sqrt(mm) + poly(("0", "0.042981", "-0.293762", "-1.752461", "5.682633", "-3.582633"), x))
        k = len(ends)
        phi_ = (mm - 2 * mp.fsum([v * v for v in m[-k:]])) / (1 - 2 * mp.fsum([v * v for v in ends]))
        a = [v / mp.sqrt(phi_) for v in m]
        for i, v in enumerate(ends):
            a[i], a[nn - 1 - i] = -v, v
    w = mp.fsum([c * v for c, v in zip(a, s)]) ** 2 / ss(D)
    if nn == 3:
        return w, 6 / mp.pi * (mp.asin(mp.sqrt(w)) - mp.asin(mp.sqrt(mpf(3) / 4)))
    y = mp.log(1 - w)
    if nn <= 11:
        y = -mp.log(mpf("-2.273") + mpf("0.459") * nn - y)
        mu = poly(("0.5440", "-0.39978", "0.025054", "-6.714e-4"), nn)
        sd = mp.exp(poly(("1.3822", "-0.77857", "0.062767", "-0.0020322"), nn))
    else:
        mu = poly(("-1.5861", "-0.31082", "-0.083751", "0.0038915"), mp.log(nn))
        sd = mp.exp(poly(("-0.4803", "-0.082676", "0.0030302"), mp.log(nn)))
    return w, phi((mu - y) / sd)


for tag, D in (("3", A[:3]), ("5", E[:5]), ("9", B), ("12", A), ("15", E), ("40", L)):
    (w, p), sp = shapiro(D), st.shapiro(F(D))
    emit("kShapiroW" + tag, w, sp.statistic)
    emit("kShapiroP" + tag, p, sp.pvalue)
for tag, D in (("12", A), ("40", L)):
    nn = len(D)
    dd = [x - mean(D) for x in D]
    k2 = mp.fsum([d**2 for d in dd]) / nn
    S, K = mp.fsum([d**3 for d in dd]) / nn / k2**1.5, mp.fsum([d**4 for d in dd]) / nn / k2**2 - 3
    jb = nn * (S**2 / 6 + K**2 / 24)
    sp = st.jarque_bera(F(D))
    emit("kJarqueBera" + tag, jb, sp.statistic)
    emit("kJarqueBeraP" + tag, chi2_sf(jb, 2), sp.pvalue)

# --- Gaussian intervals and t tests -----------------------------------------------------------
lo, hi = st.t.interval(0.95, n - 1, np.mean(F(A)), st.sem(F(A)))
h = tq(mpf("0.975"), n - 1) * mp.sqrt(var(A) / n)
emit("kMeanCiTLo", mA - h, lo)
emit("kMeanCiTHi", mA + h, hi)
h = zq(mpf("0.975")) * mp.sqrt(var(L) / len(L))  # n >= 30: normal critical value
emit("kMeanCiZLo", mean(L) - h)
emit("kMeanCiZHi", mean(L) + h)
h = zq(mpf("0.975")) * mp.sqrt(m2 / n)  # "variance known": the n-denominator variance is plugged in
emit("kMeanCiKnownLo", mA - h)
emit("kMeanCiKnownHi", mA + h)
emit("kVarCiLo", ss(A) / chi2q(mpf("0.975"), n - 1), float(ss(A)) / st.chi2.ppf(0.975, n - 1))
emit("kVarCiHi", ss(A) / chi2q(mpf("0.025"), n - 1), float(ss(A)) / st.chi2.ppf(0.025, n - 1))

t = (mA - mpf("4.5")) / mp.sqrt(var(A) / n)
sp = st.ttest_1samp(F(A), 4.5)
emit("kT1", t, sp.statistic)
emit("kT1P", t_two_sided(t, n - 1), sp.pvalue)
n2 = len(B)
pooled = (ss(A) + ss(B)) / (n + n2 - 2)
t = (mA - mean(B)) / mp.sqrt(pooled * (mpf(1) / n + mpf(1) / n2))
sp = st.ttest_ind(F(A), F(B))
emit("kT2", t, sp.statistic)
emit("kT2P", t_two_sided(t, n + n2 - 2), sp.pvalue)
va, vb = var(A) / n, var(B) / n2
t = (mA - mean(B)) / mp.sqrt(va + vb)
sp = st.ttest_ind(F(A), F(B), equal_var=False)
emit("kWelch", t, sp.statistic)
emit("kWelchP", t_two_sided(t, (va + vb) ** 2 / (va**2 / (n - 1) + vb**2 / (n2 - 1))), sp.pvalue)
D = [a - b for a, b in zip(A, P)]
t = mean(D) / mp.sqrt(var(D) / n)
sp = st.ttest_rel(F(A), F(P))
emit("kTPaired", t, sp.statistic)
emit("kTPairedP", t_two_sided(t, n - 1), sp.pvalue)

# --- normal-gamma posterior: prior mean 5, precision 2, shape 3, rate 4 ------------------------
pm, pk, pa, pb = mpf(5), mpf(2), mpf(3), mpf(4)
k = pk + n
mu = (pk * pm + mp.fsum(A)) / k
# The rate by completing the square over the data and the prior, not through the sample variance.
rate = pb + (pk * pm**2 + mp.fsum([x * x for x in A]) - k * mu**2) / 2
emit("kPosteriorMean", mu)
emit("kPosteriorRate", rate)
h = tq(mpf("0.95"), 2 * (pa + mpf(n) / 2)) * mp.sqrt(rate / ((pa + mpf(n) / 2) * k))
emit("kCredibleLo", mu - h)
emit("kCredibleHi", mu + h)


# --- M-estimators: the fixed point of the weighted mean and the weighted RMS (gaussian_analysis.h) --
def psi_over_r(r, kind, c):
    a = abs(r)
    if kind == "huber":
        return mpf(1) if a <= c else c / a
    if kind == "tukey":
        return (1 - (r / c) ** 2) ** 2 if a <= c else mpf(0)
    # Hampel's three-part redescending function with corners c, 2c, 3c (continuous at each corner).
    return mpf(1) if a <= c else c / a if a <= 2 * c else c * (3 * c - a) / (c * a) if a <= 3 * c else mpf(0)


def m_estimate(D, kind, c):
    def median(v):
        v = sorted(v)
        return (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2

    med = median(D)
    mad = median([abs(x - med) for x in D])
    loc, sc = med, mad * mpf("1.4826")
    for _ in range(3000):
        w = [psi_over_r((x - loc) / sc, kind, c) for x in D]
        nl = mp.fsum([a * x for a, x in zip(w, D)]) / mp.fsum(w)
        w2 = [mpf(1)] * len(D) if kind == "hampel" else [psi_over_r((x - nl) / sc, kind, c) for x in D]
        ns = mp.sqrt(mp.fsum([a * (x - nl) ** 2 for a, x in zip(w2, D)]) / mp.fsum(w))
        done = abs(nl - loc) + abs(ns - sc) < mpf(10) ** -30
        loc, sc = nl, ns
        if done:
            return loc, sc
    raise RuntimeError(kind + " did not converge")


for kind, c in (("huber", "1.345"), ("tukey", "4.685"), ("hampel", "1.7")):
    loc, sc = m_estimate(R, kind, mpf(float(c)))
    emit("k" + kind.capitalize() + "Loc", loc)
    emit("k" + kind.capitalize() + "Scale", sc)

loc, sc = m_estimate(H, "hampel", mpf(1.7))
assert 2 * 1.7 < (7 - loc) / sc < 3 * 1.7
emit("kHampelFarLoc", loc)
emit("kHampelFarScale", sc)

# --- goodness of fit --------------------------------------------------------------------------
for tag, D, cdf, name, args in (
    ("Gauss", A, lambda x: phi((x - mpf("5.5")) / mpf("1.5")), "norm", (5.5, 1.5)),
    ("Exp", E, lambda x: 1 - mp.exp(-x / 2), "expon", (0, 2)),
):
    s, nn = sorted(D), len(D)
    u = [cdf(x) for x in s]
    ks = max(max(mpf(i + 1) / nn - v, v - mpf(i) / nn) for i, v in enumerate(u))
    emit("kKs" + tag, ks, st.kstest(F(D), getattr(st, name)(*args).cdf).statistic)
    a2 = -nn - mp.fsum([(2 * i + 1) * (mp.log(u[i]) + mp.log(1 - u[nn - 1 - i])) for i in range(nn)]) / nn
    emit("kAd" + tag, a2)


def gauss_ll(D, mu, sd):
    return mp.fsum([-mp.log(sd) - mp.log(2 * mp.pi) / 2 - ((x - mu) / sd) ** 2 / 2 for x in D])


ll_r, ll_u = gauss_ll(A, mpf(5), mpf("1.5")), gauss_ll(A, mpf("5.5"), mpf("1.5"))
emit("kLr", 2 * (ll_u - ll_r))
emit("kLrP", chi2_sf(2 * (ll_u - ll_r), 1))
ll_far = gauss_ll(A, mpf(0), mpf("1.5"))
emit("kLrFar", 2 * (ll_u - ll_far))
emit("kLrFarP", chi2_sf(2 * (ll_u - ll_far), 1))
ll = gauss_ll(A, mpf("5.5"), mpf("1.5"))
emit("kLogLik", ll, np.sum(st.norm.logpdf(F(A), 5.5, 1.5)))
emit("kAic", 4 - 2 * ll)
emit("kBic", 2 * mp.log(n) - 2 * ll)
emit("kAicc", 4 - 2 * ll + mpf(12) / (n - 3))


# Pearson's statistic, cells merged from the left until the expected count is 5; the rest is the last.
def pearson(obs, exp):
    return mp.fsum([(o - e) ** 2 / e for o, e in zip(obs, exp)])


obs = [U.count(k) for k in range(6)]
x2 = pearson(obs, [mpf(len(U)) / 6] * 6)
sp = st.chisquare(obs)
emit("kDiceChi2", x2, sp.statistic)
emit("kDiceP", chi2_sf(x2, 5), sp.pvalue)
x2 = pearson([10] * 5 + [150], [mpf(200) / 6] * 6)  # a loaded die: a p-value far below 1e-16
sp = st.chisquare([10] * 5 + [150])
emit("kLoadedChi2", x2, sp.statistic)
emit("kLoadedP", chi2_sf(x2, 5), sp.pvalue)
lam, nc = mpf(2), len(C)
pois = [mp.exp(-lam) * lam**k / mp.factorial(k) for k in range(60)]


# Cells from 0 up, each closed once it expects 5; a rest that expects less than 5 joins the last cell.
ends, last = [], -1
for k in range(50):
    if nc * mp.fsum(pois[last + 1 : k + 1]) >= 5:
        if nc * mp.fsum(pois[k + 1 :]) < 5:
            break
        ends.append(k)
        last = k
lo = [0] + [k + 1 for k in ends]
hi = ends + [len(pois) - 1]
o = [sum(a <= c <= b for c in C) for a, b in zip(lo, hi)]
e = [nc * mp.fsum(pois[a : b + 1]) for a, b in zip(lo, hi)]
print("Poisson cells:", lo, o, [float(x) for x in e])
x2 = pearson(o, e)
sp = st.chisquare(o, F(e), sum_check=False)
emit("kPoissonChi2", x2, sp.statistic)
emit("kPoissonChi2GivenP", chi2_sf(x2, len(o) - 1), sp.pvalue)
emit("kPoissonChi2FittedP", chi2_sf(x2, len(o) - 2))  # the rate counts as estimated
# A die that never shows a 1 or a 6 in 30 rolls.
sp = st.chisquare([0, 7, 8, 7, 8, 0])
emit("kTwoFacesMissingChi2", pearson([0, 7, 8, 7, 8, 0], [mpf(5)] * 6), sp.statistic)
emit("kTwoFacesMissingP", chi2_sf(mpf(226) / 5 - 30, 5), sp.pvalue)

# --- Kolmogorov-Smirnov and Anderson-Darling p-values ------------------------------------------
# Twice the exact one-sided tail (Birnbaum and Tingey), which is the two-sided one from D = 1/2 up.
def ks_tail(nn, d):
    d = mpf(d)
    return 2 * d * mp.fsum([mp.binomial(nn, j) * (d + mpf(j) / nn) ** (j - 1) * (1 - d - mpf(j) / nn) ** (nn - j)
                            for j in range(nn) if d + mpf(j) / nn < 1])


KS = [(1, 0.75), (2, 0.5), (5, 0.875), (10, 0.5), (50, 0.25), (200, 0.125), (200, 0.0859375), (1000, 0.0625)]
arrays.append(("kKsN", [float(a) for a, _ in KS]))
arrays.append(("kKsD", [b for _, b in KS]))
arrays.append(("kKsTail", [float(ks_tail(a, b)) for a, b in KS]))
for (a, b), v in zip(KS, arrays[-1][1]):
    assert abs(v / st.kstwo.sf(b, a) - 1) < (1e-9 if b >= 0.5 else 2e-4), (a, b, v)
KB = [(5, 0.25), (20, 0.125), (50, 0.125), (200, 0.0625), (1000, 0.03125)]  # the body
arrays.append(("kKsBodyN", [float(a) for a, _ in KB]))
arrays.append(("kKsBodyD", [b for _, b in KB]))
arrays.append(("kKsBodyP", [float(st.kstwo.sf(b, a)) for a, b in KB]))


# The distribution function of the limiting Anderson-Darling law (Anderson and Darling 1952).
def ad_p(z):
    z = mpf(z)

    def term(j):
        c = (4 * j + 1) ** 2 * mp.pi**2 / (8 * z)
        cut = mp.sqrt(120 / c)
        return (mp.binomial(mpf(-1) / 2, j) * (4 * j + 1) * mp.exp(-c) *
                mp.quad(lambda w: mp.exp(z / (8 * (w * w + 1)) - c * w * w), [0, cut / 16, cut / 4, cut]))

    return 1 - mp.sqrt(2 * mp.pi) / z * mp.fsum([term(j) for j in range(int(5 * mp.sqrt(z)) + 6)])


Z2 = array("kAdA", [0.0625, 0.25, 0.5, 1.0, 2.0, 2.5, 3.875, 6.0, 10.0, 20.0])
arrays.append(("kAdP", [float(ad_p(z)) for z in Z2]))
emit("kAdGaussP", ad_p(dict(values)["kAdGauss"]))
emit("kAdExpP", ad_p(dict(values)["kAdExp"]))

# --- Poisson and exponential rates ------------------------------------------------------------
T = mp.fsum(C)
emit("kPoissonCiLo", chi2q(mpf("0.025"), 2 * T) / (2 * nc), st.chi2.ppf(0.025, 2 * float(T)) / (2 * nc))
emit("kPoissonCiHi", chi2q(mpf("0.975"), 2 * T + 2) / (2 * nc), st.chi2.ppf(0.975, 2 * float(T) + 2) / (2 * nc))
emit("kDispersion", var(C) / mean(C))
emit("kDispersionP", chi2_sf(ss(C) / mean(C), nc - 1), st.chi2.sf(float(ss(C) / mean(C)), nc - 1))
p0 = mp.exp(-mean(C))
z = (C.count(0) - nc * p0) / mp.sqrt(nc * p0 * (1 - p0 - mean(C) * p0))  # score test, rate estimated
emit("kZeros", z)
emit("kZerosP", phi(-z))
xs = [mpf(i) for i in range(1, nc + 1)]
sxx, sxy = ss(xs), mp.fsum([(x - mean(xs)) * (y - mean(C)) for x, y in zip(xs, C)])
r2 = sxy**2 / (sxx * ss(C))
t = mp.sign(sxy) * mp.sqrt(r2 * (nc - 2) / (1 - r2))  # the slope's t through the correlation
sp = st.linregress(F(xs), F(C))
emit("kTrend", t, sp.slope / sp.stderr)
emit("kTrendP", t_two_sided(t, nc - 2), sp.pvalue)
TE = mp.fsum(E)
emit("kExpCiLo", chi2q(mpf("0.025"), 2 * len(E)) / (2 * TE))
emit("kExpCiHi", chi2q(mpf("0.975"), 2 * len(E)) / (2 * TE))
cv = mp.sqrt(var(E)) / mean(E)
emit("kCv", abs(cv - 1), abs(st.variation(F(E), ddof=1) - 1))
emit("kCvP", 2 * phi(-abs(cv - 1) * mp.sqrt(len(E))))
h = zq(mpf("0.975")) * mp.sqrt(ss(V)) / len(V)
emit("kGammaCiLo", mean(V) - h)
emit("kGammaCiHi", mean(V) + h)

# --- binomial ---------------------------------------------------------------------------------
ci = st.binomtest(7, 20).proportion_ci(0.95, "exact")
bq = lambda p, a, b: solve(lambda x: mp.betainc(a, b, 0, x, regularized=True) - p, st.beta.ppf(float(p), a, b))
emit("kCpLo", bq(mpf("0.025"), 7, 14), ci.low)
emit("kCpHi", bq(mpf("0.975"), 8, 13), ci.high)
z = (mpf(7) / 20 - mpf("0.5")) / mp.sqrt(mpf("0.25") / 20)
emit("kPropZ", z)
emit("kPropP", 2 * phi(-abs(z)))
pp = mpf(7 + 19) / (20 + 30)
z = (mpf(7) / 20 - mpf(19) / 30) / mp.sqrt(pp * (1 - pp) * (mpf(1) / 20 + mpf(1) / 30))
emit("kProp2Z", z)
emit("kProp2P", 2 * phi(-abs(z)), st.chi2_contingency([[7, 13], [19, 11]], correction=False).pvalue)

# --- runs test (Wald-Wolfowitz about the median, ties dropped) ---------------------------------
med = (sorted(L)[19] + sorted(L)[20]) / 2
sg = [x > med for x in L if x != med]
runs = 1 + sum(a != b for a, b in zip(sg, sg[1:]))
n1, n0 = mpf(sum(sg)), mpf(len(sg) - sum(sg))
N = n1 + n0
z = (runs - (1 + 2 * n1 * n0 / N)) / mp.sqrt(2 * n1 * n0 * (2 * n1 * n0 - N) / (N**2 * (N - 1)))
emit("kRunsZ", z)
emit("kRunsP", 2 * phi(-abs(z)))

# --- leave-one-out with the exponential law: rate = 1 / mean of the rest -----------------------
loo = []
for i, x in enumerate(E):
    m = (TE - x) / (len(E) - 1)
    loo.append(-mp.log(m) - x / m)
arrays.append(("kLooSorted", sorted(float(x) for x in loo)))
emit("kLoo", mp.fsum(loo))

# --- logSumExp and erf ------------------------------------------------------------------------
X = array("kLogs", [round(6 * np.sin(2.3 * i) - 0.02 * i, 3) for i in range(67)])
arrays.append(("kLogSumExp", [float(mp.log(mp.fsum([mp.exp(x) for x in X[:k]]))) for k in range(1, 68)]))
Z = array("kErfX", [0.0, 5e-324, 1e-300, 1e-9, 0.01, 0.1, 0.25, 0.46, 0.5, 0.75, 0.84, 0.9, 1.0, 1.25, 1.3, 1.75, 2.0, 2.4,
                    2.85, 3.0, 3.5, 4.0, 4.6, 5.2, 5.8, 5.95, 6.5, 30.0])
arrays.append(("kErf", [float(mp.erf(z)) for z in Z]))
W = array("kErfcX", [-6.5, -3.0, -1.0, -0.3, -0.01, 0.0, 0.01, 0.3, 0.46, 0.5, 0.84, 1.0, 1.25, 2.0, 2.85, 4.0, 6.0, 10.0, 20.0, 26.0])
arrays.append(("kErfc", [float(mp.erfc(w)) for w in W]))

lines = ["// Generated by scripts/gen_analysis_reference_values.py (mpmath, 50 digits; SciPy where it has the",
         "// same statistic). DO NOT EDIT: regenerate.", ""]
for name, xs in arrays:
    lines.append(f"const std::vector<double> {name} = {{")
    lines += ["    " + ", ".join(repr(x) for x in xs[i:i + 4]) + "," for i in range(0, len(xs), 4)]
    lines.append("};")
lines.append("")
lines += [f"constexpr double {k} = {v!r};" for k, v in values]
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print(len(values), "values,", len(arrays), "arrays")
