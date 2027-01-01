#!/usr/bin/env python3
"""Generate tests/cancellation_vectors.inc: mpmath references for values that libstats forms from
nearly equal terms (moments, entropies, fits, Anderson-Darling).

Each formula below is the textbook one, evaluated with enough digits (mp.dps = 120) that its
cancellation does not matter. Fit data are 1 + z * 2^-m with integer z, or integers, so the test
builds the same doubles exactly. Usage: gen_cancellation_vectors.py > tests/cancellation_vectors.inc
"""
from mpmath import (besseli, digamma, erfc, exp, findroot, fsum, gamma, log, loggamma, mp, mpf,
                    sqrt)

mp.dps = 120
rows = []


def row(kind, p, q, value, tol):
    rows.append(f"    {{Kind::{kind}, {float(p)!r}, {float(q)!r}, {float(value)!r}, {tol}}},")


def h_gamma(a):
    return a + loggamma(a) + (1 - a) * digamma(a)


def lbeta(a, b):
    return loggamma(a) + loggamma(b) - loggamma(a + b)


# Shared helpers, on both sides of their series limits
for x in (0.5, 3.0, 15.75, 16.0, 1e3, 1e10):
    m = mpf(x)
    row("LogMinusDigamma", x, 0, log(m) - digamma(m), 1e-13)
    row("TrigammaMinusInverse", x, 0, mp.psi(1, m) - 1 / m, 1e-13)
for b, a in ((0.5, 2.0), (15.75, 0.5), (16.0, 0.5), (1e5, 3.0), (1e10, 0.5), (1e10, 1e12)):
    row("DigammaStep", b, a, digamma(mpf(b) + mpf(a)) - digamma(mpf(b)), 1e-13)
for a in (0.5, 99.0, 100.0, 1e6, 1e12):
    row("UnitGammaEntropy", a, 0, h_gamma(mpf(a)), 1e-12)
for x, c in ((1.0, 1.0 + 2.0**-30), (3.0, 2.0), (1e-15, 1000.0), (1e6, 1.0)):
    t = mpf(x) / mpf(c)
    row("LogRatioDeficit", x, c, log(t) - (t - 1), 1e-13)

# Weibull(k, 1): just below k = 16 the direct kurtosis keeps about eleven digits
for k in (0.5, 2.0, 15.5, 16.0, 300.0, 1e4, 1e6, 1e10, 1e13):
    e = 1 / mpf(k)
    g1, g2, g3, g4 = (gamma(1 + n * e) for n in (1, 2, 3, 4))
    v = g2 - g1**2
    row("WeibullVariance", k, 1, v, 1e-12)
    row("WeibullSkewness", k, 1, (g3 - 3 * g1 * g2 + 2 * g1**3) / v**mpf(1.5), 2e-11)
    row("WeibullKurtosis", k, 1, (g4 - 4 * g1 * g3 + 6 * g1**2 * g2 - 3 * g1**4) / v**2 - 3, 5e-11)
for s in (1.0, 1e-2, 1e-4, 1e-6, 1e-8):
    w = exp(mpf(s) ** 2)
    row("LogNormalSkewness", 0, s, (w + 2) * sqrt(w - 1), 1e-13)
    row("LogNormalKurtosis", 0, s, w**4 + 2 * w**3 + 3 * w**2 - 6, 1e-13)
for a, b in ((0.5, 3.0), (1e3, 2e3), (1e6, 3.0), (3.0, 1e9), (1e13, 1e13)):
    a_, b_ = mpf(a), mpf(b)
    s = a_ + b_
    row("BetaEntropy", a, b,
        lbeta(a_, b_) - (a_ - 1) * digamma(a_) - (b_ - 1) * digamma(b_) + (s - 2) * digamma(s), 1e-12)
    h, k = a_ / 2, b_ / 2
    row("FEntropy", a, b,
        lbeta(h, k) + log(b_ / a_) - (h - 1) * digamma(h) - (k + 1) * digamma(k)
        + (h + k) * digamma(h + k), 1e-11)
for v in (1.0, 30.0, 1e4, 1e9, 1e13):
    n = mpf(v)
    row("StudentTEntropy", v, 0,
        (n + 1) / 2 * (digamma((n + 1) / 2) - digamma(n / 2)) + log(sqrt(n)) + lbeta(n / 2, mpf(1) / 2),
        1e-12)
    row("InverseGammaEntropy", v, 2, n + log(mpf(2)) + loggamma(n) - (1 + n) * digamma(n), 1e-12)

# Fits. Gamma and inverse gamma: shape from log(mean) - mean(log) of the data or its reciprocals.
Z = (-3, -1, 0, 1, 4)


def solve(f, x0):
    return findroot(f, (x0, x0 * (1 + mpf(10) ** -6)), tol=mpf(10) ** -150, maxsteps=200)


def gamma_shape(x):
    s = log(fsum(x) / len(x)) - fsum(log(v) for v in x) / len(x)
    return solve(lambda a: log(a) - digamma(a) - s, 1 / (2 * s))


for m, tol in ((3, 1e-12), (15, 1e-9), (25, 1e-6)):
    x = [1 + z * mpf(2) ** -m for z in Z]
    row("GammaFitShape", m, 0, gamma_shape(x), 1e-11)
    if m < 25:
        row("InverseGammaFitShape", m, 0, gamma_shape([1 / v for v in x]), tol)
for m, tol in ((3, 1e-12), (12, 1e-7)):
    x = [(1 + z * mpf(2) ** -m) / 4 for z in Z]
    lx, l1 = fsum(map(log, x)) / 5, fsum(log(1 - v) for v in x) / 5
    mean = fsum(x) / 5
    c = mean * (1 - mean) / (fsum((v - mean) ** 2 for v in x) / 5) - 1
    a, b = findroot(lambda a, b: (digamma(a) - digamma(a + b) - lx, digamma(b) - digamma(a + b) - l1),
                    (mean * c, (1 - mean) * c), tol=mpf(10) ** -100, maxsteps=100)
    row("BetaFitAlpha", m, 0, a, tol)
    row("BetaFitBeta", m, 0, b, tol)
for centre, d in ((10, 6), (10**6, 1001), (10**8, 10001)):
    k = [mpf(centre - d), mpf(centre + d)]
    mean = mpf(centre)
    row("NegativeBinomialFitR", centre, d,
        solve(lambda r: fsum(digamma(v + r) - digamma(r) for v in k) + 2 * log(r / (r + mean)),
              mean**2 / (mpf(d) ** 2 - mean)), 1e-7)

# F: an F(2, 2)-like sample whose likelihood is nearly flat in d1, and its reciprocal. The unknowns
# are log(d1/2) and log(d2/2).
mp.dps = 50
F_DATA = (0.46487636943947175, 3.9462388300119251, 1.7987150867619823)


def f_scores(p, q):
    a, b, s = exp(p), exp(q), exp(p) + exp(q)
    lx = [log(mpf(v)) for v in F_DATA]
    soft = fsum(log(1 + exp(p - q + v)) for v in lx) / 3
    t = fsum(1 / (1 + exp(q - p - v)) for v in lx) / 3
    return (p - q + fsum(lx) / 3 - soft + digamma(s) - digamma(a) + 1 - s * t / a,
            digamma(s) - digamma(b) - soft - (a - s * t) / b)


p, q = findroot(f_scores, (log(mpf(2437)), log(mpf("1.444"))), tol=mpf(10) ** -50, maxsteps=100)
row("FFitD1", 0, 0, 2 * exp(p), 1e-7)
row("FFitD2", 0, 0, 2 * exp(q), 1e-9)

for m, tol in ((1, 1e-12), (18, 1e-12)):
    x = [z * mpf(2) ** -m for z in (-2, -1, 0, 1, 2)]
    r1 = fsum(1 - mp.cos(v) for v in x) / 5
    if m == 1:
        k = solve(lambda k: 1 - besseli(1, k) / besseli(0, k) - r1, 1 / (2 * r1))
    else:  # 1 - I1/I0 = 1/(2k) + 1/(8k^2) + 1/(8k^3) + ...; the next term is below 1e-38 here
        k = solve(lambda k: 1 / (2 * k) + 1 / (8 * k**2) + 1 / (8 * k**3) - r1, 1 / (2 * r1))
    row("VonMisesFitKappa", m, 0, k, tol)
mp.dps = 120

# Anderson-Darling against N(0, 1): six central points and one far out on either side
for last in (2.0, 8.0, 8.5, 10.0, 30.0):
    x = [mpf(v) for v in (-1.5, -1, -0.5, 0, 0.5, 1, last)]
    n = len(x)
    lower = [erfc(-v / sqrt(mpf(2))) / 2 for v in x]
    upper = [erfc(v / sqrt(mpf(2))) / 2 for v in x]
    a2 = -n - fsum((2 * i + 1) * (log(lower[i]) + log(upper[n - 1 - i])) for i in range(n)) / n
    row("AndersonDarling", last, 1, a2, 1e-12)
    row("AndersonDarling", last, -1, a2, 1e-12)

print("// Generated by scripts/gen_cancellation_vectors.py (mpmath, 120 digits). Do not edit.")
print("// {kind, first parameter, second parameter, reference, relative tolerance}")
print("// clang-format off")
print("\n".join(rows))
print("// clang-format on")
