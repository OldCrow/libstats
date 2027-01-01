#!/usr/bin/env python3
"""Coefficients of the Weibull central moments at large shape (src/weibull.cpp).

With e = 1/k and g_n = Gamma(1 + n e), the moments over powers of the mean are
  m2 = g2/g1^2 - 1                         = e^2 * sum A_i e^i
  m3 = g3/g1^3 - 3 g2/g1^2 + 2             = e^3 * sum B_i e^i
  m4 = g4/g1^4 - 4 g3/g1^3 + 6 g2/g1^2 - 3 = e^4 * sum C_i e^i
from log Gamma(1 + x) = -gamma x + sum_{j>=2} (-1)^j zeta(j) x^j / j. The lower powers of e cancel
exactly; formed from rounded g_n they leave noise. Usage: gen_weibull_moment_series.py
"""
from mpmath import euler, fsum, mp, mpf, nstr, zeta

mp.dps = 80
ORDER = 70
TERMS = 30
SHAPE_CUT = 16


def exp_series(c):
    e = [mpf(1)] + [mpf(0)] * (len(c) - 1)
    for n in range(1, len(c)):
        e[n] = fsum(j * c[j] * e[n - j] for j in range(1, n + 1)) / n
    return e


log_gamma = [mpf(0), -euler] + [(-1) ** j * zeta(j) / j for j in range(2, ORDER)]
ratio = {
    n: exp_series([c * (mpf(n) ** j - n) for j, c in enumerate(log_gamma)]) for n in (2, 3, 4)
}
m2 = ratio[2]
m3 = [a - 3 * b for a, b in zip(ratio[3], ratio[2])]
m4 = [a - 4 * b + 6 * c for a, b, c in zip(ratio[4], ratio[3], ratio[2])]

for name, series in (("A", m2[2:]), ("B", m3[3:]), ("C", m4[4:])):
    e = mpf(1) / SHAPE_CUT
    tail = abs(fsum(c * e**i for i, c in enumerate(series) if i >= TERMS) / series[0])
    print(f"// k{name}: truncation {nstr(tail, 2)} relative at k = {SHAPE_CUT}")
    for c in series[:TERMS]:
        print(f"    {float(c)!r},")
