# One kernel source for every tier: two prototypes (2026-12-27)

For "Step 4.2 plan" in `PLAN.md`. `k.cpp` holds Uniform's density and Exponential's log-density over a
small vector wrapper; `build.sh` compiles it for SSE2, AVX, AVX2 and AVX-512 with GCC 15.2 and Clang 23
(WSL2 on Z) and counts masked constants and masked stores in the objects: none in any. The edges are
settled in the same pass, with the edge values passed in at run time.

ns per element, best of 20,000 calls of 4,096 elements, half the inputs out of support for the first
kernel and a quarter for the second. Both compilers agree within 0.02. Not a quiet run.

| Kernel | SSE2 | AVX | AVX2 | AVX-512 |
|---|---|---|---|---|
| range constant (Uniform PDF) | 0.32–0.34 | 0.11 | 0.11 | 0.13 |
| affine above a bound (Exponential LogPDF) | 0.22 | 0.11 | 0.11 | 0.11 |

NEON was not tried, and neither was a kernel that calls `exp` or `log`.
