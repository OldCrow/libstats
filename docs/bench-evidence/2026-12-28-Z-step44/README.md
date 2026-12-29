# Step 4.4 check on Z, 2026-12-28

Zen 4, AVX-512, clang-cl 23.1.7. Old `ce9a9429` (before step 4.4), new
`191386bc`. Five passes behind the 8% CPU gate, 19:44 to 20:39; every gate
settled at once, no standby. Runbook and limits: `PLAN.md`, "4.4 check runbook".
The verdicts are in `report.md`. K and I decide F2 and F9, not Z.

**New against old: the limit is met.** No cell loses more than 10%; the worst
is 1.01×. Gaussian LogPDF takes 0.28–0.42 of its old time, Gaussian PDF
0.84–0.87, Student-t LogPDF 0.92–0.95, Logistic LogPDF 0.92, Gaussian CDF
0.98–1.00. The rows step 4.4 left alone stay within 0.96–1.01.

**F2, blocks of 1,024: no gain.** Best 1.01×; 1.06× in the estimate without the
calls (Pareto LogPDF).

**F9, short first block: fails its limits.** It brings Uniform PDF (from 16,384
elements) and HalfNormal LogPDF (at 102,400) to 1.10× or less, but costs
Exponential LogPDF 1.10–1.13× and HalfNormal LogPDF 1.04–1.06× at 4,096 and
16,384.

**F1, page spacings (no limit).** Gaussian LogPDF's worst spacing at 1,024
elements reads 12.9× its median spacing, against 2.3× before. The faster kernel
explains part: its usual time fell from 0.26 to 0.07 ns. The rest is the pass.
Worst ns per element at 1,024 elements, output 64 bytes past the input:

| Kernel | old, passes 1–5 | new, passes 1–5 |
|---|---|---|
| Gaussian LogPDF | 0.61, 0.95, 0.61, 0.60, 0.96 | 0.56, 1.03, 0.57, 1.05, 1.03 |
| Laplace LogPDF | 0.53, 0.97, 0.53, 0.53, 0.98 | 0.53, 0.98, 0.53, 1.00, 0.98 |
| Uniform CDF | 0.75, 1.22, 0.75, 0.75, 1.22 | 0.75, 1.22, 0.75, 1.24, 1.22 |

Each pass is at one of two levels, the same one for all three kernels, in both
builds. The pages a process gets would explain that [not tested]. Averaged over
the 32 spacings, the new Gaussian LogPDF is faster at every offset (64 bytes:
0.12 against 0.31 ns).

**Steadiness.** `spacings` with the new build has 64 of 192 control cells
unsteady, over the runbook's tenth. One pass does it: pass 4 ran slow at 1,024
elements (controls up to 12% slower). Without it, 6 of 192. The other modes
have 3–6%. Accepted without a repeat [user, 2026-12-28]: this mode has no limit.
