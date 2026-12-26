# Placement probes on I, 2026-12-26

MacBookPro9,1 (i7-3820QM, Ivy Bridge, Linux Mint, kernel 7.0.0-56), GCC 13.3.0,
AVX without FMA, at `dd5615ea`, 11:19–13:46, governor `schedutil`. No compiler
warning, self-test passed, no standby event. Runbook and verdicts: `PLAN.md`,
"Probe runbook".

`report.md`, `machine.json`, the CSVs and `logs/` are the one full run, five
passes. No mode was repeated.

**An earlier start does not count.** The run of 2026-12-25, 23:14, stopped in
pass 1 when its terminal closed: `systemd-inhibit` resets signals, which undoes
`nohup`. Its files are not here.

## Steadiness

Cells whose passes differ by more than 10%: `alias` 2% (without `buffered`),
`pages` 2% (controls), `blocking` 0%, `scratch` 1%, `params` 5%. The clock pin
held in all 25 passes: no cell off its level, none irregular.

## F1: `alias` and `pages` do not conflict

The library's only slow offset is 24 bytes, in all five passes and at both input
alignments: Gaussian LogPDF 1.93–1.97×, Laplace LogPDF 1.55–1.56×, Uniform CDF
1.00×. `pages` does not time 24 bytes. The bare AVX forward loop is 5.1–5.3× slow
there; walked backward it is not, but is 1.1–1.3× slow with the output 4,000–4,080
bytes past the input (SSE2 loop 1.2–1.36×).

## F9: the output's alignment

Gaussian LogPDF, 1,024 elements, against both buffers on a 32-byte boundary:

| Input off by | Output off by | ns | Ratio |
|---|---|---|---|
| 0 | 0 | 0.697 | 1.00× |
| 16 | 0 | 0.743 | 1.07× |
| 0 | 16 | 1.265 | 1.81× |
| 16 | 16 | 1.254 | 1.80× |

The 16-byte rows include the output 16 bytes past the input, an F1 offset; half a
page further on they read 0.713 and 1.215 ns.

## Slow cells

Cell-passes whose fastest call took over 2× the cell's best (C's
`slow_split.py`):

| Mode, cells | I | C |
|---|---|---|
| `alias` | 2 of 3,420 | 0 of 4,560 |
| `pages`, controls | 0 of 1,620 | 0 of 1,620 |
| `pages`, near an alias, n 1,024 | 6 of 540 | 18 of 540 |
| `pages`, near an alias, larger n | 0 of 1,080 | 0 of 1,080 |

All eight are bare loops near an alias (32, 80, 4,032 and 4,064 bytes), 2.0–4.5×.
From 16,384 elements up no library cell's near-to-control ratio moved by more
than 0.10 between passes; on C 24 of 108 did.
