# Placement probes on M, 2026-12-26

Mac mini (Apple M1, macOS 27.3.1), AppleClang 21.0.0, NEON, at `2bf89708`,
17:26–18:07. No compiler warning, self-test passed, no standby event. The probe
tooling needed no change for Apple Silicon. Runbook and verdicts: `PLAN.md`,
"Probe runbook".

| File | What it is |
|---|---|
| `report.md`, `machine.json`, the CSVs, `logs/` | the one full run, five passes; no mode was repeated |
| `core_class.py` | counts cells timed on an efficiency core, by the reference clock |

**Machine state.** Time Machine and Backblaze were off. The user's background
processes (Spotlight, media analysis, Siri, OneDrive and the like) were
suspended (SIGSTOP) during the run and resumed after it. The CPU gates read
6.3–9.2% against the limit of 15%.

## Steadiness

Cells whose passes differ by more than 10%: `alias` 1% (without `buffered`),
`pages` 6% (controls), `blocking` 1%, `params` 2%.

macOS cannot pin a thread, so a whole cell can run on an efficiency core. None of
the 7,255 readings here did. In a smoke run beside the test suite 22% of the
`alias` cells did, so check with `core_class.py` after any run on M.

No cell-pass took over 2× its cell's best (C's `slow_split.py`): M has neither
K's slow cells nor C's.

## F1: one kernel at one size

`alias` shows no slow offset. `pages` shows Gaussian LogPDF slow at 16,384
elements only. Median of near ÷ control over the five passes, and the passes
above 1.15×:

| Bytes past the input | Input aligned | Input 16 bytes off |
|---|---|---|
| 128 | not above 1.15× | 1.16×, 3 of 5 |
| 256 | 1.25×, 5 of 5 | 1.23×, 5 of 5 |
| 1,024 | 1.24×, 5 of 5 | 1.21×, 4 of 5 |

At 1,024 and 32,768 elements no library kernel is slow, and no bare loop is slow
at any size. At 16,384 elements each buffer is 128 KiB, the size of the L1 data
cache, so a cache effect is likelier than an address collision [not tested].

**Page size.** The probe steps in 4 KiB pages; macOS on M1 uses 16 KiB. Its 32
spacings therefore cover 8 system pages, and "4 KiB alias" is the probe's
period, not one known to matter on this chip.

## F9

The library's kernels do not care. The bare forward loop costs about 1.45× (0.149
against 0.102 ns) with the output off a 16-byte boundary, which the report shows
only as "misalignment alone".

## F2

Gaussian LogPDF, ns per element in each pass:

| n | Whole | Blocks of 1,024 |
|---|---|---|
| 102,400 | 0.688–0.706 | 0.758–0.793 |
| 512,000 | 0.877–0.898 | 0.765–0.798 |

The ranges do not overlap, so both the one gain and the one loss are real.
