# Step 4.4 check on C, 2026-12-29

MacBookPro16,1 (i9-9880H, Coffee Lake, macOS 26.7.5), AppleClang 21.0.0, AVX2.
Old `ce9a9429` (before step 4.4), new `3ed57937`. No compiler warning in any
build, no standby event. Runbook and limits: `PLAN.md`, "4.4 check runbook".
K and I decide F2 and F9, not C.

| File | What it is |
|---|---|
| `report.md`, `machine.json`, the CSVs, `logs/` | steps 4.3 to 4.4: five passes, 08:12–10:00 |
| `slowcells-new_1.csv.gz` | compressed: the CSV is over the commit hook's 1,000 KB; unpack it before running `step44_analyze.py` |
| `report-step42.md` | step 4.1 (`1b5d45f8`) to `3ed57937`: three passes, 10:00–10:44 |
| `student-t-trace.md`, `student_t_trace.cpp` | the cause of the Student-t loss |
| `pad_jumps.py` | prototype: pads jumps with AppleClang's own assembler |
| `bits-42.txt`, `bits-44.txt` | `sweep_ab.sh`, 2026-12-28 |

**The clock pin stood down in all 47 passes**, 36–98% of its level samples off
the level (limit 10%). In C's probes of 25 December it stood down in 6 of 25, at
14–40%. Every time here is unpinned.

## Against the limits

**New against old (4.4): met.** No cell loses more than 10%; the worst median is
1.04×. Gaussian LogPDF takes 0.34–0.69 of its old time, Gaussian PDF 0.77–0.98,
Student-t LogPDF 0.81 at 512,000 elements and 1.04 at 1,024 and 4,096.

**Step 4.2: not met.** Student-t LogPDF is over 1.05× against 4.1 in all three
passes at 1,024 elements (1.10×, 1.07–1.11) and at 4,096 (1.08×, 1.07–1.09); it
is at the limit at 16,384 and 32,768 (1.05×) and gains from 102,400 up. No other
row is over. Traced: step 4.2 costs nothing; one commit each of steps 4.3 and 4.4
moved a scalar loop to a slow address (`student-t-trace.md`). AppleClang 21 ignores
the option that should prevent this, so a comparison of old against new can depend on
placement. In a check of 42 rows only Student-t's densities and Cauchy LogPDF moved by
over 2%. F2 and F9 compare calls within one build, so they are not affected this way.

**Bits.** Step 4.4: 0 differ, 143 of 143 tests pass. Step 4.2 ends in `RESULT:
FAIL`: 6 fixed-grid rows moved, Gumbel PDF and LogPDF of a NaN input, in the
NaN's sign only. The step 4.2 plan sets that aside ("NaN sign aside");
`compare_sweeps.py` does not. Accepted [user, 2026-12-29], as on K. The off-grid rows and 17,169 batch hashes are equal.

**F2, blocks of 1,024: gains at 512,000 elements only.**

| Row at 512,000 | 4.4 run | 4.2 run |
|---|---|---|
| Pareto LogPDF | 1.27× | 1.27× |
| Gaussian CDF | 1.20× | 1.18× |
| HalfNormal PDF | 1.15× | 1.08× |
| Gaussian PDF | 1.09× | 1.10× (just over) |

At 102,400 the best is 1.04×.

**F9, short first block: fails its limits.** No row is over 1.10× when off, so
there is nothing to cure, and 31 of 72 rows lose more than 3% with it.

**Slow cells: a slow spell can fill a 0.25 s cell.** The longest lasted 347 ms;
passes 2, 3 and 5 each had one over 340 ms. Of the 250 ms cells, 2 of 1,200 were
slow, one of them throughout; of the 400 ms cells, 0 of 750. Closed [user,
2026-12-29]: C has no step 5 sitting, and K met the limit.

## Steadiness: over a tenth in every mode of the 4.4 run

| Mode | 4.4 run | the same without its worst pass | 4.2 run |
|---|---|---|---|
| `align`, new | 19 of 180 (10.6%) | 13 | 15 of 180 (8.3%) |
| `align`, old | 22 of 180 (12.2%) | 13 | 8 of 180 (4.4%) |
| `blocking`, new | 21 of 140 (15.0%) | 15 | 10 of 140 (7.1%) |
| `blocking`, old | 15 of 140 (10.7%) | 10 | 5 of 140 (3.6%) |
| `spacings`, controls, new and old | 54 and 85 of 192 | – | – |

The runbook asks for a repeat of `blocking` and `align`; closed without one [user,
2026-12-29], since K's repeat was no steadier. No single pass causes
it: each pass's typical cell is within 1% of the median of all passes. The 4.2
run has three passes, not five, which alone lowers its counts.

## Machine state

Suspended during the runs: `photolibraryd`, `cloudphotod`, `corespotlightd`,
`spotlightknowledged`, `knowledgeconstructiond`, `suggestd`. On 25 December nine
were. `photoanalysisd` and `mediaanalysisd` were left running, but used only
seconds of CPU. `WindowServer` used 26 minutes in the 3 hours since the restart
and is a possible cause of the lost pin [not tested]. The output folders' names
ended in `.noindex`. The first quiet gate also waited for the 5-minute load to
fall to 2.0; nothing timed was changed.

A first attempt on 2026-12-28 gave no results: macOS panicked in its first pass
after the AMD graphics processor hung and `WindowServer` stopped responding.
