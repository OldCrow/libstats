# Step 4.4 check on M, 2026-12-29

Mac mini (Apple M1, macOS 27.3.1), AppleClang 21.0.0, NEON. Old `ce9a9429` (before
step 4.4), new `9eb7968c`. 0 compiler warnings, no standby event, every gate quiet at
its first reading. Runbook and limits: `PLAN.md`, "4.4 check runbook". K and I decide
F2 and F9, not M.

| File | What it is |
|---|---|
| `report.md`, `machine.json`, the CSVs, `logs/` | steps 4.3 to 4.4: five passes, 17:04–18:14 |
| `report-step42.md` | step 4.1 (`1b5d45f8`) to `9eb7968c`: three passes, 18:14–18:33 |
| `uniform-trace.md`, `uniform_commits.cpp`, `uniform_variants.cpp`, `logs/uniform-*.txt` | the cause of the Uniform PDF loss |
| `report-uniform-fix.md`, `bits-uniform-fix.txt`, `logs/run-uniform-fix.txt` | the fix `91e91746`: timed against step 4.1, bits against `196d8dda` |
| `bits-42.txt`, `bits-44.txt` | `sweep_ab.sh`, 2026-12-29 |

## Against the limits

**New against old (4.4): met.** The worst row is 1.01×. Gaussian LogPDF takes
0.25–0.35 of its old time, Gaussian PDF 0.76–0.83, Student-t LogPDF 0.85–0.90.

**Step 4.2: not met.** Uniform PDF at 16,384 elements takes 1.18× its 4.1 time
(1.18–1.19 over three passes), against a limit of 1.05×: 0.242 to 0.286 ns per element.
The raw cells show the same at 4,096 and 102,400. No other row is slower than 0.99×.
On K and C this row gained (0.79× and 0.75×). Traced: step 4.2's shared kernel compiles
to one more vector operation per two elements (`uniform-trace.md`). To be fixed with the
other `src/` fixes, after all machines have run [user, 2026-12-29].

**Bits.** Step 4.4: 0 differ, 143 of 143 tests pass. Step 4.2 ends in `RESULT: FAIL`:
the six Gumbel rows of K and C, NaN sign only. Accepted [user, 2026-12-29]. The
off-grid rows and 17,169 batch hashes are equal.

**F2, blocks of 1,024: no gain over 1.10×.** Best 1.04×. In the estimate without the
calls, one row is over in step 4.2's run only: Exponential LogPDF at 102,400, 1.11×
(1.04–1.12); the five passes of the 4.4 run give 1.05× (1.03–1.11).

**F9, short first block: fails its limits.** No row is over 1.10× when off, so there is
nothing to cure. It slows 1 of 72 rows by over 3%: Gaussian PDF at 16,384, 1.09×.

**Slow cells: met.** The longest spell is 7 ms; 0 of 4,450 cells were slow.

**F1, page spacings (no limit).** No steady slow spacing; the worst is 1.19×, at 1,024
elements.

## Steadiness: under a tenth in every mode

At most 2 of 140 cells (`blocking`) and 14 of 192 (`spacings`). No cell of either run
ran on an efficiency core, judged by its reference step (`core_class.py`,
`../2026-12-26-M-probes/`).

## Machine state

Started from Terminal.app on mains power, held awake by `caffeinate`. Suspended during
the runs and resumed after: `mediaanalysisd`, `corespotlightd`, `spotlightknowledged`
and its updater, `mdworker_shared`, `storeuid`, `CGPDFService`, the two VideoToolbox
XPC services, `photolibraryd`, `photoanalysisd`, OneDrive, `contactsd`,
`AddressBookSourceSync`, `FollowUpUI`, Siri, Siri AI and `siriactionsd`. The output
folders' names ended in `.noindex`.
