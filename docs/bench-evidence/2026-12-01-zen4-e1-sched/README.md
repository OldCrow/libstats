# Zen 4: E1, scheduling rules on the pool prototype

2026-12-01, Asus TUF A16 (Ryzen 7 7445HS, 6 cores / 12 threads, Windows 11, on
AC), clang-cl 22.1.3, Release, `proto/v3.0.0-pool-wake` at `39a964f` (library
code `a85ee31`, the even split; correctness 137/137 on this build the same
morning). Power plan Turbo, screen locked, display held on. Step 5's E1 as in
dev's `PLAN.md`, "Step 5, E1 sitting — runbook"; K's records, whose layout this
follows: `../2026-12-01-kabylake-e1-sched/`, `../2026-12-01-kabylake-e1-followup/`.

**What E1 asks here.** K's candidate is `guidedNC` (guided pieces, the caller
waiting). K's reason against the caller taking part: woken workers started
40–63 µs late while the caller kept its CPU, against 11–15 µs when it blocked.
The question for Z: does its scheduler do the same, and does a thread per
logical CPU (12) hold under B?

**Method.** `tools/bench/sched_probe.cpp` at `39a964f` (per-thread distribution
copies), built with clang-cl and the library's own flags (`/O2 /arch:AVX512`,
the four `LIBSTATS_HAS_*` definitions) against this build's `stats_static.lib`
(`environment.txt` has both hashes); its first Windows build. `e1.ps1.txt` runs
the matrix of `tools/bench/sched_probe_run.sh` with T_LOW 6 and T_HIGH 12 through
dev's `scripts/windows_quiet_run.ps1`: each round, quiet at 12, 11 and 6
threads, a traced quiet pass (`SCHED_TRACE=1`, five B rules) at 12 and 11, then
the three counts again with two busy-loop processes running; two rounds. Every
probe process launched directly and opted out of power throttling; the spinners
too, so they spin at full speed under the lock. The display held on; the 8% CPU
gate (two 5-second samples) before each quiet block and before the spinners
start, not while they run. Rules `vec`, `even`, `ranges2`, `claim4`, `claim16`,
`claim16NC`, `guided`, `guidedNC`; Gamma CDF 15,000 and 20,000, LogNormal and
Poisson PDF 10,000; gaps 0, 2 and 20 ms.

`run.txt`: 36 minutes, every process exit 0; gates 1.8–5.5%; no Modern Standby
event in the run; each probe's arguments logged (gaps `0,2000,20000` in every
block). The clock probe reads 616–687 ms against 690–760 in earlier sittings:
PowerShell is 7.7.0 here, 7.6.10 before, and the probe is a PowerShell loop, so
its readings are not comparable across the update. `analysis.md` is K's
`analyze_e1b.py.txt` run unchanged on this folder (`claim8` and `guided4` were not
run and print `-`).

**Correctness and spread.** 1,152 timed rows, all bit-identical to `vec`
(`BitIdentical=1`). 17 of 576 cells differ by more than 10% between rounds, the
largest by 52% (LogNormal, 20 ms, 12 threads, `claim16NC`, with the spinners).

## 1. Gamma CDF quiet: every B rule beats `even`; most where `even` has a slow worker

Fraction of `even` at the same thread count (mean of two rounds; `analysis.md`
has the ns per element and 90th percentiles):

| Threads | `claim4` | `claim16` | `claim16NC` | `guided` | `guidedNC` | `ranges2` |
|---|---|---|---|---|---|---|
| 12 | 0.92–1.00 | 0.89–0.98 | 0.88–0.98 | 0.90–0.96 | 0.90–0.98 | 0.95–1.01 |
| 11 | 0.90–1.02 | 0.83–0.95 | 0.84–0.92 | 0.86–1.03 | 0.86–1.02 | 0.94–1.01 |
| 6, back to back | 0.98–0.99 | 0.88 | 0.98–1.00 | 0.87–0.89 | 0.96–1.02 | 1.00 |
| 6, after 2 or 20 ms | 0.71–0.73 | 0.67–0.69 | 0.74–0.76 | 0.68–0.69 | 0.74–0.76 | 0.81–0.94 |

- **At 12 and 11 threads B gains up to 17%.** The fastest cells are 18.6–18.8 ns
  per element (Gamma CDF 20,000, 12 threads, back to back, `claim16`,
  `claim16NC`, `guided`, `guidedNC`) against `even`'s 20.8. 90th percentiles:
  `even` 22–30, the B rules 20–29.
- **At 6 threads after a gap B removes the slow worker.** `even` reads 39.8–41.7
  ns per element there (the one or two slow workers of part D's trace,
  `../2026-11-28-zen4-pool-split/trace/`); the B rules 27.3–31.6, the
  caller-joining ones lowest (`guided` and `claim16` 27.3–28.2).
- **Thread count under B: 12 holds.** `guidedNC` at 12 threads is 1.02–1.10×
  faster than at 11 in all six Gamma cells; `guided` level to 1.05×. 6 threads
  are 1.1–1.5× slower than 12 under every B rule.

## 2. The trace: on Z the caller taking part does not delay the workers

Gamma CDF 20,000, medians over the timed calls, both rounds (`analysis.md`,
"trace"):

| Threads | Gap | First worker starts (µs), caller joins / NC | Runners | Caller's share | Call ends (µs), `guided` / `guidedNC` | `claim16` / `claim16NC` |
|---|---|---|---|---|---|---|
| 12 | none | 5.4–5.5 / 5.4–5.8 | 12 | 0.09–0.11 | 368–370 / 368–382 | 363–364 / 363–364 |
| 12 | 2 ms | 7.5–8.1 / 7.9–8.2 | 12 | 0.10–0.12 | 392–400 / 396–397 | 393–402 / 394–399 |
| 12 | 20 ms | 14.1–16.7 / 12.5–15.4 | 12 | 0.11–0.13 | 424–426 / 419–423 | 414–420 / 417–420 |
| 11 | none | 5.3–5.4 / 5.3–5.8 | 11 | 0.11 | 384–385 / 387–392 | 374–375 / 379–383 |
| 11 | 2 ms | 7.4–8.2 / 8.0–8.1 | 11 | 0.11–0.13 | 411–417 / 415–424 | 415–420 / 414–415 |
| 11 | 20 ms | 15.0–16.5 / 13.4–15.2 | 11 | 0.12 | 436–439 / 436 | 427–431 / 429–430 |

- **The first worker starts at the same time whether the caller takes part or
  waits**: 5.3–5.8 µs back to back, 7.4–8.2 after 2 ms, 12.5–16.7 after 20 ms.
  Every worker runs. K's late start (40–63 µs) does not occur on Z, and the call
  ends within 4% either way.
- **The caller's pieces run faster than the workers'**: 156–159 ns per element
  against 193–225. The caller's core is awake from the gap loop; the workers'
  are not. The caller does 9–13% of the elements.
- **`claim4` ends last** (382–471 µs): its pieces are 107–124 µs long, so the
  last claim sets the end.
- **The probe's submit loop takes 16–26 µs** (one `submitVoid` per helper),
  longer with the caller waiting (18–26) than joining (16–23).

## 3. Cheap rows: the caller taking part helps; NC loses to `even` at 6 threads

Fraction of `even`, quiet (`analysis.md`):

| Row | Threads | `claim16` | `claim16NC` | `guided` | `guidedNC` | `ranges2` |
|---|---|---|---|---|---|---|
| LogNormal 10,000 | 12, 11 | 0.77–1.04 | 0.98–1.26 | 0.73–0.90 | 0.87–1.13 | 1.05–1.78 |
| LogNormal 10,000 | 6 | 0.62–0.72 | 1.10–1.48 | 0.52–0.62 | 1.06–1.23 | 0.58–0.88 |
| Poisson 10,000 | 12, 11 | 0.68–0.93 | 0.86–0.99 | 0.79–1.13 | 0.82–1.06 | 0.89–1.05 |
| Poisson 10,000 | 6 | 0.68–0.73 | 1.00–1.29 | 0.71–0.80 | 1.00–1.12 | 0.93–1.00 |

- **On LogNormal back to back the workers finish before the submit loop does.**
  The trace at 12 and 11 threads: the last piece ends at 14.7–15.8 µs while the
  caller's submit loop takes 19–26 µs, so with `guided` and `claim4` the caller
  never gets a piece (share 0.000) and 6–7 workers run. After 20 ms the workers
  start at 15–17 µs and the caller does 27–43% of the elements.
- **At 6 threads the caller-joining rules beat VECTORIZED back to back** on
  LogNormal (`guided` 1.0 ns per element against `vec` 2.1); at 12 and 11 they
  are level with it (2.0–2.2). After 2 ms the best rules are level with `vec`
  (2.2 against 2.1); after 20 ms they are 1.4–1.7× slower (3.6–4.5 against
  2.5–2.7).
- **`ranges2` costs on LogNormal at 12 and 11 threads** (1.63–1.78× `even`):
  twice the futures for 1.5–3 µs of work each.

## 4. With two spinners: no stranded range at 12 threads; `even` at 6 slows

| Threads | `even`, ns per element (quiet → spinners) | B rules as a fraction of `even` with spinners |
|---|---|---|
| 12 | 20.8–26.7 → 22.0–25.2 | 0.87–0.96 |
| 11 | 22.8–25.9 → 23.3–25.6 | 0.86–0.99 |
| 6 | 27.3–41.7 → 31.0–41.9 | 0.61–0.73 (0.88–0.96 at 15,000, 20 ms) |

- **K's stranded range does not appear at 12 threads**: with two spinners on 12
  logical CPUs, `even` at 12 threads reads at most 1.1× its quiet value and its
  90th percentile stays at 25–29. The spinners are running: `vec`'s 90th
  percentile rises from 105–107 to 107–157.
- **`even` at 6 threads is slow back to back too** with the spinners (40.4–40.7
  against 27.3–27.6 quiet), and every B rule removes most of it (0.61–0.73).

## For step 5 (Z)

- **B over `even`: yes.** Every B rule but `ranges2` is at most 1.03× `even` on
  Gamma CDF at every thread count and condition, mostly below it, and 0.61–0.76
  where `even` has a slow worker (6 threads after a gap or with spinners).
- **The caller taking part: for, on Z.** Workers start at the same times either
  way, every worker runs, and the caller's pieces are the fastest. On cheap rows
  and at 6 threads the caller-joining rules win (`guided` 0.52–0.80 of `even`
  where `guidedNC` reads 1.00–1.23). K's reason against it does not hold here.
- **`guidedNC` as the candidate: it holds against `even` on Gamma CDF at 12 and
  11 threads (0.86–1.02), not on cheap rows at 6 threads.** On Z `guided` is at
  least as good everywhere. Which to choose depends on K, I and M together.
- **Thread count: a thread per logical CPU holds on Z** under B, quiet and with
  spinners.
- **Wake helpers in one operation.** The probe's submit loop (16–26 µs) is longer
  than a whole LogNormal 10,000 call's work on Z, as K found on cheap rows.

## Not covered

Machines other than Z. Poisson in the trace (as in the runbook). Why the caller
does not delay the workers on Windows while it does on macOS: the two schedulers
are not traced at that level here.
