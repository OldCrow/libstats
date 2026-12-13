# M native checks, 2026-12-07

Step (3) of "Implementing the decided rule" in dev's `PLAN.md`, run by its
"Native-checks runbook" on M: Apple M1, 4 E + 4 P cores, NEON, macOS 27.2.1,
AppleClang 21.0.0. Prototype head `efeebea` (library and probe as `3e96f77`),
corvus v1.2.1. No timing here is a result. No other build or session ran, but
the load was still falling from the test step (1-minute 23 → 9) through the
three main probe passes. Every binary ran outside the Claude Code sandbox,
under `caffeinate -is`. Scripts: `m_native_checks.sh.txt` (steps (a)–(f) and
the E-key table) and `wait_lock_then_locked.sh.txt` (the locked-screen pass).
Full log: `run.txt`.

**One stop condition is met as written, on the Poisson cells; the reading
below is that it is the E cluster's size, not the key. The user decides.**

| Step | Result |
|---|---|
| (a) `system_inspector --quick` | NEON, 8 logical cores |
| (b) Release build, all targets | 0 warnings |
| (c) correctness, `-LE "timing\|benchmark"`, `-j 4` | 138/138 (`ctest_summary.txt`) |
| (d) identity, default (8) threads | `calls=4779 mismatched=0 hash=4f4cfc92e89b7c79`, exit 0 |
| (d) identity, `LIBSTATS_THREAD_COUNT=4` | `calls=4779 mismatched=0 hash=4f4cfc92e89b7c79`, exit 0 |
| (d) identity, `LIBSTATS_THREAD_COUNT=7` | `calls=4779 mismatched=0 hash=4f4cfc92e89b7c79`, exit 0 |
| (d) scalar control | `mismatched=1701`, exit 2 (K 1,935, Z 2,142) |
| (e) slow-worker guard, `until-fail:5` | 5/5 pass; slow thread 8,192 of 131,072 elements, 80.2–80.6 ms a call (`fixed_guard.txt`) |
| (f) probe build, `-Wall -Wextra` | 0 warnings |
| (f) `lib` rule, three passes | 96 data rows, all `BitIdentical=1`; header `T=8`, `ecpus=4` |
| locked-screen pass | 32 data rows, all `BitIdentical=1` |

The hash is the same at the three thread counts and differs from K's (AVX2)
and Z's (AVX-512), as the runbook expects.

## The E key (`lib_rule*.txt`, `#lib` lines)

NEON's floor, as printed: Poisson `FloorHelpers` 3 at 10,000 and 5 at
15,000; LogNormal 1 and 2. "Runners" counts the threads that ran a piece of a
call, the caller included. Per cell, the three main passes, then the locked
pass:

| Gap | Row | Size | Floor runners | `EKeyFrac` (main; locked) | median / max runners on E (main; locked) | `OverOnP` |
|---|---|---|---|---|---|---|
| sleep | LogNormal | 10,000 | 2 | 0.98–1.00; 1.00 | 3–4 / 4; 4 / 4 | 0 |
| sleep | LogNormal | 15,000 | 3 | 0.91–1.00; 1.00 | 3–4 / 4; 4 / 4 | 0 |
| sleep | Poisson | 10,000 | 4 | 0.99–1.00; 1.00 | 4 / 4; 4 / 4 | 0 |
| sleep | Poisson | 15,000 | 6 | 0.99–1.00; 1.00 | 3–4 / 4; 4 / 4 | 0 |
| busy | LogNormal | 10,000 | 2 | 0–0.02; 0–0.02 | 0–3 / 6; 0–6 / 6 | 0 |
| busy | LogNormal | 15,000 | 3 | 0–0.14; 0–0.05 | 0–5 / 6; 0–4 / 7 | 0 |
| busy | Poisson | 10,000 | 4 | 0–0.24; 0–0.03 | 0–5 / 6; 0–4 / 5 | 0 |
| busy | Poisson | 15,000 | 6 | 0–0.31; 0–0.02 | 0–3 / 6; 0–3 / 4 | 0 |

On P calls the median runners never exceed the floor's helpers plus one
(`OverOnP=0` in all 64 `#lib` lines).

**Expected (1), after a sleeping gap the key fires: met.** `EKeyFrac` is
0.91–1.00 in every cell (1.00 in all eight locked cells). On LogNormal, where
the floor allows 2 or 3 runners, 3–4 run.

**The stop condition as written: "`RunnersOnE` no higher than the floor
allows where `EKeyFrac` is high".** On Poisson the floor already allows 4
(10,000) and 6 (15,000) runners, and after a sleep at most 4 ever run, in any
pass, locked or not. Reading: after a sleep the whole process is on the E
cluster (M's stage-2 finding), and 4 is that cluster's size. The P cores do
not come up within a 10,000- or 15,000-element call. That is placement, not
a key that read but did not wake. The busy rows support it: an E call
there, made while the P cluster was awake, had up to 6 or 7 runners, so the
key does wake every helper. These counters see the threads that ran a
piece, not the helpers that were woken, so they cannot prove the reading. A
direct check would count woken helpers, or trace with `powermetrics`.

**Expected (2), after a busy gap the key does not fire: met when locked,
loose in main passes 2 and 3.** In those passes up to 31% of a busy cell's
calls started on the E cluster (Poisson 15,000 at 2 ms: 0.31). The key fired on
those calls as designed, since the caller was on E. Pass 1 and the locked
pass read 0–0.05. The machine was still settling from the test step (load
13 → 9) and probably indexing the fresh build. This is caller placement on a
loaded machine, not a defect.

**Expected (3), `OverOnP` 0 or a handful: met**, 0 everywhere.
