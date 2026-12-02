# Zen 4: E2 stage 0, a sleeping gap against a busy one

2026-12-01, Asus TUF A16 (Ryzen 7 7445HS, 6 cores / 12 threads, Windows 11, on
AC), clang-cl 22.1.3, Release, `proto/v3.0.0-pool-wake` at `e77e56d` (library
code `a85ee31`, 137/137). Power plan Turbo, screen locked, display held on.
Step 5's E2 stage 0, dev's `PLAN.md`, "What E2 needs built".

**The question.** I's 3× gain from the caller taking part after a 20 ms gap
(`../2026-12-01-ivybridge-e1-sched/`) was measured with E1's gap, a busy loop on
the caller, so the caller's core stays awake. Does a caller that sleeps between
calls keep any of that advantage? Z cannot answer it for I: on Z the caller was
neutral in E1. What Z can show is whether the caller's head start comes from its
awake core.

**Method.** `tools/bench/sched_probe.cpp` at `e77e56d` (`SCHED_GAP=sleep`: the
caller blocks on a high-resolution waitable timer; rows report `GapMode` and the
median `GapAchievedUs`), built with clang-cl and the library's own flags against
this build's `stats_static.lib` (`environment.txt` has both hashes).
`e2s0.ps1.txt` runs the matrix of `tools/bench/e2_stage0_run.sh` at 12 threads
through dev's `scripts/windows_quiet_run.ps1`: every probe process launched
directly and opted out of power throttling, the display held on, the 8% CPU gate
and a clock probe before each process, each probe's arguments and gap mode
logged. Two rounds, each: Gamma CDF 15,000 and 20,000, rules `vec`, `even`,
`guided`, `guidedNC`, gaps 0, 2 and 20 ms, with a busy gap then a sleeping one,
each followed by a traced pass of `guided` and `guidedNC` at 20,000.
`run.txt`: 8 processes, every exit 0; gates 1.8–3.7%; no Modern Standby event.
`tables.md` is `tabulate_s0.py.txt` run on this folder.

**Correctness and the gap.** 48 cells, all bit-identical to `vec`. Sleeping gaps
achieved 2.04–2.58 ms for 2 ms and 20.23–20.65 ms for 20 ms (medians per cell;
at most 1.29× the gap asked for, inside the runbook's 1.5× stop). Busy gaps are
exact.

## 1. The caller's choice is still neutral on Z

`guided` time over `guidedNC` time (mean of two rounds; below 1, the caller taking
part is faster):

| Size | Gap | Busy gap | Sleeping gap |
|---|---|---|---|
| 15,000 | 0 ms | 0.98 | 0.98 |
| 15,000 | 2 ms | 1.00 | 0.99 |
| 15,000 | 20 ms | 0.93 | 0.97 |
| 20,000 | 0 ms | 0.98 | 0.98 |
| 20,000 | 2 ms | 0.98 | 0.99 |
| 20,000 | 20 ms | 0.97 | 1.00 |

(The busy 15,000, 20 ms cell's 0.93 rests on `guidedNC` reading 23.7 and 26.7
in the two rounds.)

## 2. A sleeping caller loses its head start

The trace, Gamma CDF 20,000, both rounds:

| Gap | Caller's pieces, ns per element (busy → sleeping) | Workers' pieces | Caller's share | First worker starts (µs), busy → sleeping |
|---|---|---|---|---|
| none | 157–158 → 158 | 200–206 → 200–206 | 0.10 → 0.10 | 5.3 → 5.2–5.3 |
| 2 ms | 157 → 234 | 216–225 → 231–232 | 0.12 → 0.077–0.086 | 7.2–7.9 → 8.4–9.0 |
| 20 ms | 158 → 237–241 | 217–226 → 231–237 | 0.12–0.13 → 0.085–0.090 | 10.7–14.9 → 18.8–44.8 |

- **After a busy gap the caller's pieces are the fastest** (157–158 ns per
  element against the workers' 216–226), as in E1: its core has been spinning.
  **After a sleeping gap they run at the workers' rate** (234–241 against
  231–237), and the caller does 7.7–9.0% of the elements instead of 12–13%.
- **The workers start later after a long sleep** (19–45 µs after 20 ms, against
  11–15 after a busy 20 ms).
- **Everything is slower after a sleeping gap**, VECTORIZED most, since it runs
  only on the caller's core:

| Size | Gap | `vec` | `even` | `guided` | `guidedNC` |
|---|---|---|---|---|---|
| 15,000 | 2 ms | 1.22 | 0.99 | 1.05 | 1.06 |
| 15,000 | 20 ms | 1.25 | 1.15 | 1.15 | 1.11 |
| 20,000 | 2 ms | 1.20 | 1.02 | 1.12 | 1.11 |
| 20,000 | 20 ms | 1.19 | 1.15 | 1.23 | 1.18 |

(time with a sleeping gap over time with a busy gap, mean of two rounds)

## For the caller's gate (dev's PLAN.md, "E1 decided")

- **The mechanism of I's 3× is the caller's awake core, and a sleeping caller
  does not have it.** On Z the caller's per-element advantage after a gap (about
  0.70 of the workers' time) is gone when it sleeps. On I, whose clock under
  `schedutil` follows the busy caller, that advantage was the whole 3×. Whether
  I's 3× falls to near 1 with a sleeping caller is I's run to show; Z's result
  says it is expected to.
- **On Z the gate makes no difference either way**: the caller's choice reads
  0.97–1.00 with a sleeping gap.
- **The work floor has to be measured with a sleeping gap too**: after a sleep
  VECTORIZED is 1.19–1.25× slower here and PARALLEL 0.99–1.23×, so the two do
  not move together and a busy-gap crossover need not hold for a sleeping
  caller.

## Not covered

I and K (their runs answer the gate). Cheap rows (stage 2). One thread count.
