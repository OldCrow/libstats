# M1: does QoS or a parallel workgroup keep a sleeping caller's batch on the P cores?

2026-12-02 UTC (2026-12-01 local), Mac Mini M1 (4 P + 4 E), macOS 27.2.1,
AppleClang, Release; library at `71f527a` code, probe
`tools/bench/sched_probe.cpp` with `SCHED_CPU` (`70d44fd`) and the levers
below. Screen locked, `caffeinate -is`, `powermetrics --samplers cpu_power -i
5000` alongside (started by the user). A follow-up to E2 stage 0 on M
(`docs/bench-evidence/2026-12-02-m1-e2-stage0/`): after a sleeping gap of about 30
ms macOS ran the whole batch on the E cluster. The question is whether a lever
the library or its caller can set changes that before E2 goes further.

**Levers** (new in the probe; macOS on Apple silicon only, refused elsewhere):
`SCHED_WORKER_QOS` (each pool worker sets its own QoS class the first time it
runs a piece), `SCHED_CALLER_QOS` (the calling thread's), `SCHED_WORKGROUP=1`
(caller and workers join one `os_workgroup_parallel`; each thread leaves at
exit, since a thread that exits while joined traps in libdispatch, found in
the smoke test). As shipped, a CLI main thread runs at `USER_INTERACTIVE` and
the pool's `std::thread` workers at `DEFAULT` (read back with
`qos_class_self`). A closing `# qos end` line per process reads every thread's
class back; all 32 processes read what was asked, no workgroup join failed
(`summary.md`).

**Method.** `qos_run.sh.txt`: eight configurations (table below) × busy and
sleeping gaps × two rounds (round 2 in reverse configuration order), each a
process per row: Gamma CDF 20,000 and LogNormal 10,000, rules `vec`, `guided`,
`guidedNC`, gaps 0, 2 and 20 ms, 8 threads, `SCHED_CPU=1`. M's ambient gate
before each (round, gap mode) block, 5.4–7.3% at the passes; three 5-min windows
failed first (Backblaze's `bzfilelist` among the samples) and passed on retry.
Sleeping gaps achieved 3.01–3.04 ms for 2 ms and 25.4–30.0 for 20 ms, the
macOS idle stretch accepted for stage 0 [user, 2026-12-02]; read them as ≈3 and
≈30 ms.

**Correctness.** All 576 cells bit-identical to `vec`.

## Results, mean of the two rounds (ns per element; elements on E cores / calls starting on one)

Gamma CDF 20,000, `guided` (the `guidedNC` columns read the same; `summary.md`):

| Config | busy 20 ms | sleep ≈3 ms | sleep ≈30 ms | sleep ≈30 ms, on E / start on E |
|---|---|---|---|---|
| `base` workers default, caller interactive (as shipped) | 63.2 (27% on E) | 101.5 | 329.7 | 100% / 93% |
| `wqI` workers interactive | 64.0 (26%) | 99.7 | 344.7 | 98% / 95% |
| `wqN` workers initiated | 63.7 (27%) | 106.2 | 350.5 | 99% / 95% |
| `wqU` workers utility | 63.8 (27%) | 91.0 | 351.9 | 97% / 100% |
| `cqD` caller default | 63.0 (27%) | 132.4 | 344.5 | 96% / 95% |
| `cqDwqI` caller default, workers interactive | 63.5 (26%) | 108.7 | 335.3 | 98% / 95% |
| `wg` parallel workgroup | 63.2 (27%) | 104.5 | 333.5 | 100% / 91% |
| `wgwqI` workgroup, workers interactive | 63.3 (27%) | 131.5 | 333.6 | 100% / 86% |

LogNormal 10,000 (`vec` / `guided`):

| Config | busy 0 | busy 20 ms | sleep ≈3 ms | sleep ≈30 ms |
|---|---|---|---|---|
| every configuration | 3.9 / 3.9–4.1 | 3.9–4.0 / 6.7–8.3 | 32.0–32.2 / 14.8–15.2 (100% on E) | 32.6–33.6 / 17.2–18.4 (100% on E) |

## What it shows

1. **No lever moves the work off the E cluster after a sleep.** Worker QoS from
   `UTILITY` to `USER_INTERACTIVE`, a `DEFAULT` caller, and a parallel workgroup
   with or without interactive workers: 96–100% of Gamma CDF's elements on E
   after the ≈30 ms sleep and 83–100% of calls starting there, `guided` 330–352
   ns per element against 63–64 after a busy gap. The `USER_INTERACTIVE` caller
   of the base configuration is already the highest class and still wakes on
   E. Placement follows whether the process was busy during the gap; nothing
   the threads declare changes it [inferred: the deciding input is not
   visible to the probe].
2. **None costs anything under a busy gap either**: every configuration within
   1.6% of base on Gamma CDF (62.2–64.0) and 26–28% of elements on E. So there is
   no gain to buy with a QoS change and nothing it would break; the evidence
   gives no reason to set QoS in `thread_pool.cpp`.
3. **On a cheap row a sleep of only ≈3 ms already puts everything on E**, and
   it reverses the dispatch decision. LogNormal 10,000: VECTORIZED 3.9–4.0 ns
   per element after a busy gap, 32.0–33.6 after a sleep (8×: a 40 µs call on a
   cold E core); `guided` 6.7–8.3 after a busy 20 ms (VECTORIZED wins by 2×)
   but 14.8–18.4 after a sleep (PARALLEL wins by 2×). The sign of the
   crossover on M depends on what the caller did before the call.
4. **Unresolved: VECTORIZED Gamma CDF after the ≈30 ms sleep is bimodal per
   process**, about 490 or about 815 ns per element (`base` 486 / 532, `cqD` 584
   / 488, `wqU` 817 / 482, `wqI`, `wg`, `wgwqI` 813–841 in both rounds). With two
   rounds and one flip (`wqU`) it is not attributable to a configuration; both
   levels are E-core rates (P runs it at 293). Not pursued; it matters only to
   VECTORIZED after idle, which is slow either way.
5. `powermetrics` (`powermetrics_summary.md`, whole machine per 5 s): P cluster
   2,820–3,150 MHz in busy items whatever the configuration (3,100+ in all but two), 1,830–2,640 MHz in
   sleeping ones; E residency 46–67% throughout. No configuration stands out.

## For step 5

- **A library-side lever is not available on M.** QoS and parallel workgroups
  do not change cluster placement after an idle gap, so no Apple-specific
  scheduling code belongs in the pool on this evidence. Untested and not
  proposed: real-time policies (`os_workgroup_interval`,
  `THREAD_TIME_CONSTRAINT_POLICY`), which are for audio-style deadlines, not a
  general library; and keeping workers or the caller spinning, which the busy
  gap shows works but spends a core's power and cost K 1.3–1.5× (L7).
- **On M the time since the previous call is a dispatch input in its own
  right.** After a busy gap PARALLEL loses to VECTORIZED on LogNormal 10,000;
  after a ≈3 ms sleep it wins by 2×, and on Gamma CDF its lead falls from 4.6×
  to 1.5×. That is the key gate (b) proposes ("follows the previous one
  closely"); stage 2's floor rules on M need it, not only a per-row cost.
- Not covered: `vec`'s bimodality (4); thread counts other than 8; Poisson.
