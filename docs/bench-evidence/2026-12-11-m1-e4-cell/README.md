# M, E4 stop cell, 2026-12-11: repeat and trace; the stop does not reproduce

The repeat-and-trace run of the one cell that stopped E4 on the Mac mini M1
(`2026-12-10-m1-e4/`: Poisson PDF at 100,000 after a 2 ms sleep, P ÷ V 1.25 and
1.24). Prototype `73557b1` (`d90f8e6` plus the floor-test fix; library and tool
sources clean), AppleClang 21.0.0, `-O3 -DNDEBUG`, the default 8 threads, corvus
v1.2.1.

**Result: the stop cell reads 0.56–0.64 in six rounds. One other sleeping cell
read above 1.10 once (Poisson 150,000 after a 2 ms sleep, 1.27 in round 1, 0.63–0.75
in the other five). The trace shows why P ÷ V after a sleep varies between rounds
and sittings on M, and that no library change can remove it.** On these results the
user amended the stop condition for Apple silicon (below). No library code changed.

## The run

13:04–13:27 UTC, screen locked, held awake by `caffeinate`; the ambient-CPU gate
(below 8% in two consecutive 10 s windows, the pause list suspended through each
process) passed before all ten processes at 2.5–5.1%; one sample read 8.45% and the
gate waited (`gate_samples.txt`). Every process exited 0; both benches built with 0
warnings (empty `*_build.log.txt`).

- **R**, six rounds: `batch_gap_bench --sleep --dist Poisson,LogNormal,GammaCDF
  --sizes 25000,…,200000 --gaps 2000,20000`, and a busy 2 ms control in rounds 1
  and 6 (`r*_sleep.csv`, `r1_busy.csv`, `r6_busy.csv`).
- **T**, two passes: `SCHED_CPU=1 SCHED_GAP=sleep SCHED_WAKE=batch sched_probe
  Poisson,LogNormal,GammaCDF 50000,100000,200000 2000,20000 vec,lib,guided`
  (`t1_cpu.txt`, `t2_cpu.txt`). `lib` prints no placement lines, so `guided` with
  the batch wake stands in for it: their ns per element agree to within 1%, 8% in
  one cell (Gamma CDF 200,000 after 20 ms).

`analysis.txt` is `m_cell_analyze.py`'s output, both tables in full.

## (R) P ÷ V

| Cell | P ÷ V by round | V ns, median | P ns, median |
|---|---|---:|---:|
| Poisson 100,000, sleep 2 ms (the stop) | 0.64, 0.59, 0.60, 0.58, 0.56, 0.58 | 27.8 | 16.2 |
| Poisson 150,000, sleep 2 ms | 1.27, 0.75, 0.71, 0.63, 0.74, 0.73 | 19.9 | 14.7 |
| Poisson 200,000, sleep 2 ms | 0.88, 0.67, 0.73, 0.69, 0.69, 0.79 | 16.6 | 11.8 |

In the stop cell PARALLEL moved little against E4 (16.2 ns against 17.0–17.3);
VECTORIZED moved 2× (27.8 against 13.6–14.0). Every other sleeping cell reads 0.88
or below in every round. The worst mean of any cell is 0.81 (Poisson 150,000). The busy 2 ms control matches E4:
worst 0.99 (LogNormal 25,000).

## (T) Placement

| After | PARALLEL batch | VECTORIZED (one thread) |
|---|---|---|
| 2 ms sleep | starts on an efficiency core in 87–100% of calls; all elements run on the efficiency cores at Poisson 50,000–200,000 (ElemsOnE 1.00), about 22 ns per element | starts on a performance core in 88–97% of calls at Poisson 100,000 and 200,000; 3–8% move from efficiency to performance mid-call. Its rate depends on the performance core's clock: 25.5 ns per element at 100,000, against 9.2 after a busy gap |
| 20 ms sleep | the same: the efficiency cluster only | starts on an efficiency core in 79–100% of calls; 34% (100,000) to 77% (200,000) move to a performance core mid-call |

Gamma CDF calls start on a performance core after a 2 ms sleep, for both strategies;
PARALLEL still runs 27–31% of its elements on efficiency cores.

## Reading

After any sleep on M the PARALLEL batch is confined to the efficiency cluster
(known since E2 stage 0, which found no QoS or workgroup setting that changes it).
After a 2 ms sleep the lone VECTORIZED thread usually starts on a performance core
whose clock may still be ramping up. When that core is near full speed, one
performance core beats four efficiency cores: E4's 1.24 (V 13.6 ns) and this run's
1.27 in round 1. So P ÷ V after a sleep on M varies between rounds and sittings,
like Z's long-gap cell. The library cannot know whether a single thread would get a
performance core, so no floor or wake rule acts on it.

This corrects the reading in `2026-12-10-m1-e4/README.md`: a thread moving to a
performance core mid-call explains the 20 ms sleeps, not the 2 ms sleep that stopped.

## Decision [user, 2026-12-11]

On Apple silicon every sleeping gap falls under the long-gap condition: P ÷ V above
1.25 on the mean is a stop, not 1.10 in every round. `tools/bench/e4_analyze.py
--machine M` encodes it. Under it E4's 2026-12-10 run on M meets every condition
(the stop cell's mean is 1.245) and so does this run, so **M's E4 passes,
provisionally**: if the decision on K's stop (`2026-12-10-kabylake-e4/`) changes
library code, M runs E4 again at the new commit.

## Files

`run_m.txt` (the script's timed log), `run.txt` and `gate_samples.txt` (gate
readings), `environment.txt` (commit, compiler, flags, binary hashes, clock
policy), the eight CSVs, `t1_cpu.txt`, `t2_cpu.txt`, `analysis.txt`, the two build
logs, and the scripts `m_cell.sh.txt`, `m_cell_analyze.py.txt`, `m_gate.sh.txt`.
