# Ivy Bridge: E1, scheduling rules on the pool prototype

2026-12-01 (01:14–02:12 UTC on 2026-12-02), MacBook Pro 9,1 (i7-3820QM, 4 cores /
8 threads, AVX, no AVX2 or FMA), Linux Mint 22.3, GCC 13.3, on AC, screen locked.
`intel_cpufreq` passive, `schedutil` on all eight CPUs (the default policy; the
runbook runs I under `schedutil` only). `proto/v3.0.0-pool-wake` at `b2d5f29`
(library code `71f527a`, the even split), a fresh worktree and Release build
(`cmake --preset release -G Ninja`): 0 warnings, correctness 137/137 the same
evening. Step 5's E1 as in dev's `PLAN.md`, "Step 5, E1 sitting — runbook"; K's
records, whose layout this follows: `../2026-12-01-kabylake-e1-sched/`,
`../2026-12-01-kabylake-e1-followup/`.

**What E1 asks here.** K's candidate is `guidedNC` (guided pieces, the caller
waiting), because on K woken workers started 40–63 µs late while the caller kept
its CPU. Z showed no late start, M a small one that costs nothing. I is the
hyper-threaded Linux machine, so it separates the two readings of K's late start
(macOS, or hyper-threading and load). And: does a thread per logical CPU (8) hold
under B?

**Method.** `tools/bench/sched_probe.cpp` at `b2d5f29` (per-thread distribution
copies), built with g++ and the AVX tier definitions against this build's
`libstats.a` (`launch.txt` has the line; `environment.txt` both hashes).
`tools/bench/sched_probe_run.sh` unchanged (`sched_probe_run.sh.txt`), `T_LOW=4`,
`T_HIGH=8`, `MAX_LOAD=0.30`, launched after the daily AIDE scan had exited.
Each round: quiet at 8, 7 and 4 threads; a traced quiet pass (`SCHED_TRACE=1`,
five B rules) at 8 and 7; the three counts again with two busy loops; two rounds.
Rules `vec`, `even`, `ranges2`, `claim4`, `claim16`, `claim16NC`, `guided`,
`guidedNC`; Gamma CDF 15,000 and 20,000, LogNormal and Poisson PDF 10,000; gaps 0,
2 and 20 ms. **The probe's gap is a busy loop on the caller** (`gap()`,
`sched_probe.cpp`), as in `batch_gap_bench`: through the gap the caller's CPU is
the one busy CPU in the process. That matters for section 2.

`run.txt`: 57 minutes from the start, every probe exit 0; the load gate read
0.05–0.29 at every quiet start and before each spinner half. `analysis.md` is K's
`analyze_e1b.py.txt` run unchanged on this folder (`claim8` and `guided4` were not
run and print `-`).

**Correctness and spread.** 1,152 timed rows, all bit-identical to `vec`
(`BitIdentical=1`); 120 trace rows. 32 of 576 cells differ by more than 10%
between rounds, the largest by 70% (Gamma CDF 15,000, 20 ms, 8 threads,
`ranges2`). No stop condition (no `BitIdentical=0`, no hang, every gate passed).

## 1. Gamma CDF quiet: after 20 ms only the caller-joining rules help (0.27–0.39 of `even`)

Fraction of `even` at the same thread count, both sizes (mean of two rounds;
`analysis.md` has ns per element and 90th percentiles). `vec` is 779–800 ns per
element throughout.

| Threads, gap | `claim4` | `claim16` | `guided` | `claim16NC` | `guidedNC` | `ranges2` |
|---|---|---|---|---|---|---|
| 8, back to back | 0.76–0.91 | 0.70–0.88 | 0.71–0.90 | 0.66–0.83 | 0.68–0.87 | 0.81–0.83 |
| 8, 2 ms | 0.80–0.89 | 0.80–0.90 | 0.80–0.91 | 0.88–0.99 | 0.92–0.99 | 1.12–1.19 |
| 8, 20 ms | 0.29–0.35 | 0.28–0.35 | 0.27–0.37 | 0.80–0.92 | 0.81–1.00 | 0.76–1.21 |
| 7, back to back | 0.93–0.97 | 0.90–0.96 | 0.92–0.95 | 0.89–0.93 | 0.92–0.96 | 0.93–1.00 |
| 7, 2 ms | 0.49–0.73 | 0.50–0.71 | 0.49–0.73 | 0.96–1.05 | 1.01–1.03 | 0.99 |
| 7, 20 ms | 0.37–0.38 | 0.38 | 0.36–0.39 | 0.95–1.02 | 0.87–0.94 | 0.99–1.05 |
| 4, back to back | 1.05–1.17 | 1.05–1.10 | 1.02–1.06 | 1.02–1.03 | 0.99–1.04 | 1.01 |
| 4, 2 ms | 0.69–0.85 | 0.76–0.87 | 0.69–0.84 | 1.02–1.07 | 1.04–1.05 | 0.99–1.10 |
| 4, 20 ms | 0.37–0.38 | 0.37–0.39 | 0.39 | 1.01–1.02 | 0.99–1.01 | 1.00–1.02 |

- **Back to back every B rule beats `even` at 8 threads**, the NC rules by a few
  percent more (`claim16NC` 138.7–139.1 ns per element, `guidedNC` 143.4–146.1,
  `guided` 150.8–151.4; `even` 167.9–212.2, 90th percentile 210–218). At 7 and 4
  threads the rules are level within 10%.
- **After 20 ms the caller-joining rules hold their back-to-back time and the NC
  rules do not.** `guided` at 8 threads 153.9–165.5 ns per element against
  148–151 back to back; `guidedNC` 442.0–465.4, `even` 442.7–572.1. At 4 threads
  after 20 ms `guided` reads 241–243, `guidedNC` 619–622.
- **Thread count under B: 8 holds.** With the caller taking part (`guided`,
  `claim16`), 8 threads are 1.05–1.16× faster than 7 in every Gamma cell (back to back 148–152 against
  157–161; 2 ms 145–149 against 161–170; 20 ms 154–166 against 169–180), and 4
  threads are 1.4–1.6× slower than 8.

## 2. The trace: the caller keeps the clock up; when it blocks, workers run at a third of the speed

Gamma CDF 20,000, medians over the timed calls, r1 / r2 (`analysis.md`, "trace"):

| Threads | Gap | Worker ns/element, `guided` / `guidedNC` | Call ends (µs), `guided` / `guidedNC` | First worker (µs), `guided` / `guidedNC` | Caller's share |
|---|---|---|---|---|---|
| 8 | none | 1,079–1,082 / 1,086–1,087 | 2,973–2,992 / 2,893–2,895 | 30.5–33.6 / 14.3–14.5 | 0.13 |
| 8 | 2 ms | 1,089 / 1,053–1,054 | 2,958–2,962 / 3,174–3,175 | 40.6–41.1 / 50.2–51.4 | 0.12 |
| 8 | 20 ms | 1,118–1,119 / 2,925–3,024 | 3,282–3,311 / 8,137–8,428 | 66.2–68.4 / 23.8–24.4 | 0.12 |
| 7 | none | 1,032 / 1,043 | 3,183–3,188 / 3,172–3,175 | 39.0–39.4 / 32.7–41.9 | 0.13 |
| 7 | 2 ms | 1,046 / 1,465–1,818 | 3,283–3,298 / 4,447–5,503 | 50.4–52.4 / 52.6–54.4 | 0.13 |
| 7 | 20 ms | 1,068–1,076 / 3,038–3,040 | 3,526–3,541 / 9,137 | 67.4–67.8 / 18.5–18.8 | 0.13 |

`claim16` against `claim16NC` reads the same way (20 ms, 8 threads: workers
1,093 against 2,871–3,077 ns per element; call ends 3,038–3,064 against
7,914–8,409 µs).

- **When the caller waits after a 20 ms gap, every worker piece runs about 2.8×
  slower** (2,925–3,077 ns per element against 1,045–1,119 when the caller takes
  part; the caller's own pieces 1,081–1,100). The ratio matches this CPU's
  clock range under `schedutil` (1.2 GHz floor against a 3.5–3.7 GHz turbo)
  [inference: no frequency was sampled in this run]. Reading: through the busy
  gap the caller's CPU is the one CPU with recent utilization, so it is what
  holds `schedutil`'s request up, and Ivy Bridge runs all cores at one
  frequency. A caller that keeps running keeps the package fast; a caller that
  blocks leaves only workers whose utilization decayed during the gap, and the
  package drops for the whole call. After 2 ms the decay is partial (7 threads,
  `guidedNC` 1,465–1,818 ns per element).
- **The spinner condition is the control** (section 4): with two busy loops
  holding utilization up, the gap no longer costs any rule anything and the NC
  rules match the caller-joining ones.
- **K's late first worker appears on I in some cells and costs nothing here.**
  Gamma CDF back to back at 8 threads: first worker 30.5–33.6 µs with the caller
  against 14.3–14.5 without (7 threads 39 against 33–42); LogNormal 10,000 after a
  gap 55–79 µs against 13–16. It does not appear in Gamma CDF after 2 ms (40–54
  against 50–56). The probe's submit loop is longer when the caller joins
  (Gamma CDF 43–151 µs against 8–38, though it submits one fewer helper) [not traced: woken
  workers taking the caller's CPU or the pool's queue lock while it is still
  submitting are both consistent]. Whatever the delay, its cost on I is at most
  the back-to-back gap between the caller-joining and NC rules at 8 threads, 3–7%.
- Every woken worker runs a piece with the caller joining (8 / 8 and 7 / 7
  runners); without it one helper of eight finds no piece left in the 2 ms
  Gamma CDF and every LogNormal cell (7 runners).

## 3. Cheap rows, quiet

Fraction of `even` (mean of rounds):

| Row, gap | `guided` | `guidedNC` | `claim16` | `claim16NC` | best against `vec` |
|---|---|---|---|---|---|
| LogNormal, back to back | 0.82–1.04 | 0.79–0.95 | 0.93–1.17 | 0.87–1.07 | 4.9–5.1 ns against 11.8–12.0 |
| LogNormal, 2 ms | 0.68–0.78 | 0.84–0.94 | 0.71–0.82 | 0.92–1.03 | 15.8–16.6 against 12.0–12.3 (one odd cell: `ranges2`, 8 threads, 10.4) |
| LogNormal, 20 ms | 0.68–0.91 | 0.73–0.98 | 0.71–0.94 | 0.78–1.05 | 18.5–19.8 against 12.3–14.9 |
| Poisson, back to back | 0.78–1.14 | 0.80–0.95 | 0.79–1.13 | 0.78–0.94 | 9.5–10.6 against 33.9–34.1 |
| Poisson, 2 ms | 0.53–0.59 | 0.79–0.95 | 0.53–0.61 | 0.82–0.94 | 18.5–22.9 against 34.0–34.1 |
| Poisson, 20 ms | 0.60–0.72 | 0.87–0.97 | 0.57–0.71 | 0.85–0.96 | 23.9–24.3 against 34.0–34.2 |

- **After a gap the caller joining wins on both cheap rows**, by up to 1.7× over
  `guidedNC` (Poisson, 2 ms, 7 threads: `guided` 20.7, `guidedNC` 36.1 ns per
  element, `even` 38.2, `vec` 34.1).
- **LogNormal 10,000 after a gap loses to VECTORIZED under every rule** (best
  15.8 against `vec` 12.0–14.9): the wake-up's case, E2's work floor, as on K.
  Poisson after a gap is the opposite: under `guided` PARALLEL is 1.3–1.7× faster
  than `vec`, where the NC rules are within 10% of it and `even` is level or slower.

## 4. With two spinners

- **Gamma CDF at 8 and 7 threads: every B rule 0.62–0.78 of `even`, gap or no
  gap**, the NC rules as good as the caller-joining ones (`claim16NC`
  180.1–197.9, `guided` 182.3–191.2, `even` 253.3–293.6 ns per element). No
  bimodal cell; `even` itself reads one value per cell (90th percentile within
  1–2% of the median at 8 and 7 threads). At 4 threads the rules are 0.86–1.04.
- **The gap costs nothing under load**: `even` at 8 threads reads 253–259 at 0,
  2 and 20 ms alike, against 163–572 quiet. The spinners keep utilization, and
  so the clock, up; this is section 2's control.
- Cheap rows: Poisson B 0.69–0.99 of `even`; LogNormal 0.84–1.25, `guidedNC` the
  most consistent (0.84–0.98 at 8 and 7 threads).

## 5. For step 5

- **`guidedNC` does not hold as the candidate on I.** After 20 ms it reads
  0.81–1.00 of `even` on Gamma CDF where `guided` reads 0.27–0.39, and on Poisson
  it loses the win `guided` has over VECTORIZED. Back to back `guidedNC` is 3–6%
  ahead of `guided` at 8 threads. After 20 ms on I the caller taking part is
  worth 2.5–3.0× over `guidedNC`; on K it cost 1.02–1.20×.
- **K's late start is not a macOS effect**: it appears on I (Linux,
  hyper-threaded) at K's size in some cells (Gamma CDF back to back: 31–34 µs
  against 14). With M (macOS, no hyper-threading) showing it at a third of K's
  size and Z (Windows, SMT) not at all, neither the OS nor hyper-threading alone
  accounts for it, and an OS gate on the caller (the open item's option 2) is not
  supported. It costs only on K.
- **Against a gate by work per call (option 1):** I wants the caller on the
  costly row (Gamma CDF after a gap) and K wants it off, so a work threshold
  cannot fit both. On I the caller decides the clock, not the share of work.
- **Thread count**: logical CPUs (8) holds under B with the caller taking part.
- **What the busy gap means for the claim** [inference]: the effect needs the
  caller to have been running before the call. A caller that sleeps between
  calls leaves its own core cold too, and then joining keeps nothing warm. The
  gap here is busy by design (as in `batch_gap_bench`); E4's part C should keep
  it so, and the README of E2 should say which kind it uses.
- E2's floor case on I: LogNormal 10,000 after any gap (wake-up, not rule);
  Poisson 10,000 is not one under `guided`.
