# M1: E1, scheduling rules on the pool prototype — 8, 7 and 4 threads, quiet and loaded

2026-12-01 23:00–23:40 UTC, Mac Mini M1 (Macmini9,1: 4 performance + 4
efficiency cores, NEON), macOS 27.2.1, AppleClang 21.0.0,
`proto/v3.0.0-pool-wake` at `39a964f` (the library is unchanged since the
2026-11-29 sitting's build at `06bc3f1`, code `71f527a`, the even-range split;
`39a964f` adds the probe and K's evidence), Release, corvus v1.2.0 as the
prototype pins it. This is M's sitting of the dev branch's `PLAN.md`, "Step 5,
E1 sitting — runbook", run once. The probe was built with the runbook's M line
(no x86 definitions, Homebrew Highway 1.4.0); hashes in `environment.txt`.

## Conditions

Screen locked, `caffeinate` held, launched detached outside the sandbox
(`e1_run.sh.txt`: the matrix of `tools/bench/sched_probe_run.sh` with this
machine's gate in place of the 1-minute load, which read 2.0–5.1 at the starts
and would not have passed I's 0.30). Gate before every binary: ambient CPU
(100 − `top`'s idle) below 8% in two consecutive 10 s windows, with the
2026-11-29 list of nineteen user processes stopped (`SIGSTOP`) before each
sample and resumed after each item. The twelve items started at 4.2–7.8%
ambient (`run.txt`). Seven gate samples failed (`gate_samples.txt`): six at
12.5–19.7% in the first minute, this session and `WindowServer` settling, and
one at 8.2%. Backblaze paused by the user (`bzserv` 11% at one gate;
`bztransmit` had held 20–42% of a core through the smoke run). Round 1's
4-thread quiet item ended with a fresh `spotlightknowledged.updater` at 64%
(spawned after the gate, so not suspended): its cells read within 1 ns of
round 2's, except `even`'s 90th percentile at 15,000 back to back (116.5
against 92.3). A Carbon Copy Cloner helper appeared after round 1's 7-thread
trace and was gated out. `sudo powermetrics --samplers cpu_power -i 5000`, started by the user, ran
alongside (`powermetrics_e1.md`: whole-machine cluster residency per item;
the raw log is not committed). Spinners: two `sh -c 'while :; do :; done'`,
each at 98–100% of a core through the loaded halves. Forty minutes in all.

**Correctness and spread.** All 576 timed cells bit-identical to `vec`; no
hang. 9 of 576 cells differ by more than 10% between rounds, the largest 63%
(LogNormal 10,000, 2 ms, 7 threads, `claim4`: 4.1 against 6.8 ns); eight of
the nine are the cheap rows after a gap (seven LogNormal, one Poisson under
the spinners; calls of 40–80 µs), the ninth Gamma CDF `ranges2` at 8 threads
back to back (74.5 against 64.0). No Gamma CDF cell under the spinners
differs by more than 10%.
Tables: `analysis.md` from K's `../2026-12-01-kabylake-e1-followup/analyze_e1b.py.txt`,
`summary.md` from `summarize_e1.py.txt` (the ranges below).

## 1. Gamma CDF, quiet: every B rule removes the E-core pacing at 8 and 7 threads; nothing to remove at 4

Gamma CDF, 15,000 and 20,000 at 0, 2 and 20 ms, quiet: 12 round-cells per
rule and thread count. `vec` reads 293–295 throughout.

| Threads | Rule | Median, range (mean) | 90th percentile, range (mean) | 90th percentile > 80 |
|---|---|---|---|---|
| 8 | even | 68–71 (69.3) | 73–85 (77.8) | 3 of 12 |
| 8 | ranges2 | 61–75 (63.5) | 66–83 (73.3) | 1 |
| 8 | claim4 | 61–66 (62.6) | 66–91 (70.5) | 1 |
| 8 | claim16 | 62–64 (62.4) | 63–77 (66.5) | 0 |
| 8 | claim16NC | 62–70 (62.9) | 63–80 (67.6) | 1 |
| 8 | guided | 62–64 (63.2) | 63–90 (68.9) | 1 |
| 8 | guidedNC | 62–64 (63.2) | 63–71 (67.4) | 0 |
| 7 | even | 76–79 (77.4) | 77–86 (80.3) | 6 of 12 |
| 7 | ranges2 | 70–71 (70.2) | 71–82 (73.8) | 1 |
| 7 | claim4 | 68–70 (69.2) | 70–75 (71.6) | 0 |
| 7 | claim16, claim16NC | 65–67 (66.0) | 66–75 (67.8–68.6) | 0 |
| 7 | guided, guidedNC | 66–69 (67.0–67.5) | 68–72 (69.4–69.5) | 0 |
| 4 | even | 81–84 (82.3) | 82–117 (88.1) | 1 (the Spotlight cell) |
| 4 | every other rule | 81–85 (81.5–83.2) | 82–101 (83.2–85.6) | 0–1 |

- **B reads 0.89–0.92 of `even` at 8 threads** (62–63 against 69) with the
  90th percentile at 63–71 for `guidedNC` against 73–85, and **0.85–0.88 at
  7** (66–67.5 against 77.4): `claim16` and `claim16NC` are the best there by
  1–1.5 ns, `guided` and `guidedNC` next, `claim4` 69, `ranges2` 70. The
  rules differ by 1–2% among themselves; the tails differ more (`claim4` and
  `guided` reach 90–91 once each at 8 threads, `guidedNC` never passes 71).
- **At 4 threads every rule reads 81–85**: the four threads run alike and
  there is nothing to balance (which cores ran them the probe cannot say).
- **Thread count under B**: 8 beats 7 beats 4 (62–63 / 66–67 / 82). Logical
  CPUs holds here under B as it did under `even`.
- **Not the ~50 ns of step 4's estimate.** A work-proportional split of four
  cores at 316 and four at 530 ns per element would end at about 990 µs (49
  ns); B ends at 1,220–1,260 (62). The trace's leads, not explanations: the
  median worker piece rate is 463–467 ns per element at 8 threads (NC; the
  caller's own pieces run at 314–316) against 433–438 at 7 and 327–333 at 4,
  and an unquiet follow-up (`followup/`, this session active, a reading) reads
  330 / 365 / 402 / 465 at 4 / 5 / 6 / 8 threads; and the longest piece in a
  call is 2.5–4× the median rate (`claim16NC`: 184–206 µs for 156 elements at
  8 threads, 137 µs at 4). Whether the rise is placement (each thread spending
  more of its time on an efficiency core as threads are added), the cores
  slowing as more are loaded, or interruptions, the probe does not record.
  `powermetrics` (`powermetrics_e1.md`) rules out the second: the P cluster
  holds 3.05–3.12 GHz through the quiet items at every thread count. It also
  shows the E cores at 5–14% active during the 4-thread items and 21–36%
  during the 7- and 8-thread items, so the added workers do run on the E
  cluster; its 5 s samples span the busy gaps and cannot say which cores ran
  which pieces. Placement or interruptions, then.

## 2. The trace: the caller's later first worker exists on M too, and costs nothing on Gamma CDF

Gamma CDF 20,000, medians over the calls, both rounds, gaps 0 / 2 / 20 ms
(`trace_r*_t*.txt`; per-cell rows in `analysis.md`).

| Threads | Rules | First worker starts (µs) | Runners | Caller's share | Worker piece ns | Last piece ends (µs) |
|---|---|---|---|---|---|---|
| 8 | NC | 6.2–6.5 / 11.0–11.4 / 8.0–9.0 | 8 of 8 | 0 | 463–467 | 1,230–1,262 |
| 8 | caller joins | 11.3–14.3 / 18.6–19.4 / 28.6–29.9 | 8 of 8 | 0.18–0.19 at 314–316 ns | 492–503 | 1,219–1,262 |
| 7 | NC | 5.6–6.2 / 10.5–11.1 / 7.5–8.9 | 7 of 7 | 0 | 433–438 | 1,293–1,340 |
| 7 | caller joins | 12.5–13.9 / 18.4–19.0 / 27.8–29.6 | 7 of 7 | 0.20–0.21 at 313–316 ns | 456–468 | 1,293–1,376 |

- **When the caller blocks, the first worker starts 6 µs in back to back, 11
  after 2 ms and 8–9 after 20 ms; when it keeps working, 13–14, 19 and
  29–30.** So on M, as on K, a woken worker starts later while its waker keeps
  the CPU: about 7 µs later back to back, 8 after 2 ms, 20 after 20 ms (K:
  40–63 against 11–15). Unlike K, every woken worker gets a piece in every
  cell, and the call ends at the same time either way (8 threads: 1,219–1,262
  against 1,230–1,262; `guided` and `guidedNC` both 63.2 in the timed cells).
- The caller's own pieces run at 313–316 ns per element, the workers' median
  at 456–503: the caller's 18–21% of the elements is work done at the fastest
  rate in the call.
- `LastWorkerStartUs` is the start of the last piece a worker ran
  (1,030–1,250 µs, 90–230 µs before the end at every thread count, 4 included:
  `followup/`), not a wake time.
- **LogNormal 10,000 after a gap**: with the caller, the workers' pieces run at
  14–27 ns per element against the caller's 5–6 (cold cores) and the caller
  does 53–74% of the elements; the first worker starts 19 µs in after 2 ms and
  29 after 20 ms, against 8–12 without the caller. The call ends at 45–71 µs
  with the caller and 47–76 without, at 7–8 threads: level. VECTORIZED takes
  39–40 µs; no B rule reaches it after a gap at any thread count (best 4.3–4.5
  ns at 4 threads with the caller, 5.2–5.8 at 7–8), and back to back `claim4`
  at 4 threads reads 2.9 against `vec`'s 4.0.
- **The submit loop** takes 4–10 µs on both rows (K: 6–14 and 15–28), a quarter
  of a 35–45 µs LogNormal call back to back.

## 3. Cheap rows as a fraction of `even`: B helps at 7–8 threads; the NC rules lose at 4 threads after a gap

Quiet, each rule against `even` at the same thread count, gap and round;
range over the three gaps and two rounds.

| Row | Rule | 8 threads | 7 threads | 4 threads |
|---|---|---|---|---|
| LogNormal 10,000 | ranges2 | 0.95–1.16 | 1.00–1.06 | 0.96–1.23 |
| | claim4 | 0.80–0.86 | 0.60–0.99 | 0.60–0.85 |
| | claim16 | 0.86–0.97 | 0.81–1.03 | 0.71–0.82 |
| | claim16NC | 0.90–0.98 | 0.94–1.01 | 0.77–1.46 |
| | guided | 0.79–0.97 | 0.75–0.99 | 0.64–0.76 |
| | guidedNC | 0.84–0.97 | 0.83–0.98 | 0.73–1.34 |
| Poisson 10,000 | ranges2 | 1.01–1.09 | 0.98–1.05 | 0.81–1.04 |
| | claim4 | 0.84–0.98 | 0.84–1.01 | 0.71–0.98 |
| | claim16 | 0.85–1.05 | 0.84–1.04 | 0.72–0.97 |
| | claim16NC | 0.88–1.05 | 0.87–1.06 | 0.76–1.01 |
| | guided | 0.83–0.99 | 0.80–0.99 | 0.70–0.93 |
| | guidedNC | 0.86–0.99 | 0.83–1.02 | 0.78–1.00 |

- **A (`ranges2`) is ruled out here as on K**: 0.95–1.23 of `even` on
  LogNormal, 0.81–1.09 on Poisson, level with B on Gamma CDF at 8 threads and
  behind it at 7.
- **At 7–8 threads every B rule is 0.75–1.06 of `even`**; `guided` and
  `claim4` are the best (0.79–0.99 on LogNormal, 0.80–1.01 on Poisson), the NC
  rules 0.83–1.06.
- **At 4 threads after a gap the NC rules lose to `even` and to the rules with
  the caller, in both rounds.** LogNormal 10,000 after 2 ms: `claim16NC` 8.2
  and `guidedNC` 7.4–7.6 ns against `even` 5.6, `guided` 4.3, `claim4`
  4.2–4.8, `claim16` 4.6 (`vec` 3.9); after 20 ms `claim16NC` 8.0 and
  `guidedNC` 7.6 against `even` 6.6–6.9, `guided` 4.4, `claim4` 4.6–4.7. Without
  the caller four cold workers must wake and claim; with it the caller, awake
  on the fastest core, does most of a 40 µs call. Not traced at 4 threads (the
  trace pass ran at 8 and 7).
- **Against VECTORIZED.** Poisson 10,000 after 20 ms reads 8.6–9.7 under every
  rule at 7–8 threads against `vec`'s 9.2, and 6.2–6.5 at 4 threads; LogNormal
  10,000 reaches `vec` (3.9) under no rule after a gap. As on K, this is the
  work floor's case (E2), not the rule's.

## 4. Two spinners: B helps at every thread count, most at 7 and 4

Gamma CDF, 12 round-cells per rule; `vec` 313–315.

| Threads | even, median (90th pct.) | B rules, median (90th pct.) | B / even | ranges2 |
|---|---|---|---|---|
| 8 | 100–102 (102–113) | 90–100 (95–110); claim16, guided, guidedNC 91–98 | 0.92–0.96 (claim4 0.97) | 99–102 |
| 7 | 107–109 (109–119) | 87–98 (96–111) | 0.85–0.90 | 104–106 |
| 4 | 131–133 (133–142) | 116–120 (119–146) | 0.89–0.91 | 119–120 |

- Unlike K, where the loaded cells were bimodal and no rule was reliably
  better back to back or after 2 ms, **on M every B rule reads 0.84–0.98 of
  `even` in every loaded Gamma CDF cell**, at all three gaps.
- **8 threads stays the best count under load** (94.9 under B against 95 at 7
  and 118 at 4); `even`'s loss at 7 (107.6 against 100.5) is what B recovers.
- Cheap rows under load: B 0.75–0.98 of `even` on Poisson (`claim4`, `claim16`,
  `guided` 0.75–0.91 at 7–8 threads); LogNormal `claim4` and `guided`
  0.69–1.09, mostly below 0.95; `claim16NC` 1.02–1.12 at 4 threads after a gap,
  the quiet pattern again.

## For step 5

- **`guidedNC` holds on M as a level-best rule on Gamma CDF**: 63.2 ns at 8
  threads (`claim16` 62.4, `claim16NC` 62.9, within 1%), 67.5 at 7 (`claim16`
  and `claim16NC` 66.0, 2% better), 81.9 at 4, with the tightest 90th
  percentile at 8 threads (63–71). On the cheap rows at 7–8 threads it reads
  0.83–1.02 of `even`, 3–8% behind `guided`.
- **The caller taking part: for, on M.** Level on Gamma CDF at 7 and 8 threads
  (every runner gets a piece despite the 7–20 µs later first start), better on
  the cheap rows at 7–8 (`guided` 0.75–0.99 against `guidedNC` 0.83–1.02), and
  much better at 4 threads after a gap (4.3–4.4 against 7.4–7.6 ns on LogNormal
  10,000; 6.2–6.3 against 6.5–7.2 on Poisson), where the NC rules lose to
  `even`. K's mechanism, workers starting later while the caller keeps its
  CPU, is present on M at a third of K's delay and without K's lost runners.
  Z (`../2026-12-01-zen4-e1-sched/`) reads as M does, with no delay at all;
  I decides whether K's delay is macOS's or hyper-threading's. If I agrees,
  `guided` with the caller; otherwise `guidedNC` with a floor (E2) that keeps
  40 µs calls off the pool, which is where the NC rules lose here, or the
  caller joining gated by work per call (dev's `PLAN.md`, step 5, the open
  item after Z's entry).
- **Thread count**: logical CPUs (8) holds under B, quiet and loaded, on Gamma
  CDF. On the cheap rows after a gap 4 threads beats 7–8 under every rule
  (LogNormal 4.3–4.7 against 5.2–7.9, Poisson 6.2–6.5 against 7.5–9.0): the
  floor's question (E2), not the count's.
- **A (`ranges2`) is out**, as on K.
- **Open on M**: why B at 8 threads ends at 62 ns rather than the ~49 of a
  work-proportional split (the worker piece rate rising with the thread
  count; longest pieces 2.5–4× the median; the P cluster's clock is steady, so
  placement on the E cluster or interruptions); which cores run which pieces
  (the probe cannot tell P from E, and `powermetrics`' 5 s samples resolve
  items, not pieces); the 4-thread NC loss, not traced.
