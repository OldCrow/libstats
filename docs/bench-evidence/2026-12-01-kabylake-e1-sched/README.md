# Kaby Lake: step 5 experiment E1, scheduling rules on the pool prototype

2026-12-01 UTC (2026-11-30 local), MacBook Pro 14,1 (i7-7820HQ, 4 cores / 8
threads, AVX2+FMA), macOS 13.7.8, AppleClang 15, Release. Library at `71f527a`
code (the even-range split; the run reports `1c706a2`, which adds only
evidence). Screen locked, `caffeinate` held. Every quiet process, and each
round's loaded half, started below a 1-minute load of 2.0 (`run.txt`: 1.74–1.99).

**Method.** `tools/bench/sched_probe.cpp` (this commit) times one PARALLEL
batch under eight rules on the library's global pool, with no library change.
`vec` is one FORCE_VECTORIZED call; `even` is today's
`parallelForSlices` (min(T, N/64) even ranges, one pool task each); `rangesK`
is approach A (min(K·T, N/64) even ranges, one pool future each, the caller
waits); `claim4` and `guided` are approach B (pieces claimed from an atomic
index by the caller and up to T−1 woken workers; `claim4` min(4T, N/64) even
pieces, `guided` max(256, remaining/2T) elements a claim); `guidedNC` is
`guided` with up to T workers and the caller waiting. Every piece reaches the
kernel in calls of 1,024 elements, as in the library. Timing and gap loop are
`batch_gap_bench`'s (0.4 s warm-up, then at least 1 s and 20 calls; median,
10th and 90th percentile call). Rows: Gamma CDF at 15,000 and 20,000,
LogNormal PDF and Poisson PDF at 10,000; gaps 0, 2 and 20 ms; 8, 7 and 4
threads; quiet, and with two busy-looping processes (`spin2`, so 8 threads
oversubscribe K by two). Two rounds (`k_e1_run.sh.txt`; tables
`analysis.md` from `analyze_e1.py.txt`).

**Correctness.** All 576 cells bit-identical to `vec`.

**Comparability.** 56 of 288 quiet cells differ by more than 10% between
rounds, 47 of them Gamma CDF, where `even` at 8 threads reads one of two
values (K's stranded range, 2026-11-29); 6 are `vec`. Under `spin2` 49 of 288.
Differences under about 1.1× are noise here.

## 1. Approach A is ruled out: a pool future per range costs more than it saves on cheap rows

Quiet, back to back, as a fraction of `even` at the same thread count:

| Row | ranges2 | ranges4 | ranges8 | claim4 | guided |
|---|---|---|---|---|---|
| LogNormal 10,000, 8 threads | 1.58 | 2.88 | 5.68 | 0.81 | 0.86 |
| Poisson 10,000, 8 threads | 1.00 | 1.69 | 3.30 | 0.82 | 0.81 |
| LogNormal 10,000, 4 threads | 1.02 | 1.43 | 2.60 | 0.70 | 0.72 |

With 32–64 ranges of 156–312 elements, each range's submit, lock, wake and
future cost more than its work. On Gamma CDF A does as well as B. A with a
work floor would run few ranges on cheap rows and so be B's cost on costly
rows only; B is never worse than A by more than the noise and is far better
on cheap rows.

## 2. Approach B is the best rule on cheap rows, and cuts the stranded range on Gamma CDF without removing it

- **Cheap rows, quiet**: `claim4` and `guided` read 0.70–0.93 of `even` at
  every thread count and gap (LogNormal 0.70–0.88, Poisson 0.74–0.93).
- **Gamma CDF at 8 threads, quiet**: `even`'s medians are 57–61 in 6 of 12
  round-cells and 74–94 in the other 6, and its 90th percentile is 86–122 in
  every one. B's medians are 58–80; the 90th percentiles of `claim4` and
  `guided` are 71–91 in 20 of 24 round-cells (up to 115), of `guidedNC` 63–90
  in 10 of 12 (up to 111). The stranded call becomes rarer and shorter; it
  does not disappear.
- **Gamma CDF with two spinners after 20 ms**: every A and B rule reads
  0.71–0.87 of `even` at 7 and 8 threads (73–85 against 94–106 ns per
  element). After 2 ms the cells are bimodal and read 0.53–1.57 of `even`.
  **Back to back with two spinners no rule helps**: every schedule's medians
  are 75–149 and its 90th percentiles 110–186, `even` included.
- **4 threads**: no straggler to absorb; `guided` 0.94–0.97 of `even`.

## 3. The caller taking part does not pay on K

- On Gamma CDF at 7 threads the caller-joining rules read 1.02–1.20× of
  `even` (quiet, every gap: 67–78 against 63–68 for `even` and `guidedNC`).
  At 8 threads they are within 1.13× of `guidedNC` either way. Why the
  caller's share costs at 7 is not traced.
- On cheap rows joining gains 0–13% (LogNormal `guided` 0.72–0.87 of `even`
  against `guidedNC` 0.84–0.95).
- **It does not bound PARALLEL at VECTORIZED time after a gap.** LogNormal
  10,000 after 2 or 20 ms: `vec` 7.0–7.4 ns per element, the best B rule
  9.2–10.5 at every thread count. The caller submits its helpers before it
  starts work, and the woken workers run their pieces slowly; neither is
  traced here. Poisson after a gap: B 13.2–14.0 against `vec` 21.8–22.4.

## 4. Thread count under B

Quiet, Gamma CDF: `guidedNC` at 8 threads 58–80 (most cells about 60) and
at 7 threads 62–66 with the tightest tails of any cell (90th percentile
65–74); `even` at 7 has a tail too (90th percentile 95–103 in 10 of 12
round-cells). Under `spin2` with a gap, 7 and 8 read alike. K does not
separate 7 from 8 under B; it gives no reason to leave logical CPUs. On cheap
rows 4 threads read best back to back (LogNormal 3.2 against 4.3 ns): that is
the work floor's case (E2), not a thread-count one.

## For step 5

- Drop approach A.
- B with guided pieces is the candidate. Whether the caller takes part is
  open: no gain on K's costly row and up to a 1.20× loss at 7 threads, a small
  gain on cheap rows. I (cold cores after a gap), M (P and E cores) and Z
  read wake-ups differently, so E1 there decides it.
- B alone does not make a cheap row after a gap beat VECTORIZED on K; the
  floor (E2) and the gates still carry that.
- Not covered: why stranding persists in B's tails; why the caller's share
  costs at 7 threads; the per-claim cost (E3).
