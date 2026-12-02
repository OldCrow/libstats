# Kaby Lake: step 5 experiment E2, stage 0 — a sleeping gap against a busy one

2026-12-02 UTC (2026-12-01 local), MacBook Pro 14,1 (i7-7820HQ, 4 cores / 8
threads, AVX2+FMA), macOS 13.7.8, AppleClang 15, Release. Library at `71f527a`
code (the run reports `e6754f3`, which adds only the probe and evidence); probe
`tools/bench/sched_probe.cpp` at `e77e56d`. Screen locked, `caffeinate -i -m -s`
held. Every process started below a 1-minute load of 2.0 (`run.txt`: 1.67–1.97).

**Method.** The runbook's (dev's `PLAN.md`, "What E2 needs built", stage 0):
`e2_stage0_run.sh.txt` with `T=8 MAX_LOAD=2.0`. Two rounds, each a busy then
a sleeping gap (`SCHED_GAP=sleep`: the caller blocks in `sleep_for`), Gamma
CDF 15,000 and 20,000, rules `vec`, `even`, `guided` (the caller takes part)
and `guidedNC` (it waits), gaps 0, 2 and 20 ms; each followed by a traced pass
of `guided` and `guidedNC` at 20,000.

**Correctness.** All 96 timed cells bit-identical to `vec`.

## The 2 ms sleeping gap meets the runbook's stop condition

| Gap asked | Busy, achieved | Sleeping, achieved (median per cell) |
|---|---|---|
| 2 ms | 2.000 | 2.54–3.08 ms; 14 of 16 cells at 2.94–3.08 (1.47–1.54×) |
| 20 ms | 20.000 | 22.3–26.4 ms (1.12–1.32×) |

Thirteen of the 16 exceed 1.5× (3.0 ms), so **the 2 ms sleeping cells are not
records of a 2 ms gap**; read them as a sleeping gap of about 3 ms. The 20 ms
cells are inside the limit and are the stage's result on K.

**Cause: macOS stretches short sleeps while the user is idle**
(`sleep_check.txt`). Screen locked and display asleep, `time.sleep` of 2 ms
lasts 3.18 ms and of 20 ms up to 30 ms, with or without `caffeinate -i -m -s`
(the run's) or `-d`. Declaring user activity (`caffeinate -u`) brings them to
2.60 and 20.9 ms, as the smoke run before locking (2.24–2.57 ms). `-u` turns the
display on and lapses unless renewed, so it changes the quiet conditions;
the 2 ms cells are accepted as a ≈3 ms sleeping gap and not rerun
[user, 2026-12-02]. A caller on an idle Mac gets
the same stretched sleep, so the 3 ms gap is what such a caller sees.

## Results, mean of the two rounds, ns per element (median call)

| Size | Gap | vec busy / sleep | guided busy / sleep | guidedNC busy / sleep | guided ÷ guidedNC, busy / sleep |
|---|---|---|---|---|---|
| 15,000 | 0 | 308 / 323 | 78.1 / 77.0 | 69.6 / 69.9 | 1.12 / 1.10 |
| 15,000 | 2 ms (sleep ≈3) | 313 / 378 | 75.3 / 88.0 | 73.9 / 79.8 | 1.02 / 1.10 |
| 15,000 | 20 ms | 315 / 511 | 63.3 / 115.9 | 61.1 / 116.4 | 1.04 / 1.00 |
| 20,000 | 0 | 325 / 328 | 78.3 / 80.3 | 62.4 / 77.8 | 1.25 / 1.03 |
| 20,000 | 2 ms (sleep ≈3) | 325 / 408 | 61.7 / 72.8 | 72.7 / 77.3 | 0.85 / 0.94 |
| 20,000 | 20 ms | 326 / 481 | 60.6 / 111.2 | 62.2 / 114.2 | 0.97 / 0.97 |

Gap 0 has no gap in either mode, so its "sleep" column is a further pair of
back-to-back rounds. Between rounds single cells move by up to 1.5× (`even`
back to back and at 2 ms); ratios within 1.1× are noise here.

Trace, Gamma CDF 20,000, rounds 1 / 2:

| Gap | Mode | Rule | First worker starts (µs) | Caller share | Caller / worker ns per element in pieces | Last piece ends (µs) |
|---|---|---|---|---|---|---|
| 0 | busy | guided | 25.7 / 36.2 | 13.4 / 14.4% | 410 / 402, 421 / 394 | 1,388 / 1,590 |
| 0 | busy | guidedNC | 25.4 / 14.1 | — | — / 354, — / 413 | 1,545 / 1,308 |
| 20 ms | busy | guided | 41.8 / 43.2 | 12.8 / 12.8% | 417 / 411, 417 / 413 | 1,193 / 1,287 |
| 20 ms | busy | guidedNC | 21.4 / 23.6 | — | — / 410, — / 417 | 1,194 / 1,245 |
| 20 ms | sleep | guided | 59.0 / 53.0 | 13.1 / 12.5% | 822 / 826, 805 / 787 | 2,277 / 2,256 |
| 20 ms | sleep | guidedNC | 51.1 / 50.3 | — | — / 773, — / 787 | 2,214 / 2,223 |

## What it shows

1. **After a 20 ms sleep the caller's choice is level on K**: `guided` ÷
   `guidedNC` 0.97–1.00 (busy 20 ms: 0.97–1.04). The caller-joins cost is a
   back-to-back one, 1.00–1.28 over eight round-cells (mean 1.12), as in
   E1's 1.24.
2. **K's caller has no head start to lose.** Its pieces run at the workers'
   speed with a busy gap (410–421 against 394–413 ns) and with a sleeping one
   (805–822 against 773–826); its share is 12.5–14.4% either way. On Z the busy
   caller ran 1.4× faster than its workers, which is what a sleep removed.
3. **After a sleep the first worker starts late under either rule** (50–59 µs,
   against 21–24 for `guidedNC` and 42–43 for `guided` after a busy 20 ms):
   with the caller asleep there is no running waker to hand off from, so
   K's E1 advantage of the waiting caller goes too.
4. **After a 20 ms sleep the whole package runs at about half speed.** Pieces
   take 773–826 ns per element against 410–417 after a busy 20 ms; VECTORIZED
   1.48–1.62× slower, PARALLEL 1.83–1.90× slower; PARALLEL's lead over VECTORIZED
   falls from 5.0–5.4× to 4.2–4.4×. The busy gap kept every core's clock up,
   not only the caller's. After the ≈3 ms sleep VECTORIZED is 1.21–1.26×
   slower, Z's 1.19–1.25. On costly rows PARALLEL still wins by over 4×; the
   floor of stage 2 needs the sleeping gap, as Z found.

## For step 5

- **K does not separate gate (b) from (c)**: after a sleeping gap the caller
  costs nothing, and back to back it costs up to 1.25× on the costly row. Both
  rules recover that; I's sleeping-gap run is still what decides between them.
- **The macOS sleep stretch is a property of the platform**: the 2 ms cells
  are a 3 ms gap here, on every macOS run with the user idle. Stage 2's
  sleeping gaps on K and M will read the same unless the run declares user
  activity; K's 2 ms cells stand as ≈3 ms [user, 2026-12-02].
- Not covered: the 2 ms sleeping gap as asked; cheap rows (stage 2).
