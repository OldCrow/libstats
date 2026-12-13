# Z, E4 follow-up: one notify_one per helper against one notify_all, 2026-12-09

The E4 trace (`../2026-12-09-zen4-e4-trace/`) found the caller of a PARALLEL
LogNormal call of 10,000–15,000 held 14–85 µs in `submitBatch`, whose
`notify_all` wakes all 11 idle workers for the 2–3 helpers the floor asks for.
This run compares that wake with one `submitVoid` (a lock, a push and a
`notify_one`) per helper, on the same cells. Same machine, library build and
code as E4; launcher `tools/bench/e4_trace_z.ps1` at `8f459a0`, run as
`-Wakes batch,loop -Timed vec,lib,guided/F10r -Traced vec,guided/F10r`; 12
threads (the default); clang-cl Release; probe 0 warnings (`probe_build.txt`).

21:59–22:16, screen locked; 16 processes exit 0, gates at 7.1% or less, no
standby event (`run.txt`); every row bit-identical to `vec`. Each line runs
under `SCHED_WAKE=batch` then `loop`, adjacent; two rounds, the second in
reverse order. `lib` (the library's own wake in both processes) is the
control: `lib` ÷ `vec` reads the same under both, e.g. LogNormal 10,000 busy
2 ms 1.30 and 1.35 against 1.31 and 1.31.

## Results

**1. One notify_one per helper cuts the caller's wake 3–5×.** Traced
`guided/F10r` (the library's rule), mean of the rounds, µs to the caller's
first claim, batch → loop:

| LogNormal | 10,000 (2 helpers) | 15,000 (3 helpers) |
|---|---:|---:|
| back to back | 13.8 → 2.8 | 13.6 → 4.1 |
| busy 2 ms | 18.4 → 3.2 | 18.8 → 4.4 |
| busy 20 ms | 27.2 → 6.6 | 26.5 → 8.2 |
| sleep 2 ms | 30.6 → 8.9 | 31.5 → 12.0 |
| sleep 20 ms | 84.8 → 23.4 | 88.3 → 25.3 |

The caller's share of the elements rises from 0.08–0.24 to 0.30–0.97.

**2. It removes the loss after a short gap, not after a long one.**
`guided/F10r` ÷ `vec` by round, batch → loop, LogNormal 10,000: back to back
0.82, 0.83 → 0.66, 0.69; busy 2 ms 1.32, 1.35 → 1.01, 1.01; busy 20 ms 1.57,
1.64 → 1.43, 1.43; sleep 20 ms 1.94, 1.65 → 1.21, 1.49 (sleep 2 ms is noisy:
1.11, 1.08 → 1.56, 0.74). LogNormal 15,000, busy 20 ms: 1.19, 1.18 → 1.24,
1.18. After a 20 ms busy gap at 10,000 the caller does 97% of the work and the
call still ends at 35.9 µs, against `vec`'s 26–28 (2.61–2.75 ns per element
in this run): it waits for a piece a late
helper claimed.

**3. On a near-full wake it costs a little back to back.** Poisson wakes 10
helpers at 10,000 and 11 (a full wake) at 15,000. `guided/F10r` ÷ `vec`, batch
→ loop: 10,000 back to back 0.32, 0.32 → 0.37, 0.36; busy 2 ms 0.44, 0.47 →
0.51, 0.52; 15,000 back to back 0.28, 0.28 → 0.32, 0.32; after 20 ms gaps no
consistent difference. The caller's first claim, back to back: 16.9 → 20.3 µs
at 10,000. Ten or eleven lock-push-notify steps cost the caller more than one
`notify_all` when the helpers are hot.

## Reading

[Inference, untested] Two costs make up E4's loss. The first is the wake:
`notify_all` for a few helpers, about 10–60 µs of the caller's time, which a
`notify_one` per helper removes. The second remains after a long gap: a helper
that starts late still claims a piece, and the call waits for it on a core
just out of idle. No wake removes the second; only fewer helpers after a long
gap would, and the time since the last call is not a rule input (E2 decided).
