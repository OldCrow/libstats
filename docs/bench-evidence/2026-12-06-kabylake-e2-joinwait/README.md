# Kaby Lake: the late join's wait, condition variable against yield

2026-12-06 UTC, MacBook Pro 14,1 (i7-7820HQ, 4 cores / 8 threads,
AVX2+FMA), macOS 13.7.8, AppleClang 15, Release. The probe and library are
those of K's stage 2 (`1ce48d9`), and the prototype head was `475cddf`.
`environment.txt` has the hashes. The screen was locked, `caffeinate -i -m -s`
was held, and the run was outside the Claude Code sandbox. Every process
started below a 1-minute load of 2.0 (`run.txt`: 1.66–1.99). The run went
from 13:33 to 15:27 UTC.

**The question.** K's stage 2 (`../2026-12-06-kabylake-e2-stage2/`) found
the late join's yield loop returning 50–65 µs after the first worker had
started. That made `guidedJ` lose where a floor wakes few helpers. On I
(Linux) the same loop returns within a few µs. Does the bounded
condition-variable wait (`SCHED_JOIN_WAIT=cv`) remove the overshoot on
macOS?

**Method.** `e2_wait_run.sh.txt`, with `T=8` and `MAX_LOAD=2.0`:
- One wait per process, `SCHED_WAKE=batch`, `SCHED_JOIN_US=50`.
- Schedules: `vec`, `guided` and `guided/F25r` as in-process references;
  `guidedJ`, `guidedJ/F25r` and `guidedJ/F50r`.
- Rows: Poisson and LogNormal PDF at 4,096, 6,000, 10,000, 15,000 and
  25,000.
- Gaps: busy 0, 2 and 20 ms; sleeping 2 and 20 ms.
- Each process is followed by a traced pass of `vec`, `guided`, `guidedJ` and
  `guidedJ/F25r`.
- Three rounds. The wait order alternates per round.

`tables.md` holds the output of `summary.awk` and `trace.awk`, both in this
directory.

**Correctness and gates.** All 1,800 timed rows and every traced row are
bit-identical to `vec`. No probe hung and no gate waited out. Sleeping gaps
ran long on the locked screen as before: 2 ms came out at 3.0–3.2 ms and
20 ms at 22.9–30.2 ms.

## 1. The condition variable overshoots just as much

These are `guidedJ`'s traces: means of the per-call medians, over three
rounds and both rows' five sizes.

| State | Rule | First worker (µs), cv / yield | Wait (µs), cv / yield | p90 (µs), cv / yield | Caller share, cv / yield |
|---|---|---|---|---|---|
| busy 0 | floor 0 | 12.3 / 10.3 | 11.2 / 10.8 | 52 / 42 | 0.14 / 0.14 |
| busy 2 ms | floor 0 | 8.5 / 7.5 | 21.6 / 26.1 | 81 / 90 | 0.03 / 0.04 |
| busy 20 ms | floor 0 | 13.3 / 8.8 | 69.1 / 72.9 | 86 / 94 | 0.10 / 0.07 |
| busy 20 ms | F25r | 14.2 / 8.6 | 64.4 / 65.4 | 73 / 79 | 0.21 / 0.20 |
| sleep 2 ms | floor 0 | 59.5 / 43.3 | 92.7 / 95.3 | 166 / 176 | 0.08 / 0.06 |
| sleep 20 ms | floor 0 | 59.3 / 45.4 | 85.5 / 94.6 | 145 / 183 | 0.10 / 0.06 |

- After a busy 20 ms gap the caller returns at 64–73 µs under either wait,
  though the first worker entered at 9–14 µs. After a sleep it returns at
  72–95 µs, with the first worker in at 40–60 µs. The waits are within
  10 µs of each other in every state.
- **Neither bound fires.** The timeout fraction is 0.000–0.001 under
  either wait, though the median wait exceeds the 50 µs bound. Once the
  caller has given up its CPU, it is not run again until tens of µs after
  the condition it waits for is true, whatever wakes it.
- Under the condition variable the first worker starts 1–16 µs later. The
  entering worker takes the job's lock to notify the caller.

## 2. Timing: no gain from the condition variable

Each figure is time ÷ the cell's best over all twelve schedule-wait pairs:
the geometric mean over the ten row-sizes, with the worst cell in brackets.

| Schedule | Wait | busy 0 | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|---|---|
| `guided` | (none) | 1.058 / 1.076 | 1.219 / 1.221 | 1.226 / 1.224 | 1.109 / 1.140 | 1.094 / 1.107 |
| `guided/F25r` | (none) | 1.068 / 1.044 | 1.109 / 1.122 | 1.115 / 1.137 | 1.029 / 1.061 | 1.054 / 1.065 |
| `guidedJ` | yield / cv | 1.090 / 1.123 | 1.219 / 1.228 | 1.236 / 1.240 | 1.113 / 1.174 | 1.112 / 1.148 |
| `guidedJ/F25r` | yield / cv | 1.080 / 1.130 | 1.190 / 1.226 | 1.201 / 1.219 | 1.093 / 1.095 | 1.098 / 1.114 |
| `guidedJ/F50r` | yield / cv | 1.182 / 1.212 | 1.132 / 1.138 | 1.143 / 1.152 | 1.097 / 1.147 | 1.121 / 1.139 |

The `guided` rows (no join wait) are read from the yield and cv processes
in turn.

- **The condition variable is level with yield or slightly worse**: 0–6%
  in the geometric mean. Per cell, cv ÷ yield is 0.90–1.33 for the `guidedJ`
  schedules. The references in the same processes, `guided` and
  `guided/F25r`, also read 0–3% apart. Most of the difference is
  process-to-process spread.
- **`guided/F25r` stays ahead of `guidedJ/F25r` under either wait**:
  1.03–1.14 against 1.08–1.23. This reproduces stage 2.

## For step 5

- **Keep the yield loop.** The condition variable gains nothing on K, and
  it delays the first worker by taking the job's lock. One mechanism serves
  every platform: Z checked yield on Windows and WSL, I on Linux.
- **The late join's loss on K is the caller's return to a CPU, not the
  wait.** A caller that gives up its CPU returns 50–65 µs after the first
  worker has started, whether it yields or blocks. Where a floor leaves
  few helpers, that delay is a large part of a 30–60 µs batch.
- **Not separated: macOS or K's load.** K's gate is a load of 2.0, and its
  background load sits near 1.8. With 8 threads on 8 logical CPUs, a caller
  that gives up its CPU may have to wait for a free one. I, gated at a load
  of 0.30, shows no overshoot. M's stage 2 traces of `guidedJ` (macOS,
  Apple silicon) can tell the two apart.
- **Candidate [OPEN, user]**: the caller joins at once when the floor wakes
  few helpers, and joins late only when it wakes most of them. The
  four-runner state needs a running caller and a full wake, so few helpers
  do not bring it back. This rule is unmeasured. On I, `guidedJ` and
  `guided` differ by 0–3%, so the rule should cost I nothing.
