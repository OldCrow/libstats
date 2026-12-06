# Kaby Lake: E2 stage 2 — floor rules, the late join and its bound

2026-12-06 UTC (2026-12-05 local), MacBook Pro 14,1 (i7-7820HQ, 4 cores / 8
threads, AVX2+FMA), macOS 13.7.8, AppleClang 15, Release. Prototype at
`1ce48d9` (clean; library rebuilt there, 0 warnings, 137/137);
`environment.txt` has the probe's and library's hashes. Screen locked,
`caffeinate -i -m -s` held, run outside the Claude Code sandbox; every
process started below a 1-minute load of 2.0 (`run.txt`: 1.35–1.99).
Run 02:53–05:10 UTC.

**The question** (dev's `PLAN.md`, step 5, E2 stage 2): how few helpers
should a batch wake, measured as a floor F in µs of work per helper
(floor(N × cost ÷ F) helpers, none meaning the caller runs alone), with the
cost taken from the row (`r`) or from the tier (`t`, the geometric mean of
Poisson's and LogNormal's); does the late join (`guidedJ`) hold up on cheap
rows and after sleeping gaps; and does its bound (50 µs against 100 µs)
matter.

**Method.** `e2_floor_run.sh.txt` (`tools/bench/e2_floor_run.sh` at
`1ce48d9`): `T=8 MAX_LOAD=2.0 JOIN_ALT=100`, two rounds, the gap modes'
order alternating. Every process `SCHED_WAKE=batch`,
`SCHED_JOIN_WAIT=yield`, `SCHED_JOIN_US=50` (the `_j100` files: 100, for
`guidedJ` only). Cheap rows: Poisson and LogNormal PDF at 4,096, 6,000,
10,000, 15,000 and 25,000, busy gaps 0, 2 and 20 ms and sleeping gaps 2 and
20 ms. Gamma CDF at 15,000 and 20,000, sleeping gaps only. 28 schedules per
cell, then a traced pass of the floor-0 rules. `tables.md` is
`tools/bench/e2_floor_analyze.py` on this directory; section numbers below
refer to it.

**Correctness and gates.** All 4,104 timed rows and every traced row
bit-identical to `vec`; no probe hung; no gate waited out. `vec` per
process agrees within 1.09× in every cell (section 7). Sleeping gaps ran
long on the locked screen, as before (accepted as 3 ms, 2026-12-02): 2 ms
came out 3.01–3.19 ms and 20 ms 24.7–30.2 ms. The tables label them by the
gap asked.

**Costs** (section 1): Poisson 21.65–22.87 ns per element, LogNormal
6.01–6.36, the tier 11.41–12.06, Gamma CDF 289–294; under 1.06× between
processes.

Helpers woken by `guided` (T−1 = 7 at most) at the five sizes:

| Floor | Poisson, row | LogNormal, row | either, tier |
|---|---|---|---|
| 10 µs | 7 7 7 7 7 | 2 3 6 7 7 | 4 7 7 7 7 |
| 25 µs | 3 5 7 7 7 | 0 1 2 3 6 | 1 2 4 7 7 |
| 50 µs | 1 2 4 6 7 | 0 0 1 1 3 | 0 1 2 3 5 |
| 100 µs | 0 1 2 3 5 | 0 0 0 0 1 | 0 0 1 1 2 |

## 1. Cheap rows: a floor of 25 µs on the row's cost is the best single choice

Time ÷ the cell's best, geometric mean over the cell's ten row-sizes
(worst cell in brackets), from section 3:

| Schedule | busy 0 | busy 2 ms | busy 20 ms | sleep 2 ms | sleep 20 ms |
|---|---|---|---|---|---|
| `guided` floor 0 | **1.102** (1.34) | 1.257 (2.43) | 1.228 (2.31) | 1.127 (1.51) | 1.129 (1.52) |
| `guided/F25r` | 1.104 (1.24) | 1.133 (1.48) | 1.101 (1.35) | **1.084** (1.23) | **1.072** (1.15) |
| `guided/F50r` | 1.221 (1.43) | **1.076** (1.23) | 1.060 (1.19) | 1.106 (1.25) | 1.106 (1.29) |
| `guided/F100r` | 1.486 (2.08) | 1.077 (1.31) | **1.057** (1.27) | 1.224 (1.55) | 1.256 (1.60) |
| `guidedJ/F25r` | 1.134 (1.33) | 1.170 (1.70) | 1.158 (1.88) | 1.116 (1.24) | 1.121 (1.23) |
| `guidedNC` floor 0 | 1.203 (1.70) | 1.259 (2.47) | 1.266 (2.45) | 1.176 (1.60) | 1.152 (1.60) |

- **Back to back, every helper pays**; with a gap, a small batch is worse
  with all of them. At floor 0 after a busy 2 or 20 ms gap, LogNormal at
  4,096 takes 19.4–20.6 ns per element against `vec`'s 8.3–8.5 (2.4×), and
  `vec` or a floor that wakes none is the cell's best for LogNormal up to
  6,000 and Poisson at 4,096 after 20 ms (section 2).
- **No one floor is best in every state**, and the rule cannot see the
  state (the sleeping state is an analysis key only). `guided/F25r` has the
  lowest worst state: at most 1.133 of the best, against 1.257 for floor 0
  and 1.221 for F50r. It costs nothing back to back (1.104 against 1.102).
  Its worst cells are LogNormal at 6,000 and 10,000 after a busy gap
  (1.28–1.48, one or two helpers); F50r would win there and lose back to back.
- **The row's cost beats the tier's** for every rule in every state
  (section 3). The tier's cost over-helps LogNormal (4–7 helpers at F10t
  where the row's gives 2–3) and under-helps Poisson.
- **`guidedNC` is last in every state**: on cheap rows the caller's share
  is worth having (`guided` ÷ `guidedNC` at floor 0, back to back,
  0.72–1.13; section 4).

## 2. `guidedJ` against `guided` and `guidedNC`

- **At floor 0 the late join is level with `guided`**: geometric means
  1.125 against 1.102 back to back, and within 0.02 of it after every gap
  (section 3). Per round-cell, `guidedJ` ÷ `guided` is 0.86–1.20 back to
  back and 0.94–1.15 elsewhere, bar one 0.74 (section 4).
- **With a floor that wakes one to three helpers, the late join loses**:
  `guidedJ/F25r` reaches 1.70 and 1.88 of the best at LogNormal 6,000 after
  a busy gap (one helper), where `guided/F25r` reads 1.28–1.35.
- **The cause is the caller's late return to a CPU** (section 6; the
  follow-up `../2026-12-06-kabylake-e2-joinwait/` finds the
  condition-variable wait overshooting just as much). The bound never
  ends the wait: 1 traced cell in 108 shows any timeout. But the wait runs
  long after the first worker has started. Back to back it is 8–10 µs
  (first worker at 10–11 µs). After a busy 20 ms gap it is 72–77 µs, with
  the first worker in at 8.5–10 µs. After a sleep it is 84–112 µs, with the
  first worker in at about 48 µs. Single waits reach 0.2–0.4 ms in the
  busy states and 2.5–3.3 ms after sleeps (`JoinWaitMaxUs`). So the caller
  that yields is not run again for tens of µs after a worker has entered.
  After a busy 20 ms gap or a sleep, it then finds little left (caller
  share 0–12%, against `guided`'s 17–78%).
  On a batch of 30–60 µs with one helper, that wait is the batch. Not
  separated: macOS's scheduling, or K's background load (near 1.8) taking
  the CPU the caller gave up.
- **This differs from the late join's first record**
  (`../2026-12-04-kabylake-e2-join/`). That run used the condition-variable
  wait, unbounded, on Gamma CDF back to back, and its waits were 8–15 µs.

## 3. Gamma CDF after a sleep

- **All three rules are level at floor 0**: ÷ `guidedNC` 0.98–1.02 in every
  round-cell (section 4). With the caller sleeping, there is no running
  caller to keep its CPU, and the four-runner state does not occur: 8
  runners in every traced cell. The first worker starts at about 48 µs
  under `guidedJ` and `guidedNC`, and at 60–89 µs under `guided`.
- **The row's cost never cuts helpers here** (N × 290 ns ÷ 100 µs is 43 or
  more, capped at 7). Every `/F…r` schedule is floor 0 under another name.
- **The tier's cost under-helps it, as designed**. F50t wakes 3–4 helpers,
  1.45–1.84× the best. F100t wakes 1–2, 2.2–3.5×. F25t wakes 6–7 and
  costs at most 1.15× floor 0 where it wakes 6.
- **Section 3's "best floor" for Gamma CDF is noise.** It comes from a
  few cells that are 6–42% faster than neighbours waking the same helpers.
  The largest are the shortest sleeps of the run:
  - 2 ms: `guided/F10r` at 20,000 reads 66.9 against 115.8, `guided/F25t`
    at 15,000 reads 77.8, and `guidedJ/F100t` at 20,000 reads 128.9
    against 197. Their sleeps had medians of 3,016–3,049 µs, against
    3,150–3,192 µs for the other 2 ms cells.
  - 20 ms: `guidedJ/F100r` at 20,000 reads 84.4 against about 115. Its
    sleep, 25,027 µs, is the shortest of the 20 ms cells (up to 30,191).

  The milder ones (96–109) sit at 3,152–3,179 µs, among normal cells.
  These cells measure the timer on a locked screen, not the floor.
- After a sleep the caller alone is slow. `vec` reads 409–513 ns per
  element against a busy cost of 290, Poisson 54–65 against 21.7, and
  LogNormal 20–23 against 6.0. The clock drops while the caller sleeps.
  Parallel then wins at every size (0.21–0.24 of `vec` for Gamma CDF,
  0.32–0.71 for Poisson).

## 4. The join bound: 50 µs against 100 µs makes no difference

`guidedJ` at 100 µs ÷ at 50 µs, per cell (section 5): 0.97–1.12 at floor 0
(Poisson 6,000: 1.08–1.11; LogNormal 4,096 busy 0: 1.12; the rest within
0.97–1.05), and 0.97–1.07 as the geometric mean over the floor schedules.
Expected: the bound almost never ended a wait (§2), so its value has
nothing to act on.

## For step 5

- **Floor: 25 µs of the row's own cost per helper** has the lowest worst
  state on K (at most 1.133 of the best, 1.104 back to back). The row's
  cost wins over the tier's in every state. The other machines decide
  whether 25 µs holds or the floor is per tier.
- **The late join's caller returns late on K.** It returns 50–65 µs after
  the first worker's start, which makes `guidedJ` lose where a floor leaves
  few helpers. At floor 0 it is level with `guided`. The follow-up
  (`../2026-12-06-kabylake-e2-joinwait/`) finds that the
  condition-variable wait does not help. Keep the yield loop. Open for the
  user: no late join where the floor wakes few helpers. The bound's value
  (50 or 100 µs) does not matter on K.
- **`guidedNC` is never best on cheap rows**: the caller takes part.
- Gamma CDF after a sleep does not separate the rules or the row floors on
  K. Its spread is the locked-screen timer.
- I runs the same matrix next (`MAX_LOAD=0.30`, `schedutil`), then M,
  then Z.
