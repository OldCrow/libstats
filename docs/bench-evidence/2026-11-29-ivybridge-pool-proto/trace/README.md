# Ivy Bridge: the pool trace (runbook part D)

2026-11-29, the same machine, build and library as `../README.md`
(`06bc3f1`, code `71f527a`), governor `schedutil`, straight after part C.
Screen locked; every process started below a 1-minute load of 0.30
(`run.txt`: 0.23–0.29). `trace_run.sh.txt` is `tools/bench/pool_trace_run.sh`
with `T_LOW=4 T_HIGH=8 MAX_LOAD=0.30`; `pool_trace.cpp.txt` is the probe. Two
rounds (`r1.txt`, `r2.txt`). The method is K's
(`../../2026-11-29-kabylake-pool-split/trace/README.md`): per cell the median
call in ns per element and, as medians over the timed calls, the workers used,
the most pieces on one worker, and each worker's start and end by start rank.

The probe reproduces the bench: Gamma CDF, 8 threads, 20,000 reads 139 / 160 /
395–521 ns here at no gap / 2 ms / 20 ms, against 150 / 163 / 546 in part C.

## 1. Gamma CDF at 8 threads: the eighth worker starts late in every spaced cell

Gamma CDF, 20,000, 8 threads:

| Gap | ns per element (r1, r2) | Workers | Most pieces on one | 7th worker starts (µs) | 8th worker starts (µs) | Call ends (µs) | Piece ns per element |
|---|---|---|---|---|---|---|---|
| none | 139, 139 | 8, 8 | 2, 2 | 31, 31 | 33, 33 | 2781, 2773 | 1084, 1083 |
| 250 µs | 172, 171 | 8, 8 | 2, 2 | 81, 80 | 541, 398 | 3425, 3400 | 1065, 1060 |
| 500 µs | 171, 171 | 8, 8 | 2, 2 | 81, 82 | 669, 655 | 3387, 3394 | 1062, 1060 |
| 1 ms | 171, 174 | 8, 8 | 2, 2 | 83, 84 | 244, 300 | 3405, 3440 | 1071, 1065 |
| 2 ms | 161, 159 | 8, 8 | 2, 2 | 83, 83 | 383, 358 | 3166, 3160 | 1078, 1078 |
| 3 ms | 156, 155 | 8, 8 | 2, 2 | 82, 87 | 208, 259 | 3107, 3091 | 1082, 1082 |
| 5 ms | 179, 180 | 8, 8 | 2, 2 | 100, 101 | 305, 350 | 3546, 3559 | 1200, 1203 |
| 10 ms | 387, 381 | 8, 8 | 2, 2 | 123, 125 | 3185, 3263 | 7671, 7557 | 2031, 1976 |
| 20 ms | 395, 521 | 8, 8 | 2, 2 | 139, 142 | 925, 3160 | 7864, 10316 | 1539, 3013 |

Gamma CDF, 15,000, 8 threads:

| Gap | ns per element (r1, r2) | Workers | Most pieces on one | 7th worker starts (µs) | 8th worker starts (µs) | Call ends (µs) | Piece ns per element |
|---|---|---|---|---|---|---|---|
| none | 189, 191 | 8, 8 | 1, 1 | 78, 80 | 636, 577 | 2793, 2820 | 1048, 1050 |
| 250 µs | 173, 182 | 8, 8 | 1, 1 | 79, 81 | 399, 443 | 2580, 2674 | 1065, 1056 |
| 500 µs | 185, 190 | 8, 8 | 1, 1 | 81, 82 | 568, 557 | 2753, 2832 | 1062, 1060 |
| 1 ms | 202, 203 | 8, 8 | 1, 1 | 85, 86 | 463, 394 | 2999, 3013 | 1065, 1066 |
| 2 ms | 183, 182 | 8, 8 | 1, 1 | 84, 84 | 695, 562 | 2730, 2718 | 1077, 1080 |
| 3 ms | 188, 183 | 8, 8 | 1, 1 | 97, 95 | 419, 424 | 2804, 2734 | 1159, 1128 |
| 5 ms | 215, 194 | 8, 8 | 1, 1 | 108, 110 | 516, 505 | 3152, 2906 | 1411, 1306 |
| 10 ms | 472, 511 | 8, 8 | 1, 1 | 132, 140 | 3106, 3296 | 7008, 7587 | 2436, 2587 |
| 20 ms | 597, 595 | 8, 8 | 1, 1 | 140, 142 | 3457, 3041 | 8885, 8853 | 3176, 3209 |

- **Each cell reads one value, the same in both rounds** (the 20 ms cell at
  20,000 apart). K's cells read one of two values; here the late worker is
  there every time.
- **After any gap from 250 µs, seven workers start within 80–142 µs and the
  eighth 0.2–0.7 ms into the call; at 10 and 20 ms it starts 0.9–3.5 ms in.**
  All eight are used and none runs a second range, so the call ends when the
  late worker does. Back to back at 20,000 all eight start within 33 µs. At
  15,000 the eighth is 0.6 ms late back to back as well.
- **From a 10 ms gap the work itself runs 2–3× slower** (pieces at 2,000–3,200
  ns per element against 1,050–1,080): the workers' cores are at a low clock,
  as the 2026-11-23 `pool_wake_bench` run found. Between 250 µs and 3 ms the
  pieces run at the full rate and the call's extra time is the late worker's.

4, 7 and 8 threads at 20,000:

| Threads | Gap | ns per element (r1, r2) | Workers | Last worker starts (µs) | Call ends (µs) | Piece ns per element |
|---|---|---|---|---|---|---|
| 4 | none | 212, 213 | 4, 4 | 48, 49 | 4229, 4232 | 828, 828 |
| 4 | 2 ms | 269, 269 | 4, 4 | 98, 99 | 5332, 5323 | 1037, 1037 |
| 4 | 20 ms | 622, 623 | 4, 4 | 104, 101 | 12354, 12375 | 2425, 2425 |
| 7 | none | 164, 163 | 7, 7 | 100, 98 | 3239, 3231 | 1062, 1061 |
| 7 | 2 ms | 254, 269 | 7, 7 | 132, 133 | 5040, 5322 | 1605, 1750 |
| 7 | 20 ms | 472, 473 | 7, 7 | 143, 143 | 9364, 9374 | 3099, 3105 |
| 8 | none | 139, 139 | 8, 8 | 33, 33 | 2781, 2773 | 1084, 1083 |
| 8 | 2 ms | 161, 159 | 8, 8 | 383, 358 | 3166, 3160 | 1078, 1078 |
| 8 | 20 ms | 395, 521 | 8, 8 | 925, 3160 | 7864, 10316 | 1539, 3013 |

- **7 threads do not leave a range waiting** (last worker 98–143 µs at every
  gap), **but the call is slower than at 8**: 164 against 139 ns back to back,
  254–269 against 160 at 2 ms. At 2 ms the seven workers' pieces run at
  1,605–1,750 ns per element where the eight's run at 1,078; why is not
  traced. At 20 ms the two are level within the rounds (472 against 395 and
  521).
- **4 threads start together** (last worker 48–104 µs) and run each piece
  faster back to back (828 ns: no hyper-thread sibling is busy), but the call
  takes 1.5× the time of 8. After 20 ms their pieces run at 2,425 ns.

## 2. LogNormal PDF at 10,000: the wake-up cost, at any thread count

A range at 8 threads is about 1,250 elements, 15–25 µs of work at the full
clock.


| Threads | Gap | ns per element (r1, r2) | Workers | First worker starts (µs) | Second | Last | Call ends (µs) | Piece ns per element |
|---|---|---|---|---|---|---|---|---|
| 4 | none | 5.6, 6.3 | 4, 4 | 6, 6 | 7, 7 | 11, 11 | 48, 55 | 13, 15 |
| 4 | 2 ms | 22.5, 22.0 | 4, 4 | 13, 13 | 55, 54 | 66, 66 | 197, 196 | 44, 44 |
| 4 | 20 ms | 28.7, 21.8 | 4, 4 | 52, 12 | 53, 55 | 73, 68 | 249, 198 | 59, 47 |
| 5 | none | 6.1, 6.2 | 5, 5 | 6, 6 | 7, 7 | 12, 12 | 55, 56 | 17, 17 |
| 5 | 2 ms | 17.5, 16.4 | 4, 4 | 13, 13 | 53, 53 | 69, 69 | 155, 143 | 31, 29 |
| 5 | 20 ms | 21.7, 25.3 | 4, 5 | 14, 14 | 56, 66 | 75, 71 | 195, 233 | 46, 59 |
| 6 | none | 5.6, 5.4 | 6, 6 | 6, 6 | 9, 9 | 15, 14 | 51, 51 | 19, 20 |
| 6 | 2 ms | 24.4, 25.3 | 5, 5 | 13, 13 | 53, 55 | 130, 120 | 222, 231 | 58, 58 |
| 6 | 20 ms | 19.1, 19.3 | 5, 5 | 21, 22 | 54, 59 | 98, 63 | 162, 174 | 37, 39 |
| 7 | none | 5.1, 5.3 | 7, 7 | 8, 8 | 8, 8 | 15, 16 | 46, 47 | 20, 21 |
| 7 | 2 ms | 24.2, 24.3 | 6, 6 | 13, 14 | 68, 67 | 90, 92 | 221, 222 | 69, 69 |
| 7 | 20 ms | 22.9, 23.1 | 6, 6 | 19, 21 | 57, 59 | 80, 74 | 209, 208 | 68, 63 |
| 8 | none | 6.6, 6.5 | 7, 7 | 8, 7 | 9, 9 | 25, 25 | 58, 58 | 21, 20 |
| 8 | 2 ms | 21.6, 20.9 | 6, 6 | 14, 14 | 57, 55 | 73, 61 | 200, 190 | 74, 66 |
| 8 | 20 ms | 18.9, 19.2 | 7, 7 | 14, 16 | 59, 61 | 73, 82 | 164, 170 | 60, 61 |

- **Back to back every count reads 5.1–6.6 ns per element**, all workers
  started within 11–25 µs. VECTORIZED is 12 ns in part C.
- **After 2 or 20 ms every count reads 16–29 ns.** The first worker starts at
  12–22 µs (one cell 52) and the second at 53–68 µs, and the pieces run 2–4×
  slower (29–74 ns per element against 13–21). The first workers take two or
  three ranges before the last one starts, so 4–7 workers are used at 5–8
  threads. The call is bound by the wake-up and the low clock, not by the
  number of ranges.
- 5 threads read lowest after 2 ms (16.4–17.5) and 4, 6, 7 and 8 read
  20.9–25.3; at 20 ms the order differs. No count is under VECTORIZED.

## For step 5

- **A thread count of every logical CPU strands a range here too, and does so
  in every spaced call, not some**; the cost is a 1.1–1.3× longer call between
  250 µs and 5 ms (155–180 against 139 ns per element). One thread fewer does
  not strand a range but is slower than 8 at every gap measured, so on I under
  `schedutil` "logical CPUs minus one" is not the better count; more ranges
  than threads is the option this run does not rule out.
- **A minimum range size in work** would keep LogNormal PDF at 10,000 off the
  pool after a gap on this machine at any count; back to back the pool wins
  there by 2×, so the gate depends on the caller's spacing.
- **The probe does not show which CPU a worker ran on**, so whether the late
  eighth worker waited for a CPU or for its core's clock is not known.
