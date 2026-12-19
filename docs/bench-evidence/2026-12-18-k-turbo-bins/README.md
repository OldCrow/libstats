# K: single-thread clock follows the turbo bin set by other cores (2026-12-18)

Machine K: i7-7820HQ (4C/8T, Kaby Lake), macOS 13.7.8, AppleClang 15, AC
power, screen locked, user away. Probes built `clang++ -std=c++20 -O2`, run
outside the Claude Code sandbox behind a 1-minute load gate below 2.0.

## Method
- `clkprobe.cpp`: the harness's reference chain (4096 dependent
  xorshift-multiply steps) timed back to back for 20-60 s: alone, with 1-7
  busy-loop threads, and with spinners at a 5 ms in 100 ms duty cycle
  (`clkrun.sh` -> `clkrun.log`). `clk_ep.py` measures episode lengths in the
  60 s idle traces (traces, about 565 MB, not kept). `top_b.txt`: top sampled
  during one idle trace.
- `clkcell.cpp`: simulated cells (125 blocks of N steps, cell = median block),
  60 cells alone and with 3 spinners. `clkcellrun2.sh` runs the blocks back
  to back, as the harness's busy gaps do (`clkcellrun2.log`);
  `clkcellrun.sh` sleeps 2 ms between blocks (side result only).

## Results
| other cores busy | 3.9 | 3.7 | 3.6 | 3.5 GHz |
|---|---|---|---|---|
| none (3 idle traces) | 68-72% | 16-18% | 7% | 4-5% |
| 1 spinner | - | 84% | 10% | 5% |
| 2 spinners | - | - | 88% | 10% |
| 3 spinners | - | - | 1% | 92% |

The clock is the turbo ratio limit for the active-core count (3.9/3.7/3.6/3.5
GHz for 1/2/3/4 cores). From 4 spinners on, the probe shares a physical core
(SMT) and its samples fall outside the bins. When idle, it drops a bin about
1,000 times a second. Episodes: median 12 us, p99 7 ms, longest 17 ms. The low
share per 100 ms window ranges from 1% to 99%. The busy processes are system
daemons, each under 1.5% of a core. The library's pool workers block on a
condition variable.

Simulated back-to-back cells, max/min and CV of 60 cell medians, two reps:
| block steps | alone | 3 spinners |
|---|---|---|
| 4096 | 1.09/2.7%; 2.06/21% | 1.04/1.8%; 1.04/1.6% |
| 400,000 | 1.12/2.1%; 1.07/1.7% | 1.04/1.2%; 1.01/0.1% |
| 4,000,000 | 1.13/3.3%; 1.12/5.0% | 1.01/0.3%; 1.03/0.7% |

Alone, cell medians land in different bins from one rep to the next. With 3
cores busy, all sit in the 3.5 bin. Side result: after a 2 ms sleep, a short
block runs at about 1.3 GHz (up to 2.7x slower). The harness busy-waits, so
this does not apply to the capture.

## Conclusion
The variation comes from the machine, not the library: background wakeups
change the active-core count, and the turbo limit follows. The state flickers
below a millisecond, so correcting each cell by its clock reading cannot
track it. Holding the active-core count fixed removes it.
