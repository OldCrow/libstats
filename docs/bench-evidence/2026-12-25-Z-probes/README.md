# Placement probes on Z, 2026-12-24/25

Asus TUF A16 (Zen 4, Windows 11), clang-cl 23.1.7, AVX-512, at `d3776c62`.
Screen locked, display held on, no standby event from before the builds to
the end of either run. Runbook and verdicts: `PLAN.md`, "Probe runbook".

| Files | From |
|---|---|
| `report.md`, `machine.json`, `logs/run.txt`; the `fixup`, `scratch` and `params` CSVs and logs | the full run, 22:30–00:40 |
| `report-repeat.md`, `machine-repeat.json`, `logs/run-repeat.txt`; the `alias`, `blocking`, `pool`, `pool-patched` and `ownership` CSVs and logs | the repeat of those modes, 00:40–02:10 |

For the repeated modes read `report-repeat.md`; `report.md` shows them as the
full run measured them. Cells whose passes differ by more than 10%:

| Mode | Full run | Repeat |
|---|---|---|
| `alias` (P1) | 11% | 11% |
| `blocking` (P2) | 13% | 0% |
| `pool` / `pool-patched` (P5) | 28% / 28% | 17% / 22% |
| `ownership` (P7) | 35% | 19% |

The repeat changed no verdict.

**A run before these is void.** It started at 20:24 and Modern Standby began at
20:25:44, during its builds: the runner held the display on only after them,
and counted events only from then, so it saw the exit alone. Both runs here ran
the same runner inside a wrapper that held the display from the start and
counted events over the whole time. The runner now does both itself.

## The stack block's slow mode

`buffered` cell-passes above 1.5× the cell's best pass, both runs together: 43
of 3,040, about 2.1× typically, 39 of them with the output 2,048-2,304 bytes
past the input. `stack_walk.cpp` calls the probe's own function (AVX-512 build)
with the input on 64 successive pages. With the input 16 bytes off a line, slow
pages (above 1.3×) in four processes, output 2,112 bytes past the input:

| Process | Slow input pages | Worst |
|---|---|---|
| 1 | 0 1 7 8 23 24 39 40 58 59 | 2.22× |
| 2 | 19 20 35 36 51 52 | 2.23× |
| 3 | 22 23 38 39 54 55 57 | 2.19× |
| 4 | 20 21 36 37 52 53 | 2.19× |

The runs of 16 pages are F1's period. At 1,024 and 3,072 bytes past the input at
most one page was slow. With the block placed as far as possible from both
buffers modulo 4 KiB (`block_place.cpp`), no offset was slow in all three
processes; single cells reached 1.4-1.7×.

## Learned inputs in `params`

`input-sets/`: one quick pass each of `params` with 4 and with 64 input sets
(not records: shorter cells, no quiet gate). TruncatedNormal(0, 1, -2, 2) CDF,
profiled inputs, ns by number of sets, three processes each: 9.1-9.2 at 1 and 2,
9.4 at 4, 16.4-17.5 at 8, 17.8 at 16, 18.7 at 64. The `params` CSVs here used 4
sets and are superseded.

## Unsteady `pool` and `ownership` cells

`input-sets/retime.csv`: eight cells, six buffer pairs, five timings each, clock
pinned. Columns: kernel, n, how, output gap, pair, round, median ns, fastest ns,
latency and throughput reference.

## F1's period: 64 KiB of physical address

`alias` found no slow library kernel, yet `strategy_profile` with
`LIBSTATS_BENCH_OUT_OFFSET=64` against 2048 (VECTORIZED, 3 runs each,
2026-12-25) still slowed Gaussian LogPDF 4.3× at 8,192 elements, 2.7× at
16,384 and 3.8× at 32,768, and not at 1,024, 4,096 or 20,000. The slow page
spacing repeats every 16 pages within some blocks and is irregular in others,
at unchanged virtual spacing.

`huge_pages.c` tests the explanation that physical address bits 0-15 decide: a
2 MiB huge page is physically contiguous, so the slow spacings must be the
multiples of 16 pages. Z's WSL2 guest, GCC 15.2, `-O3 -march=native`, output 64
bytes past the input, 1,024 elements, spacings 2-99 from input pages 0 and 3:

| Pages | Runs | Slow spacings |
|---|---|---|
| huge | 4 of 4 | 16, 32, 48, 64, 80, 96, from both input pages |
| 4 KiB, scattered | 3 of 3 | 9-14 irregular ones, different in each run and from each input page |

Agner Fog's microarchitecture manual (chapter 24.16) gives a multiple of 1,024
bytes for Zen 4's false dependence and does not mention physical addresses.
AMD's optimization guide (57647 rev 1.01, section 2.12) says linear address
bits 0-11 decide store-to-load forwarding and says nothing of bits 12-15.

`pages/` is the timed run of the mode written for this: `d9de371b`, 08:24-08:55,
five passes, no standby event. The clock pin stood down in passes 1 and 2; their
ratios at 1,024 elements agree with passes 3-5. 18% of all cells differ by more
than 10% between passes, 7% of the controls: a slow cell depends on the physical
pages its process was given, so `report.md` judges steadiness on the controls.
