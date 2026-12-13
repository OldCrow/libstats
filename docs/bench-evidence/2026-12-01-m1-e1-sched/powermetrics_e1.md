# `powermetrics` alongside the E1 sitting: cluster residency per item

`sudo powermetrics --samplers cpu_power -i 5000`, started by the user, 1,068
samples from 23:00:40 to 00:29:45 UTC (the run was 23:00–23:40). The raw log
(2.8 MB) is kept with the run folder on the machine and not committed, as in
the 2026-11-29 sitting. Table from `powermetrics_summary.py.txt`, which
attributes each sample to the item (`run.txt` start–end) holding its timestamp.

**What a sample measures.** The whole machine over 5 s, not the process. An
item's time is mostly the caller's busy gap with the workers asleep (a 1.25 ms
Gamma CDF call every 21 ms at the 20 ms gap; a 40–90 µs cheap-row call every
2 or 20 ms), plus the `vec` cells on one thread, so per-CPU activity during
the parallel pieces themselves is not resolved. The P cluster reads 95–100%
active throughout because the caller spins on a P core between calls. Under
the spinners two cores are the `sh` loops.

| Item | Samples | E residency % | E MHz | P residency % | P MHz | per-CPU active % (0–3 E, 4–7 P) |
|---|---|---|---|---|---|---|
| r1_t8_quiet | 28 | 44.4 | 1679 | 96.7 | 3087 | 32 30 28 27 56 47 42 40 |
| r1_t7_quiet | 27 | 42.9 | 1682 | 97.8 | 3114 | 24 28 27 21 58 50 43 38 |
| r1_t4_quiet | 27 | 27.2 | 1436 | 99.8 | 3124 | 14 11 7 5 55 43 43 43 |
| trace_r1_t8 | 9 | 47.1 | 1748 | 94.2 | 3105 | 35 34 31 31 57 50 45 42 |
| trace_r1_t7 | 9 | 47.4 | 1747 | 94.4 | 3103 | 28 33 31 24 60 51 43 39 |
| r1_t8_spin2 | 27 | 47.6 | 1719 | 98.8 | 2988 | 35 33 32 31 85 85 83 82 |
| r1_t7_spin2 | 27 | 47.3 | 1716 | 100.0 | 2988 | 34 33 31 31 86 86 84 82 |
| r1_t4_spin2 | 27 | 45.4 | 1693 | 100.0 | 2988 | 28 28 19 13 86 86 84 82 |
| r2_t8_quiet | 27 | 43.2 | 1688 | 97.1 | 3117 | 32 30 27 27 55 48 43 41 |
| r2_t7_quiet | 27 | 42.8 | 1684 | 98.9 | 3122 | 24 28 26 21 59 49 40 38 |
| r2_t4_quiet | 28 | 25.5 | 1401 | 96.7 | 3053 | 13 10 7 5 54 43 41 40 |
| trace_r2_t8 | 9 | 47.5 | 1763 | 95.2 | 3105 | 36 35 32 31 58 51 45 42 |
| trace_r2_t7 | 8 | 48.6 | 1808 | 96.0 | 3098 | 28 34 33 24 64 52 46 43 |
| r2_t8_spin2 | 27 | 47.5 | 1724 | 99.2 | 2987 | 35 33 32 31 86 85 84 81 |
| r2_t7_spin2 | 27 | 48.7 | 1800 | 100.0 | 2988 | 35 33 32 31 87 86 84 82 |
| r2_t4_spin2 | 27 | 53.3 | 1757 | 100.0 | 2988 | 29 31 23 18 87 86 85 82 |
| between items (gates, rests) | 93 | 58.4 | 1502 | 20.4 | 2610 | 40 39 35 33 14 7 4 2 |

**Readings.**
- **The P cluster's clock is steady**: 3,053–3,124 MHz through every quiet
  item at 4, 7 and 8 threads, 2,987–2,988 under the two spinners (about 4%
  lower with all four P cores held busy). The rise in the median worker piece
  rate with thread count (README, section 1) is not the P cores clocking down.
- **The E cores carry work only above four threads**: 5–14% active per E core
  during the 4-thread quiet items against 21–36% during the 7- and 8-thread
  items and traces, with the E cluster's active frequency 1,680–1,810 MHz
  (its ceiling is 2,064). At 4 threads the workers sit on the P cores; the
  pool's fifth to eighth workers run on the E cluster.
- The 7-thread items load the E cores about as much as the 8-thread ones
  (21–34% against 27–36% per core): the seventh thread is not simply "one E
  core fewer".
- Between items (the gate's `top` sampling, the daemons that are not
  suspended) the E cluster is 58% active and the P cluster 20%: the ambient
  load this machine's gate measures runs mostly on the E cores.
