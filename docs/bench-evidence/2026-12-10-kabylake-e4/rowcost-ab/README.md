# K, E4 follow-up, 2026-12-11: A/B of LogNormal PDF's AVX2 row cost

K's E4 (`../README.md`) stopped on LogNormal PDF at 4,096 and 10,000 after
a gap. Its inference: `kAvx2Cost` holds 7.19 ns for the row, K measures
5.86 ns back to back, and the difference wakes one helper at 4,096 for
24 µs of work. This run tests it.

- **A**: the library E4 measured (`d90f8e6`, cost 7.19; helpers 1, 1, 2, 4
  at 4,096, 6,000, 10,000, 15,000).
- **B**: a scratch worktree at `d90f8e6` with that one constant at 5.86
  (helpers 0, 1, 2, 3). Not committed anywhere; the diff is in
  `environment.txt`.

One bench source and one set of flags against each library, 0 warnings.
`batch_gap_bench --dist LogNormal --sizes 4096,6000,10000,15000`, busy gaps
0, 2 and 20 ms and sleeping gaps 2 and 20 ms, four passes of each library,
ordered A B B A then B A A B (`k_e4_ab.sh.txt`). 15:56–16:13 local, display
off from 15:49 (`display.txt`), 180 s delay, every gate 1.27–1.98 against
2.0, 16 processes exit 0 (`run.txt`). 6,000 is not an E4 size; it is here
because it has one helper under both costs.

## Result: the cost accounts for the 4,096 stops and for nothing else

PARALLEL ÷ VECTORIZED, the four passes:

| Size, gap | A (7.19) | B (5.86) |
|---|---|---|
| 4,096, back to back | 0.86 0.79 0.89 0.94 | 1.02 1.00 1.00 1.00 |
| 4,096, busy 2 ms | 1.41 1.44 1.39 1.41 | 1.00 1.02 1.01 1.00 |
| 4,096, busy 20 ms | 1.68 1.50 1.48 1.57 | 1.09 1.00 0.99 1.00 |
| 4,096, sleep 2 ms | 1.29 1.03 1.27 1.46 | 1.00 1.01 1.01 1.01 |
| 4,096, sleep 20 ms | 1.18 1.13 1.25 1.25 | 1.00 1.02 1.01 1.01 |
| 6,000, back to back | 0.67 0.72 0.63 0.68 | 0.68 0.66 0.76 0.67 |
| 6,000, busy 2 ms | 1.24 1.24 1.12 1.30 | 1.29 1.23 1.12 1.25 |
| 6,000, busy 20 ms | 1.20 1.25 1.07 1.37 | 1.15 1.26 1.18 1.28 |
| 6,000, sleep 2 ms | 0.87 0.87 1.02 0.95 | 0.87 0.88 0.93 0.95 |
| 6,000, sleep 20 ms | 0.75 0.83 0.90 1.07 | 0.93 0.90 0.95 0.79 |
| 10,000, back to back | 0.53 0.52 0.56 0.56 | 0.57 0.53 0.53 0.55 |
| 10,000, busy 2 ms | 1.12 1.13 0.98 1.15 | 1.19 1.13 0.98 1.21 |
| 10,000, busy 20 ms | 1.23 1.15 0.98 1.37 | 1.09 1.06 0.99 1.23 |
| 10,000, sleep 2 ms | 0.75 0.59 0.80 0.80 | 0.65 0.62 0.80 1.07 |
| 10,000, sleep 20 ms | 0.69 1.08 0.73 0.71 | 0.65 0.63 0.72 0.80 |
| 15,000, busy 2 ms | 0.87 0.86 0.91 0.98 | 0.96 0.90 0.82 0.97 |
| 15,000, busy 20 ms | 0.95 0.84 0.87 0.99 | 0.69 0.87 0.83 1.00 |

- **4,096.** With the measured cost no helper is woken and PARALLEL reads
  1.00–1.02 of VECTORIZED in every state (one pass 1.09). A reproduces
  E4's stops in the busy cells and is above 1.00 in every sleeping pass.
  The price: back to back, the one helper was worth 6–21% and is given up.
- **6,000, one helper under both costs.** After a busy gap PARALLEL is
  1.07–1.37 of VECTORIZED, above 1.10 in every pass at 2 ms in both
  libraries. This is the cell K's E2 stage 2 named as the 25 µs floor's
  worst (`../../2026-12-06-kabylake-e2-stage2/`). After a sleep it is at
  or below 1.07. E4's sizes skip it.
- **10,000, two helpers under both costs.** Unchanged by the cost: 0.98–1.21
  after a busy 2 ms gap and 0.98–1.37 after 20 ms. It is above 1.10 in three
  passes of four at 2 ms, not in every pass, so over four passes it does
  not meet E4's two-round condition as written; E4's two rounds read 1.15
  and 1.20.
- **15,000 and every sleeping cell from 6,000** are below or near 1.00 in
  both.

So of E4's four stops on K, the three at 4,096 go with the row cost at its
measured value. The 10,000 cell stays as it is, and 6,000 shows the same
one-helper cost E2 found: after a busy gap, one or two helpers on a cheap
row cost more than they return, whatever the cost table says.

Not tested: other rows' provisional costs; the 6,000 and 10,000 cells
under a different floor.

## Files

`A<pass>_gap_busy.csv`, `A<pass>_gap_sleep.csv` and the same for B (16
files), `run.txt`, `environment.txt` (head, diff, hashes, `pmset -g`),
`display.txt`, `k_e4_ab.sh.txt`.
