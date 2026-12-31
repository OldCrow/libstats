# Step 4.4 check, Z (AVX-512)

Old ce9a9429, new 21ab2c36; 5 passes, 2026-12-31 11:49 to 2026-12-31 12:18. Blocks and the short first block are decided on K and I.

## Slow cells

Slow: over 1.5 times the median. First a bare loop without a break, in blocks of about 1 ms; a spell is a run of slow blocks.

| Pass | blocks | spells | slow, ms | longest, ms |
|---|---|---|---|---|
| 1 | 30967 | 1037 | 4292 | 22 |
| 2 | 26598 | 1071 | 5555 | 27 |
| 3 | 31489 | 1046 | 4462 | 22 |
| 4 | 32710 | 702 | 2347 | 12 |
| 5 | 31400 | 1049 | 4606 | 24 |

| Cell | buffers | cells | slow | slow throughout |
|---|---|---|---|---|
| 120 ms | fixed | 558 | 0 | 0 |
| 120 ms | fresh | 618 | 11 | 0 |
| 250 ms | fixed | 391 | 0 | 0 |
| 250 ms | fresh | 400 | 1 | 0 |
| 400 ms | fixed | 270 | 0 | 0 |
| 400 ms | fresh | 263 | 4 | 0 |

**The longest spell is 27 ms.** None filled a 0.25 s cell. A cell *slow throughout* is one the retake rule misses.

## Is the run steady?

| Mode | cells | passes | passes differ by over 10% |
|---|---|---|---|

- `slowcells-new_4`: clock pin (start): stood down, 18% of held level samples off the level (1.05911 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `slowcells-new_4`: clock pin (end): stood down, 18% of held level samples off the level (1.05911 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
