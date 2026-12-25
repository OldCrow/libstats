# Placement probes, machine Z, 2026-12-25 08:24

Commit `d9de371b`, tier AVX-512, 5 passes, gate cpu 8.0, Windows-11-10.0.26300-SP0.

## P1 at the worst page spacing, by batch size (F1)

| case | input alignment | n | walk | ns half a page away | slow offsets (bytes) | worst |
|---|---|---|---|---|---|---|
| Gaussian | shift0 | 1024 | library | 0.272 | 16, 64, 96, 128, 256 | 3.54× |
| Gaussian | shift0 | 16384 | library | 0.290 | 64, 96, 128, 256 | 2.90× |
| Gaussian | shift0 | 32768 | library | 0.287 | 64, 96, 128, 256 | 2.44× |
| Gaussian | shift16 | 1024 | library | 0.366 | 64, 96, 128, 256 | 3.05× |
| Gaussian | shift16 | 16384 | library | 0.397 | 64, 96, 128, 256 | 2.31× |
| Gaussian | shift16 | 32768 | library | 0.396 | 64, 96, 128, 256 | 2.12× |
| Laplace | shift0 | 1024 | library | 0.328 | 16, 64, 96, 128, 256 | 3.75× |
| Laplace | shift0 | 16384 | library | 0.380 | 64, 96, 128, 256 | 2.89× |
| Laplace | shift0 | 32768 | library | 0.377 | 64, 96, 128, 256 | 2.33× |
| Laplace | shift16 | 1024 | library | 0.438 | 64, 96, 128, 256 | 3.24× |
| Laplace | shift16 | 16384 | library | 0.504 | 64, 96, 128, 256 | 2.36× |
| Laplace | shift16 | 32768 | library | 0.502 | 64, 96, 128, 256 | 2.08× |
| Uniform | shift0 | 1024 | library | 0.353 | 16, 64, 96, 128, 256 | 4.11× |
| Uniform | shift0 | 16384 | library | 0.351 | 64, 96, 128, 256 | 3.71× |
| Uniform | shift0 | 32768 | library | 0.351 | 64, 96, 128, 256 | 2.79× |
| Uniform | shift16 | 1024 | library | 0.383 | 64, 96, 128, 256 | 4.22× |
| Uniform | shift16 | 16384 | library | 0.384 | 64, 96, 128, 256 | 3.78× |
| Uniform | shift16 | 32768 | library | 0.383 | 64, 96, 128, 256 | 3.17× |
| loop-avx512 | shift0 | 1024 | backward | 0.053 | 0, 16, 32, 4032 | 13.93× |
| loop-avx512 | shift0 | 1024 | buffered | 0.117 | none |  |
| loop-avx512 | shift0 | 1024 | forward | 0.053 | 16, 64, 96, 128, 256, 1024 | 4.55× |
| loop-avx512 | shift0 | 16384 | backward | 0.109 | 4032 | 5.70× |
| loop-avx512 | shift0 | 16384 | buffered | 0.120 | none |  |
| loop-avx512 | shift0 | 16384 | forward | 0.109 | 64, 96, 128, 256 | 2.10× |
| loop-avx512 | shift0 | 32768 | backward | 0.108 | 4032 | 5.49× |
| loop-avx512 | shift0 | 32768 | buffered | 0.120 | none |  |
| loop-avx512 | shift0 | 32768 | forward | 0.108 | 64, 96, 128, 256 | 1.99× |
| loop-avx512 | shift16 | 1024 | backward | 0.094 | 4032 | 8.92× |
| loop-avx512 | shift16 | 1024 | buffered | 0.134 | none |  |
| loop-avx512 | shift16 | 1024 | forward | 0.073 | 64, 96, 128, 256, 1024 | 4.04× |
| loop-avx512 | shift16 | 16384 | backward | 0.116 | 4032 | 5.72× |
| loop-avx512 | shift16 | 16384 | buffered | 0.146 | none |  |
| loop-avx512 | shift16 | 16384 | forward | 0.117 | 64, 96, 128, 256 | 2.42× |
| loop-avx512 | shift16 | 32768 | backward | 0.116 | 4032 | 4.77× |
| loop-avx512 | shift16 | 32768 | buffered | 0.148 | none |  |
| loop-avx512 | shift16 | 32768 | forward | 0.117 | 64, 96, 128, 256 | 2.14× |

**F1 holds for the library's kernels at the worst of 32 page spacings**: 4.22× (Uniform CDF, n 1024, shift16, 64 bytes past); bare loops: forward 4.55×, backward 13.93×, through a stack block 1.00× (the block against the output only: its page against the input's is not varied). An ordinary buffer pair meets that spacing by chance.

## Is the run steady?

| mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| pages (controls) | 324 | 5 | 23 (7%) |

- `pages_1`: clock pin (start): stood down, 10% of held level samples off the level (1.04980 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `pages_1`: clock pin (end): stood down, 10% of held level samples off the level (1.04980 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `pages_1`: clock pin (end): off; 648 single-threaded cells, 0 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `pages_2`: clock pin (start): stood down, 22% of held level samples off the level (1.04980 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `pages_2`: clock pin (end): stood down, 22% of held level samples off the level (1.04980 ns/step, tol 1.5%; limit 10%): the spinners do not hold this clock
- `pages_2`: clock pin (end): off; 648 single-threaded cells, 3 retakes, 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns)
- `pages_3`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 648 pinned cells, 135 retakes, 1 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 131 waits for the level, 317.5 s in all, 0 timed out (60 s)
- `pages_4`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 648 pinned cells, 163 retakes, 5 off the level after 3 tries; throughput level 0.26855 ns/step; 0 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 159 waits for the level, 390.5 s in all, 0 timed out (60 s)
- `pages_5`: clock pin (end): 5 spinners, level 1.04980 ns/step (tol 1.5%), 648 pinned cells, 198 retakes, 13 off the level after 3 tries; throughput level 0.26855 ns/step; 1 irregular after 3 tries (median/min > 1.10 and median - min > 200 ns); 196 waits for the level, 531.5 s in all, 0 timed out (60 s)
