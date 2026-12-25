# Placement probes, machine K, 2026-12-25 16:28

Commit `feb6675b`, tier AVX2, 5 passes, gate load 2.0, macOS-13.7.8-x86_64-i386-64bit-Mach-O.

## P1: output a little past the input, modulo 4 KiB (F1, F9)

| case | input alignment | walk | ns away from an alias | misalignment alone, worst ÷ best | slow offsets (bytes) | worst |
|---|---|---|---|---|---|---|
| Gaussian | shift0 | library | 0.417 | 1.39× | none |  |
| Gaussian | shift16 | library | 0.574 | 1.38× | 16, 48, 80 | 1.34× |
| Laplace | shift0 | library | 1.212 | 1.14× | none |  |
| Laplace | shift16 | library | 1.333 | 1.14× | none |  |
| Uniform | shift0 | library | 1.385 | 1.27× | none |  |
| Uniform | shift16 | library | 1.385 | 1.00× | 24 | 1.70× |
| loop-avx | shift0 | backward | 0.078 | 1.55× | 4080 | 1.55× |
| loop-avx | shift0 | buffered | 0.167 | 1.26× | none |  |
| loop-avx | shift0 | forward | 0.077 | 1.56× | 8, 16, 24, 48, 80 | 1.61× |
| loop-avx | shift16 | backward | 0.121 | 1.54× | 4000, 4032, 4064, 4080 | 1.83× |
| loop-avx | shift16 | buffered | 0.206 | 2.11× | none |  |
| loop-avx | shift16 | forward | 0.120 | 1.56× | 8, 24, 32, 48, 64, 80, 128, 192, 256, 384 | 1.89× |
| loop-avx2 | shift0 | backward | 0.078 | 1.55× | 4080 | 1.49× |
| loop-avx2 | shift0 | buffered | 0.167 | 1.26× | none |  |
| loop-avx2 | shift0 | forward | 0.077 | 1.57× | 8, 16, 24, 48, 80, 192, 256, 384 | 1.54× |
| loop-avx2 | shift16 | backward | 0.121 | 1.54× | 4000, 4032, 4064, 4080 | 1.89× |
| loop-avx2 | shift16 | buffered | 0.207 | 2.13× | none |  |
| loop-avx2 | shift16 | forward | 0.120 | 1.56× | 8, 24, 32, 48, 64, 80, 128, 192, 256, 384, 512 | 1.89× |
| loop-base | shift0 | backward | 0.152 | 1.27× | 4000, 4032, 4064 | 1.35× |
| loop-base | shift0 | buffered | 0.236 | 1.26× | none |  |
| loop-base | shift0 | forward | 0.153 | 1.27× | 16, 24, 32, 48, 64, 80, 96, 128, 192, 256 | 1.44× |
| loop-base | shift16 | backward | 0.152 | 1.27× | 8, 4000, 4032, 4064 | 4.85× |
| loop-base | shift16 | buffered | 0.275 | 1.67× | none |  |
| loop-base | shift16 | forward | 0.153 | 1.26× | 16, 24, 32, 48, 64, 80, 96, 128, 192, 256 | 1.44× |

**F1 holds here**: worst library kernel 1.70×, worst forward loop 1.89×, backward 4.85×, through a stack block 1.00×. 1.00× means no slow offset.
**F9 matters for the library's kernels here**: an input and output both 16 bytes off a cache line cost them at most 1.38×; the worst of all is loop-avx2 forward at 1.56×.

## P1 at the worst page spacing, by batch size (F1)

| case | input alignment | n | walk | ns half a page away | slow offsets (bytes) | worst |
|---|---|---|---|---|---|---|
| Gaussian | shift0 | 1024 | library | 0.418 | none |  |
| Gaussian | shift0 | 16384 | library | 0.566 | 32 | 1.28× |
| Gaussian | shift0 | 32768 | library | 0.792 | 16, 32 | 1.20× |
| Gaussian | shift16 | 1024 | library | 0.576 | 16 | 1.17× |
| Gaussian | shift16 | 16384 | library | 0.727 | none |  |
| Gaussian | shift16 | 32768 | library | 0.904 | 16, 32 | 1.21× |
| Laplace | shift0 | 1024 | library | 1.211 | none |  |
| Laplace | shift0 | 16384 | library | 1.373 | none |  |
| Laplace | shift0 | 32768 | library | 1.537 | none |  |
| Laplace | shift16 | 1024 | library | 1.337 | none |  |
| Laplace | shift16 | 16384 | library | 1.477 | none |  |
| Laplace | shift16 | 32768 | library | 1.602 | none |  |
| Uniform | shift0 | 1024 | library | 1.390 | none |  |
| Uniform | shift0 | 16384 | library | 1.349 | 32 | 1.17× |
| Uniform | shift0 | 32768 | library | 1.357 | 16, 32 | 1.32× |
| Uniform | shift16 | 1024 | library | 1.389 | none |  |
| Uniform | shift16 | 16384 | library | 1.353 | 32 | 1.16× |
| Uniform | shift16 | 32768 | library | 1.359 | 16, 32 | 1.38× |
| loop-avx2 | shift0 | 1024 | backward | 0.079 | 4032 | 1.17× |
| loop-avx2 | shift0 | 1024 | buffered | 0.171 | none |  |
| loop-avx2 | shift0 | 1024 | forward | 0.078 | 16, 96 | 2.13× |
| loop-avx2 | shift0 | 16384 | backward | 0.177 | 4032 | 1.42× |
| loop-avx2 | shift0 | 16384 | buffered | 0.243 | none |  |
| loop-avx2 | shift0 | 16384 | forward | 0.174 | 64, 96, 128 | 1.23× |
| loop-avx2 | shift0 | 32768 | backward | 0.343 | none |  |
| loop-avx2 | shift0 | 32768 | buffered | 0.385 | none |  |
| loop-avx2 | shift0 | 32768 | forward | 0.331 | none |  |
| loop-avx2 | shift16 | 1024 | backward | 0.122 | 4032 | 1.38× |
| loop-avx2 | shift16 | 1024 | buffered | 0.209 | none |  |
| loop-avx2 | shift16 | 1024 | forward | 0.121 | 128, 256 | 1.27× |
| loop-avx2 | shift16 | 16384 | backward | 0.395 | 4032 | 1.38× |
| loop-avx2 | shift16 | 16384 | buffered | 0.310 | none |  |
| loop-avx2 | shift16 | 16384 | forward | 0.208 | 64, 96, 128 | 1.35× |
| loop-avx2 | shift16 | 32768 | backward | 0.521 | none |  |
| loop-avx2 | shift16 | 32768 | buffered | 0.422 | none |  |
| loop-avx2 | shift16 | 32768 | forward | 0.334 | none |  |

**F1 holds for the library's kernels at the worst of 32 page spacings**: 1.38× (Uniform CDF, n 32768, shift16, 16 bytes past); bare loops: forward 2.13×, backward 1.42×, through a stack block 1.00× (the block against the output only: its page against the input's is not varied). An ordinary buffer pair meets that spacing by chance.

## Is the run steady?

| mode | cells | passes | passes differ by over 10% |
|---|---|---|---|
| alias (without buffered) | 684 | 5 | 113 (17%) |
| pages (controls) | 324 | 8 | 94 (29%) |
