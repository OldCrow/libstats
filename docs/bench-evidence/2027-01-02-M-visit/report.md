# M: checks before the freeze

**PASS** at `cbd3cbc7`, 2027-01-02 10:33.

- cpu: Apple M1
- platform: macOS-27.3.1-arm64-arm-64bit-Mach-O
- compiler: AppleClang 21.0.0.21000503
- earlier attempts: 0

| Check | Result | What it found | Minutes |
|---|---|---|---|
| results | pass | 121 tests, 0 warnings; 2038 + 1148 + 1678 changes, all listed | 4.3 |
| score | pass | fixed: 2038 rows, 0 skipped, 420 values clearly better, 18 clearly worse; offgrid: 1148 rows, 0 skipped, 340 values clearly better, 5 clearly worse | 0.6 |
| layout | pass | options as expected, warning that one is ignored: no | 0.0 |
| gap | pass | RESULT: complete (smoke: no record) | 1.7 |
| auto | pass | RESULT: complete (smoke: no record) | 3.0 |
| capture | pass | timing method spaced-v3; 4 pin lines in capture.txt | 2.1 |
