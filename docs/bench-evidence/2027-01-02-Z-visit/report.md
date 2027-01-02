# Z: checks before the freeze

**PASS** at `7bd6c334`, 2027-01-02 00:18.

- cpu: AMD64 Family 25 Model 124 Stepping 0, AuthenticAMD
- platform: Windows-11-10.0.26300-SP0
- compiler: Clang 23.1.7 with MSVC-like command-line
- earlier attempts: 0

| Check | Result | What it found | Minutes |
|---|---|---|---|
| results | pass | 128 tests, 0 warnings; 2040 + 1149 + 1690 changes, all listed | 12.5 |
| score | pass | fixed: 2040 rows, 0 skipped, 426 values clearly better, 17 clearly worse; offgrid: 1149 rows, 0 skipped, 345 values clearly better, 5 clearly worse | 0.8 |
| layout | pass | options as expected, warning that one is ignored: no | 0.0 |
| gap | pass | RESULT: complete (smoke: no record) | 2.6 |
| auto | pass | RESULT: complete (smoke: no record) | 3.3 |
| capture | pass | timing method spaced-v3; 4 pin lines in capture.txt | 2.5 |
