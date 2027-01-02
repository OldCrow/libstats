# The visit before the freeze, K (Kaby Lake, AVX2), 2027-01-02

**PASS: all six checks, at `b2b98774`, 09:12 to 09:37.** A first run at `7bd6c334`, 00:24 to 00:53,
failed on one linker warning; its cause was fixed in #415 between the two.

```bash
python scripts/freeze_visit.py --machine K --out /Users/wolfman/Development/runs/libstats/visit-K --jobs 6
```

MacBook Pro 2017, i7-7820HQ (4 cores, 8 threads), macOS 13.7.8 (22H730), AppleClang 15.0.0
(clang-1500.1.0.2.5), ld dyld-1022.1, CMake 4.5.2, Python 3.15.3. Compared with `02acb4ab`.

| Check | Result |
|---|---|
| `results` | pass: 123 tests, 0 warnings; 2,050 fixed rows, 1,149 off-grid rows and 1,686 batch hashes changed, all listed |
| `score` | pass: every row scored. Fixed: 423 values clearly better, 18 clearly worse. Off-grid: 345 and 5 |
| `layout` | pass: the options as expected, none ignored |
| `gap`, `auto`, `capture` | pass: each tool built and finished; smokes, so their numbers are no record |

| File | Holds |
|---|---|
| `report.md`, `run.txt` | the table of checks, and when each ran |
| `bits.txt` | which methods moved, and by how many rows |
| `ctest.txt` | the test suite |
| `score-fixed.txt`, `score-offgrid.txt` | the changed rows against mpmath |
| `capture.txt` | the capture smoke's settings and clock |
| `earlier-1/` | the first run, with its logs in `failed/` |

## The first run's failure

`results` counted one warning in the build log (`earlier-1/failed/new.build.log.txt`, line 238). Its tests,
its changed results and the five other checks passed.

```text
[237/342] Linking CXX executable tests/test_header_facts
ld: warning: ignoring duplicate libraries: '/usr/local/lib/libgtest.a'
```

**Cause.** `tests/CMakeLists.txt` links this test by hand and named `GTest::gtest` before
`GTest::gtest_main`, which depends on it, so the link line held `libgtest.a` twice. The line came with
`c636d688` (2026-12-31). No library code or result was concerned.

**Recommended:** swap the two names, then repeat K. **Decided** [user, 2027-01-02]: so. #415 makes the swap;
the second run built the new side again from nothing, without a warning.

**Why CI missed it.** Both macOS legs printed the same warning and passed: only the Linux Strict job gates
on warnings, and `-Werror` does not reach the linker. **Decided** [user, 2027-01-02]: the macOS legs fail on a
linker warning (#416). Without #415's fix both failed on this line; with it both pass.

## Looked at, none a failure

- **The two runs agree.** The batch hashes are the same file, and `bits.txt` gives the same sweep hashes.
- **1,686 batch hashes moved, but `bits.txt` also says "1689 differ".** A comparison line by line gives
  1,686. The other number counts lines of `diff` output, which can mark a few equal lines.
- **Five `truncated_normal` entries of the list did not move here**, a note by the runbook: the list has
  them for clang-cl.
- **Configure warns** that macOS 13 and AppleClang 15 are below the supported floors, as expected on K.

## Differences from the runbook

- The output went to `/Users/wolfman/Development/runs/libstats/visit-K`, not `~/libstats-visit`: the user's rules
  keep builds out of the home folder.
- `--jobs 6`, not the default 8: K has run out of memory on larger builds.
