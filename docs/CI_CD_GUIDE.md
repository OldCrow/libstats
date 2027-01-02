# libstats CI/CD Guide

This guide explains the libstats CI/CD setup, how to reproduce failures locally, and how to debug common workflow issues.

The guide is written for contributors and users of the v2.x series. It omits project-owner-specific setup, except where it describes the release process's real-hardware validation to explain CI limits.

## CI purpose

CI answers these questions:

- Does the code build on supported compilers?
- Do correctness tests pass across supported operating systems?
- Do headers and packaging paths work for consumers?
- Do formatting, static analysis, and coverage checks catch regressions?

CI does not replace release validation on real SIMD hardware. GitHub-hosted runners cannot reliably provide AVX2+FMA, NEON, and AVX-512 runtime coverage, so release validation supplements CI with real machines.

## Supported CI baseline

The v3.0.0 build matrix (`ci.yml`) has six Release legs and no Debug legs.
Two of them build at the supported floors ([BUILD_SYSTEM_GUIDE.md](BUILD_SYSTEM_GUIDE.md#baseline)):

| Platform | Compiler | Build | Purpose |
|---|---|---|---|
| Ubuntu 24.04 | GCC 14 | Release | Current stable GCC; the install-contract leg |
| Ubuntu 24.04 | Clang 17 | Release | Clang floor |
| macOS latest | AppleClang (image default) | Release | Newest macOS and Xcode |
| macOS 15 | AppleClang 16 (Xcode 16.0) | Release | AppleClang supported floor |
| Windows 2022 | MSVC 19.44 (VS 2022 17.14) | Release | MSVC supported floor; cl.exe diagnostics |
| Windows latest | clang-cl (VS-bundled) | Release | The performance build's toolchain, VS 2026's STL |

Each floor leg fails if it did not get the compiler it is named for.

GCC 13 is the supported and enforced minimum. It is not in the main matrix; three
places build with it: the `coverage` job in `ci.yml`, the `avx512-compilation.yml` matrix, and `avx512-testing.yml`. Do
not reintroduce matrix entries below the baseline unless a maintenance
branch explicitly needs them.

## Workflows

### Main CI workflow (`ci.yml`)

Runs on pull requests to `main` and to `dev/**` branches, and on pushes to
`main`, `release/*` and `v*` (doc-only changes are skipped via
`paths-ignore: ['**.md', 'docs/**', 'LICENSE']` — note that on
pull_request events the filter applies to the PR's full changed-file set),
plus a weekly scheduled canary that catches runner-image/toolchain drift.
Pushes to a branch with no pull request do not trigger it; run it there by
manual dispatch (`gh workflow run ci.yml --ref <branch>`). The pre-commit job
also compiles every script under Python 3.11, the scripts' floor, and runs
their self-tests. The AVX-512
workflows have no manual dispatch.

Beyond the build matrix and correctness suite it runs: pre-commit (the
`.pre-commit-config.yaml` hooks on all files, enforced), Strict warnings (Linux, `-Werror`), Sanitizers (ASan/UBSan), a Ninja
generator configure, an export-stability-across-reconfigure job (the #90
class), and coverage (GCC 13). The gcc-14 matrix leg also installs to a
prefix, builds and runs `consumer_example` against it, and smoke-tests
pkg-config; these are steps in that leg, not a separate job. Two legs were
added in v2.5.0:

- **`fma-contraction`** (Linux, clang-17, `-mfma -ffp-contract=on`, Release,
  correctness suite only). It gives the build an FMA target and a parent
  project's request to contract, which libstats' own `-ffp-contract=off`
  must override (`docs/BUILD_SYSTEM_GUIDE.md`, "Floating-point
  contraction"). Without that override
  `test_audit_regressions` (`UnspelledMultiplyAddIsNotFused`) fails. The leg
  was added in ac72e9a, after a contracted product counted Gamma's
  rate-product correction twice on the macOS runner (08d48aa). The other x86 legs build the generic sources without
  FMA and cannot see it.
- **`thread-sanitizer`** (Linux, clang-17, `-fsanitize=thread`,
  RelWithDebInfo, correctness suite). Any report fails the job
  (`halt_on_error`). `LIBSTATS_STRESS_SCALE=0.1` runs the stress test at a
  tenth of its rounds. `tests/tsan.supp` suppresses one report: libstdc++'s
  `std::cyl_bessel_i` writes glibc's `signgam` through `::lgamma` (#267),
  which libstats never reads.

`test_concurrency_stress` runtime on the macOS runner (`macos-latest`: the
macos-15 image when measured, macOS 26 since) varies 97–372 s on
unchanged code (six runs, 00d1597–d7e9dbd), against 68–102 s on Linux and Windows. The cause is shared ARM VMs and
  the spin-then-yield barriers, not a regression. The headroom is ctest's
1,500 s default timeout and the stress test's 120 s per-race watchdog. If
macOS nears half the limit, lower `LIBSTATS_STRESS_SCALE` for that job.

The `coverage` job runs the stress test at `LIBSTATS_STRESS_SCALE=0.1`, as
the TSan leg does.
Under Debug and gcov, serially, it took 361–688 s at full scale on unchanged
code and was most of the job; on the slower hosted runners (three runs on
2026-11-16/17, every other heavy test 2–2.7× slower too) it was cut after
about 855 s by the job's 20-minute limit. The scale cuts rounds, not code
paths, so line coverage does not depend on it. The test has fixed costs: in
a Release build 0.1 ran it 3.3× faster and 0.25 only 2.4×.

Correctness tests should exclude timing-sensitive labels:

```bash
ctest --test-dir build --output-on-failure -LE "timing|benchmark"
```

### corvus in CI

Every build leg resolves corvus through `cmake/FindOrFetchCorvus.cmake`. On
the hosted runners no corvus package exists, so the FetchContent path runs —
the path pylibstats wheels use. The one exception is the install-contract leg
(Linux, gcc-14, Release): it builds and installs Highway 1.4.0 and corvus
v1.3.0 into `$GITHUB_WORKSPACE/_install` first, because libstats' `install`
target is supported only with a system corvus (`docs/BUILD_SYSTEM_GUIDE.md`,
"Dependencies"); `consumer_example` and the pkg-config smoke test then run
against that prefix. The `reconfigure-export` guard (#90) installs the same
prefix, since the export exists only with a system corvus and `corvus::corvus`
is itself an imported target of the class that guard watches; it now pins
`corvus::corvus` in the export alongside `Threads::Threads`.
`corvus-pin-currency` (monthly cron / manual dispatch)
checks that the find_package floor equals the FetchContent tag and that
the pin has not fallen behind corvus's newest release.

### AVX-512 compilation workflow

The AVX-512 workflow checks that AVX-512 sources compile with toolchains that support AVX-512 flags. GitHub-hosted runners do not guarantee AVX-512 hardware, so this workflow is a compile-time validation, not a runtime performance validation.

It triggers on pushes to `main` and `release/*`, PRs to `main` (doc-only
changes excluded via paths-ignore), and a weekly scheduled canary. A
separate runtime workflow (`avx512-testing.yml`) builds AND runs the suite
on the same pushes as `ci.yml` and the weekly canary, and on a pull
request only when it carries the `avx512-test` label; it runs on
`ubuntu-24.04` and, when the runner has no `avx512f`, skips the build and
tests with a notice. `docs.yml` builds the Doxygen documentation (its build job uploads the Pages
artifact) and, on pushes to `main`, deploys it to GitHub Pages;
`lint-workflows.yml` lints the workflows themselves (actionlint/zizmor).

## Local reproduction

### Configure and build

```bash
cmake -B build
cmake --build build --parallel
```

### Correctness suite

```bash
ctest --test-dir build --output-on-failure -LE "timing|benchmark"
```

### Timing-sensitive tests

Timing tests should run serially on a quiet machine:

```bash
ctest --test-dir build --output-on-failure -j1 -L timing
```

### Strict warnings

v2.x uses one compiler-agnostic strict build type:

```bash
cmake -B build-strict -DCMAKE_BUILD_TYPE=Strict
cmake --build build-strict --parallel
```

`-Werror` does not reach the linker, and this job runs on Linux. The two macOS build legs therefore
fail on any `ld: warning:` line in their build log.

### Pre-commit hooks

`.pre-commit-config.yaml` runs clang-format (`.clang-format`; it owns include
order), gersemi (`.gersemirc`), whitespace and LF line-ending fixers
(text is LF, `.gitattributes`), shellcheck, detect-secrets, and two project
checks that both fail a commit: `scripts/check_pragma_once.py` and
`scripts/check_no_debug.py` (leftover debug markers, and `std::cout` in
library code outside a DEBUG-gated block). The `precommit` CI job runs the
same config on all files and is the gate.

```bash
python -m pip install pre-commit==4.7.0
python -m pre_commit install          # run the hooks on every commit
python -m pre_commit run --all-files  # what the `precommit` CI job runs
```

## macOS notes

macOS builds use system AppleClang and Apple libc++. Alternate LLVM toolchain setup is not part of the v2.x build path.

Homebrew may still be used to locate developer tools such as GoogleTest. This is dependency discovery only; it is unrelated to compiler or standard-library selection.

GTest discovery order:

1. `find_package(GTest)`
2. Homebrew GTest probe on macOS
3. FetchContent fallback

If GTest discovery fails:

```bash
cmake -B build -DLIBSTATS_VERBOSE_BUILD=ON
```

Then inspect the GTest discovery messages.

## Windows notes

CI's Windows legs use cl.exe (Visual Studio generator), the correctness
build. clang-cl (Ninja) is the local performance build, used for every
timing and threshold capture; both take the same `/arch:` flag
(`docs/BUILD_SYSTEM_GUIDE.md`, "SIMD detection"). A Windows timing run
outside CI needs every measured process opted out of power throttling
(`docs/VALIDATION_HISTORY.md`, "Zen 4 timing: power throttling").

Toolchain activation, one-time setup, and the Smart App Control and Defender
notes are in the fleet's
[Windows Toolchain](https://github.com/OldCrow/standards/blob/main/WINDOWS-TOOLCHAIN.md).
After activating the toolchain, run the correctness suite with the
configuration named:

```powershell
ctest --test-dir build -C Release -LE "timing|benchmark" --output-on-failure
```

Tools link `libstats_static`. The Visual Studio generator writes Release test executables to
`build\tests\Release\` (per-config output directories,
`tests/CMakeLists.txt`); single-config Ninja writes them to `build\tests\`.
Windows dynamic tests require `stats.dll` beside the test executable. The CMake test helper copies the DLL after building dynamic test targets.

After any clean rebuild, or if a dynamic test crashes, verify that
`test_dynamic_linking.exe` and `test_distribution_api_dynamic.exe`
are not stale Debug builds linked against the Release DLL:

```powershell
dumpbin /imports build\tests\Release\test_dynamic_linking.exe | Select-String vcruntime
dumpbin /imports build\tests\Release\test_distribution_api_dynamic.exe | Select-String vcruntime
```

Expected Release result:

- `VCRUNTIME140.dll`

Bad stale Debug result:

- `VCRUNTIME140D.dll`

Fix:

```powershell
Remove-Item build\tests\Release\test_dynamic_linking.exe, build\tests\Release\test_distribution_api_dynamic.exe -Force
cmake --build build --config Release --target test_dynamic_linking test_distribution_api_dynamic
```

## GitHub CLI debugging

```bash
gh run list --limit 10
gh run view <run-id>
gh run watch <run-id>
gh run download <run-id>
```

For pull request checks:

```bash
gh pr checks <number>
```

## Common failures

### Compiler below baseline

Symptoms:

- `<concepts>` or `<ranges>` failures
- missing C++20 language features
- unexpected `Strict` build failures

Fix: use AppleClang 16+, GCC 13+, Clang 17+, or MSVC 19.44+ (the supported floors; AppleClang 15 and MSVC 19.38 configure with a warning).

### SIMD compile flag failure

Symptoms:

- AVX2 or AVX-512 source fails to compile
- errors mention unsupported target attributes or missing intrinsics

Check:

```bash
cmake -B build -DLIBSTATS_VERBOSE_BUILD=ON
```

Then inspect the SIMD detection summary.

### Timing failure under load

Correctness tests should not depend on wall-clock speed. Timing tests are labelled `timing` or `benchmark`; run them serially on a quiet machine (see "Timing-sensitive tests" above).

### macOS code-signing failure

The shared library is ad-hoc signed after build (`codesign --force -s -`) when `codesign` is available. `--force` lets the step run again on an already-signed dylib: after a reconfigure, Ninja re-runs the symlink step and the signing without relinking, and before v2.5.0 that failed with "is already signed" (#162). On an older tree, clear it with `codesign --remove-signature <dylib>` and rebuild.

If signing fails otherwise, verify `codesign` exists and that the build directory is writable:

```bash
which codesign
```

## Release validation practice

The current project validation set:

| Machine | OS | CPU | SIMD | Role |
|---|---|---|---|---|
| MacBook Pro 14,1 (2017) | macOS Ventura | Intel Kaby Lake | SSE2+AVX+AVX2+FMA | AVX2/FMA validation |
| MacBook Pro 16,1 (2019): parallel, optional | macOS 26 Tahoe | Intel Coffee Lake (i9-9880H) | SSE2+AVX+AVX2+FMA | Second AVX2/FMA machine beside Kaby Lake; no release waits for it |
| Mac Mini M1 | macOS 27 Golden Gate | Apple Silicon M1 | NEON only | ARM/NEON path validation |
| Asus TUF A16 (2025) | Windows 11 Pro | Ryzen 7 7445 (Zen 4) | +AVX-512 | Windows (clang-cl performance, MSVC correctness); the only AVX-512 machine |
| MacBook Pro 9,1 (2012) | Linux Mint 22.3 | Intel Ivy Bridge (i7-3820QM) | SSE2+AVX, no AVX2, no FMA | Linux (GCC, Clang, glibc); the only machine that selects the AVX tier natively. In the fleet under macOS Catalina through v1.5.x; back under Linux since 2026-11 |

Contributors do not need this exact setup to use or contribute to libstats. CI remains the required correctness gate for normal pull requests. The maintainer records real-hardware validation results in release notes and project guidance when preparing a release.

## CI maintenance checklist

When editing CI:

- Keep the compiler matrix aligned with the documented v2.x baseline.
- Keep correctness tests separate from timing tests.
- Do not reintroduce legacy compiler-specific strict build-type aliases.
- Do not add alternate LLVM toolchain setup paths.
- Keep AVX-512 compilation validation separate from runtime AVX-512 performance validation.
- Prefer target-scoped CMake settings over global flags.
