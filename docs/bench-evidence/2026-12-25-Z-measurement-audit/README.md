# Measurement audit tests, Z, 2026-12-25

Behind `docs/PERFORMANCE_MEASUREMENT_AUDIT.md`. Ryzen 7 7445HS, Windows 11,
clang-cl 23.1.7, Release, library at `1c43de94`, corvus v1.3.0. Display held on,
no standby events in the main run; idle but not gated, so **indicative**.

| File | What it holds |
|---|---|
| `audit_probe.cpp` | modes `cores`, `trim`, `inputs`, `fresh <dist> <op>`, `page <dist> <op>`; each writes the `.csv` of its name |
| `page.csv` | after a trim: the one page whose reading restores the cost |
| `consumer.cpp` | one-distribution consumer template (`HDR`, `stats::MAKE`, `d.OP`, `NAME` are substituted); no slowdown in ten programs |
| `subnormal.cpp` | normal, subnormal and zero results |
| `corvus_probe.cpp`, `corvus.csv` | corvus's one-argument kernels: `d<N>` is the worst of 32 pages with the output N bytes past the input, over the typical cost at 2,048 |
| `simd_0.txt` to `simd_9.txt` | ten runs of `simd_verification` |
| `bundles.py` | spread, clock steps and crossovers in the recorded bundles; run from the repo root |
| `standby.py` | recorded runs against Kernel-Power events 506 (enter) and 507 (leave); reads `standby.csv` (UTC time, id) beside it. That export is not kept here: it logs when the machine was in use |

Build: compile with the library's own flags and `-Itools`, link `stats_static`,
`corvus`, `hwy` and `psapi`.
