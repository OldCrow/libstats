#!/usr/bin/env python3
"""Check that the runs of one capture or A/B saw the same core clock.

Each cell of a strategy_profile CSV (RefStep_ns) or a table_ab_bench CSV (ref_step_ns) carries a
reference-clock sample: ns per step of a fixed dependent chain, so it tracks the calling core's
clock (tools/bench/sustained_timing.h; Standards PERFORMANCE-MEASUREMENT.md, rule 10). Runs on one
machine taken at one clock agree to within noise; a run taken at a lower clock reads slower without
the library having changed.

For each file it prints the median sample and that median against the median over all files; a
file whose median differs by more than --tol ran at another clock state and is flagged (exit 1).
It also counts, for information, the file's cells whose sample differs by more than --tol from the
same cell's median over the files: a stretch of interference, which the derivation's median
over runs absorbs when it falls in one run. Compare files from one machine only.

usage: check_run_clock.py [--tol 0.03] FILE.csv ...
       check_run_clock.py --bundle DIR      (strategy_profile_run*.csv in DIR)
"""

import argparse
import csv
import glob
import os
import statistics
import sys

COLUMNS = ("RefStep_ns", "ref_step_ns")
KEYS = (("Distribution", "Operation", "BatchSize", "Strategy"), ("case", "op", "n", "strategy"))


def load(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        col = next((c for c in COLUMNS if c in fields), None)
        if col is None:
            return None
        key = next(k for k in KEYS if all(c in fields for c in k))
        return {tuple(r[c] for c in key): float(r[col]) for r in reader if r.get(col)}


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--bundle")
    ap.add_argument("--tol", type=float, default=0.03)
    a = ap.parse_args()
    files = list(a.files)
    if a.bundle:
        files += sorted(glob.glob(os.path.join(a.bundle, "strategy_profile_run*.csv")))
    if not files:
        sys.exit("no files")

    data = {}
    for path in files:
        cells = load(path)
        if cells is None:
            print(f"{path}: no reference-clock column (captured before it existed)")
            continue
        data[path] = cells
    if not data:
        return 0

    medians = {p: statistics.median(c.values()) for p, c in data.items()}
    overall = statistics.median(medians.values())
    keys = set.intersection(*(set(c) for c in data.values()))
    cell_med = {k: statistics.median(c[k] for c in data.values()) for k in keys}

    flagged = False
    print(f"reference clock, ns per step (median over all files {overall:.5f}); tolerance {a.tol:.0%}")
    for p, c in data.items():
        rel = medians[p] / overall - 1.0
        off = sum(1 for k in keys if abs(c[k] / cell_med[k] - 1.0) > a.tol)
        bad = abs(rel) > a.tol
        flagged |= bad
        print(f"  {os.path.basename(p)}: {medians[p]:.5f} ({rel:+.1%}); "
              f"{off} of {len(keys)} cells beyond it{'  FLAG' if bad else ''}")
    if len(data) == 1:
        print("  (one file: compared with itself only)")
    print("FLAGGED: retake the flagged runs" if flagged else "OK: one clock across the runs")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
