#!/usr/bin/env python3
"""Compare the short first block (F9) of two builds (PLAN.md, "Joint visit runbook", I).

usage: step44_heads.py <out>/results

Reads the align-* and alignshort-* files of scripts/step44_run.py. For each size: how many rows with
the output 8 or 16 bytes off a boundary cost over 1.10x the aligned output of the same build, in the
old build, in the new one, and in the new one with the probe's own head; then new over old, aligned
cells included, with the worst (limit 1.03); then each row still over 1.10x in the new build.
Medians over the passes. report.md reads the probe's own head only, which has nothing left to cure
where the library makes one.
"""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

OFF_COST = 1.10


def load(folder, build):
    """One dict per pass: (case, op, n, arm, offset) to ns. Both modes' sizes are merged."""
    passes = defaultdict(dict)
    for path in sorted(folder.glob(f"align*-{build}_*.csv")):
        number = path.stem.rsplit("_", 1)[1]
        mode = path.stem.split("-")[0]
        with path.open(encoding="utf-8", newline="") as file:
            for r in csv.DictReader(file):
                passes[mode, number][r["case"], r["op"], int(r["n"]), r["arm"], int(r["x"])] = (
                    float(r["ns"]))
    return passes


def ratios(pairs):
    """The median over the passes of each (pass, over, under) cell ratio."""
    found = defaultdict(list)
    for key, ratio in pairs:
        found[key].append(ratio)
    return {key: statistics.median(values) for key, values in found.items()}


def off_cost(passes, arm):
    return ratios((key, p[key] / p[(*key[:3], "whole", 0)])
                  for p in passes.values() for key in p if key[3] == arm and key[4] != 0)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    old, new = load(folder, "old"), load(folder, "new")
    if not new or old.keys() != new.keys():
        sys.exit(f"{folder}: no align files, or not the same passes of both builds")
    columns = {"old": off_cost(old, "whole"), "new": off_cost(new, "whole"),
               "new+head": off_cost(new, "head")}
    change = ratios((key, new[p][key] / old[p][key])
                    for p in new for key in new[p] if key[3] == "whole")

    print(f"{'n':>7} {'rows':>5}   over {OFF_COST:.2f}x, worst:"
          + "".join(f" {name:>12}" for name in columns) + "   new/old: median  worst")
    for n in sorted({key[2] for key in change}):
        text, rows = "", 0
        for cells in columns.values():
            at = [ratio for key, ratio in cells.items() if key[2] == n]
            rows = len(at)
            text += f" {sum(r > OFF_COST for r in at):>5} {max(at):.2f}x"
        moved = [ratio for key, ratio in change.items() if key[2] == n]
        print(f"{n:>7} {rows:>5} {'':>21}{text} {statistics.median(moved):>18.3f} {max(moved):.3f}")

    print("\nnew over old, the worst eight (limit 1.03):")
    for key in sorted(change, key=change.get, reverse=True)[:8]:
        print(f"  {change[key]:.3f}  {key[0]} {key[1]} at {key[2]:,}, {key[4]} bytes off")
    print(f"\nstill over {OFF_COST:.2f}x in the new build (old, new, new with the probe's head):")
    for key, ratio in sorted(columns["new"].items()):
        if ratio > OFF_COST:
            head = columns["new+head"][(*key[:3], "head", key[4])]
            print(f"  {columns['old'][key]:.2f} {ratio:.2f} {head:.2f}  "
                  f"{key[0]} {key[1]} at {key[2]:,}, {key[4]} bytes off")


if __name__ == "__main__":
    main()
