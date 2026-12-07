#!/usr/bin/env python3
"""The late join's cost against the caller joining at once, by the helpers the floor woke.

usage: e2_join_by_helpers.py <stage-2 evidence dir>...

Reads each directory's r<k>_<busy|sleep>_cheap.csv (E2 stage 2, tools/bench/e2_floor_run.sh or
e2_floor_z.ps1) and, for every round-cell where guided and guidedJ ran under the same floor and
cost (so woke the same helpers), takes guidedJ's median ÷ guided's. Prints, per directory and
state (back to back, after a busy gap, after a sleep), the geometric mean, range and count of
those ratios for each helper count. Helpers 0 is the caller alone under either rule, a check that
the two rules read alike. First used 2026-12-06 across I, K and M (dev's PLAN.md, "Across I, K
and M — provisional analysis").
"""
import collections
import csv
import glob
import math
import os
import sys


def state(mode, gap):
    if mode == "busy":
        return "busy 0" if gap == 0 else "busy gap"
    return "sleep"


def main(dirs):
    for d in dirs:
        cells = collections.defaultdict(dict)
        files = sorted(glob.glob(os.path.join(d, "r*_*_cheap.csv")))
        for f in files:
            rnd = os.path.basename(f).split("_")[0]
            rows = [x for x in open(f, encoding="utf-8") if not x.startswith("#")]
            for r in csv.DictReader(rows):
                sched = r["Schedule"].split("/")[0]
                if sched not in ("guided", "guidedJ"):
                    continue
                key = (rnd, r["Row"], int(r["Size"]), state(r["GapMode"], int(float(r["Gap_us"]))),
                       r["Floor_us"], r["CostSrc"])
                cells[key][sched] = (float(r["MedianNsPerElement"]), int(r["Helpers"]))
        buckets = collections.defaultdict(list)
        for key, v in cells.items():
            if "guided" in v and "guidedJ" in v:
                (tg, hg), (tj, hj) = v["guided"], v["guidedJ"]
                if hg == hj:
                    buckets[(key[3], hj)].append(tj / tg)
        print(f"\n{os.path.basename(os.path.normpath(d))}: {len(files)} files, "
              f"guidedJ ÷ guided by state and helpers woken: geomean [min–max] n")
        helpers = sorted({h for _, h in buckets})
        for st in ("busy 0", "busy gap", "sleep"):
            parts = []
            for h in helpers:
                xs = buckets.get((st, h))
                if not xs:
                    continue
                g = math.exp(sum(map(math.log, xs)) / len(xs))
                parts.append(f"{h}: {g:.2f} [{min(xs):.2f}–{max(xs):.2f}] {len(xs)}")
            print(f"  {st:9s} " + " | ".join(parts))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
