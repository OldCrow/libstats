"""Cell-passes whose fastest call took over 2x the cell's best, near an alias and away from it.

usage: slow_split.py DIR...   (the passes of all DIRs are pooled)

Uses raw times: K's slow_cells.py divides by the reference clock, so one bad clock reading
makes the cell's other passes look slow.
"""
import collections
import csv
import glob
import sys

for mode in ("alias", "pages"):
    cells = collections.defaultdict(list)
    for folder in sys.argv[1:]:
        for path in sorted(glob.glob(f"{folder}/{mode}_*.csv")):
            with open(path, encoding="utf-8") as file:
                for r in csv.DictReader(file):
                    key = tuple(r[c] for c in ("case", "params", "op", "n", "arm", "x"))
                    cells[key].append(float(r["min_ns"]))
    slow, total = collections.Counter(), collections.Counter()
    for key, times in cells.items():
        kind = "all" if mode == "alias" else "control" if key[4].endswith("control") else "near"
        total[kind, int(key[3])] += len(times)
        slow[kind, int(key[3])] += sum(t > 2 * min(times) for t in times)
    for kind, n in sorted(total):
        print(f"{mode:6} {kind:8} n {n:6}: {slow[kind, n]:4} of {total[kind, n]}")
