#!/usr/bin/env python3
"""Count cells over 1.5x their median across passes, by arm and output offset.

Usage: slow_cells.py DIR...   (each DIR is one run's CSVs; medians are taken per run)
"""
import csv
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

KEY = ("case", "params", "op", "n", "arm", "x")
total, slow, all_calls = Counter(), Counter(), Counter()
for folder in sys.argv[1:]:
    for mode in ("align-old", "align-new", "blocking-old", "blocking-new"):
        cells = defaultdict(list)
        for path in sorted(Path(folder).glob(f"{mode}_*.csv")):
            with path.open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    cells[tuple(r[k] for k in KEY)].append((float(r["ns"]), float(r["min_ns"])))
        for key, passes in cells.items():
            limit = 1.5 * statistics.median(ns for ns, _ in passes)
            kind = (mode.split("-")[0], key[4], key[5] if mode.startswith("align") else "aligned")
            for ns, fastest in passes:
                total[kind] += 1
                slow[kind] += ns > limit
                all_calls[kind] += ns > limit and fastest > limit
for kind in sorted(total):
    print(*kind, f"{slow[kind]} of {total[kind]} slow, {all_calls[kind]} with the fastest call slow")
