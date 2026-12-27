"""Slowdown against the faster forced arm for each work figure, per gap. Written after the run was read."""
import csv
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
raw = defaultdict(list)
for i in (1, 2, 3):
    with open(f"{HERE}/run_{i}.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["n"]) >= 1024 and int(r["helpers"]) > 0:
                key = (r["case"], r["params"], r["op"], float(r["work_us"]), r["gap"])
                raw[key].append((float(r["vectorized_ns"]), float(r["parallel_ns"])))
cells = {k: (st.median(v for v, _ in x), st.median(p for _, p in x)) for k, x in raw.items()}
print("sizes stand for 29, 32.5, 37.5, 45, 55 and 75 us of work, so 40 and 45 cannot be told apart")
print("gap      figure  mean slowdown  over 1.10x  over 1.25x")
for gap in ("busy2", "busy20", "sleep20"):
    for figure in (28, 30, 35, 40, 50, 70):
        x = [(p if k[3] >= figure else v) / min(v, p) for k, (v, p) in cells.items() if k[4] == gap]
        print(f"{gap:8} {figure:4} us  {100 * (st.mean(x) - 1):11.1f}%"
              f"  {sum(q > 1.10 for q in x) / len(x):9.0%}  {sum(q > 1.25 for q in x) / len(x):9.0%}")
