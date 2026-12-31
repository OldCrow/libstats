#!/usr/bin/env python3
"""Judge AUTO against the two strategies it chooses between: the AUTO check of a capture sitting.

Reads dispatch_model_bench CSVs, one per pass. A cell is one (case, parameters, operation, size);
its time per arm is the median over the passes. Two slowdowns are printed, both against the faster
of forced VECTORIZED and forced PARALLEL:

  choice       the forced time of the path AUTO chose, read from the helpers it woke. AUTO and the
               better strategy are then the same measurement when AUTO is right, so noise cancels.
  AUTO's time  AUTO's own time: the check that AUTO delivers what its choice says.

Every cell where either is above 1.25 is listed, for the user to decide (PLAN.md, "Step 7
runbook"). Cells below 512 elements only show AUTO's overhead: their choice is never close.

usage: dispatch_model_judge.py run_1.csv [run_2.csv ...]
       dispatch_model_judge.py --self-test
"""
import csv
import statistics as st
import sys
from collections import defaultdict

LIMIT = 1.25
SMALLEST = 512
BANDS = (("below 4,096 elements", 0, 4096), ("4,096 to 8,191", 4096, 8192),
         ("from 8,192", 8192, float("inf")))


def load(paths):
    """-> ({(cell, arm): median ns}, {(cell, arm): [helpers per pass]})"""
    ns, helpers = defaultdict(list), defaultdict(list)
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["case"], r["params"], r["op"], int(r["n"])), r["arm"]
                ns[key].append(float(r["ns"]))
                helpers[key].append(int(r["helpers"]))
    return {k: st.median(v) for k, v in ns.items()}, dict(helpers)


def slowdowns(t, helpers, cell):
    """-> (slowdown of AUTO's choice, slowdown of AUTO's own time, helpers AUTO woke)"""
    v, p, auto = t[cell, "vectorized"], t[cell, "parallel"], t[cell, "auto"]
    forced, woke = max(helpers[cell, "parallel"]), max(helpers[cell, "auto"])
    # A forced PARALLEL that wakes no helper is the VECTORIZED code: the gap is noise.
    best = v if forced == 0 else min(v, p)
    chosen = v if woke == 0 else p if woke == forced else auto
    return chosen / best, auto / best, woke


def quantile(values, share):
    values = sorted(values)
    return values[min(len(values) - 1, int(share * len(values)))]


def summary(title, scores):
    if not scores:
        return
    print(f"\n{title}: {len(scores)} cells")
    for i, what in enumerate(("choice", "AUTO's time")):
        s = [score[i] for score in scores]
        print(f"  {what:11} mean {st.mean(s):.3f}  p95 {quantile(s, .95):.2f}  "
              f"p99 {quantile(s, .99):.2f}  over {LIMIT}x "
              f"{100 * sum(x > LIMIT for x in s) / len(s):.1f}%  worst {max(s):.2f}")


def judge(paths):
    t, helpers = load(paths)
    cells = sorted({k[0] for k in t})
    print(f"{len(paths)} passes, {len(cells)} cells")
    print("cells whose helper count changed between passes: "
          f"{sum(min(v) != max(v) for v in helpers.values())}")
    score = {c: slowdowns(t, helpers, c) for c in cells if c[3] >= SMALLEST}
    for title, inside in (("PROFILED PARAMETERS", lambda c: c[1] == "profiled"),
                          ("OTHER PARAMETERS", lambda c: c[1] != "profiled")):
        summary(title, [s for c, s in score.items() if inside(c)])
        for name, low, high in BANDS:
            summary(f"  {name}", [s for c, s in score.items() if inside(c) and low <= c[3] < high])

    over = sorted(((max(s[:2]), c, s) for c, s in score.items() if max(s[:2]) > LIMIT), reverse=True)
    print(f"\nCELLS OVER {LIMIT}x, for the user: {len(over)}")
    for _, c, (choice, own, woke) in over:
        print(f"  choice {choice:5.2f}x  AUTO's time {own:5.2f}x  {c[0]} {c[1]} {c[2]} n={c[3]} "
              f"helpers={woke}")

    small = [t[c, "auto"] - t[c, "vectorized"] for c in cells
             if c[3] < SMALLEST and max(helpers[c, "auto"]) == 0]
    if small:
        print(f"\nAUTO less VECTORIZED below {SMALLEST} elements: median {st.median(small):+.1f} ns, "
              f"p95 {quantile(small, .95):+.1f} ns over {len(small)} cells")
    return 0


def self_test():
    cell = ("X", "profiled", "PDF", 8192)

    def check(v, p, auto, forced, woke):
        t = {(cell, "vectorized"): v, (cell, "parallel"): p, (cell, "auto"): auto}
        h = {(cell, "vectorized"): [0], (cell, "parallel"): [forced], (cell, "auto"): [woke]}
        return slowdowns(t, h, cell)

    assert check(100, 50, 52, 3, 3) == (1.0, 1.04, 3)  # right choice, noise in its own time only
    assert check(100, 50, 100, 3, 0) == (2.0, 2.0, 0)  # stayed on the caller, wrongly
    assert check(100, 200, 200, 3, 3) == (2.0, 2.0, 3)  # went parallel, wrongly
    assert check(100, 80, 100, 0, 0) == (1.0, 1.0, 0)  # PARALLEL woke no helper: not a rival
    assert quantile([1, 2, 3, 4], .99) == 4
    print("self-test: ok")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(self_test() if sys.argv[1] == "--self-test" else judge(sys.argv[1:]))
