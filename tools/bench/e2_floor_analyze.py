#!/usr/bin/env python3
"""E2 stage 2, the floor rules: tables from one machine's e2_floor_run.sh (or e2_floor_z.ps1) run.

usage: python3 tools/bench/e2_floor_analyze.py <run dir> [> tables.md]

Reads r<k>_<busy|sleep>_<cheap|gamma>[_j<us>].csv and trace_r<k>_<busy|sleep>_<cheap|gamma>.txt.
A cell is (row, size, gap mode, gap); its time is a schedule's median ns per element, the mean
over rounds. The state key is the gap mode and gap (the time since the previous call), which the
rule does not see (dev's PLAN.md, stage 2's build choices). Prints Markdown:

  0. integrity: rows, rounds, rows not bit-identical, sleeping gaps over 1.5x the gap asked
  1. the cost estimates of every process (the per-row cost and the tier's), and their spread
  2. per cell: vec and each rule at floor 0, and the cell's best schedule
  3. floors: per rule, cost source and floor, the geometric mean and the worst of (time / the
     cell's best) over the cells of each state key, cheap rows and Gamma CDF apart; the best
     floor per rule, cost source and state key
  4. guidedJ, guided and guidedNC at floor 0, round by round, and at their best floor
  5. the join bound's sensitivity (guidedJ at the alternative bound / at 50 us), when run
  6. traces at floor 0: first worker start, runners, the caller's share, the join wait
  7. vec per process (the bimodality guard), and vec's #cpu lines where the run tagged them
"""
import csv
import glob
import math
import os
import re
import sys
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")  # the tables use ÷ and –; Windows defaults to cp1252
DIR = sys.argv[1] if len(sys.argv) > 1 else "."
JOIN_BASE = 50
FILE_RE = re.compile(r"r(\d+)_(busy|sleep)_(cheap|gamma)(?:_j(\d+))?\.csv$")
TRACE_RE = re.compile(r"trace_r(\d+)_(busy|sleep)_(cheap|gamma)\.txt$")
COST_RE = re.compile(r"# cost (?:row=(\w+)|tier=\S+) .*ns_per_element=([\d.]+)")
SCHED_RE = re.compile(r"^([A-Za-z]+\d*[A-Za-z]*)(?:/F(\d+)([rt]))?$")
RULES = ["guided", "guidedNC", "guidedJ"]
FLOORS = [10, 25, 50, 100]


def gmean(v):
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else float("nan")


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def split_sched(s):
    m = SCHED_RE.match(s)
    if not m:
        return s, 0, "-"
    return m.group(1), int(m.group(2) or 0), m.group(3) or "-"


# timed[(join, row, size, mode, gap, schedule)][round] = ns; helpers[same key] = set of counts
timed = defaultdict(dict)
helpers = defaultdict(set)
costs = []  # (file, {row: ns}, tier)
bad, rows_read, gap_over = [], 0, []
for f in sorted(glob.glob(os.path.join(DIR, "r*_*.csv"))):
    m = FILE_RE.search(os.path.basename(f))
    if not m:
        continue
    rnd, join = int(m.group(1)), int(m.group(4) or JOIN_BASE)
    lines = open(f, encoding="utf-8").read().splitlines()
    rc, tier = {}, None
    for line in lines:
        c = COST_RE.match(line)
        if c:
            if c.group(1):
                rc[c.group(1)] = float(c.group(2))
            else:
                tier = float(c.group(2))
    costs.append((os.path.basename(f), rc, tier))
    for row in csv.DictReader(x for x in lines if x and not x.startswith("#")):
        if "Floor_us" not in row or row["Row"] is None:
            continue
        rows_read += 1
        gap = int(float(row["Gap_us"]))
        key = (join, row["Row"], int(row["Size"]), row["GapMode"], gap, row["Schedule"])
        timed[key][rnd] = float(row["MedianNsPerElement"])
        helpers[key].add(int(row["Helpers"]))
        if row["BitIdentical"] != "1":
            bad.append((os.path.basename(f),) + key)
        if row["GapMode"] == "sleep" and float(row["GapAchievedUs"]) > 1.5 * gap:
            gap_over.append((os.path.basename(f), key, float(row["GapAchievedUs"])))

rounds = sorted({r for v in timed.values() for r in v})
joins = sorted({k[0] for k in timed})
alt = [j for j in joins if j != JOIN_BASE]
cells = sorted({k[1:5] for k in timed if k[0] == JOIN_BASE},
               key=lambda c: (c[0], c[2] != "busy", c[3], c[1]))
states = sorted({(c[2], c[3]) for c in cells}, key=lambda s: (s[0] != "busy", s[1]))


def t(cell, sched, join=JOIN_BASE):
    v = timed.get((join,) + cell + (sched,))
    return mean(list(v.values())) if v else None


def best_in(cell):
    scheds = [k[5] for k in timed if k[0] == JOIN_BASE and k[1:5] == cell]
    return min((t(cell, s), s) for s in scheds)


def state_name(s):
    return f"{s[0]} {s[1] / 1000:g} ms"


print(f"# E2 stage 2, floor rules: {os.path.abspath(DIR)}\n")
print("## 0. Integrity\n")
print(f"- timed rows: {rows_read}; rounds: {rounds}; join bounds: {joins} us")
print(f"- rows not bit-identical: {len(bad)}" + ("  **STOP AND REPORT**" if bad else ""))
for b in bad:
    print(f"  - {b}")
print(f"- sleeping cells over 1.5x the gap asked: {len(gap_over)}")
for g in gap_over[:20]:
    print(f"  - {g[0]} {g[1][1:5]} achieved {g[2]:.0f} us")
print()

print("## 1. Cost estimates (ns per element, vec of 10,000 back to back, per process)\n")
names = sorted({r for _, rc, _ in costs for r in rc})
print("| File | " + " | ".join(names) + " | tier |")
print("|---|" + "---|" * (len(names) + 1))
for fn, rc, tier in costs:
    cols = [f"{rc[n]:.2f}" if n in rc else "" for n in names]
    tier_s = f"{tier:.2f}" if tier else ""
    print(f"| {fn} | " + " | ".join(cols) + f" | {tier_s} |")
spread = []
for n in names + ["tier"]:
    v = [c[2] if n == "tier" else c[1].get(n) for c in costs]
    v = [x for x in v if x]
    if v:
        spread.append(f"{n} {min(v):.2f}–{max(v):.2f} (max/min {max(v) / min(v):.2f})")
print("\nSpread over processes: " + "; ".join(spread) + "\n")

print("## 2. Per cell: vec and each rule at floor 0 (ns/element, mean of rounds), best schedule\n")
print("| Row | Size | State | vec | " + " | ".join(RULES) + " | Best | Best ÷ vec |")
print("|---|---|---|---|" + "---|" * len(RULES) + "---|---|")
for c in cells:
    bt, bs = best_in(c)
    vec = t(c, "vec")
    cols = [f"{t(c, r):.2f}" if t(c, r) else "" for r in RULES]
    print(f"| {c[0]} | {c[1]:,} | {state_name(c[2:])} | {vec:.2f} | " + " | ".join(cols)
          + f" | {bs} {bt:.2f} | {bt / vec:.2f} |")
print()

print("## 3. Floors: time ÷ the cell's best, geometric mean (worst) over each state's cells\n")
print("Floor 0 wakes every helper; a floor wakes floor(N × cost ÷ F) helpers, none = the caller "
      "alone. Cheap rows (Poisson, LogNormal) and Gamma CDF apart: the tier's cost is the cheap "
      "rows' geometric mean, so it under-helps Gamma CDF by design.\n")
best_floor = {}
for group, rowset in (("cheap rows", {"Poisson", "LogNormal"}), ("Gamma CDF", {"GammaCDF"})):
    gstates = [s for s in states if any(c[0] in rowset and c[2:] == s for c in cells)]
    if not gstates:
        continue
    print(f"### {group}\n")
    print("| Rule | Cost | Floor | " + " | ".join(state_name(s) for s in gstates) + " |")
    print("|---|---|---|" + "---|" * len(gstates))
    for rule in RULES:
        for src in ("r", "t"):
            for fl in [0] + FLOORS:
                if fl == 0 and src == "t":
                    continue
                sched = rule if fl == 0 else f"{rule}/F{fl}{src}"
                cols = []
                for s in gstates:
                    ratios = []
                    for c in cells:
                        if c[0] in rowset and c[2:] == s and t(c, sched):
                            ratios.append(t(c, sched) / best_in(c)[0])
                    if not ratios:
                        cols.append("")
                        continue
                    gm = gmean(ratios)
                    cols.append(f"{gm:.3f} ({max(ratios):.2f})")
                    # floor 0 is a candidate under either cost source
                    for lab in (("row", "tier") if fl == 0 else ("row" if src == "r" else "tier",)):
                        k = (group, rule, lab, s)
                        if k not in best_floor or gm < best_floor[k][0]:
                            best_floor[k] = (gm, fl)
                print(f"| {rule} | {'-' if fl == 0 else ('row' if src == 'r' else 'tier')} | "
                      f"{fl} | " + " | ".join(cols) + " |")
    print()
    print(f"Best floor (us) per rule and cost, {group} (geometric mean in brackets):\n")
    print("| Rule | Cost | " + " | ".join(state_name(s) for s in gstates) + " |")
    print("|---|---|" + "---|" * len(gstates))
    for rule in RULES:
        for lab in ("row", "tier"):
            cols = []
            for s in gstates:
                b = best_floor.get((group, rule, lab, s))
                cols.append(f"{b[1]} ({b[0]:.3f})" if b else "")
            print(f"| {rule} | {lab} | " + " | ".join(cols) + " |")
    print()

print("## 4. guidedJ against guided and guidedNC, floor 0, round by round\n")
print("| Row | Size | State | guided ÷ guidedNC | guidedJ ÷ guidedNC | guidedJ ÷ guided |")
print("|---|---|---|---|---|---|")
for c in cells:
    g, nc, j = (timed.get((JOIN_BASE,) + c + (r,), {}) for r in ("guided", "guidedNC", "guidedJ"))
    rs = [r for r in rounds if r in g and r in nc and r in j]
    if not rs:
        continue
    f = lambda a, b: ", ".join(f"{a[r] / b[r]:.2f}" for r in rs)
    print(f"| {c[0]} | {c[1]:,} | {state_name(c[2:])} | {f(g, nc)} | {f(j, nc)} | {f(j, g)} |")
print()

if alt:
    print("## 5. The join bound's sensitivity: guidedJ at the alternative bound ÷ at 50 us\n")
    print("Per cell, floor 0 and the geometric mean over the eight floor schedules.\n")
    print("| Row | Size | State | " + " | ".join(f"{a} us, F0" for a in alt) + " | "
          + " | ".join(f"{a} us, floors" for a in alt) + " |")
    print("|---|---|---|" + "---|" * (2 * len(alt)))
    for c in cells:
        f0, fl = [], []
        for a in alt:
            x, y = t(c, "guidedJ", a), t(c, "guidedJ")
            f0.append(f"{x / y:.3f}" if x and y else "")
            r = [t(c, f"guidedJ/F{f}{s}", a) / t(c, f"guidedJ/F{f}{s}")
                 for f in FLOORS for s in "rt"
                 if t(c, f"guidedJ/F{f}{s}", a) and t(c, f"guidedJ/F{f}{s}")]
            fl.append(f"{gmean(r):.3f}" if r else "")
        print(f"| {c[0]} | {c[1]:,} | {state_name(c[2:])} | " + " | ".join(f0 + fl) + " |")
    print()

trace = defaultdict(list)  # (row, size, mode, gap, rule) -> [dict]
cpu = defaultdict(list)
for f in sorted(glob.glob(os.path.join(DIR, "trace_r*_*.txt"))):
    if not TRACE_RE.search(os.path.basename(f)):
        continue
    hdr, chdr = None, None
    for line in open(f, encoding="utf-8"):
        p = line.rstrip("\n").split(",")
        if line.startswith("#trace,Row"):
            hdr = p
        elif line.startswith("#cpu,Row"):
            chdr = p
        elif line.startswith("#trace,") and hdr:
            d = dict(zip(hdr, p))
            mode = "sleep" if "_sleep_" in f else "busy"
            trace[(d["Row"], int(d["Size"]), mode, int(float(d["Gap_us"])), d["Schedule"])].append(d)
        elif line.startswith("#cpu,") and chdr:
            d = dict(zip(chdr, p))
            mode = "sleep" if "_sleep_" in f else "busy"
            cpu[(d["Row"], int(d["Size"]), mode, int(float(d["Gap_us"])), d["Schedule"])].append(d)

if trace:
    print("## 6. Traces, floor 0 (medians per call, mean over rounds)\n")
    print("| Row | Size | State | Rule | First worker us | Runners | Caller share | "
          "Join wait us | Join timeout | Join wait p90 us |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted(trace, key=lambda k: (k[0], k[2] != "busy", k[3], k[1], k[4])):
        v = trace[k]
        m = lambda col: mean([float(d[col]) for d in v])
        print(f"| {k[0]} | {k[1]:,} | {state_name(k[2:4])} | {k[4]} | {m('FirstWorkerStartUs'):.1f} "
              f"| {m('Runners'):.1f} | {m('CallerShare'):.3f} | {m('JoinWaitUs'):.1f} | "
              f"{m('JoinTimeoutFrac'):.3f} | {m('JoinWaitP90Us'):.1f} |")
    print()

print("## 7. vec per process (the bimodality guard): ns/element by round, max ÷ min\n")
print("| Row | Size | State | Rounds | max ÷ min |")
print("|---|---|---|---|---|")
flagged = 0
for c in cells:
    v = timed.get((JOIN_BASE,) + c + ("vec",), {})
    if not v:
        continue
    vals = [v[r] for r in sorted(v)]
    ratio = max(vals) / min(vals)
    flagged += ratio > 1.3
    print(f"| {c[0]} | {c[1]:,} | {state_name(c[2:])} | " + ", ".join(f"{x:.2f}" for x in vals)
          + f" | {ratio:.2f}{' **bimodal?**' if ratio > 1.3 else ''} |")
print(f"\nCells with vec max ÷ min above 1.3: {flagged}\n")
vec_cpu = {k: v for k, v in cpu.items() if k[4] == "vec"}
if vec_cpu:
    print("vec's cluster (SCHED_CPU traced passes; mean over rounds):\n")
    print("| Row | Size | State | Calls starting on E | P ns/element | E ns/element |")
    print("|---|---|---|---|---|---|")
    for k in sorted(vec_cpu, key=lambda k: (k[0], k[2] != "busy", k[3], k[1])):
        v = vec_cpu[k]
        m = lambda col: mean([float(d[col]) for d in v])
        print(f"| {k[0]} | {k[1]:,} | {state_name(k[2:4])} | {m('CallStartOnE'):.2f} | "
              f"{m('PNsPerElem'):.1f} | {m('ENsPerElem'):.1f} |")
    print()
