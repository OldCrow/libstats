#!/usr/bin/env python3
"""Tables for step 5's E3 (dev's PLAN.md): e3_analyze.py <run dir written by e3_z.ps1>.

1. Claim cost. Per row, gap and thread count: the median ns per element of fixed pieces of 64,
   256, 1,024 and 4,096 elements, of guided and of libq, and what a piece costs beyond its work:
   (ns per element at 64 - at 4,096) x 64, the wall time a 64-element piece adds, and that times
   the threads, the CPU time it adds (every thread pays it at once). At one thread the caller
   claims alone, so the figure is a claim without contention; its growth with the threads is the
   contention on the job's one counter.
2. Large sizes. Per row, size, gap and thread count: each rule's median over the rounds of its
   ns per element divided by ranges1's (the even split) in the same process, and vec's ns per
   element. A ratio above 1.05 is marked.
Every value is a median over the rounds; a round's cell is the probe's own median over its calls.
"""
import csv
import glob
import os
import re
import statistics
import sys
from collections import defaultdict

CLAIM_N = 196608
SIZES = (64, 256, 1024, 4096)


def rows(path):
    with open(path, newline="") as f:
        lines = [ln for ln in f if ln[0] not in "#\n\r"]
    header = None
    for rec in csv.reader(lines):
        if rec[0] == "Row":
            header = rec
        elif header and len(rec) == len(header):
            yield dict(zip(header, rec))


def main(run_dir):
    claim = defaultdict(list)  # (row, gap, threads, label) -> ns per element, one per round
    large = defaultdict(list)  # (row, size, mode, gap, threads, rule) -> ratio to ranges1
    large_vec = defaultdict(list)
    bad = 0
    total = 0
    for path in sorted(glob.glob(os.path.join(run_dir, "r*_*.csv"))):
        name = os.path.basename(path)
        m = re.match(r"r(\d+)_(claim|large_busy|large_sleep)_t(\d+)\.csv", name)
        if not m:
            continue
        part, threads = m.group(2), int(m.group(3))
        cells = defaultdict(dict)
        for r in rows(path):
            total += 1
            bad += r["BitIdentical"] != "1"
            cells[(r["Row"], int(r["Size"]), r["Gap_us"])][r["Schedule"]] = float(
                r["MedianNsPerElement"]
            )
        for (row, size, gap), by_rule in cells.items():
            if part == "claim":
                for rule, ns in by_rule.items():
                    label = rule
                    if rule.startswith("claim"):
                        label = CLAIM_N // (int(rule[5:]) * threads)
                    claim[(row, gap, threads, label)].append(ns)
            else:
                mode = part.split("_")[1]
                base = by_rule.get("ranges1")
                if not base:
                    continue
                large_vec[(row, size, mode, gap, threads)].append(by_rule.get("vec", 0.0))
                for rule, ns in by_rule.items():
                    if rule not in ("vec", "ranges1"):
                        large[(row, size, mode, gap, threads, rule)].append(ns / base)
                large[(row, size, mode, gap, threads, "ranges1 ns")].append(base)

    med = statistics.median
    print(f"rows: {total}, not bit-identical: {bad}\n")

    print("## 1. Claim cost (196,608 elements; ns per element, median over rounds)\n")
    print(
        "| Row | Gap µs | Threads | vec | 64 | 256 | 1,024 | 4,096 | guided | libq "
        "| per 64-piece, wall ns | × threads, CPU ns |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    keys = sorted({(k[0], int(k[1]), k[2]) for k in claim})
    for row, gap, threads in keys:
        g = lambda label: (  # noqa: E731
            med(claim[(row, str(gap), threads, label)])
            if claim.get((row, str(gap), threads, label))
            else float("nan")
        )
        extra = (g(64) - g(4096)) * 64
        print(
            f"| {row} | {gap} | {threads} | {g('vec'):.3f} | "
            + " | ".join(f"{g(s):.3f}" for s in SIZES)
            + f" | {g('guided'):.3f} | {g('libq'):.3f} | {extra:.0f} | {extra * threads:.0f} |"
        )

    print("\n## 2. Large sizes (rule ÷ ranges1, the even split; median over rounds)\n")
    rules = ("guided", "guidedJ", "even", "libq")
    print(
        "| Row | Size | Gap | Threads | vec ns | ranges1 ns | "
        + " | ".join(rules)
        + " | worst round, libq |"
    )
    print("|---|---|---|---|---|---|" + "---|" * (len(rules) + 1))
    lk = sorted({k[:5] for k in large}, key=lambda k: (k[0], k[1], k[2], int(k[3]), -k[4]))
    over = 0
    for row, size, mode, gap, threads in lk:
        cellsOut = []
        for rule in rules:
            v = large.get((row, size, mode, gap, threads, rule))
            if not v:
                cellsOut.append("-")
                continue
            ratio = med(v)
            over += ratio > 1.05
            cellsOut.append(f"{ratio:.3f}" + (" **>**" if ratio > 1.05 else ""))
        lq = large.get((row, size, mode, gap, threads, "libq"), [float("nan")])
        print(
            f"| {row} | {size:,} | {mode} {gap} | {threads} | "
            f"{med(large_vec[(row, size, mode, gap, threads)]):.3f} | "
            f"{med(large[(row, size, mode, gap, threads, 'ranges1 ns')]):.3f} | "
            + " | ".join(cellsOut)
            + f" | {max(lq):.3f} |"
        )
    print(f"\ncells above 1.05 of the even split: {over}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
