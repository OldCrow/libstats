#!/usr/bin/env python3
"""The vector speedup table of docs/SIMD_BENCHMARK_RESULTS.md, from a dispatcher bundle.

Each figure is SCALAR time over VECTORIZED time at one batch size: the median over the bundle's
runs of strategy_profile's medians, on one thread. SCALAR calls the one-value function for each
element of the batch, so the ratio includes what those calls cost. simd_verification prints ratios
too, but from five calls each, and they do not repeat (docs/PERFORMANCE_MEASUREMENT_AUDIT.md, M4).

usage: vector_speedup_table.py <bundle dir> [--size 4096]
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

OPS = ["PDF", "LogPDF", "CDF"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--size", type=int, default=4096)
    args = ap.parse_args()
    runs = sorted(args.bundle.glob("strategy_profile_run*.csv"))
    ratios, order = {}, []
    for path in runs:
        times = {}
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if int(r["BatchSize"]) == args.size:
                    key = r["Distribution"], r["Operation"]
                    times[(*key, r["Strategy"])] = float(r["MedianTime_us"])
                    if key[0] not in order:
                        order.append(key[0])
        for dist, op, strategy in times:
            if strategy == "SCALAR" and times.get((dist, op, "VECTORIZED")):
                ratios.setdefault((dist, op), []).append(
                    times[dist, op, "SCALAR"] / times[dist, op, "VECTORIZED"])
    if not ratios:
        sys.exit(f"{args.bundle}: no SCALAR and VECTORIZED cells at {args.size} elements")
    print("| Distribution | PDF | LogPDF | CDF |\n|---|---|---|---|")
    for dist in order:
        print(f"| {dist} | " + " | ".join(
            f"{statistics.median(ratios[dist, op]):.1f}×" for op in OPS) + " |")
    spread = [max(v) / min(v) for v in ratios.values()]
    print(f"{args.bundle.resolve().name}: {len(runs)} runs, {args.size} elements; largest over "
          f"smallest run: median {statistics.median(spread):.2f}, worst {max(spread):.2f}",
          file=sys.stderr)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
