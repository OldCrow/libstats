#!/usr/bin/env python3
"""Derive one tier's costs for include/libstats/core/dispatch_thresholds.h, and enter them.

Two tables, both VECTORIZED ns per element:
  k<Tier>Cost        from a dispatcher bundle (capture_dispatcher_profile): the median, over its
                     strategy_profile_run*.csv files and the batch sizes from --min-size to
                     --max-size, of MedianTime_us / BatchSize.
  k<Tier>LargeCost   from the params probe (probe_run.py --only params): the median over the passes
                     at the first parameters past the kernel's switch (LARGE below).
AUTO goes parallel by these costs, and a PARALLEL batch sizes its helpers by them. Both are for a
batch that arrives after a gap, so a back-to-back bundle (Gap_us 0) is refused.

usage: derive_row_costs.py <tier> [--bundle DIR] [--params DIR ...] [--write]
  tier: kAvx512, kAvx2, kAvx or kNeon. DIR of --params: the folder that holds params_*.csv.
Prints each table and how it differs from the header's. --write puts it in the header, with the
comment that names its source. Enter only the tier of the machine that measured it.
"""
import argparse
import csv
import os
import re
import statistics
import sys
from pathlib import Path

HEADER = Path(__file__).resolve().parent.parent / "include/libstats/core/dispatch_thresholds.h"
TIERS = ["kAvx512", "kAvx2", "kAvx", "kNeon"]
MOVED = 1.25  # a cost that changes by more is listed

# DistributionType order (distribution_type.h) -> the profile CSV's row name.
ROWS = [
    ("UNIFORM", "Uniform"), ("GAUSSIAN", "Gaussian"), ("EXPONENTIAL", "Exponential"),
    ("DISCRETE", "Discrete"), ("POISSON", "Poisson"), ("GAMMA", "Gamma"),
    ("STUDENT_T", "StudentT"), ("BETA", "Beta"), ("CHI_SQUARED", "ChiSquared"),
    ("LOG_NORMAL", "LogNormal"), ("PARETO", "Pareto"), ("WEIBULL", "Weibull"),
    ("RAYLEIGH", "Rayleigh"), ("VON_MISES", "VonMises"), ("BINOMIAL", "Binomial"),
    ("NEGATIVE_BINOMIAL", "NegBinomial"), ("GEOMETRIC", "Geometric"), ("LAPLACE", "Laplace"),
    ("CAUCHY", "Cauchy"), ("LOGISTIC", "Logistic"), ("GUMBEL", "Gumbel"),
    ("BERNOULLI", "Bernoulli"), ("ERLANG", "Erlang"), ("FISHER_F", "FisherF"),
    ("INVERSE_GAMMA", "InverseGamma"), ("HALF_NORMAL", "HalfNormal"),
    ("TRUNCATED_NORMAL", "TruncatedNormal"),
]
# Rows with a second code path, the probe's name for each and its parameters there.
LARGE = [
    ("POISSON", "Poisson", "50"), ("GAMMA", "Gamma", "100;1"), ("STUDENT_T", "StudentT", "100"),
    ("BETA", "Beta", "50;50"), ("NEGATIVE_BINOMIAL", "NegBinomial", "100;0.5"),
    ("FISHER_F", "FisherF", "100;200"), ("INVERSE_GAMMA", "InverseGamma", "50;60"),
]
OPS = ["PDF", "LogPDF", "CDF"]


def fmt(x):
    return f"{x:.3g}" if x < 100 else f"{x:.0f}"


def values(data, key, source):
    """The three costs of one row, as the header writes them."""
    missing = [op for op in OPS if not data.get((*key, op))]
    if missing:
        sys.exit(f"{source}: no VECTORIZED times for {' '.join(key)} {missing[0]}")
    return [fmt(statistics.median(data[(*key, op)])) for op in OPS]


def row_table(tier, bundle, lo, hi):
    runs = sorted(bundle.glob("strategy_profile_run*.csv"))
    if not runs:
        sys.exit(f"no strategy_profile_run*.csv in {bundle}")
    data, gaps = {}, set()
    for path in runs:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                gaps.add(float(r.get("Gap_us") or 0))  # no column: before --gap-us, back to back
                n = int(r["BatchSize"])
                if r["Strategy"] == "VECTORIZED" and lo <= n <= hi:
                    data.setdefault((r["Distribution"], r["Operation"]), []).append(
                        float(r["MedianTime_us"]) * 1e3 / n)
    if len(gaps) != 1 or 0.0 in gaps:
        sys.exit(f"{bundle}: gaps {sorted(gaps)} us; want one spaced gap")
    rows = {enum: values(data, (name,), bundle) for enum, name in ROWS}
    lines = [f"// data/profiles/dispatcher/{bundle.resolve().name}",
             f"// ({len(runs)} runs, sizes {lo}-{hi}, gap {gaps.pop():g} us; "
             "scripts/derive_row_costs.py)",
             f"constexpr RowCostTable {tier}Cost = {{{{"]
    for i, (enum, _) in enumerate(ROWS):
        label = f"/* {enum}({i})"
        lines.append(f"    {label:<28}*/ {{{', '.join(rows[enum])}}},")
    return rows, lines + ["}};"]


def source_name(folder):
    """The folder as the header's comment names it."""
    try:
        return folder.resolve().relative_to(HEADER.parents[3]).as_posix() + "/"
    except ValueError:  # a run's --out, before its results are committed
        return (folder.resolve().parent if folder.name == "results" else folder.resolve()).name


def large_table(tier, folders):
    passes = [p for folder in folders for p in sorted(folder.glob("params_*.csv"))]
    if not passes:
        sys.exit(f"no params_*.csv in {', '.join(map(str, folders))}")
    data = {}
    for path in passes:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r["arm"] != "profiled":
                    data.setdefault((r["case"], r["params"], r["op"]), []).append(float(r["ns"]))
    rows = {enum: values(data, (name, point), folders[0]) for enum, name, point in LARGE}
    lines = [f"// {' and '.join(map(source_name, folders))}",
             f"// (params, {len(passes)} passes; scripts/derive_row_costs.py)",
             f"constexpr LargeCostTable {tier}LargeCost = {{{{"]
    lines += [f"    {{DistributionType::{enum}, {{{', '.join(rows[enum])}}}}}," for enum in rows]
    return rows, lines + ["}};"]


def enter(text, name, rows, lines, write):
    """Prints the table and its changes against the header's; returns the header with it in place."""
    found = re.search(rf"(?:^//[^\n]*\n)*^constexpr \w+ {name} = \{{\{{\n.*?^\}}\}};", text, re.M | re.S)
    if not found:
        sys.exit(f"{HEADER}: no table {name}")
    old = {m[1]: [float(v) for v in m[2].split(",")] for m in
           re.finditer(r"(?:/\* |::)(\w+)[^{\n]*\{([\d.e+, ]+)\}", found[0])}
    if old.keys() != rows.keys():
        sys.exit(f"{name}: the header's rows are not this script's")
    print("\n".join(lines))
    moved = [f"{enum} {op}: {a:g} -> {b}" for enum in rows for op, a, b in zip(OPS, old[enum], rows[enum])
             if not 1 / MOVED <= float(b) / a <= MOVED]
    changed = sum(float(b) != a for enum in rows for a, b in zip(old[enum], rows[enum]))
    print(f"\n{name}: {changed} of {3 * len(rows)} costs change, {len(moved)} by more than {MOVED}x")
    for m in moved:
        print(f"  {m}")
    print()
    return text[:found.start()] + "\n".join(lines) + text[found.end():] if write else text


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tier", choices=TIERS)
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--params", type=Path, nargs="+")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--min-size", type=int, default=10000)
    ap.add_argument("--max-size", type=int, default=100000)
    args = ap.parse_args()
    if not args.bundle and not args.params:
        ap.error("give --bundle, --params or both")
    with open(HEADER, encoding="utf-8", newline="") as f:
        raw = f.read()
    text = raw.replace("\r\n", "\n")
    if args.bundle:
        text = enter(text, args.tier + "Cost",
                     *row_table(args.tier, args.bundle, args.min_size, args.max_size), args.write)
    if args.params:
        text = enter(text, args.tier + "LargeCost", *large_table(args.tier, args.params), args.write)
    if args.write:
        with open(HEADER, "w", encoding="utf-8", newline="") as f:
            f.write(text.replace("\n", "\r\n") if "\r\n" in raw else text)
        print(f"wrote {os.path.relpath(HEADER)}")


if __name__ == "__main__":
    main()
