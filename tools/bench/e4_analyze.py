#!/usr/bin/env python3
"""E4's two tables (dev's PLAN.md, "E4 runbook" under E4, *Report*) from one run directory.

usage: e4_analyze.py <run dir> --machine K|M|I|Z [--evidence <docs/bench-evidence>]

The run directory holds e4_run.sh's or e4_z.ps1's r<k>_gap_busy.csv, r<k>_gap_sleep.csv and
r<k>_trace_*.csv. Prints, as Markdown:

  (A) per row, gap mode and gap: PARALLEL / VECTORIZED at each size, from the mean over the rounds
      of each strategy's median ns per element; the crossover, the smallest size from which
      PARALLEL is at least 1.25x faster at every larger size; and beside it the same crossover
      from the machine's even-split sitting at its high thread count, on that sitting's own sizes
      (busy gaps only: it ran no sleeping gaps).
  (B) per trace cell: the median call in ns per element, workers, the last start and the last end
      (us after the call starts), each the mean over the rounds, beside the earlier trace's at the
      machine's high thread count.

Then the runbook's stop conditions on the gap tables: PARALLEL more than 1.25x slower than
VECTORIZED at 25,000 or above (on the mean of the rounds); at any size, more than 1.10x slower in
every round back to back and after gaps up to 2 ms, or more than 1.25x slower on the mean after
gaps of 20 ms or more (the long-gap condition, user 2026-12-10: the first wake after a long idle
gap costs a cheap row up to about 25%, which the release documents state). On Apple silicon (M) the long-gap condition also holds after
every sleeping gap (user 2026-12-11): after a sleep the PARALLEL batch runs on the efficiency
cluster while a lone VECTORIZED thread often starts on a performance core, so P/V after a sleep
varies between rounds and sittings and no library change can remove it. On every machine the
long-gap condition also holds after any gap (busy or sleeping, not back to back) in a cell where
the floor wakes one or two helpers (user 2026-12-12: a helper woken after a gap does little of a
25 us share, most on Intel; E2 chose that trade for the back-to-back gain); the helper count is
the library's, from the tier's table cost below. A crossover that moves with the gap is a result, not a stop. Exit status 3 when a stop
condition holds, so a script can tell.
"""

import argparse
import csv
import glob
import os
import re
import sys
from collections import defaultdict
from statistics import mean

# The machine's even-split sitting (part C) and earlier trace (part D), at its high thread count.
BASELINES = {
    "Z": ("2026-11-28-zen4-pool-proto/r*_gap_t12.csv", "2026-11-28-zen4-pool-split/trace/r[0-9]*.txt", 12),
    "K": ("2026-11-28-kabylake-pool-proto/r*_gap_t8.csv", "2026-11-29-kabylake-pool-split/trace/r[0-9]*.txt", 8),
    "I": ("2026-11-29-ivybridge-pool-proto/r*_gap_t8_schedutil.csv", "2026-11-29-ivybridge-pool-proto/trace/r[0-9]*.txt", 8),
    "M": ("2026-11-29-m1-pool-proto/r*_gap_t8.csv", "2026-11-29-m1-pool-proto/trace/r[0-9]*.txt", 8),
}
CROSSOVER = 1.25  # PARALLEL at least this much faster
STOP_LARGE = 1.25  # P/V above this at STOP_LARGE_FROM or above, on the mean
STOP_LARGE_FROM = 25000
STOP_ANY = 1.10  # P/V above this at any size in every round, gaps below STOP_LONG_GAP_US
STOP_LONG_GAP_US = 20000  # from this gap on, the long-gap condition replaces STOP_ANY
STOP_LONG = 1.25  # P/V above this at any size after a long gap, on the mean
APPLE_SILICON = {"M"}  # machines where every sleeping gap falls under the long-gap condition
# The floor's helper count, as ParallelUtils::runSliceJob computes it: min(min(T, n / 256) - 1,
# n / floor(25000 / cost)), the cost from include/libstats/core/dispatch_thresholds.h on the
# machine's tier (PDF for Poisson and LogNormal, CDF for Gamma). Keep in step with that table.
WAKE_FLOOR_NS = 25000.0
MIN_PIECE = 256
FEW_HELPERS = (1, 2)  # cells with this many helpers take the long-gap condition after any gap
TIER_COST = {  # machine: (threads, {row: ns per element})
    "K": (8, {"Poisson": 24.9, "LogNormal": 7.19, "GammaCDF": 323.0}),  # kAvx2
    "I": (8, {"Poisson": 38.0, "LogNormal": 13.8, "GammaCDF": 863.0}),  # kAvx
    "M": (8, {"Poisson": 9.82, "LogNormal": 4.18, "GammaCDF": 314.0}),  # kNeon
    "Z": (12, {"Poisson": 8.47, "LogNormal": 2.1, "GammaCDF": 105.0}),  # kAvx512
}


def floor_helpers(machine, dist, n):
    """Helpers the floor wakes for n elements of dist on machine (a caller on a performance core)."""
    threads, costs = TIER_COST[machine]
    all_helpers = min(threads, max(1, n // MIN_PIECE)) - 1
    per_helper = max(1, int(WAKE_FLOOR_NS / costs[dist]))
    return min(all_helpers, n // per_helper)


def read_gap(paths):
    """{(dist, kind, gap): {size: {strategy: [ns per round file]}}}"""
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for path in paths:
        with open(path, newline="") as f:
            rows = [line for line in f if line.strip() and not line.startswith("#")]
        for r in csv.DictReader(rows):
            if r.get("Pool") is None or r["Pool"] == "Pool":
                continue
            key = (r["Distribution"], r["GapKind"], int(float(r["Gap_us"])))
            cells[key][int(r["BatchSize"])][r["Strategy"]].append(float(r["MedianNsPerElement"]))
    return cells


def ratios(by_size):
    """{size: P/V from the mean over rounds}, and {size: [P/V per round]}."""
    m, per = {}, {}
    for n, s in by_size.items():
        if "PARALLEL" in s and "VECTORIZED" in s:
            m[n] = mean(s["PARALLEL"]) / mean(s["VECTORIZED"])
            per[n] = [p / v for p, v in zip(s["PARALLEL"], s["VECTORIZED"])]
    return m, per


def crossover(ratio_by_size):
    """Smallest size from which P/V <= 1/CROSSOVER at every larger size, or None."""
    best = None
    for n in sorted(ratio_by_size, reverse=True):
        if ratio_by_size[n] <= 1.0 / CROSSOVER:
            best = n
        else:
            break
    return best


def read_trace(paths, want_threads=None):
    """{(row, size, gap): {field: [value per round]}}; with want_threads, only those sections."""
    cells = defaultdict(lambda: defaultdict(list))
    for path in paths:
        threads = None
        with open(path) as f:
            for line in f:
                m = re.match(r"# pool_trace \S+ n=\d+ threads_env=(\S+)", line)
                if m:
                    threads = m.group(1)
                    continue
                if line.startswith("#") or line.startswith("Row,") or not line.strip():
                    continue
                if want_threads is not None and threads != str(want_threads):
                    continue
                f_ = line.strip().split(",")
                if len(f_) < 12:
                    continue
                key = (f_[0], int(f_[1]), int(float(f_[2])))
                for name, i in (("call", 3), ("workers", 4), ("last_start", 7), ("last_end", 8)):
                    cells[key][name].append(float(f_[i]))
    return cells


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--machine", required=True, choices=sorted(BASELINES))
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--evidence", default=os.path.join(here, "..", "..", "docs", "bench-evidence"))
    a = ap.parse_args()

    base_gap_glob, base_trace_glob, high = BASELINES[a.machine]
    run = read_gap(sorted(glob.glob(os.path.join(a.run_dir, "r*_gap_*.csv"))))
    base_files = sorted(glob.glob(os.path.join(a.evidence, base_gap_glob)))
    base = read_gap(base_files)
    if not run:
        sys.exit(f"no r*_gap_*.csv in {a.run_dir}")

    sizes = sorted({n for c in run.values() for n in c})
    rounds = max(len(s["PARALLEL"]) for c in run.values() for s in c.values() if "PARALLEL" in s)
    stops = []
    print(f"## (A) PARALLEL / VECTORIZED, mean of {rounds} round(s); crossover at {CROSSOVER}x\n")
    print(f"Even-split baseline: {', '.join(os.path.relpath(p, a.evidence) for p in base_files) or 'none found'}\n")
    print("| Row | Gap | " + " | ".join(f"{n:,}" for n in sizes) + " | Crossover | Even split |")
    print("|---|---|" + "---:|" * len(sizes) + "---:|---:|")
    for key in sorted(run, key=lambda k: (k[0], k[1] != "busy", k[2])):
        dist, kind, gap = key
        m, per = ratios(run[key])
        x = crossover(m)
        bkey = (dist, "busy", gap) if kind == "busy" else None
        bx = "-"
        if bkey in base:
            bm, _ = ratios(base[bkey])
            c = crossover(bm)
            bx = f"{c:,}" if c else "none"
        cols = " | ".join(fmt(m.get(n)) for n in sizes)
        print(f"| {dist} | {kind} {gap / 1000:g} ms | {cols} | {f'{x:,}' if x else 'none'} | {bx} |")
        for n in sizes:
            if n in m and n >= STOP_LARGE_FROM and m[n] > STOP_LARGE:
                stops.append(f"{dist} {kind} {gap} us at {n}: P/V {m[n]:.2f} > {STOP_LARGE} (mean)")
            sleep_as = kind == "sleep" and a.machine in APPLE_SILICON
            few = gap > 0 and dist in TIER_COST[a.machine][1] and floor_helpers(a.machine, dist, n) in FEW_HELPERS
            if gap >= STOP_LONG_GAP_US or sleep_as or few:
                why = ("long gap" if gap >= STOP_LONG_GAP_US else "sleep on Apple silicon" if sleep_as
                       else f"{floor_helpers(a.machine, dist, n)} helper(s) after a gap")
                if n in m and m[n] > STOP_LONG:
                    stops.append(f"{dist} {kind} {gap} us at {n}: P/V {m[n]:.2f} > {STOP_LONG} (mean, {why})")
            elif n in per and per[n] and len(per[n]) == rounds and all(r > STOP_ANY for r in per[n]):
                stops.append(f"{dist} {kind} {gap} us at {n}: P/V {', '.join(f'{r:.2f}' for r in per[n])} > {STOP_ANY} in every round")

    worst = max(((r, k, n) for k in run for n, r in ratios(run[k])[0].items()), default=None)
    if worst:
        r, (dist, kind, gap), n = worst
        print(f"\nWorst P/V: {r:.2f}, {dist} {kind} {gap / 1000:g} ms at {n:,}.")

    trace = read_trace(sorted(glob.glob(os.path.join(a.run_dir, "r*_trace_*.csv"))))
    base_trace_files = sorted(glob.glob(os.path.join(a.evidence, base_trace_glob)))
    btrace = read_trace(base_trace_files, want_threads=high)
    print(f"\n## (B) Trace cells, mean of the rounds; earlier trace at {high} threads\n")
    print(f"Earlier trace: {', '.join(os.path.relpath(p, a.evidence) for p in base_trace_files) or 'none found'}\n")
    print("| Cell | Gap | ns/elem | Workers | Last start us | Last end us | Earlier ns/elem | Earlier workers | Earlier last start | Earlier last end |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in sorted(trace):
        row, n, gap = key
        c, b = trace[key], btrace.get(key)

        def mv(d, name, nd):
            return fmt(mean(d[name]), nd) if d and d.get(name) else "-"

        print(f"| {row} {n:,} | {gap / 1000:g} ms | {mv(c, 'call', 2)} | {mv(c, 'workers', 1)} | "
              f"{mv(c, 'last_start', 0)} | {mv(c, 'last_end', 0)} | {mv(b, 'call', 2)} | "
              f"{mv(b, 'workers', 1)} | {mv(b, 'last_start', 0)} | {mv(b, 'last_end', 0)} |")

    print("\n## Stop conditions\n")
    if stops:
        for s in stops:
            print(f"- STOP: {s}")
        return 3
    print(f"None: no P/V above {STOP_LARGE} at {STOP_LARGE_FROM:,} or above, none above {STOP_ANY} in every round "
          f"below a {STOP_LONG_GAP_US / 1000:g} ms gap, none above {STOP_LONG} on the mean from it"
          + (" or after any sleep" if a.machine in APPLE_SILICON else "")
          + f", or after any gap where the floor wakes {FEW_HELPERS[0]}-{FEW_HELPERS[-1]} helpers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
