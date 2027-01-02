#!/usr/bin/env python3
"""Sustained-crossover analysis of a dispatcher capture (#146): where PARALLEL overtakes VECTORIZED.

AUTO does not use the crossovers since v3.0.0: it goes parallel by work (scripts/PROFILING_METHOD.md).
They remain a check on it, and the reading of every capture before v3.0.0.

Input: `strategy_profile --large -o <csv>` files (columns Distribution,
Operation, BatchSize, Strategy, MedianTime_us), normally the three quiet runs
of one bundle. Python 3 standard library only.

Method (scripts/PROFILING_METHOD.md, "Reading crossovers"):

  * Per run, the SUSTAINED V->P crossover of a (distribution, op) is the
    smallest grid size where PARALLEL beats VECTORIZED at that size AND at
    every larger grid size; NEVER if there is none. (Not the first-crossing
    heuristic, which reports 64-element noise ties.)
  * Margin (gate (6)(d), 2026-12-12): from v3.0.0's capture PARALLEL beats
    VECTORIZED only when PARALLEL x 1.25 <= VECTORIZED, on bundles taken with
    `strategy_profile --spaced` (2 ms). `--margin 1` is the earlier rule
    (PARALLEL < VECTORIZED), which reproduces every table derived before it.
  * Candidate across runs: the median, or the max (conservative) when
    max/min > 2. NEVER counts as infinity, so a NEVER run forces NEVER
    whenever it is the median or the spread rule applies. With an even run
    count the median is the upper middle value (conservative).
  * Resolution floor. A crossover at the smallest grid size (64) is a noise
    artifact: timing resolution floors at ~0.1-0.2 us. A run whose sustained
    crossover sits there is flagged `floor-run` and enters the candidate at the
    floor, where the 2x rule lets any larger run win as max. A candidate that
    equals the floor is flagged `floor`: unresolved, not a measured crossover.

Usage:
  analyze_crossovers.py --bundle DIR [--margin 1.25]
  analyze_crossovers.py run1.csv run2.csv run3.csv [--margin 1.25]
  analyze_crossovers.py --self-test
"""
import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

NEVER = "NEVER"
INF = float("inf")
OPS = ["PDF", "LogPDF", "CDF"]
SPREAD_LIMIT = 2.0
MARGIN = 1.25  # gate (6)(d), user 2026-12-12: PARALLEL must be 1.25x faster
FLOOR = 64


def gap_us(path):
    """The capture's gap after each call (the CSV's Gap_us column, spaced-v1); 0 for a back-to-back
    capture or a CSV from before the column existed."""
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            return float(row.get("Gap_us") or 0.0)
    return 0.0


def load(path, column="MedianTime_us"):
    """-> {(dist, op): {size: {strategy: time_us}}}, from the CSV's `column`"""
    d = defaultdict(lambda: defaultdict(dict))
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d[(row["Distribution"], row["Operation"])][int(row["BatchSize"])][
                row["Strategy"]] = float(row[column])
    return d


def has_minima(paths):
    """Whether every CSV carries MinTime_us (added 2026-11-22, #320)."""
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            if "MinTime_us" not in (csv.DictReader(f).fieldnames or []):
                return False
    return True


def parallel_wins(vectorized, parallel, margin=1.0):
    """PARALLEL wins a cell: PARALLEL x margin <= VECTORIZED. At margin 1 a tie is not a win (the
    rule every table up to v3.0.0's capture was derived with)."""
    if margin > 1.0:
        return parallel * margin <= vectorized
    return parallel < vectorized


def sustained(sizes_map, margin=1.0):
    """Smallest size where PARALLEL wins (parallel_wins) at it and every larger size."""
    result = NEVER
    for s in sorted(sizes_map, reverse=True):
        m = sizes_map[s]
        if "PARALLEL" in m and "VECTORIZED" in m and parallel_wins(m["VECTORIZED"], m["PARALLEL"], margin):
            result = s
        else:
            break
    return result


def candidate(values):
    """Median of runs, or max when max/min > 2 (NEVER = inf). -> int | NEVER"""
    v = sorted(INF if x == NEVER else x for x in values)
    lo, hi = v[0], v[-1]
    if hi == INF or hi / lo > SPREAD_LIMIT:
        pick = hi
    else:
        pick = v[len(v) // 2]
    return NEVER if pick == INF else int(max(pick, FLOOR))


def analyze(runs, margin=1.0):
    """-> (rows, grid); rows = [(dist, op, per_run_values, candidate)]"""
    grid = sorted({s for r in runs for k in r for s in r[k]})
    dists = sorted({k[0] for r in runs for k in r})
    rows = []
    for dist in dists:
        for op in OPS:
            vals = [sustained(r[(dist, op)], margin) if (dist, op) in r else None for r in runs]
            if all(v is None for v in vals):
                continue
            present = [v for v in vals if v is not None]
            rows.append((dist, op, vals, candidate(present)))
    return rows, grid


def render(rows, grid, nruns):
    out = ["%-18s%-8s" % ("Distribution", "Op") + "".join("%10s" % ("run%d" % (i + 1)) for i in range(nruns))
           + "%11s" % "candidate"]
    floor = grid[0]
    for dist, op, vals, cand in rows:
        line = "%-18s%-8s" % (dist, op) + "".join("%10s" % ("-" if v is None else v) for v in vals)
        line += "%11s" % cand
        notes = []
        if any(v == floor for v in vals):
            notes.append("floor-run")
        if cand == floor:
            notes.append("floor")
        out.append((line + "  " + " ".join(notes)).rstrip())
    return "\n".join(out)


def moved_by_minima(rows, min_rows):
    """Rows whose candidate from the cells' minima is more than SPREAD_LIMIT away from the one from
    their medians: interference, or a real spread, decides that row.
    -> [(dist, op, by_median, by_min)]"""
    by_min = {(d, o): c for d, o, _, c in min_rows}
    out = []
    for dist, op, _, cand in rows:
        other = by_min.get((dist, op))
        if other is None or other == cand:
            continue
        a, b = (INF if x == NEVER else x for x in (cand, other))
        if max(a, b) == INF or max(a, b) / min(a, b) > SPREAD_LIMIT:
            out.append((dist, op, cand, other))
    return out


def self_test():
    def mk(**per_size):
        # keys "sN" -> size N; values (VECTORIZED, PARALLEL) times
        return {int(k[1:]): {"VECTORIZED": v, "PARALLEL": p} for k, (v, p) in per_size.items()}

    # sustained: transient early win must not count; suffix start wins
    assert sustained(mk(s64=(1, 0.5), s128=(1, 2), s256=(1, 2), s512=(2, 1), s1024=(3, 1))) == 512
    # win at every size -> smallest grid size
    assert sustained(mk(s64=(2, 1), s128=(2, 1))) == 64
    # NEVER: parallel loses at the largest size
    assert sustained(mk(s64=(2, 1), s128=(1, 2))) == NEVER
    # ties do not count as a win
    assert sustained(mk(s64=(1, 1), s128=(2, 1))) == 128
    # margin: PARALLEL must be 1.25x faster; exactly 1.25x counts, 1.24x does not
    assert sustained(mk(s64=(1.2, 1), s128=(2, 1), s256=(5, 4))) == 64
    assert sustained(mk(s64=(1.2, 1), s128=(2, 1), s256=(5, 4)), MARGIN) == 128
    assert sustained(mk(s64=(2, 1), s128=(1.2, 1)), MARGIN) == NEVER
    assert sustained(mk(s64=(1.24, 1), s128=(1.25, 1)), MARGIN) == 128
    assert sustained(mk(s64=(1, 1), s128=(2, 1)), 1.0) == 128  # margin 1 keeps the strict rule
    # candidate: median when within 2x, max when beyond, NEVER = inf
    assert candidate([4096, 2048, 4096]) == 4096
    assert candidate([1000, 1500, 2000]) == 1500
    assert candidate([1000, 1500, 2001]) == 2001
    assert candidate([1000, 3000, 1500]) == 3000
    assert candidate([NEVER, NEVER, NEVER]) == NEVER
    assert candidate([4096, NEVER, 4096]) == NEVER
    assert candidate([NEVER, NEVER, 4096]) == NEVER
    # clamp: floor sample is flagged; 64 vs 4096 spread picks max; all-floor stays 64
    assert candidate([64, 64, 4096]) == 4096
    assert candidate([64, 64, 64]) == 64
    assert candidate([64, 96, 80]) == 80  # never below the floor either way
    assert candidate([10, 10, 10]) == FLOOR
    grid = [64, 128, 256, 512]
    # medians against minima: more than 2x apart, or NEVER on one side only
    med = [("A", "PDF", [], 4096), ("B", "PDF", [], 4096), ("C", "PDF", [], NEVER), ("D", "PDF", [], NEVER)]
    low = [("A", "PDF", [], 2048), ("B", "PDF", [], 1024), ("C", "PDF", [], 4096), ("D", "PDF", [], NEVER)]
    assert moved_by_minima(med, low) == [("B", "PDF", 4096, 1024), ("C", "PDF", NEVER, 4096)]
    # end to end render on synthetic rows
    rows = [("X", "PDF", [128, 256, 128], candidate([128, 256, 128]))]
    assert rows[0][3] == 128
    assert "floor" in render([("Y", "CDF", [64, 64, 64], 64)], grid, 3)
    print("self-test: ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="*", help="strategy_profile --large CSVs (one per run)")
    ap.add_argument("--bundle", help="bundle dir; reads strategy_profile_run*.csv")
    ap.add_argument("--margin", type=float, default=MARGIN,
                    help="PARALLEL wins when PARALLEL x margin <= VECTORIZED (default %(default)s; 1 = the earlier strict rule)")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    files = list(a.csv)
    if a.bundle:
        files += sorted(glob.glob(os.path.join(a.bundle, "strategy_profile_run*.csv")))
    if not files:
        ap.error("give CSV files or --bundle DIR")
    if a.margin < 1.0:
        ap.error("--margin must be at least 1")
    gaps = sorted({gap_us(p) for p in files})
    if a.margin > 1.0 and gaps == [0.0]:
        print("warning: back-to-back capture (no Gap_us); the margin is meant for --spaced bundles", file=sys.stderr)
    runs = [load(p) for p in files]
    for path, run in zip(files, runs):
        if not any("PARALLEL" in cell for sizes in run.values() for cell in sizes.values()):
            sys.exit("%s: no PARALLEL cells, so no crossover (capture with --strategies VECTORIZED,PARALLEL)" % path)
    rows, grid = analyze(runs, a.margin)
    print("margin %g; capture gap %s us" % (a.margin, "/".join("%g" % g for g in gaps)))
    print(render(rows, grid, len(runs)))
    moved = moved_by_minima(rows, analyze([load(p, "MinTime_us") for p in files], a.margin)[0]) if has_minima(files) else None
    if moved is None:
        print("\nminima: not in this capture")
    else:
        print("\n%d of %d rows move by more than %gx when read from minima instead of medians:" % (len(moved), len(rows), SPREAD_LIMIT))
        for dist, op, by_median, by_min in moved:
            print("  %-18s%-8s median %-8s min %s" % (dist, op, by_median, by_min))


if __name__ == "__main__":
    main()
