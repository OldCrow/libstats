#!/usr/bin/env python3
"""Rule on a step 7 table A/B: does each changed row hold under independent spaced timing?

Reads the derivation's rows file (scripts/derive_threshold_rows.py, rows_<table>.txt) and the
table_ab_bench CSVs of one run (tab_old_<p>.csv, tab_new_<p>.csv; scripts/table_ab_run.sh). For
every CHANGE row, the affected sizes are the bench sizes n with min(old, new) <= n < max(old, new)
and n >= the table's fork value (below it PARALLEL does not fork; NEVER counts as past the largest
size). The two tables dispatch those sizes differently.

At each size V is the median forced VECTORIZED over all files (the same code in both binaries)
and P the median forced PARALLEL over the new binary's files only: PARALLEL sizes its helpers from
the header's row cost (elementsPerHelper), which the candidate changes, so forced PARALLEL is not
the same code in the two binaries, and the new binary's is the one that ships. PARALLEL wins when P x margin <= V (margin 1.25, the derivation's rule). The A/B's crossover is the
derivation's sustained one on that data: the smallest size from the fork up where PARALLEL wins
there and at every larger size (NEVER if it does not win at the largest).

  CONFIRM   the A/B crossover is within one bench size of the new value (the derivation's rule 1)
  REFUSE    it is not; the A/B crossover is printed beside the old and new values
  UNTESTED  no affected size at or above the fork

Per row it also prints: how many of the new files' (V, P) pairs agree with the verdict at the
affected sizes (a split pair marks a marginal size), and AUTO under the new table against the
forced strategy the new table means at each affected size (DISPATCH when AUTO is more than 10%
slower: the table is not doing what its value says).

A row whose header comment carries a pass-through marker ("<- BINOMIAL(14)", "pdf/log_pdf <- GAMMA(5)",
read from --header) does not set its own dispatch: the batch call is the named row's, so AUTO follows
that row's value. Such rows are labelled PASS->NAME and take no DISPATCH flag; the forced timings and
the verdict still describe the row's own kernel.

usage: table_ab_judge.py --rows rows_<table>.txt [--header H] [--margin 1.25] tab_old_1.csv ...
"""
import argparse
import csv
import re
import statistics
import sys
from collections import defaultdict

FORKS = {"kAvx512": 8192, "kAvx2": 4096, "kAvx": 4096, "kNeon": 2048}
OPS = {"PDF": "pdf", "LogPDF": "logpdf", "CDF": "cdf"}
NEVER = float("inf")
# Batch calls that forward to another distribution's span overload, so dispatch reads that row, not
# their own (from the code: bernoulli.h, geometric.h, chi_squared.h, erlang.h/.cpp, cauchy.cpp,
# inverse_gamma.cpp). The header's comments mark only some of them.
DELEGATES = {
    ("bernoulli", op): "BINOMIAL" for op in ("PDF", "LogPDF", "CDF")
} | {("geometric", op): "NEGATIVE_BINOMIAL" for op in ("PDF", "LogPDF", "CDF")} | {
    ("chisquared", op): "GAMMA" for op in ("PDF", "LogPDF", "CDF")
} | {("erlang", op): "GAMMA" for op in ("PDF", "LogPDF", "CDF")} | {
    ("inversegamma", "PDF"): "GAMMA", ("inversegamma", "LogPDF"): "GAMMA", ("cauchy", "LogPDF"): "STUDENT_T"}
ROW = re.compile(r"(\w+)\s+(PDF|LogPDF|CDF)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+"
                 r"(KEEP \w+|CHANGE \w+|CHANGE|SKIP \w+)\s+(\S+)\s")


def value(text):
    if text == "NEVER":
        return NEVER
    return int(text[:-1]) * 1000 if text.endswith("k") else int(text)


def fmt(n):
    return "NEVER" if n == NEVER else str(n)


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        first = f.readline()
        table = first.split(":")[0].strip()
        rows = []
        for line in f:
            m = ROW.match(line)
            if m and m.group(7).startswith("CHANGE"):
                rows.append((m.group(1), m.group(2), value(m.group(3)), value(m.group(8)), m.group(4)))
    return table, rows


def pass_through(header, table):
    """{(norm name, op): parent} from the pass-through markers in `table`'s ArchTable."""
    text = open(header, encoding="utf-8").read()
    m = re.search(r"constexpr ArchTable %s\b(.*?)\n\}\};" % table, text, re.S)
    out = {}
    if not m:
        return out
    starts = list(re.finditer(r"/\*\s*([A-Z_0-9]+?)\(\d+\)\s*\*/", m.group(1)))
    for i, r in enumerate(starts):
        block = m.group(1)[r.end():starts[i + 1].start() if i + 1 < len(starts) else None]
        arrow = re.search(r"(pdf/log_pdf\s*)?\u2190\s*([A-Z_]+)\(", block)
        if arrow:
            name = r.group(1).replace("_", "").lower()
            ops = ("PDF", "LogPDF") if arrow.group(1) else ("PDF", "LogPDF", "CDF")
            for op in ops:
                out[(name, op)] = arrow.group(2)
    return out


def norm(dist):
    d = dist.lower()
    return {"negbinomial": "negativebinomial"}.get(d, d)


def load_csvs(paths):
    """{(case, op, n, strategy): {file tag: ns}}; the tag is old_<p> or new_<p>."""
    data = defaultdict(dict)
    gaps = set()
    for path in paths:
        tag = re.sub(r".*tab_(\w+)\.csv$", r"\1", path)
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                data[(r["case"], r["op"], int(r["n"]), r["strategy"])][tag] = float(r["ns_per_element"])
                gaps.add(r.get("gap_us", "?"))
    return data, gaps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--margin", type=float, default=1.25)
    ap.add_argument("--header", help="the candidate header, for pass-through markers")
    ap.add_argument("csvs", nargs="+")
    a = ap.parse_args()

    table, rows = load_rows(a.rows)
    fork = FORKS[table]
    # Delegation is in the code, the same on every tier; a marker missing from one table's comments
    # (kNeon's InverseGamma) is taken from the others.
    passes = dict(DELEGATES)
    for t in (FORKS if a.header else ()):
        passes.update(pass_through(a.header, t))
    data, gaps = load_csvs(a.csvs)
    sizes = sorted({k[2] for k in data})
    tags = sorted({t for v in data.values() for t in v})
    new_tags = [t for t in tags if t.startswith("new")]
    print(f"{table}: {len(rows)} changed rows; files {', '.join(tags)}; gap_us {'/'.join(sorted(gaps))}; "
          f"margin {a.margin:g}; fork {fork}")
    print(f"{'Distribution':16}{'Op':7}{'old':>7}{'new':>7}  {'verdict':9}{'A/B x':>7}  {'pairs':>7}  "
          f"{'AUTO/meant':>11}  sizes (P new / V all; * = disagrees with new)")
    counts = defaultdict(int)
    for dist, op, old, new, _runs in rows:
        key = (dist, OPS[op])

        def med(n, strategy, only=None):
            vals = [v for t, v in data.get(key + (n, strategy), {}).items() if only is None or t in only]
            return statistics.median(vals) if vals else None

        def wins(n):
            v, p = med(n, "vectorized"), med(n, "parallel", new_tags)
            return None if v is None or p is None else p * a.margin <= v

        if not any((key + (n, "vectorized")) in data for n in sizes):
            print(f"{dist:16}{op:7}{fmt(old):>7}{fmt(new):>7}  NO DATA")
            counts["NO DATA"] += 1
            continue
        lo, hi = min(old, new), max(old, new)
        affected = [n for n in sizes if lo <= n < hi and n >= fork]
        if not affected:
            print(f"{dist:16}{op:7}{fmt(old):>7}{fmt(new):>7}  UNTESTED (all affected sizes below the fork)")
            counts["UNTESTED"] += 1
            continue
        cells, agree, pairs, worst_auto = [], 0, 0, 0.0
        for n in affected:
            w = wins(n)
            expect = n >= new
            v, p = med(n, "vectorized"), med(n, "parallel", new_tags)
            if v is None or p is None:
                cells.append(f"{n}:-")
                continue
            cells.append(f"{n}:{p / v:.2f}{'' if w == expect else '*'}")
            for t in new_tags:
                pv, vv = data[key + (n, "parallel")].get(t), data[key + (n, "vectorized")].get(t)
                if pv is not None and vv is not None:
                    pairs += 1
                    agree += (pv * a.margin <= vv) == w
            meant = med(n, "parallel", new_tags) if expect else med(n, "vectorized")
            auto = med(n, "auto", new_tags)
            if meant and auto:
                worst_auto = max(worst_auto, auto / meant)
        # The A/B's own sustained crossover, from the fork up.
        cross = NEVER
        for n in reversed([s for s in sizes if s >= fork]):
            if wins(n):
                cross = n
            else:
                break
        grid = [s for s in sizes if s >= fork] + [NEVER]

        def pos(x):
            return grid.index(x) if x in grid else min(range(len(grid)), key=lambda i: abs(grid[i] - x))

        verdict = "CONFIRM" if abs(pos(cross) - pos(max(new, fork))) <= 1 else "REFUSE"
        counts[verdict] += 1
        parent = passes.get((norm(dist), op))
        flag = f" PASS->{parent}" if parent else (" DISPATCH" if worst_auto > 1.10 else "")
        print(f"{dist:16}{op:7}{fmt(old):>7}{fmt(new):>7}  {verdict:9}{fmt(cross):>7}  {agree:>3}/{pairs:<3}  "
              f"{worst_auto:>10.2f}{flag}  {' '.join(cells)}")
    print("\n" + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())) + f"  total={len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
