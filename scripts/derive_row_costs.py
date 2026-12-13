#!/usr/bin/env python3
"""Derive the per-tier row costs of include/libstats/core/dispatch_thresholds.h.

A row's cost is its VECTORIZED time per element: the median, over a dispatcher
bundle's strategy_profile_run*.csv files and the batch sizes from --min-size to
--max-size, of MedianTime_us / BatchSize, in ns. The pool divides the wake floor by
it to size a PARALLEL batch's helpers (kWakeFloorNs, RowCostTable).

The v3.0.0 costs come from the spaced bundles (step 7 of PLAN.md's pool design,
decided 2026-12-13): the pool sizes helpers for a batch that arrives after a gap,
which is what a spaced bundle (Gap_us > 0) times. A back-to-back bundle (Gap_us 0)
times the same calls with warmer caches. The bundle's gap is printed with its table.

usage: derive_row_costs.py <table>=<bundle dir> [...]
  e.g. kAvx512=data/profiles/dispatcher/<stamp>_windows-x86_64_..._sha-164cbce
Prints one `constexpr RowCostTable <table>Cost` definition per argument, to paste
over the one in the header.
"""
import argparse, csv, glob, os, re, statistics, sys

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
OPS = ["PDF", "LogPDF", "CDF"]


def costs(bundle, lo, hi):
    """{(row, op): [ns per element, ...]} over the bundle's runs and the sizes in [lo, hi]."""
    runs = sorted(glob.glob(os.path.join(bundle, "strategy_profile_run*.csv")))
    if not runs:
        sys.exit(f"no strategy_profile_run*.csv in {bundle}")
    out = {}
    gaps = set()
    for path in runs:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                gaps.add(float(r.get("Gap_us") or 0))  # no column: before --gap-us, back to back
                n = int(r["BatchSize"])
                if r["Strategy"] == "VECTORIZED" and lo <= n <= hi:
                    out.setdefault((r["Distribution"], r["Operation"]), []).append(
                        float(r["MedianTime_us"]) * 1e3 / n)
    return out, len(runs), gaps


def fmt(x):
    return f"{x:.3g}" if x < 100 else f"{x:.0f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tables", nargs="+", metavar="table=bundle")
    ap.add_argument("--min-size", type=int, default=10000)
    ap.add_argument("--max-size", type=int, default=100000)
    args = ap.parse_args()
    for spec in args.tables:
        table, _, bundle = spec.partition("=")
        if not re.fullmatch(r"k[A-Za-z0-9]+", table) or not bundle:
            sys.exit(f"want <table>=<bundle dir>, not {spec}")
        data, nruns, gaps = costs(bundle, args.min_size, args.max_size)
        name = os.path.basename(os.path.normpath(bundle))
        print(f"// {name}")
        gap = "/".join(f"{g:g}" for g in sorted(gaps))
        print(f"// ({nruns} runs, sizes {args.min_size}-{args.max_size}, gap {gap} us; "
              f"scripts/derive_row_costs.py)")
        print(f"constexpr RowCostTable {table}Cost = {{{{")
        for i, (enum, row) in enumerate(ROWS):
            vals = []
            for op in OPS:
                v = data.get((row, op))
                if not v:
                    sys.exit(f"{bundle}: no VECTORIZED rows for {row} {op}")
                vals.append(fmt(statistics.median(v)))
            label = f"/* {enum}({i})"
            print(f"    {label:<28}*/ {{{', '.join(vals)}}},")
        print("}};\n")


if __name__ == "__main__":
    main()
