"""Which cells ran on an efficiency core? M1: the reference step is ~1.68 ns on a performance core
and ~2.46 ns on an efficiency core. macOS has no hard affinity, so a whole cell can land on one, and
the bench's retake rule (median against fastest call) does not see it.
usage: core_class.py RESULTS_DIR      report only; changes nothing"""
import collections, csv, glob, statistics, sys
print("file                cells  ref median  not-P cells  ns/cell-median: P, not-P")
allc = collections.defaultdict(list)
files = sorted(glob.glob(sys.argv[1] + "/*.csv"))
for f in files:
    rows = list(csv.DictReader(open(f)))
    for r in rows:
        r["f"] = f; r["ref"] = float(r["ref_step_ns"]); r["slow"] = r["ref"] > 1.95
        allc[(f.rsplit("/", 1)[1].rsplit("_", 1)[0],) + tuple(r[c] for c in ("case", "params", "op", "n", "arm"))].append(r)
med = {k: statistics.median(float(r["ns"]) for r in v) for k, v in allc.items()}
for f in files:
    p, e = [], []
    refs = []
    for k, v in allc.items():
        for r in v:
            if r["f"] == f:
                refs.append(r["ref"]); (e if r["slow"] else p).append(float(r["ns"]) / med[k])
    name = f.rsplit("/", 1)[1]
    print(f"{name:18} {len(refs):6}  {statistics.median(refs):8.3f}  {len(e):6} ({100*len(e)/len(refs):.1f}%)  "
          f"{statistics.median(p):.2f}, {statistics.median(e) if e else float('nan'):.2f}")
