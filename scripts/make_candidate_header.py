#!/usr/bin/env python3
"""Build the step 7 candidate dispatch header from the spaced bundles.

The candidate (PLAN.md, step 7 runbook, "Deriving") is the header that
scripts/derive_threshold_rows.py proposes in its v3.0.0 mode, with the row-cost
section replaced: the cost note says where the costs come from, and each tier's
RowCostTable is scripts/derive_row_costs.py's output for that tier's bundle. The
bundles are the `new=` entries of derive_threshold_rows.TABLES, so a re-captured
machine needs only its TABLES entry changed, then this script run.

usage: make_candidate_header.py [--out PATH] [--check]
  --out PATH  where to write (default: the step 7 candidate under docs/bench-evidence/)
  --check     write nothing; exit 1 if the file at --out differs from what would be written
"""

import argparse
import importlib.util
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "docs/bench-evidence/2026-12-16-step7-table-ab/dispatch_thresholds.h.candidate"
BUNDLES = "data/profiles/dispatcher/"
COST_ORDER = ["kNeon", "kAvx", "kAvx2", "kAvx512"]  # the header's order

OLD_NOTE = re.compile(
    r"// Row costs are VECTORIZED ns per element, back to back\. PROVISIONAL:.*?"
    r"// floor \(every helper\); always give a new row a cost\.\n",
    re.S,
)
NEW_NOTE = (
    "// Row costs are VECTORIZED ns per element, from each tier's step 7 spaced bundle\n"
    "// (strategy_profile --gap-us 2000, the regime the floor sizes helpers for): the\n"
    "// median over the three runs and the sizes 10,000-100,000\n"
    "// (scripts/derive_row_costs.py). A cost of 0 means no floor (every helper);\n"
    "// always give a new row a cost.\n"
)


def load_tables():
    spec = importlib.util.spec_from_file_location("dtr", ROOT / "scripts/derive_threshold_rows.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TABLES


def cost_block(table, bundle):
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts/derive_row_costs.py"), f"{table}={ROOT / BUNDLES / bundle}"],
        check=True, capture_output=True, text=True,
    ).stdout
    m = re.search(r"^// (\S+)\n(// \([^\n]*\)\n)(constexpr RowCostTable \w+ = \{\{\n.*?^\}\};\n)", out, re.S | re.M)
    if not m:
        sys.exit(f"derive_row_costs.py gave no table for {table}:\n{out}")
    return f"// {BUNDLES}{m.group(1)}\n{m.group(2)}{m.group(3)}"


def build():
    tables = load_tables()
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/derive_threshold_rows.py"), "--out", tmp],
            check=True, capture_output=True, text=True,
        )
        header = (pathlib.Path(tmp) / "dispatch_thresholds.h.proposed").read_text()
    header, n = OLD_NOTE.subn(NEW_NOTE, header)
    if n != 1:
        sys.exit("cost note not found in the proposed header")
    for table in COST_ORDER:
        block = re.compile(
            r"^// " + re.escape(BUNDLES) + r"\S+\n// \([^\n]*\)\nconstexpr RowCostTable "
            + table + r"Cost = \{\{\n.*?^\}\};\n",
            re.S | re.M,
        )
        header, n = block.subn(lambda _match, t=table: cost_block(t, tables[t]["new"]), header)
        if n != 1:
            sys.exit(f"{table}Cost block not found in the proposed header")
    return header


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    header = build()
    if args.check:
        same = args.out.exists() and args.out.read_text() == header
        print(f"{args.out}: {'matches' if same else 'DIFFERS'}")
        return 0 if same else 1
    args.out.write_text(header)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
