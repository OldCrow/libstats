#!/usr/bin/env python3
"""Compare the accuracy_sweep CSVs of two builds, every row and every bit.

usage: compare_sweeps.py <old dir> <new dir> [--isa NAME]

Each directory holds fixed.csv and offgrid.csv (scripts/sweep_ab.sh writes them). Only the banner
line with the commit and the date may differ; the other comment lines carry data and are compared.
Prints one line per sweep, with a hash of the compared rows, and the first rows that moved.
Exit 0 when nothing moved, 1 otherwise.
"""

import argparse
import hashlib
import re
import sys
from pathlib import Path

MIN_ROWS = 5000  # a truncated or empty sweep must not pass


def load(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    banner = next((line for line in lines if line.startswith("# commit=")), "")
    return banner, [line for line in lines if line and not line.startswith("# commit=")]


def main():
    parser = argparse.ArgumentParser(description="Compare the accuracy_sweep CSVs of two builds.")
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--isa", help="fail unless both sweeps report this tier")
    args = parser.parse_args()

    failed = False
    for name in ("fixed.csv", "offgrid.csv"):
        try:
            old_banner, old = load(args.old / name)
            new_banner, new = load(args.new / name)
        except OSError as error:
            print(f"FAIL {name}: {error}")
            failed = True
            continue
        moved = [(a, b) for a, b in zip(old, new) if a != b]
        problems = []
        if moved or len(old) != len(new):
            problems.append(f"{len(moved)} rows moved; {len(old)} old and {len(new)} new rows")
        if len(new) < MIN_ROWS:
            problems.append(f"only {len(new)} rows")
        if old_banner == new_banner:
            problems.append("both sweeps carry the same commit")
        for banner in (old_banner, new_banner):
            match = re.search(r"isa=(\S+)", banner)
            if args.isa and (match is None or match.group(1) != args.isa):
                problems.append(f"tier is not {args.isa}: {banner}")
        digest = hashlib.sha256("\n".join(new).encode()).hexdigest()[:12]
        if problems:
            print(f"FAIL {name}: " + "; ".join(problems))
            failed = True
        else:
            print(f"SAME {name}: {len(new)} rows bit-identical, sha256 {digest}")
        for a, b in moved[:5]:
            print(f"  old {a}\n  new {b}")
        print(f"  {old_banner}\n  {new_banner}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
