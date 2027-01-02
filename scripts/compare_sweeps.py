#!/usr/bin/env python3
"""Compare the accuracy_sweep CSVs of two builds, every row and every bit.

usage: compare_sweeps.py <old dir> <new dir> [--isa NAME] [--expect FILE | --list]

Each directory holds fixed.csv and offgrid.csv (scripts/sweep_ab.sh writes them). Only the banner
line with the commit and the date may differ; the other comment lines carry data and are compared.
Prints one line per sweep, with a hash of the new rows, and the first rows that moved.
Exit 0 when nothing moved, 1 otherwise.

Two NaNs that differ in sign or payload are the same result, but they can show that other code now
sets the NaN, so they are reported:
  NaN in the input     the NaN was passed on: counted per distribution, method and column. No failure.
  no NaN in the input  the library made the NaN, and now takes another path to it: a failure.
A NaN against a number is a moved row like any other. Compare builds from one machine only: an
invalid operation gives a negative NaN on x86 and a positive one on ARM.

For two commits that differ on purpose: --expect FILE names what may move, one
"sweep <distribution> <method>", the same with " x", or "bits <case> <method>" a line, and only a
move it does not name fails. " x" is a row whose input moved: the sweeps evaluate at quantiles, so a
changed quantile moves the next rows' x, and their results cannot be compared. So bits.txt is read
too (tools/bench/batch_bits.cpp): its inputs are fixed, and it covers those methods. The moved rows of
each sweep go to <new dir>/moved-*.csv, for accuracy_vs_mpmath.py. --list prints such a file from this
run.
"""

import argparse
import hashlib
import re
import sys
from collections import Counter
from pathlib import Path

MIN_ROWS = 5000  # a truncated or empty sweep must not pass
SHOWN = 5        # rows printed of each kind of failure
COLUMNS = ["dist", "method", "p1", "p2", "x", "scalar", "batch"]
INPUTS, RESULTS = slice(2, 5), (5, 6)


def load(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    banner = next((line for line in lines if line.startswith("# commit=")), "")
    return banner, [line for line in lines if line and not line.startswith("# commit=")]


def is_nan(field):
    if not re.fullmatch(r"0x[0-9a-f]{16}", field):
        return False
    return int(field, 16) & (2**63 - 1) > 0x7FF0000000000000


def nan_changes(old, new):
    """The result columns of a row that differ, if both hold a NaN in each; otherwise None."""
    a, b = old.split(","), new.split(",")
    if old.startswith("#") or len(a) != len(COLUMNS) or len(b) != len(COLUMNS):
        return None
    changed = [i for i in range(len(COLUMNS)) if a[i] != b[i]]
    if all(i in RESULTS and is_nan(a[i]) and is_nan(b[i]) for i in changed):
        return [(a[0], a[1], COLUMNS[i], a[i], b[i]) for i in changed]
    return None


def read_expected(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def bits_moved(old_dir, new_dir):
    """The batch_bits hashes that differ, as a count per "bits <case> <method>"; and the total."""
    def hashes(folder):
        out = {}
        for line in (folder / "bits.txt").read_text(encoding="utf-8").splitlines():
            key, value = line.rsplit(",", 1)
            out[key] = value
        return out

    old, new = hashes(old_dir), hashes(new_dir)
    if old.keys() != new.keys():
        return None, len(new)
    moved = Counter()
    for key in new:
        if old[key] != new[key]:
            case, method, _, _ = key.rsplit(",", 3)  # a case's own parameters hold commas
            moved[f"bits {case.removesuffix('/edge')} {method}"] += 1
    return moved, len(new)


def sweep_key(old, new):
    a, b = old.split(","), new.split(",")
    return f"sweep {b[0]} {b[1]}" + (" x" if a[2:5] != b[2:5] else "")


def compare(old, new):
    """Rows that moved, rows where the library made another NaN, and counts of NaNs passed on."""
    moved, made, passed_on = [], [], Counter()
    for a, b in zip(old, new):
        if a == b:
            continue
        changes = nan_changes(a, b)
        if changes is None:
            moved.append((a, b))
        elif any(is_nan(field) for field in a.split(",")[INPUTS]):
            passed_on.update(changes)
        else:
            made.append((a, b))
    return moved, made, passed_on


def main():
    parser = argparse.ArgumentParser(description="Compare the accuracy_sweep CSVs of two builds.")
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--isa", help="fail unless both sweeps report this tier")
    parser.add_argument("--expect", type=Path, help="the moves that are intended")
    parser.add_argument("--list", action="store_true", help="print this run's moves and stop")
    args = parser.parse_args()
    if args.list:
        hashes, _ = bits_moved(args.old, args.new)
        if hashes is None:
            sys.exit("bits.txt: the two builds hash different calls")
        names = set(hashes)
        for name in ("fixed.csv", "offgrid.csv"):
            moved = compare(load(args.old / name)[1], load(args.new / name)[1])[0]
            names.update(sweep_key(a, b) for a, b in moved)
        print("\n".join(sorted(names)))
        return
    expected = read_expected(args.expect) if args.expect else set()
    seen = set()

    failed = False
    for name in ("fixed.csv", "offgrid.csv"):
        try:
            old_banner, old = load(args.old / name)
            new_banner, new = load(args.new / name)
        except OSError as error:
            print(f"FAIL {name}: {error}")
            failed = True
            continue
        moved, made, passed_on = compare(old, new)
        problems = []
        intended = Counter()
        if args.expect:
            rows = [line for line in new if line.startswith(("#", "dist,"))] + [b for _, b in moved]
            (args.new / f"moved-{name}").write_text("\n".join([new_banner, *rows]) + "\n",
                                                    encoding="utf-8", newline="\n")
            keys = [sweep_key(a, b) for a, b in moved]
            intended.update(key for key in keys if key in expected)
            moved = [row for row, key in zip(moved, keys) if key not in expected]
            seen |= set(intended)
        if moved or len(old) != len(new):
            problems.append(f"{len(moved)} rows moved; {len(old)} old and {len(new)} new rows")
        if made:
            problems.append(f"{len(made)} rows hold another NaN, from an input that is not NaN")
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
            same = "bit-identical"
            if passed_on:
                same = f"equal, but {sum(passed_on.values())} NaN results changed sign or payload"
            if intended:
                same = f"as expected: {sum(intended.values())} moved, all of them listed"
            print(f"SAME {name}: {len(new)} rows {same}, sha256 {digest}")
        for key, count in sorted(intended.items()):
            print(f"  expected: {key.removeprefix('sweep ')}, {count} rows")
        for a, b in made[:SHOWN] + moved[:SHOWN]:
            print(f"  old {a}\n  new {b}")
        for (dist, method, column, a, b), count in sorted(passed_on.items()):
            print(f"  note: NaN input, {dist} {method} {column}: {a} -> {b}, {count} rows")
        print(f"  {old_banner}\n  {new_banner}")
    if args.expect:
        moved, total = bits_moved(args.old, args.new)
        unlisted = None if moved is None else {k: n for k, n in moved.items() if k not in expected}
        if moved is None or unlisted or total < MIN_ROWS:
            print(f"FAIL bits.txt: {total} hashes; "
                  + ("the two builds hash different calls" if moved is None
                     else f"{sum(unlisted.values())} moved that are not listed"))
            for key, count in sorted((unlisted or {}).items()):
                print(f"  not listed: {key.removeprefix('bits ')}, {count} hashes")
            failed = True
        else:
            print(f"SAME bits.txt: {total} hashes as expected: {sum(moved.values())} moved, "
                  "all of them listed")
        seen |= set(moved or ())
        for key in sorted(expected - seen):
            print(f"  note: listed, but did not move here: {key}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
