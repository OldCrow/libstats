#!/usr/bin/env python3
"""Check that the runs of one capture or A/B saw the same core clock.

Each cell of a strategy_profile CSV (RefStep_ns) or a table_ab_bench CSV (ref_step_ns) carries a
reference-clock sample: ns per step of a fixed dependent chain, so it tracks the calling core's
clock (tools/bench/sustained_timing.h; Standards PERFORMANCE-MEASUREMENT.md, rule 10). Runs on one
machine taken at one clock agree to within noise; a run taken at a lower clock reads slower without
the library having changed.

For each file it prints the median sample and that median against the median over all files; a
file whose median differs by more than --tol ran at another clock state and is flagged (exit 1).
It also counts, for information, the file's cells whose sample differs by more than --tol from the
same cell's median over the files: a stretch of interference, which the derivation's median
over runs absorbs when it falls in one run. Compare files from one machine only.

It also reads each file's clock-pin line (sustained_timing.h, ClockPin), from the tool's log
beside it: logs/<run>.txt for a bundle's strategy_profile_run<i>.csv, logs/<run>.err for
table_ab_run.sh's tab_<run>.csv. A pinned run whose cells stayed off the pinned level after their
retakes in more than --pin-max-off of its pinned cells is flagged; the level must also agree
across files within --tol, and the throughput level must be within --tput-tol (0.5%) of the
lowest file's: each run measures its levels at startup, so a run that starts on a disturbed
machine holds its cells to a disturbed level (K, 2026-12-19: +1.2%; clean runs agree to 0.1%). The count of single-threaded cells that stayed irregular (median call
over 1.10x the fastest and over 0.2 us above it) after their retakes is reported; it flags a run only when --irregular-max
is given, because no threshold is settled yet (PLAN.md, 2026-12-19).

usage: check_run_clock.py [--tol 0.03] FILE.csv ...
       check_run_clock.py --bundle DIR      (strategy_profile_run*.csv in DIR)
"""

import argparse
import csv
import glob
import os
import re
import statistics
import sys

PIN_RE = re.compile(r"clock pin \(end\): (\d+) spinners, level ([0-9.]+) ns/step .*?, (\d+) pinned "
                    r"cells, (\d+) retakes, (\d+) off the level")
OFF_RE = re.compile(r"clock pin \(end\): off; (\d+) single-threaded cells, (\d+) retakes")
IRREGULAR_RE = re.compile(r"clock pin \(end\):.*?(\d+) irregular after")
TPUT_RE = re.compile(r"clock pin \(end\):.*?throughput level ([0-9.]+) ns/step")

COLUMNS = ("RefStep_ns", "ref_step_ns")
KEYS = (("Distribution", "Operation", "BatchSize", "Strategy"), ("case", "op", "n", "strategy"))


def load(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        col = next((c for c in COLUMNS if c in fields), None)
        if col is None:
            return None
        key = next(k for k in KEYS if all(c in fields for c in k))
        return {tuple(r[c] for c in key): float(r[col]) for r in reader if r.get(col)}


def pin_log(path):
    """The tool log beside a CSV, or None."""
    d, base = os.path.split(path)
    stem = os.path.splitext(base)[0]
    for cand in (os.path.join(d, "logs", stem + ".txt"),
                 os.path.join(d, "logs", stem.removeprefix("tab_") + ".err")):
        if os.path.isfile(cand):
            return cand
    return None


def pin_state(path):
    """A dict from the CSV's log line, or None (no log, or no line)."""
    log = pin_log(path)
    if log is None:
        return None
    with open(log, errors="replace") as f:
        text = f.read()
    irr = IRREGULAR_RE.search(text)
    irregular = int(irr[1]) if irr else None  # None: logged before the regularity retake
    tp = TPUT_RE.search(text)
    m = PIN_RE.search(text)
    if m:
        return {"spinners": int(m[1]), "level": float(m[2]), "cells": int(m[3]),
                "retakes": int(m[4]), "off": int(m[5]), "irregular": irregular,
                "tput": float(tp[1]) if tp else None}
    m = OFF_RE.search(text)
    if m:
        return {"spinners": 0, "level": None, "cells": int(m[1]), "retakes": int(m[2]),
                "off": 0, "irregular": irregular, "tput": None}
    if "clock pin (end): off" in text:
        return {"spinners": 0, "level": None, "cells": 0, "retakes": 0, "off": 0,
                "irregular": None, "tput": None}
    return None


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--bundle")
    ap.add_argument("--tol", type=float, default=0.03)
    ap.add_argument("--pin-max-off", type=float, default=0.01)
    ap.add_argument("--tput-tol", type=float, default=0.005)
    ap.add_argument("--irregular-max", type=float, default=None)
    a = ap.parse_args()
    files = list(a.files)
    if a.bundle:
        files += sorted(glob.glob(os.path.join(a.bundle, "strategy_profile_run*.csv")))
    if not files:
        sys.exit("no files")

    data = {}
    for path in files:
        cells = load(path)
        if cells is None:
            print(f"{path}: no reference-clock column (captured before it existed)")
            continue
        data[path] = cells
    if not data:
        return 0

    medians = {p: statistics.median(c.values()) for p, c in data.items()}
    overall = statistics.median(medians.values())
    keys = set.intersection(*(set(c) for c in data.values()))
    cell_med = {k: statistics.median(c[k] for c in data.values()) for k in keys}

    flagged = False
    print(f"reference clock, ns per step (median over all files {overall:.5f}); tolerance {a.tol:.0%}")
    for p, c in data.items():
        rel = medians[p] / overall - 1.0
        off = sum(1 for k in keys if abs(c[k] / cell_med[k] - 1.0) > a.tol)
        bad = abs(rel) > a.tol
        flagged |= bad
        print(f"  {os.path.basename(p)}: {medians[p]:.5f} ({rel:+.1%}); "
              f"{off} of {len(keys)} cells beyond it{'  FLAG' if bad else ''}")
    if len(data) == 1:
        print("  (one file: compared with itself only)")

    pins = {p: pin_state(p) for p in data}
    levels = [s["level"] for s in pins.values() if s and s["level"] is not None]
    tputs = [s["tput"] for s in pins.values() if s and s.get("tput") is not None]
    if any(s is not None for s in pins.values()):
        irr_rule = ("reported only" if a.irregular_max is None
                    else f"at most {a.irregular_max:.0%}")
        print(f"clock pin: after retakes, at most {a.pin_max_off:.0%} of single-threaded cells off "
              f"the level; irregular cells {irr_rule}; throughput level within "
              f"{a.tput_tol:.1%} of the lowest run's")
    for p, st in pins.items():
        name = os.path.basename(p)
        if st is None:
            print(f"  {name}: no clock-pin line (no log, or captured before the pin)")
            continue
        cells = st["cells"]
        off_share = st["off"] / cells if cells else 0.0
        irr = st["irregular"]
        irr_share = irr / cells if cells and irr is not None else 0.0
        bad = off_share > a.pin_max_off or (a.irregular_max is not None
                                            and irr_share > a.irregular_max)
        if st["level"] is not None:
            rel = st["level"] / statistics.median(levels) - 1.0
            bad |= abs(rel) > a.tol
            head = f"{st['spinners']} spinners, level {st['level']:.5f} ({rel:+.1%})"
            if st.get("tput") is not None:
                trel = st["tput"] / min(tputs) - 1.0
                bad |= trel > a.tput_tol
                head += f", throughput level {st['tput']:.5f} ({trel:+.2%})"
        else:
            head = "pin off"
        irr_text = "irregular not logged" if irr is None else f"{irr} irregular ({irr_share:.1%})"
        flagged |= bad
        print(f"  {name}: {head}, {cells} single-threaded cells, {st['retakes']} retakes, "
              f"{st['off']} off the level ({off_share:.1%}), {irr_text}{'  FLAG' if bad else ''}")
    print("FLAGGED: retake the flagged runs" if flagged else "OK: one clock across the runs")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
