#!/usr/bin/env python3
"""Tables for an E2 stage 2 follow-up run (tools/bench/e2_followup_run.sh).

usage: e2_followup_analyze.py <run dir> > <run dir>/tables.md

Sections:
  0. Correctness: rows read, any BitIdentical=0, sleeping gaps over 1.5x the gap asked.
  Wait part (r<k>_<busy|sleep|gbusy|gsleep>_<yield|spin>.csv, trace_*):
  1. Time ÷ the cell's best over every schedule and both waits: geometric mean over the state's
     cells and the worst cell, per schedule and wait.
  2. spin ÷ yield per schedule and state: geometric mean and range over cells.
  3. The tail: the largest P90 ÷ median over the state's cells, per schedule and wait (a caller
     parked for milliseconds shows here before it moves the median).
  4. Traces: per state, rule and wait, the mean over rounds and cells of the first worker's start,
     the join wait, its timeout fraction and p90, the largest single wait, the caller's share and
     the runners.
  E-key part (r<k>_<busy|sleep>_ekey.csv, trace_*_ekey.txt):
  5. Per state: each schedule's time ÷ the cell's best (geometric mean, worst), and for each E
     schedule its time ÷ its plain twin and ÷ the floor-0 rule of its family, with the mean
     EKeyFrac. Expected: after a sleep on Apple silicon the E schedules read as floor 0 and the
     key fires on most calls; after a busy gap they read as their twins and the key does not fire;
     on a machine without efficiency cores every ratio to the twin is 1.
  6. E-key traces (#cpu lines, Apple silicon only): per state and schedule, the mean ERunners,
     CallStartOnE and ElemsOnE.
A cell is (row, size, gap mode, gap); a state is (gap mode, gap) with Gamma CDF kept apart.
"""
import collections
import csv
import glob
import math
import os
import re
import sys

FILE_RE = re.compile(r"^r(\d+)_(busy|sleep|gbusy|gsleep)_(yield|spin|cv|ekey)\.csv$")
TRACE_RE = re.compile(r"^trace_r(\d+)_(busy|sleep|gbusy|gsleep)_(yield|spin|cv|ekey)\.txt$")


def gmean(v):
    v = [x for x in v if x and x > 0]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else float("nan")


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def state_of(row):
    g = int(float(row["Gap_us"]))
    pre = "Gamma " if row["Row"] == "GammaCDF" else ""
    return f"{pre}{row['GapMode']} {g / 1000:g} ms"


def load(d):
    timed = collections.defaultdict(dict)  # (part, state, cell, sched, wait) -> {round: row}
    bad, over, n = [], [], 0
    for f in sorted(glob.glob(os.path.join(d, "r*_*.csv"))):
        m = FILE_RE.match(os.path.basename(f))
        if not m:
            continue
        rnd, wait = int(m.group(1)), m.group(3)
        part = "ekey" if wait == "ekey" else "wait"
        lines = [x for x in open(f, encoding="utf-8").read().splitlines() if x and x[0] != "#"]
        for row in csv.DictReader(lines):
            n += 1
            gap = int(float(row["Gap_us"]))
            cell = (row["Row"], int(row["Size"]), row["GapMode"], gap)
            timed[(part, state_of(row), cell, row["Schedule"], wait)][rnd] = row
            if row["BitIdentical"] != "1":
                bad.append((os.path.basename(f), cell, row["Schedule"]))
            if row["GapMode"] == "sleep" and float(row["GapAchievedUs"]) > 1.5 * gap:
                over.append((os.path.basename(f), cell, row["Schedule"], row["GapAchievedUs"]))
    return timed, bad, over, n


def med(rows):
    return mean([float(r["MedianNsPerElement"]) for r in rows.values()])


def main(d):
    timed, bad, over, n = load(d)
    print(f"# E2 stage 2 follow-up: {os.path.basename(os.path.normpath(d))}\n")
    print("## 0. Correctness\n")
    print(f"- Timed rows read: {n}; BitIdentical=0: {len(bad)}; sleeping gaps over 1.5x: {len(over)}")
    for b in bad[:20]:
        print(f"  - not bit-identical: {b}")
    for o in over[:20]:
        print(f"  - gap over 1.5x: {o}")
    print()

    # ---- wait part
    wk = [k for k in timed if k[0] == "wait"]
    if wk:
        states = sorted({k[1] for k in wk}, key=lambda s: ("Gamma" in s, "sleep" in s, s))
        scheds = sorted({k[3] for k in wk}, key=lambda s: (s != "vec", s))
        waits = sorted({k[4] for k in wk}, key=lambda w: w != "yield")
        best = {}
        for k in wk:
            ck = (k[1], k[2])
            best[ck] = min(best.get(ck, 1e18), med(timed[k]))
        print("## 1. Wait part: time ÷ the cell's best, geomean over the state's cells (worst)\n")
        print("| Schedule | Wait | " + " | ".join(states) + " |")
        print("|---|---|" + "---|" * len(states))
        for s in scheds:
            for w in waits:
                out = []
                for st in states:
                    rs = [med(timed[k]) / best[(st, k[2])] for k in wk
                          if k[1] == st and k[3] == s and k[4] == w]
                    out.append(f"{gmean(rs):.3f} ({max(rs):.2f})" if rs else "—")
                print(f"| `{s}` | {w} | " + " | ".join(out) + " |")
        print()
        if "spin" in waits and "yield" in waits:
            print("## 2. spin ÷ yield per schedule and state: geomean [min–max]\n")
            print("| Schedule | " + " | ".join(states) + " |")
            print("|---|" + "---|" * len(states))
            for s in scheds:
                out = []
                for st in states:
                    rs = []
                    for k in wk:
                        if k[1] == st and k[3] == s and k[4] == "spin":
                            ky = k[:4] + ("yield",)
                            if ky in timed:
                                rs.append(med(timed[k]) / med(timed[ky]))
                    out.append(f"{gmean(rs):.3f} [{min(rs):.2f}–{max(rs):.2f}]" if rs else "—")
                print(f"| `{s}` | " + " | ".join(out) + " |")
            print()
        print("## 3. The tail: largest P90 ÷ median over the state's cells and rounds\n")
        print("| Schedule | Wait | " + " | ".join(states) + " |")
        print("|---|---|" + "---|" * len(states))
        for s in scheds:
            for w in waits:
                out = []
                for st in states:
                    rs = [float(r["P90"]) / float(r["MedianNsPerElement"])
                          for k in wk if k[1] == st and k[3] == s and k[4] == w
                          for r in timed[k].values()]
                    out.append(f"{max(rs):.2f}" if rs else "—")
                print(f"| `{s}` | {w} | " + " | ".join(out) + " |")
        print()
        print("## 4. Wait part traces: mean over rounds and cells\n")
        tr = collections.defaultdict(list)
        for f in sorted(glob.glob(os.path.join(d, "trace_*.txt"))):
            m = TRACE_RE.match(os.path.basename(f))
            if not m or m.group(3) == "ekey":
                continue
            for line in open(f, encoding="utf-8"):
                if not line.startswith("#trace,") or line.startswith("#trace,Row"):
                    continue
                p = line.rstrip("\n").split(",")
                row = {"Row": p[1], "GapMode": m.group(2).replace("g", "") if m.group(2)[0] == "g"
                       else m.group(2), "Gap_us": p[3]}
                st = state_of(row)
                tr[(st, p[5], m.group(3))].append([float(x) for x in p[6:]])
        print("| State | Rule | Wait | First worker µs | Join wait µs | Timeout frac | Wait p90 µs "
              "| Wait max µs | Caller share | Runners |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for (st, rule, w), rows in sorted(tr.items(), key=lambda kv: (
                "Gamma" in kv[0][0], "sleep" in kv[0][0], kv[0][0], kv[0][1], kv[0][2] != "yield")):
            c = list(zip(*rows))
            # columns after Schedule: SubmitUs(0) CallerShare(1) CallerPieceNs(2) WorkerPieceNs(3)
            # FirstWorkerStartUs(4) LastWorkerStartUs(5) LastEndUs(6) LongestPieceUs(7) Runners(8)
            # JoinWaitUs(9) JoinTimeoutFrac(10) JoinWaitP90Us(11) JoinWaitMaxUs(12)
            print(f"| {st} | `{rule}` | {w} | {mean(c[4]):.1f} | {mean(c[9]):.1f} | "
                  f"{mean(c[10]):.3f} | {mean(c[11]):.1f} | {max(c[12]):.1f} | {mean(c[1]):.3f} | "
                  f"{mean(c[8]):.1f} |")
        print()

    # ---- ekey part
    ek = [k for k in timed if k[0] == "ekey"]
    if ek:
        states = sorted({k[1] for k in ek}, key=lambda s: ("sleep" in s, s))
        scheds = sorted({k[3] for k in ek}, key=lambda s: (s != "vec", s))
        best = {}
        for k in ek:
            ck = (k[1], k[2])
            best[ck] = min(best.get(ck, 1e18), med(timed[k]))

        def ratio(st, s, ref):
            rs = []
            for k in ek:
                if k[1] == st and k[3] == s:
                    kr = (k[0], k[1], k[2], ref, k[4])
                    if kr in timed:
                        rs.append(med(timed[k]) / med(timed[kr]))
            return rs

        print("## 5. E-key part: time ÷ the cell's best (worst); E schedules ÷ twin, ÷ floor 0, "
              "EKeyFrac\n")
        print("| Schedule | " + " | ".join(states) + " |")
        print("|---|" + "---|" * len(states))
        for s in scheds:
            out = []
            for st in states:
                rs = [med(timed[k]) / best[(st, k[2])] for k in ek if k[1] == st and k[3] == s]
                cell = f"{gmean(rs):.3f} ({max(rs):.2f})" if rs else "—"
                if s.endswith("E") and rs:
                    twin = ratio(st, s, s[:-1])
                    fam = ratio(st, s, s.split("/")[0])
                    frac = mean([float(r["EKeyFrac"]) for k in ek if k[1] == st and k[3] == s
                                 for r in timed[k].values()])
                    cell += (f"; ÷twin {gmean(twin):.3f} [{min(twin):.2f}–{max(twin):.2f}]"
                             f"; ÷F0 {gmean(fam):.3f}; key {frac:.2f}")
                out.append(cell)
            print(f"| `{s}` | " + " | ".join(out) + " |")
        print()
        cpu = collections.defaultdict(list)
        for f in sorted(glob.glob(os.path.join(d, "trace_*_ekey.txt"))):
            m = TRACE_RE.match(os.path.basename(f))
            for line in open(f, encoding="utf-8"):
                if not line.startswith("#cpu,") or line.startswith("#cpu,Row"):
                    continue
                p = line.rstrip("\n").split(",")
                st = state_of({"Row": p[1], "GapMode": m.group(2), "Gap_us": p[3]})
                # after Schedule: ECpus(0) ElemsOnE(1) CallerElemsOnE(2) PiecesMovedCpu(3)
                # PiecesMovedCluster(4) PNsPerElem(5) ENsPerElem(6) ERunners(7) CallStartOnE(8)
                cpu[(st, p[5])].append([float(x) for x in p[6:]])
        if cpu:
            print("## 6. E-key traces (#cpu): mean ERunners, CallStartOnE, ElemsOnE\n")
            print("| State | Schedule | ERunners | CallStartOnE | ElemsOnE |")
            print("|---|---|---|---|---|")
            for (st, s), rows in sorted(cpu.items(), key=lambda kv: ("sleep" in kv[0][0], kv[0])):
                c = list(zip(*rows))
                print(f"| {st} | `{s}` | {mean(c[7]):.1f} | {mean(c[8]):.3f} | {mean(c[1]):.3f} |")
            print()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
