#!/usr/bin/env python3
"""Read one machine's step 4.4 check (scripts/step44_run.py) and hold it to the plan's limits.

usage: step44_analyze.py RESULTS_DIR

Prints a Markdown report. A ratio is taken within each pass, and its value is the median over the
passes; it counts as over a limit only if it is so in most passes too. The limits were set before
any run (PLAN.md, "Step 4.4 plan", item 4). The decision is the user's.
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from probe_analyze import QUIET_SPREAD, load, table

BLOCKS_GAIN = 1.10  # F2: blocks are built if they gain more than this at BLOCK_SIZES on K or I
BLOCK_SIZES = (102400, 512000)
OFF_COST = 1.10     # F9: a short first block must bring a row from over this to this or less,
HEAD_LOSS = 1.03    # ... and cost no row more than this
ROW_LOSS = 1.10     # new against old: a cell that loses more is a finding
SLOW_SPACING = 1.15
SLOW_BLOCK = 1.5    # slow-cell test: a 1 ms block or a cell above this multiple of the median


class Ratio:
    """top / bottom, pass by pass."""

    def __init__(self, top, bottom):
        self.values = [a / b for a, b in zip(top, bottom)]
        self.middle = statistics.median(self.values)

    def over(self, limit):
        most = sum(v > limit for v in self.values) * 2 > len(self.values)
        return self.middle > limit and most

    def __str__(self):
        return f"{self.middle:.2f} ({min(self.values):.2f}–{max(self.values):.2f})"


def fraction(part, whole):
    return f"{part} of {whole} ({100 * part / max(1, whole):.1f}%)"


def blocking(cells, official):
    print("## F2: blocks of 1,024 against one call\n")
    print("Above 1, blocks are faster. The last column removes the cost of a public call per block,"
          " which the library's own loop would not pay (an estimate from the two block sizes).\n")
    rows, need, near = [], [], []
    for (case, params, op, n, arm, x), whole in sorted(cells["blocking-new"].items()):
        if arm != "whole" or n not in BLOCK_SIZES:
            continue
        b1024 = cells["blocking-new"][(case, params, op, n, "blocked", 1024)]
        b512 = cells["blocking-new"][(case, params, op, n, "blocked", 512)]
        measured = Ratio(whole, b1024)
        free = [max(2 * a - b, 0.5 * a) for a, b in zip(b1024, b512)]
        estimate = Ratio(whole, free)
        name = f"{case} {op} at {n:,}"
        rows.append((name, f"{statistics.median(whole):.3f}", measured, estimate))
        if measured.over(BLOCKS_GAIN):
            need.append(name)
        elif estimate.over(BLOCKS_GAIN):
            near.append(name)
    table(["Row", "whole, ns", "gain", "gain without the calls"], rows)
    if need:
        print(f"**Over the limit of {BLOCKS_GAIN:.2f}: {', '.join(need)}.** "
              + ("Build the blocks.\n" if official else "This machine does not decide it.\n"))
    else:
        print(f"**No row gains over {BLOCKS_GAIN:.2f}.** Blocks are not needed here.\n")
    if near:
        print(f"Over it in the estimate only, so for the user to weigh: {', '.join(near)}.\n")


def align(cells, official):
    print("## F9: output off a 32-byte boundary\n")
    print("Each against the aligned output; `head` makes a short first call.\n")
    new = cells["align-new"]
    rows, cured, hurt, dear = [], [], [], []
    for (case, params, op, n, arm, x), whole in sorted(new.items()):
        if arm != "whole" or x == 0:
            continue
        aligned = new[(case, params, op, n, "whole", 0)]
        head = new[(case, params, op, n, "head", x)]
        off, fixed, change = Ratio(whole, aligned), Ratio(head, aligned), Ratio(head, whole)
        name = f"{case} {op} at {n:,}, {x} bytes off"
        rows.append((name, off, fixed, change))
        if off.over(OFF_COST):
            dear.append(name)
            if not fixed.over(OFF_COST):
                cured.append(name)
        if change.over(HEAD_LOSS):
            hurt.append(name)
    table(["Row", "off", "off, with head", "head against off"], rows)
    print(f"Over {OFF_COST:.2f} when off: {fraction(len(dear), len(rows))}. Brought to it or below "
          f"by the head: {', '.join(cured) or 'none'}. Slower by over {HEAD_LOSS - 1:.0%} with it: "
          f"{', '.join(hurt) or 'none'}.\n")
    if cured and not hurt:
        print("**The short first block meets its limits.** "
              + ("Build it.\n" if official else "This machine does not decide it.\n"))
    else:
        print("**The short first block does not meet its limits**: no reason to build it here.\n")


def before_after(cells):
    print("## New against old\n")
    print("New time over old, one call, aligned output. Below 1 is a gain.\n")
    rows, lost = [], []
    for mode in ("blocking", "align"):
        old, new = cells[f"{mode}-old"], cells[f"{mode}-new"]
        for key in sorted(new):
            case, _, op, n, arm, x = key
            if arm != "whole" or (mode == "align" and (x != 0 or n != 16384)) or key not in old:
                continue
            ratio = Ratio(new[key], old[key])
            rows.append((f"{case} {op} at {n:,}", f"{statistics.median(old[key]):.3f}",
                         f"{statistics.median(new[key]):.3f}", ratio))
            if ratio.over(ROW_LOSS):
                lost.append(rows[-1][0])
    table(["Row", "old, ns", "new, ns", "new / old"], rows)
    print(f"**Loses more than {ROW_LOSS - 1:.0%}: {', '.join(lost) or 'none'}.**\n")


def spacings(cells):
    print("## F1: each of 32 page spacings\n")
    print(f"Slow: over {SLOW_SPACING:.2f} times the median spacing of its pass. *Steady* spacings are"
          " slow in most passes, *stray* ones in fewer.\n")
    rows = []
    for name in ("old", "new"):
        groups = defaultdict(dict)
        for (case, params, op, n, _, x), passes in cells[f"spacings-{name}"].items():
            groups[(case, op, n, int(params[3:]))][x] = passes
        for (case, op, n, gap), by_spacing in sorted(groups.items()):
            count = min(len(p) for p in by_spacing.values())
            slow = defaultdict(int)
            worst = []
            for i in range(count):
                typical = statistics.median(p[i] for p in by_spacing.values())
                worst.append(max(p[i] for p in by_spacing.values()) / typical)
                for x, p in by_spacing.items():
                    slow[x] += p[i] > SLOW_SPACING * typical
            steady = sum(v * 2 > count for v in slow.values())
            stray = sum(0 < v * 2 <= count for v in slow.values())
            rows.append((name, f"{case} {op} at {n:,}", gap, f"{statistics.median(worst):.2f}",
                         steady, stray))
    table(["Library", "Row", "bytes past", "worst", "steady", "stray"], rows)
    print("The library does not work around F1 (decided 2026-12-28), so this is for the record.\n")


def steadiness(folder, cells):
    print("## Is the run steady?\n")
    rows = []
    for mode, group in sorted(cells.items()):
        if not group or mode.startswith("slowcells"):
            continue
        if mode.startswith("spacings"):
            # A slow spacing depends on the physical pages each pass gets; half a page off does not.
            mode += " (half a page off)"
            group = {key: p for key, p in group.items() if int(key[1][3:]) >= 2048}
        loose = sum((max(p) - min(p)) / statistics.median(p) > QUIET_SPREAD
                    for p in group.values())
        rows.append((mode, len(group), min(len(p) for p in group.values()),
                     fraction(loose, len(group))))
    table(["Mode", "cells", "passes", f"passes differ by over {QUIET_SPREAD:.0%}"], rows)
    for path in sorted((folder / "logs").glob("*_*.txt")):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "stands down" in line or "stood down" in line:
                print(f"- `{path.stem}`: {line.strip()}")
    print()


def slow_cells(folder):
    traces, cells = [], defaultdict(list)
    for path in sorted(folder.glob("slowcells-new_*.csv")):
        trace, blocks, typical, calls = [], 0, 0.0, 0
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            f = line.split(",")
            if f[5] == "trace-all":
                blocks, typical, calls = int(f[6]), float(f[7]), int(f[8])
            elif f[5] == "trace":
                trace.append((float(f[6]) / 1e3, float(f[7])))
            else:
                cells[(f[2], f[5])].append((float(f[7]), float(f[8])))
        if blocks:
            # A block's length in milliseconds is its ns per element times this.
            traces.append((trace, blocks, typical, calls * int(f[4]) / 1e6))
    if not traces:
        return
    print("## Slow cells\n")
    print(f"Slow: over {SLOW_BLOCK:.1f} times the median. First a bare loop without a break, in"
          " blocks of about 1 ms; a spell is a run of slow blocks.\n")
    rows, longest_all = [], 0.0
    for i, (trace, blocks, typical, scale) in enumerate(traces, 1):
        spells, end = [], None
        for at, ns in trace:
            if ns <= SLOW_BLOCK * typical:
                continue
            length = ns * scale
            if end is not None and at - end < 0.5 * typical * scale:
                spells[-1] += length  # starts where the last slow block ended
            else:
                spells.append(length)
            end = at + length
        longest = max(spells, default=0.0)
        longest_all = max(longest_all, longest)
        rows.append((i, blocks, len(spells), f"{sum(spells):.0f}", f"{longest:.0f}"))
    table(["Pass", "blocks", "spells", "slow, ms", "longest, ms"], rows)
    rows = []
    for (length, kind), values in sorted(cells.items()):
        typical = statistics.median(ns for ns, _ in values)
        slow = [v for v in values if v[0] > SLOW_BLOCK * typical]
        whole = sum(low > SLOW_BLOCK * typical for _, low in slow)
        rows.append((length[4:] + " ms", kind, len(values), len(slow), whole))
    table(["Cell", "buffers", "cells", "slow", "slow throughout"], rows)
    fills = longest_all >= 250
    whole_quarter = any(r[0] == "250 ms" and r[4] for r in rows)
    print(f"**The longest spell is {longest_all:.0f} ms.** "
          + ("A slow spell can fill the capture's 0.25 s cell: settle longer cells or a better"
             " retake rule before step 5.\n" if fills or whole_quarter else
             "None filled a 0.25 s cell. A cell *slow throughout* is one the retake rule misses.\n"))


def main():
    folder = Path(sys.argv[1])
    facts = json.loads((folder / "machine.json").read_text(encoding="utf-8"))
    cells = load(folder)
    official = facts["machine"] in ("K", "I")
    print(f"# Step 4.4 check, {facts['machine']} ({facts.get('tier', '?')})\n")
    if facts["smoke"]:
        print("**SMOKE RUN: these numbers mean nothing.**\n")
    if not facts["complete"]:
        print("**INCOMPLETE RUN: not a record.**\n")
    print(f"Old {facts['old']}, new {facts['commit']}; {facts['passes']} passes, "
          f"{facts['started']} to {facts['finished']}. Blocks and the short first block are decided "
          "on K and I.\n")
    if "blocking-new" in cells:
        blocking(cells, official)
    if "align-new" in cells:
        align(cells, official)
    if "blocking-new" in cells or "align-new" in cells:
        before_after(cells)
    if "spacings-new" in cells:
        spacings(cells)
    slow_cells(folder)
    steadiness(folder, cells)


if __name__ == "__main__":
    main()
