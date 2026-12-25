#!/usr/bin/env python3
"""Read one machine's placement-probe results (scripts/probe_run.py) and answer each probe's question.

usage: probe_analyze.py RESULTS_DIR

Prints a Markdown report. A cell's value is the median over the passes of its median ns per element.
The limits below were set before any run (PLAN.md, "Probe runbook"). A verdict describes this
machine only; the decision is the user's.
"""

import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SLOW_OFFSET = 1.15   # P1, P4: slow above this multiple of the control or the median position
MATTERS = 1.10       # P2, P3, P5, P7, F9: a ratio beyond this is an effect
QUIET_SPREAD = 0.10  # a cell whose passes differ by more than this is unsteady
COST_BAND = 2.0      # #353: a cost beyond this factor of the profiled one would misplace dispatch


def load(folder):
    """{mode: {(case, params, op, n, arm, x): [ns of each pass]}}"""
    cells = defaultdict(lambda: defaultdict(list))
    for path in sorted(folder.glob("*.csv")):
        mode = re.sub(r"_\d+$", "", path.stem)
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                key = (row["case"], row["params"], row["op"], int(row["n"]), row["arm"],
                       int(row["x"]))
                cells[mode][key].append(float(row["ns"]))
    return cells


def middle(values):
    return statistics.median(values)


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(v) for v in row) + " |")
    print()


def sweeps(cells):
    """Groups a mode's cells into sweeps over x: {(case, params, op, n, arm): {x: passes}}"""
    grouped = defaultdict(dict)
    for (case, params, op, n, arm, x), passes in cells.items():
        grouped[(case, params, op, n, arm)][x] = passes
    return grouped


def slow_positions(sweep):
    """(typical ns, {x: ratio}) for positions slow in the median and in most passes."""
    typical = middle([middle(p) for p in sweep.values()])
    slow = {}
    for x, passes in sweep.items():
        if middle(passes) > SLOW_OFFSET * typical and sum(
                v > SLOW_OFFSET * typical for v in passes) * 2 > len(passes):
            slow[x] = middle(passes) / typical
    return typical, slow


def alias(cells):
    print("## P1: output a little past the input, modulo 4 KiB (F1, F9)\n")
    rows, worst = [], defaultdict(lambda: 1.0)
    far_typical = {}
    for (case, params, _, _, arm), sweep in sorted(sweeps(cells).items()):
        # Each offset near an alias against the one half a page on: same alignment, no alias.
        slow, far = {}, []
        for x in sweep:
            near_alias = x <= 1024 or x >= 4000
            control = (x + 2048) % 4096
            if not near_alias or control not in sweep:
                continue
            far.append(middle(sweep[control]))
            ratios = [a / b for a, b in zip(sweep[x], sweep[control])]
            if middle(ratios) > SLOW_OFFSET and sum(
                    r > SLOW_OFFSET for r in ratios) * 2 > len(ratios):
                slow[x] = middle(ratios)
        # For F9, only outputs that share the input's position in a cache line.
        far_typical[(case, params, arm)] = middle(
            [middle(p) for x, p in sweep.items() if x % 64 == 0 and 1024 < x < 4000])
        kind = arm if case.startswith("loop-") else "library"
        worst[kind] = max([worst[kind], *slow.values()])
        rows.append([case, params, arm, f"{middle(far):.3f}", f"{max(far) / min(far):.2f}×",
                     ", ".join(map(str, sorted(slow))) or "none",
                     f"{max(slow.values()):.2f}×" if slow else ""])
    table(["case", "input alignment", "walk", "ns away from an alias",
           "misalignment alone, worst ÷ best", "slow offsets (bytes)", "worst"], rows)
    exposed = worst["library"] > 1 or worst["forward"] > 1
    print(f"**F1 {'holds' if exposed else 'does not show'} here**: worst library kernel "
          f"{worst['library']:.2f}×, worst forward loop {worst['forward']:.2f}×, backward "
          f"{worst['backward']:.2f}×, through a stack block {worst['buffered']:.2f}×. 1.00× means "
          "no slow offset.")
    ratios = {(c, a): far_typical[(c, "shift16", a)] / far_typical[(c, "shift0", a)]
              for (c, s, a) in far_typical if s == "shift16" and (c, "shift0", a) in far_typical}
    if ratios:
        (case, arm), ratio = max(ratios.items(), key=lambda item: item[1])
        library = max((r for (c, a), r in ratios.items() if a == "library"), default=1.0)
        print(f"**F9 {'matters' if library > MATTERS else 'does not matter'} for the library's "
              f"kernels here**: an input and output both 16 bytes off a cache line cost them at most {library:.2f}×; "
              f"the worst of all is {case} {arm} at {ratio:.2f}×.\n")


def pages(cells):
    print("## P1 at the worst page spacing, by batch size (F1)\n")
    grouped = sweeps(cells)
    rows, worst = [], defaultdict(lambda: (1.0, ""))
    for (case, params, op, n, arm), sweep in sorted(grouped.items()):
        if arm.endswith("-control"):
            continue
        control = grouped[(case, params, op, n, arm + "-control")]
        slow = {}
        for x, passes in sweep.items():
            ratios = [a / b for a, b in zip(passes, control[x])]
            if middle(ratios) > SLOW_OFFSET and sum(
                    r > SLOW_OFFSET for r in ratios) * 2 > len(ratios):
                slow[x] = middle(ratios)
        for x, ratio in slow.items():
            worst[arm] = max(worst[arm], (ratio, f"{case} {op}, n {n}, {params}, {x} bytes past"))
        rows.append([case, params, n, arm, f"{middle([middle(c) for c in control.values()]):.3f}",
                     ", ".join(map(str, sorted(slow))) or "none",
                     f"{max(slow.values()):.2f}×" if slow else ""])
    table(["case", "input alignment", "n", "walk", "ns half a page away", "slow offsets (bytes)",
           "worst"], rows)
    library, where = worst["library"]
    print(f"**F1 {'holds' if library > 1 else 'does not show'} for the library's kernels at the "
          f"worst of 32 page spacings**: {library:.2f}×{f' ({where})' if where else ''}; bare loops: "
          f"forward {worst['forward'][0]:.2f}×, backward {worst['backward'][0]:.2f}×, through a "
          f"stack block {worst['buffered'][0]:.2f}× (the block against the output only: its page "
          "against the input's is not varied). An ordinary buffer pair meets that spacing by "
          "chance.\n")


def blocking(cells):
    print("## P2: one long VECTORIZED call against blocks (F2)\n")
    rows, gains, losses = [], [], []
    groups = defaultdict(dict)
    for (case, params, op, n, arm, x), passes in cells.items():
        groups[(case, op, n)][0 if arm == "whole" else x] = passes
    for (case, op, n), arms in sorted(groups.items()):
        whole = middle(arms[0])
        row = [f"{case} {op}", n, f"{whole:.3f}"]
        free = ""
        if 1024 in arms and 512 in arms:
            # Cost = c + call/block, so blocks of 1,024 and 512 give c, the cost without calls.
            large, small = middle(arms[1024]), middle(arms[512])
            free = f"{whole / (2 * large - small):.2f}× ({(small - large) * 1024:.0f})"
        for block in (1024, 512):
            if block not in arms:
                row.append("")
                continue
            ratio = whole / middle(arms[block])
            steady = min(arms[0]) > max(arms[block])
            row.append(f"{ratio:.2f}×")
            if block == 1024 and case != "LogNormal":
                if n > 32768 and ratio > MATTERS and steady:
                    gains.append((ratio, f"{case} {op} at {n}"))
                if ratio < 1 / MATTERS:
                    losses.append((ratio, f"{case} {op} at {n}"))
        rows.append(row + [free])
    table(["kernel", "n", "whole, ns", "gain from blocks of 1,024", "of 512",
           "without the calls (ns per call)"], rows)
    if gains:
        print(f"**F2 holds here**: blocks of 1,024 beat the whole call in every pass in {len(gains)} "
              f"cells above 32,768 elements; best {max(gains)[1]}, {max(gains)[0]:.2f}×.")
    else:
        print("**F2 does not show here**: no cell above 32,768 elements gains more than "
              f"{MATTERS:.2f}× from blocks of 1,024 in every pass.")
    if losses:
        print(f"Blocks lose in {len(losses)} cells; worst {min(losses)[1]}, {min(losses)[0]:.2f}×.")
    print("LogNormal already works in blocks and is the control. Each block pays one dispatch, "
          "so a library loop would gain more: the last column estimates it from the two block "
          "sizes. Read it against the control's; the verdict uses the measured gain.\n")


def fixup(cells):
    print("## P3: how to settle the edges (F3, #361)\n")
    groups = defaultdict(dict)
    for (case, params, _, _, arm, _), passes in cells.items():
        groups[(case, params)][arm] = middle(passes)
    rows, separate, guard_bad = [], [], []
    for (case, kind), arms in sorted(groups.items()):
        if "conditional" not in arms:
            rows.append([case, kind, "", f"{arms['library']:.3f}", "", ""])
            continue
        rows.append([case, kind] + [f"{arms[a]:.3f}" for a in
                                    ("interior", "conditional", "guarded", "one-pass")])
        separate.append((arms["conditional"] / arms["one-pass"], f"{case}, {kind}"))
        guard_bad.append((arms["guarded"] / arms["one-pass"], f"{case}, {kind}"))
    table(["code", "inputs", "no edges", "separate pass", "guarded pass", "same pass"], rows)
    print(f"**One pass against the separate one**: from {min(separate)[0]:.2f}× ({min(separate)[1]}) "
          f"to {max(separate)[0]:.2f}× faster ({max(separate)[1]}). **Against the guarded one**: from "
          f"{min(guard_bad)[0]:.2f}× to {max(guard_bad)[0]:.2f}× ({max(guard_bad)[1]}). ns per "
          "element; the Uniform rows are the library's own CDF.\n")


def scratch(cells):
    print("## P4: caller's buffers against the kernel's scratch (F4, F10)\n")
    rows, hit = [], []
    for (case, params, op, n, _), sweep in sorted(sweeps(cells).items()):
        typical, slow = slow_positions(sweep)
        rows.append([f"{case} {op}", f"{typical:.3f}", f"{len(slow)} of {len(sweep)}",
                     f"{max(slow.values()):.2f}×" if slow else "", ", ".join(map(str, sorted(slow)))])
        if slow and case != "Gaussian":
            hit.append((max(slow.values()), f"{case} {op}"))
        if slow and case == "Gaussian":
            print("**The control, Gaussian, has slow positions: treat this section as unsound.**\n")
    table(["kernel", "typical ns", "slow positions", "worst", "at (bytes)"], rows)
    if hit:
        print(f"**F4 holds here** for {len(hit)} kernels; worst {max(hit)[1]}, {max(hit)[0]:.2f}×.\n")
    else:
        print("**F4 does not show here**: no kernel with a scratch buffer has a slow position.\n")


def pool(base, patched):
    print("## P5: the slice job's cache line (F6)\n")
    rows, gains = [], []
    for key in sorted(base):
        if key not in patched:
            continue
        case, _, op, n, arm, _ = key
        ratio = middle(base[key]) / middle(patched[key])
        steady = min(base[key]) > max(patched[key])
        rows.append([f"{case} {op}", n, arm, f"{middle(base[key]):.4f}", f"{middle(patched[key]):.4f}",
                     f"{ratio:.2f}×", "yes" if steady else "no"])
        if ratio > MATTERS and steady:
            gains.append((ratio, f"{case} {op} at {n}, {arm}"))
    table(["kernel", "n", "calls", "as is, ns", "patched, ns", "gain", "in every pass"], rows)
    if gains:
        print(f"**F6 holds here**: {len(gains)} cells gain; best {max(gains)[1]}, {max(gains)[0]:.2f}×.\n")
    else:
        print(f"**F6 does not show here**: no cell gains more than {MATTERS:.2f}× in every pass.\n")


def ownership(cells):
    print("## P7: who owns the data between batches (F8)\n")
    groups = defaultdict(dict)
    for (case, _, op, n, arm, _), passes in cells.items():
        groups[(case, op, n)][arm] = middle(passes)
    rows, moved = [], []
    for (case, op, n), a in sorted(groups.items()):
        parallel = a["P-rewritten"] / a["P-kept"]
        serial = a["V-rewritten"] / a["V-kept"]
        rows.append([f"{case} {op}", n, f"{a['V-kept']:.3f}", f"{a['P-kept']:.3f}", f"{serial:.2f}×",
                     f"{parallel:.2f}×", f"{a['V-consumed'] / a['V-kept']:.2f}×",
                     f"{a['P-consumed'] / a['P-kept']:.2f}×",
                     f"{a['P-kept'] / a['V-kept']:.2f} → {a['P-consumed'] / a['V-consumed']:.2f}"])
        if parallel / serial > MATTERS or (a["P-consumed"] / a["V-consumed"]) / (
                a["P-kept"] / a["V-kept"]) > MATTERS:
            moved.append(f"{case} {op} at {n}")
    table(["kernel", "n", "V kept, ns", "P kept, ns", "V rewritten", "P rewritten", "V consumed",
           "P consumed", "P ÷ V, kept → consumed"], rows)
    print(f"**F8 {'holds' if moved else 'does not show'} here**"
          + (f": PARALLEL is under-charged in {len(moved)} of {len(rows)} cells ({', '.join(moved)}).\n"
             if moved else f": moving the data costs PARALLEL no more than {MATTERS:.2f}×.\n"))


def params(cells):
    print("## #353: cost across parameters\n")
    profiled, own = {}, defaultdict(dict)
    order = []
    for (case, point, op, _, arm, _), passes in cells.items():
        if arm == "profiled":
            profiled[(case, op)] = (point, middle(passes))
        else:
            own[(case, op)][point] = middle(passes)
            if (case, op) not in order:
                order.append((case, op))
    # Runtime dispatch of these reads the delegate's row, not their own (#353).
    delegate = {"Bernoulli": "Binomial", "Geometric": "NegBinomial"}
    rows, outside = [], []
    for case, op in order:
        row_of = delegate.get(case, case)
        point, charged = profiled[(row_of, op)]
        spread = {p: v / charged for p, v in own[(case, op)].items()}
        rows.append([f"{case} {op}", f"{row_of} {point}: {charged:.2f}",
                     "; ".join(f"({p.replace(';', ', ')}) {r:.2f}×" for p, r in spread.items())])
        outside += [f"{case}({p.replace(';', ', ')}) {op} {r:.2f}×" for p, r in spread.items()
                    if r > COST_BAND or r < 1 / COST_BAND]
    table(["kernel", "row it is dispatched on, ns", "its cost against that row, by parameters"], rows)
    print(f"**{len(outside)} parameter points cost more than {COST_BAND:.0f}× or less than "
          f"1/{COST_BAND:.0f} of the row they are dispatched on**"
          + (": " + ", ".join(outside) if outside else "") + ".\n")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    cells = load(folder)
    facts = json.loads((folder / "machine.json").read_text(encoding="utf-8"))
    print(f"# Placement probes, machine {facts['machine']}, {facts['started']}\n")
    if facts["smoke"]:
        print("**SMOKE RUN: the numbers and verdicts below mean nothing.**\n")
    if not facts["complete"]:
        print("**INCOMPLETE RUN: not a record.**\n")
    print(f"Commit `{facts['commit']}`, tier {facts.get('tier')}, {facts['passes']} passes, gate "
          f"{facts['gate'][0]} {facts['gate'][1]}, {facts['platform']}.\n")
    for mode, answer in (("alias", alias), ("pages", pages), ("blocking", blocking),
                         ("fixup", fixup), ("scratch", scratch)):
        if cells[mode]:
            answer(cells[mode])
    if cells["pool"] and cells["pool-patched"]:
        pool(cells["pool"], cells["pool-patched"])
    if cells["ownership"]:
        ownership(cells["ownership"])
    if cells["params"]:
        params(cells["params"])
    print("## Is the run steady?\n")
    rows = []
    for mode, group in sorted(cells.items()):
        if not group:
            continue
        if mode == "pages":
            # A slow cell depends on the physical pages each pass gets; the controls do not.
            mode = "pages (controls)"
            group = {key: p for key, p in group.items() if key[4].endswith("-control")}
        if mode == "alias":
            # The stack block's page against the input's differs between passes too.
            mode = "alias (without buffered)"
            group = {key: p for key, p in group.items() if key[4] != "buffered"}
        loose = sum((max(p) - min(p)) / middle(p) > QUIET_SPREAD for p in group.values())
        rows.append([mode, len(group), min(len(p) for p in group.values()),
                     f"{loose} ({100 * loose / len(group):.0f}%)"])
    table(["mode", "cells", "passes", f"passes differ by over {QUIET_SPREAD:.0%}"], rows)
    for path in sorted((folder / "logs").glob("*_*.txt")):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "clock pin (end)" in line or "stands down" in line or "stood down" in line:
                print(f"- `{path.stem}`: {line.strip()}")


if __name__ == "__main__":
    main()
