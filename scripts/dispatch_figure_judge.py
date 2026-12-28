#!/usr/bin/env python3
"""PROTOTYPE (proto/dispatch-by-work): 40, 45 or 50 us of work?

Reads the CSVs of dispatch_gap_bench --figures (one per round). A cell's time per arm is the median
over the rounds; VECTORIZED is the mean of its two halves. Under a figure W a cell of work >= W runs
PARALLEL, any other VECTORIZED; its slowdown is that arm's time over the faster arm's.

Written before the quiet run. A figure below 50 us replaces it only when
  1. in every gap the band just above it gains in the median (>= 1.00), and at most 10% of the cells
     between it and the next figure lose more than 1.10x (dispatch_gap_judge.py's rule); and
  2. its mean slowdown in its worst gap is lower than 50 us's in its own, in every round and in the
     median of the rounds.
If both 40 and 45 pass, the one with the lower worst-gap mean wins. If neither does, 50 stays.
Cells under 1,024 elements do not count: they have too few pieces to share, whatever the figure.

usage: dispatch_figure_judge.py run_1.csv [run_2.csv ...]
"""
import csv
import statistics as st
import sys
from collections import defaultdict

FIGURES = (40, 45, 50)
GAPS = ("busy2", "busy20", "busy60", "sleep20")
LOSS = 1.10
FEWEST = 1024


def slowdown(cells, figure, gap):
    """The slowdown of each cell of `cells` (key -> (vectorized, parallel)) at one gap."""
    return [(p if k[3] >= figure else v) / min(v, p) for k, (v, p) in cells.items() if k[4] == gap]


def main(paths):
    rounds = []
    noise = defaultdict(list)
    wrong = few = 0
    for path in paths:
        cells = {}
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if int(r["n"]) < FEWEST:
                    few += 1
                    continue
                key = r["case"], r["params"], r["op"], float(r["work_us"]), r["gap"]
                v, p, c = (float(r[a + "_ns"]) for a in ("vectorized", "parallel", "control"))
                cells[key] = (v + c) / 2, p
                noise[key[4]].append(max(v, c) / min(v, c))
                # AUTO must have chosen as this script does, and woken forced PARALLEL's helpers.
                for w in FIGURES:
                    wrong += int(r[f"auto{w}"]) != (int(r["helpers"]) if key[3] >= w else 0)
        rounds.append(cells)
    if any(r.keys() != rounds[0].keys() for r in rounds):
        sys.exit("the rounds hold different cells")
    merged = {k: tuple(st.median(r[k][i] for r in rounds) for i in (0, 1)) for k in rounds[0]}
    print(f"{len(paths)} rounds, {len(merged)} cells; {few} rows under {FEWEST:,} elements left out")
    print(f"AUTO's choices that differ from the figure's: {wrong}")
    print("noise, VECTORIZED against itself: "
          + ", ".join(f"{g} median {st.median(noise[g]):.3f}" for g in GAPS))

    works = sorted({k[3] for k in merged})
    gain = {k: v / p for k, (v, p) in merged.items()}
    print("\ngain of PARALLEL: median (worst), and the share of cells losing more than 1.10x")
    print("work us" + "".join(f"{g:>22}" for g in GAPS))
    for w in works:
        row = ""
        for g in GAPS:
            s = [gain[k] for k in gain if k[3] == w and k[4] == g]
            lose = 100 * sum(x < 1 / LOSS for x in s) / len(s)
            row += f"{f'{st.median(s):.2f} ({min(s):.2f}) {lose:.0f}%':>22}"
        print(f"{w:7.1f}{row}")

    print("\nmean slowdown (cells over 1.25x)")
    print("figure " + "".join(f"{g:>16}" for g in GAPS) + "   worst gap, by round")
    worst = {}
    for w in FIGURES:
        row = ""
        for g in GAPS:
            s = slowdown(merged, w, g)
            row += f"{f'{100 * (st.mean(s) - 1):.1f}% ({100 * sum(x > 1.25 for x in s) / len(s):.0f}%)':>16}"
        worst[w] = [max(st.mean(slowdown(c, w, g)) for g in GAPS) for c in [merged, *rounds]]
        print(f"{w:3d} us {row}   {100 * (worst[w][0] - 1):.1f}%, "
              + " ".join(f"{100 * (x - 1):.1f}%" for x in worst[w][1:]))

    print()
    passed = []
    for w, top in zip(FIGURES[:-1], FIGURES[1:]):
        why = []
        for g in GAPS:
            bands = [x for x in works if w <= x < top]
            band = st.median(gain[k] for k in gain if k[3] == bands[0] and k[4] == g)
            sent = [gain[k] for k in gain if k[3] in bands and k[4] == g]
            lose = sum(x < 1 / LOSS for x in sent) / len(sent)
            if band < 1.0 or lose > 0.10:
                why.append(f"{g} (band {band:.2f}, lose {100 * lose:.0f}%)")
        better = all(a < b for a, b in zip(worst[w], worst[FIGURES[-1]]))
        if not why and better:
            passed.append(w)
        print(f"{w} us: rule 1 {'fails: ' + ', '.join(why) if why else 'passes'}; "
              f"rule 2 {'passes' if better else 'fails'}")
    print(f"VERDICT: {min(passed, key=lambda w: worst[w][0]) if passed else FIGURES[-1]} us")
    return 1 if wrong else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
