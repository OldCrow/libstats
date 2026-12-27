#!/usr/bin/env python3
"""PROTOTYPE (proto/dispatch-by-work): which work figures survive a long idle gap?

Reads dispatch_gap_bench CSVs (one per round). A cell's time per arm is the median over the rounds;
its gain is VECTORIZED over PARALLEL, VECTORIZED being the mean of its two arms.

A figure W sends every cell of work >= W to PARALLEL. Written before the quiet run: W survives a gap
when
  - the band just above W gains in the median (>= 1.00), and
  - at most 10% of the cells of the two bands just above W lose more than 1.10x (the pool work's
    condition, PLAN.md).
Cells under 1,024 elements do not count: a piece is at least 256 elements (kMinPiece), so they have
too few to share, whatever the figure. They are listed apart.
It must survive all three gaps. Among the survivors the 1.25x margin still prefers the highest of
28, 30 and 35; this test can only rule a figure out. If none survives, 40, 50 and 70 show where one does.

usage: dispatch_gap_judge.py run_1.csv [run_2.csv ...]
"""
import csv
import statistics as st
import sys
from collections import defaultdict

FIGURES = (28, 30, 35, 40, 50, 70)  # each lies just under one of the bench's works
GAPS = ("busy2", "busy20", "sleep20")
LOSS = 1.10
FEWEST = 1024


def main(paths):
    times = defaultdict(list)
    facts = {}
    for path in paths:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                key = r["case"], r["params"], r["op"], float(r["work_us"]), r["gap"]
                times[key].append(tuple(float(r[a + "_ns"])
                                        for a in ("vectorized", "parallel", "control")))
                facts[key] = int(r["n"]), int(r["helpers"])
    gain, noise, spread = {}, {}, {}
    for key, rounds in times.items():
        v, p, c = (st.median(r[i] for r in rounds) for i in range(3))
        gain[key] = (v + c) / 2 / p
        noise[key] = max(v, c) / min(v, c)
        each = [(r[0] + r[2]) / 2 / r[1] for r in rounds]
        spread[key] = max(each) / min(each)
    few = [k for k in gain if facts[k][0] < FEWEST]
    small = {k: gain.pop(k) for k in few}
    works = sorted({k[3] for k in gain})
    print(f"{len(paths)} rounds, {len(gain)} cells, and {len(small)} under {FEWEST:,} elements")
    if idle := [k for k in gain if facts[k][1] == 0]:
        print(f"WARNING: {len(idle)} counted cells woke no helper")
    print("noise, VECTORIZED against itself: " + ", ".join(
        f"{g} median {st.median(s):.3f} worst {max(s):.2f}"
        for g in GAPS if (s := [noise[k] for k in gain if k[4] == g])))
    print(f"gain's spread over the rounds: median {st.median(spread.values()):.3f}")

    print("\ngap      work us  cells  helpers  median gain  worst  best  lose >1.10x  gain >=1.25x")
    for gap in GAPS:
        for work in works:
            ks = [k for k in gain if k[4] == gap and k[3] == work]
            s = [gain[k] for k in ks]
            woke = sorted({facts[k][1] for k in ks})
            print(f"{gap:8} {work:7.1f} {len(s):6d}  {'-'.join(map(str, woke)):>7}  "
                  f"{st.median(s):11.2f}  {min(s):5.2f} {max(s):5.2f}  "
                  f"{100 * sum(x < 1 / LOSS for x in s) / len(s):10.0f}%  "
                  f"{100 * sum(x >= 1.25 for x in s) / len(s):11.0f}%")

    print("\nfigure   " + "".join(f"{g:>28}" for g in GAPS) + "   survives")
    for w in FIGURES:
        cells_text, survives = "", True
        for gap in GAPS:
            bands = [x for x in works if x >= w][:2]
            sent = [gain[k] for k in gain if k[4] == gap and k[3] in bands]
            band = st.median(gain[k] for k in gain if k[4] == gap and k[3] == bands[0])
            lose = sum(x < 1 / LOSS for x in sent) / len(sent)
            ok = band >= 1.0 and lose <= 0.10
            survives &= ok
            cells_text += f"{f'band {band:.2f}, lose {100 * lose:.0f}%' + ('' if ok else ' NO'):>28}"
        print(f"{w:3d} us   {cells_text}   {'yes' if survives else 'NO'}")

    print("\nworst cells")
    for k in sorted(gain, key=gain.get)[:12]:
        print(f"  {gain[k]:.2f}  {k[4]:8} {k[3]:5.1f} us  {k[0]} {k[1]} {k[2]} n={facts[k][0]} "
              f"helpers={facts[k][1]} noise {noise[k]:.2f}")
    woke = {k: g for k, g in small.items() if facts[k][1] > 0}
    print(f"\nunder {FEWEST:,} elements, not counted: {len(woke)} cells woke a helper"
          + (f", median gain {st.median(woke.values()):.2f}, worst {min(woke.values()):.2f}"
             if woke else ""))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
