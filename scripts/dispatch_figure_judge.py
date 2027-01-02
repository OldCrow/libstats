#!/usr/bin/env python3
"""From how much work should AUTO go parallel on this tier?

Reads the CSVs of dispatch_gap_bench (one per round). A cell's time per arm is the median over the
rounds; VECTORIZED is the mean of its two halves. Under a figure W a cell of work >= W runs PARALLEL,
any other VECTORIZED; its slowdown is that arm's time over the faster arm's.

The rule: the figure whose mean slowdown in its worst gap is lowest. It chose Zen 4's 40 us from
docs/bench-evidence/2026-12-27-Z-dispatch-figure. When the lowest or the highest candidate wins, the
best figure may lie outside the range: repeat the run with --centre at the winner.
Cells under 1,024 elements do not count: they have too few pieces to share, whatever the figure.

Then it looks for evidence against the rule itself, with limits set before any sitting (PLAN.md,
"Step 7 runbook"), and prints each check whether it holds or not. A REVISIT line goes to the user
before the figure is entered; it does not change the verdict.

Exit code: 0 a figure is chosen, 1 AUTO did not choose as the figure says, 3 the winner is at an edge.
usage: dispatch_figure_judge.py run_1.csv [run_2.csv ...]
"""
import csv
import re
import statistics as st
import sys
from collections import defaultdict

GAPS = ("busy2", "busy20", "busy60", "sleep20")
LOSS = 1.10
FEWEST = 1024
SLOW = 1.25
# The limits of against_the_rule().
WORST_MEAN = 0.10  # the chosen figure's mean slowdown in its worst gap
MEAN_LOSS = 0.02  # what it may lose, averaged over the gaps, to the best figure by that average
SLOW_SHARE = 0.05  # its share of cells over SLOW in any one gap
ROW_MEAN = 0.10  # one row's mean slowdown over all its cells: its cost is wrong, not the figure
ROW_SIZES = 3  # a row measured at fewer sizes does not show that it is slow throughout


def slowdown(cells, figure, gap):
    """The slowdown of each cell of `cells` (key -> (vectorized, parallel)) at one gap."""
    return [(p if k[3] >= figure else v) / min(v, p) for k, (v, p) in cells.items() if k[4] == gap]


def against_the_rule(merged, figures, best):
    """Prints what would make us revisit the rule."""
    def means(w):
        return [st.mean(slowdown(merged, w, g)) - 1 for g in GAPS]

    checks = []
    worst = max(means(best))
    checks.append((worst > WORST_MEAN, "no figure serves every gap",
                   f"{best} us is {100 * worst:.1f}% slow in its worst gap (limit {100 * WORST_MEAN:.0f}%)"))
    even = min(figures, key=lambda w: st.mean(means(w)))
    loss = st.mean(means(best)) - st.mean(means(even))
    checks.append((loss > MEAN_LOSS, "the worst gap outvotes the others",
                   f"averaged over the gaps {even} us is best, {best} us {100 * loss:.1f} points behind "
                   f"(limit {100 * MEAN_LOSS:.0f})"))
    share, gap = max((st.mean(x > SLOW for x in slowdown(merged, best, g)), g) for g in GAPS)
    checks.append((share > SLOW_SHARE, "the mean hides slow cells",
                   f"{100 * share:.1f}% of cells are over {SLOW}x after {gap} (limit {100 * SLOW_SHARE:.0f}%)"))
    rows, sizes = defaultdict(list), defaultdict(set)
    for k, (v, p) in merged.items():
        rows[k[:3]].append((p if k[3] >= best else v) / min(v, p) - 1)
        sizes[k[:3]].add(k[3])
    ranked = sorted(((st.mean(x), row) for row, x in rows.items() if len(sizes[row]) >= ROW_SIZES),
                    reverse=True) or [(0.0, ("no row", "", ""))]
    over = [r for r in ranked if r[0] > ROW_MEAN] or ranked[:1]
    checks.append((ranked[0][0] > ROW_MEAN, "some rows are slow throughout",
                   ", ".join(f"{case}({params}) {op} {100 * m:.1f}%" for m, (case, params, op) in over[:5])
                   + (f" and {len(over) - 5} more" if len(over) > 5 else "")
                   + f" on average (limit {100 * ROW_MEAN:.0f}%)"))
    print("\nevidence against the rule")
    for fires, name, found in checks:
        print(f"{'REVISIT' if fires else 'holds'}: {name}? {found}")


def main(paths):
    rounds = []
    noise = defaultdict(list)
    figures = None
    wrong = few = 0
    for path in paths:
        cells = {}
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            found = [int(m[1]) for c in reader.fieldnames if (m := re.fullmatch(r"auto(\d+)", c))]
            if figures not in (None, found):
                sys.exit("the rounds compare different figures")
            figures = found
            for r in reader:
                if int(r["n"]) < FEWEST:
                    few += 1
                    continue
                key = r["case"], r["params"], r["op"], float(r["work_us"]), r["gap"]
                v, p, c = (float(r[a + "_ns"]) for a in ("vectorized", "parallel", "control"))
                cells[key] = (v + c) / 2, p
                noise[key[4]].append(max(v, c) / min(v, c))
                # AUTO must have chosen as this script does, and woken forced PARALLEL's helpers.
                for w in figures:
                    wrong += int(r[f"auto{w}"]) != (int(r["helpers"]) if key[3] >= w else 0)
        rounds.append(cells)
    if not figures or not rounds[0]:
        sys.exit("no cells to judge")
    if any(r.keys() != rounds[0].keys() for r in rounds):
        sys.exit("the rounds hold different cells")
    merged = {k: tuple(st.median(r[k][i] for r in rounds) for i in (0, 1)) for k in rounds[0]}
    print(f"{len(paths)} rounds, {len(merged)} cells; {few} rows under {FEWEST:,} elements left out")
    print(f"AUTO's choices that differ from the figure's: {wrong}")
    print("noise, VECTORIZED against itself: "
          + ", ".join(f"{g} median {st.median(noise[g]):.3f}" for g in GAPS))

    gain = {k: v / p for k, (v, p) in merged.items()}
    print("\ngain of PARALLEL: median (worst), and the share of cells losing more than 1.10x")
    print("work us" + "".join(f"{g:>22}" for g in GAPS))
    for w in sorted({k[3] for k in merged}):
        row = ""
        for g in GAPS:
            s = [gain[k] for k in gain if k[3] == w and k[4] == g]
            lose = 100 * sum(x < 1 / LOSS for x in s) / len(s)
            row += f"{f'{st.median(s):.2f} ({min(s):.2f}) {lose:.0f}%':>22}"
        print(f"{w:7.1f}{row}")

    print("\nmean slowdown (cells over 1.25x)")
    print("figure " + "".join(f"{g:>16}" for g in GAPS) + "   worst gap: all rounds, each round")
    worst = {}
    for w in figures:
        row = ""
        for g in GAPS:
            s = slowdown(merged, w, g)
            row += f"{f'{100 * (st.mean(s) - 1):.1f}% ({100 * sum(x > 1.25 for x in s) / len(s):.0f}%)':>16}"
        worst[w] = [max(st.mean(slowdown(c, w, g)) for g in GAPS) for c in [merged, *rounds]]
        print(f"{w:3d} us {row}   {100 * (worst[w][0] - 1):.1f}%, "
              + " ".join(f"{100 * (x - 1):.1f}%" for x in worst[w][1:]))

    best = min(figures, key=lambda w: worst[w][0])
    by_round = [min(figures, key=lambda w: worst[w][i]) for i in range(1, len(rounds) + 1)]
    edge = best in (figures[0], figures[-1])
    print(f"\nlowest in each round: {', '.join(f'{w} us' for w in by_round)}")
    print(f"VERDICT: {best} us"
          + (f", at the edge of the range: repeat with --centre {best}" if edge else ""))
    against_the_rule(merged, figures, best)
    return 1 if wrong else 3 if edge else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
