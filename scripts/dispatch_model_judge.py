#!/usr/bin/env python3
"""PROTOTYPE (proto/dispatch-by-work): judge AUTO by work against AUTO by table.

Reads dispatch_model_bench CSVs (one per round). Each cell's time per arm is the median over the
rounds. A rule's slowdown in a cell is the time of the path it chose over the faster of forced
VECTORIZED and forced PARALLEL. Its choice is read from the helpers it woke, so both rules are
scored on the same two measurements and timing noise between arms cancels. The AUTO arms' own
times are printed beside it as the check that AUTO delivers what its choice says.

One difference the forced arms cannot show: by table, PARALLEL sizes its helpers by the row's
cost, not the path's. Where the two rules wake different numbers of helpers, the table rule is
scored on its own AUTO time.

The compiled table is not the fair opponent. Its bundle repeated one input set above 16,384
elements, which Zen 4 learned (Bernoulli CDF 5.3 ns, 1.4 at 20,480; the audit's M3), so the
crossovers of the branchy CDFs are late. The FRESH TABLE is: for each round, the sustained crossover
at the 1.25x margin of every profiled row, derived from the other rounds and scored on this one,
without the element gate. Work is scored on the same round with its compiled costs and figure, which
come from the old bundle, so any remaining bias is against it.

Adopt when work is no worse than the FRESH TABLE on the profiled parameters, in the mean and in the
share of cells over 1.25x, over all sizes and from 8,192 elements (PLAN.md, proposal 1; written
before the quiet run). The other parameters show what is gained; they do not decide.

usage: dispatch_model_judge.py run_1.csv [run_2.csv ...]
"""
import csv
import statistics as st
import sys
from collections import defaultdict


MARGIN = 1.25


def fresh_table(rounds):
    """The decision: work against a table derived from the other rounds of the same run."""
    print("\nFRESH TABLE against work, each round scored on rounds it was not derived from")
    scores = defaultdict(list)
    for held in range(len(rounds)):
        train = [r for i, r in enumerate(rounds) if i != held]
        test = rounds[held]
        sizes = defaultdict(list)
        for case, params, op, n in {k[0] for k in test}:
            if params == "profiled" and n >= 512:
                sizes[case, params, op].append(n)
        for row, ns in sizes.items():
            crossover = float("inf")
            for n in sorted(ns, reverse=True):
                v, p = (st.median(r[(*row, n), arm][0] for r in train)
                        for arm in ("vectorized", "parallel"))
                if p * MARGIN > v:
                    break
                crossover = n
            for n in ns:
                cell = (*row, n)
                v, p = test[cell, "vectorized"][0], test[cell, "parallel"][0]
                forks = test[cell, "parallel"][1] > 0
                best = min(v, p) if forks else v
                for rule, parallel in (("fresh table", n >= crossover),
                                       ("work", test[cell, "auto-work"][1] > 0)):
                    scores[rule].append((n, (p if parallel and forks else v) / best))
    verdict = True
    for title, low in (("all sizes", 512), ("from 8,192", 8192)):
        result = {}
        for rule in ("fresh table", "work"):
            s = [x for n, x in scores[rule] if n >= low]
            result[rule] = (st.mean(s), sum(x > MARGIN for x in s) / len(s))
            print(f"  {title:10} {rule:11} mean {result[rule][0]:.4f}  over 1.25x "
                  f"{100 * result[rule][1]:.2f}%  worst {max(s):.2f}  ({len(s)} scores)")
        verdict &= all(w <= f for w, f in zip(result["work"], result["fresh table"]))
    print(f"  VERDICT: {'ADOPT' if verdict else 'work is worse somewhere: the user decides'}")


def main(paths):
    ns, helpers = defaultdict(list), defaultdict(list)
    rounds = []
    for path in paths:
        rounds.append({})
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                key = (r["case"], r["params"], r["op"], int(r["n"])), r["arm"]
                rounds[-1][key] = float(r["ns"]), int(r["helpers"])
                ns[key].append(float(r["ns"]))
                helpers[key].append(int(r["helpers"]))
    cells = sorted({k[0] for k in ns})
    t = {k: st.median(v) for k, v in ns.items()}
    woke = {k: max(v) for k, v in helpers.items()}
    print(f"{len(paths)} rounds, {len(cells)} cells")
    unstable = [k for k, v in helpers.items() if min(v) != max(v)]
    print(f"cells whose helper count changed between rounds: {len(unstable)}")

    score = {}
    for cell in cells:
        v, p = t[cell, "vectorized"], t[cell, "parallel"]
        # A forced PARALLEL that wakes no helper is the VECTORIZED code: the gap is noise.
        best = v if woke[cell, "parallel"] == 0 else min(v, p)
        for rule in ("auto-table", "auto-work"):
            h = woke[cell, rule]
            chosen = v if h == 0 else p if h == woke[cell, "parallel"] else t[cell, rule]
            score[cell, rule] = (chosen / best, t[cell, rule] / best, h)

    def q(values, share):
        values = sorted(values)
        return values[min(len(values) - 1, int(share * len(values)))]

    def table(title, chosen_cells):
        if not chosen_cells:
            return
        print(f"\n{title}: {len(chosen_cells)} cells")
        for rule in ("auto-table", "auto-work"):
            for what, i in (("choice", 0), ("AUTO's time", 1)):
                s = [score[c, rule][i] for c in chosen_cells]
                print(f"  {rule:10} {what:11} mean {st.mean(s):.3f}  p95 {q(s, .95):.2f}  "
                      f"p99 {q(s, .99):.2f}  over 1.25x {100 * sum(x > 1.25 for x in s) / len(s):.1f}%  "
                      f"worst {max(s):.2f}")
        differ = [c for c in chosen_cells if (score[c, "auto-table"][2] == 0)
                  != (score[c, "auto-work"][2] == 0)]
        better = [c for c in differ if score[c, "auto-work"][0] < score[c, "auto-table"][0]]
        print(f"  the rules choose differently in {len(differ)} cells; work is faster in {len(better)}")
        for rule in ("auto-table", "auto-work"):
            for s, c in sorted(((score[c, rule][0], c) for c in chosen_cells), reverse=True)[:6]:
                if s > 1.1:
                    print(f"    {rule:10} {s:5.2f}x  {c[0]} {c[1]} {c[2]} n={c[3]} "
                          f"helpers={score[c, rule][2]}")

    gate = {"below 4,096 elements": lambda n: 512 <= n < 4096,
            "4,096 to 8,191": lambda n: 4096 <= n < 8192, "from 8,192": lambda n: n >= 8192}
    prof = [c for c in cells if c[1] == "profiled" and c[3] >= 512]
    own = [c for c in cells if c[1] != "profiled" and c[3] >= 512]
    table("PROFILED PARAMETERS (the decision)", prof)
    for name, inside in gate.items():
        table(f"  profiled, {name}", [c for c in prof if inside(c[3])])
    table("OTHER PARAMETERS", own)
    for name, inside in gate.items():
        table(f"  other, {name}", [c for c in own if inside(c[3])])

    if len(rounds) > 1:
        fresh_table(rounds)

    small = [c for c in cells if c[3] == 128]
    if small:
        d = [t[c, "auto-work"] - t[c, "auto-table"] for c in small]
        print(f"\nAUTO by work less by table at 128 elements: median {st.median(d):+.1f} ns, "
              f"p95 {q(d, .95):+.1f} ns over {len(small)} cells")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
