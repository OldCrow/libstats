#!/usr/bin/env python3
"""The #156 regression check: this checkout's cost against main's, compared with the ratio on record.

Builds tools/bench/distributions_bench.cpp and elementary_bench.cpp of this checkout twice, against
the library at --main and against this checkout, and runs the pairs three times behind the machine's
quiet gate: main first in passes 1 and 3, this checkout first in pass 2. A cell is the median of its
three passes. It FAILS when its ratio (this checkout / main) is over 1.25 times the ratio in the
machine's baseline of November 2026 (PLAN.md, "#156"). Judged: batch CDF, scalar CDF and quantile
of gamma, beta, poisson, student_t and binomial. Other cells over the limit are listed as moved.
A baseline cell under 1 ns was printed to one decimal, too coarse for a ratio: not judged.
Run it from a clean checkout, with --out outside it:
  python3 scripts/cost_check_run.py --machine K --out ~/Development/runs/libstats/cost
Everything worth keeping is in OUT/results. The last line is RESULT: PASS, FAIL or incomplete.
Exit code: 0 pass, 1 setup error, 2 otherwise. --smoke checks the plumbing; its result means nothing.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import probe_run as pr

BENCHES = {"dist": "distributions_bench", "elem": "elementary_bench"}
COLUMNS = ["pdf@1e6", "lpdf@1e6", "cdf@1e6", "pdf-sc", "lpdf-sc", "cdf-sc", "quantile"]
JUDGED_ROWS = {"gamma", "beta", "poisson", "student_t", "binomial"}
JUDGED_COLUMNS = {"cdf@1e6", "cdf-sc", "quantile"}
LIMIT = 1.25
CLOCK_LIMIT = 1.03  # the two sides' reference clocks may differ by this much
EVIDENCE = pr.REPO / "docs/bench-evidence"
BASELINE = {
    "Z": EVIDENCE / "2026-11-24-zen4-v300-l4/bench",
    "K": EVIDENCE / "2026-11-22-kabylake-v300-cost/sustained",
    "I": EVIDENCE / "2026-11-24-ivybridge-v300-bench-scaling-pool",
    "M": EVIDENCE / "2026-11-24-m1-v300-cost",
}


def read(folder, side):
    """{(row, column): [value per pass]} and {row: [reference step per pass]}."""
    cells, clock = {}, {}
    for path in sorted(folder.glob(f"bench_*_{side}_pass*.txt")):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if m := re.match(r"n=(\d+)\s+(exp .*?)(?:\s+ref .*)?$", line):
                for name, value in re.findall(r"([a-z]+)\s+([\d.]+)", m[2]):
                    cells.setdefault((f"n={m[1]}", name), []).append(float(value))
                continue
            fields = line.split()
            if len(fields) < 8 or not re.fullmatch(r"[\d.]+", fields[1]):
                continue
            for column, value in zip(COLUMNS, fields[1:8]):
                cells.setdefault((fields[0], column), []).append(float(value))
            if len(fields) >= 10:
                clock.setdefault(fields[0], []).append(float(fields[8]))
    return cells, clock


def judge(results, baseline):
    """(report lines, number of failed cells, number of judged cells)."""
    main, main_clock = read(results, "main")
    dev, dev_clock = read(results, "dev")
    old_main, _ = read(baseline, "main")
    old_dev, _ = read(baseline, "dev")
    lines = ["| Row | Cell | main ns | this ns | ratio | on record | against it | |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    failed = judged = 0
    for key in main:
        if key not in dev:
            continue
        m, d = statistics.median(main[key]), statistics.median(dev[key])
        ratio = d / m if m else float("inf")
        must = key[0] in JUDGED_ROWS and key[1] in JUDGED_COLUMNS
        if key not in old_main or key not in old_dev:
            verdict, old, change = "no baseline", "–", "–"
        else:
            om, od = statistics.median(old_main[key]), statistics.median(old_dev[key])
            coarse = min(om, od) < 1.0
            reference = od / om if om else float("inf")
            against = ratio / reference if reference else float("inf")
            old, change = f"{reference:.2f}", f"{against:.2f}"
            over = against > LIMIT and not coarse
            verdict = "coarse" if coarse else ""
            if must and not coarse:
                judged += 1
                failed += over
                verdict = "**FAIL**" if over else "ok"
            elif over:
                verdict = "moved"
        lines.append(f"| {key[0]} | {key[1]} | {m:.3f} | {d:.3f} | {ratio:.2f} | {old} | {change} "
                     f"| {verdict} |")
    drift = [row for row in main_clock if row in dev_clock and max(
        statistics.median(main_clock[row]), statistics.median(dev_clock[row])) > CLOCK_LIMIT * min(
        statistics.median(main_clock[row]), statistics.median(dev_clock[row]))]
    lines += ["", "Rows whose two sides ran at another clock, not comparable: "
              + (", ".join(drift) or "none") + "."]
    return lines, failed, judged


def build(source, tree, hook, jobs, env, logfile, log):
    configure = ["cmake", "-S", str(source), "-B", str(tree), "-G", "Ninja",
                 "-DCMAKE_BUILD_TYPE=Release", "-DLIBSTATS_BUILD_TESTS=OFF",
                 "-DLIBSTATS_BUILD_EXAMPLES=OFF", "-DCMAKE_DISABLE_FIND_PACKAGE_corvus=ON",
                 f"-DCMAKE_PROJECT_libstats_INCLUDE={hook.as_posix()}"]
    if pr.WINDOWS:
        configure += ["-DCMAKE_C_COMPILER=clang-cl", "-DCMAKE_CXX_COMPILER=clang-cl"]
    start = time.monotonic()
    with logfile.open("w", encoding="utf-8") as f:
        for command in (configure, ["cmake", "--build", str(tree), "--parallel", str(jobs),
                                    "--target", *(f"cost_{b}" for b in BENCHES)]):
            if subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT,
                              check=False).returncode:
                raise pr.Fatal(f"build failed: {logfile}")
    log(f"built {tree.name} in {time.monotonic() - start:.0f} s")
    return {b: tree / (f"cost_{b}" + (".exe" if pr.WINDOWS else "")) for b in BENCHES}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", required=True, choices=sorted(BASELINE))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--main", default="origin/main", help="the commit to compare with")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--wait-min", type=float, default=60, help="longest wait for the gate")
    parser.add_argument("--smoke", action="store_true", help="one short pass, no gate, no record")
    args = parser.parse_args()
    if args.smoke:
        args.passes = 1
    began = datetime.now()
    machine = pr.MACHINES[args.machine]
    out = args.out.expanduser().resolve()
    if out == pr.REPO or pr.REPO in out.parents:
        raise pr.Fatal("--out must be outside the checkout")
    results = out / "results"
    if any(results.glob("bench_*.txt")):
        raise pr.Fatal(f"{results} already holds a run: use a fresh --out")
    if not any(BASELINE[args.machine].glob("bench_dist_main_pass*.txt")):
        raise pr.Fatal(f"no baseline in {BASELINE[args.machine]}")
    logs = results / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = pr.Log(logs / "run.txt")
    commit = pr.output("git", "rev-parse", "--short=8", "HEAD")
    other = pr.output("git", "rev-parse", "--short=8", f"{args.main}^{{commit}}")
    if not other:
        raise pr.Fatal(f"no commit {args.main} here")
    facts = pr.describe(args, machine, commit)
    facts["main"] = other
    if facts["dirty"] and not args.smoke:
        raise pr.Fatal("the checkout has uncommitted changes")
    if pr.MACOS and not pr.output("sysctl", "-n", "hw.l1dcachesize").strip("0"):
        raise pr.Fatal("cache-size sysctls are hidden: run outside the Claude Code sandbox")
    if pr.in_standby() and not args.smoke:
        raise pr.Fatal("the machine is in Modern Standby: wake the display first")
    log(f"machine {args.machine}: {commit} against main {other}{' SMOKE' if args.smoke else ''}")

    old = out / "main-src"
    if not old.exists() and subprocess.run(
            ["git", "worktree", "add", "--detach", str(old), other], cwd=pr.REPO,
            capture_output=True, check=False).returncode:
        raise pr.Fatal(f"cannot check out {other} in {old}")
    # Both sides get this checkout's benches, linked inside each tree so that they take its flags.
    hook = out / "benches.cmake"
    hook.write_text("".join(
        f'cmake_language(DEFER CALL add_executable cost_{b} '
        f'"{(pr.REPO / "tools/bench" / name).as_posix()}.cpp")\n'
        f"cmake_language(DEFER CALL target_link_libraries cost_{b} PRIVATE libstats_static)\n"
        for b, name in BENCHES.items()), encoding="utf-8")
    env = pr.visual_studio_environment() if pr.WINDOWS else dict(os.environ)
    programs = {"main": build(old, out / "build-main", hook, args.jobs, env,
                              logs / "build_main.txt", log),
                "dev": build(pr.REPO, out / "build-dev", hook, args.jobs, env,
                             logs / "build_dev.txt", log)}

    env = {k: v for k, v in os.environ.items() if not k.startswith("LIBSTATS_")}
    env.update(pr.SMOKE_ENV if args.smoke else {"LIBSTATS_BENCH_WARMUP_SECONDS": "25"})
    complete = True
    for number in range(1, args.passes + 1):
        for bench in BENCHES:
            if not args.smoke and not pr.wait_quiet(machine["gate"], args.wait_min, log):
                log("  the gate did not settle: skipped")
                complete = False
                continue
            for side in ("main", "dev") if number % 2 else ("dev", "main"):
                target = results / f"bench_{bench}_{side}_pass{number}.txt"
                start = time.monotonic()
                with target.open("w", encoding="utf-8") as f:
                    process = subprocess.Popen([str(programs[side][bench])], env=env, stdout=f,
                                               stderr=subprocess.STDOUT)
                    if pr.WINDOWS and not pr.disable_power_throttling(process):
                        log("  could not opt the bench out of power throttling")
                    code = process.wait()
                log(f"  {target.name}: exit {code}, {time.monotonic() - start:.0f} s")
                complete &= code == 0

    facts["standby_events"] = pr.standby_events(began)
    if facts["standby_events"]:
        log(f"standby events during the run: {facts['standby_events']}: not a record")
        complete = complete and args.smoke
    lines, failed, judged = judge(results, BASELINE[args.machine])
    complete = complete and judged > 0
    result = ("FAIL" if failed else "PASS") if complete else "incomplete"
    facts.update(finished=f"{datetime.now():%Y-%m-%d %H:%M}", complete=complete, result=result)
    (results / "machine.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    head = (f"**{result}**: {failed} of {judged} judged cells over {LIMIT} times the ratio on "
            f"record. `{commit}` against main `{other}`{', smoke: no record' if args.smoke else ''}.")
    (results / "report.md").write_text(
        "\n".join([f"# {args.machine}: cost against main (#156)", "", head, "", *lines]) + "\n",
        encoding="utf-8", newline="\n")
    log(head)
    log(f"RESULT: {result}{' (smoke: no record)' if args.smoke else ''}")
    return 0 if result == "PASS" else 2


if __name__ == "__main__":
    try:
        with pr.awake():
            sys.exit(main())
    except pr.Fatal as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
