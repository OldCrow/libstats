#!/usr/bin/env python3
"""PROTOTYPE (proto/dispatch-by-work): the quiet run of dispatch_gap_bench, about an hour.

Each pass waits for the machine's quiet gate; then scripts/dispatch_gap_judge.py scores them. Run it
from a clean checkout of the branch, with --out outside it:
  python scripts/dispatch_gap_run.py --machine Z --out ../dispatch-gap-Z [--smoke]
With --figures it compares 40, 45 and 50 us after true gaps (about 70 minutes) and
scripts/dispatch_figure_judge.py scores that.
Everything worth keeping is in <out>/results. Exit code: 0 complete, 1 setup error, 2 incomplete.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import dispatch_model_run as dm
import probe_run as pr


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", required=True, choices=sorted(pr.MACHINES))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--wait-min", type=float, default=60)
    parser.add_argument("--smoke", action="store_true", help="one short pass, no gate, no record")
    parser.add_argument("--figures", action="store_true", help="compare 40, 45 and 50 us")
    args = parser.parse_args()
    if args.smoke:
        args.passes = 1
    began = datetime.now()

    out = args.out.expanduser().resolve()
    if out == pr.REPO or pr.REPO in out.parents:
        raise pr.Fatal("--out must be outside the checkout")
    results = out / "results"
    if results.exists() and any(results.glob("*.csv")):
        raise pr.Fatal(f"{results} already holds a run: use a fresh --out")
    logs = results / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = pr.Log(logs / "run.txt")
    machine = pr.MACHINES[args.machine]
    commit = pr.output("git", "rev-parse", "--short=8", "HEAD", cwd=pr.REPO)
    facts = pr.describe(args, machine, commit)
    if facts["dirty"] and not args.smoke:
        raise pr.Fatal("the checkout has uncommitted changes")
    if pr.in_standby() and not args.smoke:
        raise pr.Fatal("the machine is in Modern Standby: wake the display first")
    log(f"machine {args.machine} at {commit}{' SMOKE' if args.smoke else ''}")
    exe = dm.build(out / "build", args.jobs,
                   pr.visual_studio_environment() if pr.WINDOWS else dict(os.environ),
                   logs / "build.txt", log, "dispatch_gap_bench")
    env = {k: v for k, v in os.environ.items() if not k.startswith("LIBSTATS_")}

    complete = True
    csvs = []
    for number in range(args.passes):
        if not args.smoke and not pr.wait_quiet(machine["gate"], args.wait_min, log):
            log(f"  pass {number + 1}: the gate did not settle: skipped")
            complete = False
            continue
        command = [str(exe), "--round", str(number)] + (["--cycles", "1"] if args.smoke else [])
        command += ["--figures"] if args.figures else []
        path = results / f"run_{number + 1}.csv"
        start = time.monotonic()
        code = dm.run(command, env, path, logs / f"{number + 1}.txt", log)
        rows = len(path.read_text(encoding="utf-8").splitlines()) - 1
        log(f"  pass {number + 1}: exit {code}, {rows} rows, {time.monotonic() - start:.0f} s")
        complete &= code == 0 and rows > 0
        csvs.append(str(path))
    facts["standby_events"] = pr.standby_events(began)
    if facts["standby_events"]:
        log(f"standby events during the run: {facts['standby_events']}: not a record")
        complete = complete and args.smoke
    facts["finished"] = f"{datetime.now():%Y-%m-%d %H:%M}"
    facts["complete"] = complete
    (results / "machine.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    script = "dispatch_figure_judge.py" if args.figures else "dispatch_gap_judge.py"
    judge = subprocess.run([sys.executable, str(pr.REPO / "scripts" / script), *csvs],
                           capture_output=True, text=True, encoding="utf-8", check=False)
    (results / "judge.txt").write_text(judge.stdout, encoding="utf-8", newline="\n")
    if judge.returncode != 0:
        log(f"the judge failed: {judge.stderr.strip()}")
        complete = False
    log(f"RESULT: {'complete' if complete else 'incomplete'}{' (smoke: no record)' if args.smoke else ''}")
    return 0 if complete else 2


if __name__ == "__main__":
    try:
        with pr.awake():
            sys.exit(main())
    except pr.Fatal as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
