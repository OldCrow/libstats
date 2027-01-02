#!/usr/bin/env python3
"""Time step 4.4's check on one machine (PLAN.md, "4.4 check runbook").

usage: step44_run.py --machine {Z,K,C,I,M} --out DIR [--smoke]

Builds two commits' libraries, --old (the last before step 4.4) and the checkout, each with this
checkout's probe, so that only the library differs. Runs the probe's modes against both in turns,
--passes times, each run behind the machine's quiet gate and after a discarded warm-up. The gate,
the tiers and the rest come from probe_run.py. On all but Z it also runs the slow-cell test. Writes
DIR/results/ (CSV per mode, build and pass, logs, machine.json, report.md) and ends with
"RESULT: complete" or "RESULT: incomplete". Nothing in the checkout is changed.

--smoke checks the plumbing: one pass, tiny cells, no gate, no pin. Its numbers mean nothing.
Exit codes: 0 complete; 1 setup or build error; 2 a gate did not settle or a run failed.
"""

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path

import probe_run
from probe_run import MACHINES, MACOS, REPO, SMOKE_ENV, WINDOWS, Fatal, Log, output

OLD = "ce9a9429"  # step 4.3 merged into dev: the last commit before step 4.4
COMPARED = ["blocking", "align", "spacings"]
SLOW_CELLS = {"K", "C", "I", "M"}  # Z ran before this test was wanted there: --only slowcells


def old_sources(commit, target):
    """The commit's sources with this checkout's tools/, so that both builds run one probe."""
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    done = subprocess.run(["git", "archive", "--format=tar", commit], cwd=REPO,
                          capture_output=True, check=False)
    if done.returncode != 0:
        raise Fatal(f"cannot read commit {commit}: git fetch origin first")
    with tarfile.open(fileobj=io.BytesIO(done.stdout)) as archive:
        # Pythons before mid-2023 (Xcode's 3.9.6) have no filters; the archive is git's own.
        if hasattr(tarfile, "data_filter"):
            archive.extractall(target, filter="data")
        else:
            archive.extractall(target)
    shutil.rmtree(target / "tools")
    shutil.copytree(REPO / "tools", target / "tools")


def self_test(exe, name, logs, tier_wanted, smoke):
    test = subprocess.run([str(exe), "self-test"], capture_output=True, text=True, check=False)
    (logs / f"self_test_{name}.txt").write_text(test.stderr, encoding="utf-8")
    tier = re.search(r"tier (\S+)", test.stderr)
    if test.returncode != 0:
        raise Fatal(f"the probe's self-test failed: results/logs/self_test_{name}.txt")
    if tier is None or (tier.group(1) != tier_wanted and not smoke):
        raise Fatal(f"tier is {tier and tier.group(1)}, expected {tier_wanted}")
    return tier.group(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", required=True, choices=sorted(MACHINES))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--old", default=OLD)
    parser.add_argument("--passes", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--only", help="comma-separated modes, for a repeat of some")
    parser.add_argument("--wait-min", type=float, default=60, help="longest wait for the gate")
    parser.add_argument("--warmup", type=float, default=25, help="discarded seconds before a run")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    began = datetime.now()
    machine = MACHINES[args.machine]
    modes = COMPARED + (["slowcells"] if args.machine in SLOW_CELLS or args.smoke else [])
    if args.only:
        modes = args.only.split(",")
        if set(modes) - {*COMPARED, "alignshort", "slowcells"}:
            raise Fatal(f"unknown mode in --only: {args.only}")
    if args.smoke:
        args.passes, args.warmup = 1, 0

    out = args.out.expanduser().resolve()
    if out == REPO or REPO in out.parents:
        raise Fatal("--out must be outside the checkout")
    results = out / "results"
    if results.exists() and any(results.glob("*.csv")):
        raise Fatal(f"{results} already holds a run: use a fresh --out")
    logs = results / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = Log(logs / "run.txt")

    commit = output("git", "rev-parse", "--short=8", "HEAD")
    facts = probe_run.describe(args, machine, commit)
    facts["old"] = output("git", "rev-parse", "--short=8", f"{args.old}^{{commit}}")
    if not facts["old"]:
        raise Fatal(f"no commit {args.old} here: git fetch origin first")
    if facts["dirty"] and not args.smoke:
        raise Fatal("the checkout has uncommitted changes")
    if not args.smoke and not output("git", "diff", "--name-only", facts["old"], "HEAD", "--",
                                     "src", "include"):
        raise Fatal(f"src/ and include/ are the same at {facts['old']} and here")
    if MACOS and not output("sysctl", "-n", "hw.l1dcachesize").strip("0"):
        raise Fatal("cache-size sysctls are hidden: run outside the Claude Code sandbox")
    if not args.smoke and facts.get("scaling_governor", "") != machine.get(
            "governor", facts.get("scaling_governor", "")):
        raise Fatal(f"cpu0 governor is {facts['scaling_governor']}, not {machine['governor']}")
    if probe_run.in_standby() and not args.smoke:
        raise Fatal("the machine is in Modern Standby: wake the display first")
    log(f"machine {args.machine}, old {facts['old']}, new {commit}"
        f"{' SMOKE' if args.smoke else ''}, modes {modes}")

    env = probe_run.visual_studio_environment() if WINDOWS else dict(os.environ)
    old_sources(facts["old"], out / "old-src")
    binaries = {
        "old": probe_run.build(out / "old-src", out / "build-old", args.jobs, env,
                               logs / "build_old.txt", log),
        "new": probe_run.build(REPO, out / "build-new", args.jobs, env, logs / "build_new.txt",
                               log)}
    for name, exe in binaries.items():
        facts["tier"] = self_test(exe, name, logs, machine["tier"], args.smoke)

    run_env = dict(os.environ)
    for name in list(run_env):
        if name.startswith("LIBSTATS_"):
            log(f"ignoring {name} from the environment")
            del run_env[name]
    if args.smoke:
        run_env.update(SMOKE_ENV)

    complete = True
    for number in range(args.passes):
        for mode in modes:
            log(f"pass {number + 1}/{args.passes}: {mode}")
            # The slow-cell test times a bare loop, not the library.
            names = ["new"] if mode == "slowcells" else ["old", "new"]
            if number % 2:
                names.reverse()
            for name in names:
                if not args.smoke and not probe_run.wait_quiet(machine["gate"], args.wait_min,
                                                               log):
                    log("  the gate did not settle: skipped")
                    complete = False
                    continue
                probe_run.warm_up(binaries[name], args.warmup, run_env)
                stem = f"{mode}-{name}_{number + 1}"
                complete &= probe_run.run_probe(binaries[name], mode, number,
                                                results / f"{stem}.csv", logs / f"{stem}.txt",
                                                run_env, log)
    facts["standby_events"] = probe_run.standby_events(began)
    if facts["standby_events"]:
        log(f"standby events during the run: {facts['standby_events']}: not a record")
        complete = complete and args.smoke
    facts["finished"] = f"{datetime.now():%Y-%m-%d %H:%M}"
    facts["complete"] = complete
    (results / "machine.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")

    report = subprocess.run(
        [sys.executable, str(REPO / "scripts/step44_analyze.py"), str(results)],
        capture_output=True, text=True, encoding="utf-8", check=False,
        env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    (results / "report.md").write_text(report.stdout.rstrip() + "\n", encoding="utf-8")
    if report.returncode != 0:
        log(f"analysis failed: {report.stderr.strip()}")
        complete = False
    log("report: results/report.md")
    log(f"RESULT: {'complete' if complete else 'incomplete'}"
        f"{' (smoke: no record)' if args.smoke else ''}")
    return 0 if complete else 2


if __name__ == "__main__":
    try:
        with probe_run.awake():
            sys.exit(main())
    except Fatal as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
