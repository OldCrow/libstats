#!/usr/bin/env python3
"""PROTOTYPE (proto/dispatch-by-work): the quiet run of AUTO by work against AUTO by table.

Builds dispatch_model_bench and times it --passes times, in groups of distributions, each group
behind the machine's quiet gate and after a warm-up; then scripts/dispatch_model_judge.py scores the
passes. The gate, the builds' environment and the standby checks are scripts/probe_run.py's.

Run it from a clean checkout of the branch, with --out outside it:
  python scripts/dispatch_model_run.py --machine Z --out ../dispatch-by-work-Z
  python scripts/dispatch_model_run.py --machine Z --out ../dbw-smoke --smoke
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

import probe_run as pr

GROUPS = [
    ["Uniform", "Gaussian", "Exponential", "Discrete", "LogNormal", "Pareto"],
    ["Weibull", "Rayleigh", "Laplace", "Cauchy", "Logistic", "Gumbel", "HalfNormal"],
    ["Gamma", "ChiSquared", "Erlang"],
    ["Beta", "StudentT", "FisherF", "InverseGamma"],
    ["Poisson", "Binomial", "NegBinomial"],
    ["Bernoulli", "Geometric", "VonMises", "TruncatedNormal"],
]


def build(out, jobs, env, logfile, log):
    configure = ["cmake", "-S", str(pr.REPO), "-B", str(out), "-G", "Ninja",
                 "-DCMAKE_BUILD_TYPE=Release", "-DLIBSTATS_BUILD_TESTS=OFF",
                 "-DLIBSTATS_BUILD_EXAMPLES=OFF", "-DCMAKE_DISABLE_FIND_PACKAGE_corvus=ON"]
    if pr.WINDOWS:
        configure += ["-DCMAKE_C_COMPILER=clang-cl", "-DCMAKE_CXX_COMPILER=clang-cl"]
    make = ["cmake", "--build", str(out), "--target", "dispatch_model_bench", "--parallel", str(jobs)]
    start = time.monotonic()
    with logfile.open("w", encoding="utf-8") as f:
        for command in (configure, make):
            if subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT,
                              check=False).returncode:
                raise pr.Fatal(f"build failed: {logfile}")
    exe = out / "tools" / ("dispatch_model_bench.exe" if pr.WINDOWS else "dispatch_model_bench")
    if not exe.exists():
        raise pr.Fatal(f"no program at {exe}")
    log(f"built {exe.name} in {time.monotonic() - start:.0f} s")
    return exe


def run(command, env, csv, err, log, seconds=None):
    """Runs the bench opted out of power throttling; with `seconds`, a warm-up killed after them."""
    with csv.open("w", encoding="utf-8", newline="") as o, err.open("w", encoding="utf-8") as e:
        process = subprocess.Popen(command, env=env, stdout=o, stderr=e)
        if pr.WINDOWS and not pr.disable_power_throttling(process):
            log("  could not opt the bench out of power throttling")
        if seconds is None:
            return process.wait()
        time.sleep(seconds)
        process.kill()
        return process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", required=True, choices=sorted(pr.MACHINES))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--wait-min", type=float, default=60)
    parser.add_argument("--warmup", type=float, default=25)
    parser.add_argument("--smoke", action="store_true", help="one short pass, no gate, no record")
    args = parser.parse_args()
    if args.smoke:
        args.passes, args.warmup = 1, 0
    began = datetime.now()
    machine = pr.MACHINES[args.machine]

    out = args.out.expanduser().resolve()
    if out == pr.REPO or pr.REPO in out.parents:
        raise pr.Fatal("--out must be outside the checkout")
    results = out / "results"
    if results.exists() and any(results.glob("*.csv")):
        raise pr.Fatal(f"{results} already holds a run: use a fresh --out")
    logs = results / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = pr.Log(logs / "run.txt")
    commit = pr.output("git", "rev-parse", "--short=8", "HEAD", cwd=pr.REPO)
    facts = pr.describe(args, machine, commit)
    if facts["dirty"] and not args.smoke:
        raise pr.Fatal("the checkout has uncommitted changes")
    if pr.in_standby() and not args.smoke:
        raise pr.Fatal("the machine is in Modern Standby: wake the display first")
    log(f"machine {args.machine} at {commit}{' SMOKE' if args.smoke else ''}")

    exe = build(out / "build", args.jobs,
                pr.visual_studio_environment() if pr.WINDOWS else dict(os.environ),
                logs / "build.txt", log)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LIBSTATS_")}
    if args.smoke:
        env.update(pr.SMOKE_ENV)

    complete = True
    csvs = []
    for number in range(args.passes):
        csv = results / f"run_{number + 1}.csv"
        parts = []
        for g, group in enumerate(GROUPS):
            stem = f"{number + 1}_{g + 1}"
            if not args.smoke and not pr.wait_quiet(machine["gate"], args.wait_min, log):
                log(f"  {stem}: the gate did not settle: skipped")
                complete = False
                continue
            command = [str(exe), "--round", str(number), "--only", ",".join(group)]
            if args.smoke:
                command += ["--sizes", "128,1024,8192,100000"]
            if args.warmup > 0:
                run(command, env, out / "warmup.csv", out / "warmup.txt", log, args.warmup)
            start = time.monotonic()
            part = out / f"part_{stem}.csv"
            code = run(command, env, part, logs / f"{stem}.txt", log)
            lines = part.read_text(encoding="utf-8").splitlines()
            log(f"  pass {number + 1} group {g + 1}: exit {code}, {len(lines) - 1} rows, "
                f"{time.monotonic() - start:.0f} s")
            complete &= code == 0 and len(lines) > 1
            parts.append(lines)
        if parts:
            rows = parts[0][:1] + [line for lines in parts for line in lines[1:]]
            csv.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
            csvs.append(str(csv))
    facts["standby_events"] = pr.standby_events(began)
    if facts["standby_events"]:
        log(f"standby events during the run: {facts['standby_events']}: not a record")
        complete = complete and args.smoke
    facts["finished"] = f"{datetime.now():%Y-%m-%d %H:%M}"
    facts["complete"] = complete
    (results / "machine.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    judge = subprocess.run([sys.executable, str(pr.REPO / "scripts/dispatch_model_judge.py"), *csvs],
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
