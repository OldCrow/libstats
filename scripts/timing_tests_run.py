#!/usr/bin/env python3
"""Run the timing-labelled tests and simd_verification on a quiet machine, as a record.

Builds the suite Release in OUT/build, then runs every test that ctest labels `timing`, --passes
times, each pass behind the machine's quiet gate. It starts the programs itself, not through ctest,
because on Windows each must be opted out of power throttling. Then simd_verification runs once; its
exit code is 0 even when a check fails, so its output is read. The gate, the builds' environment and
the standby checks are scripts/probe_run.py's. Run it from a clean checkout, with --out outside it:
  python3 scripts/timing_tests_run.py --machine K --out ~/Development/runs/libstats/timing
  python3 scripts/timing_tests_run.py --machine K --out ~/Development/runs/libstats/timing-smoke --smoke

Everything worth keeping is in OUT/results: report.md, machine.json and, under logs, each output.
A test that fails in any pass is a failure, also when it passes in the others.
The last line is RESULT: PASS, FAIL or incomplete. Exit code: 0 pass, 1 setup error, 2 otherwise.
--smoke takes one pass without the gate: it checks the plumbing and is no record.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import probe_run as pr

TIMEOUT = 600  # seconds for one program; the longest takes about 20 on Zen 4


def build(tree, jobs, env, logfile, log):
    configure = ["cmake", "-S", str(pr.REPO), "-B", str(tree), "-G", "Ninja",
                 "-DCMAKE_BUILD_TYPE=Release", "-DLIBSTATS_BUILD_TESTS=ON",
                 "-DLIBSTATS_BUILD_EXAMPLES=OFF", "-DCMAKE_DISABLE_FIND_PACKAGE_corvus=ON"]
    if pr.WINDOWS:
        configure += ["-DCMAKE_C_COMPILER=clang-cl", "-DCMAKE_CXX_COMPILER=clang-cl"]
    start = time.monotonic()
    with logfile.open("w", encoding="utf-8") as f:
        for command in (configure, ["cmake", "--build", str(tree), "--parallel", str(jobs)]):
            if subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT,
                              check=False).returncode:
                raise pr.Fatal(f"build failed: {logfile}")
    log(f"built the suite in {time.monotonic() - start:.0f} s")


def timing_tests(tree):
    """[(name, command, environment, folder)] of ctest's timing label."""
    text = pr.output("ctest", "--test-dir", str(tree), "-L", "^timing$", "--show-only=json-v1")
    tests = []
    for test in json.loads(text)["tests"] if text else []:
        if "command" not in test:
            raise pr.Fatal(f"{test['name']} has no program: was the whole suite built?")
        properties = {p["name"]: p["value"] for p in test.get("properties", [])}
        environment = dict(item.split("=", 1) for item in properties.get("ENVIRONMENT", []))
        tests.append((test["name"], test["command"], environment,
                      properties.get("WORKING_DIRECTORY", str(tree))))
    return tests


def run(command, env, folder, logfile, log):
    """(exit code, output). The output goes to a file, so a full pipe cannot stall the program."""
    with logfile.open("w", encoding="utf-8") as out:
        process = subprocess.Popen(command, env=env, cwd=folder, stdout=out,
                                   stderr=subprocess.STDOUT)
        if pr.WINDOWS and not pr.disable_power_throttling(process):
            log("  could not opt the program out of power throttling")
        try:
            code = process.wait(TIMEOUT)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            code = "timeout"
    return code, logfile.read_text(encoding="utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", required=True, choices=sorted(pr.MACHINES))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--wait-min", type=float, default=60, help="longest wait for the gate")
    parser.add_argument("--smoke", action="store_true", help="one pass, no gate, no record")
    args = parser.parse_args()
    if args.smoke:
        args.passes = 1
    began = datetime.now()
    machine = pr.MACHINES[args.machine]

    out = args.out.expanduser().resolve()
    if out == pr.REPO or pr.REPO in out.parents:
        raise pr.Fatal("--out must be outside the checkout")
    results = out / "results"
    if (results / "report.md").exists():
        raise pr.Fatal(f"{results} already holds a run: use a fresh --out")
    logs = results / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = pr.Log(logs / "run.txt")
    commit = pr.output("git", "rev-parse", "--short=8", "HEAD")
    facts = pr.describe(args, machine, commit)
    if facts["dirty"] and not args.smoke:
        raise pr.Fatal("the checkout has uncommitted changes")
    if pr.MACOS and not pr.output("sysctl", "-n", "hw.l1dcachesize").strip("0"):
        raise pr.Fatal("cache-size sysctls are hidden: run outside the Claude Code sandbox")
    if not args.smoke and facts.get("scaling_governor", "") != machine.get(
            "governor", facts.get("scaling_governor", "")):
        raise pr.Fatal(f"cpu0 governor is {facts['scaling_governor']}, not {machine['governor']}")
    if pr.in_standby() and not args.smoke:
        raise pr.Fatal("the machine is in Modern Standby: wake the display first")
    log(f"machine {args.machine} at {commit}{' SMOKE' if args.smoke else ''}")

    tree = out / "build"
    build(tree, args.jobs, pr.visual_studio_environment() if pr.WINDOWS else dict(os.environ),
          logs / "build.txt", log)
    tests = timing_tests(tree)
    if not tests:
        raise pr.Fatal("ctest lists no test with the label timing")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LIBSTATS_", "GTEST_"))}

    complete = True
    outcomes = {name: [] for name, *_ in tests}
    for number in range(1, args.passes + 1):
        log(f"pass {number}/{args.passes}")
        if not args.smoke and not pr.wait_quiet(machine["gate"], args.wait_min, log):
            log("  the gate did not settle: pass skipped")
            complete = False
            continue
        for name, command, extra, folder in tests:
            code, text = run(command, dict(env, **extra), folder, logs / f"{name}_{number}.txt", log)
            ran = "Running 0 tests" not in text and "[  SKIPPED ]" not in text
            outcomes[name].append("pass" if code == 0 and ran else
                                  "nothing ran" if code == 0 else f"FAIL ({code})")
            if outcomes[name][-1] != "pass":
                log(f"  {name}: {outcomes[name][-1]}")

    log("simd_verification")
    tool = next((tree / "tools").rglob("simd_verification" + (".exe" if pr.WINDOWS else "")), None)
    if tool is None:
        raise pr.Fatal("simd_verification was not built")
    code, text = run([str(tool)], env, str(tree), logs / "simd_verification.txt", log)
    checks, bad = (int(m[1]) if (m := re.search(rf"^\s*{word}: (\d+)", text, re.M)) else 0
                   for word in ("Passed", "Failed"))
    verified = code == 0 and checks > 0 and bad == 0 and "FAIL" not in text

    facts["standby_events"] = pr.standby_events(began)
    if facts["standby_events"]:
        log(f"standby events during the run: {facts['standby_events']}: not a record")
        complete = complete and args.smoke
    passed = sum(bool(o) and set(o) == {"pass"} for o in outcomes.values())
    ok = passed == len(tests) and verified
    result = ("PASS" if ok else "FAIL") if complete else "incomplete"
    facts.update(finished=f"{datetime.now():%Y-%m-%d %H:%M}", complete=complete, result=result)
    (results / "machine.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    lines = [f"# {args.machine}: timing tests", "",
             f"**{result}** at `{commit}`{' (smoke: no record)' if args.smoke else ''}: {passed} of "
             f"{len(tests)} timing tests passed in every pass; simd_verification: {checks} passed, "
             f"{bad} failed, exit {code}.", "", "| Test | Passes |", "|---|---|"]
    lines += [f"| {name} | {', '.join(o) or 'not run'} |" for name, o in outcomes.items()]
    (results / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    log(lines[2])
    log(f"RESULT: {result}{' (smoke: no record)' if args.smoke else ''}")
    return 0 if complete and ok else 2


if __name__ == "__main__":
    try:
        with pr.awake():
            sys.exit(main())
    except pr.Fatal as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
