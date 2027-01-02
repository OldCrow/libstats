#!/usr/bin/env python3
"""One machine's checks before src/ freezes (PLAN.md, "Joint visit runbook").

usage: freeze_visit.py --machine {Z,K,I,M,C} --out DIR [--check] [--jobs N]

Checks that this is the named machine and that it is ready, then runs, one after another:
  results  scripts/sweep_ab.sh: the correctness suite on this commit, and its results against those of
           02acb4ab, where only the changes in data/accuracy/expected_moves_v300.txt may differ
  score    the sweep rows that changed, against mpmath and against 02acb4ab at the same inputs
  layout   what configure said about the code-layout options
  gap, auto, capture  the capture sitting's three tools, as smokes: their numbers mean nothing
A failed check does not stop the later ones. Everything worth keeping goes to DIR/record, with
report.md, a table of the checks. Needs no quiet machine and no key, but the network: it fetches
corvus and Highway. A rerun with the same DIR reuses the builds of `results`; if HEAD has moved since,
it makes the new one again. The earlier attempt's record is kept in DIR/record/earlier-N. If a check
fails, the files to diagnose it are in DIR/record/failed.

--check stops after the preparation checks. The last line is "RESULT: PASS" or "RESULT: FAIL".
Exit codes: 0 pass; 1 not ready; 2 a check failed.
"""

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import probe_run
from probe_run import MACHINES, MACOS, REPO, WINDOWS, Fatal, Log, output

OLD = "02acb4ab"   # dev before step 4.4's deferred fixes: the results the changes are judged against
LIST_MADE_AT = "e1b18f06"
# What decides the results; it must still be as it was when the list was made.
DECIDES = ["src", "include", "cmake", "CMakeLists.txt", "tools/accuracy_sweep.cpp",
           "tools/bench/batch_bits.cpp"]
EXPECTED = REPO / "data/accuracy/expected_moves_v300.txt"
MIN_TESTS = {"Z": 127, "K": 121, "I": 123, "M": 121, "C": 121}  # as on CI; fewer were lost
# `score` fails a changed value that is further off than this and clearly worse than the old build's at
# the same input. Units: fractions of the sweep's tail law for a CDF or survival, else eps. A strict
# per-row comparison does not work: a density's last digits follow how x rounds, so on Z 18 of 2,035
# fixed rows were over twice as far off as before, by 364 eps at most, and 423 values clearly closer.
# The furthest changed values on Z: 14 tail-law fractions, 1,855 eps (InverseGamma(9999, 1) PDF).
LIMITS = {"cdf": 32, "survival": 32}
LIMIT = 4096       # 9e-13 relative
MAX_SKIPPED = {"fixed": 0, "offgrid": 20}  # rows mpmath gave up on; none on Z
CPU = {"Z": "AuthenticAMD|AMD", "K": "i7-7820HQ", "I": "i7-3820QM", "M": "Apple M1", "C": "i9-9880H"}
# The options configure must name, and whether it must warn that the compiler ignores one.
LAYOUT = {
    "Z": ("/clang:-mbranches-within-32B-boundaries;/clang:-falign-loops=64", False),
    "K": ("-mbranches-within-32B-boundaries;-falign-loops=64", False),
    "I": ("-Wa,-mbranches-within-32B-boundaries;-falign-loops=64", False),
    "M": ("not a single x86-64 target (arm64); none applied", False),
    "C": ("-mbranches-within-32B-boundaries;-falign-loops=64", True),
}


def cpu_name():
    if MACOS:
        return output("sysctl", "-n", "machdep.cpu.brand_string")
    if WINDOWS:
        return os.environ.get("PROCESSOR_IDENTIFIER", "")
    found = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text(encoding="utf-8"))
    return found.group(1) if found else ""


def git_bash():
    """Git's own bash: the one on PATH may be WSL's."""
    if not WINDOWS:
        return "bash"
    for parent in Path(shutil.which("git") or "").resolve().parents:
        if (parent / "bin/bash.exe").exists():
            return str(parent / "bin/bash.exe")
    raise Fatal("Git for Windows' bash.exe not found")


def readiness(machine):
    """What stands in the way, as sentences."""
    wrong = []
    cpu = cpu_name()
    if not re.search(CPU[machine], cpu):
        wrong.append(f"this is not {machine}: the processor is '{cpu}'")
    if sys.version_info < (3, 11):
        wrong.append(f"Python {sys.version.split()[0]}: 3.11 or later is needed")
    for tool in ["cmake", "ninja", "git"] + (["clang-cl", "pwsh"] if WINDOWS else []):
        if not shutil.which(tool):
            wrong.append(f"{tool} is not on PATH")
    if wrong:
        return wrong  # the checks below need the tools
    version = re.search(r"(\d+)\.(\d+)", output("cmake", "--version"))
    if version and (int(version[1]), int(version[2])) < (3, 25):
        wrong.append(f"cmake {version[0]}: 3.25 or later is needed")
    if importlib.util.find_spec("mpmath") is None:
        wrong.append(f"mpmath is not installed for {sys.executable}")
    if MACOS and not output("sysctl", "-n", "hw.l1dcachesize").strip("0"):
        wrong.append("cache-size sysctls are hidden: run outside the Claude Code sandbox")
    if output("git", "status", "--porcelain", "--untracked-files=no"):
        wrong.append("the checkout has uncommitted changes")
    if not EXPECTED.exists():
        wrong.append(f"no {EXPECTED.relative_to(REPO)}: the branch is not up to date")
    for commit in (OLD, LIST_MADE_AT):
        if not output("git", "rev-parse", "--verify", f"{commit}^{{commit}}"):
            wrong.append(f"no commit {commit} here: git fetch origin")
    if subprocess.run(["git", "diff", "--quiet", LIST_MADE_AT, "HEAD", "--", *DECIDES],
                      cwd=REPO, check=False).returncode:
        wrong.append(f"the library differs from {LIST_MADE_AT}: the list of changes is stale "
                     f"({', '.join(DECIDES)})")
    return wrong


def data_lines(path):
    with path.open(encoding="utf-8") as file:
        return [line for line in file if line.strip() and not line.startswith(("#", "dist,"))]


def sweep_key(line):
    return tuple(line.split(",")[:5])


def read_scores(path):
    """{key: (scalar, batch or None)} of a --rows-out file."""
    rows = {}
    for line in data_lines(path):
        parts = line.strip().split(",")
        rows[tuple(parts[:5])] = (float(parts[5]), None if parts[6] == "-" else float(parts[6]))
    return rows


def start_record(record):
    """An empty record; an earlier attempt's moves into it, so that its failures stay on record."""
    if not record.exists():
        record.mkdir(parents=True)
        return
    last = record.with_name("record-last")
    record.rename(last)
    record.mkdir()
    for kept in [*last.glob("earlier-*"), *last.glob("head")]:  # head: I's timing run, still valid
        kept.rename(record / kept.name)
    last.rename(record / f"earlier-{len(list(record.glob('earlier-*'))) + 1}")


class Visit:
    def __init__(self, args, out):
        self.args, self.out, self.record = args, out, out / "record"
        self.bits, self.new = out / "bits", out / "bits/new"
        self.rows, self.smokes = [], []
        self.log = Log(self.record / "run.txt")
        self.env = probe_run.visual_studio_environment() if WINDOWS else dict(os.environ)
        for name in [name for name in self.env if name.startswith("LIBSTATS_")]:
            self.log(f"ignoring {name} from the environment")
            del self.env[name]
        self.env["PYTHON"] = sys.executable
        if WINDOWS:
            self.env.update(CC="clang-cl", CXX="clang-cl")

    def run(self, name, command, cwd=REPO):
        """Runs a command into <name>.txt; its exit code and text."""
        path = self.out / f"{name}.txt"
        with path.open("w", encoding="utf-8") as file:
            code = subprocess.run([str(c) for c in command], cwd=cwd, env=self.env, stdout=file,
                                  stderr=subprocess.STDOUT, check=False).returncode
        return code, path.read_text(encoding="utf-8", errors="replace")

    def check(self, name, function):
        self.log(f"{name}: running")
        start = time.monotonic()
        try:
            passed, text = function()
        except Exception as error:  # a fault in one check must not cost the others or the report
            passed, text = False, f"{type(error).__name__}: {error}"
            with (self.record / "errors.txt").open("a", encoding="utf-8", newline="\n") as file:
                file.write(f"{name}\n{traceback.format_exc()}\n")
        minutes = (time.monotonic() - start) / 60
        self.rows.append((name, passed, text, minutes))
        self.log(f"{name}: {'pass' if passed else 'FAIL'}, {minutes:.1f} min: {text}")

    def results(self):
        if self.new.exists():
            at, head = output("git", "-C", str(self.new), "rev-parse", "HEAD"), output("git", "rev-parse", "HEAD")
            if at != head:
                self.log("HEAD has moved since the last run: building the new side again")
                subprocess.run(["git", "worktree", "remove", "--force", str(self.new)], cwd=REPO, check=False)
                for log in (self.bits / "logs").glob("new.*"):
                    log.unlink()
        code, text = self.run("sweep_ab", [
            git_bash(), "scripts/sweep_ab.sh", "--old", OLD, "--new", "HEAD",
            "--isa", MACHINES[self.args.machine]["tier"], "--jobs", self.args.jobs,
            "--expect", EXPECTED.relative_to(REPO).as_posix(), "--out", self.bits.as_posix()])
        for name, source in (("bits.txt", self.bits / "summary.txt"),
                             ("ctest.txt", self.bits / "logs/new.ctest.log")):
            if source.exists():
                shutil.copy2(source, self.record / name)
        problems = re.findall(r"^(?:FAIL|ERROR).*", text, re.M)
        tests = re.search(r"tests passed.*? out of (\d+)", text)
        warnings = re.search(r"^new: .*?(\d+) compiler warnings", text, re.M)
        if not tests or int(tests[1]) < MIN_TESTS[self.args.machine]:
            problems.append("no test summary" if not tests else f"only {tests[1]} tests")
        elif "100% tests passed" not in text:
            problems.append("a test failed: ctest.txt")
        if not warnings or int(warnings[1]):
            problems.append(f"{warnings[1] if warnings else 'unknown'} compiler warnings")
        if code or problems:
            return False, "; ".join(problems) or f"exit {code}: sweep_ab.txt"
        moved = re.findall(r"expected: (\d+) moved", text)
        return True, f"{tests[1]} tests, 0 warnings; {' + '.join(moved)} changes, all listed"

    def scored(self, kind, side, csv):
        """Starts mpmath on <csv>; rows go to <side>-<kind>.rows."""
        base = self.out / f"{side}-{kind}"
        file = base.with_suffix(".txt").open("w", encoding="utf-8")
        process = subprocess.Popen(
            [sys.executable, str(REPO / "tools/accuracy_vs_mpmath.py"), str(csv), "--no-doc",
             "--row-timeout", "60", "--rows-out", str(base.with_suffix(".rows"))], cwd=self.out,
            env=dict(self.env, PYTHONUTF8="1"), stdout=file, stderr=subprocess.STDOUT)
        return process, file

    def score(self):
        # The old build at the new one's inputs. Off-grid sweeps cannot be replayed: there the old
        # rows with the same input are used, and the others are held to the limit alone.
        sweep = self.bits / "old/build-release/tools/accuracy_sweep"
        replay = self.out / "replay.csv"
        code, _ = self.run("replay", [sweep, replay, "--grid-from", self.bits / "new-csv/fixed.csv"])
        if code:
            return False, f"the old build's sweep failed, exit {code}: replay.txt"
        sources = {"fixed": replay, "offgrid": self.bits / "old-csv/offgrid.csv"}
        changed, jobs = {}, []
        for kind, source in sources.items():
            moved = self.bits / f"new-csv/moved-{kind}.csv"
            changed[kind] = {sweep_key(line) for line in data_lines(moved)}
            old = self.out / f"old-{kind}.csv"
            with source.open(encoding="utf-8") as lines, \
                    old.open("w", encoding="utf-8", newline="\n") as file:
                file.writelines(line for line in lines if line.startswith(("#", "dist,"))
                                or sweep_key(line) in changed[kind])
            jobs += [self.scored(kind, "new", moved), self.scored(kind, "old", old)]
        codes = []
        for process, file in jobs:
            codes.append(process.wait())
            file.close()
        if any(codes):
            return False, f"mpmath exit codes {codes}: new-*.txt, old-*.txt"

        problems, notes, bad_rows = [], [], []
        for kind, keys in changed.items():
            shutil.copy2(self.out / f"new-{kind}.txt", self.record / f"score-{kind}.txt")
            new, old = (read_scores(self.out / f"{side}-{kind}.rows") for side in ("new", "old"))
            bad, better, worse = [], 0, 0
            for key, scores in new.items():
                limit = LIMITS.get(key[1], LIMIT)
                for which, score, before in zip(("scalar", "batch"), scores, old.get(key, (None, None))):
                    if score is None:
                        continue
                    clearly_worse = score > 2 * (before or 0) + 2
                    if before is not None:
                        worse += score > 4 and clearly_worse
                        better += before > 4 and before > 2 * score + 2
                    if not score <= limit and (clearly_worse or score != score):
                        bad.append(f"{','.join(key)} {which}: {score:g}, before "
                                   f"{'not compared' if before is None else format(before, 'g')}")
            text = (self.record / f"score-{kind}.txt").read_text(encoding="utf-8")
            found = re.search(r"total contract violations: (\d+)", text)
            if not found or int(found[1]):
                problems.append(f"{kind}: {found[0] if found else 'no count of violations'}")
            if bad:
                problems.append(f"{kind}: {len(bad)} values too far off")
                bad_rows += bad
            skipped = len(keys) - len(new)
            if skipped > MAX_SKIPPED[kind] or not new:
                problems.append(f"{kind}: {skipped} of {len(keys)} rows not scored")
            if kind == "fixed" and (worse > better or len(old) != len(new)):
                problems.append(f"{kind}: {worse} values clearly worse, {better} clearly better, "
                                f"{len(old)} of {len(new)} rows compared")
            notes.append(f"{kind}: {len(new)} rows, {skipped} skipped, {better} values clearly better, "
                         f"{worse} clearly worse")
        if bad_rows:
            (self.record / "too-far-off.txt").write_text("\n".join(bad_rows) + "\n", encoding="utf-8",
                                                         newline="\n")
        return not problems, "; ".join(problems + notes)

    def keep_failure(self):
        """What a diagnosis needs, under names that .gitignore lets through."""
        folder = self.record / "failed"
        folder.mkdir(exist_ok=True)
        for source in [*self.out.glob("*.txt"), *self.out.glob("*.rows"),
                       *self.bits.glob("logs/*.log"), *self.bits.glob("new-csv/moved-*.csv")]:
            name = f"{source.stem}.log.txt" if source.suffix == ".log" else source.name
            shutil.copy2(source, folder / name)
        for smoke in self.smokes:
            for source in smoke.glob("results/logs/*.txt"):
                shutil.copy2(source, folder / f"{smoke.name}-{source.name}")
        for side in ("old", "new"):
            hashes = self.bits / f"{side}-csv/bits.txt"
            if hashes.exists():
                shutil.copy2(hashes, folder / f"bits-{side}.txt")

    def layout(self):
        text = (self.bits / "logs/new.configure.log").read_text(encoding="utf-8", errors="replace")
        text = " ".join(text.split())  # CMake wraps its warnings
        options, warns = LAYOUT[self.args.machine]
        said = f"Code layout: {options}" in text
        ignored = "and ignores it" in text
        rejected = bool(re.search(r"Code layout: \S+ rejects", text))
        return (said and ignored == warns and not rejected,
                f"options {'as expected' if said else 'NOT as expected'}, warning that one is "
                f"ignored: {'yes' if ignored else 'no'}{', one is rejected' if rejected else ''}")

    def tool(self, name, script):
        attempt = 1
        while (folder := self.out / f"{name}-smoke-{attempt}").exists():
            attempt += 1  # not deleted: on Windows git's read-only files in it refuse that
        self.smokes.append(folder)
        code, text = self.run(name, [sys.executable, REPO / "scripts" / script, "--machine",
                                     self.args.machine, "--smoke", "--jobs", self.args.jobs,
                                     "--out", folder])
        last = text.strip().splitlines()[-1]
        return code == 0 and "RESULT: complete" in last, last[20:] if code == 0 else last

    def capture(self):
        if WINDOWS:
            command = ["pwsh", "-NoProfile", "-File", "scripts/capture_dispatcher_profile.ps1",
                       "-BuildDir", "build-release", "-Runs", 1, "-WarmupSec", 3, "-QuietPct", 101,
                       "-Only", "Uniform"]
        else:
            command = ["bash", "scripts/capture_dispatcher_profile.sh", "--build-dir",
                       "build-release", "--runs", 1, "--warmup", 3, "--gate", "cpu:101",
                       "--only", "Uniform"]
        code, text = self.run("capture", command, cwd=self.new)
        bundles = sorted((self.new / "build-release/profiles/dispatcher").glob("*/metadata.json"))
        if code or not bundles:
            return False, f"exit {code}: capture.txt: {text.strip().splitlines()[-1]}"
        bundle = bundles[-1].parent
        facts = json.loads(bundles[-1].read_text(encoding="utf-8"))
        text = (bundle / "logs/strategy_profile_run1.txt").read_text(encoding="utf-8",
                                                                     errors="replace")
        pins = [line for line in text.splitlines() if re.match(r"(pin placement|clock pin)", line)]
        kept = [bundles[-1].read_text(encoding="utf-8"),
                (bundle / "logs/run.txt").read_text(encoding="utf-8"), *pins]
        (self.record / "capture.txt").write_text("\n".join(kept) + "\n", encoding="utf-8",
                                                 newline="\n")
        method = facts.get("timing_method")
        return method == "spaced-v3", f"timing method {method}; {len(pins)} pin lines in capture.txt"

    def report(self, facts):
        passed = all(row[1] for row in self.rows)
        earlier = len(list(self.record.glob("earlier-*")))
        lines = [f"# {self.args.machine}: checks before the freeze", "",
                 f"**{'PASS' if passed else 'FAIL'}** at `{facts['commit']}`, {facts['started']}.", "",
                 *(f"- {key}: {facts[key]}" for key in ("cpu", "platform", "compiler")),
                 f"- earlier attempts: {earlier}{' (earlier-*/)' if earlier else ''}", "",
                 "| Check | Result | What it found | Minutes |", "|---|---|---|---|",
                 *(f"| {name} | {'pass' if ok else '**FAIL**'} | {text.replace('|', '/')} | "
                   f"{minutes:.1f} |" for name, ok, text, minutes in self.rows)]
        (self.record / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8",
                                               newline="\n")
        return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", required=True, choices=sorted(MACHINES))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4),
                        help="build parallelism (default: the logical CPUs, 8 at most)")
    parser.add_argument("--check", action="store_true", help="only say whether the machine is ready")
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    if out == REPO or REPO in out.parents:
        raise Fatal("--out must be outside the checkout")
    wrong = readiness(args.machine)
    if wrong:
        raise Fatal("not ready:\n  - " + "\n  - ".join(wrong))
    print(f"{args.machine} is ready: {cpu_name()}", flush=True)
    if args.check:
        return 0

    start_record(out / "record")
    visit = Visit(args, out)
    facts = {"commit": output("git", "rev-parse", "--short=8", "HEAD"), "cpu": cpu_name(),
             "platform": probe_run.platform.platform(),
             "started": f"{datetime.now():%Y-%m-%d %H:%M}"}
    visit.log(f"machine {args.machine} at {facts['commit']}")
    visit.check("results", visit.results)
    visit.check("score", visit.score)
    visit.check("layout", visit.layout)
    visit.check("gap", lambda: visit.tool("gap", "dispatch_gap_run.py"))
    visit.check("auto", lambda: visit.tool("auto", "dispatch_model_run.py"))
    visit.check("capture", visit.capture)
    summary = out / "bits/summary.txt"
    text = summary.read_text(encoding="utf-8") if summary.exists() else ""
    compiler = re.search(r"^new: .*compiler warnings, (.+)", text, re.M)
    facts["compiler"] = compiler.group(1) if compiler else "unknown"
    passed = visit.report(facts)
    if not passed:
        visit.keep_failure()
    visit.log(f"report: {out / 'record/report.md'}")
    visit.log(f"RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 2


if __name__ == "__main__":
    try:
        with probe_run.awake():
            sys.exit(main())
    except Fatal as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
