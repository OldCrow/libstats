#!/usr/bin/env python3
"""Build and run the placement probes on one machine (PLAN.md, "Probe runbook").

usage: probe_run.py --machine {Z,K,C,I,M} --out DIR [--smoke]

One command per machine. It builds tools/bench/probes/placement_probe Release in DIR, checks it with
its self-test, then runs each mode --passes times, each run behind the machine's quiet gate and after
a discarded warm-up. On Z it also builds a copy of the sources with slicejob_layout.patch for P5.
It writes DIR/results/ (CSV per mode and pass, logs, machine.json, report.md) and ends with
"RESULT: complete" or "RESULT: incomplete". Nothing in the checkout is changed.

--smoke checks the plumbing in about two minutes: one pass, tiny cells, no gate, no pin. Its numbers
mean nothing and its report says so.
Exit codes: 0 complete; 1 setup or build error; 2 a gate did not settle or a run failed.
"""

import argparse
import contextlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WINDOWS = os.name == "nt"
MACOS = sys.platform == "darwin"
# Which machine answers which probe: docs/PLACEMENT_SENSITIVITY_AUDIT.md, section 4. C repeats K.
MACHINES = {
    # gate: (kind, maximum); load is the 1-minute load average, cpu is percent over 10 s.
    "Z": {"tier": "AVX-512", "gate": ("cpu", 8.0),
          "modes": ["alias", "pages", "blocking", "fixup", "scratch", "params", "pool", "ownership"]},
    "K": {"tier": "AVX2", "gate": ("load", 2.0),
          "modes": ["alias", "pages", "blocking", "fixup", "params"]},
    "C": {"tier": "AVX2", "gate": ("load", 2.0),
          "modes": ["alias", "pages", "blocking", "fixup", "params"]},
    "I": {"tier": "AVX", "gate": ("load", 0.30), "governor": "schedutil",
          "modes": ["alias", "pages", "blocking", "scratch", "params"]},
    "M": {"tier": "NEON", "gate": ("cpu", 15.0),
          "modes": ["alias", "pages", "blocking", "params"]},
}
SMOKE_ENV = {
    "LIBSTATS_BENCH_CELL_WARMUP_SECONDS": "0.0005",
    "LIBSTATS_BENCH_CELL_SECONDS": "0.0005",
    "LIBSTATS_BENCH_PIN_SPINNERS": "0",
}


class Fatal(Exception):
    pass


class Log:
    def __init__(self, path):
        self.file = path.open("a", encoding="utf-8")

    def __call__(self, text):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {text}"
        print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()


def output(*command, cwd=REPO):
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
    return done.stdout.strip() if done.returncode == 0 else ""


# ---- Windows: compiler environment, throttling, standby -----------------------------------------


def visual_studio_environment():
    """The environment vcvars64.bat sets, unless the shell already has it."""
    if os.environ.get("VCToolsInstallDir"):
        return dict(os.environ)
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    root = output(str(vswhere), "-latest", "-property", "installationPath")
    batch = Path(root) / "VC/Auxiliary/Build/vcvars64.bat"
    if not root or not batch.exists():
        raise Fatal("Visual Studio's vcvars64.bat not found")
    text = subprocess.run(f'cmd /c ""{batch}" >nul 2>&1 && set"', capture_output=True, text=True,
                          check=True).stdout
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line[1:])


def disable_power_throttling(process):
    """Opts a process out of EcoQoS (scripts/windows_quiet_run.ps1 has the reasons)."""
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                             wintypes.DWORD]
    state = State(1, 1, 0)
    # 4 = ProcessPowerThrottling
    return bool(kernel.SetProcessInformation(int(process._handle), 4, ctypes.byref(state),
                                             ctypes.sizeof(state)))


@contextlib.contextmanager
def awake():
    """Keeps the machine and its display on while the screen may lock."""
    if WINDOWS:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000003))
        try:
            yield
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000000))
    elif MACOS:
        holder = subprocess.Popen(["caffeinate", "-d", "-i", "-s", "-w", str(os.getpid())])
        try:
            yield
        finally:
            holder.terminate()
            holder.wait()
    else:
        yield


def standby_events(since):
    if not WINDOWS:
        return 0
    text = output("powershell", "-NoProfile", "-Command",
                  "@(Get-WinEvent -FilterHashtable @{LogName='System';"
                  "ProviderName='Microsoft-Windows-Kernel-Power';Id=506,507;"
                  f"StartTime=[datetime]'{since:%Y-%m-%dT%H:%M:%S}'}} -ErrorAction SilentlyContinue)"
                  ".Count")
    return int(text) if text.isdigit() else -1


def in_standby():
    """Whether Modern Standby was entered and not left. Holding the display does not end it."""
    return WINDOWS and output(
        "powershell", "-NoProfile", "-Command",
        "(Get-WinEvent -MaxEvents 1 -FilterHashtable @{LogName='System';"
        "ProviderName='Microsoft-Windows-Kernel-Power';Id=506,507}).Id") == "506"


# ---- the quiet gate -----------------------------------------------------------------------------


def cpu_ticks():
    """(busy, total) processor time since boot, in the platform's unit."""
    if WINDOWS:
        import ctypes
        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel),
                                              ctypes.byref(user))
        total = kernel.value + user.value  # kernel time includes idle time
        return total - idle.value, total
    fields = [int(v) for v in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
    return sum(fields) - fields[3] - fields[4], sum(fields)


def gate_sample(kind):
    if kind == "load":
        time.sleep(10)
        return os.getloadavg()[0]
    if MACOS:
        text = output("top", "-l", "2", "-s", "10", "-n", "0")
        return 100.0 - float(re.findall(r"([0-9.]+)% idle", text)[-1])
    busy0, total0 = cpu_ticks()
    time.sleep(10)
    busy1, total1 = cpu_ticks()
    return 100.0 * (busy1 - busy0) / max(1, total1 - total0)


def wait_quiet(gate, minutes, log):
    kind, limit = gate
    deadline = time.monotonic() + 60 * minutes
    while True:
        samples = [gate_sample(kind), gate_sample(kind)]
        if max(samples) <= limit:
            log(f"  gate {kind} {samples[0]:.2f}, {samples[1]:.2f}: quiet")
            return True
        log(f"  gate {kind} {samples[0]:.2f}, {samples[1]:.2f} over {limit}: waiting")
        if time.monotonic() > deadline:
            return False
        time.sleep(20)


# ---- building -----------------------------------------------------------------------------------


def build(source, tree, jobs, env, logfile, log):
    configure = ["cmake", "-S", str(source), "-B", str(tree), "-G", "Ninja",
                 "-DCMAKE_BUILD_TYPE=Release", "-DLIBSTATS_BUILD_TESTS=OFF",
                 "-DLIBSTATS_BUILD_EXAMPLES=OFF", "-DCMAKE_DISABLE_FIND_PACKAGE_corvus=ON"]
    if WINDOWS:
        configure += ["-DCMAKE_C_COMPILER=clang-cl", "-DCMAKE_CXX_COMPILER=clang-cl"]
    with logfile.open("w", encoding="utf-8") as out:
        for command in (configure, ["cmake", "--build", str(tree), "--target", "placement_probe",
                                    "--parallel", str(jobs)]):
            if subprocess.run(command, env=env, stdout=out, stderr=subprocess.STDOUT,
                              check=False).returncode != 0:
                raise Fatal(f"build failed: {logfile}")
    text = logfile.read_text(encoding="utf-8", errors="replace")
    compiler = re.search(r"CXX compiler identification is (.+)", text)
    log(f"built {tree.name}: {len(re.findall('warning:', text))} warnings"
        + (f", {compiler.group(1)}" if compiler else ""))
    return tree / "tools" / ("placement_probe.exe" if WINDOWS else "placement_probe")


def patched_sources(target):
    """A copy of the sources with the slice job's hot fields on their own cache lines (P5)."""
    if target.exists():
        shutil.rmtree(target)
    target.mkdir()
    for name in ("cmake", "include", "src", "tools"):
        shutil.copytree(REPO / name, target / name)
    for name in ("CMakeLists.txt", "CMakePresets.json", "LICENSE", "README.md"):
        shutil.copy2(REPO / name, target / name)
    patch = REPO / "tools/bench/probes/slicejob_layout.patch"
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(target.parent))
    subprocess.run(["git", "apply", "--ignore-whitespace", str(patch)], cwd=target, env=env,
                   check=True)
    if "alignas(64) std::atomic<std::size_t> next" not in (
            target / "src/thread_pool.cpp").read_text(encoding="utf-8"):
        raise Fatal("slicejob_layout.patch did not take effect")


# ---- running ------------------------------------------------------------------------------------


def run_probe(exe, mode, number, csv, err, env, log):
    start = time.monotonic()
    with csv.open("w", encoding="utf-8", newline="") as out, err.open("w", encoding="utf-8") as e:
        process = subprocess.Popen([str(exe), mode, "--round", str(number)], env=env, stdout=out,
                                   stderr=e)
        if WINDOWS and not disable_power_throttling(process):
            log("  could not opt the probe out of power throttling")
        code = process.wait()
    rows = max(0, len(csv.read_text(encoding="utf-8").splitlines()) - 1)
    log(f"  {csv.name}: exit {code}, {rows} rows, {time.monotonic() - start:.0f} s")
    return code == 0 and rows > 0


def warm_up(exe, seconds, env):
    if seconds <= 0:
        return
    with subprocess.Popen([str(exe), "params"], env=env, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL) as process:
        if WINDOWS:
            disable_power_throttling(process)
        time.sleep(seconds)
        process.kill()


def describe(args, machine, commit):
    facts = {"machine": args.machine, "smoke": args.smoke, "commit": commit,
             "dirty": bool(output("git", "status", "--porcelain", "--untracked-files=no")),
             "platform": platform.platform(), "passes": args.passes, "gate": machine["gate"],
             "started": f"{datetime.now():%Y-%m-%d %H:%M}"}
    if WINDOWS:
        facts["power"] = output("powercfg", "/getactivescheme")
    elif MACOS:
        facts["cpu"] = output("sysctl", "-n", "machdep.cpu.brand_string")
        facts["power"] = output("pmset", "-g")
    else:
        cpufreq = Path("/sys/devices/system/cpu/cpu0/cpufreq")
        for name in ("scaling_driver", "scaling_governor", "energy_performance_preference"):
            if (cpufreq / name).exists():
                facts[name] = (cpufreq / name).read_text().strip()
    return facts


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", required=True, choices=sorted(MACHINES))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--passes", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--only", help="comma-separated modes, for a repeat of some")
    parser.add_argument("--wait-min", type=float, default=60, help="longest wait for the gate")
    parser.add_argument("--warmup", type=float, default=25, help="discarded seconds before a mode")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    began = datetime.now()
    machine = MACHINES[args.machine]
    modes = args.only.split(",") if args.only else machine["modes"]
    if set(modes) - set(MACHINES["Z"]["modes"]):
        raise Fatal(f"unknown mode in --only: {args.only}")
    if args.smoke:
        args.passes, args.warmup = 1, 0

    out = args.out.expanduser().resolve()
    if out == REPO or REPO in out.parents:
        raise Fatal("--out must be outside the checkout")
    results = out / "results"
    if results.exists() and any(results.glob("*.csv")):
        raise Fatal(f"{results} already holds a run: use a fresh --out")
    (results / "logs").mkdir(parents=True, exist_ok=True)
    log = Log(results / "logs" / "run.txt")

    commit = output("git", "rev-parse", "--short=8", "HEAD")
    facts = describe(args, machine, commit)
    if facts["dirty"] and not args.smoke:
        raise Fatal("the checkout has uncommitted changes")
    if MACOS and not output("sysctl", "-n", "hw.l1dcachesize").strip("0"):
        raise Fatal("cache-size sysctls are hidden: run outside the Claude Code sandbox")
    if not args.smoke and facts.get("scaling_governor", "") != machine.get(
            "governor", facts.get("scaling_governor", "")):
        raise Fatal(f"cpu0 governor is {facts['scaling_governor']}, not {machine['governor']}")
    if in_standby() and not args.smoke:
        raise Fatal("the machine is in Modern Standby: wake the display first")
    log(f"machine {args.machine} at {commit}{' SMOKE' if args.smoke else ''}, modes {modes}")

    env = visual_studio_environment() if WINDOWS else dict(os.environ)
    binaries = {"": build(REPO, out / "build", args.jobs, env, results / "logs/build.txt", log)}
    if "pool" in modes:
        patched_sources(out / "pool-src")
        binaries["patched"] = build(out / "pool-src", out / "build-pool", args.jobs, env,
                                    results / "logs/build_pool.txt", log)
    for name, exe in binaries.items():
        test = subprocess.run([str(exe), "self-test"], capture_output=True, text=True, check=False)
        (results / "logs" / f"self_test{name}.txt").write_text(test.stderr, encoding="utf-8")
        tier = re.search(r"tier (\S+)", test.stderr)
        if test.returncode != 0:
            raise Fatal("the probe's self-test failed: results/logs/self_test*.txt")
        if tier is None or (tier.group(1) != machine["tier"] and not args.smoke):
            raise Fatal(f"tier is {tier and tier.group(1)}, expected {machine['tier']}")
        facts["tier"] = tier.group(1)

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
            variants = ["", "patched"] if mode == "pool" else [""]
            if number % 2:
                variants.reverse()
            for variant in variants:
                if not args.smoke and not wait_quiet(machine["gate"], args.wait_min, log):
                    log("  the gate did not settle: skipped")
                    complete = False
                    continue
                warm_up(binaries[variant], args.warmup, run_env)
                stem = f"{mode}{'-patched' if variant else ''}_{number + 1}"
                complete &= run_probe(binaries[variant], mode, number, results / f"{stem}.csv",
                                      results / "logs" / f"{stem}.txt", run_env, log)
    facts["standby_events"] = standby_events(began)
    if facts["standby_events"]:
        log(f"standby events during the run: {facts['standby_events']}: not a record")
        complete = complete and args.smoke
    facts["finished"] = f"{datetime.now():%Y-%m-%d %H:%M}"
    facts["complete"] = complete
    (results / "machine.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")

    report = subprocess.run([sys.executable, str(REPO / "scripts/probe_analyze.py"), str(results)],
                            capture_output=True, text=True, encoding="utf-8", check=False,
                            env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    (results / "report.md").write_text(report.stdout, encoding="utf-8")
    if report.returncode != 0:
        log(f"analysis failed: {report.stderr.strip()}")
        complete = False
    log("report: results/report.md")
    log(f"RESULT: {'complete' if complete else 'incomplete'}{' (smoke: no record)' if args.smoke else ''}")
    return 0 if complete else 2


if __name__ == "__main__":
    try:
        # Around the builds too: the display can time out during them.
        with awake():
            sys.exit(main())
    except Fatal as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
