#!/usr/bin/env python3
"""Fail if an object outside the SIMD kernel files needs more than the x86-64 baseline.

A binary may run on a CPU below the build machine's tier only if every object but the kernels'
(src/simd_avx*.cpp, chosen at run time) is free of AVX and later instructions
(docs/SIMD_THREADING_AUDIT.md, S5).

With --kernels it reads the kernels' objects instead, where such code is expected, but only in
functions no other object defines. The linker keeps one copy of an inline function that several
objects emit, so an inline function of a header, compiled here with AVX, can become the program's
copy (#343). A kernel is a VectorOps member or has internal linkage; any other function fails.

usage: check_portable_objects.py [--kernels] OBJDUMP OBJECT...
Exit codes: 0 none found; 1 found, or an object could not be read as x86 code; 2 bad usage or the
disassembler failed.
"""

import re
import subprocess
import sys

# Every VEX or EVEX instruction's name starts with v, but for AVX-512's mask instructions (k...).
# The system instructions verr, verw and vm... (virtual machines) are not vector code.
BEYOND = re.compile(r"^\s*[0-9a-f]+:\s+(?:v(?!err|erw|m(?:call|launch|resume|xo))|k(?:mov|or|and|x|not))\w*")
ANY = re.compile(r"^\s*[0-9a-f]+:\s+\w+")

FUNCTION = re.compile(r"^[0-9a-f]+ <(.*)>:")
# A member of VectorOps, or internal linkage: an anonymous namespace (MSVC ?A0x, Itanium
# _GLOBAL__N_1) or a static function (Itanium L before the name's length). An MSVC name does not say
# that a function is static, so there every function of stats::simd::ops passes.
OWN = re.compile(r"VectorOps|\?A0x|_GLOBAL__|L\d+[A-Za-z_]|@ops@simd@stats@@")


def main() -> int:
    kernels = sys.argv[1:2] == ["--kernels"]
    if kernels:
        del sys.argv[1]
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    failed = False
    for path in sys.argv[2:]:
        run = subprocess.run(
            [sys.argv[1], "-d", "--no-show-raw-insn", path],
            capture_output=True,
            text=True,
            errors="replace",
        )
        if run.returncode != 0:
            print(run.stderr, file=sys.stderr)
            return 2
        lines = run.stdout.splitlines()
        # A header-only object may hold no code at all; a missing x86 disassembly is another matter.
        if not any(ANY.match(line) for line in lines) and "x86-64" not in run.stdout:
            print(f"{path}: not read as x86-64")
            failed = True
            continue
        if kernels:
            shared = {}
            function = ""
            for line in lines:
                if start := FUNCTION.match(line):
                    function = start.group(1)
                elif BEYOND.match(line) and not OWN.search(function):
                    shared[function] = shared.get(function, 0) + 1
            for function, count in shared.items():
                print(f"{path}: {count} instructions beyond the baseline in {function}")
                failed = True
            continue
        hits = [line.strip() for line in lines if BEYOND.match(line)]
        if hits:
            print(f"{path}: {len(hits)} instructions beyond the baseline")
            for line in hits[:5]:
                print(f"  {line}")
            failed = True
    what = "with kernels only" if kernels else "at the x86-64 baseline"
    print("FAIL" if failed else f"{len(sys.argv) - 2} objects {what}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
