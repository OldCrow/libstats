#!/usr/bin/env python3
"""Count libstats' jumps that cross or end on a 32-byte boundary (the JCC erratum).

Usage: jumps_on_boundary.py BINARY...   (x86-64; needs llvm-objdump, which is macOS's objdump)
-mbranches-within-32B-boundaries should leave next to none in libstats' own code. A compare that
fuses with the conditional jump after it counts as part of the jump. Lists the hits in
Student-t's LogPDF batch.
"""
import re
import subprocess
import sys

FUSES = re.compile(r"(cmp|test|add|sub|and|inc|dec)[bwlq]?$")
STUDENT = ("StudentT", "getLogProbabilityBatch")
LINE = re.compile(r"^\s*([0-9a-f]+):\s+(\S+)\s*(.*)$")

for binary in sys.argv[1:]:
    text = subprocess.run(["objdump", "-d", "--no-show-raw-insn", binary], capture_output=True,
                          text=True, check=True).stdout
    jumps = hits = 0
    student = []
    for block in re.split(r"\n(?=[0-9a-f]+ <)", text):
        name = block.split("\n", 1)[0]
        if "5stats" not in name:
            continue
        code = [(int(m[1], 16), m[2], m[3]) for m in map(LINE.match, block.split("\n")) if m]
        for before, (at, op, arg), after in zip(code, code[1:], code[2:]):
            if not op.startswith("j"):
                continue
            start = before[0] if op != "jmp" and FUSES.match(before[1]) else at
            jumps += 1
            if start // 32 != after[0] // 32:
                hits += 1
                if all(part in name for part in STUDENT):
                    student.append(f"{at:x} {op} {arg.split(' ')[0]}")
    print(f"{binary}: {hits} of {jumps} jumps on a boundary; Student-t LogPDF: {student or 'none'}")
