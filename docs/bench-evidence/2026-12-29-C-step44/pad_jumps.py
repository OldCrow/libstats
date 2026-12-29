#!/usr/bin/env python3
"""Compiler launcher: pad_jumps.py CLANG ARGS... compiles C++ through assembly and pads jumps off
32-byte boundaries, as -mbranches-within-32B-boundaries should. Any other command runs unchanged."""
import difflib, os, re, subprocess, sys
cmd = sys.argv[1:]
if "/corvus" in " ".join(cmd[-1:]) or "-c" not in cmd or "-o" not in cmd or not any(a.endswith((".cpp", ".cc")) for a in cmd):
    sys.exit(subprocess.run(cmd).returncode)
obj = cmd[cmd.index("-o") + 1]
asm = obj + ".s"
FUSES = re.compile(r"(cmp|test|add|sub|and|inc|dec)[bwlq]?$")
DIS = re.compile(r"^\s*([0-9a-f]+):\s+(\S+)")
def run(c):
    r = subprocess.run(c)
    if r.returncode: sys.exit(r.returncode)
run(["-S" if a == "-c" else asm if a == obj else a for a in cmd])
lines = open(asm, encoding="latin-1").read().split("\n")
ops = []
jumps, prev = [], None            # (line to pad before, fused)
for i, l in enumerate(lines):
    if re.match(r"^\S+:", l): prev = None; continue
    m = re.match(r"^\t([a-z]\w*)", l)
    if not m: continue
    op = m[1]
    if op.startswith("j"):
        f = prev is not None and op != "jmp" and bool(FUSES.match(prev[1]))
        ops.append(op.rstrip('q'))
        jumps.append((prev[0] if f else i, f))
    prev = (i, op)
size = [0] * len(jumps)
def span(code, a, b):  # a jump that ends its section has no next instruction: allow the longest
    n = code[b][0] - code[a][0] if b < len(code) else 0
    return n if 0 < n <= 21 else 21
def assemble(text):
    open(asm, "w", encoding="latin-1").write(text)
    run([cmd[0], "-c", asm, "-o", obj])
assemble("\n".join(lines))
for _ in range(3):
    d = subprocess.run(["objdump", "-d", "--no-show-raw-insn", obj], capture_output=True, check=True).stdout.decode("latin-1")
    code = [(int(m[1], 16), m[2]) for m in map(DIS.match, d.split("\n")) if m] 
    found = [k for k, (_, op) in enumerate(code) if op.startswith("j")]
    if len(found) != len(jumps):  # a jump table decodes as code: drop what matches no jump
        blocks = difflib.SequenceMatcher(None, ops, [code[k][1].rstrip("q") for k in found], False).get_matching_blocks()
        kept = [found[b.b + n] for b in blocks for n in range(b.size)]
        if len(kept) != len(jumps): sys.exit(f"{obj}: {len(jumps)} jumps in the assembly, {len(kept)} matched")
        found = kept
    new = [max(s, span(code, k - 1 if f else k, k + 1)) for s, k, (_, f) in zip(size, found, jumps)]
    if new == size: break
    size = new
    at = {}
    for (line, _), s in zip(jumps, size): at[line] = s
    assemble("\n".join((f"\t.p2align 5, 0x90, {at[i]}\n" if i in at else "") + l for i, l in enumerate(lines)))
os.remove(asm)
