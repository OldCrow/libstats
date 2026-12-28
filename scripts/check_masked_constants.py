#!/usr/bin/env python3
"""Fail if an AVX-512 object loads a constant from memory under a mask.

Such a load is a constant in a select, and it is about 12x slow for as long as the constant's page
is unmapped: a masked load that faults is retried by microcode even where the mask is zero
(docs/PERFORMANCE_MEASUREMENT_AUDIT.md, M1). Keep a rarely needed constant behind a branch, or pass
it in as a run-time parameter.

usage: check_masked_constants.py OBJDUMP OBJECT...
Exit codes: 0 none found; 1 found, or an object has no AVX-512 code; 2 the disassembler failed.
"""

import re
import subprocess
import sys

MASKED = re.compile(r"\(%rip\).*\{%k[1-7]\}")


def main() -> int:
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
        # An object without zmm code was not built for the tier, and a pass would mean nothing.
        if not any("%zmm" in line for line in lines):
            print(f"{path}: no AVX-512 code found")
            failed = True
            continue
        hits = [line.strip() for line in lines if MASKED.search(line)]
        print(f"{path}: {len(hits)} masked loads of a constant")
        for line in hits:
            print(f"  {line}")
        failed = failed or bool(hits)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
