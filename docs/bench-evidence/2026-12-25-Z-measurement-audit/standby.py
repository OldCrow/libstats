"""Z's recorded runs against its standby log: list each folder's time stamps and any standby inside."""
import glob, os, re, sys
from datetime import datetime, timedelta, timezone
A = os.path.dirname(os.path.abspath(__file__))
ev = [(datetime.fromisoformat(l.split(",")[0]).replace(tzinfo=timezone.utc), l.strip()[-3:])
      for l in open(os.path.join(A, "standby.csv")) if l.strip()]
spans, open_at = [], None
for t, k in ev:
    if k == "506":
        open_at = open_at or t
    elif open_at:
        spans.append((open_at, t)); open_at = None
print("standby spans", len(spans), "total h", round(sum((b - a).total_seconds() for a, b in spans) / 3600, 1))
pat = re.compile(r"(2026-\d\d-\d\d)[ T](\d\d:\d\d:\d\d)")
dirs = [d for d in sorted(glob.glob("docs/bench-evidence/*")) if re.search(r"zen4|Z-probes", d)]
dirs += sorted(glob.glob("data/profiles/dispatcher/*windows*"))
def local(t):  # US Eastern: EDT until 2026-11-01 06:00Z
    off = -4 if t < datetime(2026, 11, 1, 2) else -5
    return t.replace(tzinfo=timezone(timedelta(hours=off))).astimezone(timezone.utc)
for d in dirs:
    logs = [f for e in ("txt", "log", "md", "json") for f in glob.glob(f"{d}/**/*.{e}", recursive=True)]
    rows = []
    for f in logs:
        if f.endswith((".md", ".json")):
            continue
        st = []
        for line in open(f, encoding="utf-8", errors="replace"):
            m = pat.match(line.lstrip("﻿[# "))
            if m:
                st.append(datetime.fromisoformat(m[1] + "T" + m[2]))
        if len(st) >= 2:
            a, b = local(min(st)), local(max(st))
            hit = [(max(a, x), min(b, y)) for x, y in spans if x < b and y > a]
            rows.append((os.path.relpath(f, d), a, b, sum((q - p).total_seconds() for p, q in hit) / 60, len(hit)))
    print("\n" + os.path.basename(d) + ("" if rows else "   NO TIME STAMPS"))
    for f, a, b, mins, n in rows:
        print(f"   {f[:48]:48} {a:%m-%d %H:%M}Z-{b:%m-%d %H:%M}Z  standby {mins:.1f} min in {n}")
