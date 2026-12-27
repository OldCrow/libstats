"""Exploratory, written after the verdict: what each figure costs, gap by gap."""
import csv, statistics as st, sys
from collections import defaultdict
G=("busy2","busy20","busy60","sleep20"); acc=defaultdict(list)
for p in sys.argv[1:]:
    for r in csv.DictReader(open(p,newline="")):
        if int(r["n"])>=1024:
            v,q,c=(float(r[a+"_ns"]) for a in("vectorized","parallel","control"))
            acc[r["case"],r["params"],r["op"],float(r["work_us"]),r["gap"]].append(((v+c)/2,q))
m={k:tuple(st.median(x[i] for x in a) for i in(0,1)) for k,a in acc.items()}
works=sorted({k[3] for k in m})
print("cells per gap",{g:sum(k[4]==g for k in m) for g in G})
print("mean slowdown %, p95, worst; mean us lost per call. T = lowest work sent PARALLEL")
for T in works+[99]:
    out=[];means=[]
    for g in G:
        s=[];l=[]
        for k,(v,p) in m.items():
            if k[4]!=g: continue
            t=p if k[3]>=T else v; s.append(t/min(v,p)); l.append((t-min(v,p))/1000)
        s.sort(); means.append(100*(st.mean(s)-1))
        out.append(f"{g} {means[-1]:5.1f} p95 {s[int(.95*len(s))]:.2f} max {s[-1]:.2f} {st.mean(l):5.2f}us")
    print(f"T={T:5}: "+" | ".join(out)+f" | mean {st.mean(means):.1f}")
s=[(k,v/p) for k,(v,p) in m.items() if k[3]>=50]
print("50's own band:",{g:(round(st.median(x for k,x in s if k[4]==g),2),f"{100*st.mean(x<1/1.1 for k,x in s if k[4]==g):.0f}% lose") for g in G})
