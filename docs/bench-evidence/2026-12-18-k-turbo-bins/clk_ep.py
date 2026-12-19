import csv,sys,statistics as st
for f in sys.argv[1:]:
    t=[];v=[]
    for r in csv.DictReader(open(f)): t.append(float(r['t_ms'])); v.append(float(r['ns_per_step']))
    lo=[x>1.33 and x<1.5 for x in v]
    eps=[];gaps=[];i=0;n=len(v)
    while i<n:
        j=i
        while j<n and lo[j]==lo[i]: j+=1
        (eps if lo[i] else gaps).append(t[j-1]-t[i]); i=j
    eps=[e for e in eps]; 
    q=lambda a,p: sorted(a)[int(p*(len(a)-1))]
    print(f, f"low episodes={len(eps)} per s={len(eps)/60:.0f} dur ms p50={q(eps,.5):.3f} p90={q(eps,.9):.3f} p99={q(eps,.99):.2f} max={max(eps):.1f}; high-run ms p50={q(gaps,.5):.3f} p90={q(gaps,.9):.2f} max={max(gaps):.1f}")
    # fraction low per 1-second bin, and per 100 ms window
    b={}
    for ti,l in zip(t,lo): k=int(ti//100); b.setdefault(k,[0,0]); b[k][0]+=l; b[k][1]+=1
    fr=[a/c for a,c in b.values()]
    print("  per-100ms low share: min %.2f p10 %.2f p50 %.2f p90 %.2f max %.2f"%(min(fr),q(fr,.1),q(fr,.5),q(fr,.9),max(fr)))
