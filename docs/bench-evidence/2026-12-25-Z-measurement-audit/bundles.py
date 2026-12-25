import csv,glob,os,sys,statistics as st
from collections import defaultdict
sys.path.insert(0,'scripts')
import analyze_crossovers as ac
root='data/profiles/dispatcher'
for b in sorted(os.listdir(root)):
    if b<'2026-12-14': continue
    fs=sorted(glob.glob(f'{root}/{b}/strategy_profile_run*.csv'))
    if not fs: continue
    print('\n##',b[:20],b.split('_')[1],'runs',len(fs))
    cells=defaultdict(dict); irr=defaultdict(list); tick=defaultdict(list)
    for i,f in enumerate(fs):
        for r in csv.DictReader(open(f)):
            k=(r['Distribution'],r['Operation'],int(r['BatchSize']),r['Strategy'])
            m,mn=float(r['MedianTime_us']),float(r['MinTime_us'])
            cells[k][i]=(m,mn); 
            if k[2]>=4096: irr[k[3]].append(m/mn)
            if k[3]=='VECTORIZED': tick[k[2]].append(m)
    for s,v in irr.items():
        v.sort(); print(f'  {s:10} n>=4096 median/min: med {st.median(v):.2f} p90 {v[int(.9*len(v))]:.2f}  >1.10: {sum(x>1.1 for x in v)/len(v):.0%}  >1.5: {sum(x>1.5 for x in v)/len(v):.0%}')
    for s in ('VECTORIZED','PARALLEL'):
        for w,name in ((0,'median'),(1,'min')):
            sp=[max(x[w] for x in c.values())/min(x[w] for x in c.values()) for k,c in cells.items() if k[3]==s and k[2]>=4096 and len(c)>1 and min(x[w] for x in c.values())>0]
            if sp: sp.sort(); print(f'  {s:10} run-to-run max/min of {name:6}: med {st.median(sp):.2f} p90 {sp[int(.9*len(sp))]:.2f} >1.10: {sum(x>1.1 for x in sp)/len(sp):.0%}')
    for n in (64,128,256,512,1024):
        t=tick.get(n)
        if t: print(f'  V n={n}: median cell {st.median(t):.3f} us; cells under 1 us {sum(x<1 for x in t)/len(t):.0%}; distinct values {len(set(t))} of {len(t)}; sample {sorted(set(t))[:6]}')
    # crossover from medians vs from minima, one combined value per row
    d={w:defaultdict(lambda:defaultdict(dict)) for w in (0,1)}
    diff=[];per=[]
    rows={(k[0],k[1]) for k in cells}
    for row in sorted(rows):
        out=[]
        for w in (0,1):
            vals=[]
            for i in range(len(fs)):
                sm=defaultdict(dict)
                for k,c in cells.items():
                    if (k[0],k[1])==row and i in c: sm[k[2]][k[3]]=c[i][w]
                vals.append(ac.sustained(sm,1.25))
            out.append((ac.candidate(vals),vals))
        if out[0][0]!=out[1][0]: diff.append((row,out[0][0],out[1][0]))
        fin=[float('inf') if v=='NEVER' else v for v in out[0][1]]
        if min(fin)!=max(fin): per.append(max(fin)/min(fin) if max(fin)!=float('inf') else float('inf'))
    print(f'  rows {len(rows)}; runs disagree on the crossover in {len(per)}, by >2x in {sum(p>2 for p in per)}; median- and min-based candidates differ in {len(diff)}, by >2x in {sum(1 for r in diff if "NEVER" in r[1:] or max(r[1:])/min(r[1:])>2)}')
