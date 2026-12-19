import csv,glob,os,statistics as st
for f in sorted(glob.glob('/private/tmp/claude-501/s/608462695527/scratchpad/avx3/*.csv')):
    r=[(float(x['call_ns']),float(x['tput'])) for x in csv.DictReader(open(f))][200:]
    c=sorted(v for v,_ in r); mn=c[0]; md=st.median(c)
    slow=[v>1.10*c[len(c)//20] for v,_ in r]
    # run lengths of slow calls
    runs=[];k=0
    for s in slow:
        if s:k+=1
        elif k: runs.append(k);k=0
    if k: runs.append(k)
    # bimodality: share of calls > 1.25x p5
    p5=c[len(c)//20]
    print(f"{os.path.basename(f):32s} min {mn:7.0f} p5 {p5:7.0f} med {md:7.0f} p90 {c[int(.9*len(c))]:7.0f} med/min {md/mn:5.2f}  slow>1.1p5 {sum(slow)/len(slow):5.1%}  maxrun {max(runs) if runs else 0}")
