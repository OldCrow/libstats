"""Rescore the run with other work figures, from the forced arms and the compiled costs.

Written after the run was read, so it explores; it does not decide.
usage: work_figure.py <dispatch_thresholds.h of proto/dispatch-by-work>
"""
import csv,os,re,sys,statistics as st
from collections import defaultdict
HERE=os.path.dirname(os.path.abspath(__file__))
R=[]
for i in(1,2,3):
    d={}
    for r in csv.DictReader(open(f'{HERE}/run_{i}.csv')):
        d[(r['case'],r['params'],r['op'],int(r['n'])),r['arm']]=(float(r['ns']),int(r['helpers']))
    R.append(d)
cells=sorted({k[0] for k in R[0]})
src=open(sys.argv[1],encoding='utf8').read()
def tab(name,rx):
    b=src[src.index('constexpr '+name):]; b=b[:b.index('}};')]
    return {m[0].replace('_','').upper():tuple(map(float,m[1].split(','))) for m in re.findall(rx,b)}
base=tab('RowCostTable kAvx512Cost',r'/\*\s*(\w+)\(\d+\)\s*\*/\s*\{([^}]*)\}')
large=tab('LargeCostTable kAvx512LargeCost',r'DistributionType::(\w+), \{([^}]*)\}')
print(len(base),len(large),sorted({(c[0],c[1]) for c in cells if c[1]!='profiled'}))
OP={'PDF':0,'LogPDF':1,'CDF':2}
def cost(c):
    k=c[0].upper().replace('NEGBINOMIAL','NEGATIVEBINOMIAL');row=k;L=False
    if c[1]!='profiled':
        a=[float(x) for x in c[1].split(';')]
        if k=='GAMMA':L=a[0]>=20
        elif k=='BETA':L=min(a)>=20
        elif k=='POISSON':L=a[0]>=20
        elif k=='STUDENTT':L=a[0]>31
        elif k=='FISHERF':L=min(a)>=40
        elif k=='INVERSEGAMMA':L=a[0]>=20
        elif k=='CHISQUARED':
            L=a[0]>=40; row='GAMMA' if L else k
        elif k=='ERLANG':
            L=a[0]>=20; row='GAMMA' if L else k
        elif k=='BINOMIAL' and (a[0]==1 or a[0]<20 and c[2]!='CDF'): row='BERNOULLI'
        elif k=='NEGATIVEBINOMIAL':
            if a[0]==1: row='GEOMETRIC'
            else: L=a[0]>=20
    return (large if L else base)[row][OP[c[2]]]
# check the reconstruction against the choices the library made at W=50
bad=[(c,round(cost(c)*c[3])) for c in cells if c[3]>=512 and R[0][c,'parallel'][1]>0 and (cost(c)*c[3]>=50000)!=(R[0][c,'auto-work'][1]>0)]
print('reconstruction disagrees',len(bad),bad[:12])
def score(sel,W,rounds=(0,1,2)):
    s=[];idle=0;par_n=0;early=0
    for h in rounds:
        for c in sel:
            v,p=R[h][c,'vectorized'][0],R[h][c,'parallel'][0]
            forks=R[h][c,'parallel'][1]>0
            par=forks and cost(c)*c[3]>=W*1000
            b=min(v,p) if forks else v
            x=(p if par else v)/b;s.append(x)
            if par: par_n+=1; idle+=p>v; early+=x>1.25
    return st.mean(s),100*sum(x>1.25 for x in s)/len(s),max(s),early,100*idle/max(par_n,1)
P=[c for c in cells if c[1]=='profiled' and c[3]>=512]; O=[c for c in cells if c[1]!='profiled' and c[3]>=512]
print('W | profiled all: mean over% worst early lose% | from 8192 | other all')
for W in(20,25,28,30,32,35,38,40,45,50):
    print(W,*[' '.join(f'{x:.4g}' if i else f'{x:.4f}' for i,x in enumerate(score(s,W)))+' |' for s in(P,[c for c in P if c[3]>=8192],O)])
for h in range(3):
    tr=[i for i in range(3) if i!=h]
    b=min(range(20,61),key=lambda W:score(P,W,tr)[0]); print('held',h,'best W by mean on the other two',b,'scored',score(P,b,(h,))[:3])
# by half of distributions
names=sorted({c[0] for c in P})
for half in(0,1):
    A=[c for c in P if names.index(c[0])%2==half];B=[c for c in P if names.index(c[0])%2!=half]
    b=min(range(20,61),key=lambda W:score(A,W)[0]);print('fit on half',half,'W',b,'other half',score(B,b)[:3],'at 50',score(B,50)[:3])
print('=====')
A=P+O; med=lambda c,a:st.median(r[c,a][0] for r in R); F={c:R[0][c,'parallel'][1] for c in A}
V={c:med(c,'vectorized') for c in A};Q={c:med(c,'parallel') for c in A};K={c:cost(c)*c[3]/1000 for c in A}
def line(sel,rule):
    s=[];par=weak=lose=late=early=0
    for c in sel:
        q=F[c]>0 and rule(c); b=min(V[c],Q[c]) if F[c] else V[c]; x=(Q[c] if q else V[c])/b; s.append(x)
        par+=q;weak+=q and V[c]<1.25*Q[c];lose+=q and Q[c]>V[c]*1.02;late+=(not q) and x>1.25;early+=q and x>1.25
    return f'mean {st.mean(s):.4f} worst {max(s):.2f} late {late} early {early} par {par} weak {weak} lose>2% {lose}'
for W in(25,26,27,28,29,30,31,32,33,34,36,40): print(W,line(P,lambda c:K[c]>=W),'||',line(O,lambda c:K[c]>=W))
print('cells whose work is in each band: n, median gain V/P, share P faster, share >1.25')
for a,b in((25,28),(28,31),(31,35),(35,40),(40,50),(50,75),(75,120),(120,300)):
    g=[V[c]/Q[c] for c in A if F[c] and a<=K[c]<b]
    if g: print(a,b,len(g),round(st.median(g),2),round(min(g),2),f'{sum(x>1 for x in g)/len(g):.0%} {sum(x>1.25 for x in g)/len(g):.0%}')
print('losers at 25:',[(c,round(K[c],1),round(V[c]/1000,1),round(Q[c]/V[c],2),F[c]) for c in A if F[c] and K[c]>=25 and Q[c]>1.05*V[c]])
print('late at 30:',[(c,round(K[c],1),round(V[c]/1000,1),round(V[c]/Q[c],2)) for c in A if F[c] and K[c]<30 and V[c]>1.1*Q[c]])
print('by cost per element, gain at 25-60us of work')
for a,b in((0,.5),(.5,2),(2,10),(10,1000)):
    g=[V[c]/Q[c] for c in A if F[c] and 25<=K[c]<60 and a<=cost(c)<b]
    if g: print(a,b,len(g),round(st.median(g),2),round(min(g),2),round(max(g),2))
print('gain by helper count woken'); 
for h in range(1,12):
    g=[V[c]/Q[c] for c in A if F[c]==h]
    if g: print(h,len(g),round(st.median(g),2))
