import sys,statistics as st,collections
def L(f):
    return {tuple(p[:5]):p[5:7] for p in (l.strip().split(',') for l in open(f) if l[0]!='#')}
A,B=L(sys.argv[1]),L(sys.argv[2]); print('matched',len(A.keys()&B.keys()),'of',len(A),len(B))
def F(v):
    try:return float(v)
    except: return None
for i,n in((0,'scalar'),(1,'batch')):
    P=[(F(A[k][i]),F(B[k][i]),k) for k in A.keys()&B.keys()]; P=[p for p in P if None not in p[:2]]
    m=[p for p in P if p[0]!=p[1]]; bad=[p for p in m if p[1]>4 and p[1]>2*p[0]+2]; good=[p for p in m if p[0]>4 and p[0]>2*p[1]+2]
    print(f'{n}: rows {len(P)} moved {len(m)} worse {sum(q>p for p,q,_ in m)} better {sum(q<p for p,q,_ in m)}; gate-worse {len(bad)} gate-better {len(good)}; mean of moved {st.mean(p[0] for p in m):.2f} -> {st.mean(p[1] for p in m):.2f}; max {max(p[0] for p in P):.0f} -> {max(p[1] for p in P):.0f}')
    g=collections.defaultdict(lambda:[0,0,0,0])
    for p,q,k in P: r=g[k[:2]]; r[0]=max(r[0],p); r[1]=max(r[1],q)
    for *_,k in bad: g[k[:2]][2]+=1
    for *_,k in good: g[k[:2]][3]+=1
    print('  group worst before/after, gate-worse/better:')
    for k,r in sorted(g.items(),key=lambda t:-(t[1][2]+t[1][3])):
        if r[2] or r[3] or r[1]>1.3*r[0]+.5: print('   ',*k,'%.1f %.1f  %d %d'%tuple(r))
