import csv,sys,statistics as s,collections as c
R=c.defaultdict(list)
for i in(0,1):
    for r in csv.DictReader(open(f'{sys.argv[1]}/idle_{i+1}.csv')):
        R[(float(r['work_us']),int(r['idle_ms']),r['kind'],r['order'],r['case'],i)]=(float(r['vectorized_ns'])/1e3,float(r['parallel_ns'])/1e3)
ks=sorted({k[1:4] for k in R},key=lambda k:(k[1],k[0],k[2]))
print('idle kind order | per work 29 37.5 45 55: median gain [round0 round1], med V, med P')
for k in ks:
    o=[]
    for w in(29,37.5,45,55):
        x=[[v for q,v in R.items() if q[0]==w and q[1:4]==k and q[5]==i] for i in(0,1)]
        a=x[0]+x[1]
        o.append('%.2f[%.2f %.2f] V%.0f P%.0f'%(s.median(v/p for v,p in a),*[s.median(v/p for v,p in y) for y in x],s.median(v for v,p in a),s.median(p for v,p in a)))
    print(*k,'|',' | '.join(o))
