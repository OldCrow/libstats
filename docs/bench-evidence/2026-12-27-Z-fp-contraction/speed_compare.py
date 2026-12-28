import glob,sys,statistics as st
def L(d):
    m={}
    for f in glob.glob(d+'/q[0-9].txt'):
        for l in open(f):
            k,v=l.strip().rsplit(',',1); m.setdefault(k,[]).append(float(v))
    return m
a,b=L(sys.argv[1]),L(sys.argv[2])
for s in 'VS':
    R=sorted((min(b[k])/min(a[k]),k,min(a[k]),min(b[k])) for k in a if k.endswith(','+s))
    g=[r[0] for r in R]; print(s,'median %.3f mean %.3f'%(st.median(g),st.mean(g)),'over 1.05:',sum(x>1.05 for x in g),'under 0.95:',sum(x<.95 for x in g),'of',len(g))
    for r in R[-22:]+R[:6]: print('   %.2f %s %.2f->%.2f ns'%r)
n=[max(v)/min(v) for v in a.values()]; print('noise max/min median %.3f'%st.median(n))
