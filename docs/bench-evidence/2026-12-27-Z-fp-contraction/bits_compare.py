import sys,collections
a,b=[dict(l.strip().rsplit(',',1) for l in open(f) if not l.startswith('#')) for f in sys.argv[1:3]]
assert a.keys()==b.keys(); d=[k for k in a if a[k]!=b[k]]; print(len(d),'of',len(a),'hashes differ')
c=collections.Counter(tuple(k.split(',')[:3]) for k in d); 
for k,v in sorted(c.items()): print(' ',*k,v, min(int(x.split(',')[3]) for x in d if x.split(',')[:3]==list(k)))
