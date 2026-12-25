import csv,glob,sys,statistics as st,collections
for m in ['alias','pages']:
  runs=[list(csv.DictReader(open(p))) for r in sys.argv[1:] for p in sorted(glob.glob(f'{r}/{m}_*.csv'))]
  key=lambda r:tuple(r[k] for k in('case','params','op','n','arm','x'))
  best={}
  for rs in runs:
    for r in rs: best[key(r)]=min(best.get(key(r),9e9),float(r['min_ns'])/float(r['ref_step_ns']))
  n=slow=adj=0; L=collections.Counter(); dr=[]; dt=[]
  same=all([key(r) for r in rs]==[key(r) for r in runs[0]] for rs in runs)
  for rs in runs:
    f=[float(r['min_ns'])/float(r['ref_step_ns'])>2*best[key(r)] for r in rs]
    a=st.median(float(r['ref_step_ns']) for r in rs); b=st.median(float(r['tput_step_ns']) for r in rs)
    n+=len(f); slow+=sum(f); run=0
    for q in f+[False]:
      if q: run+=1
      elif run: L[run]+=1; run=0
    dr+=[float(r['ref_step_ns'])/a for r,q in zip(rs,f) if q]; dt+=[float(r['tput_step_ns'])/b for r,q in zip(rs,f) if q]
  print(m,'fixed order',same,'n',n,'slow >2x',slow,'%.1f%%'%(100*slow/n),'run lengths',dict(L),'ref range %.3f-%.3f tput %.3f-%.3f'%(min(dr),max(dr),min(dt),max(dt)))
