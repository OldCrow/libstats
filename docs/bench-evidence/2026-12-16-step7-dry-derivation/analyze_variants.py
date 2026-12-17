import re,sys,collections
S=sys.argv[1]
def val(x): return float('inf') if x=='NEVER' else (int(x[:-1])*1000 if x.endswith('k') else int(x))
def load(d,t):
    rows={}
    for l in open(f"{d}/rows_{t}.txt"):
        m=re.match(r'(\w+)\s+(PDF|LogPDF|CDF)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(KEEP \w+|CHANGE \w+|CHANGE|SKIP \w+)\s+(\S+)\s+(\S+)\s+(\S+)\s*(.*)',l)
        if m:
            g=m.groups(); rows[(g[0],g[1])]=dict(table=g[2],runs=g[3],cand=g[4],prev=g[5],dec=g[6],prop=g[7],zdir=g[9],note=g[10])
    return rows
for t in ("kAvx512","kAvx2","kAvx","kNeon"):
    A,B=load(S+"/A",t),load(S+"/B",t)
    ch=[(k,r) for k,r in B.items() if r['dec'].startswith('CHANGE')]
    later=[k for k,r in ch if val(r['prop'])>val(r['table'])]; earlier=[k for k,r in ch if val(r['prop'])<val(r['table'])]
    ratios=sorted(val(r['prop'])/val(r['table']) for k,r in ch if val(r['prop'])<1e18 and val(r['table'])<1e18)
    tonever=[k for k,r in ch if r['prop']=='NEVER']; fromnever=[k for k,r in ch if r['table']=='NEVER']
    spread=[k for k,r in ch if 'spread' in r['note']]
    big=[(k,r['table'],r['prop'],r['runs']) for k,r in ch if val(r['table'])<1e18 and val(r['prop'])<1e18 and (val(r['prop'])/val(r['table'])>=4 or val(r['prop'])/val(r['table'])<=0.25)]
    print(f"== {t}: B changes {len(ch)} (later {len(later)}, earlier {len(earlier)}); to NEVER {len(tonever)}, from NEVER {len(fromnever)}; spread-max picks {len(spread)}")
    if ratios: print(f"   ratio proposed/table: median {ratios[len(ratios)//2]:.2f}, range {ratios[0]:.2f}-{ratios[-1]:.2f}")
    if tonever: print("   to NEVER:", ", ".join(f"{k[0]} {k[1]} ({B[k]['table']}; runs {B[k]['runs']})" for k in tonever))
    if fromnever: print("   from NEVER:", ", ".join(f"{k[0]} {k[1]} (->{B[k]['prop']}; runs {B[k]['runs']})" for k in fromnever))
    if big: print("   >=4x moves:", "; ".join(f"{k[0]} {k[1]} {a}->{b} ({rr})" for k,a,b,rr in big))
    if spread: print("   spread picks:", "; ".join(f"{k[0]} {k[1]} {B[k]['table']}->{B[k]['prop']} ({B[k]['runs']})" for k in spread))
    zd=[k for k,r in ch if 'DIFFERS' in r['note']]
    if zd: print("   Z differs:", "; ".join(f"{k[0]} {k[1]} {B[k]['table']}->{B[k]['prop']} Z {B[k]['zdir']}" for k in zd))
    diff=collections.defaultdict(list)
    for k in B:
        a,b=A[k],B[k]
        if a['prop']!=b['prop']: diff[a['dec']].append(f"{k[0]} {k[1]}: A {a['prop']} / B {b['prop']} (table {a['table']}, runs {a['runs']}, prev {a['prev']})")
    for d,l in diff.items():
        print(f"   A≠B via {d} ({len(l)}):"); [print("      ",x) for x in l]
