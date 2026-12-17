"""Reproduce 3MOS identification, denominator and pair-bootstrap sensitivity analyses."""
import csv, sqlite3, sys, os
from collections import defaultdict
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parents[1]
b=Path(os.environ.get('THREEMOS_INPUT',root/'benchmark')).resolve()
out=root/'analysis/exclusion'
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(root/'benchmark/analysis'))
sys.path.insert(0,str(root/'benchmark'))
from cohorts import PILOT, select
from aggregate_3mos import bootstrap_histograms

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: yield from csv.DictReader(f)

def save(name,rows):
    with (out/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

meta, validation = select(b/'metadata/pairs.jsonl')
pil, val = set(PILOT), set(validation)
save('prior_use.csv',[dict(pair_id=k,pilot=int(k in pil),implementation_check=int(k in val)) for k in sorted(pil|val)])
rpt=b/'analysis/reports/test'
path=rpt/'audit.sqlite'
assert not any(p.exists() and p.stat().st_size for p in (Path(str(path)+s) for s in ('-wal','-journal')))
db=sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)
configs={int(r['cid']):r for r in read(rpt/'summary_configuration.csv')}
effects={r['comparison_id']:r for r in read(rpt/'paired_effects.csv') if r['weighting']=='micro'}
lookup={(int(r['template_size']),r['system'],r['measure']):c for c,r in configs.items()}
data=defaultdict(dict); strata={}
for p,c,s,h,n,v,w in db.execute("SELECT pair_id,cid,sensor,scene,resolved,successes,valid FROM pc WHERE official_split='test'"):
    assert n==6 and 0<=v<=w<=6 and c not in data[p]
    data[p][c]=(v,w); strata[p]=(s,h)
assert len(configs)==38 and set(data)==set(meta) and all(len(row)==38 for row in data.values())
db.close()
totals=[]; contrasts=[]; rates={}
for group,omit in [('complete',set()),('no_pilot',pil),('no_prior_use',pil|val)]:
    pairs=sorted(set(data)-omit); den=len(pairs)*6
    for cid,r in configs.items():
        count=sum(data[p][cid][0] for p in pairs); valid=sum(data[p][cid][1] for p in pairs)
        if not omit: assert (count,valid)==(int(r['successes_lt3']),int(r['valid_localization_rows']))
        key=(int(r['template_size']),r['system'],r['measure'])
        rates[(group,)+key]=100*count/den
        totals.append(dict(group=group,size=key[0],method=key[1],measure=key[2],n=len(pairs),queries=den,successes=count,valid=valid,pct=count*100/den))
    for size in (48,128):
        for m in ('MI','CCRE'):
            methods=('raw','full_pc','down_pc','mfpc')
            a,d=[lookup[size,k,m] for k in ('mfpc','full_pc')]
            ref=effects[f'T{size}:mfpc/{m}-minus-full_pc/{m}']
            hist=defaultdict(lambda:[0]*13); delta=0
            for p in pairs:
                diff=data[p][a][0]-data[p][d][0]; hist[strata[p]][6+diff]+=1; delta+=diff
            lo,hi=bootstrap_histograms(hist,2000,int(ref['derived_seed']))['micro']
            if not omit:
                for result,col in zip((lo,hi,delta/den),('ci95_low','ci95_high','delta_success_rate')):
                    assert abs(result-float(ref[col]))<1e-12
            row=dict(group=group,size=size,measure=m,n=len(pairs),queries=den,**{k:rates[group,size,k,m] for k in methods},delta=delta*100/den,lo=100*lo,hi=100*hi)
            contrasts.append(row)
            print(group,size,m,' '.join(f'{row[k]:.3f}' for k in (*methods,'delta','lo','hi')))
            assert sorted(methods,key=lambda k:rates[group,size,k,m])==sorted(methods,key=lambda k:rates['complete',size,k,m])
save('all_configurations.csv',totals);save('contrasts.csv',contrasts)
print('largest absolute move among 4 primary representations (pp)',max(abs(rates[g,s,k,m]-rates['complete',s,k,m]) for g,s,k,m in rates if k in methods))
switch=[]
for method in ('mfpc_scale_matched','no_detail','down_pc'):
    a,d=[lookup[128,k,'MI'] for k in (method,'mfpc')]
    for sensor in ['ALL']+sorted({v[0] for v in strata.values()}):
        dd=[r[a][0]-r[d][0] for p,r in data.items() if sensor=='ALL' or strata[p][0]==sensor]
        switch.append(dict(sensor=sensor,method=method,n=len(dd),more=sum(i>0 for i in dd),same=dd.count(0),fewer=sum(i<0 for i in dd),delta=100*sum(dd)/(6*len(dd))))
        if sensor=='ALL':print(switch[-1])
save('detail_pair_counts.csv',switch)
