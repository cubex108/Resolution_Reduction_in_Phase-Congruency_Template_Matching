"""Post hoc fixed-cohort MI map diagnostic. Run after the four-way clock."""
from paired_clock import prepare, t, ROOT, OUT
import statistics as stat
from collections import defaultdict
import json

dest=ROOT/'analysis/peak'
methods=('full_pc','down_pc','mfpc','mfpc_scale_matched','no_detail')

def run():
    assert json.loads((OUT/'qa.json').read_text('utf-8'))['passed']
    ctx,selected,loaded,index=prepare(dest)
    np=t.np
    results=[]; pairs=[]; by_method=defaultdict(list)
    with t.threadpool_limits(limits=1):
        t.check_threads()
        for i,pair in enumerate(selected,1):
            pid=pair['pair_id']
            for m in methods:
                features=ctx['feature_pair'](*loaded[pid]['arrays'],m)
                obs=[]
                for y,x in t.OFFSETS:
                    g=ctx['geometry'](128,(y,x)); maps=ctx['joint_maps'](features,g)
                    mi=maps['MI']; r=maps['rows']; c=maps['cols']
                    ref=index[pid,128,m,'MI',y,x]
                    scored=ctx['extract_result'](mi,r,c,np.array(g['true_yx']),128)
                    assert (scored['valid'],scored['success3'])==(ref['valid'],ref['success3'])
                    assert not ref['valid'] or list(scored['estimated_yx'])==[ref['estimated_y'],ref['estimated_x']]
                    near=((r[:,None]-g['true_yx'][0])**2+(c[None,:]-g['true_yx'][1])**2)<9
                    assert near.sum()==(6 if y%2 or x%2 else 9) and mi.size==3249
                    rank=margin=None
                    if ref['valid']:
                        target=mi[near].max(); wrong=mi[~near]
                        rank=1+int((wrong>target).sum()); margin=float((target-wrong.max())/np.ptp(mi))
                    row=dict(pair=pid,sensor=pair['sensor'],method=m,y=y,x=x,success=ref['success3'],valid=ref['valid'],rank=rank,margin=margin)
                    results.append(row); obs.append(row)
                use=[z for z in obs if z['valid']]
                item=dict(pair=pid,sensor=pair['sensor'],method=m,successes=sum(z['success'] for z in obs),nvalid=len(use),
                          **{k:stat.median(z[k] for z in use) if use else None for k in ('rank','margin')})
                pairs.append(item); by_method[m].append(item)
            if i%10==0:print(i,'pairs verified',flush=True)
    assert len(results)==3000
    t.write_csv(dest/'queries.csv',results); t.write_csv(dest/'pairs.csv',pairs)
    summary=[]
    for m,items in by_method.items():
        sel=[z for z in items if z['nvalid']]; ref=by_method['mfpc']
        assert all(a['pair']==b['pair'] for a,b in zip(items,ref))
        diffs=[a['rank']-b['rank'] for a,b in zip(items,ref) if a['nvalid'] and b['nvalid']]
        summary.append(dict(method=m,successes=sum(a['successes'] for a in items),nvalid=sum(a['nvalid'] for a in items),npairs=len(sel),
                        rank=stat.median(a['rank'] for a in sel),margin=stat.median(a['margin'] for a in sel),
                        improved=sum(d<0 for d in diffs),same=diffs.count(0),worse=sum(d>0 for d in diffs)))
    t.write_csv(dest/'summary.csv',summary)
    t.save_json(dest/'qa.json',dict(passed=True,endpoints=len(results),finished=t.stamp(),summary=summary))
    print(summary,flush=True)

if __name__=='__main__':
    if not (OUT/'qa.json').is_file():
        raise SystemExit('Run revision/paired_clock.py first to verify the shared S28/S30 cohort.')
    run()
