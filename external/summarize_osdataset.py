"""Audit OSdataset endpoints and summarize the complete and pilot-excluded test cohorts."""
import argparse
import csv
import hashlib
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np


PLAN=json.loads(Path(__file__).with_name('analysis_plan.json').read_text())
P=PLAN['osdataset']; SYSTEMS=P['systems']; SCORES=P['measures']; SIZES=P['template_sizes']; OFFSETS=[tuple(o) for o in P['offsets']]
PILOT=['OSdataset_256_test_'+n for n in P['pilot_ids']]


def require(test, message):
    if not test: raise ValueError(message)


def writejson(path, data):
    path.write_text(json.dumps(data,ensure_ascii=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def writecsv(path, data):
    with path.open('w', encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)


def replay(con, reference):
    n=0
    for pid in PILOT:
        rows=json.loads((reference/(pid+'.json')).read_text(encoding='utf-8-sig'))['rows']
        old={(r['template_size'],*r['offset'],r['system'],r['measure']):r for r in rows if r['system'] in SYSTEMS}
        cur=list(con.execute('SELECT template_size,offset_y,offset_x,system,measure,valid,success3,error_px,estimated_y,estimated_x,status FROM observations WHERE pair_id=?',(pid,)))
        require(len(cur)==len(old)==96,'Missing pilot rows in '+pid)
        for item in cur:
            r=old[tuple(item[:5])]; xy=r['estimated_yx'] or [None,None]
            require(tuple(item[5:])==(int(r['valid']),int(r['success3']),r['error_px'],*xy,r['status']),f'Endpoint replay mismatch: {pid}/{item[:5]}')
            n+=1
    return {'pilot_pairs':len(PILOT),'compared_observations':n,'endpoint_fields':['valid','success3','error_px','estimated_y','estimated_x','status'],'exact':True}


def summarize(db,out,reference,pilotonly):
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as con:
        require(con.execute('PRAGMA quick_check').fetchone()==('ok',),'SQLite integrity check failed')
        out.mkdir(parents=True,exist_ok=True)
        if reference:
            result=replay(con,reference); writejson(out/'pilot_regression.json',result); print(result)
        if pilotonly: return
        contract=json.loads(con.execute("SELECT value FROM run_metadata WHERE key='protocol_contract'").fetchone()[0]); plan_hash=hashlib.sha256(Path(__file__).with_name('analysis_plan.json').read_bytes()).hexdigest()
        require(contract['analysis_plan_sha256']==plan_hash,'Wrong analysis plan')
        pairs={r[0]:i for i,r in enumerate(con.execute('SELECT pair_id FROM pair_runs ORDER BY pair_id'))}; n=len(pairs)
        require(n==1696 and set(PILOT)<=pairs.keys(),'Cohort mismatch')
        require(con.execute("SELECT COUNT(*) FROM pair_runs WHERE state NOT IN ('complete','complete_with_failures') OR row_count!=96 OR input_a_sha256 IS NULL OR input_b_sha256 IS NULL").fetchone()[0]==0,'Unfinished pairs or missing provenance')
        dims=(n,len(SIZES),len(SYSTEMS),len(SCORES),len(OFFSETS))
        err=np.full(dims,np.nan); seen=np.zeros(dims,dtype=bool); statuses=Counter()
        for pid,size,method,score,dy,dx,valid,succ,e,y,x,status in con.execute('SELECT pair_id,template_size,system,measure,offset_y,offset_x,valid,success3,error_px,estimated_y,estimated_x,status FROM observations'):
            key=pairs[pid],SIZES.index(size),SYSTEMS.index(method),SCORES.index(score),OFFSETS.index((dy,dx))
            require(not seen[key],'Duplicate observation'); seen[key]=True; statuses[status]+=1
            require(status in ('ok','flat_map') and (status=='ok')==bool(valid),f'Unexpected observation state {status}')
            if valid:
                require(all(0<=v<=112 and v%2==0 for v in (x,y)) and math.isclose(math.hypot(y-(56+dy),x-(56+dx)),e,rel_tol=0,abs_tol=1e-10),'Coordinate/score inconsistency')
                err[key]=e
            else: require((e,y,x)==(None,None,None),'Invalid output has finite prediction')
            require(bool(succ)==(bool(valid) and e<3),'Incorrect primary endpoint')
        require(seen.all() and sum(statuses.values())==162816,'Incomplete query grid')
    summary=[]; contrasts=[]; thresholds=PLAN['thresholds']['cutoffs_pixels_strict']
    for cohort,inc in [('all',np.ones(n,dtype=bool)),('without_pilot12',np.array([pid not in PILOT for pid in pairs]))]:
        values=err[inc]; npair=len(values); denom=npair*6
        require(npair==(1696 if cohort=='all' else 1684),'Wrong cohort size')
        # Resample intact image pairs; the same draws are shared across paired comparisons.
        draw=np.random.default_rng(20261119).integers(0,npair,size=(2000,npair),dtype=np.int32)
        for t,size in enumerate(SIZES):
            for j,score in enumerate(SCORES):
                for k,system in enumerate(SYSTEMS):
                    v=values[:,t,k,j,:]; valids=np.isfinite(v); nvalid=int(valids.sum()); previous=0
                    for cutoff in thresholds:
                        successes=int((v<cutoff).sum()); require(previous<=successes<=nvalid,'Threshold inconsistency');previous=successes
                        summary.append(dict(cohort=cohort,pairs=npair,template_size=size,measure=score,system=system,threshold_px=cutoff,
                            planned=denom,valid=nvalid,invalid=denom-nvalid,successes=successes,success_pct=100*successes/denom,
                            valid_rmse_px=float(np.sqrt(np.mean(np.square(v[valids])))) if nvalid else None))
                for a,b in P['paired_contrasts']:
                    # Both counts include the same six planned queries (a missing endpoint contributes zero).
                    d=((values[:,t,SYSTEMS.index(a),j,:]<3).sum(axis=1)-(values[:,t,SYSTEMS.index(b),j,:]<3).sum(axis=1))/6*100
                    lo,hi=np.quantile(d[draw].mean(axis=1),[.025,.975]); contrasts.append(dict(cohort=cohort,pairs=npair,template_size=size,measure=score,first=a,second=b,delta_pp=float(d.mean()),low_pp=float(lo),high_pp=float(hi)))
    writecsv(out/'thresholds.csv',summary);writecsv(out/'paired_effects.csv',contrasts)
    writejson(out/'checks.json',dict(status='PASS',expected_pairs=1696,pilot_excluded_pairs=1684,observations=162816,conditions_per_pair=96,
         statuses=dict(statuses),primary_endpoint_verified_from_coordinates=True,strict_thresholds=thresholds,scope='Released patches; no independent-scene inference',analysis_plan_sha256=plan_hash))
    print('PASS: 1696 pairs / 162816 unique observations; full and 1684-pair summaries saved.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--db',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--historical-pair-dir',type=Path,help='Optional local archive of the prior 12 predictions; never needed to calculate the main results.')
    p.add_argument('--pilot-only',action='store_true');a=p.parse_args()
    if a.pilot_only and not a.historical_pair_dir:p.error('--pilot-only requires --historical-pair-dir')
    summarize(a.db,a.out,a.historical_pair_dir,a.pilot_only)
