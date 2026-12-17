"""Frozen recent author-matcher comparisons on the previous OS-Eval point cohort."""
from __future__ import annotations
import os,sys
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[_key]='1'
os.environ['GDAL_CACHEMAX']='64'
from pathlib import Path
HOME=Path(__file__).resolve().parent
BASE=HOME.parent/'os_eval'
for _p in (BASE,HOME.parent/'benchmark/engine/runtime',BASE/'_deps',HOME/'_deps'):
    sys.path.insert(0,str(_p))
import argparse,csv,hashlib,json,math,time
from collections import Counter
import numpy as np
import cv2
cv2.setNumThreads(1)
import rasterio
from reference_geometry import ReferenceGeometry,pixel_to_world
from imaging_core import normalize_image
from match_adapters import AuthorMatcher,decode_matches
import torch
OUT=HOME/'benchmark'
METHODS=('xfeat_star','minima_loftr')
TEMPLATES=(48,128)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def canonical(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    q.replace(p)
def csvwrite(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()})
def cohort():
    v=json.loads((BASE/'benchmark/protocol.json').read_text('utf-8'))
    sig=v.pop('signature')
    if canonical(v)!=sig:raise ValueError('Previous cohort signature changed')
    v['signature']=sig
    return v

def freeze():
    if (OUT/'protocol.json').exists():raise RuntimeError('Already frozen; use another version for experimental changes')
    prev=cohort()
    plan=json.loads((HOME/'plan_before_results.json').read_text('utf-8'))
    versions=json.loads((HOME/'../benchmark/baselines/method_sources.json').read_text('utf-8'))
    files=['run_recent_benchmark.py','match_adapters.py','plan_before_results.json','../benchmark/baselines/method_sources.json','run_serial_timing.py','official/minima/load_model.py']
    files += [str(p.relative_to(HOME)) for r in ('official/xfeat/modules','official/minima/third_party/LoFTR_minima/src') for p in (HOME/r).rglob('*.py')]
    files += ['official/xfeat/weights/xfeat.pt','weights/minima_loftr.ckpt']
    p={'plan':plan,'method_sources':versions,'cohort_signature':prev['signature'],
       'cohort_path':str(BASE/'benchmark/protocol.json'),'planned_pairs':len(prev['pairs']),
       'planned_points':sum(len(x['points']) for x in prev['pairs']),
       'reference_eligible_points':sum(p['status']=='ok' for x in prev['pairs'] for p in x['points']),
       'code_hashes':{n:sha(HOME/n) for n in files},
       'inherited_runtime_hashes':{n:sha(BASE/n) for n in ('reference_geometry.py','../benchmark/engine/runtime/imaging_core.py','../benchmark/engine/runtime/matching_metrics.py','run_local_point_benchmark.py')},
       'created_date':'2026-10-30','no_real_matching_outcomes_observed':True}
    p['signature']=canonical(p)
    save(OUT/'protocol.json',p)
    print('FROZEN',p['signature'],p['planned_points'],p['reference_eligible_points'],flush=True)
def load(check_data=False):
    p=json.loads((OUT/'protocol.json').read_text('utf-8'))
    sig=p.pop('signature')
    if canonical(p)!=sig:raise ValueError('Experiment signature mismatch')
    p['signature']=sig
    for n,h in p['code_hashes'].items():
        if sha(HOME/n)!=h:raise ValueError('Experiment code or weights changed: '+n)
    for n,h in p['inherited_runtime_hashes'].items():
        if sha(BASE/n)!=h:raise ValueError('Frozen preceding code changed: '+n)
    c=cohort()
    if c['signature']!=p['cohort_signature']:raise ValueError('Cohort changed')
    if check_data:
        for n,h in c['source_hashes'].items():
            if sha(BASE/n)!=h:raise ValueError('Source data changed: '+n)
    return p,c

def crop_query(a,b,source_xy,nominal_target_xy):
    # Held-out target GT deliberately absent.
    ax,ay=source_xy; bx,by=nominal_target_xy
    ao=(int(math.floor(ay+.5))-256,int(math.floor(ax+.5))-256)
    bo=(int(math.floor(by+.5))-10-256,int(math.floor(bx+.5))-10-256)
    for img,(y,x) in ((a,ao),(b,bo)):
        if min(y,x)<0 or y+512>img.shape[0] or x+512>img.shape[1]:raise ValueError('work_crop_outside_image')
    return a[ao[0]:ao[0]+512,ao[1]:ao[1]+512].copy(),b[bo[0]:bo[0]+512,bo[1]:bo[1]+512].copy(),ao,bo

def read_pair(pair):
    with rasterio.open(BASE/pair['a']['path']) as f:a=normalize_image(f.read(1).astype(np.float64))
    with rasterio.open(BASE/pair['b']['path']) as f:b=normalize_image(f.read(1).astype(np.float64)); transform=f.transform
    return a,b,transform

def process(method):
    protocol,c=load(check_data=True)
    torch.set_num_threads(4)
    model=AuthorMatcher(method)
    begin=time.monotonic()
    done=0
    for pi,pair in enumerate(c['pairs'],1):
        dest=OUT/method/'pairs'/(pair['pair_id']+'.json')
        if dest.exists():
            old=json.loads(dest.read_text('utf-8'))
            if old['signature']!=protocol['signature']:raise ValueError('Existing result signature mismatch')
            continue
        a,b,bt=read_pair(pair)
        records=[]
        with ReferenceGeometry(BASE/pair['b_rpb'],BASE/'data/OSEval/Relative-dataset/OMHdsm.tif') as geom:
            for point in pair['points']:
                aa=bb=None
                state=point['status']
                diag={}
                if state=='ok':
                    try:
                        aw,bw,ao,bo=crop_query(a,b,point['a_processed_xy'],point['nominal_b_processed_xy'])
                        tick=time.perf_counter()
                        aa,bb=model.match(aw,bw)
                        diag['diagnostic_match_seconds']=time.perf_counter()-tick
                        matchfile=OUT/method/'correspondences'/(pair['pair_id']+'_P'+str(point['point_id'])+'.npz')
                        matchfile.parent.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(matchfile,source_xy=aa,target_xy=bb)
                        diag.update(correspondence_path=str(matchfile.relative_to(HOME)),correspondence_sha256=sha(matchfile))
                    except Exception as exc:
                        state='implementation_exception';diag['exception']=type(exc).__name__+': '+str(exc)
                for ts in TEMPLATES:
                    r=dict(pair_id=pair['pair_id'],optical_product=pair['optical_product'],sar_product=pair['sar_product'],
                        spatial_patch_id=pair['spatial_patch_id'],point_id=point['point_id'],method=method,template_size=ts,
                        reference_eligible=point['status']=='ok',valid=False,status=state,success3_processed=False,
                        success3_native_sar=False,error_processed_px=None,error_native_sar_px=None,
                        estimated_processed_xy=None,estimated_native_sar_xy=None,native_projection_status='not_attempted',**diag)
                    if state=='ok':
                        decoded=decode_matches(aa,bb,ts)
                        r.update(decoded)
                        r.update(a_crop_origin_yx=list(ao),b_crop_origin_yx=list(bo),true_processed_xy=point['b_true_processed_xy'],
                            raw_sar_gt_xy=point['raw_sar_xy'],nominal_prior_error_processed_px=point['nominal_prior_error_processed_px'])
                        if r['valid']:
                            estimate=np.asarray(point['a_processed_xy'])-np.asarray(ao[::-1])+np.asarray(bo[::-1])+r['displacement_xy']
                            error=float(np.linalg.norm(estimate-point['b_true_processed_xy']))
                            r.update(estimated_processed_xy=estimate.tolist(),error_processed_px=error,success3_processed=error<3)
                            try:
                                lon,lat=pixel_to_world(bt,*estimate)
                                native=geom.world_to_raw(lon,lat)
                                e=float(np.linalg.norm(np.asarray(native)-point['raw_sar_xy']))
                                if not math.isfinite(e):raise ValueError('Nonfinite native projection')
                                r.update(estimated_native_sar_xy=list(native),error_native_sar_px=e,success3_native_sar=e<3,native_projection_status='ok')
                            except Exception as exc:r.update(native_projection_status='failed',native_projection_error=str(exc))
                    records.append(r)
                done+=point['status']=='ok'
        save(dest,dict(pair_id=pair['pair_id'],signature=protocol['signature'],records=records))
        print(method,pi,len(c['pairs']),pair['pair_id'],'eligible_done',done,'statuses',dict(Counter(r['status'] for r in records)),flush=True)
    save(OUT/method/'execution.json',dict(signature=protocol['signature'],diagnostic_wall_seconds=time.monotonic()-begin,
        scope='Accuracy execution, not a controlled runtime benchmark',device='cpu',torch_threads=torch.get_num_threads()))
    summarize()

def summarize():
    protocol,c=load()
    records=[]
    complete=[]
    for method in METHODS:
        files=[OUT/method/'pairs'/(p['pair_id']+'.json') for p in c['pairs']]
        if not all(x.exists() for x in files):continue
        for file,pair in zip(files,c['pairs']):
            v=json.loads(file.read_text('utf-8'))
            if v['signature']!=protocol['signature'] or len(v['records'])!=2*len(pair['points']):raise ValueError('Missing or mixed results')
            records.extend(v['records'])
        complete.append(method)
    pairrows=[];summary=[]
    for method in complete:
        for ts in TEMPLATES:
            rows=[r for r in records if r['method']==method and r['template_size']==ts]
            for pair in c['pairs']:
                group=[r for r in rows if r['pair_id']==pair['pair_id']]
                eligible=[r for r in group if r['reference_eligible']]
                valid=[r for r in eligible if r['valid']]
                native=[r for r in valid if r['native_projection_status']=='ok']
                # Operational fallback is separate, never a successful learned prediction.
                fallback=[]
                for r in eligible:
                    if r['valid']:fallback.append(r['error_processed_px']**2)
                    else:
                        point=next(p for p in pair['points'] if p['point_id']==r['point_id'])
                        sx,sy=point['a_processed_xy']; nx,ny=point['nominal_b_processed_xy']
                        pred=np.array([math.floor(nx+.5)-10+(sx-math.floor(sx+.5)),math.floor(ny+.5)-10+(sy-math.floor(sy+.5))])
                        fallback.append(float(np.sum((pred-point['b_true_processed_xy'])**2)))
                pairrows.append(dict(method=method,template_size=ts,pair_id=pair['pair_id'],spatial_patch_id=pair['spatial_patch_id'],
                    planned_points=len(group),reference_eligible_points=len(eligible),valid_predictions=len(valid),
                    success3_processed=sum(r['success3_processed'] for r in eligible)/len(eligible) if eligible else None,
                    mse_processed=float(np.mean([r['error_processed_px']**2 for r in valid])) if valid else None,
                    mean_error_native_sar=float(np.mean([r['error_native_sar_px'] for r in native])) if native else None,
                    success3_native_sar=sum(r['success3_native_sar'] for r in eligible)/len(eligible) if eligible else None,
                    centre_fallback_mse_processed=float(np.mean(fallback)) if eligible else None))
            pg=[r for r in pairrows if r['method']==method and r['template_size']==ts]
            ep=[r for r in pg if r['reference_eligible_points']]
            vp=[r for r in ep if r['mse_processed'] is not None]
            npg=[r for r in ep if r['mean_error_native_sar'] is not None]
            summary.append(dict(method=method,template_size=ts,all_pairs=len(pg),reference_eligible_pairs=len(ep),
                pairs_with_valid_predictions=len(vp),planned_points=len(rows),reference_eligible_points=sum(r['reference_eligible'] for r in rows),
                valid_predictions=sum(r['valid'] for r in rows),pair_balanced_success3_processed=float(np.mean([r['success3_processed'] for r in ep])),
                pair_balanced_rmse_processed_px=float(np.sqrt(np.mean([r['mse_processed'] for r in vp]))) if vp else None,
                pair_balanced_mean_error_native_sar_px=float(np.mean([r['mean_error_native_sar'] for r in npg])) if npg else None,
                pair_balanced_success3_native_sar=float(np.mean([r['success3_native_sar'] for r in ep])),
                pair_balanced_centre_fallback_rmse_processed_px=float(np.sqrt(np.mean([r['centre_fallback_mse_processed'] for r in ep])))))
    save(OUT/'all_records.json',records);csvwrite(OUT/'all_records.csv',records)
    save(OUT/'summary.json',summary);csvwrite(OUT/'summary.csv',summary)
    csvwrite(OUT/'pair_summary.csv',pairrows)
    exceptions=[r for r in records if r['status']=='implementation_exception']
    result=dict(signature=protocol['signature'],complete_methods=complete,planned_records=protocol['planned_points']*4,
        actual_records=len(records),status_counts=dict(Counter(r['status'] for r in records)),implementation_exceptions=len(exceptions),
        native_projection_failures=sum(r['native_projection_status']=='failed' for r in records),
        all_records_retained=len(records)==protocol['planned_points']*4,pass_no_exceptions=not exceptions)
    save(OUT/'validation.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    if exceptions:raise RuntimeError('Inspect implementation exceptions before interpretation')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['freeze','run','summarize']);p.add_argument('--method',choices=METHODS)
    a=p.parse_args()
    if a.mode=='freeze':freeze()
    elif a.mode=='summarize':summarize()
    else:process(a.method)
