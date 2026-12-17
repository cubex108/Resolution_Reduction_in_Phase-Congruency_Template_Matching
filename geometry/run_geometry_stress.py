"""Frozen additional rotation/scale stress test, reusing prior methods read-only."""
from __future__ import annotations
import os,sys
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
os.environ['GDAL_CACHEMAX']='64'
from pathlib import Path
HOME=Path(__file__).resolve().parent
PREV=HOME.parent/'models'
BASE=HOME.parent/'os_eval'
for p in (BASE,HOME.parent/'benchmark/engine/runtime',BASE/'_deps',PREV,PREV/'_deps'):
    sys.path.insert(0,str(p))
import argparse,csv,hashlib,json,math,time
from collections import Counter,defaultdict
import numpy as np
import rasterio
import cv2
cv2.setNumThreads(1)
from imaging_core import normalize_image,extract_feature
from matching_metrics import similarity_maps
from match_adapters import AuthorMatcher,decode_matches
from transform_support import crop_origins,forward_xy,inverse_xy,make_work_images,sampling_bounds
OUT=HOME/'benchmark'
SCALAR=('raw','full_pc','down_pc','mfpc')
LEARNED=('xfeat_star','minima_loftr')
TEMPLATES=(48,128)

def load_json(p):return json.loads(Path(p).read_text('utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda:f.read(4*1024*1024),b''):h.update(data)
    return h.hexdigest()
def canonical(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf-8')
    tmp.replace(p)
def csvwrite(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()})
def verify_signature(value):
    obj=dict(value);signature=obj.pop('signature')
    if canonical(obj)!=signature:raise ValueError('Signature mismatch')
    return value

def freeze():
    if (OUT/'protocol.json').exists():raise RuntimeError('Already frozen: preserve this protocol.')
    plan=load_json(HOME/'plan_before_results.json')
    inherited=verify_signature(load_json(BASE/'benchmark/protocol.json'))
    recent=verify_signature(load_json(PREV/'benchmark/protocol.json'))
    eligible=sorted([p for p in inherited['pairs'] if any(q['status']=='ok' for q in p['points'])],key=lambda p:p['pair_id'])
    selected=[];preflight=[]
    for i in range(18):
        index=math.floor((i+.5)*len(eligible)/18)
        pair=eligible[index]
        point=next(q for q in pair['points'] if q['status']=='ok')
        p=dict(pair);p['points']=[point];p['selection_index']=index
        selected.append(p)
        ao,bo=crop_origins(point['a_processed_xy'],point['nominal_b_processed_xy'])
        assert min(ao)>=0 and ao[0]+512<=pair['a']['shape'][0] and ao[1]+512<=pair['a']['shape'][1]
        query=np.asarray(point['a_processed_xy'])-np.asarray(ao[::-1])
        truth=np.asarray(point['b_true_processed_xy'])-np.asarray(bo[::-1])
        for c in plan['conditions']:
            low,high=sampling_bounds(bo,c['angle_deg'],c['scale'])
            warped=forward_xy(truth,c['angle_deg'],c['scale'])
            displacement=warped-query
            finite_sampling=bool(np.all(low>=0) and np.all(high<=np.asarray(pair['b']['shape'][::-1])-1))
            truth_supported=bool(np.max(np.abs(displacement))<=160)
            row=dict(pair_id=pair['pair_id'],point_id=point['point_id'],condition=c['id'],source_crop_origin_yx=list(ao),target_crop_origin_yx=list(bo),sampling_low_xy=low.tolist(),sampling_high_xy=high.tolist(),true_warped_work_xy=warped.tolist(),true_displacement_xy=displacement.tolist(),real_pixels_only=finite_sampling,truth_inside_translation_support=truth_supported)
            preflight.append(row)
            if not finite_sampling or not truth_supported:raise ValueError('Geometry preflight failed: '+str(row))
    inherited_names=['reference_geometry.py','../benchmark/engine/runtime/imaging_core.py','../benchmark/engine/runtime/matching_metrics.py','run_local_point_benchmark.py']
    recent_names=['run_recent_benchmark.py','match_adapters.py','official/xfeat/weights/xfeat.pt','weights/minima_loftr.ckpt']
    p=dict(date='2026-10-31',plan=plan,pairs=selected,planned_pairs=18,planned_points=18,planned_conditions=9,planned_records=3240,inherited_cohort_signature=inherited['signature'],inherited_recent_signature=recent['signature'],new_code_hashes={n:sha(HOME/n) for n in ('plan_before_results.json','transform_support.py','run_geometry_stress.py')},inherited_code_hashes={str(BASE/n):sha(BASE/n) for n in inherited_names},recent_code_hashes={str(PREV/n):sha(PREV/n) for n in recent_names},source_hashes={n:h for n,h in inherited['source_hashes'].items() if any(n==z[k]['path'] for z in selected for k in ('a','b'))},geometry_preflight=preflight,no_new_condition_matching_outcomes_observed=True)
    p['signature']=canonical(p)
    save(OUT/'protocol.json',p)
    csvwrite(OUT/'geometry_preflight.csv',preflight)
    print('FROZEN',p['signature'],'selected',len(selected),'conditions',len(plan['conditions']),'all 162 geometry controls passed',flush=True)

def load():
    p=verify_signature(load_json(OUT/'protocol.json'))
    for n,h in p['new_code_hashes'].items():
        if sha(HOME/n)!=h:raise ValueError('New code changed after freeze: '+n)
    for field in ('inherited_code_hashes','recent_code_hashes'):
        for n,h in p[field].items():
            if sha(n)!=h:raise ValueError('Inherited code/weights changed: '+n)
    recent=verify_signature(load_json(PREV/'benchmark/protocol.json'))
    for n,h in recent['code_hashes'].items():
        if sha(PREV/n)!=h:raise ValueError('Author source changed: '+n)
    for n,h in p['source_hashes'].items():
        if sha(BASE/n)!=h:raise ValueError('Input image changed: '+n)
    return p

def read_pair(pair):
    with rasterio.open(BASE/pair['a']['path']) as f:a=normalize_image(f.read(1).astype(np.float64))
    with rasterio.open(BASE/pair['b']['path']) as f:b=normalize_image(f.read(1).astype(np.float64))
    return a,b

def scalar_decode(maps,ts):
    result={}
    for measure in ('MI','CCRE'):
        scores=maps[measure]
        if not np.isfinite(scores).all():raise ValueError('nonfinite_score_map')
        pos=np.unravel_index(np.argmax(scores),scores.shape)
        maximum=float(scores[pos]);minimum=float(scores.min())
        valid=maximum-minimum>max(abs(maximum),abs(minimum),1e-300)*1e-12
        result[measure]=dict(valid=bool(valid),status='ok' if valid else 'flat_map',displacement_xy=[float(maps['cols'][pos[1]]-160),float(maps['rows'][pos[0]]-160)] if valid else None,peak_ties=int(np.sum(scores==maximum)),map_range=maximum-minimum,map_sha256=hashlib.sha256(scores.tobytes()).hexdigest())
    return result

def score_prediction(record,query,truth,bo,condition):
    # All matching and decoding have already finished. Ground truth is used here only.
    original_gt=np.asarray(truth,dtype=np.float64)
    warped_gt=forward_xy(original_gt-np.asarray(bo[::-1]),condition['angle_deg'],condition['scale'])
    centre_original=inverse_xy(query,condition['angle_deg'],condition['scale'])+np.asarray(bo[::-1])
    centre_error=float(np.linalg.norm(centre_original-original_gt))
    record.update(true_warped_work_xy=warped_gt.tolist(),true_original_processed_xy=original_gt.tolist(),centre_error_original_px=centre_error,estimated_warped_work_xy=None,estimated_original_processed_xy=None,error_warped_px=None,error_original_px=None,success3_original=False,centre_fallback_error_original_px=centre_error)
    if record['valid']:
        prediction=query+np.asarray(record['displacement_xy'])
        original=inverse_xy(prediction,condition['angle_deg'],condition['scale'])+np.asarray(bo[::-1])
        error=float(np.linalg.norm(original-original_gt))
        record.update(estimated_warped_work_xy=prediction.tolist(),estimated_original_processed_xy=original.tolist(),error_warped_px=float(np.linalg.norm(prediction-warped_gt)),error_original_px=error,success3_original=bool(error<3),centre_fallback_error_original_px=error)
    return record

def run(bundle):
    p=load()
    if bundle not in ('scalar',)+LEARNED:raise ValueError(bundle)
    import torch
    torch.set_num_threads(2 if bundle in LEARNED else 1)
    model=AuthorMatcher(bundle) if bundle in LEARNED else None
    start=time.monotonic(); count=0
    for pi,pair in enumerate(p['pairs'],1):
        dest=OUT/bundle/'pairs'/(pair['pair_id']+'.json')
        if dest.exists():
            previous=load_json(dest)
            if previous['signature']!=p['signature']:raise ValueError('Resume signature mismatch')
            print(bundle,pi,'resume',pair['pair_id'],flush=True);continue
        a,b=read_pair(pair);point=pair['points'][0]
        ao,bo=crop_origins(point['a_processed_xy'],point['nominal_b_processed_xy'])
        query=np.asarray(point['a_processed_xy'])-np.asarray(ao[::-1])
        source_work=a[ao[0]:ao[0]+512,ao[1]:ao[1]+512].copy()
        features_a={m:extract_feature(source_work,m) for m in SCALAR} if bundle=='scalar' else {}
        records=[]
        for condition in p['plan']['conditions']:
            begin=time.perf_counter()
            aw,bw,actual_ao,actual_bo=make_work_images(a,b,point['a_processed_xy'],point['nominal_b_processed_xy'],condition['angle_deg'],condition['scale'])
            assert actual_ao==ao and actual_bo==bo
            inputs_sha={name:hashlib.sha256(image.tobytes()).hexdigest() for name,image in (('source_work_sha256',aw),('target_work_sha256',bw))}
            methods=SCALAR if bundle=='scalar' else (bundle,)
            for method in methods:
                arrays={};decoded={};exception=None
                cache=OUT/bundle/'cache'/(pair['pair_id']+'_'+condition['id']+'_'+method+'.npz')
                try:
                    if bundle=='scalar':
                        fa=features_a[method];fb=extract_feature(bw,method)
                        for ts in TEMPLATES:
                            tr=(512-ts)//2;ss=tr-160;size=ts+320
                            maps=similarity_maps(fa[tr:tr+ts,tr:tr+ts],fb[ss:ss+size,ss:ss+size],step=2,bins=32,template_range=(0,1),search_range=(0,1))
                            decoded[ts]=scalar_decode(maps,ts)
                            for key in ('MI','CCRE','rows','cols'):arrays['T'+str(ts)+'_'+key]=maps[key]
                    else:
                        aa,bb=model.match(aw,bw)
                        arrays=dict(source_xy=aa,target_xy=bb)
                        for ts in TEMPLATES:decoded[ts]={'vote':decode_matches(aa,bb,ts)}
                    cache.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(cache,**arrays)
                    cache_hash=sha(cache)
                except Exception as exc:
                    exception=type(exc).__name__+': '+str(exc);cache_hash=None
                for ts in TEMPLATES:
                    for measure in (('MI','CCRE') if bundle=='scalar' else ('vote',)):
                        r=dict(pair_id=pair['pair_id'],point_id=point['point_id'],spatial_patch_id=pair['spatial_patch_id'],optical_product=pair['optical_product'],sar_product=pair['sar_product'],condition=condition['id'],angle_deg=condition['angle_deg'],scale=condition['scale'],method=method,measure=measure,template_size=ts,source_query_work_xy=query.tolist(),source_crop_origin_yx=list(ao),target_crop_origin_yx=list(bo),**inputs_sha)
                        if exception is None:r.update(decoded[ts][measure],cache_path=str(cache.relative_to(HOME)),cache_sha256=cache_hash)
                        else:r.update(valid=False,status='implementation_exception',exception=exception,displacement_xy=None,cache_path=None,cache_sha256=None)
                        score_prediction(r,query,point['b_true_processed_xy'],bo,condition)
                        records.append(r)
            print(bundle,pi,'/18',pair['pair_id'],condition['id'],'elapsed',round(time.perf_counter()-begin,2),flush=True)
        save(dest,dict(signature=p['signature'],pair_id=pair['pair_id'],records=records))
        count+=len(records)
    save(OUT/bundle/'execution.json',dict(signature=p['signature'],completed_records_this_invocation=count,diagnostic_wall_seconds=time.monotonic()-start,scope='Concurrent CPU accuracy run; not timing evidence',torch_threads=torch.get_num_threads()))
    print('COMPLETED',bundle,'records',count,flush=True)

def summarize():
    p=load();records=[]
    for bundle in ('scalar',)+LEARNED:
        for pair in p['pairs']:
            path=OUT/bundle/'pairs'/(pair['pair_id']+'.json')
            if not path.exists():raise ValueError('Missing planned result: '+str(path))
            x=load_json(path)
            if x['signature']!=p['signature']:raise ValueError('Output signature changed')
            records.extend(x['records'])
    expected=p['planned_records']
    keys=[(r['pair_id'],r['condition'],r['method'],r['measure'],r['template_size']) for r in records]
    if len(records)!=expected or len(set(keys))!=expected:raise ValueError('Missing or duplicate records')
    grouped=defaultdict(list)
    identity={}
    for r in records:
        grouped[(r['method'],r['measure'],r['template_size'],r['condition'])].append(r)
        if r['condition']=='identity':identity[(r['pair_id'],r['method'],r['measure'],r['template_size'])]=r
    summaries=[]
    for (method,measure,ts,condition),rows in grouped.items():
        if len(rows)!=18:raise ValueError('Incomplete condition')
        errors=[r['error_original_px'] for r in rows if r['valid']]
        paired=[(r,identity[(r['pair_id'],method,measure,ts)]) for r in rows]
        both=[(r,b) for r,b in paired if r['valid'] and b['valid']]
        summaries.append(dict(method=method,measure=measure,template_size=ts,condition=condition,angle_deg=rows[0]['angle_deg'],scale=rows[0]['scale'],planned=18,valid=sum(r['valid'] for r in rows),success3_original_count=sum(r['success3_original'] for r in rows),success3_original_rate=float(np.mean([r['success3_original'] for r in rows])),conditional_rmse_original_px=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,conditional_median_original_px=float(np.median(errors)) if errors else None,centre_fallback_rmse_original_px=float(np.sqrt(np.mean([r['centre_fallback_error_original_px']**2 for r in rows]))),centre_rmse_original_px=float(np.sqrt(np.mean([r['centre_error_original_px']**2 for r in rows]))),lost_successes_vs_identity=sum(b['success3_original'] and not r['success3_original'] for r,b in paired),gained_successes_vs_identity=sum(not b['success3_original'] and r['success3_original'] for r,b in paired),both_valid=len(both),mean_paired_error_delta_original_px=float(np.mean([r['error_original_px']-b['error_original_px'] for r,b in both])) if both else None))
    summaries.sort(key=lambda x:(x['template_size'],x['measure'],x['method'],next(i for i,c in enumerate(p['plan']['conditions']) if c['id']==x['condition'])))
    save(OUT/'all_records.json',dict(signature=p['signature'],records=records))
    csvwrite(OUT/'all_records.csv',records)
    save(OUT/'summary.json',dict(signature=p['signature'],summaries=summaries))
    csvwrite(OUT/'summary.csv',summaries)
    check=dict(signature=p['signature'],expected_records=expected,actual_records=len(records),unique_records=len(set(keys)),statuses=dict(Counter(r['status'] for r in records)),all_records_retained=len(records)==expected,len_scalar_cache_files=len(list((OUT/'scalar/cache').glob('*.npz'))),len_learned_cache_files=sum(len(list((OUT/m/'cache').glob('*.npz'))) for m in LEARNED),implementation_exceptions=sum(r['status']=='implementation_exception' for r in records))
    save(OUT/'validation.json',check)
    print(json.dumps(check,indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['freeze','run','summarize']);ap.add_argument('--bundle',choices=['scalar',*LEARNED]);args=ap.parse_args()
    if args.action=='freeze':freeze()
    elif args.action=='run':run(args.bundle)
    else:summarize()
