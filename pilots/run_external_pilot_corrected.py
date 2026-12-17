"""Frozen nominal-alignment pilot. All failures and all preselected images retained."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys,json,hashlib,time,argparse,concurrent.futures,traceback
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('benchmark', 'benchmark/engine/runtime', 'benchmark/baselines', 'benchmark/baselines/hopc')]
from cohorts import PILOT, select
from imaging_core import read_image,extract_feature,PC_DEFAULTS
from matching_metrics import similarity_maps,summarize_map,quantize_fixed
from baseline_core_corrected import hopc,descriptor_ncc_map,rift,rift_match
from hopc_mex_adapter import OriginalHOPC
DATASET=os.environ.get('PILOT_DATASET','3mos')
if DATASET not in ('3mos','osdataset'):raise ValueError('PILOT_DATASET must be 3mos or osdataset')
OUT=ROOT/'results'/('external_pilot_'+DATASET+'_corrected')
OFFSETS=[(0,0),(5,0),(0,5),(10,10),(-20,15),(40,-30)]
STRATEGIES=['raw','full_pc','down_pc','mfpc'];SIZES=[48,128]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def save(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def load():
 p=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));sig=p.pop('signature');assert canonical(p)==sig;p['signature']=sig
 for name,h in p['code_hashes'].items():assert sha(ROOT/name)==h,('changed source',name)
 return p

def pilot_pairs():
 if DATASET=='3mos':
  test,_=select(ROOT/'benchmark/metadata/pairs.jsonl')
  for pid in PILOT:
   r=test[pid]
   yield dict(pair_id=pid.replace('_opt_','_'),source='3MOS',sensor=r['sensor'],scene=r['scene'],
              a='benchmark/data/'+r['optical_relpath'],b='benchmark/data/'+r['sar_relpath'])
 else:
  for token in json.loads((ROOT/'external/analysis_plan.json').read_text('utf-8'))['osdataset']['pilot_ids']:
   yield dict(pair_id='OSdataset_256_test_'+token,source='OSdataset',sensor='GF3',scene='unknown',
              a=f'data/OSdataset/256/test/opt{token}.png',b=f'data/OSdataset/256/test/sar{token}.png')

def freeze():
 if (OUT/'protocol.json').exists():raise RuntimeError('Protocol exists; use it unchanged or create separately versioned experiment')
 pairs=list(pilot_pairs());assert len(pairs)==12
 (OUT/'crops').mkdir(parents=True,exist_ok=True)
 out=[]
 for pair in pairs:
  pair=dict(pair);imgs=[];meta=[]
  for side in ['a','b']:
   source=Path(pair[side]);source=source if source.is_absolute() else ROOT/source
   image,info=read_image(source,pair.get(side+'_mode','gray'),return_info=True)
   if min(image.shape)<256:raise ValueError(('image too small',pair['pair_id'],side,image.shape))
   cy,cx=np.array(image.shape)//2;crop=image[cy-128:cy+128,cx-128:cx+128].copy()
   imgs.append(crop);meta.append({'side':side,'source':str(source.relative_to(ROOT)),'source_sha256':sha(source),'full_shape':list(image.shape),'crop_origin_yx':[int(cy-128),int(cx-128)],'read_info':info})
  if meta[0]['full_shape']!=meta[1]['full_shape']:raise ValueError('Unequal nominal grids require independent transformation before evaluation')
  f=OUT/'crops'/(pair['pair_id']+'.npz');np.savez_compressed(f,a=imgs[0],b=imgs[1]);pair['crop_sha256']=sha(f);pair['source_metadata']=meta;out.append(pair)
 sourcefiles=['pilots/run_external_pilot_corrected.py','benchmark/engine/runtime/imaging_core.py','benchmark/engine/runtime/matching_metrics.py',
              'benchmark/baselines/baseline_core_corrected.py','benchmark/baselines/hopc/hopc_mex_adapter.py',
              'benchmark/baselines/hopc/upstream/HOPC_pinned/denseBlockHOPC.mexw64','benchmark/baselines/hopc/native_adapter/libmx.dll',
              'benchmark/baselines/hopc/native_adapter/libmex.dll','benchmark/cohorts.py','external/analysis_plan.json']
 protocol=dict(implementation='corrected noise threshold',manifest_sha256=canonical(pairs),pairs=out,offsets=OFFSETS,
               template_sizes=SIZES,strategies=STRATEGIES,grid_step=2,grid_count=57*57,bins=32,
               PC_parameters=PC_DEFAULTS,code_hashes={name:sha(ROOT/name) for name in sourcefiles})
 protocol['signature']=canonical(protocol);save(OUT/'protocol.json',protocol);print('FROZEN',len(out),'pairs',protocol['signature'],flush=True)

def base(p,T,off,system,measure):
 return dict(pair_id=p['pair_id'],source=p.get('source','unknown'),sensor=p.get('sensor','unknown'),scene=p.get('scene','unknown'),template_size=T,offset=list(off),system=system,measure=measure,error_px=None,success3=False,valid=False,status='not_run',estimated_yx=None,true_yx=[56+off[0],56+off[1]])
def extract_result(score,rows,cols,truth,T):
 info=summarize_map(score,rows,cols,truth,(T,T));valid=not info['degenerate']
 near=np.abs(score-float(np.max(score)))<=max(1e-12,abs(float(np.max(score)))*1e-12)
 near_points=np.column_stack(np.where(near));outside=np.any(np.linalg.norm(np.column_stack((rows[near_points[:,0]],cols[near_points[:,1]]))-np.asarray(info['estimated_top_left']),axis=1)>=3)
 return dict(error_px=info['err'] if valid else None,success3=bool(info['success3']),valid=valid,status='ok' if valid else 'flat_map',estimated_yx=info['estimated_top_left'] if valid else None,peak_ties=info['peak_tie_count'],near_peak_candidates=int(np.sum(near)),spatially_ambiguous_peak=bool(outside),success3_unambiguous=bool(info['success3'] and not outside),PSR=info['PSR'])
def descriptor_result(aa,bb,tr,tc,ss,T,truth):
 full=descriptor_ncc_map(aa[tr:,tc:,:],bb,0,T);axis=np.arange(0,113,2);score=full[ss+axis[:,None],ss+axis[None,:]];finite=np.isfinite(score)
 if not finite.any():return dict(status='undefined_NCC')
 peak=float(np.nanmax(score));lo=float(np.nanmin(score))
 if peak-lo<=max(abs(peak),abs(lo),1e-300)*1e-12:return dict(status='flat_NCC')
 i,j=np.unravel_index(np.argmax(np.where(finite,score,-np.inf)),score.shape);estimate=[int(axis[i]),int(axis[j])];e=float(np.linalg.norm(np.asarray(estimate)-truth))
 return dict(error_px=e,success3=e<3,valid=True,status='ok',estimated_yx=estimate,peak_ties=int(np.sum(score==peak)),PSR=None)

def process_pair(pair):
 protocol=load();f=OUT/'crops'/(pair['pair_id']+'.npz');assert sha(f)==pair['crop_sha256'];target=OUT/'pairs'/(pair['pair_id']+'.json')
 if target.exists():
  old=json.loads(target.read_text(encoding='utf-8'));assert old['signature']==protocol['signature'];return pair['pair_id'],'cached'
 with np.load(f) as data:a,b=data['a'],data['b']
 # Compile the histogram kernels outside recorded diagnostic extraction times.
 similarity_maps(a[:4,:4],b[:8,:8],bins=32,step=2)
 core=OriginalHOPC();start=time.perf_counter();features={};feature_errors={};feature_times={}
 for system in STRATEGIES+['HOPC_Py','OfficialHOPC_MEX_ABI']:
  t=time.perf_counter()
  try:
   if system in STRATEGIES:features[system]=(extract_feature(a,system),extract_feature(b,system))
   elif system=='HOPC_Py':features[system]=(hopc(a),hopc(b))
   else:features[system]=(core.describe(a),core.describe(b))
  except Exception as exc:feature_errors[system]=type(exc).__name__+': '+str(exc)
  feature_times[system]=time.perf_counter()-t
 seed=int.from_bytes(hashlib.sha256(pair['pair_id'].encode()).digest()[:4],'little')^20261028
 try:H,rift_meta=rift_match(rift(a),rift(b),seed)
 except Exception as exc:H=None;rift_meta={'status':type(exc).__name__+': '+str(exc)}
 rows=[];maps={};structure=[]
 for T in SIZES:
  S=T+112;ss=(256-S)//2
  for off in OFFSETS:
   dy,dx=off;tr=(256-T)//2+dy;tc=(256-T)//2+dx;truth=np.array([tr-ss,tc-ss]);assert np.array_equal(truth,[56+dy,56+dx]);assert 0<=tr<=256-T and 0<=tc<=256-T
   for system in STRATEGIES+['HOPC_Py','OfficialHOPC_MEX_ABI']:
    measures=['MI','CCRE'] if system in STRATEGIES else ['NCC'];records=[base(pair,T,off,system,m) for m in measures]
    if system in feature_errors:
     for rec in records:rec['status']='feature_exception: '+feature_errors[system]
    else:
     aa,bb=features[system]
     try:
      if system in STRATEGIES:
       scores=similarity_maps(aa[tr:tr+T,tc:tc+T],bb[ss:ss+S,ss:ss+S],bins=32,step=2,template_range=(0,1),search_range=(0,1))
       for rec in records:
        rec.update(extract_result(scores[rec['measure']],scores['rows'],scores['cols'],truth,T))
        q=quantize_fixed(aa[tr:tr+T,tc:tc+T],32,(0,1));counts=np.bincount(q.ravel(),minlength=32);probs=counts[counts>0]/q.size;rec['template_occupied_bins']=int(len(probs));rec['template_entropy_nats']=float(-np.sum(probs*np.log(probs)))
        if off==(0,0) and rec['measure']=='MI':maps[f'T{T}_{system}']=scores['MI']
      else:records[0].update(descriptor_result(aa,bb,tr,tc,ss,T,truth))
     except Exception as exc:
      for rec in records:rec['status']='matching_exception: '+type(exc).__name__+': '+str(exc)
    rows.extend(records)
   rec=base(pair,T,off,'RIFT_Py','affine');rec['status']=rift_meta['status'];rec['rift_details']=rift_meta
   if H is not None:
    centre=np.array([tc+(T-1)/2,tr+(T-1)/2,1.]);estimate=H@centre;error=float(np.linalg.norm(estimate[:2]-centre[:2]));rec.update(error_px=error,success3=error<3,valid=True,estimated_yx=[float(estimate[1]-(T-1)/2-ss),float(estimate[0]-(T-1)/2-ss)],status='ok')
   rows.append(rec)
   patch=a[tr:tr+T,tc:tc+T];structure.append({'template_size':T,'offset':list(off),'variance':float(np.var(patch)),'mean_gradient':float(np.mean(np.hypot(*np.gradient(patch))))})
 assert len(rows)==132
 if H is not None:rift_meta['affine']=H.tolist()
 out=dict(pair_id=pair['pair_id'],signature=protocol['signature'],rows=rows,feature_diagnostic_seconds=feature_times,diagnostic_total_seconds=time.perf_counter()-start,rift_details=rift_meta,reference_patch_diagnostics=structure)
 save(target,out);(OUT/'maps').mkdir(exist_ok=True);np.savez_compressed(OUT/'maps'/(pair['pair_id']+'.npz'),**maps)
 return pair['pair_id'],round(time.perf_counter()-start,2)

def validate():
 # End-to-end synthetic coordinate control, including a noncentral query and native binary.
 rng=np.random.default_rng(20261028);a=rng.random((256,256));core=OriginalHOPC();checks=[]
 for T,off in [(48,(0,0)),(128,(40,-30))]:
  S=T+112;ss=(256-S)//2;tr=(256-T)//2+off[0];tc=(256-T)//2+off[1];truth=np.array([56+off[0],56+off[1]])
  for system in STRATEGIES:
   f=extract_feature(a,system);scores=similarity_maps(f[tr:tr+T,tc:tc+T],f[ss:ss+S,ss:ss+S],bins=32,step=2,template_range=(0,1),search_range=(0,1))
   for measure in ['MI','CCRE']:
    result=extract_result(scores[measure],scores['rows'],scores['cols'],truth,T);result['truth_score_gap_from_max']=float(np.max(scores[measure])-scores[measure][truth[0]//2,truth[1]//2]);checks.append({'T':T,'offset':off,'system':system,'measure':measure,**result})
  for system,d in [('HOPC_Py',hopc(a)),('OfficialHOPC_MEX_ABI',core.describe(a))]:checks.append({'T':T,'offset':off,'system':system,'measure':'NCC',**descriptor_result(d,d,tr,tc,ss,T,truth)})
 failures=[r for r in checks if not r.get('valid') or (r.get('truth_score_gap_from_max',0)>1e-10 if r['measure'] in ['MI','CCRE'] else r['error_px']>1e-8)];save(OUT/'coordinate_controls.json',{'checks':checks,'failures':failures,'pass':not failures,'criterion':'MI/CCRE: identical image truth attains maximum to numerical tolerance; the decoder may choose another indistinguishable peak. NCC: unique exact self location. Original decoder behavior retained.', 'ambiguous_self_trials':sum(r.get('spatially_ambiguous_peak',False) for r in checks)});assert not failures,failures
 print('coordinate controls passed',len(checks),flush=True)

def main(workers):
 p=load();(OUT/'pairs').mkdir(exist_ok=True)
 with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
  futs=[pool.submit(process_pair,pair) for pair in p['pairs']]
  for i,f in enumerate(concurrent.futures.as_completed(futs),1):print(i,len(futs),*f.result(),flush=True)
 results=[json.loads((OUT/'pairs'/(p1['pair_id']+'.json')).read_text(encoding='utf-8')) for p1 in p['pairs']];allrows=[row for result in results for row in result['rows']];save(OUT/'observations.json',allrows);save(OUT/'completion.json',{'pairs':len(results),'observations':len(allrows),'expected_observations':len(p['pairs'])*132,'signature':p['signature'],'all_pairs_retained':len(results)==len(p['pairs'])})
if __name__=='__main__':
 parser=argparse.ArgumentParser(description='Set PILOT_DATASET to 3mos or osdataset, then freeze and run each cohort.');parser.add_argument('mode',choices=['freeze','validate','run']);parser.add_argument('--workers',type=int,default=2);args=parser.parse_args()
 if args.mode=='freeze':freeze()
 elif args.mode=='validate':validate()
 else:main(args.workers)
