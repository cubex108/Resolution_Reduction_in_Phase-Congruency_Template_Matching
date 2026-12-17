"""Frozen algorithms, fixed 256px geometry, CPU-only bounded inference.
No nominal target reference enters the correspondence decoder.
"""
from pathlib import Path
import os
import sys
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
# Confine third-party runtime caches to the authorized directory.
for key, sub in (('TEMP','tmp'),('TMP','tmp'),('TMPDIR','tmp'),('NUMBA_CACHE_DIR','cache/numba'),('MPLCONFIGDIR','cache/mpl'),('XDG_CACHE_HOME','cache'),('TORCH_HOME','cache/torch')):
    folder = HERE / sub
    folder.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(folder)
import hashlib
import importlib.util
import json
import time
import zlib
import io
import numpy as np
from PIL import Image
import cv2
cv2.setNumThreads(1)

SYSTEMS = ('HOPC_Py','OfficialHOPC_MEX_ABI','RIFT','XFeat','MINIMA_LoFTR')
AXIS = np.arange(0,113,2)
OFFSETS = ((0,0),(5,0),(0,5),(10,10),(-20,15),(40,-30))
MODELS = {}
PAIR_SEQUENCE = 0

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1<<20), b''): h.update(block)
    return h.hexdigest()

def canonical(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf-8')).hexdigest()

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

core = module('cohort_frozen_core', HERE/'baseline_core_corrected.py')
ncc = module('cohort_ncc_v2', HERE/'ncc_v2_grid.py')
batched_ncc = module('cohort_ncc_v2_batched', HERE/'ncc_v2_batched.py')
NCC_CANDIDATE_BATCH = 64
abi = module('cohort_frozen_abi', HERE/'hopc/hopc_mex_adapter.py')

def contract(path):
    obj = json.loads(Path(path).read_text('utf-8-sig'))
    expected = {'image_geometry':[256,256], 'template_sizes':[48,128],
                'offsets':[list(v) for v in OFFSETS], 'search_extra':112, 'candidate_step':2,
                'baseline_systems':list(SYSTEMS)}
    for key,value in expected.items():
        if obj.get(key) != value: raise ValueError('Unsupported protocol field: '+key)
    return obj

def geometry(ts, off):
    start = np.array([(256-ts)//2+off[0],(256-ts)//2+off[1]],dtype=int)
    search = (256-ts-112)//2
    if np.any(start<0) or np.any(start+ts>256) or search<0 or search+ts+112>256:
        raise ValueError('Geometry exceeds released image')
    return start, search

def safe_path(root, rel):
    root = Path(root).resolve()
    # Manifests may originate on Windows; also usable after moving to Linux.
    text = str(rel).replace('\\','/')
    path = (root/text).resolve()
    if path == root or root not in path.parents: raise ValueError('data path escapes data-root')
    return path

class InputFailure(Exception):
    def __init__(self, status, detail):
        self.status = status
        super().__init__(detail)

def decode_image(path, expected_bytes=None, expected_crc=None):
    try: data = Path(path).read_bytes()
    except OSError as exc: raise InputFailure('input_missing_or_unreadable', str(exc)) from exc
    if expected_bytes is not None and len(data) != int(expected_bytes):
        raise InputFailure('input_integrity_failure','byte length mismatch: '+str(path))
    actual_crc = format(zlib.crc32(data)&0xffffffff,'08x')
    if expected_crc is not None:
        value = int(expected_crc) if isinstance(expected_crc,int) else int(str(expected_crc).lower().removeprefix('0x'),16)
        if value != int(actual_crc,16): raise InputFailure('input_integrity_failure','CRC32 mismatch: '+str(path))
    try:
        with Image.open(io.BytesIO(data)) as im:
            mode = im.mode
            if mode not in ('L','RGB','I;16','I','F'):
                raise ValueError('unsupported image mode '+mode)
            arr = np.asarray(im).astype(np.float64)
        original_shape = list(arr.shape)
        if arr.ndim == 3 and arr.shape[2] == 3:
            arr = arr[:,:,0]*.299 + arr[:,:,1]*.587 + arr[:,:,2]*.114
        if arr.shape != (256,256): raise ValueError('expected 256x256, got '+str(arr.shape))
        if not np.isfinite(arr).all(): raise ValueError('nonfinite image')
        lo, hi = float(arr.min()), float(arr.max())
        arr = (np.zeros_like(arr) if hi-lo<=1e-14 else (arr-lo)/(hi-lo)).astype(np.float32)
    except Exception as exc:
        raise InputFailure('decode_failure',type(exc).__name__+': '+str(exc)) from exc
    return arr, dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),crc32=actual_crc,
                     bytes=len(data),mode=mode,source_shape=original_shape,selected_min=lo,selected_max=hi,
                     constant=hi-lo<=1e-14,normalized_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),
                     normalization='Pillow; RGB .299/.587/.114 in float64; min-max; float32; no resize/EXIF transpose')

def torch_runtime():
    deps = BASE/'models/_deps'
    if deps.is_dir() and str(deps) not in sys.path: sys.path.insert(0,str(deps))
    import torch
    torch.set_num_threads(1)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    torch.manual_seed(20261109)
    return torch

class Learned:
    def __init__(self, name):
        self.torch = torch_runtime()
        self.name = name
        home = BASE/'models'
        sources = json.loads((HERE/'method_sources.json').read_text('utf-8'))
        key = 'xfeat_star' if name == 'XFeat' else 'minima_loftr'
        info = sources[key]
        weight = home/info['weights']
        if not weight.is_file(): raise FileNotFoundError('Required official weight: '+str(weight))
        if sha(weight) != info['weight_sha256']: raise RuntimeError('Official weight SHA256 mismatch: '+str(weight))
        if name == 'XFeat':
            sys.path.insert(0,str(home/'official/xfeat'))
            from modules.xfeat import XFeat
            self.model = XFeat(weights=str(weight),top_k=4096).eval()
        else:
            # XFeat ships a regular third_party package which shadows MINIMA's namespace.
            # Load unchanged LoFTR sources as their own package; relative author imports remain intact.
            package=module('cohort_minima_loftr',home/'official/minima/third_party/LoFTR_minima/src/loftr/__init__.py')
            LoFTR,default_cfg=package.LoFTR,package.default_cfg
            from copy import deepcopy
            cfg = deepcopy(default_cfg)
            cfg['coarse']['temp_bug_fix'] = True
            cfg['match_coarse']['thr'] = .2
            self.model = LoFTR(config=cfg).eval()
            state = self.torch.load(str(weight),map_location='cpu',weights_only=False)
            self.model.load_state_dict(state['state_dict'],strict=True)
        self.model.to('cpu')

    def match(self, a, b):
        torch = self.torch
        with torch.inference_mode():
            ta = torch.from_numpy(np.ascontiguousarray(a,dtype=np.float32))[None,None]
            tb = torch.from_numpy(np.ascontiguousarray(b,dtype=np.float32))[None,None]
            if self.name == 'XFeat':
                aa,bb = self.model.match_xfeat_star(ta,tb,top_k=4096)
                return np.asarray(aa),np.asarray(bb)
            batch = {'image0':ta,'image1':tb}
            self.model(batch)
            return batch['mkpts0_f'].cpu().numpy(),batch['mkpts1_f'].cpu().numpy()

def get_model(system):
    if system not in MODELS:
        MODELS[system] = abi.OriginalHOPC() if system=='OfficialHOPC_MEX_ABI' else Learned(system)
    return MODELS[system]

def vote(aa, bb, ts, off):
    """Correspondences in original image xy. Score 57x57 fixed origin grid.
    Grid candidate = target_xy - source_xy + template_start_xy - search_start.
    Support masks use query geometry only. Nominal target is absent from this API.
    """
    aa=np.asarray(aa,dtype=np.float64).reshape(-1,2)
    bb=np.asarray(bb,dtype=np.float64).reshape(-1,2)
    if aa.shape != bb.shape: raise ValueError('correspondence shape mismatch')
    start, search = geometry(ts,off)
    xy = start[::-1]
    good=(np.isfinite(aa).all(1)&np.isfinite(bb).all(1)&
          (aa>=xy).all(1)&(aa<xy+ts).all(1)&
          (bb>=search).all(1)&(bb<search+ts+112).all(1))
    target = bb[good]-aa[good]+xy-search
    counts=np.zeros((57,57),dtype=np.int32)
    residual=np.zeros((57,57),dtype=np.float64)
    # A 3px disk can reach no more than two cells from floor(origin/2).
    base=np.floor(target/2).astype(np.int64)
    for dy in range(-2,3):
        for dx in range(-2,3):
            ix,iy=base[:,0]+dx,base[:,1]+dy
            keep=(ix>=0)&(ix<57)&(iy>=0)&(iy<57)
            gx,gy=ix[keep],iy[keep]
            sq=np.sum((target[keep]-np.column_stack((gx*2,gy*2)))**2,axis=1)
            accept=sq<=9.
            np.add.at(counts,(gy[accept],gx[accept]),1)
            np.add.at(residual,(gy[accept],gx[accept]),sq[accept])
    best_count=int(counts.max())
    ids=np.flatnonzero(counts.ravel()==best_count)
    index=int(ids[np.argmin(residual.ravel()[ids])])
    iy,ix=np.unravel_index(index,counts.shape)
    valid=best_count>=3
    return dict(valid=valid,status='ok' if valid else 'insufficient_consensus',
                estimated_yx=[int(iy*2),int(ix*2)] if valid else None,
                author_matches=len(aa),support_matches=int(good.sum()),inlier_count=best_count,
                inlier_sum_squared_residual=float(residual[iy,ix]) if valid else None,
                correspondence_reuse='one full released 256px pair; per-query support masks; no reference fitting'), counts, residual

def measure(system): return 'NCC' if system in SYSTEMS[:2] else 'translation_consensus'

def failure_rows(pair, systems, status, detail, elapsed=0.):
    return [dict(pair_id=pair['pair_id'],template_size=ts,offset_y=dy,offset_x=dx,system=s,
                 measure=measure(s),valid=False,success3=False,error_px=None,estimated_y=None,estimated_x=None,
                 status=status,elapsed_s=elapsed,detail_json=json.dumps({'message':detail},ensure_ascii=False))
            for ts in (48,128) for dy,dx in OFFSETS for s in systems]

def process_pair(pair, data_root, systems):
    global PAIR_SEQUENCE
    PAIR_SEQUENCE+=1
    tick=time.perf_counter()
    worker_runtime=dict(process_id=os.getpid(),pair_sequence=PAIR_SEQUENCE,started_monotonic_s=tick,
                        clock='time.perf_counter; Windows Python>=3.10 system-wide monotonic clock')
    provenance={'worker_runtime':worker_runtime}
    if pair.get('source_available') is False or pair.get('missing_archive_members'):
        detail={'source_available':pair.get('source_available'), 'missing_archive_members':pair.get('missing_archive_members',[]), 'reason':'Official inventory pair retained; source absent in released archive', 'worker_runtime':worker_runtime}
        return dict(pair_id=pair['pair_id'],state='complete_with_failures',rows=failure_rows(pair,systems,'missing_source',json.dumps(detail,ensure_ascii=False)),elapsed_s=time.perf_counter()-tick,input_json=json.dumps(detail,ensure_ascii=False))
    try:
        for side in ('optical','sar'):
            path=safe_path(data_root,pair[side+'_relpath'])
            image,meta=decode_image(path,pair.get(side+'_bytes'),pair.get(side+'_crc32'))
            provenance[side]=meta
            if side=='optical': a=image
            else: b=image
    except Exception as exc:
        status=exc.status if isinstance(exc,InputFailure) else 'input_manifest_failure'
        rows=failure_rows(pair,systems,status,str(exc))
        return dict(pair_id=pair['pair_id'],state='failed_input',rows=rows,elapsed_s=time.perf_counter()-tick,
                    input_json=json.dumps(provenance,ensure_ascii=False))
    rows=[]
    features={}
    for system in systems:
        ft=time.perf_counter()
        model_initialization_included=system in ('OfficialHOPC_MEX_ABI','XFeat','MINIMA_LoFTR') and system not in MODELS
        try:
            if system=='HOPC_Py': features[system]=(core.hopc(a),core.hopc(b))
            elif system=='OfficialHOPC_MEX_ABI':
                model=get_model(system);features[system]=(model.describe(a),model.describe(b))
            elif system=='RIFT':
                xa,da=core.rift(a);xb,db=core.rift(b)
                matches=core.match_descriptors(da,db)
                features[system]=(xa[matches[:,0]],xb[matches[:,1]])
            else: features[system]=get_model(system).match(a,b)
        except Exception as exc:
            status='blocked_dependency' if isinstance(exc,(ImportError,FileNotFoundError,OSError)) else 'feature_exception'
            rows.extend(failure_rows(pair,[system],status,type(exc).__name__+': '+str(exc),time.perf_counter()-ft))
            continue
        feature_s=time.perf_counter()-ft
        for ts in (48,128):
            group_scores=None
            group_matching_s=0.
            group_error=None
            if system in SYSTEMS[:2]:
                group_tick=time.perf_counter()
                try:
                    geometries=[geometry(ts,off) for off in OFFSETS]
                    starts=[g[0] for g in geometries]
                    search=geometries[0][1]
                    if any(g[1]!=search for g in geometries):
                        raise ValueError('Six templates must share the same candidate search grid')
                    group_scores=batched_ncc.ncc_grids(*features[system],starts,ts,search+AXIS,search+AXIS,
                                                      interval=5,batch=NCC_CANDIDATE_BATCH)
                    if group_scores.shape!=(len(OFFSETS),len(AXIS),len(AXIS)):
                        raise ValueError('Batched NCC returned unexpected grid shape')
                except Exception as exc:
                    group_error=type(exc).__name__+': '+str(exc)
                group_matching_s=time.perf_counter()-group_tick
            for oi,off in enumerate(OFFSETS):
                qt=time.perf_counter()
                timing=dict(feature_s=feature_s,feature_cost_allocation='1/12 per query',
                            worker_pid=worker_runtime['process_id'],worker_pair_sequence=PAIR_SEQUENCE,
                            model_initialization_included=model_initialization_included)
                if system in SYSTEMS[:2]:
                    timing.update(matching_engine='ncc_v2_batched',candidate_batch=NCC_CANDIDATE_BATCH,
                                  matching_group_id=system+':T'+str(ts),matching_group_queries=len(OFFSETS),
                                  matching_group_s=group_matching_s,
                                  matching_cost_allocation='shared six-offset group wall time / 6; not independent query latency',
                                  allocated_matching_s=group_matching_s/len(OFFSETS))
                else:
                    timing.update(matching_engine='translation_vote',allocated_matching_s=0.)
                try:
                    start,search=geometry(ts,off)
                    if system in SYSTEMS[:2]:
                        if group_error is not None: raise RuntimeError('Batched NCC group failed: '+group_error)
                        # Only candidate computation is shared. Decode/ties and nominal error stay in frozen v2.
                        result=ncc.decode(group_scores[oi],AXIS,np.array([56+off[0],56+off[1]]))
                    else: result,_,_=vote(*features[system],ts,off)
                    estimate=result.pop('estimated_yx')
                    valid=bool(result.pop('valid'))
                    error=float(np.linalg.norm(np.asarray(estimate)-[56+off[0],56+off[1]])) if valid else None
                    query_local_s=time.perf_counter()-qt
                    timing.update(query_local_s=query_local_s,
                                  elapsed_s_accounting='feature_s/12 + allocated_matching_s + measured query_local_s')
                    row=dict(pair_id=pair['pair_id'],template_size=ts,offset_y=off[0],offset_x=off[1],system=system,
                             measure=measure(system),valid=valid,success3=valid and error<3,error_px=error,
                             estimated_y=estimate[0] if valid else None,estimated_x=estimate[1] if valid else None,
                             status=result.pop('status'),elapsed_s=query_local_s+feature_s/12+timing['allocated_matching_s'],
                             detail_json=json.dumps(dict(result,**timing,
                                  template_start_yx=start.tolist(),search_start=search),ensure_ascii=False,allow_nan=False))
                except Exception as exc:
                    row=next(r for r in failure_rows(pair,[system],'matching_exception',type(exc).__name__+': '+str(exc))
                             if (r['template_size'],r['offset_y'],r['offset_x'])==(ts,*off))
                    query_local_s=time.perf_counter()-qt
                    timing.update(query_local_s=query_local_s,
                                  elapsed_s_accounting='feature_s/12 + allocated_matching_s + measured query_local_s')
                    row['elapsed_s']=query_local_s+feature_s/12+timing['allocated_matching_s']
                    row['detail_json']=json.dumps(dict(timing,message=type(exc).__name__+': '+str(exc)),ensure_ascii=False,allow_nan=False)
                rows.append(row)
        del features[system]
    state='complete_with_failures' if any(not r['valid'] for r in rows) else 'complete'
    return dict(pair_id=pair['pair_id'],state=state,rows=rows,elapsed_s=time.perf_counter()-tick,
                input_json=json.dumps(provenance,ensure_ascii=False))


def hopc_preflight_details(da, db):
    starts=[geometry(48,off)[0] for off in OFFSETS]
    grids=batched_ncc.ncc_grids(da,db,starts,48,[48,50],[48,50],interval=5,batch=NCC_CANDIDATE_BATCH)
    if grids.shape!=(6,2,2): raise RuntimeError('Batched NCC preflight shape mismatch')
    worst=0.
    for oi,start in enumerate(starts):
        reference=ncc.ncc_grid(da,db,start,48,[48,50],[48,50],interval=5,batch=32)
        if not np.array_equal(np.isfinite(grids[oi]),np.isfinite(reference)):
            raise RuntimeError('Batched NCC preflight finite-mask mismatch')
        finite=np.isfinite(reference)
        diff=float(np.max(np.abs(grids[oi][finite]-reference[finite]))) if finite.any() else 0.
        if diff>1e-10: raise RuntimeError('Batched NCC preflight differs from v2 reference')
        worst=max(worst,diff)
    return dict(descriptor_shape=list(da.shape),finite_candidates=int(np.isfinite(grids).sum()),
                matching_engine='ncc_v2_batched',group_templates=6,candidate_batch=NCC_CANDIDATE_BATCH,
                reference_max_abs_diff=worst)


def preflight_system(system, requested_systems=()):
    """Invoked only in a fresh child. Validate interfaces before planning any rows."""
    tick=time.perf_counter()
    try:
        rng=np.random.default_rng(20261109)
        a=cv2.resize(rng.random((64,64)).astype(np.float32),(256,256),interpolation=cv2.INTER_CUBIC)
        a=((a-a.min())/(a.max()-a.min())).astype(np.float32)
        b=core.translate(a,4,-6)
        load_s=0.
        if system=='HOPC_Py':
            da,db=core.hopc(a),core.hopc(b)
            details=hopc_preflight_details(da,db)
        elif system=='OfficialHOPC_MEX_ABI':
            t=time.perf_counter();model=get_model(system);load_s=time.perf_counter()-t
            da,db=model.describe(a),model.describe(b)
            if da.ndim!=3 or da.shape[:2]!=(256,256) or da.shape!=db.shape or not np.isfinite(da).all() or not np.isfinite(db).all():
                raise RuntimeError('Native ABI returned malformed/nonfinite HWC tensor')
            details=hopc_preflight_details(da,db)
        elif system=='RIFT':
            xa,da=core.rift(a);xb,db=core.rift(b);m=core.match_descriptors(da,db)
            details={'keypoints_a':len(xa),'keypoints_b':len(xb),'matches':len(m)}
        else:
            # Reproduce production co-loading order, not just standalone imports.
            if system=='MINIMA_LoFTR' and 'XFeat' in requested_systems: get_model('XFeat')
            t=time.perf_counter();model=get_model(system);load_s=time.perf_counter()-t
            aa,bb=model.match(a,b)
            if aa.ndim!=2 or aa.shape[1]!=2 or aa.shape!=bb.shape or not np.isfinite(aa).all() or not np.isfinite(bb).all():
                raise RuntimeError('Malformed/nonfinite author correspondence arrays')
            vote(aa,bb,48,(0,0))
            details={'author_matches':len(aa),'batch_size':1,'input_shape':[1,1,256,256]}
        return dict(system=system,available=True,device='cpu',model_load_s=load_s,elapsed_s=time.perf_counter()-tick,details=details)
    except Exception as exc:
        return dict(system=system,available=False,elapsed_s=time.perf_counter()-tick,
                    reason=type(exc).__name__+': '+str(exc),
                    action='Use a Python 3.10 environment with the documented CPU torch stack; verify official source, weight SHA256 and DLL paths in provenance. Install/repair dependencies in a separate authorized environment, then rerun --preflight. Exclude a blocked method explicitly with --systems to run available methods.')
