"""Export at most 20 explicitly capped manifest rows for portable numerical validation.
The parent launches an isolated native child. No full-cohort run or archive copy.
"""
import sys
sys.dont_write_bytecode=True
from runtime import *
from run_baselines import load_manifest,write_json
from scipy.io import savemat
import argparse
import subprocess
import shutil

def child(args):
    c=contract(HERE.parent/'protocol_contract.json')
    rows=load_manifest(args.manifest,args.split,None,c)
    if args.pair_ids: rows=[p for p in rows if p['pair_id'] in args.pair_ids]
    rows=rows[:args.limit]
    if args.verification:
        ver=json.loads(args.verification.read_text('utf-8-sig'))
        if ver.get('passed') is not True: raise RuntimeError('Input verification is not passed')
    else: ver=None
    args.out_dir.mkdir(parents=True,exist_ok=True)
    native=abi.OriginalHOPC();cases=[]
    for row in rows:
        pid=row['pair_id']
        if any(ch in pid for ch in '/\\:'): raise ValueError('Unsafe pair id')
        if row.get('source_available') is False:
            cases.append(dict(pair_id=pid,status='missing_source',missing_archive_members=row.get('missing_archive_members')));continue
        inputs={};meta={}
        for side,key in [('optical','a'),('sar','b')]:
            path=safe_path(args.data_root,row[side+'_relpath'])
            inputs[key],meta[side]=decode_image(path,row[side+'_bytes'],row[side+'_crc32'])
            if ver:
                rec=next(r for r in ver['records'] if r['pair_id']==pid and r['side']==side)
                if meta[side]['sha256']!=rec['sha256']: raise RuntimeError('Verification SHA mismatch '+pid)
        a,b=inputs['a'],inputs['b'];tick=time.perf_counter()
        features=[(core.hopc(a),core.hopc(b)),(native.describe(a),native.describe(b))]
        grids=np.empty((57,57,6,2,2));est=np.full((6,2,2,2),np.nan);valid=np.zeros((6,2,2),np.uint8)
        for si in range(2):
            for ti,ts in enumerate((48,128)):
                for oi,off in enumerate(OFFSETS):
                    start,ss=geometry(ts,off)
                    score=ncc.ncc_grid(*features[si],start,ts,ss+AXIS,ss+AXIS)
                    result=ncc.decode(score,AXIS,[56+off[0],56+off[1]])
                    grids[:,:,oi,ti,si]=score;valid[oi,ti,si]=result['valid']
                    if result['valid']: est[oi,ti,si]=result['estimated_yx']
        payload=dict(a=a,b=b,axis=AXIS,offsets_yx=np.array(OFFSETS),template_sizes=np.array([48,128]),
                     expected_ncc=grids,expected_estimated_yx=est,expected_valid=valid)
        if args.include_descriptors:
            payload.update(descriptors_python_a=features[0][0],descriptors_python_b=features[0][1],descriptors_abi_a=features[1][0],descriptors_abi_b=features[1][1])
        for side,image in [('a',a),('b',b)]:
            xy,desc=core.rift(image);payload['rift_keypoints_'+side+'_xy0']=xy;payload['rift_descriptors_'+side]=desc
            payload['rift_mim_'+side]=core.phase_features(image,core.RIFT_PC)['mim'].astype(np.uint8)
        ma=core.match_descriptors(payload['rift_descriptors_a'],payload['rift_descriptors_b'])
        aa=payload['rift_keypoints_a_xy0'][ma[:,0]];bb=payload['rift_keypoints_b_xy0'][ma[:,1]]
        counts=np.empty((57,57,6,2),np.int32);residual=np.empty_like(counts,dtype=float)
        ve=np.full((6,2,2),np.nan);vv=np.zeros((6,2),np.uint8)
        for ti,ts in enumerate((48,128)):
            for oi,off in enumerate(OFFSETS):
                r,cc,ss=vote(aa,bb,ts,off);counts[:,:,oi,ti]=cc;residual[:,:,oi,ti]=ss;vv[oi,ti]=r['valid']
                if r['valid']:ve[oi,ti]=r['estimated_yx']
        payload.update(rift_matches_a_xy0=aa,rift_matches_b_xy0=bb,expected_vote_counts=counts,expected_vote_residual=residual,
                       expected_vote_valid=vv,expected_vote_estimated_yx=ve)
        out=args.out_dir/(pid+'.mat');savemat(str(out),payload,do_compression=True,oned_as='row')
        cases.append(dict(pair_id=pid,input=str(out.relative_to(HERE.parent/'matlab_validation')),sha256=sha(out),
                          source_inputs=meta,elapsed_s=time.perf_counter()-tick))
        print('exported',pid,round(cases[-1]['elapsed_s'],3),flush=True)
    write_json(args.out_dir/'cases.json',dict(engineering_only=True,manifest_sha256=sha(args.manifest),
               verification_sha256=sha(args.verification) if args.verification else None,cases=cases))
    if args.copy_images:
        target=HERE.parent/'matlab_validation/manifest_inputs';target.mkdir(exist_ok=True)
        (target/'pairs.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in rows),encoding='utf-8')
        if args.verification: shutil.copyfile(args.verification,target/'verification.json')
        for row in rows:
            if row.get('source_available') is False: continue
            for side in ('optical','sar'):
                rel=row[side+'_relpath'];out=target/'data'/Path(rel.replace('\\','/'))
                out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(safe_path(args.data_root,rel),out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--verification',type=Path)
    p.add_argument('--limit',type=int,required=True);p.add_argument('--split',choices=('test','val','train','all'),default='test')
    p.add_argument('--pair-ids',nargs='*');p.add_argument('--include-descriptors',action='store_true')
    p.add_argument('--copy-images',action='store_true');p.add_argument('--child',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args();a.out_dir=a.out_dir.resolve()
    if HERE.parent/'matlab_validation' not in a.out_dir.parents or not 1<=a.limit<=20:p.error('out-dir must be inside matlab_validation; limit must be 1..20')
    if a.child:child(a)
    else:subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),*sys.argv[1:],'--child'],check=True)
if __name__=='__main__':main()
