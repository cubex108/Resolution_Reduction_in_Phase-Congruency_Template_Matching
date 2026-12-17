"""Full-cohort baseline runner. No image cap unless --smoke --limit is explicit.
Run with python -B. All persistent writes are restricted to this baselines folder.
"""
import sys
sys.dont_write_bytecode = True
from runtime import *
import argparse
import concurrent.futures as futures
import importlib.metadata
import multiprocessing
import platform
import sqlite3
from collections import Counter

SCHEMA = """
CREATE TABLE IF NOT EXISTS run_metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS pairs(pair_id TEXT PRIMARY KEY,sensor TEXT,scene TEXT,official_split TEXT,manifest_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS observations(
 pair_id TEXT NOT NULL,template_size INTEGER NOT NULL,offset_y INTEGER NOT NULL,offset_x INTEGER NOT NULL,
 system TEXT NOT NULL,measure TEXT NOT NULL,valid INTEGER NOT NULL CHECK(valid IN (0,1)),
 success3 INTEGER NOT NULL CHECK(success3 IN (0,1)),error_px REAL,estimated_y REAL,estimated_x REAL,
 status TEXT NOT NULL,elapsed_s REAL NOT NULL,detail_json TEXT NOT NULL,
 PRIMARY KEY(pair_id,template_size,offset_y,offset_x,system,measure),
 CHECK(success3<=valid),CHECK((valid=1 AND error_px IS NOT NULL AND estimated_y IS NOT NULL AND estimated_x IS NOT NULL)
 OR (valid=0 AND error_px IS NULL AND estimated_y IS NULL AND estimated_x IS NULL)),
 FOREIGN KEY(pair_id) REFERENCES pairs(pair_id));
CREATE TABLE IF NOT EXISTS pair_runs(pair_id TEXT PRIMARY KEY,state TEXT NOT NULL,row_count INTEGER NOT NULL,
 elapsed_s REAL NOT NULL,protocol_sha256 TEXT NOT NULL,input_json TEXT NOT NULL,attempts INTEGER NOT NULL DEFAULT 0,
 FOREIGN KEY(pair_id) REFERENCES pairs(pair_id));
CREATE INDEX IF NOT EXISTS obs_system_status ON observations(system,status);
"""
COLUMNS = ('pair_id','template_size','offset_y','offset_x','system','measure','valid','success3',
           'error_px','estimated_y','estimated_x','status','elapsed_s','detail_json')
RETRY = ('failed_input','worker_failure')


def write_json(path, obj):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def inventory(systems):
    """No downloads. Hash local source, DLL and weights; record actual dependency paths."""
    tracked={}
    # Hash the installed code and external assets when creating the run signature.
    for name in ('method_sources.json','hopc/hopc_mex_adapter.py',
                 'hopc/native_adapter/mx_adapter.c','hopc/native_adapter/mex_adapter.c'):
        tracked[name]=sha(HERE/name)
    if 'OfficialHOPC_MEX_ABI' in systems:
        native = HERE/'hopc'
        for path in sorted(native.rglob('*')):
            if path.is_file() and path.suffix.lower() in ('.dll', '.mexw64'):
                tracked[path.relative_to(HERE).as_posix()] = sha(path)
    for path in sorted(HERE.glob('*.py')): tracked[path.name]=sha(path)
    home=BASE/'models'
    assets={}
    for s,folder,weight in [('XFeat','xfeat','official/xfeat/weights/xfeat.pt'),('MINIMA_LoFTR','minima','weights/minima_loftr.ckpt')]:
        if s not in systems: continue
        source=home/'official'/folder
        tree={p.relative_to(source).as_posix():sha(p) for p in sorted(source.rglob('*.py'))} if source.is_dir() else {}
        wp=home/weight
        assets[s]={'source':str(source),'source_files_sha256':tree,'weight':str(wp),
                   'weight_sha256':sha(wp) if wp.is_file() else None,'weight_bytes':wp.stat().st_size if wp.is_file() else None}
    deps=home/'_deps'
    versions={}
    for path in [None,str(deps)]:
        distributions=importlib.metadata.distributions() if path is None else importlib.metadata.distributions(path=[path])
        for dist in distributions:
            name=(dist.metadata.get('Name') or '').lower()
            if name in ('numpy','scipy','pillow','opencv-python','torch','torchvision','kornia','einops','yacs','loguru'):
                versions[name]={'version':dist.version,'location':str(dist.locate_file(''))}
    return dict(source_sha256=tracked,learned_assets=assets,dependencies=versions,
                python=sys.version,executable=sys.executable,platform=platform.platform(),device='cpu',
                matlab_runtime_available=False,dependency_policy='existing local assets only; no downloads',
                decoding='Pillow RGB luminance float64 -> per-image min-max -> float32; no geometry changes')


def load_manifest(path, split, limit, c):
    pairs=[];seen=set()
    with Path(path).open(encoding='utf-8-sig') as f:
        for line_number,line in enumerate(f,1):
            if not line.strip(): continue
            row=json.loads(line)
            missing=set(c['manifest_fields'])-set(row)
            if missing: raise ValueError('manifest line %d missing %s'%(line_number,sorted(missing)))
            pid=row['pair_id']
            if not isinstance(pid,str) or not pid or pid in seen: raise ValueError('duplicate/invalid pair_id at line '+str(line_number))
            seen.add(pid)
            if row['official_split'] not in ('train','val','test'): raise ValueError('unknown official split at line '+str(line_number))
            if split=='all' or row['official_split']==split: pairs.append(row)
    order={'test':0,'val':1,'train':2}
    pairs.sort(key=lambda p:order[p['official_split']]) # preserve manifest order within split
    if limit is not None: pairs=pairs[:limit]
    if not pairs: raise ValueError('No pairs selected; inspect --split and manifest')
    return pairs


def signature_config(args, systems, c, inv):
    # Paths and worker count may change when moving/resuming. Content and numerical inputs may not.
    assets={s:{k:v for k,v in a.items() if k not in ('source','weight')} for s,a in inv['learned_assets'].items()}
    return dict(schema_version=1,protocol_sha256=sha(args.contract),manifest_sha256=sha(args.manifest),
                split=args.split,systems=systems,smoke=args.smoke,limit=args.limit,
                selected_geometry={k:c[k] for k in ('image_geometry','template_sizes','offsets','search_extra','candidate_step')},
                source_sha256=inv['source_sha256'],learned_assets=assets,
                dependencies={k:v['version'] for k,v in inv['dependencies'].items()},python_version=platform.python_version(),
                device='cpu',threads=1,seed=20261109,
                match_policy='full-256 context; centre support masks; 57x57 translation vote; >=3 inliers within 3px; count/SSE/row-major tie',
                hopc_policy='six-offset NCC v2 groups per template size; candidate batch64; direct-centering interval5; denominator>1e-12; exact-constant rejection; frozen v2 decode and row-major ties',
                timing_policy='feature_s/12 + shared HOPC matching_group_s/6 + measured query-local work; no independent per-query latency claim',
                reference='released nominal alignment only; never fitted; same-image correspondences reused across T and offsets')


def connect(path, config, pairs):
    db=sqlite3.connect(str(path),timeout=60)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=FULL')
    db.execute('PRAGMA foreign_keys=ON')
    db.executescript(SCHEMA)
    sig=canonical(config)
    old=db.execute("SELECT value FROM run_metadata WHERE key='config_sha256'").fetchone()
    if old and old[0]!=sig:
        db.close();raise ValueError('Resume refused: configuration/source/manifest signature differs; use a new --out database')
    if not old and (db.execute('SELECT COUNT(*) FROM observations').fetchone()[0] or db.execute('SELECT COUNT(*) FROM pair_runs').fetchone()[0]):
        db.close();raise ValueError('Unsigned existing database refused')
    with db:
        db.execute('INSERT OR IGNORE INTO run_metadata VALUES (?,?)',('config_sha256',sig))
        db.execute('INSERT OR IGNORE INTO run_metadata VALUES (?,?)',('config_json',json.dumps(config,ensure_ascii=False)))
        for p in pairs:
            db.execute('INSERT OR IGNORE INTO pairs VALUES (?,?,?,?,?)',(p['pair_id'],p['sensor'],p['scene'],p['official_split'],json.dumps(p,ensure_ascii=False)))
    return db,sig


def expected_keys(pid, systems):
    return {(pid,ts,dy,dx,s,measure(s)) for ts in (48,128) for dy,dx in OFFSETS for s in systems}


def done(db, pair, systems, protocol_sha, retry):
    pid=pair['pair_id']
    row=db.execute('SELECT state,row_count,protocol_sha256 FROM pair_runs WHERE pair_id=?',(pid,)).fetchone()
    if not row or row[0]=='running': return False
    if row[2]!=protocol_sha: raise ValueError('pair protocol hash mismatch: '+pid)
    keys=set(db.execute('SELECT pair_id,template_size,offset_y,offset_x,system,measure FROM observations WHERE pair_id=?',(pid,)))
    if keys!=expected_keys(pid,systems) or row[1]!=len(keys): raise ValueError('Corrupt completed pair coverage: '+pid)
    if retry and (row[0] in RETRY or db.execute("SELECT 1 FROM observations WHERE pair_id=? AND (status LIKE 'blocked_%' OR status IN ('feature_exception','matching_exception')) LIMIT 1",(pid,)).fetchone()):
        return False
    return True


def begin_pair(db, pid, protocol_sha):
    with db:
        db.execute('INSERT INTO pair_runs VALUES (?,?,?,?,?,?,?) ON CONFLICT(pair_id) DO UPDATE SET state=excluded.state,attempts=pair_runs.attempts+1',
                   (pid,'running',0,0.,protocol_sha,'{}',1))


def commit_pair(db, result, systems, protocol_sha):
    pid=result['pair_id'];rows=result['rows']
    keys=[tuple(r[k] for k in COLUMNS[:6]) for r in rows]
    if len(keys)!=len(set(keys)) or set(keys)!=expected_keys(pid,systems): raise ValueError('Worker coverage mismatch: '+pid)
    for r in rows:
        if r['valid']:
            e=float(np.linalg.norm(np.array([r['estimated_y'],r['estimated_x']])-[56+r['offset_y'],56+r['offset_x']]))
            if not np.isfinite(e) or abs(e-r['error_px'])>1e-10 or bool(r['success3'])!=(e<3): raise ValueError('Worker endpoint inconsistent')
            if r['estimated_y'] not in AXIS or r['estimated_x'] not in AXIS: raise ValueError('Prediction outside candidate grid')
        elif r['success3'] or any(r[k] is not None for k in ('error_px','estimated_y','estimated_x')): raise ValueError('Invalid failure endpoint')
    with db: # only the parent process ever writes SQLite; all observations + completion atomic
        db.execute('DELETE FROM observations WHERE pair_id=?',(pid,))
        db.executemany('INSERT INTO observations VALUES ('+','.join('?' for _ in COLUMNS)+')',
                       [tuple(r[k] for k in COLUMNS) for r in rows])
        db.execute('UPDATE pair_runs SET state=?,row_count=?,elapsed_s=?,protocol_sha256=?,input_json=? WHERE pair_id=?',
                   (result['state'],len(rows),result['elapsed_s'],protocol_sha,result['input_json'],pid))


def report(db, args, systems, pairs, sig, inv):
    counts=[dict(system=s,status=st,count=n) for s,st,n in db.execute('SELECT system,status,COUNT(*) FROM observations GROUP BY system,status')]
    planned=len(pairs)*12*len(systems)
    actual=db.execute('SELECT COUNT(*) FROM observations').fetchone()[0]
    issues=[]
    for r in counts:
        if r['status'] in ('blocked_dependency','feature_exception','matching_exception','worker_exception'):
            examples=[x[0] for x in db.execute('SELECT DISTINCT detail_json FROM observations WHERE system=? AND status=? LIMIT 2',(r['system'],r['status']))]
            issues.append(dict(system=r['system'],status=r['status'],examples=examples,
                action='Inspect local official source/weight/dependency paths in provenance; resolve in a compatible environment, then use a NEW database if code/dependencies change. --retry-failures only reattempts unchanged signed configuration.'))
    result=dict(config_sha256=sig,protocol_sha256=sha(args.contract),smoke_only=args.smoke,
                selected_pairs=len(pairs),selected_splits=dict(Counter(p['official_split'] for p in pairs)),
                planned_observations=planned,stored_observations=actual,coverage_complete=actual==planned,
                pair_states=dict(db.execute('SELECT state,COUNT(*) FROM pair_runs GROUP BY state')),status_counts=counts,
                method_issues=issues,dependency_availability=inv['dependencies'],
                interpretation='Engineering smoke only; no manuscript evidence' if args.smoke else 'Full selected split; released nominal registration, no independent per-pair ground truth',
                limitations=['OfficialHOPC_MEX_ABI is the pinned Windows ABI wrapper, not a new MATLAB runtime equivalence claim.',
                'RIFT is the disclosed corrected Python descriptor/detector port with translation-consensus decoder, not native RIFT affine evaluation.',
                'RIFT and learned methods reuse full-image correspondences across offsets. Only keypoint centres are restricted to template/search; descriptor receptive fields may extend beyond supports.',
                'XFeat internally resizes its feature pyramid and maps keypoints back to original 256px coordinates. No external 512px crop or upscale.',
                'MINIMA LoFTR receives original 256x256 float32 tensors; CPU inference, official strict checkpoint load.',
                'Same released image pair, nominal alignment and correspondence reuse do not establish independent recovery from image translations.',
                'Failures remain unsuccessful in planned denominator. Query elapsed_s allocates shared features /12 and each HOPC six-offset matching group /6 plus measured query-local work; not independent query latency; engineering timing only.'])
    write_json(Path(str(args.out)+'.report.json'),result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--contract',type=Path,default=HERE.parent/'protocol_contract.json')
    parser.add_argument('--split',choices=('test','val','train','all'),default='test')
    parser.add_argument('--workers',type=int,choices=(1,2,3,4),default=1,help='CPU only; up to 4 classic-only workers, at most 2 when learned systems are selected')
    parser.add_argument('--systems',nargs='+',default=list(SYSTEMS),help='space or comma separated contract system names')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--limit',type=int,help='engineering cap; requires --smoke')
    parser.add_argument('--retry-failures',action='store_true')
    parser.add_argument('--preflight',action='store_true',help='report local dependencies and asset hashes; do not evaluate')
    args=parser.parse_args()
    systems=[s for v in args.systems for s in v.split(',')]
    if len(systems)!=len(set(systems)) or not set(systems)<=set(SYSTEMS): parser.error('unknown/duplicate system')
    systems=[s for s in SYSTEMS if s in systems]
    if not systems: parser.error('at least one system required')
    if args.workers>2 and any(s in SYSTEMS[3:] for s in systems):
        parser.error('--workers must be <=2 when XFeat or MINIMA_LoFTR is selected; 3/4 workers are classic-only')
    if args.limit is not None and (not args.smoke or args.limit<1): parser.error('--limit requires --smoke and a positive value')
    if args.smoke and args.limit is None: parser.error('--smoke requires an explicit --limit')
    if args.out is None: parser.error('--out is required, including for --preflight')
    args.out=args.out.resolve()
    if HERE not in args.out.parents: parser.error('--out must remain inside authorized baselines directory')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    c=contract(args.contract)
    inv=inventory(systems)
    probes=[]
    # One fresh process per method: native faults and model import failures cannot poison later probes.
    for system in systems:
        try:
            with futures.ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn')) as probe_pool:
                probes.append(probe_pool.submit(preflight_system,system,systems).result())
        except Exception as exc:
            probes.append(dict(system=system,available=False,reason=type(exc).__name__+': '+str(exc),action='Native/model probe process failed; inspect pinned DLL/runtime dependencies. Do not launch this method until preflight passes.'))
        print('preflight',system,probes[-1]['available'],flush=True)
    inv['interface_probes']=probes
    available=all(p['available'] for p in probes)
    write_json(Path(str(args.out)+'.preflight.json'),dict(available=available,inventory=inv,method_probes=probes))
    if not available:
        print('Job blocked by unavailable global interface; inspect '+str(args.out)+'.preflight.json',file=sys.stderr,flush=True)
        raise SystemExit(2)
    if args.preflight:
        print('Preflight PASS; no evaluation or database created.',flush=True);return
    if args.manifest is None or args.data_root is None: parser.error('--manifest and --data-root required')
    pairs=load_manifest(args.manifest,args.split,args.limit,c)
    config=signature_config(args,systems,c,inv)
    db,sig=connect(args.out,config,pairs)
    write_json(Path(str(args.out)+'.provenance.json'),dict(config_sha256=sig,config=config,inventory=inv,
               manifest=str(args.manifest.resolve()),data_root=str(args.data_root.resolve()),workers=args.workers))
    todo=[p for p in pairs if not done(db,p,systems,config['protocol_sha256'],args.retry_failures)]
    print(json.dumps(dict(selected_pairs=len(pairs),pending_pairs=len(todo),systems=systems,smoke=args.smoke)),flush=True)
    ctx=multiprocessing.get_context('spawn')
    # At most 2*workers tasks in flight; decoded images and descriptors remain in workers.
    # A native crash invalidates the pool: retain failures for all submitted pairs, leave unsent pairs resumable.
    repeated_failures={}
    try:
        with futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=ctx) as pool:
            pending={};iterator=iter(todo);exhausted=False
            while pending or not exhausted:
                while not exhausted and len(pending)<args.workers*2:
                    try: p=next(iterator)
                    except StopIteration: exhausted=True;break
                    begin_pair(db,p['pair_id'],config['protocol_sha256'])
                    pending[pool.submit(process_pair,p,str(args.data_root.resolve()),systems)]=p
                if not pending: break
                ready,_=futures.wait(pending,return_when=futures.FIRST_COMPLETED)
                for future in ready:
                    p=pending.pop(future)
                    try: result=future.result()
                    except Exception as exc:
                        result=dict(pair_id=p['pair_id'],state='worker_failure',elapsed_s=0.,input_json='{}',
                                    rows=failure_rows(p,systems,'worker_exception',type(exc).__name__+': '+str(exc)))
                    commit_pair(db,result,systems,config['protocol_sha256'])
                    print(p['pair_id'],result['state'],len(result['rows']),round(result['elapsed_s'],3),flush=True)
                    for system in systems:
                        problem=next((r for r in result['rows'] if r['system']==system and r['status'] in ('blocked_dependency','feature_exception','worker_exception')),None)
                        key=(problem['status'],problem['detail_json']) if problem else None
                        prior,count=repeated_failures.get(system,(None,0))
                        count=count+1 if key is not None and key==prior else (1 if key is not None else 0)
                        repeated_failures[system]=(key,count)
                        if count>=3: raise RuntimeError('Job halted: repeated identical infrastructure/feature failure for '+system+'; remaining pairs are resumable. Inspect report examples and preflight.')
    finally:
        result=report(db,args,systems,pairs,sig,inv)
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        db.close()
        print(json.dumps(dict(coverage_complete=result['coverage_complete'],stored=result['stored_observations'],planned=result['planned_observations'],method_issues=len(result['method_issues']))),flush=True)

if __name__=='__main__':
    multiprocessing.freeze_support()
    main()
