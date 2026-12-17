"""Bounded scalar evaluation, with one durable SQLite transaction per pair."""
from __future__ import annotations
import bootstrap  # Must precede any numerical imports (also in spawned workers).
from bootstrap import ENGINE, STAGE, output_path
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import platform
import signal
import sqlite3
import sys
import time
import zlib

SCHEMA = '''
CREATE TABLE IF NOT EXISTS run_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS pair_runs (
 pair_id TEXT PRIMARY KEY, state TEXT NOT NULL, row_count INTEGER NOT NULL DEFAULT 0,
 elapsed_s REAL NOT NULL DEFAULT 0, protocol_sha256 TEXT NOT NULL,
 code_sha256 TEXT NOT NULL, manifest_sha256 TEXT NOT NULL,
 sensor TEXT NOT NULL, scene TEXT NOT NULL, official_split TEXT NOT NULL,
 manifest_json TEXT NOT NULL, started_at TEXT, completed_at TEXT, failure_count INTEGER NOT NULL DEFAULT 0,
 input_a_sha256 TEXT, input_b_sha256 TEXT, diagnostics_json TEXT
);
CREATE TABLE IF NOT EXISTS observations (
 pair_id TEXT NOT NULL REFERENCES pair_runs(pair_id), template_size INTEGER NOT NULL,
 offset_y INTEGER NOT NULL, offset_x INTEGER NOT NULL, system TEXT NOT NULL, measure TEXT NOT NULL,
 valid INTEGER NOT NULL CHECK(valid IN (0,1)), success3 INTEGER NOT NULL CHECK(success3 IN (0,1)),
 error_px REAL, estimated_y REAL, estimated_x REAL, status TEXT NOT NULL, elapsed_s REAL NOT NULL,
 diagnostics_json TEXT,
 PRIMARY KEY(pair_id,template_size,offset_y,offset_x,system,measure),
 CHECK(success3 = 0 OR (valid = 1 AND error_px < 3)),
 CHECK(valid = 0 OR (error_px IS NOT NULL AND estimated_y IS NOT NULL AND estimated_x IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS pair_runs_state_split ON pair_runs(state,official_split);
'''
COLUMNS = ('pair_id','template_size','offset_y','offset_x','system','measure','valid','success3',
           'error_px','estimated_y','estimated_x','status','elapsed_s','diagnostics_json')
TERMINAL = ('complete', 'complete_with_failures')


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def stamp():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = output_path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def load_contract():
    path = STAGE / 'protocol_contract.json'
    protocol = json.loads(path.read_text(encoding='utf-8-sig'))
    # This implementation preserves the reviewed frozen experiment. Fail closed on semantic edits.
    expected = dict(image_geometry=[256,256], template_sizes=[48,128], search_extra=112,
                    offsets=[[0,0],[5,0],[0,5],[10,10],[-20,15],[40,-30]], candidate_step=2,
                    scalar_primary=['raw','full_pc','down_pc','mfpc'],
                    scalar_controls=['mfpc_scale_matched','no_detail','gated'],
                    scalar_measures=['MI','CCRE'], histogram_bins=32)
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError(f'Unsupported contract {key}: {protocol.get(key)!r}')
    if protocol['observation_primary_key'] != list(COLUMNS[:6]):
        raise ValueError('Contract observation primary key differs')
    if not set(protocol['observations_columns']).issubset(COLUMNS):
        raise ValueError('Contract requires unsupported observation columns')
    return protocol, sha_file(path)


def runtime_fingerprint():
    files = ['bootstrap.py','scalar_runner.py','runtime/imaging_core.py','runtime/matching_metrics.py']
    sources = {name: sha_file(ENGINE / name) for name in files}
    packages = {name: importlib.metadata.version(name) for name in (
        'numpy','scipy','numba','opencv-python','PyWavelets','tifffile','Pillow','phasepack')}
    # phasepack is a read-only installed dependency; capture its actual source, including FFT backend.
    spec = __import__('importlib.util', fromlist=['find_spec']).find_spec('phasepack')
    phase_dir = Path(spec.origin).parent
    sources.update({'dependency/phasepack/' + p.name: sha_file(p) for p in sorted(phase_dir.glob('*.py'))})
    backend = __import__('importlib.util', fromlist=['find_spec']).find_spec('pyfftw')
    if backend is not None:
        packages['pyFFTW'] = importlib.metadata.version('pyFFTW')
    info = dict(sources=sources, packages=packages, python=sys.version, platform=platform.platform(),
                fft_backend='pyfftw' if backend else 'scipy.fftpack')
    return info, hashlib.sha256(canonical(info).encode()).hexdigest()


def systems_for(protocol, group):
    return ((protocol['scalar_primary'] if group in ('all','primary') else []) +
            (protocol['scalar_controls'] if group in ('all','controls') else []))


def read_manifest(path, protocol):
    with Path(path).open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = set(protocol['manifest_fields']) - row.keys()
            if missing:
                raise ValueError(f'Manifest line {number}: missing {sorted(missing)}')
            if not isinstance(row['pair_id'], str) or not row['pair_id']:
                raise ValueError(f'Invalid pair_id at line {number}')
            if row['official_split'] not in ('test','val','train'):
                raise ValueError(f'Unknown official_split at line {number}')
            if 'source_available' in row and not isinstance(row['source_available'],bool):
                raise ValueError(f'Invalid source_available at line {number}')
            if row.get('source_available') is False and not row.get('missing_archive_members'):
                raise ValueError(f'Missing source requires missing_archive_members at line {number}')
            for side in ('optical','sar'):
                rel = PurePosixPath(str(row[side + '_relpath']).replace('\\','/'))
                if rel.is_absolute() or '..' in rel.parts or ':' in str(rel) or not rel.parts:
                    raise ValueError(f'Unsafe relative path on line {number}')
                missing = row.get('source_available') is False and bool(row.get('missing_archive_members'))
                if missing and row[side + '_bytes'] is None and row[side + '_crc32'] is None:
                    continue
                if not isinstance(row[side + '_bytes'], int) or row[side + '_bytes'] < 0:
                    raise ValueError(f'Invalid byte count on line {number}')
                parse_crc(row[side + '_crc32'])
            yield row


def parse_crc(value):
    if isinstance(value, bool):
        raise ValueError('CRC32 must be an unsigned integer or hexadecimal string')
    result = value if isinstance(value, int) else int(str(value), 16)
    if not 0 <= result <= 0xffffffff:
        raise ValueError(f'Invalid CRC32: {value!r}')
    return result


def checked_image(data_root, pair, side):
    from runtime.imaging_core import read_image
    root = Path(data_root).resolve()
    path = (root / pair[side + '_relpath']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Image path escapes data root')
    if path.stat().st_size != pair[side + '_bytes']:
        raise ValueError(f'{side} byte count differs from manifest')
    crc = 0
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            crc = zlib.crc32(block, crc)
            digest.update(block)
    if crc != parse_crc(pair[side + '_crc32']):
        raise ValueError(f'{side} CRC32 differs from manifest')
    image = read_image(path, 'gray')
    if image.shape != (256,256):
        raise ValueError(f'Released image must be 256x256, got {image.shape}')
    return image, digest.hexdigest()


def extract_result(score, rows, cols, truth, size):
    """Frozen scalar decoder; copied without importing the old side-effectful pilot."""
    import numpy as np
    from runtime.matching_metrics import summarize_map
    info = summarize_map(score, rows, cols, truth, (size,size))
    valid = not info['degenerate']
    near = np.abs(score-float(np.max(score))) <= max(1e-12, abs(float(np.max(score)))*1e-12)
    near_points = np.column_stack(np.where(near))
    outside = np.any(np.linalg.norm(np.column_stack((rows[near_points[:,0]],cols[near_points[:,1]]))
                                   - np.asarray(info['estimated_top_left']), axis=1) >= 3)
    return dict(error_px=info['err'] if valid else None, success3=bool(info['success3']), valid=valid,
                status='ok' if valid else 'flat_map',
                estimated_yx=info['estimated_top_left'] if valid else None,
                peak_ties=info['peak_tie_count'], near_peak_candidates=int(np.sum(near)),
                spatially_ambiguous_peak=bool(outside), success3_unambiguous=bool(info['success3'] and not outside),
                PSR=info['PSR'])


def observation(pair, size, offset, system, measure):
    return dict(pair_id=pair['pair_id'], template_size=size, offset_y=offset[0], offset_x=offset[1],
                system=system, measure=measure, valid=False, success3=False, error_px=None,
                estimated_y=None, estimated_x=None, status='not_run', elapsed_s=0., diagnostics_json=None)


def failure_result(pair, protocol, systems, status, elapsed=0.):
    rows = []
    for size in protocol['template_sizes']:
        for offset in protocol['offsets']:
            for system in systems:
                for measure in protocol['scalar_measures']:
                    row = observation(pair,size,offset,system,measure)
                    row.update(status=status, elapsed_s=elapsed)
                    rows.append(row)
    return dict(pair_id=pair['pair_id'], rows=rows, elapsed_s=elapsed, input_hashes=[None,None], diagnostics={})


def worker_init():
    # Parent alone handles Ctrl+C; complete at most the bounded in-flight pairs.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal,'SIGBREAK'):
        signal.signal(signal.SIGBREAK, signal.SIG_IGN)
    import cv2
    cv2.setNumThreads(1)
    from runtime.matching_metrics import NUMBA_AVAILABLE
    if not NUMBA_AVAILABLE:
        raise RuntimeError('Numba is required; refusing the slow fallback')


def evaluate_pair(pair, data_root, protocol, systems):
    import numpy as np
    from runtime.imaging_core import extract_feature
    from runtime.matching_metrics import similarity_maps, quantize_fixed
    started = time.perf_counter()
    if pair.get('source_available') is False:
        result = failure_result(pair,protocol,systems,'missing_source',time.perf_counter()-started)
        result['diagnostics'] = dict(missing_archive_members=pair.get('missing_archive_members',[]))
        return result
    try:
        a, ah = checked_image(data_root,pair,'optical')
        b, bh = checked_image(data_root,pair,'sar')
    except FileNotFoundError as exc:
        result = failure_result(pair,protocol,systems,'missing_source',time.perf_counter()-started)
        result['diagnostics'] = dict(error=str(exc))
        return result
    except Exception as exc:
        return failure_result(pair,protocol,systems,'input_exception: '+type(exc).__name__+': '+str(exc),
                              time.perf_counter()-started)
    rows = []
    feature_times = {}
    # One pair at a time per worker, one feature pair at a time; no persistent image/map caches.
    for system in systems:
        fstart = time.perf_counter()
        try:
            aa, bb = extract_feature(a,system), extract_feature(b,system)
        except Exception as exc:
            failed = failure_result(pair,protocol,[system],
                                    'feature_exception: '+type(exc).__name__+': '+str(exc))
            rows.extend(failed['rows'])
            feature_times[system] = time.perf_counter()-fstart
            continue
        feature_times[system] = time.perf_counter()-fstart
        for size in protocol['template_sizes']:
            search_size = size + protocol['search_extra']
            ss = (256-search_size)//2
            for offset in protocol['offsets']:
                tr = (256-size)//2 + offset[0]
                tc = (256-size)//2 + offset[1]
                truth = [56+offset[0],56+offset[1]]
                records = [observation(pair,size,offset,system,m) for m in protocol['scalar_measures']]
                mstart = time.perf_counter()
                try:
                    template = aa[tr:tr+size,tc:tc+size]
                    maps = similarity_maps(template, bb[ss:ss+search_size,ss:ss+search_size],
                                           bins=protocol['histogram_bins'], step=protocol['candidate_step'],
                                           template_range=(0,1), search_range=(0,1))
                    q = quantize_fixed(template,32,(0,1))
                    counts = np.bincount(q.ravel(), minlength=32)
                    probs = counts[counts>0]/q.size
                    for rec in records:
                        result = extract_result(maps[rec['measure']],maps['rows'],maps['cols'],truth,size)
                        estimate = result.pop('estimated_yx')
                        for key in ('valid','success3','error_px','status'):
                            rec[key] = result.pop(key)
                        if estimate is not None:
                            rec['estimated_y'], rec['estimated_x'] = estimate
                        result.update(template_occupied_bins=int(len(probs)),
                                      template_entropy_nats=float(-np.sum(probs*np.log(probs))))
                        rec['diagnostics_json'] = canonical(result)
                except Exception as exc:
                    # Reset both joint measures even if decoding failed after one result.
                    records = [observation(pair,size,offset,system,m) for m in protocol['scalar_measures']]
                    for rec in records:
                        rec['status'] = 'matching_exception: '+type(exc).__name__+': '+str(exc)
                elapsed = time.perf_counter()-mstart
                for rec in records:
                    rec['elapsed_s'] = elapsed  # Joint MI+CCRE work; do not sum these values.
                rows.extend(records)
        del aa, bb
    return dict(pair_id=pair['pair_id'], rows=rows, elapsed_s=time.perf_counter()-started,
                input_hashes=[ah,bh], diagnostics=dict(feature_seconds=feature_times))


@contextmanager
def single_writer(db_path):
    # The stable lock file is intentionally retained; deleting it creates a lock race on POSIX.
    path = output_path(str(db_path)+'.writer.lock')
    with path.open('a+b') as stream:
        stream.seek(0,2)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError('Another writer holds this database') from exc
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def initialize(conn, args, protocol, protocol_hash, code_hash, fingerprint, manifest_hash):
    systems = systems_for(protocol,args.group)
    per_pair = len(systems)*len(protocol['template_sizes'])*len(protocol['offsets'])*2
    identity = dict(schema_version=1,protocol_sha256=protocol_hash,code_sha256=code_hash,
                    manifest_sha256=manifest_hash,split=args.split,group=args.group,limit=args.limit,
                    data_root=str(args.data_root.resolve()),rows_per_pair=per_pair)
    conn.executescript(SCHEMA)
    old = conn.execute("SELECT value FROM run_metadata WHERE key='identity'").fetchone()
    if old:
        if json.loads(old[0]) != identity:
            raise ValueError('Resume refused: protocol/code/runtime/manifest/selection/data-root identity differs; use a new DB')
        expected_counts = json.loads(conn.execute("SELECT value FROM run_metadata WHERE key='counts'").fetchone()[0])
        # Verify the durable checkpoint, including failed observations, without reading all rows into memory.
        bad = conn.execute('''SELECT p.pair_id FROM pair_runs p LEFT JOIN
            (SELECT pair_id,COUNT(*) AS n FROM observations GROUP BY pair_id) o USING(pair_id)
            WHERE p.protocol_sha256!=? OR p.code_sha256!=? OR p.manifest_sha256!=?
            OR p.row_count!=COALESCE(o.n,0)
            OR (p.state IN ('complete','complete_with_failures') AND p.row_count!=?)
            OR (p.state NOT IN ('complete','complete_with_failures') AND p.row_count!=0) LIMIT 1''',
            (protocol_hash,code_hash,manifest_hash,per_pair)).fetchone()
        if bad or conn.execute('SELECT COUNT(*) FROM pair_runs').fetchone()[0] != expected_counts['selected_pairs']:
            raise ValueError(f'Corrupt checkpoint: {bad}')
        if conn.execute('PRAGMA foreign_key_check').fetchone():
            raise ValueError('Checkpoint foreign-key corruption')
        with conn:
            conn.execute("UPDATE pair_runs SET state='pending',started_at=NULL WHERE state='running'")
        return systems,per_pair,expected_counts
    if conn.execute('SELECT COUNT(*) FROM pair_runs').fetchone()[0] or conn.execute('SELECT COUNT(*) FROM observations').fetchone()[0]:
        raise ValueError('Unrecognized nonempty database')
    counts = dict(manifest_pairs=0,manifest_by_split=dict(test=0,val=0,train=0),selected_pairs=0,
                  selected_by_split=dict(test=0,val=0,train=0),engineering_smoke=args.limit is not None)
    # Use a SQLite TEMP table (temp_store=FILE, engine temp dir) to validate duplicates and order
    # test/val/train without materializing the official manifest in Python memory.
    with conn:
        conn.execute('CREATE TEMP TABLE manifest_plan(pair_id TEXT PRIMARY KEY, official_split TEXT, payload TEXT, ordinal INTEGER)')
        for index,pair in enumerate(read_manifest(args.manifest,protocol)):
            counts['manifest_pairs'] += 1
            counts['manifest_by_split'][pair['official_split']] += 1
            conn.execute('INSERT INTO manifest_plan VALUES(?,?,?,?)',
                         (pair['pair_id'],pair['official_split'],canonical(pair),index))
        sql = '''SELECT payload FROM manifest_plan WHERE (?='all' OR official_split=?)
                 ORDER BY CASE official_split WHEN 'test' THEN 0 WHEN 'val' THEN 1 ELSE 2 END,ordinal LIMIT ?'''
        for (payload,) in conn.execute(sql,(args.split,args.split,args.limit if args.limit is not None else -1)):
            pair = json.loads(payload)
            conn.execute('''INSERT INTO pair_runs(pair_id,state,protocol_sha256,code_sha256,manifest_sha256,
                         sensor,scene,official_split,manifest_json) VALUES(?,'pending',?,?,?,?,?,?,?)''',
                         (pair['pair_id'],protocol_hash,code_hash,manifest_hash,str(pair['sensor']),
                          str(pair['scene']),pair['official_split'],payload))
            counts['selected_pairs'] += 1
            counts['selected_by_split'][pair['official_split']] += 1
        if not counts['selected_pairs']:
            raise ValueError('Manifest selection is empty')
        if sha_file(args.manifest) != manifest_hash:
            raise ValueError('Manifest changed while planning')
        counts['planned_observations'] = counts['selected_pairs']*per_pair
        for key,value in dict(identity=identity,counts=counts,runtime=fingerprint,
                              created_at=stamp(),protocol_contract=protocol).items():
            conn.execute('INSERT INTO run_metadata VALUES(?,?)',(key,canonical(value)))
        conn.execute('DROP TABLE manifest_plan')
    return systems,per_pair,counts


def commit_pair(conn, result, protocol, systems):
    expected = {(size,offset[0],offset[1],system,measure)
                for size in protocol['template_sizes'] for offset in protocol['offsets']
                for system in systems for measure in protocol['scalar_measures']}
    keys = {(r['template_size'],r['offset_y'],r['offset_x'],r['system'],r['measure']) for r in result['rows']}
    if keys != expected or len(result['rows']) != len(expected) or any(r['pair_id'] != result['pair_id'] for r in result['rows']):
        raise ValueError('Worker returned an incomplete or duplicate pair')
    failures = sum(not r['valid'] for r in result['rows'])
    with conn:
        conn.executemany('INSERT INTO observations('+','.join(COLUMNS)+') VALUES('+','.join('?' for _ in COLUMNS)+')',
                         [tuple(r[k] for k in COLUMNS) for r in result['rows']])
        conn.execute('''UPDATE pair_runs SET state=?,row_count=?,elapsed_s=?,completed_at=?,failure_count=?,
                     input_a_sha256=?,input_b_sha256=?,diagnostics_json=? WHERE pair_id=?''',
                     ('complete_with_failures' if failures else 'complete',len(expected),result['elapsed_s'],stamp(),
                      failures,*result['input_hashes'],canonical(result['diagnostics']),result['pair_id']))


def read_counters(conn):
    counters = dict(complete_pairs=0,complete_observations=0,invalid_observations=0,
                    cumulative_worker_seconds=0.,complete_by_split={})
    for split,n,rows,failures,seconds in conn.execute("""SELECT official_split,COUNT(*),SUM(row_count),
                   SUM(failure_count),SUM(elapsed_s) FROM pair_runs
                   WHERE state IN ('complete','complete_with_failures') GROUP BY official_split"""):
        counters['complete_pairs'] += n
        counters['complete_observations'] += rows
        counters['invalid_observations'] += failures
        counters['cumulative_worker_seconds'] += seconds
        counters['complete_by_split'][split] = n
    return counters


def add_counter(counters, result, split):
    counters['complete_pairs'] += 1
    counters['complete_observations'] += len(result['rows'])
    counters['invalid_observations'] += sum(not row['valid'] for row in result['rows'])
    counters['cumulative_worker_seconds'] += result['elapsed_s']
    counters['complete_by_split'][split] = counters['complete_by_split'].get(split,0)+1


def progress(conn, path, counts, started, initial_complete, state, workers, counters):
    # Counters change only after commit_pair succeeds; pair_runs remains authoritative on resume.
    wall = time.perf_counter()-started
    newly_complete = counters['complete_pairs']-initial_complete
    seconds = wall/newly_complete if newly_complete else None
    result = dict(updated_at=stamp(),state=state,**counts,**counters,
                  valid_observations=counters['complete_observations']-counters['invalid_observations'],workers=workers,
                  session_wall_s=wall,session_completed_pairs=newly_complete,session_wall_seconds_per_pair=seconds,
                  estimated_remaining_seconds=(counts['selected_pairs']-counters['complete_pairs'])*seconds if seconds else None)
    atomic_json(path,result)
    return result


def run(args):
    protocol, protocol_hash = load_contract()
    args.manifest = (args.manifest or STAGE/protocol['manifest']).resolve()
    args.data_root = (args.data_root or STAGE/protocol['data_root']).resolve()
    args.out = output_path(args.out or ENGINE/'results/scalar_all.sqlite')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError('workers and limit must be positive')
    if args.limit is not None and 'smoke' not in args.out.relative_to(ENGINE).parts:
        raise ValueError('--limit is engineering-only: output must be in an engine/smoke/ directory')
    if not args.data_root.is_dir():
        raise ValueError(f'Data root not ready: {args.data_root}')
    manifest_hash = sha_file(args.manifest)
    fingerprint, code_hash = runtime_fingerprint()
    progress_path = output_path(str(args.out)+'.progress.json')
    with single_writer(args.out):
        conn = sqlite3.connect(args.out,timeout=30)
        conn.execute('PRAGMA foreign_keys=ON')
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('PRAGMA synchronous=FULL')
        conn.execute('PRAGMA temp_store=FILE')
        conn.execute('PRAGMA cache_size=-16384')
        conn.execute('PRAGMA journal_size_limit=16777216')
        pool = None
        active = {}
        started = time.perf_counter()
        interrupted = False
        previous_handler = None
        previous_break_handler = None
        try:
            systems,per_pair,counts = initialize(conn,args,protocol,protocol_hash,code_hash,fingerprint,manifest_hash)
            counters = read_counters(conn)
            initial_complete = counters['complete_pairs']
            print(canonical(dict(planned_pairs=counts['selected_pairs'],planned_observations=counts['planned_observations'],
                                 complete_pairs=initial_complete,systems=systems,engineering_smoke=counts['engineering_smoke'])),flush=True)
            progress(conn,progress_path,counts,started,initial_complete,'running',args.workers,counters)
            # Warm up the unchanged Numba kernel once in parent to avoid concurrent cold cache compilation.
            import numpy as np
            from runtime.matching_metrics import similarity_maps, NUMBA_AVAILABLE
            if not NUMBA_AVAILABLE:
                raise RuntimeError('Numba is required')
            similarity_maps(np.zeros((2,2)),np.zeros((4,4)),template_range=(0,1),search_range=(0,1))
            pool = ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),initializer=worker_init)
            def stop(signum, frame):
                nonlocal interrupted
                if interrupted:
                    raise KeyboardInterrupt
                interrupted = True
                print('Interrupt: stopping submission; committing bounded in-flight pairs. A second interrupt stops workers immediately.',flush=True)
            previous_handler = signal.signal(signal.SIGINT,stop)
            if hasattr(signal,'SIGBREAK'):
                previous_break_handler = signal.signal(signal.SIGBREAK,stop)
            split_order = [args.split] if args.split != 'all' else ['test','val','train']
            split_position = 0
            def submit_next():
                nonlocal split_position
                while split_position < len(split_order):
                    row = conn.execute("SELECT pair_id,manifest_json FROM pair_runs WHERE state='pending' AND official_split=? ORDER BY rowid LIMIT 1",(split_order[split_position],)).fetchone()
                    if row is not None:
                        break
                    if active:
                        return False  # Split barrier: finish every test pair before submitting val.
                    split_position += 1
                else:
                    return False
                if row is None:
                    return False
                with conn:
                    conn.execute("UPDATE pair_runs SET state='running',started_at=? WHERE pair_id=?",(stamp(),row[0]))
                pair = json.loads(row[1])
                active[pool.submit(evaluate_pair,pair,str(args.data_root),protocol,systems)] = pair
                return True
            for _ in range(args.workers):
                if not submit_next():
                    break
            last_progress = 0.
            while active:
                done,_ = wait(active,timeout=2,return_when=FIRST_COMPLETED)
                for future in done:
                    pair = active.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        result = failure_result(pair,protocol,systems,'worker_exception: '+type(exc).__name__+': '+str(exc))
                    commit_pair(conn,result,protocol,systems)
                    add_counter(counters,result,pair['official_split'])
                    print(f"committed {pair['pair_id']} rows={len(result['rows'])} seconds={result['elapsed_s']:.3f}",flush=True)
                while not interrupted and len(active) < args.workers:
                    if not submit_next():
                        break
                if done or time.perf_counter()-last_progress >= 5:
                    progress(conn,progress_path,counts,started,initial_complete,'stopping' if interrupted else 'running',args.workers,counters)
                    last_progress = time.perf_counter()
            final_state = 'interrupted' if interrupted else 'complete'
            report = progress(conn,progress_path,counts,started,initial_complete,final_state,args.workers,counters)
            print(canonical(report),flush=True)
            conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            return 130 if interrupted else 0
        except BaseException:
            if pool:
                # Python 3.10 lacks terminate_workers(); only kill children created by this executor.
                for process in list(getattr(pool,'_processes',{}).values()):
                    if process.is_alive():
                        process.terminate()
            if 'counts' in locals():
                progress(conn,progress_path,counts,started,initial_complete,'interrupted' if interrupted else 'failed',args.workers,counters)
            raise
        finally:
            if previous_break_handler is not None:
                signal.signal(signal.SIGBREAK,previous_break_handler)
            if previous_handler is not None:
                signal.signal(signal.SIGINT,previous_handler)
            if pool:
                pool.shutdown(wait=True,cancel_futures=True)
            conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,help='Default: stage metadata/pairs.jsonl')
    parser.add_argument('--data-root',type=Path,help='Default: stage data/')
    parser.add_argument('--out',type=Path,help='SQLite under engine; default engine/results/scalar_all.sqlite')
    parser.add_argument('--workers',type=int,default=min(4,os.cpu_count() or 1))
    parser.add_argument('--split',choices=['all','test','val','train'],default='all')
    parser.add_argument('--group',choices=['primary','controls','all'],default='all')
    parser.add_argument('--limit',type=int,help='Engineering smoke only; requires output inside engine/smoke/')
    args = parser.parse_args()
    try:
        return run(args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(type(exc).__name__+': '+str(exc),file=sys.stderr,flush=True)
        return 1


if __name__ == '__main__':
    multiprocessing.freeze_support()
    raise SystemExit(main())
