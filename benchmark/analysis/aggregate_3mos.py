#!/usr/bin/env python3
"""Disk-backed, coverage-first 3MOS aggregation. Python >=3.10; NumPy for bootstrap."""
from __future__ import annotations
import argparse
import collections
import contextlib
import csv
import datetime as dt
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DEFAULT_CONTRACT = HERE.parent / 'protocol_contract.json'
DEFAULT_INVENTORY = {'test': 22625, 'val': 22617, 'train': 67832}
BASELINE_MEASURES = {'HOPC_Py': 'NCC', 'OfficialHOPC_MEX_ABI': 'NCC',
    'RIFT': 'translation_consensus', 'XFeat': 'translation_consensus', 'MINIMA_LoFTR': 'translation_consensus'}
TERMINAL = {'complete', 'complete_with_failures', 'missing_source', 'failed_input', 'worker_failure'}
NONTERMINAL = {'pending', 'running'}
QUANTILES = (0., .25, .5, .75, .9, .95, .99, 1.)
OBS_COLUMNS = ('pair_id', 'template_size', 'offset_y', 'offset_x', 'system', 'measure', 'valid',
               'success3', 'error_px', 'estimated_y', 'estimated_x', 'status', 'elapsed_s')
RUN_COLUMNS = ('pair_id', 'state', 'row_count', 'elapsed_s', 'protocol_sha256')


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''): h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def utcnow(): return dt.datetime.now(dt.timezone.utc).isoformat()
def div(a, b): return a / b if b else None
def finite(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def chunks(cursor, size):
    while True:
        batch = cursor.fetchmany(size)
        if not batch: return
        yield batch


def connect_work(path, tmp):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA cache_size=-16384')
    db.execute('PRAGMA mmap_size=0')
    db.execute('PRAGMA temp_store=FILE')
    db.execute("PRAGMA temp_store_directory='" + str(tmp).replace("'", "''") + "'")
    db.execute('PRAGMA journal_mode=DELETE')
    db.execute('PRAGMA synchronous=NORMAL')
    return db


SCHEMA = '''
CREATE TABLE pairs(pair_id TEXT PRIMARY KEY, sensor TEXT NOT NULL, scene TEXT NOT NULL,
 official_split TEXT NOT NULL, available INTEGER NOT NULL, missing TEXT NOT NULL,
 optical TEXT NOT NULL, sar TEXT NOT NULL);
CREATE UNIQUE INDEX optical_unique ON pairs(optical);
CREATE UNIQUE INDEX sar_unique ON pairs(sar);
CREATE INDEX pair_strata ON pairs(official_split,sensor,scene);
CREATE TABLE configs(cid INTEGER PRIMARY KEY, template_size INTEGER, system TEXT, measure TEXT,
 family TEXT, UNIQUE(template_size,system,measure));
CREATE TABLE offsets(oid INTEGER PRIMARY KEY, dy INTEGER, dx INTEGER, UNIQUE(dy,dx));
CREATE TABLE runs(sid INTEGER, pair_id TEXT, state TEXT, row_count INTEGER, protocol TEXT, trusted INTEGER, issue TEXT);
CREATE INDEX runs_pair ON runs(sid,pair_id);
CREATE TABLE obs(sid INTEGER,pair_id TEXT,cid INTEGER,oid INTEGER,valid INTEGER,
 success INTEGER,error REAL,status TEXT,row_ok INTEGER);
CREATE TABLE issues(severity TEXT,code TEXT,sid INTEGER,pair_id TEXT,key_json TEXT,detail TEXT);
CREATE TABLE sources(sid INTEGER PRIMARY KEY,path TEXT,provenance_json TEXT);
'''


class Audit:
    def __init__(self, db, contract, contract_sha, manifest_sha, batch_size=2048):
        self.db, self.contract = db, contract
        self.contract_sha, self.manifest_sha, self.batch_size = contract_sha, manifest_sha, batch_size
        self.sources = []
        db.executescript(SCHEMA)
        scalar = contract['scalar_primary'] + contract['scalar_controls']
        self.configs = []
        for size in contract['template_sizes']:
            for system in scalar + contract['baseline_systems']:
                measures = contract['scalar_measures'] if system in scalar else [BASELINE_MEASURES[system]]
                for measure in measures:
                    cid = len(self.configs) + 1
                    family = 'scalar_primary' if system in contract['scalar_primary'] else ('scalar_control' if system in scalar else 'baseline')
                    rec = dict(cid=cid, template_size=size, system=system, measure=measure, family=family)
                    self.configs.append(rec)
                    db.execute('INSERT INTO configs VALUES(?,?,?,?,?)', tuple(rec.values()))
        self.config_map = {(c['template_size'], c['system'], c['measure']): c['cid'] for c in self.configs}
        self.offset_map = {tuple(v): i for i, v in enumerate(contract['offsets'])}
        if len(self.offset_map) != 6: raise ValueError('Exactly six unique contract offsets required')
        db.executemany('INSERT INTO offsets VALUES(?,?,?)', [(i,*off) for off,i in self.offset_map.items()])
        db.commit()

    def issue(self, code, detail, sid=None, pair_id=None, key=None, severity='error'):
        # Malformed endpoints may include NaN/Infinity: diagnostic text is not a numeric result.
        self.db.execute('INSERT INTO issues VALUES(?,?,?,?,?,?)', (severity, code, sid, pair_id,
            json.dumps(key, ensure_ascii=False) if key is not None else None, str(detail)))

    def manifest(self, path, expected_inventory):
        n = 0
        with Path(path).open('r', encoding='utf-8-sig') as f:
            for line_no,line in enumerate(f,1):
                if not line.strip(): continue
                p = json.loads(line)
                absent = set(self.contract['manifest_fields']) - p.keys()
                if absent: raise ValueError(f'Manifest line {line_no}: missing {sorted(absent)}')
                for key in ('pair_id','sensor','scene','official_split','optical_relpath','sar_relpath'):
                    if not isinstance(p[key],str) or not p[key].strip(): raise ValueError(f'Line {line_no}: invalid {key}')
                if p['official_split'] not in DEFAULT_INVENTORY: raise ValueError(f'Unknown split line {line_no}')
                if 'source_available' in p and type(p['source_available']) is not bool: raise ValueError(f'Invalid availability line {line_no}')
                available, missing = p.get('source_available',True), p.get('missing_archive_members',[])
                if not isinstance(missing,list) or any(not isinstance(x,str) for x in missing): raise ValueError(f'Invalid missing members line {line_no}')
                if bool(missing) == available: raise ValueError(f'Contradictory availability line {line_no}')
                if not set(missing).issubset({p['optical_relpath'],p['sar_relpath']}): raise ValueError(f'Missing members must identify missing sides line {line_no}')
                for side in ('optical','sar'):
                    is_missing = p[side+'_relpath'] in missing
                    for suffix in ('_bytes','_crc32'):
                        value=p[side+suffix]
                        if is_missing and value is not None: raise ValueError(f'Missing side must have null bytes/crc line {line_no}')
                        if not is_missing and value is None: raise ValueError(f'Available side needs bytes/crc line {line_no}')
                try:
                    self.db.execute('INSERT INTO pairs VALUES(?,?,?,?,?,?,?,?)',
                        (p['pair_id'],p['sensor'],p['scene'],p['official_split'],int(available),
                         json.dumps(missing,ensure_ascii=False),p['optical_relpath'],p['sar_relpath']))
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f'Duplicate pair/image or split collision at line {line_no}: {exc}') from exc
                n+=1
                if n % self.batch_size == 0: self.db.commit()
        self.db.commit()
        if not n: raise ValueError('Manifest is empty')
        if sha_file(path)!=self.manifest_sha: raise ValueError('Manifest changed during ingestion')
        inventory=dict(self.db.execute('SELECT official_split,COUNT(*) FROM pairs GROUP BY official_split'))
        if inventory!=expected_inventory: self.issue('inventory_mismatch', {'expected':expected_inventory,'actual':inventory})
        return dict(scheduled_pairs=n,split_counts=inventory,
            available_complete_pairs=self.db.execute('SELECT COUNT(*) FROM pairs WHERE available=1').fetchone()[0],
            source_missing_pairs=self.db.execute('SELECT COUNT(*) FROM pairs WHERE available=0').fetchone()[0],
            expected_split_counts=expected_inventory,
            sensor_counts=dict(self.db.execute('SELECT sensor,COUNT(*) FROM pairs GROUP BY sensor')),
            scene_category_counts=dict(self.db.execute('SELECT scene,COUNT(*) FROM pairs GROUP BY scene')))

    def ingest(self, snapshot, original, provenance):
        sid=len(self.sources)+1
        self.sources.append(dict(sid=sid,path=str(original),**provenance))
        src=sqlite3.connect(Path(snapshot).resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
        src.row_factory=sqlite3.Row
        try:
            for table,required in (('observations',OBS_COLUMNS),('pair_runs',RUN_COLUMNS)):
                actual={r['name'] for r in src.execute(f'PRAGMA table_info({table})')}
                if not set(required).issubset(actual): raise ValueError(f'{original}: {table} missing {sorted(set(required)-actual)}')
            check=src.execute('PRAGMA quick_check').fetchone()[0]
            if check!='ok': raise ValueError(f'{original}: quick_check failed: {check}')
            meta={}
            if src.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='run_metadata'").fetchone():
                for row in src.execute('SELECT key,value FROM run_metadata'):
                    if row['key'] in ('identity','config_json','counts','protocol_contract'):
                        try: meta[row['key']]=json.loads(row['value'])
                        except (ValueError,TypeError): self.issue('invalid_run_metadata',row['key'],sid)
            identity=meta.get('identity',meta.get('config_json',{}))
            trusted_source=True
            for key,expected in (('protocol_sha256',self.contract_sha),('manifest_sha256',self.manifest_sha)):
                if key in identity and identity[key]!=expected:
                    self.issue('source_'+key+'_mismatch',identity[key],sid); trusted_source=False
            engineering=bool(identity.get('smoke') or identity.get('limit') is not None or meta.get('counts',{}).get('engineering_smoke'))
            if engineering:
                self.issue('engineering_smoke_source','Smoke/limited sources cannot supply final evidence',sid); trusted_source=False
            declared_configs=None
            if 'group' in identity:
                group=identity['group']
                systems=(self.contract['scalar_primary'] if group=='primary' else self.contract['scalar_controls'] if group=='controls' else
                    self.contract['scalar_primary']+self.contract['scalar_controls'] if group=='all' else [])
                declared_configs={c['cid'] for c in self.configs if c['system'] in systems}
            elif 'systems' in identity:
                declared_configs={c['cid'] for c in self.configs if c['system'] in identity['systems']}
            self.sources[-1].update(runner_metadata=meta,trusted_source=trusted_source,
                declared_config_ids=sorted(declared_configs) if declared_configs is not None else None)
            self.db.execute('INSERT INTO sources VALUES(?,?,?)',(sid,str(original),json.dumps(self.sources[-1],ensure_ascii=False)))
            query='SELECT '+','.join(RUN_COLUMNS)+' FROM pair_runs'
            for batch in chunks(src.execute(query),self.batch_size):
                out=[]
                for r in batch:
                    ok=trusted_source; reasons=[]
                    if r['protocol_sha256']!=self.contract_sha: reasons.append('protocol_hash_mismatch')
                    if r['state'] not in TERMINAL|NONTERMINAL: reasons.append('unknown_pair_state')
                    if type(r['row_count']) is not int or r['row_count']<0: reasons.append('invalid_pair_row_count')
                    if not finite(r['elapsed_s']) or r['elapsed_s']<0: reasons.append('invalid_pair_elapsed')
                    for reason in reasons: self.issue(reason,dict(r),sid,r['pair_id']); ok=False
                    out.append((sid,r['pair_id'],r['state'],r['row_count'],r['protocol_sha256'],int(ok),','.join(reasons)))
                self.db.executemany('INSERT INTO runs VALUES(?,?,?,?,?,?,?)',out); self.db.commit()
            @functools.lru_cache(maxsize=4096)
            def pair_info(pid):
                row=self.db.execute('SELECT available FROM pairs WHERE pair_id=?',(pid,)).fetchone()
                return None if row is None else row[0]
            for batch in chunks(src.execute('SELECT '+','.join(OBS_COLUMNS)+' FROM observations'),self.batch_size):
                out=[]
                for r in batch:
                    pid=r['pair_id']; key=[r[k] for k in OBS_COLUMNS[:6]]
                    numeric=all(type(r[k]) is int for k in ('template_size','offset_y','offset_x'))
                    cid=self.config_map.get((r['template_size'],r['system'],r['measure'])) if numeric else None
                    oid=self.offset_map.get((r['offset_y'],r['offset_x'])) if numeric else None
                    if pair_info(pid) is None or cid is None or oid is None:
                        self.issue('unexpected_observation_key','Unknown pair/config/offset',sid,pid,key)
                        out.append((sid,pid,cid,oid,0,0,None,str(r['status']),0)); continue
                    reasons=[]
                    if pair_info(pid)==0 and r['status']!='missing_source': reasons.append('source_absence_status_mismatch')
                    if declared_configs is not None and cid not in declared_configs: reasons.append('outside_declared_systems')
                    valid=r['valid']==1
                    if r['valid'] not in (0,1) or r['success3'] not in (0,1): reasons.append('non_boolean_flags')
                    if not isinstance(r['status'],str) or not r['status']: reasons.append('invalid_status')
                    if not finite(r['elapsed_s']) or r['elapsed_s']<0: reasons.append('invalid_elapsed')
                    if valid:
                        if r['status']!='ok': reasons.append('failure_status_marked_valid')
                        if not all(finite(r[k]) for k in ('error_px','estimated_y','estimated_x')) or r['error_px']<0:
                            reasons.append('invalid_localization_endpoint')
                        else:
                            error=math.hypot(r['estimated_y']-(56+r['offset_y']),r['estimated_x']-(56+r['offset_x']))
                            if not math.isclose(error,r['error_px'],rel_tol=1e-8,abs_tol=1e-8): reasons.append('error_geometry_mismatch')
                            if not math.isfinite(r['error_px']*r['error_px']): reasons.append('error_square_overflow')
                        if pair_info(pid)==0: reasons.append('success_on_unavailable_source')
                    elif r['status']=='ok': reasons.append('ok_status_marked_invalid')
                    if not valid and any(r[k] is not None for k in ('error_px','estimated_y','estimated_x')): reasons.append('invalid_row_has_localization')
                    success=int(valid and not reasons and r['error_px']<3)
                    if r['success3']!=success: reasons.append('success3_mismatch')
                    if r['status'] in ('not_run','pending','running'): reasons.append('provisional_observation')
                    for reason in reasons: self.issue(reason,dict(r),sid,pid,key)
                    out.append((sid,pid,cid,oid,int(valid and not reasons),success,
                        r['error_px'] if valid and not reasons else None,str(r['status']),int(not reasons)))
                self.db.executemany('INSERT INTO obs VALUES(?,?,?,?,?,?,?,?,?)',out); self.db.commit()
            if declared_configs is not None:
                self.db.execute('''INSERT INTO issues SELECT 'error','declared_pair_schedule_count',sid,pair_id,NULL,
                    'Terminal row_count differs from declared systems/configurations' FROM runs
                    WHERE sid=? AND state NOT IN ('pending','running') AND row_count!=?''',(sid,len(declared_configs)*6))
        finally: src.close()
        self.db.commit()

    def finalize(self):
        self.db.executescript('''
CREATE INDEX obs_source_pair ON obs(sid,pair_id);
CREATE INDEX obs_key ON obs(pair_id,cid,oid);
CREATE TABLE run_check AS SELECT r.sid,r.pair_id,MIN(r.state) AS state,
 COUNT(*) AS copies,MIN(r.trusted) AS trusted,MIN(r.row_count) AS declared,
 (SELECT COUNT(*) FROM obs o WHERE o.sid=r.sid AND o.pair_id=r.pair_id) AS actual
 FROM runs r GROUP BY r.sid,r.pair_id;
CREATE UNIQUE INDEX rc_key ON run_check(sid,pair_id);
INSERT INTO issues SELECT 'error','duplicate_pair_runs',sid,pair_id,NULL,CAST(copies AS TEXT) FROM run_check WHERE copies>1;
INSERT INTO issues SELECT 'error','pair_run_row_count_mismatch',sid,pair_id,NULL,
 'declared='||declared||', actual='||actual FROM run_check WHERE declared!=actual;
INSERT INTO issues SELECT 'error','unknown_pair_run',r.sid,r.pair_id,NULL,r.state
 FROM run_check r LEFT JOIN pairs p USING(pair_id) WHERE p.pair_id IS NULL;
INSERT INTO issues SELECT 'error','observations_without_pair_run',o.sid,o.pair_id,NULL,CAST(COUNT(*) AS TEXT)
 FROM obs o LEFT JOIN run_check r ON o.sid=r.sid AND o.pair_id=r.pair_id
 WHERE r.pair_id IS NULL GROUP BY o.sid,o.pair_id;
INSERT INTO issues SELECT 'error','failed_pair_has_valid_rows',r.sid,r.pair_id,NULL,r.state
 FROM run_check r JOIN obs o ON o.sid=r.sid AND o.pair_id=r.pair_id
 WHERE r.state IN ('missing_source','failed_input','worker_failure') AND o.valid=1 GROUP BY r.sid,r.pair_id;
CREATE TABLE unique_obs AS SELECT pair_id,cid,oid,MIN(sid) AS sid,COUNT(*) AS copies,
 MIN(valid) AS valid,MIN(success) AS success,MIN(error) AS error,MIN(status) AS status,MIN(row_ok) AS row_ok
 FROM obs WHERE cid IS NOT NULL AND oid IS NOT NULL GROUP BY pair_id,cid,oid;
CREATE UNIQUE INDEX uo_key ON unique_obs(pair_id,cid,oid);
INSERT INTO issues SELECT 'error','duplicate_observation_key',sid,pair_id,
 json_array(cid,oid),CAST(copies AS TEXT) FROM unique_obs WHERE copies>1;
CREATE TABLE completed AS SELECT u.pair_id,u.cid,u.oid,u.valid,u.success,u.error,u.status,
 p.official_split,p.sensor,p.scene FROM unique_obs u
 JOIN pairs p USING(pair_id) JOIN run_check r ON u.sid=r.sid AND u.pair_id=r.pair_id
 WHERE u.copies=1 AND u.row_ok=1 AND r.copies=1 AND r.trusted=1 AND r.declared=r.actual
 AND r.state IN ('complete','complete_with_failures','missing_source','failed_input','worker_failure')
 AND NOT (r.state IN ('missing_source','failed_input','worker_failure') AND u.valid=1);
CREATE UNIQUE INDEX completed_key ON completed(pair_id,cid,oid);
CREATE INDEX completed_group ON completed(cid,official_split,sensor,scene,error);
CREATE TABLE pc AS SELECT c.pair_id,c.cid,c.official_split,c.sensor,c.scene,
 COUNT(*) AS completed,SUM(c.valid) AS valid,SUM(c.success) AS successes,
 SUM(CASE WHEN c.valid=1 AND c.error<5 THEN 1 ELSE 0 END) AS success5,
 SUM(CASE WHEN c.valid=1 AND c.error<10 THEN 1 ELSE 0 END) AS success10,
 SUM(COALESCE(c.error,0)) AS error_sum,SUM(COALESCE(c.error*c.error,0)) AS error_sq,
 0 AS source_missing,COUNT(*) AS resolved FROM completed c GROUP BY c.pair_id,c.cid;
CREATE UNIQUE INDEX pc_key ON pc(pair_id,cid);
INSERT INTO pc SELECT p.pair_id,c.cid,p.official_split,p.sensor,p.scene,
 0,0,0,0,0,0.,0.,6,6 FROM pairs p CROSS JOIN configs c WHERE p.available=0
 ON CONFLICT(pair_id,cid) DO UPDATE SET source_missing=6-pc.completed,resolved=6;
CREATE INDEX pc_groups ON pc(cid,official_split,sensor,scene);
CREATE TABLE pair_effects(comparison_id TEXT,pair_id TEXT,official_split TEXT,sensor TEXT,scene TEXT,
 delta_success_count INTEGER,delta_invalid_count INTEGER,error_delta REAL,source_missing INTEGER);
CREATE INDEX effect_groups ON pair_effects(comparison_id,official_split,sensor,scene);
''')
        self.db.commit()


@contextlib.contextmanager
def snapshot_source(source, folder, timeout=120., immutable=False):
    """Online backup includes committed WAL. Immutable is only for explicitly sealed DBs."""
    source=Path(source).resolve(strict=True); target=folder/'snapshot.sqlite'
    start=time.monotonic(); stamp=utcnow()
    uri=source.as_uri()+('?mode=ro&immutable=1' if immutable else '?mode=ro')
    if immutable and Path(str(source)+'-wal').exists() and Path(str(source)+'-wal').stat().st_size:
        raise ValueError('--immutable-source requires a sealed standalone DB without nonempty WAL')
    src=sqlite3.connect(uri,uri=True,timeout=min(timeout,10)); dst=sqlite3.connect(target)
    try:
        src.execute('PRAGMA query_only=ON'); src.execute('PRAGMA trusted_schema=OFF')
        src.execute('BEGIN')
        src.execute('SELECT rootpage FROM sqlite_master LIMIT 1').fetchone()
        def progress(status,remaining,total):
            if time.monotonic()-start>timeout: raise TimeoutError(f'Snapshot timed out: {source}')
        src.backup(dst,pages=256,progress=progress,sleep=.025)
        dst.close(); src.rollback(); src.close()
        yield target,dict(snapshot_started_utc=stamp,snapshot_sha256=sha_file(target),
            source_open_mode='immutable_sealed' if immutable else 'read_only_online_backup',
            snapshot_seconds=time.monotonic()-start,cross_database_atomic_snapshot=False)
    finally:
        dst.close(); src.close()


def write_csv(path,fields,rows):
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); writer.writeheader()
        for row in rows: writer.writerow(dict(row))


def quantiles_from_sorted(values,n,probabilities=QUANTILES):
    """Exact type-7 linear quantiles; retain <=2*len(probabilities) values."""
    if not n: return {f'q{int(p*100):02d}':None for p in probabilities}
    positions=[(p*(n-1),math.floor(p*(n-1)),math.ceil(p*(n-1))) for p in probabilities]
    need={j for _,lo,hi in positions for j in (lo,hi)}; selected={}
    for i,value in enumerate(values):
        if i in need: selected[i]=value
        if len(selected)==len(need): break
    return {f'q{int(p*100):02d}':selected[lo]+(x-lo)*(selected[hi]-selected[lo])
        for p,(x,lo,hi) in zip(probabilities,positions)}


def metric_record(planned_pairs,stats):
    completed,valid,successes,s5,s10,esum,esq,missing,resolved,fullpairs,balanced_sum=stats
    planned=planned_pairs*6; pending=planned-resolved
    return dict(scheduled_pairs=planned_pairs,planned_rows=planned,completed_rows=completed,
        valid_localization_rows=valid,invalid_or_failed_completed_rows=completed-valid,
        unsuccessful_completed_rows=completed-successes,known_source_missing_without_observation_rows=missing,
        pending_rows=pending,resolved_rows=resolved,six_offset_resolved_pairs=fullpairs,
        successes_lt3=successes,successes_lt5=s5,successes_lt10=s10,
        completed_success_rate_lt3=div(successes,completed),completed_success_rate_lt5=div(s5,completed),
        completed_success_rate_lt10=div(s10,completed),planned_success_lower_bound_lt3=div(successes,planned),
        planned_success_upper_bound_lt3=div(successes+pending,planned),
        finite_benchmark_success_rate_lt3=div(successes,planned) if pending==0 else None,
        finite_benchmark_success_rate_lt5=div(s5,planned) if pending==0 else None,
        finite_benchmark_success_rate_lt10=div(s10,planned) if pending==0 else None,
        finite_benchmark_unsuccessful_rate_lt3=div(completed-successes+missing,planned) if pending==0 else None,
        completed_invalid_failure_rate=div(completed-valid,completed),
        planned_known_unsuccessful_lower_bound=div(completed-successes+missing,planned),
        localization_valid_mean_px=div(esum,valid),localization_valid_rmse_px=math.sqrt(esq/valid) if valid else None,
        pair_balanced_success_lt3=div(balanced_sum,fullpairs),pair_balanced_denominator=fullpairs,
        coverage_resolved=pending==0,estimate_scope='complete_finite_benchmark_descriptive' if pending==0 else 'partial_coverage_only')


STAT_SQL='''COALESCE(SUM(completed),0),COALESCE(SUM(valid),0),COALESCE(SUM(successes),0),
 COALESCE(SUM(success5),0),COALESCE(SUM(success10),0),COALESCE(SUM(error_sum),0.),COALESCE(SUM(error_sq),0.),
 COALESCE(SUM(source_missing),0),COALESCE(SUM(resolved),0),COALESCE(SUM(resolved=6),0),
 COALESCE(SUM(CASE WHEN resolved=6 THEN successes/6.0 ELSE 0 END),0.)'''


def summary_rows(audit,dimension):
    db=audit.db
    cols=['official_split']+([dimension] if dimension in ('sensor','scene') else [])
    groups=db.execute('SELECT '+','.join(cols)+',COUNT(*) AS n FROM pairs GROUP BY '+','.join(cols))
    for g in groups:
        if audit.selected_split!='all' and g['official_split']!=audit.selected_split: continue
        labels={c:g[c] for c in cols}; where=' AND '.join(c+'=?' for c in cols)
        for c in audit.configs:
            params=[c['cid']]+list(labels.values())
            stats=db.execute('SELECT '+STAT_SQL+' FROM pc WHERE cid=? AND '+where,params).fetchone()
            rec=dict(dimension=dimension,**labels,**c,**metric_record(g['n'],stats))
            rec['primary_split']=labels['official_split']=='test'
            vals=(r[0] for r in db.execute('SELECT error FROM completed WHERE cid=? AND '+where+' AND valid=1 ORDER BY error',params))
            rec.update({'localization_valid_'+k:v for k,v in quantiles_from_sorted(vals,rec['valid_localization_rows']).items()})
            yield rec


def comparison_family(audit):
    result=[]; lookup=audit.config_map
    for size in audit.contract['template_sizes']:
        for measure in audit.contract['scalar_measures']:
            a=lookup[(size,'mfpc',measure)]
            for system in ['raw','full_pc','down_pc']+audit.contract['scalar_controls']+audit.contract['baseline_systems']:
                bm=BASELINE_MEASURES[system] if system in BASELINE_MEASURES else measure
                b=lookup[(size,system,bm)]
                family='primary_scalar' if system in ('raw','full_pc','down_pc') else ('scalar_control' if system in audit.contract['scalar_controls'] else 'baseline')
                result.append(dict(comparison_id=f'T{size}:mfpc/{measure}-minus-{system}/{bm}',family=family,
                    template_size=size,a_system='mfpc',a_measure=measure,b_system=system,b_measure=bm,a_cid=a,b_cid=b))
    return result


def populate_effects(audit,family):
    for comp in family:
        audit.db.execute('''INSERT INTO pair_effects SELECT ?,a.pair_id,a.official_split,a.sensor,a.scene,
          a.successes-b.successes,(6-a.valid)-(6-b.valid),
          CASE WHEN a.valid=6 AND b.valid=6 THEN (a.error_sum-b.error_sum)/6.0 ELSE NULL END,
          CASE WHEN a.source_missing+b.source_missing>0 THEN 1 ELSE 0 END
          FROM pc a JOIN pc b ON a.pair_id=b.pair_id
          WHERE a.cid=? AND b.cid=? AND a.resolved=6 AND b.resolved=6''',
          (comp['comparison_id'],comp['a_cid'],comp['b_cid']))
    audit.db.commit()


def bootstrap_histograms(histograms,reps,seed):
    """Multinomial sampling of the 13-point histogram exactly equals within-stratum
    pair-ID bootstrap. Six offsets never become six independent resampling units.
    Memory O(reps*(13+sensor/category levels)), independent of patch count.
    """
    if not reps or not histograms: return None
    try: import numpy as np
    except ImportError as exc: raise RuntimeError('Bootstrap requires NumPy; or explicitly set --bootstrap-reps 0') from exc
    rng=np.random.default_rng(seed); support=np.arange(-6,7,dtype=float)/6.
    total_draw=np.zeros(reps); ns=collections.Counter(); nc=collections.Counter(); ds={}; dc={}; total=0
    for (sensor,scene),counts in sorted(histograms.items()):
        counts=np.asarray(counts,dtype=np.int64); n=int(counts.sum())
        if not n: continue
        draws=rng.multinomial(n,counts/n,size=reps) @ support
        total_draw+=draws; total+=n; ns[sensor]+=n; nc[scene]+=n
        ds.setdefault(sensor,np.zeros(reps))[:]+=draws
        dc.setdefault(scene,np.zeros(reps))[:]+=draws
    def interval(draws): return [float(x) for x in np.quantile(draws,[.025,.975],method='linear')]
    return dict(micro=interval(total_draw/total),
        sensor_macro=interval(sum(ds[s]/ns[s] for s in ns)/len(ns)),
        category_macro=interval(sum(dc[c]/nc[c] for c in nc)/len(nc)),
        sensor={s:interval(ds[s]/ns[s]) for s in ns},
        leave_one_sensor_out={s:interval((total_draw-ds[s])/(total-ns[s])) for s in ns if total>ns[s]})


def effect_rows(audit,family,bootstrap_reps,seed):
    db=audit.db
    for comp in family:
        for split in ('test','val','train'):
            nplan=db.execute('SELECT COUNT(*) FROM pairs WHERE official_split=?',(split,)).fetchone()[0]
            if not nplan or (audit.selected_split!='all' and split!=audit.selected_split): continue
            histograms={}
            for sensor,scene,delta,n in db.execute('''SELECT sensor,scene,delta_success_count,COUNT(*) FROM pair_effects
              WHERE comparison_id=? AND official_split=? GROUP BY sensor,scene,delta_success_count''',(comp['comparison_id'],split)):
                histograms.setdefault((sensor,scene),[0]*13)[delta+6]=n
            derived_seed=int.from_bytes(hashlib.sha256(f'{seed}|{comp["comparison_id"]}|{split}'.encode()).digest()[:8],'little')
            intervals=bootstrap_histograms(histograms,bootstrap_reps,derived_seed)
            base=dict(**comp,official_split=split,primary_split=split=='test',
                primary_endpoint='six_offset_pair_mean_success_lt3_A_minus_B',
                uncertainty_scope='released_patch_conditional_sensor_x_category_stratified_pair_bootstrap',
                bootstrap_reps=bootstrap_reps,bootstrap_seed=seed,derived_seed=derived_seed,
                confidence_level=.95 if bootstrap_reps else None,independent_parent_scene_count=None,p_value=None,
                hypothesis_test='none; descriptive effects and conditional sensitivity intervals')
            n,success_sum,invalid_sum,ne,edelta,nsource=db.execute('''SELECT COUNT(*),SUM(delta_success_count),
              SUM(delta_invalid_count),COUNT(error_delta),AVG(error_delta),SUM(source_missing) FROM pair_effects
              WHERE comparison_id=? AND official_split=?''',(comp['comparison_id'],split)).fetchone()
            group_sums={dim:list(db.execute(f'''SELECT {dim},COUNT(*),SUM(delta_success_count) FROM pair_effects
              WHERE comparison_id=? AND official_split=? GROUP BY {dim}''',(comp['comparison_id'],split))) for dim in ('sensor','scene')}
            for weighting in ('micro','sensor_macro','category_macro'):
                delta=div(success_sum,6*n) if weighting=='micro' else None; ngroups=None
                dim='sensor' if weighting=='sensor_macro' else 'scene'
                planned_groups=db.execute(f'SELECT COUNT(DISTINCT {dim}) FROM pairs WHERE official_split=?',(split,)).fetchone()[0] if weighting!='micro' else None
                if weighting!='micro':
                    groups=group_sums[dim]; ngroups=len(groups)
                    delta=sum(row[2]/(6*row[1]) for row in groups)/len(groups) if groups else None
                ci=intervals[weighting] if intervals else [None,None]
                yield dict(**base,weighting=weighting,subgroup='',scheduled_pairs=nplan,
                    common_six_offset_pairs=n,excluded_pairs=nplan-n,contributing_groups=ngroups,scheduled_groups=planned_groups,
                    delta_success_rate=delta,delta_unsuccessful_rate=-delta if delta is not None else None,
                    delta_invalid_failure_rate=div(invalid_sum,6*n) if weighting=='micro' else None,
                    jointly_all_valid_pairs=ne if weighting=='micro' else None,
                    localization_pair_mean_error_delta_px=edelta if weighting=='micro' else None,
                    common_known_source_missing_pairs=nsource or 0,ci95_low=ci[0],ci95_high=ci[1],coverage_complete=n==nplan,
                    estimate_scope='complete_finite_benchmark_descriptive' if n==nplan else 'common_complete_pair_subset_only')
            # Emit even absent sensor strata, with null effects and zero common pairs.
            by_sensor={row[0]:(row[1],row[2]) for row in group_sums['sensor']}
            for sensor,sensor_plan in db.execute('SELECT sensor,COUNT(*) FROM pairs WHERE official_split=? GROUP BY sensor',(split,)):
                sn,ss=by_sensor.get(sensor,(0,0)); delta=div(ss,6*sn)
                ci=intervals['sensor'].get(sensor,[None,None]) if intervals else [None,None]
                yield dict(**base,weighting='sensor_stratum',subgroup=sensor,scheduled_pairs=sensor_plan,
                    common_six_offset_pairs=sn,excluded_pairs=sensor_plan-sn,delta_success_rate=delta,
                    delta_unsuccessful_rate=-delta if delta is not None else None,
                    ci95_low=ci[0],ci95_high=ci[1],coverage_complete=sn==sensor_plan,estimate_scope='sensor_stratum_descriptive')
                if nplan>sensor_plan:
                    ci=intervals['leave_one_sensor_out'].get(sensor,[None,None]) if intervals else [None,None]
                    delta=div((success_sum or 0)-ss,6*(n-sn))
                    yield dict(**base,weighting='leave_one_sensor_out',subgroup=sensor,scheduled_pairs=nplan-sensor_plan,
                        common_six_offset_pairs=n-sn,excluded_pairs=(nplan-sensor_plan)-(n-sn),
                        delta_success_rate=delta,delta_unsuccessful_rate=-delta if delta is not None else None,
                        ci95_low=ci[0],ci95_high=ci[1],coverage_complete=n-sn==nplan-sensor_plan,
                        estimate_scope='leave_one_sensor_out_descriptive')


def macro_rows(summary):
    for dimension in ('sensor','scene'):
        groups=collections.defaultdict(list)
        for r in summary[dimension]: groups[(r['official_split'],r['cid'])].append(r)
        for _,rows in sorted(groups.items()):
            first=rows[0]; eligible=[r for r in rows if r['pair_balanced_success_lt3'] is not None]
            complete=all(r['coverage_resolved'] for r in rows)
            yield dict(official_split=first['official_split'],template_size=first['template_size'],
                system=first['system'],measure=first['measure'],weighting='sensor_macro' if dimension=='sensor' else 'category_macro',
                scheduled_groups=len(rows),contributing_groups=len(eligible),scheduled_pairs=sum(r['scheduled_pairs'] for r in rows),
                six_offset_resolved_pairs=sum(r['six_offset_resolved_pairs'] for r in rows),
                pair_balanced_macro_success_lt3=sum(r['pair_balanced_success_lt3'] for r in eligible)/len(eligible) if eligible else None,
                planned_macro_success_lower_bound_lt3=sum(r['planned_success_lower_bound_lt3'] for r in rows)/len(rows),
                finite_benchmark_macro_success_lt3=sum(r['planned_success_lower_bound_lt3'] for r in rows)/len(rows) if complete else None,
                completed_macro_success_lt3=sum(r['completed_success_rate_lt3'] for r in rows)/len(rows)
                    if all(r['completed_success_rate_lt3'] is not None for r in rows) else None,
                coverage_complete=complete,estimate_scope='complete_finite_benchmark_descriptive' if complete else 'partial_coverage_stratum_macro_only')


METRIC_FIELDS=list(metric_record(0,[0]*11))
SUMMARY_FIELDS=['dimension','official_split','sensor','scene','primary_split','cid','template_size','system','measure','family']+METRIC_FIELDS+[
    'localization_valid_q'+f'{int(p*100):02d}' for p in QUANTILES]+['final_eligible']
EFFECT_FIELDS=['comparison_id','family','official_split','primary_split','template_size','a_system','a_measure','b_system','b_measure',
    'weighting','subgroup','scheduled_pairs','common_six_offset_pairs','excluded_pairs','contributing_groups','scheduled_groups',
    'common_known_source_missing_pairs','delta_success_rate','delta_unsuccessful_rate','delta_invalid_failure_rate',
    'jointly_all_valid_pairs','localization_pair_mean_error_delta_px','ci95_low','ci95_high','coverage_complete','estimate_scope',
    'primary_endpoint','bootstrap_reps','bootstrap_seed','derived_seed','confidence_level','uncertainty_scope',
    'independent_parent_scene_count','p_value','hypothesis_test','final_eligible']


def export_reports(audit,output,inventory,bootstrap_reps,seed):
    db=audit.db
    errors=db.execute("SELECT COUNT(*) FROM issues WHERE severity='error'").fetchone()[0]
    scope=audit.selected_split
    scope_pairs=inventory['scheduled_pairs'] if scope=='all' else inventory['split_counts'].get(scope,0)
    planned=scope_pairs*len(audit.configs)*6
    resolved_rows=db.execute("SELECT COALESCE(SUM(resolved),0) FROM pc WHERE (?='all' OR official_split=?)",(scope,scope)).fetchone()[0]
    resolved=planned==resolved_rows and scope_pairs>0; final=resolved and errors==0
    global_resolved=db.execute('SELECT COALESCE(SUM(resolved),0) FROM pc').fetchone()[0]==inventory['scheduled_pairs']*len(audit.configs)*6
    summary={}
    for dim in ('configuration','sensor','scene'):
        summary[dim]=list(summary_rows(audit,dim))
        for r in summary[dim]: r['final_eligible']=final and r['coverage_resolved']
        write_csv(output/f'summary_{dim}.csv',SUMMARY_FIELDS,summary[dim])
    macros=list(macro_rows(summary))
    for r in macros: r['final_eligible']=final and r['coverage_complete']
    write_csv(output/'summary_macro.csv',list(macros[0]) if macros else ['official_split'],macros)
    split_rows=[]
    for split,npairs in inventory['split_counts'].items():
        stats=db.execute('SELECT '+STAT_SQL+' FROM pc WHERE official_split=?',(split,)).fetchone()
        r=metric_record(npairs*len(audit.configs),stats)
        split_rows.append(dict(official_split=split,primary_split=split=='test',scheduled_pairs=npairs,
            scheduled_pair_configurations=npairs*len(audit.configs),planned_rows=r['planned_rows'],completed_rows=r['completed_rows'],
            pending_rows=r['pending_rows'],resolved_rows=r['resolved_rows'],
            known_source_missing_without_observation_rows=r['known_source_missing_without_observation_rows'],
            coverage_resolved=r['coverage_resolved'],final_eligible=errors==0 and r['coverage_resolved']))
    write_csv(output/'coverage_official_split.csv',list(split_rows[0]),split_rows)
    gap_sql='''SELECT p.pair_id,p.official_split,p.sensor,p.scene,c.template_size,c.system,c.measure,
      6 AS planned_offsets,COALESCE(pc.completed,0) AS completed_offsets,
      COALESCE(pc.source_missing,0) AS known_source_missing_offsets,6-COALESCE(pc.resolved,0) AS pending_offsets,
      p.missing AS missing_archive_members,
      (SELECT COUNT(*) FROM unique_obs u WHERE u.pair_id=p.pair_id AND u.cid=c.cid AND u.copies>1) AS duplicate_keys,
      (SELECT group_concat(o.dy||':'||o.dx,';') FROM offsets o WHERE NOT EXISTS (
       SELECT 1 FROM completed z WHERE z.pair_id=p.pair_id AND z.cid=c.cid AND z.oid=o.oid)) AS unobserved_offsets
      FROM pairs p CROSS JOIN configs c LEFT JOIN pc ON pc.pair_id=p.pair_id AND pc.cid=c.cid
      WHERE COALESCE(pc.completed,0)<6 AND (?='all' OR p.official_split=?)'''
    gap_cursor=db.execute(gap_sql,(scope,scope))
    write_csv(output/'coverage_gaps.csv',[d[0] for d in gap_cursor.description],gap_cursor)
    pair_cursor=db.execute('''SELECT p.pair_id,p.official_split,p.sensor,p.scene,p.available AS source_available,
      ? AS planned_rows,COALESCE(SUM(pc.completed),0) AS completed_rows,
      COALESCE(SUM(pc.source_missing),0) AS known_source_missing_without_observation_rows,
      ?-COALESCE(SUM(pc.resolved),0) AS pending_rows
      FROM pairs p LEFT JOIN pc USING(pair_id) WHERE (?='all' OR p.official_split=?) GROUP BY p.pair_id''',(len(audit.configs)*6,len(audit.configs)*6,scope,scope))
    write_csv(output/'coverage_pairs.csv',[d[0] for d in pair_cursor.description],pair_cursor)
    reasons=db.execute('''SELECT c.official_split,f.template_size,f.system,f.measure,c.status,
      CASE WHEN c.valid=1 THEN 'valid_error_ge3' ELSE 'invalid_or_failed' END AS failure_kind,
      'observed_completed_row' AS origin,COUNT(*) AS failure_count
      FROM completed c JOIN configs f USING(cid) WHERE c.success=0 GROUP BY c.official_split,c.cid,c.status,c.valid
      UNION ALL SELECT pc.official_split,c.template_size,c.system,c.measure,'missing_source','invalid_or_failed',
      'known_archive_absence_without_observation',SUM(pc.source_missing)
      FROM pc JOIN configs c USING(cid) WHERE pc.source_missing>0 GROUP BY pc.official_split,pc.cid''')
    stat_lookup={(r['official_split'],r['template_size'],r['system'],r['measure']):r for r in summary['configuration']}
    def frequency_rows():
        for row in reasons:
            if scope!='all' and row['official_split']!=scope: continue
            r=dict(row); stat=stat_lookup[(r['official_split'],r['template_size'],r['system'],r['measure'])]
            r['completed_denominator']=stat['completed_rows']; r['planned_denominator']=stat['planned_rows']
            r['frequency_among_completed']=div(r['failure_count'],r['completed_denominator']) if r['origin']=='observed_completed_row' else None
            r['frequency_in_planned']=div(r['failure_count'],r['planned_denominator'])
            r['pending_rows']=stat['pending_rows']
            r['planned_frequency_is_exact']=stat['coverage_resolved']
            r['final_eligible']=stat['final_eligible']
            yield r
    write_csv(output/'failure_frequencies.csv',['official_split','template_size','system','measure','status','failure_kind','origin',
        'failure_count','completed_denominator','planned_denominator','frequency_among_completed','frequency_in_planned',
        'pending_rows','planned_frequency_is_exact','final_eligible'],frequency_rows())
    family=comparison_family(audit); populate_effects(audit,family)
    effects=list(effect_rows(audit,family,bootstrap_reps,seed))
    for r in effects: r['final_eligible']=final and r['coverage_complete']
    write_csv(output/'paired_effects.csv',EFFECT_FIELDS,effects)
    issues=db.execute('SELECT * FROM issues')
    write_csv(output/'integrity_issues.csv',[d[0] for d in issues.description],issues)
    report=dict(schema_version=1,created_utc=utcnow(),analysis_sha256=sha_file(__file__),protocol_sha256=audit.contract_sha,manifest_sha256=audit.manifest_sha,
        data_origin='official_full_manifest' if inventory['expected_split_counts']==DEFAULT_INVENTORY else 'custom_inventory_override_not_official_full_benchmark',
        inventory=inventory,expected_configurations=audit.configs,offsets=audit.contract['offsets'],sources=audit.sources,
        integrity=dict(error_count=errors,issue_counts=[dict(r) for r in db.execute('SELECT severity,code,COUNT(*) AS count FROM issues GROUP BY severity,code')]),
        requested_split=scope,coverage_resolved=resolved,final_results_eligible=final,
        all_splits_coverage_resolved=global_resolved,all_splits_final_results_eligible=global_resolved and errors==0,
        report_status='complete_finite_benchmark_descriptive' if final else 'partial_or_integrity_blocked_not_final',
        final_scope=f'{scope}: all scheduled pairs in requested scope; source-unavailable slots are known failures',
        coverage_official_split=split_rows,summaries=summary,macro_summaries=macros,comparison_family=family,paired_effects=effects,
        analysis_policy=dict(primary_split='test',other_splits='separate coverage/descriptive results',
            pair_unit='one released optical/SAR patch pair; six repeated offsets averaged within pair',
            parent_scene_clusters='unknown; scene is a category, not an independent parent-scene identifier',
            benchmark_effects='complete finite-benchmark descriptive estimates primary',
            inference='No unconditional scene-population significance claims; no p-values or hypothesis tests',
            bootstrap='95% percentile, fixed seed, stratified sensor x category, pair-ID resampling with replacement; conditional on released patches',
            bootstrap_endpoints='paired six-offset success-rate differences; unadjusted pointwise sensitivity intervals, not simultaneous inference',
            bootstrap_reps=bootstrap_reps,bootstrap_seed=seed,
            missing_source='Retained in planned denominator; success=0; separate from pending and observed failures',
            duplicate_policy='All duplicate keys quarantined; no first/last-writer selection',
            localization_denominator='Valid finite completed rows only; paired error differences require all six offsets valid for both methods',
            quantiles='Exact type-7 linear interpolation; no sample or approximate sketch',
            snapshot='Consistent per database; distinct sources are not globally simultaneous'),
        software=dict(python=sys.version.split()[0],sqlite=sqlite3.sqlite_version))
    if bootstrap_reps:
        import numpy as np
        report['software']['numpy']=np.__version__
    dump(output/'report.json',report)
    return report


def run_analysis(manifest,sqlite_paths,output,contract=DEFAULT_CONTRACT,expected_inventory=None,
                 batch_size=2048,bootstrap_reps=2000,seed=20261109,snapshot_timeout=120.,
                 immutable_source=False,split='all'):
    manifest,output,contract=Path(manifest).resolve(),Path(output).resolve(),Path(contract).resolve()
    sources=[Path(p).resolve(strict=True) for p in sqlite_paths]
    if not sources or len(set(sources))!=len(sources): raise ValueError('Provide distinct SQLite paths')
    if output.exists() and any(output.iterdir()): raise ValueError(f'Output must be new or empty: {output}')
    if any(p==output or output in p.parents for p in sources+[manifest,contract]): raise ValueError('Inputs must be outside output directory')
    if not 1<=batch_size<=100000 or not 0<=bootstrap_reps<=100000: raise ValueError('Invalid batch size/replicates')
    if split not in ('all','test','val','train'): raise ValueError('Unknown split')
    output.mkdir(parents=True,exist_ok=True); private=output/'_scratch'; private.mkdir()
    old_tmp=tempfile.tempdir; old_sqlite_tmp=os.environ.get('SQLITE_TMPDIR')
    tempfile.tempdir=str(private); os.environ['SQLITE_TMPDIR']=str(private); db=None
    try:
        protocol=json.loads(contract.read_text(encoding='utf-8-sig'))
        if set(protocol['baseline_systems'])!=set(BASELINE_MEASURES): raise ValueError('Unknown baseline schedule; update explicit runner measure map')
        if protocol['observations_columns']!=list(OBS_COLUMNS) or protocol['pair_runs_required_columns']!=list(RUN_COLUMNS): raise ValueError('Unsupported column contract')
        db=connect_work(output/'audit.sqlite',private)
        audit=Audit(db,protocol,sha_file(contract),sha_file(manifest),batch_size)
        audit.selected_split=split
        inventory=audit.manifest(manifest,DEFAULT_INVENTORY if expected_inventory is None else expected_inventory)
        for source in sources:
            print(f'Snapshot + ingest: {source}',file=sys.stderr,flush=True)
            with tempfile.TemporaryDirectory(prefix='source_',dir=private) as temp:
                with snapshot_source(source,Path(temp),snapshot_timeout,immutable_source) as (snapshot,info):
                    audit.ingest(snapshot,source,info)
        print('Checking coverage, paired effects, macros and conditional intervals...',file=sys.stderr,flush=True)
        audit.finalize(); report=export_reports(audit,output,inventory,bootstrap_reps,seed); db.commit()
        dump(output/'run_complete.json',dict(report_status=report['report_status'],report_sha256=sha_file(output/'report.json'),finished_utc=utcnow()))
        return report
    except Exception as exc:
        if db is not None:
            db.commit(); rows=db.execute('SELECT * FROM issues')
            write_csv(output/'integrity_issues.csv',[d[0] for d in rows.description],rows)
        dump(output/'run_failed.json',dict(error_type=type(exc).__name__,message=str(exc),final_results_eligible=False,finished_utc=utcnow()))
        raise
    finally:
        if db is not None: db.close()
        tempfile.tempdir=old_tmp
        if old_sqlite_tmp is None: os.environ.pop('SQLITE_TMPDIR',None)
        else: os.environ['SQLITE_TMPDIR']=old_sqlite_tmp
        private.rmdir()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True,type=Path)
    parser.add_argument('--sqlite',required=True,nargs='+',action='extend',type=Path,help='One or more runner DBs; duplicate keys are errors')
    parser.add_argument('--output',required=True,type=Path,help='New or empty output directory')
    parser.add_argument('--contract',type=Path,default=DEFAULT_CONTRACT)
    parser.add_argument('--split',choices=('all','test','val','train'),default='all',help='Retain full manifest/coverage; select main summaries and final readiness scope')
    parser.add_argument('--batch-size',type=int,default=2048)
    parser.add_argument('--bootstrap-reps',type=int,default=2000,help='0 explicitly disables patch-conditional intervals')
    parser.add_argument('--seed',type=int,default=20261109)
    parser.add_argument('--snapshot-timeout',type=float,default=120.)
    parser.add_argument('--immutable-source',action='store_true',help='Sealed standalone DBs only, with no nonempty WAL')
    parser.add_argument('--expected-inventory',type=Path,help='Override split-count JSON for constructed fixtures; default official full inventory')
    args=parser.parse_args(argv)
    try:
        expected=json.loads(args.expected_inventory.read_text(encoding='utf-8-sig')) if args.expected_inventory else None
        report=run_analysis(args.manifest,args.sqlite,args.output,args.contract,expected,args.batch_size,
            args.bootstrap_reps,args.seed,args.snapshot_timeout,args.immutable_source,args.split)
    except (ValueError,OSError,sqlite3.Error,RuntimeError,KeyError) as exc:
        print(f'Analysis failed: {exc}',file=sys.stderr); return 2
    print(json.dumps(dict(output=str(args.output.resolve()),report_status=report['report_status'],
        requested_split=args.split,integrity_errors=report['integrity']['error_count'],
        final_results_eligible=report['final_results_eligible']),ensure_ascii=False))
    return 2 if report['integrity']['error_count'] else (0 if report['final_results_eligible'] else 3)


if __name__=='__main__': raise SystemExit(main())
