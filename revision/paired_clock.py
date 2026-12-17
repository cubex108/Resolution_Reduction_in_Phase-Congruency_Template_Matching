"""Revision experiment: same-session four-way S28 clock, with archived endpoint checks."""
import sys, json, sqlite3, time, statistics
from pathlib import Path
from collections import Counter, defaultdict
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
import timing_3mos as t
OUT = t.OUTPUT_ROOT / 'clock'
METHODS = t.METHODS


def prepare(out):
    out.mkdir(exist_ok=True, parents=True)
    t.verify_contract()
    selected, _ = t.select_pairs()
    assert Counter(r['sensor'] for r in selected) == dict.fromkeys(('ALOS','GF3','RCM','Radarsat','SEN'),20)
    t.write_csv(out/'selection.csv', selected)
    assert t.sha(out/'selection.csv') == '3a77e8dcbc506c5d128f3708330217018e3b2e6dca64a28453fad1ed2777c172'
    ctx, hashes = t.load_numeric(out)
    loaded, inventory = t.preload(selected)
    t.write_csv(out/'inputs.csv', inventory)
    assert not any(p.exists() and p.stat().st_size for p in (Path(str(t.DATABASE)+k) for k in ('-wal','-journal')))
    conn=sqlite3.connect(t.DATABASE.as_uri()+'?mode=ro&immutable=1',uri=True)
    conn.row_factory=sqlite3.Row
    index={}
    for row in selected:
        pid=row['pair_id']
        for rec in conn.execute('SELECT * FROM observations WHERE pair_id=?',(pid,)):
            key=(pid,rec['template_size'],rec['system'],rec['measure'],rec['offset_y'],rec['offset_x'])
            assert key not in index
            index[key]=dict(rec)
    conn.close()
    assert len(index)==16800
    t.save_json(out/'runtime.json',dict(start=t.stamp(),environment=t.environment(),ast=hashes,
        source_hashes={str(p):t.sha(p) for p in t.source_paths()+[Path(__file__)]},offset=[10,10],seed=20261217))
    return ctx,selected,loaded,index


def run():
    if (OUT/'trials.jsonl').exists(): raise FileExistsError('Keep the completed run; use a fresh output directory.')
    ctx,selected,loaded,index=prepare(OUT)
    np=t.np
    with t.threadpool_limits(limits=1):
        t.check_threads()
        sig=t.bootstrap_numeric(ctx,loaded[selected[0]['pair_id']]['arrays'])
        events=t.schedule(selected,20261217)
        assert len(events)==4800
        t.write_csv(OUT/'order.csv',[{k:v for k,v in ev.items() if k!='profile_order'} for ev in events])
        print('100 pairs, 200 verified inputs. Beginning 200 randomized blocks.', flush=True)
        rows=[]
        start=time.perf_counter()
        for n in range(0,len(events),24):
            batch=[]
            for ev in events[n:n+24]:
                pid,s,method=ev['pair_id'],ev['template_size'],ev['system']
                arr=loaded[pid]['arrays']
                geom=ctx['geometry'](s,(10,10))
                # One continuous clock with two intermediate timestamps. No truth is used in decoding.
                result=ctx['trial'](*arr,method,geom,['split'])
                maps=result['split'][1]
                for meas in ('MI','CCRE'):
                    ref=index[pid,s,method,meas,10,10]
                    check=t.compare_prediction(pid,s,method,meas,result['decoded']['split'][meas],ref,
                        maps[meas],maps['rows'],maps['cols'],ctx['extract_result'])
                    if not check['matched']: raise RuntimeError(check)
                if ev['phase']=='warmup':continue
                batch.append(dict(pair_id=pid,size=s,method=method,rep=ev['repetition'],order=ev['sequence'],
                    feature_ms=1000*result['feature_s'],maps_ms=1000*result['matching_joint_mi_ccre_s'],
                    decode_ms=1000*result['peak_decode_joint_s'],total_ms=1000*result['split_sum_s']))
            assert len(batch)==12
            with (OUT/'trials.jsonl').open('a',encoding='utf-8') as stream:
                for rec in batch:stream.write(json.dumps(rec)+'\n')
            rows.extend(batch)
            if (n//24+1)%10==0: print('Blocks',n//24+1,'/200; seconds',round(time.perf_counter()-start,1),flush=True)
        t.check_threads()
        assert [str(x) for x in t.metrics._maps_quantized.signatures]==sig
        assert all([t.array_sha(a) for a in r['arrays']]==r['hashes'] for r in loaded.values())
    lookup=defaultdict(list)
    for row in rows:lookup[row['pair_id'],row['size'],row['method']].append(row)
    assert len(lookup)==800 and all(len(v)==3 for v in lookup.values())
    pair=[]
    for (pid,s,m),reps in lookup.items():
        durations={k:statistics.median(r[k] for r in reps) for k in ('feature_ms','maps_ms','decode_ms','total_ms')}
        assert all(v>0 and np.isfinite(v) for v in durations.values())
        acc={meas:sum(index[pid,s,m,meas,y,x]['success3'] for y,x in t.OFFSETS) for meas in ('MI','CCRE')}
        base=statistics.median(r['total_ms'] for r in lookup[pid,s,'full_pc'])
        pair.append(dict(pair_id=pid,size=s,method=m,**durations,speedup=base/durations['total_ms'],**acc))
    t.write_csv(OUT/'pairs.csv',pair)
    summary=[]
    for s in t.SIZES:
        for m in METHODS:
            obs=[r for r in pair if r['size']==s and r['method']==m]
            assert len(obs)==100
            agg={k:[round(float(x),6) for x in np.quantile([r[k] for r in obs],[.25,.5,.75])] for k in ('feature_ms','maps_ms','decode_ms','total_ms','speedup')}
            summary.append(dict(size=s,method=m,**agg,**{k:sum(r[k] for r in obs)/6 for k in ('MI','CCRE')}))
    t.write_csv(OUT/'summary.csv',summary)
    t.save_json(OUT/'qa.json',dict(passed=True,finished=t.stamp(),trials=len(rows),warmups=2400,
      measured_endpoints_verified=4800,all_endpoints_verified=9600,summary=summary))
    print('Timing complete',flush=True)


if __name__=='__main__':run()
