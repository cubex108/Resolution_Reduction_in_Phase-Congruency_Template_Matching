"""Constructed fixtures only; no real benchmark results. Run: python -B test_aggregate_3mos.py"""
import contextlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
import aggregate_3mos as a

ROOT=Path(__file__).resolve().parent
CONTRACT=json.loads(a.DEFAULT_CONTRACT.read_text(encoding='utf-8-sig'))


def pair(pid,sensor='SEN',scene='urban',split='test',available=True):
    return dict(pair_id=pid,sensor=sensor,scene=scene,official_split=split,
        optical_relpath=f'{sensor}/opt/{scene}/{pid}.jpg',sar_relpath=f'{sensor}/sar/{pid}.jpg',
        optical_crc32='12345678' if available else None,sar_crc32='87654321',
        optical_bytes=100 if available else None,sar_bytes=100,source_available=available,
        missing_archive_members=[] if available else [f'{sensor}/opt/{scene}/{pid}.jpg'])


def all_rows(p):
    for size in CONTRACT['template_sizes']:
        for system in CONTRACT['scalar_primary']+CONTRACT['scalar_controls']+CONTRACT['baseline_systems']:
            measures=CONTRACT['scalar_measures'] if system not in a.BASELINE_MEASURES else [a.BASELINE_MEASURES[system]]
            for measure in measures:
                for dy,dx in CONTRACT['offsets']:
                    error=1. if system=='mfpc' else 4.
                    valid=p['source_available']
                    yield [p['pair_id'],size,dy,dx,system,measure,int(valid),int(valid and error<3),
                        error if valid else None,56+dy+error if valid else None,56+dx if valid else None,
                        'ok' if valid else 'missing_source',.01]


def create_db(path,pairs,transform=None,keep_open=False,metadata=None):
    db=sqlite3.connect(path)
    if keep_open: db.execute('PRAGMA journal_mode=WAL')
    db.executescript('''CREATE TABLE observations(pair_id TEXT,template_size INTEGER,offset_y INTEGER,
        offset_x INTEGER,system TEXT,measure TEXT,valid INTEGER,success3 INTEGER,error_px REAL,
        estimated_y REAL,estimated_x REAL,status TEXT,elapsed_s REAL);
        CREATE TABLE pair_runs(pair_id TEXT,state TEXT,row_count INTEGER,elapsed_s REAL,protocol_sha256 TEXT);''')
    for p in pairs:
        rows=list(all_rows(p))
        if transform: rows=transform(p,rows)
        db.executemany('INSERT INTO observations VALUES('+','.join('?'*13)+')',rows)
        state='complete_with_failures' if any(not r[6] for r in rows) else 'complete'
        db.execute('INSERT INTO pair_runs VALUES(?,?,?,?,?)',(p['pair_id'],state,len(rows),.1,a.sha_file(a.DEFAULT_CONTRACT)))
    if metadata is not None:
        db.execute('CREATE TABLE run_metadata(key TEXT,value TEXT)')
        for k,v in metadata.items(): db.execute('INSERT INTO run_metadata VALUES(?,?)',(k,json.dumps(v)))
    db.commit()
    if keep_open: return db
    db.close()


class AggregationChecks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='unit_',dir=ROOT)
        self.root=Path(self.temp.name); self.manifest=self.root/'pairs.jsonl'
        self.counter=0

    def tearDown(self): self.temp.cleanup()

    def setup_manifest(self,pairs):
        self.pairs=pairs
        self.manifest.write_text(''.join(json.dumps(p)+'\n' for p in pairs),encoding='utf-8')
        self.inventory=dict(__import__('collections').Counter(p['official_split'] for p in pairs))

    def run_report(self,dbs,split='all',reps=32,expected=None):
        self.counter+=1
        with contextlib.redirect_stderr(io.StringIO()):
            return a.run_analysis(self.manifest,dbs,self.root/f'out{self.counter}',
                expected_inventory=self.inventory if expected is None else expected,batch_size=7,
                bootstrap_reps=reps,seed=123,split=split)

    def config(self,r,system='mfpc',split='test',measure='MI',size=48):
        return next(x for x in r['summaries']['configuration'] if x['system']==system and x['official_split']==split
                    and x['measure']==measure and x['template_size']==size)

    def effect(self,r,weight='micro',split='test'):
        return next(x for x in r['paired_effects'] if x['a_measure']=='MI' and x['b_system']=='raw'
                    and x['template_size']==48 and x['official_split']==split and x['weighting']==weight)

    def test_complete_and_known_absence_denominators(self):
        ps=[pair('p1'),pair('p2','ALOS','desert'),pair('absent','ALOS','desert','train',False)]
        self.setup_manifest(ps); path=self.root/'run.sqlite'; create_db(path,ps[:2])
        before=a.sha_file(path); r=self.run_report([path])
        self.assertTrue(r['final_results_eligible'])
        self.assertEqual(r['integrity']['error_count'],0)
        self.assertEqual(a.sha_file(path),before)
        self.assertEqual(len(r['expected_configurations']),38)
        self.assertEqual(len(r['comparison_family']),44)
        self.assertEqual(sum(x['planned_rows'] for x in r['coverage_official_split']),3*228)
        t=self.config(r,split='train')
        self.assertEqual(t['completed_rows'],0); self.assertEqual(t['pending_rows'],0)
        self.assertEqual(t['known_source_missing_without_observation_rows'],6)
        self.assertEqual(t['pair_balanced_success_lt3'],0)
        self.assertIsNone(t['completed_success_rate_lt3'])
        self.assertEqual(t['planned_known_unsuccessful_lower_bound'],1)
        e=self.effect(r); self.assertEqual(e['delta_success_rate'],1)
        self.assertEqual([e['ci95_low'],e['ci95_high']],[1,1])
        self.assertEqual(self.effect(r,split='train')['delta_success_rate'],0)
        self.assertIsNone(self.effect(r,split='train')['localization_pair_mean_error_delta_px'])

    def test_missing_pair_offset_failure_and_strict_thresholds(self):
        ps=[pair('p1'),pair('pending'),pair('absent','ALOS','desert','train',False)]
        self.setup_manifest(ps)
        def transform(p,rows):
            result=[]; errors=iter([0,3,5,10,None,2])
            for row in rows:
                if row[1]==48 and row[4:6]==['raw','MI'] and row[2:4]==[40,-30]: continue
                if row[1]==48 and row[4:6]==['mfpc','MI']:
                    e=next(errors); row[6]=int(e is not None); row[7]=int(e is not None and e<3)
                    row[8]=e; row[9]=56+row[2]+e if e is not None else None
                    row[10]=56+row[3] if e is not None else None; row[11]='ok' if e is not None else 'flat_map'
                result.append(row)
            return result
        path=self.root/'run.sqlite'; create_db(path,ps[:1],transform)
        r=self.run_report([path]); c=self.config(r)
        self.assertFalse(r['final_results_eligible']); self.assertEqual(r['integrity']['error_count'],0)
        self.assertEqual((c['completed_rows'],c['pending_rows'],c['valid_localization_rows']),(6,6,5))
        self.assertEqual((c['successes_lt3'],c['successes_lt5'],c['successes_lt10']),(2,3,4))
        self.assertAlmostEqual(c['completed_success_rate_lt3'],2/6)
        self.assertAlmostEqual(c['planned_success_lower_bound_lt3'],2/12)
        self.assertEqual(c['localization_valid_q50'],3)
        self.assertAlmostEqual(c['localization_valid_mean_px'],4)
        self.assertEqual(self.effect(r)['common_six_offset_pairs'],0)
        self.assertEqual(self.effect(r)['excluded_pairs'],2)
        self.assertIsNone(self.effect(r)['delta_success_rate'])
        self.assertIsNone(self.effect(r)['ci95_low'])
        out=self.root/f'out{self.counter}'
        with (out/'failure_frequencies.csv').open(encoding='utf-8-sig') as f:
            failures=list(__import__('csv').DictReader(f))
        self.assertTrue(any(x['status']=='flat_map' and x['failure_count']=='1' for x in failures))
        self.assertTrue(any(x['status']=='missing_source' and x['origin']=='known_archive_absence_without_observation' for x in failures))

    def test_duplicate_cross_database_quarantines_no_winner(self):
        ps=[pair('p')]; self.setup_manifest(ps)
        first=self.root/'a.sqlite'; second=self.root/'b.sqlite'; create_db(first,ps)
        def only_one(p,rows): return [r for r in rows if r[1]==48 and r[4:6]==['mfpc','MI'] and r[2:4]==[0,0]]
        create_db(second,ps,only_one); r=self.run_report([first,second])
        self.assertFalse(r['final_results_eligible']); c=self.config(r)
        self.assertEqual(c['completed_rows'],5); self.assertEqual(c['pending_rows'],1)
        self.assertEqual(self.effect(r)['common_six_offset_pairs'],0)
        self.assertIn('duplicate_observation_key',[x['code'] for x in r['integrity']['issue_counts']])

    def test_intra_database_duplicates_and_pair_run_rowcount(self):
        ps=[pair('p')]; self.setup_manifest(ps); p=self.root/'bad.sqlite'; create_db(p,ps)
        with contextlib.closing(sqlite3.connect(p)) as d, d:
            d.execute('INSERT INTO observations SELECT * FROM observations LIMIT 1')
        r=self.run_report([p]); self.assertEqual(self.config(r)['completed_rows'],0)
        codes={x['code'] for x in r['integrity']['issue_counts']}
        self.assertTrue({'duplicate_observation_key','pair_run_row_count_mismatch'}.issubset(codes))

    def test_protocol_and_nonterminal_not_completed(self):
        ps=[pair('p')]; self.setup_manifest(ps); p=self.root/'bad.sqlite'; create_db(p,ps)
        with contextlib.closing(sqlite3.connect(p)) as d, d: d.execute("UPDATE pair_runs SET protocol_sha256='wrong'")
        r=self.run_report([p]); self.assertEqual(self.config(r)['completed_rows'],0)
        with contextlib.closing(sqlite3.connect(p)) as d, d:
            d.execute('UPDATE pair_runs SET protocol_sha256=?,state=?',(a.sha_file(a.DEFAULT_CONTRACT),'running'))
        r=self.run_report([p]); self.assertEqual(r['integrity']['error_count'],0)
        self.assertEqual(self.config(r)['pending_rows'],6)

    def test_invalid_endpoint_quarantined_and_never_error_denominator(self):
        ps=[pair('p')]; self.setup_manifest(ps); p=self.root/'bad.sqlite'; create_db(p,ps)
        with contextlib.closing(sqlite3.connect(p)) as d, d:
            d.execute("UPDATE observations SET error_px=1e999 WHERE template_size=48 AND system='mfpc' AND measure='MI' AND offset_y=0 AND offset_x=0")
        r=self.run_report([p]); c=self.config(r)
        self.assertEqual(c['valid_localization_rows'],5); self.assertEqual(c['pending_rows'],1)
        self.assertFalse(r['final_results_eligible'])
        json.dumps(r,allow_nan=False)

    def test_macro_micro_leave_sensor_out(self):
        ps=[pair('s1'),pair('s2'),pair('a1','ALOS','desert')]; self.setup_manifest(ps)
        def transform(p,rows):
            if p['sensor']=='ALOS':
                for r in rows:
                    if r[4]=='mfpc': r[7]=0; r[8]=4.; r[9]=60+r[2]
            return rows
        p=self.root/'run.sqlite'; create_db(p,ps,transform)
        r=self.run_report([p]); self.assertAlmostEqual(self.effect(r)['delta_success_rate'],2/3)
        self.assertEqual(self.effect(r,'sensor_macro')['delta_success_rate'],.5)
        self.assertEqual(self.effect(r,'category_macro')['delta_success_rate'],.5)
        leave=[x for x in r['paired_effects'] if x['weighting']=='leave_one_sensor_out'
               and x['comparison_id']==self.effect(r)['comparison_id'] and x['subgroup']=='SEN'][0]
        self.assertEqual(leave['delta_success_rate'],0)
        macro=next(x for x in r['macro_summaries'] if x['system']=='mfpc' and x['measure']=='MI'
                   and x['template_size']==48 and x['weighting']=='sensor_macro')
        self.assertEqual(macro['pair_balanced_macro_success_lt3'],.5)

    def test_live_wal_snapshot_contains_commits_excludes_uncommitted(self):
        ps=[pair('p')]; self.setup_manifest(ps); p=self.root/'wal.sqlite'
        w=create_db(p,ps,keep_open=True)
        try:
            # Keep the writer open; committed data remain in WAL, not the DB main file.
            self.assertGreater(Path(str(p)+'-wal').stat().st_size,0)
            w.execute("UPDATE observations SET status='uncommitted_bad_value'")
            r=self.run_report([p]); self.assertTrue(r['final_results_eligible'])
            self.assertEqual(self.config(r)['completed_rows'],6)
            with tempfile.TemporaryDirectory(dir=self.root) as folder:
                with self.assertRaisesRegex(ValueError,'sealed'):
                    with a.snapshot_source(p,Path(folder),immutable=True): pass
        finally: w.rollback(); w.close()

    def test_split_scope_readiness_keeps_other_splits_pending(self):
        ps=[pair('t'),pair('v',split='val'),pair('r',split='train')]; self.setup_manifest(ps)
        p=self.root/'test.sqlite'; create_db(p,ps[:1]); r=self.run_report([p],split='test')
        self.assertTrue(r['final_results_eligible']); self.assertFalse(r['all_splits_final_results_eligible'])
        self.assertEqual({x['official_split'] for x in r['summaries']['configuration']},{'test'})
        self.assertEqual({x['official_split'] for x in r['paired_effects']},{'test'})
        self.assertEqual(next(x for x in r['coverage_official_split'] if x['official_split']=='val')['pending_rows'],228)
        self.assertFalse(self.run_report([p])['final_results_eligible'])

    def test_duplicate_manifest_fails_and_inventory_mismatch_blocks_final(self):
        ps=[pair('p')]; self.setup_manifest(ps); p=self.root/'run.sqlite'; create_db(p,ps)
        r=self.run_report([p],expected={'test':2}); self.assertFalse(r['final_results_eligible'])
        self.manifest.write_text(self.manifest.read_text()*2,encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'Duplicate'): self.run_report([p])

    def test_bootstrap_repeatability_and_pair_not_offset_unit(self):
        hist={('SEN','urban'):[0,0,0,0,0,0,1,0,0,0,0,0,1]}
        first=a.bootstrap_histograms(hist,500,20261109)
        self.assertEqual(first,a.bootstrap_histograms(hist,500,20261109))
        # Only two pair draws, not twelve offset draws: possible mean {0,.5,1}.
        self.assertEqual(first['micro'],[0,1])
        self.assertIsNone(a.bootstrap_histograms(hist,0,20261109))


    def test_three_runner_family_integration_and_cli_exit_codes(self):
        ps=[pair('test'),pair('train',split='train')]; self.setup_manifest(ps)
        paths=[]
        scalar=CONTRACT['scalar_primary']+CONTRACT['scalar_controls']
        classic=CONTRACT['baseline_systems'][:3]; learned=CONTRACT['baseline_systems'][3:]
        for family,systems in [('scalar',scalar),('classic',classic),('learned',learned)]:
            identity=dict(protocol_sha256=a.sha_file(a.DEFAULT_CONTRACT),manifest_sha256=a.sha_file(self.manifest),limit=None)
            if family=='scalar': identity.update(group='all'); metadata={'identity':identity}
            else: identity.update(systems=systems,smoke=False); metadata={'config_json':identity}
            path=self.root/(family+'.sqlite')
            create_db(path,ps[:1],lambda p,rows:[r for r in rows if r[4] in systems],metadata=metadata)
            paths.append(path)
        r=self.run_report(paths,split='test')
        self.assertTrue(r['final_results_eligible']); self.assertEqual(r['integrity']['error_count'],0)
        self.assertEqual(next(x for x in r['coverage_official_split'] if x['official_split']=='test')['completed_rows'],228)
        inv=self.root/'inventory.json'; inv.write_text(json.dumps(self.inventory))
        base=['--manifest',str(self.manifest),'--sqlite',*[str(p) for p in paths],
              '--expected-inventory',str(inv),'--bootstrap-reps','0']
        with contextlib.redirect_stderr(io.StringIO()),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(a.main(base+['--split','test','--output',str(self.root/'cli_complete')]),0)
            self.assertEqual(a.main(base+['--split','all','--output',str(self.root/'cli_pending')]),3)
            self.assertEqual(a.main(base+['--output',str(self.root/'cli_complete')]),2)

    def test_failed_input_rows_count_failure_and_unknown_keys_are_audited(self):
        ps=[pair('p')]; self.setup_manifest(ps); path=self.root/'failed.sqlite'
        def fail(p,rows):
            for r in rows: r[6:12]=[0,0,None,None,None,'input_crc_failure']
            return rows
        create_db(path,ps,fail)
        with contextlib.closing(sqlite3.connect(path)) as d,d: d.execute("UPDATE pair_runs SET state='failed_input'")
        r=self.run_report([path]); c=self.config(r)
        self.assertTrue(r['final_results_eligible']); self.assertEqual(c['completed_rows'],6)
        self.assertEqual(c['invalid_or_failed_completed_rows'],6); self.assertEqual(c['completed_success_rate_lt3'],0)
        self.assertIsNone(c['localization_valid_mean_px'])
        with contextlib.closing(sqlite3.connect(path)) as d,d:
            d.execute("UPDATE observations SET measure='unknown' WHERE template_size=48 AND system='mfpc' AND measure='MI' AND offset_y=0 AND offset_x=0")
        r=self.run_report([path]); self.assertFalse(r['final_results_eligible'])
        self.assertIn('unexpected_observation_key',{x['code'] for x in r['integrity']['issue_counts']})

    def test_exact_quantiles(self):
        self.assertEqual(a.quantiles_from_sorted(iter([1,2,4,10]),4)['q50'],3)
        self.assertIsNone(a.quantiles_from_sorted(iter([]),0)['q50'])


if __name__=='__main__': unittest.main(verbosity=2)
