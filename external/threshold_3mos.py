#!/usr/bin/env python3
"""Read-only saved-error 3MOS reanalysis (standard library only).

From the release root:
python -B external/threshold_3mos.py --databases benchmark/engine/results/scalar_test.sqlite

No image reads, matching, latency measurements, bootstrap or SQLite writes.
Rejects nonempty WALs so immutable reads cannot silently omit saved results.
"""
import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'benchmark'
SYSTEMS = ('raw', 'full_pc', 'down_pc', 'mfpc')
SIZES, MEASURES, THRESHOLDS = (48, 128), ('MI', 'CCRE'), (3, 5, 10)
OFFSETS = ((0, 0), (5, 0), (0, 5), (10, 10), (-20, 15), (40, -30))
CONFIGS = tuple((s, r, m) for s in SIZES for r in SYSTEMS for m in MEASURES)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def snapshot(path):
    result = {}
    for suffix in ('', '-wal', '-shm'):
        p = Path(str(path) + suffix)
        s = p.stat() if p.exists() else None
        result[suffix or 'database'] = None if s is None else dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns)
    return result


def flags(valid, error):
    usable = valid == 1 and isinstance(error, (int, float)) and math.isfinite(error) and error >= 0
    return tuple(int(usable and error < t) for t in THRESHOLDS)


def boundary_check():
    cases = [(1, 2.999, (1, 1, 1)), (1, 3., (0, 1, 1)),
             (1, 5., (0, 0, 1)), (1, 10., (0, 0, 0)), (0, 0., (0, 0, 0)),
             (1, None, (0, 0, 0)), (1, float('inf'), (0, 0, 0)), (1, float('nan'), (0, 0, 0))]
    for valid, error, expected in cases:
        require(flags(valid, error) == expected, 'Strict boundary check failed')
    return len(cases)


def run(args):
    out = args.output_dir.resolve()
    allowed = ROOT / 'analysis/thresholds_3mos'
    require(out == allowed or allowed in out.parents, 'Output outside authorized directory')
    paths = [p.resolve(strict=True) for p in args.databases]
    require(len(paths) == len(set(paths)), 'Duplicate database paths')
    ref = args.reference_dir.resolve(strict=True)
    inputs = [args.manifest.resolve(strict=True), args.contract.resolve(strict=True)]
    inputs += [ref / n for n in ('report.json', 'summary_configuration.csv', 'summary_sensor.csv')]
    require(all(out != p and out not in p.parents for p in inputs + paths), 'Input/output overlap')
    out.mkdir(parents=True, exist_ok=True)
    started, boundary_cases = utcnow(), boundary_check()
    hashes = {str(p): sha(p) for p in inputs}
    manifest_hash, contract_hash = hashes[str(inputs[0])], hashes[str(inputs[1])]
    contract = json.loads(inputs[1].read_text(encoding='utf-8'))
    require(tuple(map(tuple, contract['offsets'])) == OFFSETS, 'Offset contract mismatch')
    require(tuple(contract['template_sizes']) == SIZES and tuple(contract['scalar_primary']) == SYSTEMS
            and tuple(contract['scalar_measures']) == MEASURES, 'Configuration contract mismatch')
    report = json.loads((ref / 'report.json').read_text(encoding='utf-8'))
    require(report['final_results_eligible'] is True, 'Authoritative report not final eligible')
    require(report['manifest_sha256'] == manifest_hash and report['protocol_sha256'] == contract_hash,
            'Authoritative report provenance mismatch')
    pairs, all_ids, inventory = {}, set(), collections.Counter()
    with inputs[0].open(encoding='utf-8') as f:
        for line in f:
            p = json.loads(line)
            pid = p['pair_id']
            require(pid not in all_ids, 'Duplicate manifest pair: ' + pid)
            all_ids.add(pid)
            inventory[p['official_split']] += 1
            if p['official_split'] == 'test':
                pairs[pid] = (len(pairs), p['sensor'])
    require(dict(inventory) == report['inventory']['split_counts'], 'Manifest inventory mismatch')
    pair_counts = dict(full_test=len(pairs), GF3=sum(s == 'GF3' for _, s in pairs.values()))
    require(pair_counts == dict(full_test=22625, GF3=2844), 'Official test/GF3 inventory mismatch')
    print(f'Inventory validated: {pair_counts}; reading saved errors only.', flush=True)
    ci_map, oi_map = {c: i for i, c in enumerate(CONFIGS)}, {o: i for i, o in enumerate(OFFSETS)}
    seen = bytearray(len(pairs) * len(CONFIGS) * 6)
    # observed, valid finite, invalid, successes at 3/5/10, valid errors equal to 3/5/10
    counters = {(subset, ci, oi): [0] * 9 for subset in pair_counts for ci in range(16) for oi in range(6)}
    statuses, sources, selected_rows = collections.Counter(), [], 0
    query = '''SELECT pair_id,template_size,system,measure,offset_y,offset_x,valid,success3,error_px,status
        FROM observations WHERE system IN ('raw','full_pc','down_pc','mfpc')
        AND template_size IN (48,128) AND measure IN ('MI','CCRE')'''
    for path in paths:
        before = snapshot(path)
        require(before['-wal'] is None or before['-wal']['bytes'] == 0, 'Nonempty WAL: ' + str(path))
        selected_runs, source_rows = set(), 0
        db = sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)
        try:
            db.execute('PRAGMA query_only=ON')
            db.execute('PRAGMA temp_store=MEMORY')
            db.execute('PRAGMA cache_size=-8192')
            metadata = {k: json.loads(v) for k, v in db.execute('SELECT key,value FROM run_metadata')}
            identity = metadata['identity']
            require(identity['manifest_sha256'] == manifest_hash and identity['protocol_sha256'] == contract_hash,
                    'Database provenance mismatch')
            for pid, state, sensor, split, phash, mhash in db.execute(
                    'SELECT pair_id,state,sensor,official_split,protocol_sha256,manifest_sha256 FROM pair_runs'):
                if pid in pairs:
                    require(pid not in selected_runs, 'Duplicate pair run')
                    require(state in ('complete', 'complete_with_failures'), 'Incomplete pair run: ' + pid)
                    require(sensor == pairs[pid][1] and split == 'test', 'Run stratum mismatch: ' + pid)
                    require(phash == contract_hash and mhash == manifest_hash, 'Run provenance mismatch: ' + pid)
                    selected_runs.add(pid)
            for pid, size, system, measure, dy, dx, valid, saved3, error, status in db.execute(query):
                require(pid in all_ids, 'Unknown observation pair: ' + pid)
                if pid not in pairs:
                    continue
                require(pid in selected_runs, 'Observation without completed pair run: ' + pid)
                ci = ci_map[(size, system, measure)]
                require((dy, dx) in oi_map, 'Unexpected offset')
                oi, (pi, sensor) = oi_map[(dy, dx)], pairs[pid]
                key = (pi * 16 + ci) * 6 + oi
                require(not seen[key], 'Duplicate pair/configuration/offset: ' + str((pid, size, system, measure, dy, dx)))
                seen[key] = 1
                require(valid in (0, 1) and saved3 in (0, 1), 'Nonboolean flags')
                require(isinstance(status, str) and status not in ('', 'pending', 'running', 'not_run'), 'Provisional status')
                finite = isinstance(error, (int, float)) and math.isfinite(error) and error >= 0
                require(not valid or (finite and status == 'ok'), 'Malformed valid prediction')
                require(valid or status != 'ok', 'Invalid prediction marked ok')
                success = flags(valid, error)
                require(saved3 == success[0], 'Saved success3 mismatch')
                delta = [1, int(valid == 1 and finite), int(valid != 1 or not finite), *success,
                         *(int(valid == 1 and finite and error == t) for t in THRESHOLDS)]
                for subset in (('full_test', 'GF3') if sensor == 'GF3' else ('full_test',)):
                    c = counters[(subset, ci, oi)]
                    for k, v in enumerate(delta):
                        c[k] += v
                statuses[(size, system, measure, status, valid)] += 1
                source_rows += 1
        finally:
            db.close()
        after = snapshot(path)
        require(before == after, 'Database/sidecar changed during read')
        require(source_rows > 0, 'Database has no selected test observations')
        selected_rows += source_rows
        sources.append(dict(path=str(path), mode='mode=ro&immutable=1; query_only=ON', before=before, after=after,
                            identity=identity, selected_test_rows=source_rows, completed_pair_runs=len(selected_runs)))
        print(f'Database closed: {path.name}; {source_rows:,} selected rows.', flush=True)
    reads_finished = utcnow()
    print('SQLITE_READS_FINISHED ' + reads_finished, flush=True)
    require(len(seen) == 2172000 and seen.count(1) == len(seen), f'Key coverage {seen.count(1)}/{len(seen)}')
    aggregates, offset_rows, denominators = [], [], []
    for subset, n in pair_counts.items():
        for ci, (size, system, measure) in enumerate(CONFIGS):
            total = [sum(counters[(subset, ci, oi)][k] for oi in range(6)) for k in range(9)]
            for oi in (None, *range(6)):
                c, noff = (total, 6) if oi is None else (counters[(subset, ci, oi)], 1)
                denom = n * noff
                common = dict(subset=subset, official_split='test', template_size=size, representation=system,
                              measure=measure, offset_y='' if oi is None else OFFSETS[oi][0],
                              offset_x='' if oi is None else OFFSETS[oi][1])
                require(c[0] == denom and c[1] + c[2] == denom, 'Denominator mismatch: ' + str(common))
                require(0 <= c[3] <= c[4] <= c[5] <= c[1], 'Monotonicity/validity mismatch')
                denominators.append(dict(**common, pairs=n, offsets=noff, expected_rows=denom, observed_rows=c[0],
                                         denominator_pass=True, monotonicity_pass=True, invalid_failure_pass=True))
                for ti, t in enumerate(THRESHOLDS):
                    row = dict(**common, threshold_px=t, comparison='<', pairs=n, offsets=noff, denominator=denom,
                               observed_rows=c[0], valid_finite_rows=c[1], invalid_rows=c[2], successes=c[3 + ti],
                               failures=denom - c[3 + ti], success_rate=c[3 + ti] / denom,
                               success_percent=100 * c[3 + ti] / denom, valid_rows_exactly_at_threshold=c[6 + ti])
                    (aggregates if oi is None else offset_rows).append(row)
    authoritative = {}
    for subset, name in (('full_test', 'summary_configuration.csv'), ('GF3', 'summary_sensor.csv')):
        for r in read_csv(ref / name):
            if r['official_split'] != 'test' or (subset == 'GF3' and r['sensor'] != 'GF3'):
                continue
            key = (int(r['template_size']), r['system'], r['measure'])
            if key in ci_map:
                require((subset, *key) not in authoritative, 'Duplicate reference configuration')
                authoritative[(subset, *key)] = r
    require(len(authoritative) == 32, 'Missing reference configurations')
    comparisons = []
    for r in aggregates:
        a = authoritative[(r['subset'], r['template_size'], r['representation'], r['measure'])]
        t = r['threshold_px']
        fields = {'denominator': 'planned_rows', 'pairs': 'scheduled_pairs', 'observed_rows': 'completed_rows',
                  'valid_finite_rows': 'valid_localization_rows', 'invalid_rows': 'invalid_or_failed_completed_rows',
                  'successes': f'successes_lt{t}'}
        require(all(r[k] == int(a[v]) for k, v in fields.items()), 'Authoritative count mismatch: ' + str(r))
        require(math.isclose(r['success_rate'], float(a[f'finite_benchmark_success_rate_lt{t}']),
                             rel_tol=0, abs_tol=1e-14), 'Authoritative rate mismatch')
        comparisons.append(dict(subset=r['subset'], template_size=r['template_size'], representation=r['representation'],
                                measure=r['measure'], threshold_px=t, computed_successes=r['successes'],
                                authoritative_successes=int(a[f'successes_lt{t}']), denominator=r['denominator'],
                                all_checks_pass=True, source_table='summary_configuration.csv' if r['subset'] == 'full_test' else 'summary_sensor.csv'))
    require(all(sha(Path(p)) == digest for p, digest in hashes.items()), 'Metadata changed during reanalysis')
    require(all(snapshot(Path(s['path'])) == s['before'] for s in sources), 'Database changed after read')
    write_csv(out / 'thresholds.csv', aggregates)
    write_csv(out / 'thresholds_by_offset.csv', offset_rows)
    write_csv(out / 'denominator_checks.csv', denominators)
    write_csv(out / 'authoritative_checks.csv', comparisons)
    write_csv(out / 'status_counts.csv', [dict(template_size=s, representation=r, measure=m, status=status, valid=v, rows=n)
              for (s, r, m, status, v), n in sorted(statuses.items())])
    qa = dict(status='PASS', started_utc=started, sqlite_reads_finished_utc=reads_finished, finished_utc=utcnow(),
              command_argv=sys.argv, script_sha256=sha(Path(__file__)), python=sys.version.split()[0], sqlite=sqlite3.sqlite_version,
              rule='valid == 1 AND finite(error_px) AND error_px >= 0 AND error_px < threshold; invalid always fails',
              weighting='All scheduled pairs times all six offsets; no failed/invalid rows excluded',
              scope=dict(split='test', pairs=pair_counts, representations=SYSTEMS, sizes=SIZES, measures=MEASURES,
                         offsets=OFFSETS, thresholds_px=THRESHOLDS), sources=sources, input_sha256=hashes,
              checks=dict(expected_unique_keys=len(seen), observed_unique_keys=seen.count(1), selected_test_rows=selected_rows,
                          denominator_groups=len(denominators), monotonicity_groups=len(denominators),
                          authoritative_threshold_checks=len(comparisons), authoritative_lt3_checks=32,
                          strict_boundary_self_checks=boundary_cases, database_and_sidecar_stats_unchanged=True),
              output_rows=dict(thresholds=len(aggregates), thresholds_by_offset=len(offset_rows)),
              provenance_note='Metadata SHA256; database/sidecars verified by size and mtime_ns, not full-file hash. No images, matching, bootstrap or latency measurements.')
    (out / 'qa.json').write_text(json.dumps(qa, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    lookup = {(r['subset'], r['template_size'], r['representation'], r['measure'], r['threshold_px']): r for r in aggregates}
    lines = ['# 3MOS threshold reanalysis', '', 'QA: **PASS**. Official test: **22,625 pairs**; GF3: **2,844 pairs**.',
             'All six offsets: **135,750 queries/configuration** for full test; **17,064** for GF3.',
             'Strict `error < 3/5/10 px`; invalid predictions remain failures in every denominator.', '',
             f'Read **{selected_rows:,}** saved observations from immutable read-only SQLite.',
             'Validated all 2,172,000 unique keys, 224 denominators/monotonicity groups, and 96 authoritative threshold counts (32 at <3).', '',
             '| Subset | Size | Representation | Measure | <3 (%) | <5 (%) | <10 (%) | Invalid |',
             '|---|---:|---|---|---:|---:|---:|---:|']
    for subset in pair_counts:
        for size, system, measure in CONFIGS:
            rows = [lookup[(subset, size, system, measure, t)] for t in THRESHOLDS]
            values = ' | '.join(f"{r['success_percent']:.2f}" for r in rows)
            lines.append(f"| {subset} | {size} | {system} | {measure} | {values} | {rows[0]['invalid_rows']} |")
    lines += ['', 'Outputs: thresholds.csv (96 rows), thresholds_by_offset.csv (576 rows), denominator_checks.csv,',
              'authoritative_checks.csv, status_counts.csv, qa.json.',
              'GF3 overlaps the full test; these are descriptive results under released nominal registration.',
              'No images, matching, bootstrap, or latency measurements. Database and sidecar sizes/mtimes unchanged.',
              f'SQLite reads finished (UTC): {reads_finished}.']
    (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('REANALYSIS_CPU_IO_FINISHED ' + utcnow() + f'; QA PASS; outputs: {out}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--databases', '--database', nargs='+', type=Path, required=True,
                   help='Checkpointed original scalar databases; selected test keys must be disjoint')
    p.add_argument('--manifest', type=Path, default=SOURCE / 'metadata/pairs.jsonl')
    p.add_argument('--contract', type=Path, default=SOURCE / 'protocol_contract.json')
    p.add_argument('--reference-dir', type=Path, default=SOURCE / 'analysis/reports/test')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'analysis/thresholds_3mos')
    try:
        run(p.parse_args())
    except (ValueError, OSError, sqlite3.Error, KeyError) as exc:
        print('QA FAILED: ' + str(exc), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
