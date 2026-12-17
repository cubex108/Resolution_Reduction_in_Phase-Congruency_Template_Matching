"""Freeze source/inputs and run the existing 3MOS scalar engine on the OSdataset test directory."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = HERE / 'analysis_plan.json'
ENGINE_LF_SHA256 = {
    'engine/bootstrap.py': '81a0c362c895bdc54ad0d05ad3459a4a91004cbebdbbfddab2389ee54b6536c8',
    'engine/scalar_runner.py': '41d5aa404b7d1695cf0f66092e5dca2848a806f7d3932989a70518c47c101b0c',
    'engine/runtime/imaging_core.py': '158b0f9fa98c744aa26c453c198e5014ea0d0726d155561a0fad26165ccd78f5',
    'engine/runtime/matching_metrics.py': 'f24073b43c17cfc86996c7650a776d0865e2a310e09debb9b782e472e8d1b798',
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def engine_source(root, name):
    # Git can change line endings on checkout. Freeze the actual bytes after validation.
    data = (root / name).read_bytes()
    if digest(data.replace(b'\r\n', b'\n')) != ENGINE_LF_SHA256[name]:
        raise ValueError(f'Unexpected registered scalar engine: {name}')
    return data


def encode(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=True) + '\n').encode()


def freeze_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Frozen file differs: {path}; use a fresh stage.')
    else:
        with path.open('xb') as fp:
            fp.write(data)


def archive_rows(index):
    if index.suffix.lower() == '.zip':
        with zipfile.ZipFile(index) as z:
            return [(i.filename, i.file_size, f'{i.CRC:08x}') for i in z.infolist()]
    return [(i['path'],i['size'],i['CRC32']) for i in json.loads(index.read_text(encoding='utf-8-sig'))]


def prepare(args):
    stage = args.stage.resolve()
    original = args.source.resolve()
    if stage == original or original.is_relative_to(stage) or stage.is_relative_to(original):
        raise ValueError('Use a separate evaluation stage, outside the original engine.')
    exp = json.loads(PLAN.read_text())['osdataset']
    entries = {}
    for name, size, crc in archive_rows(args.index):
        m = re.fullmatch(r'OSdataset/256/test/(opt|sar)([0-9]+)\.png', name)
        if m:
            side, i = m.groups()
            if side in entries.setdefault(i, {}):
                raise ValueError(f'Duplicate archive entry: {name}')
            entries[i][side] = (name, size, crc.lower())
    if len(entries) != exp['expected_pairs'] or any(set(s) != {'opt','sar'} for s in entries.values()):
        raise ValueError('Expected exactly 1,696 complete released test pairs.')
    ids = sorted(entries)
    if ids[:12] != exp['pilot_ids']:
        raise ValueError('Historical pilot identity mismatch')
    manifest = bytearray()
    for i in ids:
        row = dict(pair_id=f'OSdataset_256_test_{i}', sensor='GF3', scene='unknown', official_split='test', pilot=i in ids[:12])
        for key,side in [('opt','optical'),('sar','sar')]:
            name, size, crc = entries[i][key]
            row.update({side+'_relpath':name,side+'_bytes':size,side+'_crc32':crc})
        manifest.extend((json.dumps(row, sort_keys=True, separators=(',',':'))+'\n').encode())
    engine_hashes = {}
    for name in ENGINE_LF_SHA256:
        data = engine_source(original, name)
        engine_hashes[name] = digest(data)
        freeze_file(stage / name, data)
    old = json.loads((original/'protocol_contract.json').read_text(encoding='utf-8-sig'))
    keys = ['image_geometry','search_extra','candidate_step','scalar_controls','manifest_fields','observation_primary_key','observations_columns']
    contract = {k:old[k] for k in keys}
    contract.update(scope='Complete released OSdataset 256/test directory, no refitting',manifest='pairs.jsonl',data_root='data',
                    template_sizes=exp['template_sizes'],offsets=exp['offsets'],scalar_primary=exp['systems'],
                    scalar_measures=exp['measures'],histogram_bins=exp['bins'],analysis_plan_sha256=digest(PLAN.read_bytes()))
    freeze_file(stage / 'protocol_contract.json', encode(contract))
    freeze_file(stage / 'pairs.jsonl', bytes(manifest))
    freeze_file(stage / 'analysis_plan.json', PLAN.read_bytes())
    freeze_file(stage / 'frozen_inputs.json', encode(dict(pairs=len(ids), historical=12, new=1684, expected_records=len(ids)*96,
                manifest_sha256=digest(manifest), contract_sha256=digest(encode(contract)), analysis_plan_sha256=digest(PLAN.read_bytes()),
                engine_sources=engine_hashes)))
    print('FROZEN: 1696 pairs, 162816 records; plan, source and input-manifest hashes written.')


def run(args):
    stage = args.stage.resolve()
    frozen = json.loads((stage/'frozen_inputs.json').read_text())
    for name in ENGINE_LF_SHA256:
        if digest(engine_source(stage, name)) != frozen['engine_sources'][name]:
            raise ValueError('Changed since freeze: '+name)
    for name,h in {'pairs.jsonl':frozen['manifest_sha256'],'protocol_contract.json':frozen['contract_sha256'],
                   'analysis_plan.json':frozen['analysis_plan_sha256']}.items():
        if digest((stage/name).read_bytes()) != h:
            raise ValueError('Changed since freeze: '+name)
    records = [json.loads(x) for x in (stage/'pairs.jsonl').read_text().splitlines()]
    if args.mode=='pilot-check':
        records=records[:12]
    for r in records:
        for side in ('optical','sar'):
            p=args.data_root/r[side+'_relpath']
            data=p.read_bytes()
            if len(data)!=r[side+'_bytes'] or f'{zlib.crc32(data)&0xffffffff:08x}'!=r[side+'_crc32']:
                raise ValueError(f'Archive validation failed: {p}')
    db = stage/'engine'/('smoke/pilot.sqlite' if args.mode=='pilot-check' else 'results/osdataset.sqlite')
    cmd=[sys.executable,'-B','-X','utf8',str(stage/'engine/scalar_runner.py'),'--split','test','--group','primary',
         '--manifest',str(stage/'pairs.jsonl'),'--data-root',str(args.data_root.resolve()),'--out',str(db),'--workers',str(args.workers)]
    if args.mode=='pilot-check':
        cmd.extend(['--limit','12'])
    return subprocess.call(cmd)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest='mode',required=True)
    p=cmd.add_parser('freeze'); p.add_argument('--index',type=Path,required=True,help='Official archive ZIP or saved central-directory JSON'); p.add_argument('--source',type=Path,required=True,help='Original 3MOS code bundle root')
    for name in ['pilot-check','run']:
        p=cmd.add_parser(name); p.add_argument('--data-root',type=Path,required=True,help='Directory containing OSdataset/'); p.add_argument('--workers',type=int,default=4)
    for p in cmd.choices.values(): p.add_argument('--stage',type=Path,required=True)
    args=parser.parse_args()
    return prepare(args) if args.mode=='freeze' else run(args)


if __name__=='__main__':
    sys.exit(main())
