"""Build MATLAB R2019a checks from the 3MOS inputs, not from saved predictions.

Run after prepare_3mos.py and the native HOPC setup. Use --rift-dir to point
to the original simplified RIFT files (7ea830e2f13cc3c226f975fe9e98b7666a8f26fb).
Run RUN_VALIDATION() and RUN_MANIFEST([],[],1:20) inside this folder in MATLAB.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
BASE = STAGE / 'baselines'
sys.path[:0] = [str(STAGE), str(BASE)]
from cohorts import REPEATS, select


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install(src, dest, change=None):
    data = src.read_bytes()
    if change:
        old, new = change
        if data.count(old) != 1:
            raise ValueError('Unexpected RIFT source: ' + str(src))
        data = data.replace(old, new)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.read_bytes() != data:
            raise FileExistsError('Use a fresh check directory: ' + str(dest))
    else:
        dest.write_bytes(data)


def synthetic(path):
    import numpy as np
    from scipy.io import savemat
    import ncc_v2_grid as ncc
    a = np.random.default_rng(20261109).normal(size=(64,64,3))
    b = 2*a + 7
    ys, xs = np.array([6,8,10]), np.array([8,10,12])
    score = ncc.ncc_grid(a,b,(8,10),16,ys,xs,interval=5)
    savemat(str(path), dict(a=a,b=b,start_yx0=np.array([8,10]),template_size=16,
            ys0=ys,xs0=xs,expected_score=score,constant=np.ones_like(a)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rift-dir', type=Path, required=True)
    args = parser.parse_args()
    manifest = STAGE/'metadata/pairs.jsonl'
    _, validation = select(manifest)
    if (HERE/'inputs').exists() or (HERE/'package_manifest.json').exists():
        raise FileExistsError('Use a fresh MATLAB check directory.')
    binary = BASE/'hopc/upstream/HOPC_pinned/denseBlockHOPC.mexw64'
    if digest(binary) != '50b1a70f5fc69e4093349d89a15468e2b9d1917e9eebde88aebd271a24a463fd':
        raise ValueError('Unexpected HOPC binary')
    install(binary, HERE/'author/hopc'/binary.name)
    install(STAGE/'protocol_contract.json', HERE/'provenance/protocol_contract.json')
    desc = 'RIFT_descriptor_no_rotation_invariance.m'
    for name in ('lowpassfilter.m','phasecong3.m','RIFT_no_rotation_invariance.m',desc,'license.txt'):
        install(args.rift_dir/name, HERE/'author/rift_original'/name)
    install(args.rift_dir/desc, HERE/'author/rift_boundary_fix'/desc,
            (b'kps_to_ignore(i)=1', b'kps_to_ignore(k)=1'))
    export = [sys.executable, '-B', str(BASE/'export_validation_cases.py'),
              '--manifest', str(manifest), '--data-root', str(STAGE/'data')]
    cases = []
    for ids, folder, option in [(REPEATS, 'repeat', '--include-descriptors'),
                                (validation, 'broad', '--copy-images')]:
        out = HERE/'inputs'/folder
        subprocess.run(export+['--limit',str(len(ids)),'--pair-ids',*ids,'--out-dir',str(out),option],check=True)
        for pid in ids:
            path = out/(pid+'.mat')
            case = pid.replace('_opt_', '_') if folder == 'repeat' else pid
            cases.append(dict(id=case,input=path.relative_to(HERE).as_posix(),sha256=digest(path)))
    synthetic(HERE/'inputs/numerical.mat')
    files = [dict(path=p.relative_to(HERE).as_posix(),sha256=digest(p))
             for p in sorted(HERE.rglob('*')) if p.is_file() and 'results' not in p.relative_to(HERE).parts]
    output = dict(protocol_sha256=digest(STAGE/'protocol_contract.json'),cases=cases,files=files)
    (HERE/'package_manifest.json').write_text(json.dumps(output,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
