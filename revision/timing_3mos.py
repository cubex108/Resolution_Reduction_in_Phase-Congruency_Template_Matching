"""Sensor-balanced 3MOS sampling and timing helpers for paired_clock.py (S28)."""
from __future__ import annotations
import os
import sys
sys.dont_write_bytecode = True
THREAD_ENV = {k: '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS',
    'GOTO_NUM_THREADS', 'OMP_THREAD_LIMIT')}
THREAD_ENV.update(OMP_DYNAMIC='FALSE', MKL_DYNAMIC='FALSE', PYTHONDONTWRITEBYTECODE='1')
os.environ.update(THREAD_ENV)
import ast
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import tempfile
import time
import zlib

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT / 'analysis'
STAGE = PROJECT / 'benchmark'
INPUT = Path(os.environ.get('THREEMOS_INPUT', STAGE)).resolve()
MANIFEST = INPUT / 'metadata/pairs.jsonl'
DATABASE = INPUT / 'engine/results/scalar_test.sqlite'
LEGACY = PROJECT / 'pilots/timing/run_serial_timing.py'
METHODS = ('raw', 'full_pc', 'down_pc', 'mfpc')
SIZES = (48, 128)
OFFSETS = ((0, 0), (5, 0), (0, 5), (10, 10), (-20, 15), (40, -30))
STAGES = ('feature_s', 'matching_joint_mi_ccre_s', 'peak_decode_joint_s', 'end_to_end_s')
PREFIX = '20261119|'
FROZEN_ENGINE_LF_SHA256 = {
    'imaging_core.py': '158b0f9fa98c744aa26c453c198e5014ea0d0726d155561a0fad26165ccd78f5',
    'matching_metrics.py': 'f24073b43c17cfc86996c7650a776d0865e2a310e09debb9b782e472e8d1b798',
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def bounded(path):
    path = Path(path).resolve()
    root = OUTPUT_ROOT.resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f'Output must be strictly within {root}: {path}')
    return path


def save_json(path, value):
    path = bounded(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = bounded(path.with_name(path.name + '.tmp'))
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def write_csv(path, rows):
    path = bounded(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError('Refuse a headerless empty table')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False)
                             if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})


def select_pairs(manifest=MANIFEST):
    groups = defaultdict(list)
    seen = set()
    with Path(manifest).open(encoding='utf-8-sig') as stream:
        for line in stream:
            row = json.loads(line)
            pair_id = row['pair_id']
            if pair_id in seen:
                raise ValueError(f'Duplicate manifest ID: {pair_id}')
            seen.add(pair_id)
            if row['official_split'] == 'test':
                digest = hashlib.sha256((PREFIX + pair_id).encode('ascii')).hexdigest()
                groups[row['sensor']].append((digest, pair_id, row))
    if len(groups) != 5:
        raise ValueError(f'Expected five sensors: {sorted(groups)}')
    selected = []
    for sensor in sorted(groups):
        if len(groups[sensor]) < 20:
            raise ValueError(f'Fewer than 20 test pairs for {sensor}')
        for rank, (digest, _, row) in enumerate(sorted(groups[sensor], key=lambda x: x[:2])[:20], 1):
            selected.append(dict(row, selection_sha256=digest, selection_rank_within_sensor=rank))
    return selected, {k: len(v) for k, v in sorted(groups.items())}


def source_paths():
    return [Path(__file__).resolve(), LEGACY, STAGE / 'protocol_contract.json',
            STAGE / 'engine/scalar_runner.py',
            STAGE / 'engine/runtime/imaging_core.py', STAGE / 'engine/runtime/matching_metrics.py']


def load_functions(path, names, context):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise ValueError(f'Missing frozen functions: {path}')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), context)
    return {n.name: hashlib.sha256(ast.dump(n, include_attributes=False).encode()).hexdigest() for n in nodes}


def load_numeric(out):
    # Never import scalar_runner/bootstrap: their module bodies write into the source tree.
    for name in ('tmp', 'cache/numba', 'cache/xdg', 'cache/matplotlib'):
        bounded(out / name).mkdir(parents=True, exist_ok=True)
    for key in ('TMP', 'TEMP', 'TMPDIR', 'SQLITE_TMPDIR'):
        os.environ[key] = str(out / 'tmp')
    os.environ['NUMBA_CACHE_DIR'] = str(out / 'cache/numba')
    os.environ['XDG_CACHE_HOME'] = str(out / 'cache/xdg')
    os.environ['MPLCONFIGDIR'] = str(out / 'cache/matplotlib')
    tempfile.tempdir = str(out / 'tmp')
    sys.path.insert(0, str(STAGE / 'engine'))
    global np, cv2, numba, imaging, metrics, threadpool_info, threadpool_limits
    import numpy as np
    import cv2
    import numba
    from runtime import imaging_core as imaging, matching_metrics as metrics
    from threadpoolctl import threadpool_info, threadpool_limits
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    numba.set_num_threads(1)
    if not metrics.NUMBA_AVAILABLE:
        raise RuntimeError('Numba is mandatory')
    try:
        import pyfftw
        pyfftw.config.NUM_THREADS = 1
    except ImportError:
        pass
    for name, module in (('imaging_core.py', imaging), ('matching_metrics.py', metrics)):
        # Accept Git's LF/CRLF conversion; runtime provenance still records raw hashes.
        source = Path(module.__file__).read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(source).hexdigest() != FROZEN_ENGINE_LF_SHA256[name]:
            raise ValueError(f'Archived engine source changed: {name}')
    context = dict(np=np, imaging=imaging, metrics=metrics, time=time)
    names = ('geometry', 'feature_pair', 'joint_maps', 'decode_joint_peaks', 'trial')
    hashes = load_functions(LEGACY, names, context)
    hashes.update(load_functions(STAGE / 'engine/scalar_runner.py', ('extract_result',), context))
    return context, hashes


def check_threads():
    pools = threadpool_info()
    if any(pool['num_threads'] != 1 for pool in pools):
        raise RuntimeError(f'Numerical thread limit failed: {pools}')
    if cv2.getNumThreads() != 1 or numba.get_num_threads() != 1 or cv2.ocl.useOpenCL():
        raise RuntimeError('OpenCV/Numba thread or OpenCL limit failed')
    return dict(threadpools=pools, opencv_threads=cv2.getNumThreads(), numba_threads=numba.get_num_threads(),
                environment={k: os.environ.get(k) for k in THREAD_ENV})


def environment():
    from phasepack import tools
    import scipy
    import pywt
    import tifffile
    import threadpoolctl
    import phasepack
    modules = [np, cv2, numba, imaging, metrics, scipy, pywt, tifffile, threadpoolctl]
    sources = {m.__name__: dict(path=str(Path(m.__file__).resolve()), sha256=sha(m.__file__)) for m in modules}
    for path in sorted(Path(phasepack.__file__).parent.glob('*.py')):
        sources['phasepack/' + path.name] = dict(path=str(path), sha256=sha(path))
    packages = {name: importlib.metadata.version(name) for name in (
        'numpy', 'scipy', 'numba', 'opencv-python', 'PyWavelets', 'tifffile', 'Pillow', 'phasepack', 'threadpoolctl')}
    return dict(python=sys.version, executable=sys.executable, executable_sha256=sha(sys.executable),
                platform=platform.platform(), machine=platform.machine(), processor=platform.processor(),
                processor_identifier=os.environ.get('PROCESSOR_IDENTIFIER'), logical_cpu_count=os.cpu_count(),
                packages=packages, runtime_sources=sources, fft_backend=tools.fft2.__module__,
                clock=dict(name='perf_counter_ns', **vars(time.get_clock_info('perf_counter'))))


def array_sha(value):
    return hashlib.sha256(value.tobytes(order='C')).hexdigest()


def preload(selected):
    loaded, records = {}, []
    root = (INPUT / 'data').resolve()
    for pair in selected:
        arrays, hashes = [], []
        for side in ('optical', 'sar'):
            path = (root / pair[side + '_relpath']).resolve()
            if not path.is_relative_to(root):
                raise ValueError('Input escapes data root')
            raw = path.read_bytes()
            if len(raw) != pair[side + '_bytes'] or zlib.crc32(raw) != int(str(pair[side + '_crc32']), 16):
                raise ValueError(f'Manifest byte/CRC mismatch: {path}')
            image = imaging.read_image(path, 'gray')
            if image.shape != (256, 256) or not np.isfinite(image).all():
                raise ValueError(f'Full released 256x256 image required: {path}')
            image.setflags(write=False)
            arrays.append(image)
            hashes.append(array_sha(image))
            records.append(dict(pair_id=pair['pair_id'], sensor=pair['sensor'], side=side, path=str(path),
                                file_sha256=hashlib.sha256(raw).hexdigest(), array_sha256=hashes[-1],
                                shape=list(image.shape), dtype=str(image.dtype), bytes=len(raw)))
        loaded[pair['pair_id']] = dict(arrays=arrays, hashes=hashes)
    return loaded, records


def schedule(selected, seed=20261217):
    rng = random.Random(seed)
    blocks = [(p, size) for p in selected for size in SIZES]
    rng.shuffle(blocks)
    events = []
    for block, (pair, size) in enumerate(blocks):
        for phase in ('warmup', 'measured'):
            for repetition in range(1, 4):
                methods = list(METHODS)
                rng.shuffle(methods)
                for rank, method in enumerate(methods):
                    profiles = ['split', 'end_to_end']
                    rng.shuffle(profiles)
                    events.append(dict(sequence=len(events), block=block, pair_id=pair['pair_id'], sensor=pair['sensor'],
                                       template_size=size, system=method, phase=phase, repetition=repetition,
                                       method_rank=rank, profile_order=profiles, offset_y=10, offset_x=10))
    return events


def compare_prediction(pair_id, size, method, measure, decoded, reference, score, rows, cols, extract):
    # Truth is used outside the S28 clock, never during timed decoding.
    scored = extract(score, rows, cols, [66, 66], size)
    estimate = scored['estimated_yx']
    current = dict(valid=bool(scored['valid']), success3=bool(scored['success3']), error_px=scored['error_px'],
                   estimated_y=estimate[0] if estimate else None, estimated_x=estimate[1] if estimate else None,
                   status=scored['status'])
    differences = []
    if decoded != dict(valid=current['valid'], estimated_yx=estimate):
        differences.append('timed_decode_vs_scoring')
    for key, value in current.items():
        old = reference[key]
        equal = bool(value == old) if value is None or old is None or isinstance(value, (str, bool)) else bool(np.isclose(value, old, rtol=0, atol=1e-12))
        if not equal:
            differences.append(key)
    return dict(pair_id=pair_id, template_size=size, system=method, measure=measure,
                matched=not differences, differences=differences, current=current,
                archived={k: reference[k] for k in current})


def bootstrap_numeric(context, arrays):
    for method in METHODS:
        context['feature_pair'](*arrays, method)
    # Both possible array layouts (contiguous tiny and strided full-image patches) are compiled before clocks.
    metrics.similarity_maps(arrays[0][:4, :4].copy(), arrays[1][:8, :8].copy(), bins=32, step=2,
                            template_range=(0, 1), search_range=(0, 1))
    for size in SIZES:
        features = (arrays[0], arrays[1])
        scores = context['joint_maps'](features, context['geometry'](size, (10, 10)))
        context['decode_joint_peaks'](scores)
    return [str(s) for s in metrics._maps_quantized.signatures]


def verify_contract():
    protocol = json.loads((STAGE / 'protocol_contract.json').read_text(encoding='utf-8'))
    required = dict(image_geometry=[256, 256], template_sizes=list(SIZES), offsets=[list(x) for x in OFFSETS],
                    search_extra=112, candidate_step=2, histogram_bins=32, scalar_measures=['MI', 'CCRE'])
    if any(protocol.get(k) != v for k, v in required.items()):
        raise ValueError('Archived geometry/protocol changed')
    return protocol


