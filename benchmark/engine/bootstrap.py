"""Configure every writable runtime path before importing numerical dependencies."""
import os
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
STAGE = ENGINE.parent
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for name in ('tmp', 'cache/numba', 'cache/matplotlib', 'cache/xdg'):
    (ENGINE / name).mkdir(parents=True, exist_ok=True)
for key in ('TMP', 'TEMP', 'TMPDIR'):
    os.environ[key] = str(ENGINE / 'tmp')
os.environ['SQLITE_TMPDIR'] = str(ENGINE / 'tmp')
os.environ['NUMBA_CACHE_DIR'] = str(ENGINE / 'cache/numba')
os.environ['MPLCONFIGDIR'] = str(ENGINE / 'cache/matplotlib')
os.environ['XDG_CACHE_HOME'] = str(ENGINE / 'cache/xdg')
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
            'BLIS_NUM_THREADS', 'GOTO_NUM_THREADS', 'OMP_THREAD_LIMIT'):
    os.environ[key] = '1'
os.environ.update(OMP_DYNAMIC='FALSE', MKL_DYNAMIC='FALSE')
import tempfile
tempfile.tempdir = str(ENGINE / 'tmp')


def output_path(path):
    """Resolve symlinks/junctions before checking the write boundary."""
    path = Path(path).resolve()
    if path == ENGINE or not path.is_relative_to(ENGINE):
        raise ValueError(f'Output must be strictly under {ENGINE}: {path}')
    return path
