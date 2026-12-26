"""Measure tiled guard rendering in isolated processes and compare decoded arrays.

Uses a synthetic uint16 ramp viewed as a virtual CT. No downloads.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import tifffile

from rayguard.grid import Grid
from rayguard.render import render
from rayguard.stream import render_stream


def _peak_bytes():
    if os.name == 'nt':
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_uint32), ('faults', ctypes.c_uint32)] + [
                (f'v{k}', ctypes.c_size_t) for k in range(8)]
        counters = ProcessMemoryCounters()
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        get = k32.K32GetProcessMemoryInfo
        get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        if not get(-1, ctypes.byref(counters), ctypes.sizeof(counters)):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.v0
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)


def phantom(size):
    """A localized bend plus clean areas. No dense CT allocation."""
    n = (size+9)//10 + 2
    y, x = np.indices((n, n))
    z = 39 + 14*np.exp(-.5*(x-n//2)**2) + 3*np.sin(.25*y)
    grid = Grid(np.stack((10*x+18, 10*y+20, z), -1), (.1,.1))
    k, i = np.ogrid[:96,:size+50]
    ramp = (i*79 + k*347 + 11).astype('u2')
    ct = np.broadcast_to(ramp[:,None,:], (96,size+50,size+50))
    return grid, ct


def decoded_hash(out):
    code = hashlib.sha256()

    def add(data):
        code.update(str((data.shape, data.dtype.str)).encode())
        code.update(memoryview(np.ascontiguousarray(data)).cast('B'))

    with np.load(out/'geometry.npz') as g:
        for key in sorted(g.files):
            code.update(key.encode())
            add(g[key])
    with tifffile.TiffFile(out/'status.tif') as f:
        for page in f.pages:
            add(page.asarray())
    for layer in sorted((out/'layers').glob('*.tif')):
        add(tifffile.imread(layer))
    return code.hexdigest()


def bench(args):
    grid, ct = phantom(args.size)
    with TemporaryDirectory(dir=args.scratch) as temp:
        out = Path(temp)/'result'
        start = time.perf_counter()
        info = (render if args.worker == 'memory' else render_stream)(
            grid, ct, (0,0,args.size,args.size), out, tile_step=args.tile_step, layers=args.layers, step=args.step, mode=args.mode)
        elapsed = time.perf_counter() - start
        # Capture the high water mark BEFORE reading outputs for the hash.
        return dict(method=args.worker, seconds=round(elapsed,3), peak_bytes=_peak_bytes(),
                    bytes_written=sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),
                    info=info, decoded_sha256=decoded_hash(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('scratch', type=Path)
    ap.add_argument('--size', type=int, default=1024)
    ap.add_argument('--layers', type=int, default=28)
    ap.add_argument('--step', type=float, default=1.)
    ap.add_argument('--tile-step', type=int, default=256)
    ap.add_argument('--mode', choices=['guard','preserve'],default='guard')
    ap.add_argument('--stream-only', action='store_true')
    ap.add_argument('--worker', choices=['memory','stream'], help=argparse.SUPPRESS)
    args = ap.parse_args()
    args.scratch.mkdir(exist_ok=True, parents=True)
    if args.worker:
        print(json.dumps(bench(args)))
        return
    runs = {}
    env = {**os.environ, 'OPENBLAS_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1', 'OMP_NUM_THREADS':'1'}
    for mode in (['stream'] if args.stream_only else ['memory','stream']):
        cmd = [sys.executable,'-m','evidence.stream_benchmark',*sys.argv[1:],'--worker',mode]
        runs[mode] = json.loads(subprocess.check_output(cmd, env=env))
    if not args.stream_only:
        for key in ('info','decoded_sha256'):
            if runs['memory'][key] != runs['stream'][key]:
                raise RuntimeError(f'{key} differs between renders')
    print(json.dumps(runs, indent=2))


if __name__ == '__main__':
    main()
