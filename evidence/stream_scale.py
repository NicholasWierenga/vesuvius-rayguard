"""Synthetic scale check for preserve mode. Run on a local 64-bit system."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile


def verify(out, size, ct, info):
    """Separate post-render audit. This intentionally loads full geometry."""
    import numpy as np
    import tifffile
    from rayguard.guard import check
    from rayguard.sample import sample, quantize

    code = hashlib.sha256()

    def add(data):
        code.update(str((data.shape, data.dtype.str)).encode())
        code.update(memoryview(np.ascontiguousarray(data)).cast('B'))

    with np.load(out/'geometry.npz') as source:
        g = {}
        for k in sorted(source.files):
            code.update(k.encode())
            g[k] = source[k]
            add(g[k])
    if not g['valid'].all() or len(g['offsets']) != 28:
        raise RuntimeError('Unexpected phantom support or depth count')
    for k, bits, lim in (('original','before','prior_limits'),('direction','after','limits')):
        flags, limits = check(g['xyz'], g[k], g['valid'], 13.5, intervals=True)
        if not np.array_equal(flags, g[bits]) or not np.array_equal(limits, g[lim]):
            raise RuntimeError('Reassembled flags or intervals differ')
        del flags, limits
    prior, final = g['prior_limits'], g['limits']
    if np.any(g['after'] & ~g['before']) or np.any((final < prior) & (final <= 13.5)):
        raise RuntimeError('New failing triangle or contracted signed interval')
    gained = positive = 0
    with tifffile.TiffFile(out/'status.tif') as tif:
        if len(tif.pages) != 28:
            raise RuntimeError('Wrong physical page count')
        for page, t in zip(tif.pages, g['offsets']):
            status = page.asarray()
            add(status)
            k = int(t >= 0)
            good = final[...,k] > abs(t)
            positive += int(good.sum())
            gained += int(np.count_nonzero(good & ~(prior[...,k] > abs(t))))
            if not np.array_equal(status, 1 + 2*good.astype('u1')):
                raise RuntimeError('Status mismatch or out-of-volume samples')
    if (positive != info['locally_positive_samples'] or gained != info['positive_offsets_gained']
            or info['positive_offsets_lost'] or info['new_triangle_sites']
            or info['outside_samples'] or info['supported_samples'] != size*size*28):
        raise RuntimeError('Wrong counts')

    # Direct sample checks on each read- and solve-seam intersection and its
    # immediate neighbors, at the bend, and at the four exterior corners.
    sites = sorted({0,size-1} | {j + d for stride in (160,256) for j in range(stride,size,stride)
                                for d in (-1,0,1) if j+d < size}
                   | set(range(size//2-15, size//2+16, 3)))
    loc = np.ix_(sites, sites)
    raw, inside = sample(ct, (0,0,0), g['xyz'][loc], g['direction'][loc], g['offsets'])
    expected = quantize(raw, ct.dtype)
    files = sorted((out/'layers').glob('*.tif'))
    if len(files) != 28 or not inside.all():
        raise RuntimeError('Missing layer or invalid direct sample')
    for k, path in enumerate(files):
        layer = tifffile.imread(path)
        add(layer)
        if not np.array_equal(layer[loc], expected[k]):
            raise RuntimeError('Unexpected CT value at a junction')
    return dict(decoded_sha256=code.hexdigest(), checked_ct_samples=int(expected.size),
                checked_status_samples=28*size*size, checked_geometry_pixels=size*size)


def worker(scratch, size, method):
    from .stream_benchmark import _peak_bytes, phantom
    from rayguard.render import render
    from rayguard.stream import render_stream

    grid, ct = phantom(size)
    stream = method == 'stream'
    with TemporaryDirectory(dir=scratch) as folder:
        out = Path(folder)/'result'
        start = time.perf_counter()
        info = (render_stream if stream else render)(
            grid,ct,(0,0,size,size),out,mode='preserve',layers=28,step=1.,tile_step=256)
        elapsed, peak = time.perf_counter()-start, _peak_bytes()
        start = time.perf_counter()
        stats = verify(out,size,ct,info)
        audit_elapsed, audit_peak = time.perf_counter()-start, _peak_bytes()
        # Every scratch file is archived verbatim and remains present when the
        # final directory is renamed. Count logical bytes, not filesystem blocks.
        with ZipFile(out/'geometry.npz') as archive:
            temporary = sum(i.file_size for i in archive.infolist()) if stream else 0
        final = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
        return dict(size=size, method=method, seconds=round(elapsed,3), peak_bytes=peak,
                    extra_geometry_files_bytes=temporary, output_bytes=final,
                    peak_logical_disk_bytes=temporary+final, verification_seconds=round(audit_elapsed,3),
                    peak_including_verification_bytes=audit_peak, info=info, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scratch', type=Path)
    parser.add_argument('--worker',choices=['stream','memory'],help=argparse.SUPPRESS)
    parser.add_argument('--size',type=int,help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.scratch.mkdir(exist_ok=True,parents=True)
    if args.worker:
        print(json.dumps(worker(args.scratch,args.size,args.worker)))
        return
    env = {**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    runs = []
    for size, method in ((512,'memory'),(512,'stream'),(1536,'stream'),(2050,'stream')):
        cmd = [sys.executable, '-m', 'evidence.stream_scale', str(args.scratch),
               '--worker',method,'--size',str(size)]
        entry = json.loads(subprocess.check_output(cmd,env=env))
        runs.append(entry)
        print(f"{method} {size}: {entry['seconds']} s, {entry['peak_bytes']} peak bytes",
              file=sys.stderr,flush=True)
        if len(runs)==2 and any(runs[0][key]!=entry[key] for key in ('decoded_sha256','info')):
            raise RuntimeError('512 paired outputs differ')
    print(json.dumps(dict(layers=28,stride=256,mode='preserve',runs=runs), indent=2))


if __name__ == '__main__':
    main()
