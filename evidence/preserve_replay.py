"""Offline preserve-mode replay on eleven development crops and a synthetic seam.

Run as python -m evidence.preserve_replay CACHE SCRATCH from a built source
tree with a populated development cache. Each rendering path uses a fresh
worker. Compare raw .npy member bytes, decoded TIFFs, masks and summaries.
The ZIP metadata and file order can differ. Missing CT inputs fail locally.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import tifffile

from . import crops
from .data import SOURCES
from .stream_benchmark import decoded_hash, _peak_bytes
from .stream_validate import local
from rayguard.grid import Grid
from rayguard.render import render
from rayguard.stream import render_stream
from rayguard.guard import check
from rayguard.sample import sample, quantize


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def fixtures(cache, synthetic=False):
    if synthetic:
        y, x = np.indices((24,24))
        z = 39 + 14*np.exp(-.5*(x-16)**2) + 3*np.sin(.25*y)
        grid = Grid(np.stack((10*x+18,10*y+20,z), -1), (.1,.1))
        k, j, i = np.ogrid[:85,:270,:270]
        ct = (i*79 + k*347 + j*31 + 11).astype('u2')
        yield 'synthetic', grid, (0,0,209,197), ct, (0,0,0)
        return
    patches = json.loads(Path(__file__).with_name('patches.json').read_text())
    with patch.object(crops, 'fetch', local):
        for sample, count in (('0343',5),('0211',5),('0306B',1)):
            mesh = SOURCES[sample]['mesh']
            for name in ('x.tif', 'y.tif', 'z.tif', 'meta.json'):
                local(cache, mesh+name)
            grid = Grid.read(cache / mesh)
            for idx, meta in enumerate(patches[sample]['patches'][:count]):
                box = meta['box']
                ct, origin = crops.crop(cache, sample, grid, box)
                yield f'{sample}-{idx}', grid, box, ct, origin


def worker(args):
    mode = args.worker
    opts = dict(tile_step=40, mode='guard' if mode == 'guard' else 'preserve')
    run = render_stream if mode == 'stream' else render
    out = args.stage / mode
    out.mkdir()
    start = perf_counter()
    metrics = {}
    for i, (tag, grid, box, ct, origin) in enumerate(fixtures(args.cache)):
        run(grid, ct, box, out/tag, origin=origin, **opts)
        if i == 9:
            metrics['original_ten_peak_bytes'] = _peak_bytes()
    metrics.update(real_peak_bytes=_peak_bytes(), real_seconds=round(perf_counter()-start,3))
    for tag, grid, box, ct, origin in fixtures(args.cache, synthetic=True):
        run(grid, ct, box, out/tag, origin=origin, **opts)
    metrics['total_peak_bytes'] = _peak_bytes()
    return metrics


def bitwise(lhs, rhs, what):
    require(lhs.shape == rhs.shape and lhs.dtype == rhs.dtype and lhs.tobytes()==rhs.tobytes(), what)


def halo_rejects(p,n,d,v,depth):
    count, core_count = 0,0
    h,w = v.shape
    for y in range(0,h,160):
        for x in range(0,w,160):
            window = np.s_[max(0,y-1):y+161, max(0,x-1):x+161]
            i,j = int(y>0),int(x>0)
            core = np.s_[i:i+min(160,h-y),j:j+min(160,w-x)]
            prior = check(p[window],n[window],v[window],depth,True)[1]
            post = check(p[window],d[window],v[window],depth,True)[1]
            bad = (post < prior) & (post <= depth)
            count += int(bad.sum())
            core_count += int(bad[core].sum())
    require(core_count == 0, 'Owned pixels lost coverage')
    return count


def validate(stage, tag, grid, box, ct, origin):
    a,b,c = (stage/k/tag for k in ('memory','stream','guard'))
    memory, stream, guard = (json.loads((d/'render.json').read_text()) for d in (a,b,c))
    require(memory == stream and memory['mode']=='preserve' and memory['tile_step']==40, tag+' summary')
    require(memory['lock_border'] and not memory['positive_offsets_lost'], tag+' options')
    archive = 'geometry.npz'
    with ZipFile(a/archive) as left, ZipFile(b/archive) as right:
        require(set(left.namelist()) == set(right.namelist()) and len(left.namelist())==9, tag+' NPZ names')
        for key in left.namelist():
            require(left.read(key)==right.read(key), tag+' raw NPY member '+key)
    file_equal = (a/archive).read_bytes()==(b/archive).read_bytes()
    with np.load(a/archive) as u, np.load(b/archive) as v:
        for k in u.files:
            bitwise(u[k],v[k],tag+' '+k)
        p,n,d,valid,offsets = (u[k] for k in ('xyz','original','direction','valid','offsets'))
        prior,after = u['prior_limits'],u['limits']
        before_bits,after_bits = u['before'],u['after']
    for expected, exported in zip(grid.rays(box), (p,n,valid)):
        bitwise(expected, exported, tag+' centers/initial rays/support')
    depth = float(max(abs(offsets)))
    require(depth==13.5 and valid.all(),tag+' full geometry')
    for field,bits,limits in ((n,before_bits,prior),(d,after_bits,after)):
        expected, actual = check(p,field,valid,depth,True)
        bitwise(expected, bits, tag+' recalc flags')
        bitwise(actual, limits, tag+' recalc limits')
    require(not np.any(after_bits & ~before_bits),tag+' new triangle')
    require(not np.any((after < prior) & (after <= depth)),tag+' contracted limits')
    for axis in (0,1):
        bitwise(np.take(n,range(0,valid.shape[axis],40),axis),
                np.take(d,range(0,valid.shape[axis],40),axis),tag+' locked seam')
    files = sorted(f.relative_to(a) for f in a.rglob('*.tif'))
    require(len(files)==29,tag+' 28 layers plus status')
    tiff_match = True
    for name in files:
        bitwise(tifffile.imread(a/name),tifffile.imread(b/name),tag+str(name))
        tiff_match &= (a/name).read_bytes()==(b/name).read_bytes()
    status = tifffile.imread(b/'status.tif')
    raw,inside = sample(ct,origin,p,d,offsets,valid)
    _,inside0 = sample(ct,origin,p,n,offsets,valid)
    stacked = np.stack([tifffile.imread(path) for path in sorted((b/'layers').glob('*.tif'))])
    bitwise(stacked,quantize(raw,ct.dtype),tag+' direct full CT sampling')
    before_positive = np.stack([prior[...,int(t>=0)] > abs(t) for t in offsets])
    positive = np.stack([after[...,int(t>=0)] > abs(t) for t in offsets])
    bitwise(status,inside.astype('u1') + 2*(inside & positive).astype('u1'),tag+' mask')
    gained = int(np.count_nonzero(positive & ~before_positive))
    lost = int(np.count_nonzero(before_positive & ~positive))
    require(gained == stream['positive_offsets_gained'] and lost == 0,tag+' gain/loss')
    require(not stream['new_triangle_sites'] and not stream['outside_samples'],tag+' coverage or new failures')
    require(inside0.all() and inside.all() and int(inside.sum()) == stream['supported_samples'],tag+' OOB')
    if tag=='synthetic':
        require(np.any(before_bits[159:161,159:161]), 'Missing bend at four-way junction')
    return dict(case=tag, box=box, raw_npy_members_matched=9, raw_zip_equal=file_equal,
                decoded_TIFFs_matched=len(files), raw_tiffs_equal=tiff_match,
                digest=decoded_hash(b), before=stream['before_cells'], after=stream['after_cells'],
                new_sites=stream['new_triangle_sites'], changed_rays=stream['changed_rays'],
                prior_positive=int(before_positive.sum()), final_positive=int(positive.sum()),
                gained=gained, lost=lost, guard_gained=guard['positive_offsets_gained'],
                guard_lost=guard['positive_offsets_lost'], guard_after=guard['after_cells'],
                ct_supported=int(inside.sum()), ct_outside=int((~inside).sum()),
                prior_ct_outside=int((~inside0).sum()), old_halo_rejects=halo_rejects(p,n,d,valid,depth))


def run(args):
    env = {**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    with TemporaryDirectory(dir=args.scratch) as name:
        stage = Path(name)
        metrics = {}
        for mode in ('memory','stream','guard'):
            cmd = [sys.executable, '-m', 'evidence.preserve_replay', str(args.cache),
                   str(args.scratch), '--worker', mode, '--stage', str(stage)]
            metrics[mode] = json.loads(subprocess.check_output(cmd,env=env))
        results = [validate(stage,*f) for synthetic in (False,True)
                   for f in fixtures(args.cache,synthetic)]
    fields = ('before','after','new_sites','changed_rays','prior_positive','final_positive','gained','lost',
              'guard_gained','guard_lost','guard_after','ct_supported','ct_outside','prior_ct_outside','old_halo_rejects')
    totals = {name:{key:sum(x[key] for x in results[:count]) for key in fields}
              for name,count in [('original_ten',10), ('all_real',11)]}
    require(len(results)==12, 'Expected eleven real crops and one synthetic case')
    return dict(tile_step=40, layers=28, metrics=metrics, totals=totals, results=results)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cache', type=Path, help='populated development crop cache')
    ap.add_argument('scratch', type=Path, help='local working directory for temporary exports')
    ap.add_argument('--worker', choices=['memory','stream','guard'], help=argparse.SUPPRESS)
    ap.add_argument('--stage', type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    args.scratch.mkdir(exist_ok=True, parents=True)
    print(json.dumps(worker(args) if args.worker else run(args), indent=2))


if __name__ == '__main__':
    main()
