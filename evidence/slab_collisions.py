"""Within-slab 3D query-site crowding on the existing development geometry."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from evidence import data
from evidence.methods import capped
from rayguard.grid import Grid, unit
from rayguard.guard import check, correct as guard
from rayguard.preserve import constrain, correct as preserve

DEPTH = 13.5
OFFSETS = np.arange(28, dtype=np.float32) - np.float32(DEPTH)
RADIUS = 0.25
MESHES = ('0343', '0211', '0306B')


def near_pairs(sites):
    """Distinct unordered 3D pairs, including all layer combinations."""
    xyz = sites.reshape(-1, 3).astype(np.float64)
    pairs = cKDTree(xyz).query_pairs(RADIUS, output_type='ndarray')
    diff = xyz[pairs[:,0]] - xyz[pairs[:,1]]
    return pairs[np.einsum('ij,ij->i', diff, diff) < RADIUS**2]


def coincidence(sites):
    shape = sites.shape[:-1]
    pairs = near_pairs(sites)
    i, j = pairs.T
    dz, dy, dx = (np.abs(a-b) for a,b in
                  zip(np.unravel_index(i, shape), np.unravel_index(j, shape)))
    distant = (dx > 1) | (dy > 1)
    outside = distant | (dz > 1)
    def mask(selected):
        m = np.zeros(shape, bool)
        m.flat[selected.ravel()] = True
        return m
    hit = mask(pairs)
    far = mask(pairs[distant])
    return hit, far, dict(samples=hit.size, pairs=len(pairs), sites=int(hit.sum()),
                          cross_layer_pairs=int((dz > 0).sum()),
                          outside_3d_pairs=int(outside.sum()),
                          distant_pairs=int(distant.sum()), distant_sites=int(far.sum()))


def self_check():
    # Exact threshold is excluded. Three coincident points form three
    # pairs, yet each index is counted only once as a site.
    xyz = np.zeros((3, 2, 4, 3), np.float32)
    xyz[...,0] = np.arange(24).reshape(xyz.shape[:-1])
    xyz[0,0,1,0] = .25
    xyz[0,0,3,0] = .125
    xyz[2,1,3,0] = .125
    xyz[1,1,1,0] = .125
    flat = xyz.reshape(-1,3).astype(float)
    expected = {(a,b) for a in range(len(flat)) for b in range(a+1,len(flat))
                if np.linalg.norm(flat[a]-flat[b]) < RADIUS}
    assert set(map(tuple,near_pairs(xyz))) == expected
    _, _, r = coincidence(xyz)
    assert (r['pairs'], r['sites'], r['cross_layer_pairs'],
            r['outside_3d_pairs'], r['distant_pairs'], r['distant_sites']) == (9,5,7,7,6,5)


def fields(p, n, valid):
    yield 'bicubic', n
    yield 'guard', guard(p,n,valid,DEPTH)[0]
    proposal = capped(n, unit(gaussian_filter(n,(10,10,0))))
    yield 'gaussian_revert', constrain(p,n,valid,DEPTH,proposal,sweeps=0)[0]
    yield 'preserve', preserve(p,n,valid,DEPTH)[0]


def compare(key, index, grid, patch):
    p,n,v = grid.rays(patch['box'])
    assert v.shape == (80,80) and v.all()
    reference = {}
    for method,d in fields(p,n,v):
        assert d.dtype == p.dtype == np.float32
        # Match sample.py: multiply direction by signed float32 depth,
        # add global float32 center, then promote the result for distances.
        sites = p + d * OFFSETS[:,None,None,None]
        hit, far, counts = coincidence(sites)
        flags, limits = check(p,d,v,DEPTH,intervals=True)
        now = np.stack([limits[...,int(t>0)] > abs(t) for t in OFFSETS])
        if method == 'bicubic':
            before, old = flags, now
        if method in ('bicubic','guard'):
            reference[method] = (hit,far)
        if method != 'bicubic':
            assert not (flags & ~before).any()
        if method in ('gaussian_revert','preserve'):
            assert not (old & ~now).any()
        row = dict(mesh=key, patch=index, group=patch['group'], method=method, **counts)
        for base in ('bicubic','guard'):
            for m,label in enumerate(('all','distant')):
                current = (hit,far)[m]
                previous = reference[base][m] if base in reference else None
                for status,fn in [('cleared', lambda a,b: a & ~b),
                                  ('persistent', lambda a,b: a & b),
                                  ('new', lambda a,b: ~a & b)]:
                    row[f'{label}_{status}_vs_{base}'] = (
                        int(fn(previous,current).sum()) if previous is not None else '')
        for group,mask in [('restored',~old & now), ('remaining',~old & ~now),
                           ('lost',old & ~now), ('retained',old & now)]:
            row[group] = int(mask.sum())
            row[group+'_distant'] = int((mask & far).sum())
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('csv',type=Path)
    args = parser.parse_args()
    self_check()
    selected = json.loads(Path(data.__file__).with_name('patches.json').read_text())
    rows = []
    for key in MESHES:
        source = data.SOURCES[key]
        assert source['split'] == 'dev'
        for name in ('x.tif','y.tif','z.tif','meta.json'):
            path = args.cache / source['mesh'] / name
            if not path.is_file():
                raise FileNotFoundError(path)
        grid = Grid.read(data.mesh(args.cache,key))
        for index, patch in enumerate(selected[key]['patches']):
            rows.extend(compare(key,index,grid,patch))
    with args.csv.open('w',newline='') as output:
        writer = csv.DictWriter(output,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for method in dict.fromkeys(r['method'] for r in rows):
        subset = [r for r in rows if r['group']=='bend' and r['method']==method]
        print(method, {k:sum(r[k] for r in subset) for k in (
            'samples','pairs','sites','distant_pairs','distant_sites','distant_cleared_vs_bicubic',
            'distant_persistent_vs_bicubic','distant_new_vs_bicubic')})

if __name__ == '__main__':
    main()
