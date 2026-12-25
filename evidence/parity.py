"""Optional detailed native harness comparison across boundaries and CT rounding."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from .benchmark import DEPTHS, prepare
from .data import SOURCES, mesh
from .native import oracle
from rayguard.grid import Grid


def geometry(g):
    xyz = np.where(g.ok[...,None],g.p,-1)
    boxes = [(g.size[0]//2-128,g.size[1]//2-128,256,256), (0,0,512,512)]
    i,j = np.nonzero(g.ok & ~np.roll(g.ok,1,axis=0))
    for r,c in list(zip(i,j))[::max(1,len(i)//10)]:
        boxes.append((np.clip(c*20-64,0,g.size[0]-128),np.clip(r*20-64,0,g.size[1]-128),128,128))
    for mode in ['bicubic','linear']:
        supported = rejected = 0
        errors = []
        for box in boxes:
            p,n,v = g.rays(box,mode)
            b,m = oracle.raster(xyz,(.05,.05),box,mode)
            np.testing.assert_array_equal(np.isfinite(b).all(-1), v)
            if v.any():
                errors.append([np.linalg.norm(a[v]-d[v],axis=-1).max() for a,d in [(p,b),(n,m)]])
            supported += int(v.sum())
            rejected += int((~v).sum())
        print(mode, supported, rejected, np.max(errors,axis=0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cache', type=Path)
    args = ap.parse_args()
    rounding = {}
    for key, src in SOURCES.items():
        g = Grid.read(mesh(args.cache,key))
        print(key, flush=True)
        if src['split'] == 'dev':
            geometry(g)
            continue
        for patch in json.loads((args.cache/(key+'.json')).read_text())['patches']:
            vol, ref, _, samples, _ = prepare(args.cache,key,patch,g)
            origin = g.rays(patch['box'])[0][0,0] - ref[0,0]
            for name,(p,n,s) in samples.items():
                # Reproduce the float32 global voxel address, then use independent
                # float64 interpolation at that address with SciPy.
                points = (p+origin).astype('f') + n*DEPTHS.astype('f')[:,None,None,None]
                coords = np.moveaxis((points-origin)[...,::-1],-1,0)
                raw = map_coordinates(vol.astype(float), coords, order=1, prefilter=False)
                error = np.abs(raw-s)
                stat = rounding.setdefault(name, dict(size=0, above_half=0, max_error=0.))
                stat['size'] += int(error.size)
                stat['above_half'] += int((error>.5).sum())
                stat['max_error'] = max(stat['max_error'],float(error.max()))
    print(json.dumps(rounding, indent=2))


if __name__ == '__main__':
    main()
