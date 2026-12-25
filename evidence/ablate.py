"""Exploratory post-holdout ablation. Give the simple alternatives the same rejection rule."""
import argparse
import json
from pathlib import Path

import numpy as np

from .benchmark import DEPTHS, geometry, prepare
from .crops import crop
from .ct_validation import evaluate
from .data import SOURCES, mesh
from scipy.ndimage import distance_transform_edt
from rayguard.grid import Grid, unit
from rayguard.guard import check
from rayguard.sample import quantize, sample


def reject(p, n, candidate, flags, v, simultaneous=False):
    # Same reset rule as the main kernel, in the same order.
    d = candidate.copy()
    offsets = ((0,0),(0,1),(1,1),(1,0))
    while True:
        new = check(p, d, v, 13.5)[0] & ~flags
        if not new.any():
            return d
        if simultaneous:
            for m in range(4):
                i,j = np.nonzero(new & (1<<m))
                for k in [m, (m+1)%4, m-1]:
                    y,x = offsets[k]
                    d[i+y,j+x] = n[i+y,j+x]
            continue
        # Refresh local scores because earlier resets can change the next cell.
        for i,j in zip(*np.nonzero(new)):
            region = np.s_[i:i+2,j:j+2]
            for k in range(4):
                if flags[i,j] & (1<<k):
                    continue
                if check(p[region], d[region], v[region], 13.5)[0][0,0] & (1<<k):
                    for m in [k, (k+1)%4, k-1]:
                        y,x = offsets[m]
                        d[i+y,j+x] = n[i+y,j+x]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cache', type=Path)
    args = ap.parse_args()
    report = []
    for key, source in SOURCES.items():
        if source['split'] != 'test':
            continue
        grid = Grid.read(mesh(args.cache, key))
        for j, patch in enumerate(json.loads((args.cache / (key+'.json')).read_text())['patches']):
            if patch['group'] != 'bend':
                continue
            vol, ref, core, samples, rec = prepare(args.cache, key, patch, grid)
            p, n, v = grid.rays(patch['box'])
            o = (p[0,0]-ref[0,0])[::-1].astype(int)
            methods = {}
            flags = check(p, n, v, 13.5)[0]
            record = dict(key=key, patch=j)
            for name in ['gauss10','vertex','gauss10_simultaneous','gauss10_fade_simultaneous']:
                candidate = samples[name.split('_')[0]][1]
                if 'fade' in name:
                    w = np.clip(2-2*distance_transform_edt(flags == 0)/24,0,1)
                    updated = n.copy()
                    use = w>0
                    updated[use] = unit(n[use] + (candidate[use]-n[use])*w[use,None])
                    candidate = updated
                d = reject(p, n, candidate, flags, v, name.endswith('simultaneous'))
                raw, ok = sample(vol, o, p, d, DEPTHS)
                assert ok.all()
                stack = quantize(raw, vol.dtype)
                methods[name] = ref,d,stack
                geo = geometry(p,d,p,n,stack,samples['bicubic'][2],core,flags)
                assert geo['new_triangle_sites'] == 0
                record[name] = dict(cells=geo['cells'],core_cells=geo['core_cells'])
            scores = evaluate(vol,ref,DEPTHS,methods,core)
            for name in methods:
                record[name]['mae'] = scores['methods'][name]['all']['mae']
            print(record, flush=True)
            report.append(record)
    (args.cache / 'ablate.json').write_text(json.dumps(report,indent=2)+'\n')
