"""Reproduce an independent QA stress test of patch joins."""
import argparse
import json
from pathlib import Path

import numpy as np

from rayguard.grid import Grid
from rayguard.guard import check, correct
from rayguard.tiles import tiled
from .data import mesh, SOURCES


def seam(g, box):
    p,n,v = g.rays(box)
    uncut, before = correct(p,n,v,13.5)
    split = np.empty_like(uncut)
    for x in (0,40):
        r = np.s_[:,x:x+40]
        split[r] = correct(p[r],n[r],v[r],13.5)[0]
    one = np.empty_like(uncut)
    for x in (0,40):
        r = np.s_[:,x:x+41]
        one[r] = correct(p[r],n[r],v[r],13.5,lock_border=True)[0]
    quad, _ = tiled(p,n,v,13.5,40)
    _, lim0 = check(p,n,v,13.5,True)
    _, lim1 = check(p,uncut,v,13.5,True)
    depth = np.arange(28)-13.5
    def usable(lim):
        return lim[..., (depth>=0).astype(int)] > np.abs(depth)
    a,b = usable(lim0),usable(lim1)
    counts = dict(single=dict(offsets_gained=int((b & ~a).sum()),
                              offsets_lost=int((a & ~b).sum()),
                              rays_lost=int((a.all(-1) & ~b.all(-1)).sum())))
    for label, field in [('naive',split),('shared',one),('four',quad)]:
        after, limits = check(p,field,v,13.5,intervals=True)
        triangles = sum(int(np.count_nonzero((after & ~before) & (1<<m))) for m in range(4))
        counts[label] = dict(new_triangles=triangles, new_sites=int(np.count_nonzero(after & ~before)),
                             new_cells=int(np.count_nonzero((after!=0) & (before==0))),
                             affected=int(np.count_nonzero(after)),
                             max_tip_vs_single=float(np.linalg.norm(field-uncut,axis=-1).max()*13.5))
        if label != 'naive':
            assert counts[label]['new_sites'] == 0
    return counts


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cache', type=Path)
    args = ap.parse_args()
    rows = {}
    for k, source in SOURCES.items():
        if source['split'] == 'test':
            g = Grid.read(mesh(args.cache,k))
            for j, patch in enumerate(json.loads((args.cache / (k+'.json')).read_text())['patches']):
                if patch['group']=='bend':
                    rows[f'{k}-{j}'] = seam(g, patch['box'])
    print({k:sum(s['single'][k] for s in rows.values()) for k in ['offsets_lost','offsets_gained','rays_lost']})
    for key in ['naive','shared','four']:
        print(key, sum(s[key]['new_triangles'] for s in rows.values()),sum(s[key]['new_sites'] for s in rows.values()),
              sum(s[key]['new_cells'] for s in rows.values()),
              max(s[key]['max_tip_vs_single'] for s in rows.values()))
    (args.cache/'seams.json').write_text(json.dumps(rows,indent=2)+'\n')
