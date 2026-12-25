"""Choose fixed 80x80 patches using only baseline geometry."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter

from .data import mesh, SOURCES
from rayguard.grid import Grid
from rayguard.guard import check


def select(grid):
    # Sliding 40-pixel core on a 40-pixel grid. Score all cells by their
    # top left pixel. No corrected or alternative rays enter this step.
    width, height = grid.size
    valid = np.zeros((height, width), bool)
    risk = np.zeros_like(valid)
    for y in range(0, height, 640):
        for x in range(0, width, 640):
            w, h = min(width-x, 641), min(height-y, 641)
            p, d, v = grid.rays((x, y, w, h))
            valid[y:y+h, x:x+w] = v
            if v.any():
                risk[y:y+h, x:x+w] |= check(p, d, v, 13.5)[0] != 0
    ny, nx = height//40-1, width//40-1
    ok = minimum_filter(valid, size=80, mode='constant')[40:40*ny+1:40, 40:40*nx+1:40]
    def counts(a):
        return a.reshape(ny, 40, nx, 40).sum((1, 3))
    score = counts(risk[20:20+40*ny, 20:20+40*nx])
    yy, xx = np.mgrid[40:40*ny+1:40, 40:40*nx+1:40]
    chosen = []
    for quantile in (1, .90, .75, .50):
        candidates = ok & (score > 0)
        if not candidates.any():
            break
        n = np.quantile(score[candidates], quantile, method='nearest')
        r, c = np.argwhere(candidates & (score == n))[0]
        x, y = int(xx[r,c]), int(yy[r,c])
        chosen.append(dict(group='bend', q=quantile, count=int(n), box=[x-40, y-40, 80, 80]))
        ok &= (np.abs(xx-x) >= 120) | (np.abs(yy-y) >= 120)
    # Control must be clear over all 80x80, including the rim.
    clear = minimum_filter(~risk, size=80, mode='constant')[40:40*ny+1:40, 40:40*nx+1:40]
    dist = (xx-width/2)**2 + (yy-height/2)**2
    if (ok & clear).any():
        r, c = np.unravel_index(np.argmin(np.where(ok & clear, dist, np.inf)), ok.shape)
        chosen.append(dict(group='control', count=0, box=[int(xx[r,c])-40, int(yy[r,c])-40, 80, 80]))
    return dict(size=grid.size, valid=int(valid.sum()), affected_cells=int(risk.sum()), patches=chosen)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cache', type=Path)
    ap.add_argument('split', choices=['dev', 'test'])
    args = ap.parse_args()
    for k, source in SOURCES.items():
        if source['split'] != args.split:
            continue
        grid = Grid.read(mesh(args.cache, k))
        print(k, grid.size, flush=True)
        info = select(grid)
        print(info, flush=True)
        (args.cache / (k + '.json')).write_text(json.dumps(info, indent=2))
