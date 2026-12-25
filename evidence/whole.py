"""Whole-grid comparisons. Account for the seam by sharing a fixed row and column."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import gaussian_filter

from .data import mesh
from .methods import capped
from rayguard.grid import Grid, unit
from rayguard.guard import check, correct


def whole(g):
    width, height = g.size
    stats = defaultdict(lambda: defaultdict(int))
    for y in range(0, height-1, 640):
        for x in range(0, width-1, 640):
            w, h = min(641, width-x), min(641, height-y)
            box = (x, y, w, h)
            # Supply all the filter context, including across tile boundaries.
            ox, oy = max(x-40, 0), max(y-40, 0)
            outer = (ox, oy, min(x+w+40, width)-ox, min(y+h+40, height)-oy)
            cut = np.s_[y-oy:y-oy+h, x-ox:x-ox+w]
            big, field, mask = g.rays(outer)
            p, n, v = big[cut], field[cut], mask[cut]
            if not v.any():
                continue
            q, d, ok = g.rays(box, 'linear')
            if not np.array_equal(v, ok):
                raise ValueError('Support differs')
            guarded, before = correct(p, n, v, 13.5, lock_border=True)
            smooth = capped(n, unit(gaussian_filter(field,(10,10,0))[cut]))
            # Deduplicate the shared row and column for pixel counts.
            keep = v.copy()
            if x:
                keep[:, 0] = False
            if y:
                keep[0] = False
            for name, center, rays in [('bicubic', p, n), ('guard', p, guarded),
                                       ('linear', q, d), ('gauss10', p, smooth)]:
                stat = stats[name]
                flags = before if name == 'bicubic' else check(center, rays, v, 13.5)[0]
                stat['pixels'] += int(keep.sum())
                stat['fold_cells'] += int(np.count_nonzero(flags))
                stat['new_cells'] += int(np.count_nonzero((flags != 0) & (before == 0)))
                stat['new_triangle_sites'] += int(np.count_nonzero(flags & ~before))
                if name == 'guard':
                    assert not np.any(flags & ~before)
                if name == 'bicubic' or not keep.any():
                    continue
                angle = np.rad2deg(2*np.arcsin(np.clip(np.linalg.norm((rays-n)[keep], axis=-1)/2,0,1)))
                stat['degrees_sum'] += float(angle.sum(dtype=float))
                stat['degrees_max'] = max(stat['degrees_max'], float(angle.max()))
                stat['above10'] += int((angle > 10).sum())
                stat['unchanged'] += int((angle == 0).sum())
                if name == 'linear':
                    distance = np.linalg.norm((center-p)[keep], axis=-1)
                    stat['shift_max'] = max(stat['shift_max'], float(distance.max()))
                    stat['shift_sum'] += float(distance.sum(dtype=float))
        print(y, stats['bicubic']['pixels'], stats['bicubic']['fold_cells'], stats['guard']['fold_cells'], flush=True)
    return stats


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cache', type=Path)
    ap.add_argument('keys', nargs='+')
    args = ap.parse_args()
    for k in args.keys:
        start = time.monotonic()
        print(k, flush=True)
        report = whole(Grid.read(mesh(args.cache, k)))
        (args.cache / ('whole-' + k + '.json')).write_text(json.dumps(report, indent=2))
        print(k, round(time.monotonic()-start, 1), dict(report), flush=True)
