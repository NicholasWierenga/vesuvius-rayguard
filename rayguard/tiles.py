"""Partition by cells, then re-evaluate the joined geometry including both sides of seams."""
import numpy as np

from .guard import check, correct


def tiled(p, n, valid, depth, step, solver=correct):
    """Correct (step+1)-pixel tiles at stride step. Neighbors share locked edges."""
    if step < 2:
        raise ValueError('Tile step must be >= 2')
    h, w = valid.shape
    out = np.array(n, dtype='f', copy=True)
    before = check(p, n, valid, depth)[0]
    for y in range(0, h-1, step):
        for x in range(0, w-1, step):
            region = np.s_[y:y+step+1, x:x+step+1]
            field, _ = solver(p[region], n[region], valid[region], depth, lock_border=True)
            if not (np.array_equal(field[[0,-1]], out[region][[0,-1]]) and
                    np.array_equal(field[:,[0,-1]], out[region][:,[0,-1]])):
                raise RuntimeError('Locked seam mismatch')
            out[region] = field
    return out, before
