"""Trilinear raw intensity sampling in the native level-zero voxel frame."""
from itertools import product

import numpy as np


def sample(ct, origin, p, d, offsets, valid=None):
    """Return float32 [depth, y, x] and in-bounds mask. origin is integer ZYX."""
    if ct.ndim != 3 or ct.dtype not in (np.uint8, np.uint16):
        raise ValueError('Expected 3-D uint8 or uint16 CT')
    if valid is None:
        valid = np.ones(p.shape[:2], bool)
    result = np.zeros((len(offsets), *valid.shape), np.float32)
    inside = np.empty_like(result, dtype=bool)
    for layer, depth in enumerate(offsets):
        xyz = p + d * np.float32(depth)
        base = np.floor(xyz)
        fx, fy, fz = np.moveaxis(xyz - base, -1, 0)
        x, y, z = np.moveaxis(base.astype(np.int64) - np.asarray(origin)[::-1], -1, 0)
        inside[layer] = valid.copy()
        for ix, f, size in zip((z, y, x), (fz, fy, fx), ct.shape):
            inside[layer] &= (ix >= 0) & ((ix < size-1) | ((ix == size-1) & (f == 0)))
        for a, b, c in product((0, 1), repeat=3):
            weight = (fz if c else 1-fz) * (fy if b else 1-fy) * (fx if a else 1-fx)
            zz, yy, xx = z+c, y+b, x+a
            use = (valid & (zz >= 0) & (zz < ct.shape[0]) & (yy >= 0) &
                   (yy < ct.shape[1]) & (xx >= 0) & (xx < ct.shape[2]))
            if use.all():
                result[layer] += weight * ct[zz, yy, xx]
            else:
                result[layer, use] += weight[use] * ct[zz[use], yy[use], xx[use]]
    return result, inside


def quantize(raw, dtype):
    return np.rint(raw).clip(0, np.iinfo(dtype).max).astype(dtype)
