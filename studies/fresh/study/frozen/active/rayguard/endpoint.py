"""Endpoint diagnostics on actual float32 CT query coordinates."""
import numpy as np


def rounded_endpoint_flags(xyz, direction, offsets, valid=None):
    """Return (2,H,W) uint8 cell bits for the low and high signed offsets.

    Geometry keys match geometry.npz. Both signs use increasing signed depth,
    independent of TIFF order. The last row and column are zero padding.
    An orientation warning here is about the one-sided finite difference
    between sampled layers. It is distinct from the continuous ray check.
    """
    p, d, t = (np.asarray(a, dtype='f4') for a in (xyz, direction, offsets))
    if p.ndim != 3 or p.shape[-1] != 3 or p.shape != d.shape:
        raise ValueError('Expected matching H,W,3 fields')
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.unique(t).size != t.size:
        raise ValueError('Expected at least two distinct finite offsets')
    t = np.sort(t)
    h, w = p.shape[:2]
    ok = np.ones((h, w), bool) if valid is None else np.asarray(valid, bool)
    if ok.shape != (h, w):
        raise ValueError('Validity shape mismatch')
    out = np.zeros((2, h, w), 'u1')
    at = ((0, 0), (0, 1), (1, 1), (1, 0))
    for y in range(0, h-1, 160):
        for x in range(0, w-1, 160):
            a, b = min(h-1-y, 160), min(w-1-x, 160)
            region = np.s_[y:y+a+1, x:x+b+1]
            slices = [np.s_[i:i+a, j:j+b] for i, j in at]
            for side, (tip, prev) in enumerate(((t[0], t[1]), (t[-1], t[-2]))):
                q = (p[region] + tip*d[region]).astype(float)
                u = (p[region] + prev*d[region]).astype(float)
                r = (q-u)/(float(tip)-float(prev))
                for m, i in enumerate(slices):
                    j, k = slices[(m+1) % 4], slices[m-1]
                    f, g = q[j]-q[i], q[k]-q[i]
                    good = ok[region][i] & ok[region][j] & ok[region][k]
                    warn = np.zeros_like(good)
                    for corner in (i, j, k):
                        warn |= np.linalg.det(np.stack((f, g, r[corner]), -1)) <= 0
                    out[side, y:y+a, x:x+b] |= (good & warn).astype('u1') << m
    return out
