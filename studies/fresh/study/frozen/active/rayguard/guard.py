"""Array interface to the prism check and localized ray correction."""
import ctypes as ct

import numpy as np
from scipy.ndimage import maximum_filter, gaussian_filter, distance_transform_edt
from .grid import dot, unit

from .build import LIB

_int, _ptr, _num = ct.c_int, ct.c_void_p, ct.c_double
_k = ct.CDLL(str(LIB))
_k.check.argtypes = [_int, _int, _ptr, _ptr, _ptr, _num, _ptr, _ptr]
_k.relax.argtypes = [_int, _int, _ptr, _ptr, _ptr, _ptr, _ptr, _ptr, _num, _num, _num, _int, _int]
_k.check.restype = _k.relax.restype = None


def _inputs(p, d, valid, depth):
    a, b = (np.ascontiguousarray(x, dtype=np.float32) for x in (p, d))
    v = np.ascontiguousarray(valid, dtype=np.bool_)
    if v.ndim != 2 or v.size >= 2**29 or a.shape != (*v.shape, 3) or a.shape != b.shape:
        raise ValueError('Invalid prism grid dimensions')
    if not (np.isfinite(a).all() and np.isfinite(b).all() and 0 < depth < 1e6):
        raise ValueError('Expected finite rays and positive half-depth')
    return a, b, v


def check(p, d, valid, depth, intervals=False):
    """Return per-cell triangle bits plus optional per-ray distances to first singularity.

    Last row/column of the cell map are padding. Distance components are
    (-direction, +direction), -1 for no incident triangle, depth+1 if clear
    throughout the request. Only compare these to distances <= depth.
    """
    a, b, v = _inputs(p, d, valid, depth)
    flags = np.zeros(v.shape, np.uint8)
    limits = np.full((*v.shape, 2), -1.) if intervals else None
    _k.check(*v.shape, a.ctypes.data, b.ctypes.data, v.ctypes.data, depth,
             flags.ctypes.data, limits.ctypes.data if intervals else None)
    return flags, limits


def correct(p, d, valid, depth, target=.65, degrees=9.95, iterations=16, radius=24, sigma=10, lock_border=False):
    """Preserve centers. Change directions only near failed triangular prisms."""
    if not (0 < target < 1 and 0 < degrees <= 45 and 0 < iterations <= 1000 and 1 <= radius <= 1000):
        raise ValueError('Invalid correction options')
    a, b, v = _inputs(p, d, valid, depth)
    out = b.copy()
    before = check(a, b, v, depth)[0]
    if np.any(before):
        active = maximum_filter(before, size=2*radius+1, mode='constant')
        if sigma:
            # Smooth directions only. Fade the initialization to zero near
            # the edge of the active zone, before enforcing constraints.
            blend = np.clip(2 - 2*distance_transform_edt(before == 0)/radius, 0, 1)
            smoothed = unit(gaussian_filter(b, (sigma,sigma,0)))
            alignment = dot(b, smoothed)
            side = smoothed - b * alignment[..., None]
            cosine = np.maximum(alignment, np.sqrt(dot(side,side)) / np.tan(np.deg2rad(degrees)))
            candidate = unit(side + b*np.maximum(cosine, 1e-7)[..., None])
            # The tangent is ill-conditioned for an antiparallel mean.
            # Do not magnify float32 roundoff into an arbitrary rotation.
            change = v & (blend > 0) & (alignment > -1 + 64*np.finfo(np.float32).eps)
            out[change] = unit(b[change] + (candidate[change]-b[change])*blend[change,None])
        _k.relax(*v.shape, a.ctypes.data, b.ctypes.data, out.ctypes.data, v.ctypes.data,
                 active.ctypes.data, before.ctypes.data, depth, target, np.deg2rad(degrees), iterations, int(lock_border))
    return out, before
