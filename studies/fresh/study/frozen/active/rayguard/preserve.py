"""Preserve both original local positive intervals at every pixel."""
import ctypes as ct
import numpy as np

from .guard import _k, _inputs, check, correct as v1
from .grid import unit
from scipy.ndimage import maximum_filter, distance_transform_edt

_i, _p = ct.c_int, ct.c_void_p
_k.conserve.argtypes = [_i,_i,_p,_p,_p,_p,_p,_p,_p,ct.c_double,_i]
_k.conserve.restype = None


def retains(limits, base, depth):
    """A limit beyond the requested interval means clear through depth."""
    return np.all((limits >= base) | (limits > depth))


def constrain(p, n, valid, depth, proposal, sweeps=5):
    a,b,v = _inputs(p, n, valid, depth)
    target = np.ascontiguousarray(proposal, dtype=np.float32)
    if target.shape != b.shape or not np.isfinite(target).all():
        raise ValueError('Invalid proposal')
    out = target.copy()
    before, prior = check(a,b,v,depth,True)
    _k.conserve(*v.shape, a.ctypes.data, b.ctypes.data, target.ctypes.data,
                out.ctypes.data, v.ctypes.data, before.ctypes.data, prior.ctypes.data,
                depth, sweeps)
    after, limits = check(a,out,v,depth,True)
    if np.any(after & ~before) or not retains(limits,prior,depth):
        raise RuntimeError('Positive interval preservation failed')
    return out, before


_k.refine_jacobian.argtypes = [_i,_i] + [_p]*9 + [ct.c_double,ct.c_double,_i,_i]
_k.refine_jacobian.restype = None
_k.polish.argtypes = [_i,_i] + [_p]*5 + [ct.c_double,_i,_i,ct.c_double,ct.c_double]
_k.polish.restype = None


def correct(p, n, valid, depth, lock_border=False):
    """Bound rotation and preserve every original signed interval through depth.

    Applies to the local triangular model. No guarantee about global overlap,
    tissue identity or CT support beyond the crop.
    """
    a,b,v = _inputs(p,n,valid,depth)
    before,prior = check(a,b,v,depth,True)
    if not before.any():
        return b.copy(),before
    d = v1(a,b,v,depth,lock_border=lock_border,degrees=9.94999)[0]
    safe = np.minimum(depth, prior)
    warm = np.minimum(depth, check(a,d,v,depth,True)[1])
    active = maximum_filter(before,size=49,mode='constant')
    fixed = ~v
    if lock_border:
        fixed[[0,-1]] = True
        fixed[:,[0,-1]] = True

    def refine(repair_only):
        inputs = (a,b,d,v,active,fixed,before,safe,warm)
        _k.refine_jacobian(*v.shape, *[x.ctypes.data for x in inputs],
                           depth, np.deg2rad(9.94999), 0, int(repair_only))

    refine(False)
    for radius in (6,12):
        bits, current = check(a,d,v,depth,True)
        fail = (current < safe).any(-1) | ((bits & ~before) != 0)
        if not fail.any():
            break
        weight = np.clip((distance_transform_edt(~fail)-1)/radius, 0, 1)
        weight[weight>.999] = 1
        fixed[weight==0] = True
        d[fixed] = b[fixed]
        keep = ~fixed & (weight<1)
        d[keep] = unit(b[keep] + (d[keep]-b[keep])*weight[keep,None])
        refine(True)

    out, _ = constrain(a,b,v,depth,d,sweeps=7)
    _k.polish(*v.shape, *[x.ctypes.data for x in (a,b,out,v,prior)], depth,
              8, int(lock_border), np.deg2rad(9.95), .12)
    after,limits = check(a,out,v,depth,True)
    if np.any(after & ~before) or not retains(limits,prior,depth):
        raise RuntimeError('New orientation failure or shortened interval')
    if np.any(np.linalg.norm((out-b)[v],axis=-1) > 2*np.sin(np.deg2rad(5))):
        raise RuntimeError('Ray tilt exceeded ten degrees')
    return out, before
