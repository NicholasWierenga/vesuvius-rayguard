"""Baseline: capped Gaussian smoothing followed solely by conflict rollback."""
import ctypes as ct

import numpy as np
from scipy.ndimage import gaussian_filter

from .grid import dot, unit
from .guard import _inputs, _k, check

_i,_p,_f=ct.c_int,ct.c_void_p,ct.c_double
_k.spacing_rollback.argtypes=[_i]*3+[_p]*6+[_f]*2+[_i]
_k.spacing_rollback.restype=_i


def correct(p,n,valid,depth,lock_border=False,*,offsets=None,bounds=None,min_gap=.25):
    """Use every eligible Gaussian σ10 direction as the initial proposal.

    Roll back analytical, endpoint and spacing conflicts in raster order.
    No local search, taper, regularization sweeps or partial acceptance.
    Bounds are inclusive global XYZ limits for a dense CT volume.
    """
    p,n,v=_inputs(p,n,valid,depth)
    if offsets is None:
        if 2*depth!=round(2*depth) or depth>255.5:
            raise ValueError('Supply actual offsets for a non-unit grid')
        offsets=np.arange(round(2*depth)+1,dtype='f4')-np.float32(depth)
    t=np.ascontiguousarray(offsets,'f4')
    if t.ndim!=1 or not 2<=len(t)<=512:
        raise ValueError('Expected 2 through 512 signed offsets')
    t=np.sort(t)
    if not (np.isfinite(t).all() and np.array_equal(t,-t[::-1]) and
            float(t[-1])==depth and np.all(np.diff(t)>0) and 0<=min_gap<=2):
        raise ValueError('Invalid symmetric offsets, depth or spacing floor')
    if v.any() and np.max(abs(np.linalg.norm(n[v],axis=-1)-1))>2.e-6:
        raise ValueError('Expected unit vectors')
    before=check(p,n,v,depth)[0]
    if not before.any():
        return n.copy(),before
    fixed=~v.copy()
    if lock_border:
        fixed[[0,-1]]=True
        fixed[:,[0,-1]]=True
    if bounds is not None:
        limits=np.asarray(bounds,float)
        if limits.shape!=(2,3) or not np.isfinite(limits).all() or (limits[1]<limits[0]).any():
            raise ValueError('Inclusive volume bounds expected in XYZ order')
        pad=8*np.finfo(np.float32).eps*(float(np.max(abs(p)))+depth+1)
        fixed |= ((p<limits[0]+depth+pad)|(p>limits[1]-depth-pad)).any(-1)
    axis=unit(n.astype(float))
    smooth=unit(gaussian_filter(np.where(v[...,None],n,0),(10,10,0)).astype(float))
    cosine=dot(axis,smooth)
    side=smooth-axis*cosine[...,None]
    along=np.maximum(cosine,np.linalg.norm(side,axis=-1)/np.tan(np.deg2rad(9.94997)))
    d=unit(side+axis*np.maximum(along,1e-8)[...,None])
    d[cosine<-.9999]=axis[cosine<-.9999]
    d=d.astype('f4')
    d[fixed]=n[fixed]
    _k.spacing_rollback(*v.shape,len(t),*[a.ctypes.data for a in (p,n,d,v,before,t)],depth,min_gap,1)
    return d,before
