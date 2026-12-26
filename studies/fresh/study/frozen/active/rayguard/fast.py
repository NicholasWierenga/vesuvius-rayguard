"""Bounded, single-thread, NumPy-compatible CT resampling."""
import ctypes as ct
import numpy as np

from .build import LIB

_lib = ct.CDLL(str(LIB))
_i,_p = ct.c_int,ct.c_void_p
_lib.sample_dense.argtypes = [_i]+[_p]*6+[_i]*3+[_p]*2
_lib.sample_dense.restype = None


def sample(ct, origin, p, d, offsets, valid=None):
    """Same contract as rayguard.sample.sample. Origin is ZYX, rays are XYZ."""
    vol=np.asarray(ct)
    if vol.dtype not in (np.uint8,np.uint16) or vol.ndim!=3 or min(vol.shape)<1:
        raise ValueError('Expected non-empty 3D uint8 or uint16 CT')
    if not vol.flags.aligned:
        vol=np.require(vol,requirements=['ALIGNED'])
    a,b,t=(np.require(x,dtype=np.float32,requirements=['C','ALIGNED']) for x in (p,d,offsets))
    v=(np.ones(a.shape[:2],bool) if valid is None else np.ascontiguousarray(valid,dtype=bool))
    if (v.ndim!=2 or a.shape!=(*v.shape,3) or b.shape!=a.shape or t.ndim!=1
            or t.size*v.size>128_000_000 or not 1<=t.size<=4096 or min(v.shape)<1):
        raise ValueError('Invalid H,W,3 fields or request exceeds dense sampler budget')
    o=np.asarray(origin)
    if o.shape!=(3,) or o.dtype.kind not in 'iuf' or not np.equal(o,np.trunc(o)).all() or (np.abs(o.astype(float))>=2**45).any():
        raise ValueError('Expected integer ZYX origin within 45 bits')
    # Finite, bounded float32 operations before converting voxel floors to int64.
    for x,limit in ((a,2.**45),(b,2.**15),(t,2.**30)):
        if not (x.min()>=-limit and x.max()<=limit):
            raise ValueError('Invalid or out-of-range coordinates or offsets')
    strides=tuple(s//vol.itemsize for s in vol.strides)
    layout=np.asarray((*vol.shape,*strides,*o),dtype=np.int64)
    data=np.empty((len(t),*v.shape),np.float32)
    mask=np.empty_like(data,dtype=bool)
    _lib.sample_dense(vol.itemsize,vol.ctypes.data,layout.ctypes.data,a.ctypes.data,
                      b.ctypes.data,v.ctypes.data,t.ctypes.data,*v.shape,len(t),
                      data.ctypes.data,mask.ctypes.data)
    return data,mask
