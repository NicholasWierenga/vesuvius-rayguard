"""Scale actual float32 queries exactly, then check every oriented step."""
from pathlib import Path
import ctypes as ct
import numpy as np
import os

import subprocess
import sys

_lib=None


def build(out):
    """Compile the checker into a new report directory, outside the source tree."""
    global _lib
    source=Path(__file__).resolve().with_name('exact.cpp')
    lib=out/('rounded_exact.dll' if os.name=='nt' else 'rounded_exact.so')
    platform_flags=(['-static'] if os.name=='nt' else ['-fPIC'])
    platform_flags+=['-dynamiclib' if sys.platform=='darwin' else '-shared']
    subprocess.run([os.environ.get('CXX','g++'),'-O3','-std=c++17',*platform_flags,
                    str(source),'-o',str(lib)],check=True)
    _lib=ct.CDLL(str(lib))
    _lib.step_flags.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
    _lib.step_flags.restype=ct.c_int


CORNER=((0,0),(0,1),(1,1),(1,0))

def steps(q,v):
    if _lib is None:
        raise RuntimeError("Call build(out) before the step checks")
    # These guards protect the native integer products and buffer sizes,
    # including when the function is imported directly under python -O.
    q=np.asarray(q)
    if q.dtype!=np.float32 or q.ndim!=4 or q.shape[-1]!=3:
        raise ValueError('Expected float32 query positions shaped (layers,H,W,3)')
    layers,h,w,_=q.shape
    if min(layers,h,w)<1 or layers%2 or layers*h*w>=2**29 or not np.isfinite(q).all():
        raise ValueError('Invalid dimensions or nonfinite query positions')
    v=np.ascontiguousarray(v,bool)
    if v.shape!=(h,w):
        raise ValueError('Validity shape mismatch')
    # A nonzero binary32 value with exponent e has no bits below 2**(e-24).
    exps=np.frexp(q)[1]
    low=np.where(q!=0,exps,128).min((0,1,2))
    raw=np.ldexp(q.astype(float),24-low.astype(int))
    if np.max(abs(raw))>=2**51 or not np.all(raw==np.rint(raw)):
        raise OverflowError('Scaled address exceeds the exact integer range')
    if np.max(np.ptp(raw,axis=(0,1,2)))>=2**29:
        raise OverflowError('Scaled coordinate span exceeds the determinant bound')
    points=np.ascontiguousarray(raw-raw[0,0,0],np.int64)
    sided=np.zeros((layers-1,2,h,w),'u1')
    full=np.zeros((layers-1,h,w),'u1')
    halves=np.zeros((2,h,w),'u1')
    if _lib.step_flags(h,w,layers,*[a.ctypes.data for a in (points,v,sided,full,halves)]):
        raise OverflowError('Interior test exceeds exact integer limit')
    assert np.array_equal(halves[0]|halves[1],full[layers//2-1])
    prefix=np.concatenate((full[:layers//2-1],halves,full[layers//2:]))
    prefix[:layers//2]=np.bitwise_or.accumulate(prefix[layers//2-1::-1])[::-1]
    prefix[layers//2:]=np.bitwise_or.accumulate(prefix[layers//2:])
    return sided,full,prefix

def incident(flags):
    """Mark every incident vertex of an affected triangle."""
    warn=np.zeros_like(flags,bool)
    h,w=flags.shape[-2:]
    for m in range(4):
        part=(flags[...,:-1,:-1]&(1<<m))!=0
        for idx in [m,(m+1)%4,m-1]:
            y,x=CORNER[idx]
            warn[...,y:h-1+y,x:w-1+x]|=part
    return warn
