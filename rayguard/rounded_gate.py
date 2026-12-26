"""Postprocess a prepared 28-layer correction before resampling the CT.

The public entry point is repair(). Build with python -m rayguard.rounded_gate.
No side effects on the supplied geometry or a rendered stack.
"""
from __future__ import annotations
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
LIB = HERE/('trajectory.dll' if os.name=='nt' else 'trajectory.so')
STATS = ('tested','shortcuts','enumerated','violations','unresolved','trials','adjustments','resets')
_gate = None


def build():
    flags = ['-static','-static-libgcc','-static-libstdc++'] if os.name=='nt' else ['-fPIC']
    flags += ['-dynamiclib' if sys.platform=='darwin' else '-shared']
    subprocess.run([os.environ.get('CXX','g++'),'-O3','-std=c++17','-ffp-contract=off',
                    *flags,'-I',str(HERE),str(HERE/'rounded_gate.cpp'),'-o',str(LIB)],check=True)


def repair(xyz, native, proposal, valid, offsets, *, mode='guard', reset_only=False,
           exhaustive=False, lock_border=False):
    """Correct actual float32 queries. Only the 28 × unit-spacing case is defined.

    Require an already accepted fixed-center RayGuard proposal on the same
    raster. Mode preserve also retains every original rounded per-depth
    positive status. Orientation is assessed across the full requested
    path. A failure formerly in the interior can still move to a tip.
    """
    from .guard import check
    if mode not in ('guard','preserve'):
        raise ValueError('Expected guard or preserve')
    offsets = np.asarray(offsets)
    expected = np.arange(28)-13.5
    if not (np.array_equal(offsets,expected) or np.array_equal(offsets,expected[::-1])):
        raise ValueError('Only the 28 symmetric half-integer offsets are supported')
    p,n,d = [np.ascontiguousarray(x,np.float32) for x in (xyz,native,proposal)]
    v = np.ascontiguousarray(valid,np.bool_)
    if v.ndim!=2 or min(v.shape)<1 or v.size>=2**27 or any(
            a.shape!=(*v.shape,3) or not np.isfinite(a).all() for a in (p,n,d)):
        raise ValueError('Invalid or oversized arrays')
    def confirm(field):
        if np.max(np.abs(np.einsum('ijk,ijk->ij',field,field)[v]-1),initial=0)>4.e-6:
            raise ValueError('Expected unit directions on valid pixels')
        if np.any(n[~v]!=field[~v]):
            raise ValueError('Changed an invalid location')
        if lock_border and (not np.array_equal(field[[0,-1]],n[[0,-1]])
                            or not np.array_equal(field[:,[0,-1]],n[:,[0,-1]])):
            raise ValueError('Expected locked outer edges')
        if np.max(np.linalg.norm((field-n)[v],axis=1),initial=0) > 2*np.sin(np.deg2rad(5)):
            raise ValueError('Exceeded 10 degrees')
    confirm(n)
    confirm(d)
    if np.array_equal(n,d):
        return d.copy(),dict.fromkeys(STATS,0)
    base,old = check(p,n,v,13.5,True)
    result,log = _apply(p,n,d,v,base,old,mode=='preserve',not reset_only,not exhaustive,lock_border)
    confirm(result)
    after,limits=check(p,result,v,13.5,True)
    if np.any(after&~base) or (mode=='preserve' and np.any((limits<=13.5)&(limits<old))):
        raise ArithmeticError('Analytical obligation failed')
    return result,log


def _apply(p,n,d,v,base,old,strict,repair,fast,lock):
    global _gate
    if _gate is None:
        if not LIB.is_file():
            raise RuntimeError('Build the optional repair library with python -m rayguard.rounded_gate')
        library=ct.CDLL(str(LIB))
        fn=library.rounded_gate
        fn.argtypes=[ct.c_int]*2+[ct.c_void_p]*6+[ct.c_int]*4+[ct.c_void_p]
        fn.restype=ct.c_int
        _gate=fn
    result=d.copy()
    log=np.zeros(len(STATS),np.int64)
    code=_gate(*v.shape,*[a.ctypes.data for a in (p,n,result,v,base,old)],
               strict,repair,fast,lock,log.ctypes.data)
    if code==-1:
        raise ArithmeticError('Address grid exceeds exact representability or determinant limits')
    if code:
        raise RuntimeError('Trajectory postprocessor failed')
    return result,dict(zip(STATS,log.tolist()))


if __name__=='__main__':
    build()
