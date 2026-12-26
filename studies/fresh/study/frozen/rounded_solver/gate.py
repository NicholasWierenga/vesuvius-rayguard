"""Private experimental 28-layer gate. Supply a valid analytical proposal for this same grid."""
import ctypes as ct
from pathlib import Path
import os,subprocess,sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CODE=HERE.parent/'full-qa'
sys.path.insert(0,str(CODE))
from rayguard.guard import check
LIB=HERE/('gate.dll' if os.name=='nt' else 'gate.so')
STATS=('tested','shortcuts','enumerated','violations','unresolved','trials','adjustments','resets')
_gate=None


def build():
    flags=['-static','-static-libgcc','-static-libstdc++'] if os.name=='nt' else ['-fPIC']
    subprocess.run([os.environ.get('CXX','g++'),'-O3','-std=c++17','-ffp-contract=off','-shared',
        *flags,'-I',str(CODE/'rayguard'),str(HERE/'gate.cpp'),'-o',str(LIB)],check=True)


def run(xyz,normal,field,valid,*,preserve=False,repair=True,fast=True,lock=False,prechecked=None):
    global _gate
    if _gate is None:
        impl=ct.CDLL(str(LIB))
        _gate=impl.rounded_gate
        _gate.argtypes=[ct.c_int]*2+[ct.c_void_p]*6+[ct.c_int]*4+[ct.c_void_p]
        _gate.restype=ct.c_int
    p,n,d=[np.ascontiguousarray(x,np.float32) for x in (xyz,normal,field)]
    v=np.ascontiguousarray(valid,np.bool_)
    if v.ndim!=2 or min(v.shape)<1 or v.size>=2**27 or any(a.shape!=(*v.shape,3) or not np.isfinite(a).all() for a in (p,n,d)):
        raise ValueError('Malformed data or grid too large')
    for a in (n,d):
        if np.max(np.abs(np.einsum('ijk,ijk->ij',a,a)[v]-1),initial=0)>4.e-6:
            raise ValueError('Nonunit valid direction')
    if np.any(n[~v]!=d[~v]): raise ValueError('Changed invalid location')
    if lock and (not np.array_equal(d[[0,-1]],n[[0,-1]]) or not np.array_equal(d[:,[0,-1]],n[:,[0,-1]])):
        raise ValueError('Expected locked edges')
    if prechecked is None:
        base,old=check(p,n,v,13.5,True)
    else:
        base,old=prechecked
    if base.shape!=v.shape or base.dtype!=np.uint8 or old.shape!=(*v.shape,2) or old.dtype!=np.float64:
        raise ValueError('Malformed native analytical baseline')
    base,old=np.ascontiguousarray(base),np.ascontiguousarray(old)
    result=d.copy()
    log=np.zeros(len(STATS),np.int64)
    code=_gate(*v.shape,*[a.ctypes.data for a in (p,n,result,v,base,old)],preserve,repair,fast,lock,log.ctypes.data)
    if code==-1: raise ArithmeticError('Address grid exceeds exact representability or determinant bounds')
    if code: raise RuntimeError('Native postprocessor failed')
    after,limits=check(p,result,v,13.5,True)
    if np.any(after&~base) or (preserve and np.any((limits<=13.5)&(limits<old))):
        raise ArithmeticError('Analytical obligation failed')
    if np.max(np.linalg.norm((result-n)[v],axis=-1),initial=0)>2*np.sin(np.deg2rad(5)):
        raise ArithmeticError('Tilt exceeds ten degrees')
    return result,dict(zip(STATS,log.tolist()))


if __name__=='__main__':build()
