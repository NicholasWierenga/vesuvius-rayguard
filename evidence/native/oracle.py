"""Independent CPU comparison to native vc_reader routines in pinned ScrollPrize/villa.

Geometry inputs are XYZ, indexed [row,col]. Box is (start_col,start_row,width,height).
Volume is a contiguous crop ZYX, origin is its integer ZYX start in the original volume.
Native inside is a 2-D mask for rays entirely inside the supplied crop at all offsets.
"""
from pathlib import Path
import os, ctypes as C
import numpy as np

if "RAYS_NATIVE_DIR" not in os.environ:
    raise RuntimeError("Build the optional CPU oracle and set RAYS_NATIVE_DIR to its work directory")
root = Path(os.environ["RAYS_NATIVE_DIR"]).expanduser().resolve()
lib = C.CDLL(str(root/("oracle.dll" if os.name=="nt" else "oracle.so")))
Int, Ptr, Float = C.c_int, C.c_void_p, C.c_float
class Grid(C.Structure):
    _fields_ = [(key,Int) for key in ("rows","cols","linear")] + [
        ("xyz",Ptr),("valid",Ptr), ("sx",Float),("sy",Float)] + [
        (key,Int) for key in ("x0","y0","width","height")]
class Volume(C.Structure):
    _fields_ = [(key,Int) for key in ("d","h","w","itemsize","fill","z0","y0","x0")] + [
        ("data",Ptr),("offsets",Ptr),("layers",Int)]
lib.point_query.argtypes = [C.POINTER(Grid),Ptr,Int,Ptr,Ptr,Ptr,Ptr]
lib.raster_query.argtypes = [C.POINTER(Grid),Ptr,Ptr]
lib.surface_sample.argtypes = [C.POINTER(Grid),C.POINTER(Volume),Ptr,Ptr,Ptr]
lib.prepared_sample.argtypes = [Ptr,Ptr,Int,Int,C.POINTER(Volume),Ptr,Ptr,Ptr]

def _check(result):
    if result:
        raise RuntimeError("native adapter failed")

def _grid(xyz,mode,mask,scale=(1.,1.),box=(0,0,1,1)):
    xyz = np.ascontiguousarray(xyz,dtype=np.float32)
    rows,cols,d = xyz.shape
    if d!=3 or min(rows,cols)<1 or rows*cols>100_000_000 or mode not in ("linear","bicubic"):
        raise ValueError("expected H,W,3 XYZ, mode linear or bicubic")
    valid = (np.isfinite(xyz) & (xyz>=0)).all(-1)
    if mask is not None:
        mask = np.asarray(mask)
        h,w = mask.shape
        if not h or not w or h%rows or w%cols:
            raise ValueError("mask must have integer-sized blocks")
        valid &= (mask!=0).reshape(rows,h//rows,cols,w//cols).all(axis=(1,3))
    valid = np.ascontiguousarray(valid,dtype=np.uint8)
    sx,sy = np.float32(scale)
    x,y,w,h = map(int,box)
    if not (np.isfinite(sx) and np.isfinite(sy) and sx>0 and sy>0 and w>0 and h>0 and w*h<=50_000_000):
        raise ValueError("invalid scale or box")
    if max(cols / float(sx), rows / float(sy), abs(x), abs(y)) > (2**31 - 1):
        raise ValueError("canvas or origin exceeds native int range")
    g = Grid(rows,cols,int(mode=="linear"),xyz.ctypes.data,valid.ctypes.data,sx,sy,x,y,w,h)
    g.keep = xyz,valid
    return g

def _vol(volume,origin,offsets,fill):
    arr = np.ascontiguousarray(volume)
    if arr.dtype not in (np.uint8,np.uint16) or arr.ndim!=3 or not arr.size:
        raise ValueError("need ZYX uint8 or uint16")
    z,y,x = map(int,origin)
    if max(max(arr.shape),abs(x),abs(y),abs(z)) > (2**31 - 1):
        raise ValueError("volume shape or origin exceeds native int range")
    if not 0 <= fill <= np.iinfo(arr.dtype).max:
        raise ValueError("fill must be in range for the source dtype")
    if offsets is None:
        offsets = np.arange(28) - 13.5
    offsets = np.ascontiguousarray(offsets,dtype=np.float32)
    if offsets.ndim!=1 or not 0 < offsets.size < 2**31 or not np.isfinite(offsets).all():
        raise ValueError("invalid offsets")
    vol = Volume(*arr.shape,arr.itemsize,int(fill),z,y,x,arr.ctypes.data,offsets.ctypes.data,offsets.size)
    vol.keep = arr,offsets
    return vol

def points(xyz,uv,mode='bicubic',mask=None):
    """Return P, N, dP/du, dP/dv for grid queries (...,2) in column,row order."""
    g = _grid(xyz,mode,mask)
    uv = np.ascontiguousarray(uv,np.float32)
    if uv.shape[-1]!=2 or uv.size>100_000_000:
        raise ValueError("expected grid queries (...,2)")
    buf = [np.empty((*uv.shape[:-1],3),np.float32) for _ in range(4)]
    _check(lib.point_query(C.byref(g),uv.ctypes.data,uv.size//2,*(b.ctypes.data for b in buf)))
    return tuple(buf)

def raster(xyz,scale,box,mode='bicubic',mask=None):
    """Return P,N on a level-0 crop using vc_render_tifxyz --scale 1."""
    g = _grid(xyz,mode,mask,scale,box)
    p = np.empty((g.height,g.width,3),np.float32)
    n = np.empty_like(p)
    _check(lib.raster_query(C.byref(g),p.ctypes.data,n.ctypes.data))
    return p,n

def _render(fn,args,v,h,w):
    raw = np.empty((v.layers,h,w),np.float32)
    out = np.empty(raw.shape,v.keep[0].dtype)
    inside = np.empty((h,w),np.uint8)
    _check(fn(*args,C.byref(v),raw.ctypes.data,out.ctypes.data,inside.ctypes.data))
    return raw,out,inside.astype(bool)

def sample(xyz,scale,box,volume,mode='bicubic',*,origin=(0,0,0),mask=None,offsets=None,fill=0):
    """Native vcr::grid::sample(Surface), display conversion, all-layers inside."""
    g = _grid(xyz,mode,mask,scale,box)
    v = _vol(volume,origin,offsets,fill)
    return _render(lib.surface_sample,(C.byref(g),),v,g.height,g.width)

def reslice(p,n,volume,*,origin=(0,0,0),offsets=None,fill=0):
    """Native vcr::grid::sample(Points) on provided XYZ positions + normals."""
    p = np.ascontiguousarray(p,np.float32)
    n = np.ascontiguousarray(n,np.float32)
    if p.shape!=n.shape or p.ndim!=3 or p.shape[-1]!=3 or not 0 < p.size <= 150_000_000:
        raise ValueError("expected P and N in H,W,3")
    h,w = p.shape[:2]
    v = _vol(volume,origin,offsets,fill)
    return _render(lib.prepared_sample,(p.ctypes.data,n.ctypes.data,w,h),v,h,w)
