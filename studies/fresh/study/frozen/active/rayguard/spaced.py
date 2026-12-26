"""Fixed-center Gaussian initialization with spacing and orientation constraints."""
import ctypes as ct
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, distance_transform_edt
from .guard import _inputs, check, _k as _lib
from .grid import unit, dot


_i,_p,_f=ct.c_int,ct.c_void_p,ct.c_double
_lib.spaced.argtypes=[_i]*3+[_p]*9+[_f]*4+[_i]
_lib.spaced.restype=_i

def capped(n,g,angle):
    axis=unit(n.astype(float))
    g=unit(g.astype(float))
    c=dot(axis,g)
    tangent=g-axis*c[...,None]
    along=np.maximum(c,np.linalg.norm(tangent,axis=-1)/np.tan(angle))
    proposed=unit(tangent+axis*np.maximum(along,1e-8)[...,None])
    proposed[c<-.9999]=axis[c<-.9999]
    return proposed.astype('f4')

def correct(p,n,valid,depth,lock_border=False,*,offsets=None,bounds=None,min_gap=.25):
    """Protect previously clear triangles, rounded tips and same-layer H/V gaps.

    Float32 signed offsets must be symmetric and distinct. If none are given
    use unit spacing. Bounds are inclusive XYZ lower and upper limits. This
    solver does not certify the rounded trajectory between sampled layers.
    """
    sigma,radius,fade=10,24,6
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
    if not before.any(): return n.copy(),before
    active=maximum_filter(before,2*radius+1,mode='constant')
    fixed=~v.copy()
    if lock_border:
        fixed[[0,-1]]=True
        fixed[:,[0,-1]]=True
    # Every candidate ray stays within the original unit cone. Where the
    # full sphere might straddle a volume edge, retain the native ray.
    pad=8*np.finfo(np.float32).eps*(float(np.max(abs(p)))+depth+1)
    if bounds is not None:
        bound=np.asarray(bounds,dtype=float)
        if bound.shape!=(2,3) or not np.isfinite(bound).all() or (bound[1]<bound[0]).any():
            raise ValueError('Inclusive volume bounds expected in XYZ order')
        fixed |= ((p<bound[0]+depth+pad)|(p>bound[1]-depth-pad)).any(-1)
    angle=np.deg2rad(9.94997)
    smoothed=gaussian_filter(np.where(v[...,None],n,0),(sigma,sigma,0))
    proposed=capped(n,smoothed,angle)
    blend=np.clip(2-2*distance_transform_edt(before==0)/radius,0,1)
    change=(blend>0)&~fixed
    d=n.copy()
    d[change]=unit(n[change]+(proposed[change]-n[change])*blend[change,None])
    failed=np.zeros_like(v)
    def run(finish):
        failed.fill(False)
        return _lib.spaced(*v.shape,len(t),*[a.ctypes.data for a in
            (p,n,d,v,fixed,before,active,t,failed)],depth,min_gap,angle,pad,int(finish))

    if run(False):
        # Fade only around unresolved conflicts before a final repair.
        weight=np.clip((distance_transform_edt(~failed)-.5)/fade,0,1)
        use=(weight<1)&~fixed
        d[use]=unit(n[use]+(d[use]-n[use])*weight[use,None])
        run(True)
    return d,before
