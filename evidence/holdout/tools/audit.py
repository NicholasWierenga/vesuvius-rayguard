"""Independent checks, separate from the C++ prism roots and trilinear sampler."""
import numpy as np
from scipy.ndimage import map_coordinates

def minima(p,d,half=13.5,distances=None):
    """Recover and minimize normalized-depth quadratics via three direct evaluations."""
    p,d=np.asarray(p,np.float64),np.asarray(d,np.float64)
    h,w,_=p.shape
    c=np.full((h,w,4),np.inf)
    corners=(np.s_[:-1,:-1],np.s_[:-1,1:],np.s_[1:,1:],np.s_[1:,:-1])
    for k in range(4):
        u,v,r=(corners[(k+j)%4] for j in (0,1,-1))
        normal=np.stack((d[u],d[v],d[r]),axis=2)
        def det(z):
            q=p+z*d
            area=np.cross(q[v]-q[u],q[r]-q[u])
            return np.einsum('...i,...ji->...j',area,normal)
        lo,mid,hi=det(-half),det(0),det(half)
        a=(lo+hi)*.5-mid
        b=(hi-lo)*.5
        interior=(a>0)&(np.abs(b)<2*a)
        root=np.divide(-b,2*a,out=np.zeros_like(a),where=interior)
        evaluate=(root*a+b)*root+mid
        c[:-1,:-1,k]=np.minimum(np.minimum(lo,hi),evaluate).min(axis=2)
        if distances is not None:
            # From the center to the smaller of the first local minimum or
            # the requested endpoint, positivity can first fail only once.
            # Bisection here avoids the checker's quadratic root formula.
            for side,endpoint,b1 in ((0,lo,-b),(1,hi,b)):
                stop=np.where(interior & (b1<0),np.abs(root),1.)
                reached=np.where(stop<1,evaluate,endpoint)
                search=(mid>0)&(reached<=0)
                length=np.where(mid<=0,0.,half+1)
                if search.any():
                    av,bv,cv=a[search],b1[search],mid[search]
                    upper=stop[search].copy()
                    lower=np.zeros_like(upper)
                    for _ in range(48):
                        t=(lower+upper)*.5
                        positive=(av*t+bv)*t+cv>0
                        lower=np.where(positive,t,lower)
                        upper=np.where(positive,upper,t)
                    length[search]=upper*half
                bound=length.min(axis=2)
                for corner in (u,v,r):
                    old=distances[corner][...,side]
                    np.minimum(old,bound,out=old)
    return c

def triangle_metrics(p,d,flags,before,distances=None):
    c=minima(p,d,distances=distances)
    weights=(1<<np.arange(4,dtype=np.uint8))
    available=flags[...,None]&weights!=0
    mismatch=(c<=0)!=available
    ruled=before[...,None]&weights!=0
    return dict(triangles=int(available.sum()),
                new_triangles=int((available&~ruled).sum()),
                recovered_triangles=int((ruled&~available).sum()),
                independent_disagreement=int(mismatch.sum()),
                ambiguous_disagreement=int((mismatch&(np.abs(c)<1e-10)).sum()),
                numerical_margins_below_1e_10=int((np.abs(c)<1e-10).sum()),
                minimum_jacobian=float(c.min()))
def depth_metrics(ref,other,depth):
    def available(limits):
        return limits[..., (depth>=0).astype(np.intp)]>np.abs(depth)
    a,b=available(ref),available(other)
    lost=a&~b
    gained=b&~a
    return dict(samples_lost=int(lost.sum()),samples_gained=int(gained.sum()),
                rays_lost=int((a.all(-1)&~b.all(-1)).sum()),
                rays_gained=int((~a.all(-1)&b.all(-1)).sum()),
                previously_partial_now_empty=int((a.any(-1)&~b.any(-1)).sum()),
                previously_empty_now_nonempty=int((~a.any(-1)&b.any(-1)).sum()),
                previously_partial_losing_any=int((~a.all(-1)&lost.any(-1)).sum()),
                previously_partial_kept_clear=int((~a.all(-1)&~lost.any(-1)).sum()),
                samples_lost_by_depth=lost.sum(axis=(0,1)).tolist(),
                samples_gained_by_depth=gained.sum(axis=(0,1)).tolist())
def intensity_check(vol,o,p,d,depth,raw,stack):
    xyz=p+d*depth.astype('f')[:,None,None,None]
    coords=np.moveaxis(xyz[...,::-1]-o,-1,0)
    truth=map_coordinates(vol.astype(float),coords,order=1,prefilter=False,cval=np.nan)
    assert np.isfinite(truth).all()
    delta=np.abs(truth-stack)
    return dict(maximum_raw_delta=float(np.abs(truth-raw).max()),
                maximum_quantized_delta=float(delta.max()),
                above_half=int((delta>.5).sum()),above_half_plus_1e_4=int((delta>.5001).sum()))
