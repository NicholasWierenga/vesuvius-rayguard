"""Analytic, random, and synthetic CT tests only. Never reads held-out data."""
import numpy as np
from rayguard.guard import check
from extra import compare_independent
from rayguard.sample import sample,quantize
from audit import triangle_metrics,depth_metrics,intensity_check,minima

def main():
    y,x=np.mgrid[:8,:12]
    p=np.stack((x,y,x*0),axis=2).astype('f')
    n=np.zeros_like(p); n[...,2]=1
    ok=np.ones_like(x,dtype=bool)
    flags,lim=check(p,n,ok,13.5,True)
    empty=triangle_metrics(p,n,flags,flags)
    assert not empty['triangles'] and empty['minimum_jacobian']==1
    # Fronts collapse and invert between samples, yet return to positive at the endpoint.
    # d(x,y) = (-x/3, -y/5, 1) gives det=(1-t/3)(1-t/5) with roots 3 and 5.
    d=n.copy(); d[...,0]=-x/3; d[...,1]=-y/5
    c=minima(p,d)
    assert (c[:-1,:-1]<0).all()
    target=check(p,d,ok,13.5)[0]
    assert (target[:-1,:-1]==15).all()
    assert not triangle_metrics(p,d,target,flags)['independent_disagreement']
    rng=np.random.default_rng(445566)
    for i in range(9):
        q=(p+rng.normal(size=p.shape)*.18).astype('f')
        d=(n+rng.normal(size=p.shape)*.23).astype('f')
        d/=np.linalg.norm(d,axis=-1,keepdims=True)
        target,other=check(q,d,ok,13.5,True)
        dist=np.full_like(other,14.5)
        assert not triangle_metrics(q,d,target,flags,dist)['independent_disagreement']
        discrepancy=compare_independent(other,dist,np.arange(28)-13.5)
        assert not discrepancy['independent_depth_disagreement']
        assert discrepancy['independent_length_error_max']<1e-8
        dep=np.arange(28)-13.5
        counts=depth_metrics(lim,other,dep)
        assert counts['rays_lost']==(other.min(-1)<=13.5).sum()
        assert counts['samples_lost']==sum(counts['samples_lost_by_depth'])
        assert counts['samples_gained']==0
    vol=rng.integers(0,256,(64,64,64),dtype=np.uint8)
    o=np.array([11200,2600,700])
    q=q+np.array(o[::-1]+24,dtype=np.float32)
    raw,valid=sample(vol,o,q,d,dep)
    assert valid.all()
    report=intensity_check(vol,o,q,d,dep,raw,quantize(raw,vol.dtype))
    assert report['maximum_raw_delta']<1e-4
    assert not report['above_half_plus_1e_4']
    print('Analytic orientation and interior inversion, 9 random prism fields and synthetic trilinear checks passed.')
if __name__=='__main__':
    main()
