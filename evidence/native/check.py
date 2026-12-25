"""Reproducible native checks. Any real mesh used here is geometry only."""
from pathlib import Path
import json, sys, time
import numpy as np
import tifffile
from oracle import raster,points,sample,reslice

modes=('bicubic','linear')
def synthetic():
    y,x=np.mgrid[:5,:6]
    A=np.stack([12+2*x,18+4*y,16+0*y],axis=-1).astype(np.float32)
    uv=np.array([[0,0],[5,4],[5.0001,4],[0,-.0001],[1.7,2.6],[3.,3.],[np.nan,1.]])
    valid=[True,True,False,False,True,True,False]
    for mode in modes:
        p,n,du,dv=points(A,uv,mode)
        assert np.array_equal(valid,np.isfinite(n).all(-1))
        np.testing.assert_allclose(n[valid], np.broadcast_to([0,0,1],n[valid].shape),atol=1e-5)
        np.testing.assert_allclose(p[valid,:2],uv[valid]*[2,4]+[12,18],atol=1e-5)
        np.testing.assert_allclose(du[valid],np.broadcast_to([2,0,0],du[valid].shape),atol=1e-5)
        np.testing.assert_allclose(dv[valid],np.broadcast_to([0,4,0],dv[valid].shape),atol=1e-5)
        m=np.full((10,18),255,np.uint8)
        m[5,7]=0
        masked=points(A,uv,mode,m)[0]
        A0=A.copy(); A0[2,2,1]=-0.1
        np.testing.assert_array_equal(masked,points(A0,uv,mode)[0])
        assert np.isnan(masked[4]).all()
        # A 2x2 cell at its exact corner is rejected if a different vertex is masked.
        assert np.isnan(points(A,[[1,1]],mode,m)[0]).all()
        # Anisotropic grid scales, final row/column strip outside the last vertex.
        p,n=raster(A,(.5,.25),(0,0,12,20),mode)
        support=np.zeros((20,12),bool); support[:16,:10]=True
        np.testing.assert_array_equal(np.isfinite(p).all(-1),support)
        np.testing.assert_array_equal(p[0,0],[12.5,18.5,16])
        z=np.broadcast_to(np.arange(32)[:,None,None],(32,64,64))
        for dtype in (np.uint8,np.uint16):
            V=z.astype(dtype)
            raw,out,inside=sample(A,(.5,.25),(0,0,12,20),V,mode)
            np.testing.assert_array_equal(inside,support)
            np.testing.assert_array_equal(raw[:,0,0],np.arange(28)+2.5)
            np.testing.assert_array_equal(out[:,0,0],np.rint(np.arange(28)+2.5))
            np.testing.assert_array_equal(out[:,~inside],0)
            assert np.isnan(raw[:,~inside]).all()
            rev=sample(A,(.5,.25),(0,0,12,20),V,mode,offsets=13.5-np.arange(28))[0]
            np.testing.assert_array_equal(rev,raw[::-1])
            flipped=A[:,::-1]
            rev=sample(flipped,(.5,.25),(0,0,12,20),V,mode)[0]
            np.testing.assert_array_equal(rev,raw[::-1])
        # All corners collinear. Zero-offset-only samples don't require a normal.
        B=A.copy(); B[:,:,1]=18
        one=sample(B,(.5,.25),(0,0,12,20),V,mode,offsets=[0])[0]
        many=sample(B,(.5,.25),(0,0,12,20),V,mode,offsets=[0,1])[0]
        assert np.isfinite(one[0,0,0]) and np.isnan(many).all()
    # Linear mode falls back to a bilinear patch normal if a vertex lacks a normal.
    y,x=np.mgrid[:2,:3]
    fold=np.stack([1-np.abs(1-x),y,x*0],-1)
    np.testing.assert_array_equal(points(fold,[[.5,.5],[1.5,.5]],'linear')[1],[[0,0,1],[0,0,-1]])
    # Fill is weighted at partial footprints, not just all-or-none outside.
    p=np.array([[[-.25,1,1],[2.25,1,1],[2,1,1],[3,1,1]]])
    v=np.full((3,3,3),12,np.uint8)
    raw,_,inside=reslice(p,np.zeros_like(p),v,offsets=[0],fill=4)
    np.testing.assert_array_equal(raw,[[[10,10,12,4]]])
    np.testing.assert_array_equal(inside,[[0,0,1,0]])
    print("PASS synthetic plane, edge, anisotropic scale, mask, invalid vertex, sign, ties, degeneracy, patch fallback, fill")

def real0343(mesh):
    xyz=np.stack([tifffile.imread(mesh/f"{a}.tif",maxworkers=1) for a in "xyz"],-1)
    scale=json.loads((mesh/'meta.json').read_text())["scale"]
    assert scale==[.05,.05] and xyz.shape==(133,339,3)
    h,w=xyz.shape[0]*20,xyz.shape[1]*20
    valid=((xyz>=0)&np.isfinite(xyz)).all(-1)
    cell=np.zeros_like(valid)
    cell[:-1,:-1]=np.lib.stride_tricks.sliding_window_view(valid,(2,2)).all((-2,-1))
    core=np.zeros_like(valid)
    core[1:-2,1:-2]=np.lib.stride_tricks.sliding_window_view(valid,(4,4)).all((-2,-1))
    print("0343 valid vertices, 2x2 cells, complete 4x4 cells",int(valid.sum()),int(cell.sum()),int(core.sum()))
    print("0343 raster W H, valid, core, boundary",w,h,int(cell.sum())*400,int(core.sum())*400,int((cell&~core).sum())*400)
    # Sweep every raster pixel. Compare support to predicted valid cells and normals to unit length.
    cnt={mode:0 for mode in modes}
    maxerr={mode:0. for mode in modes}
    for y in range(0,h,100):
        box=(0,y,w,min(100,h-y))
        expected=cell[y//20:y//20+5].repeat(20,axis=0).repeat(20,axis=1)
        for mode in modes:
            p,n=raster(xyz,scale,box,mode)
            obs=np.isfinite(n).all(-1)
            cnt[mode]+=int((obs!=expected).sum())
            np.testing.assert_array_equal(obs,np.isfinite(p).all(-1))
            if obs.any():
                err=np.abs(np.linalg.norm(n[obs].astype(np.float64),axis=1)-1)
                maxerr[mode]=max(maxerr[mode],float(err.max()))
    print("0343 support mismatches",cnt,"max unit errors",maxerr)
    assert not any(cnt.values())
    # A fixed ROI. Compare direct Surface vs prepared Points ray sampling and external trilinear.
    from scipy.ndimage import map_coordinates
    box=(3300,1230,128,128)
    uv=(np.stack(np.meshgrid(np.arange(128)+3300,np.arange(128)+1230),axis=-1)+.5)*float(np.float32(.05))
    rng=np.random.default_rng(20261225)
    for mode in modes:
        p,n=raster(xyz,scale,box,mode)
        pp,nn,du,dv=points(xyz,uv,mode)
        np.testing.assert_array_equal(pp,p)
        np.testing.assert_array_equal(nn,n)
        pos=p[None]+n[None]*(np.arange(28,dtype=np.float32)-13.5)[:,None,None,None]
        lo=np.floor(np.nanmin(pos,axis=(0,1,2))).astype(int)[::-1]-1
        hi=np.ceil(np.nanmax(pos,axis=(0,1,2))).astype(int)[::-1]+2
        size=tuple(hi-lo)
        for dtype in (np.uint8,np.uint16):
            V=rng.integers(0,np.iinfo(dtype).max+1,size,dtype)
            raw,out,inside=sample(xyz,scale,box,V,mode,origin=lo)
            raw2,out2,inside2=reslice(p,n,V,origin=lo)
            np.testing.assert_array_equal(inside,np.isfinite(p).all(-1))
            np.testing.assert_array_equal(inside,inside2)
            np.testing.assert_array_equal(raw,raw2)
            np.testing.assert_array_equal(out,out2)
            np.testing.assert_array_equal(out,np.rint(np.nan_to_num(raw)).astype(dtype))
            coords=np.moveaxis(pos[...,::-1]-lo,-1,0)
            ext=map_coordinates(V,coords,order=1,mode='constant',cval=np.nan,output=np.float64,prefilter=False)
            delta=np.abs(ext-raw)
            max_delta=float(np.nanmax(delta))
            count=int((np.rint(np.nan_to_num(ext))!=out).sum())
            print("0343 synthetic intensity",mode,str(dtype),"samples",int(inside.sum())*28,"max SciPy delta",max_delta,"rounded mismatches",count)
            assert max_delta<1e-6*np.iinfo(dtype).max
    print("PASS 0343 full raster support, point queries, direct vs prepared ray sampling, SciPy sanity check")

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Run without Python optimization so that assertions execute")
    t=time.perf_counter()
    synthetic()
    if len(sys.argv)>1:
        real0343(Path(sys.argv[1]))
    print("elapsed seconds",round(time.perf_counter()-t,3))
