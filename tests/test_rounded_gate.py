"""The straight-ray model can pass while rounded trajectories collapse."""
import numpy as np
import pytest
from rayguard.guard import check
from rayguard.rounded_gate import build,repair
from evidence.rounded import exact

T=np.arange(28,dtype='f')-13.5


@pytest.fixture(scope='module',autouse=True)
def kernels(tmp_path_factory):
    build()
    exact.build(tmp_path_factory.mktemp('integer'))


def planar(h,w):
    y,x=np.indices((h,w))
    p=np.stack((x+8192,y+8192,8192+0*x),-1).astype('f')
    n=np.zeros_like(p)
    n[...,2]=1.
    return p,n,np.ones((h,w),bool)


def outcome(p,d,v):
    sides,full,prefix=exact.steps(p+T[:,None,None,None]*d,v)
    return np.bitwise_or.reduce(full),~exact.incident(prefix)


@pytest.mark.parametrize('sign',[-1,1])
@pytest.mark.parametrize('mode',['guard','preserve'])
def test_two_rays_at_same_rounded_site(sign,mode):
    p,n,v=planar(2,2)
    a=np.float32((1-.00011)/27)
    d=n.copy()
    d[:,0,0]=sign*a
    d[:,1,0]=-sign*a
    d[...,2]=np.sqrt(1-a*a)
    assert not check(p,d,v,13.5)[0].any()
    assert outcome(p,d,v)[0].any()
    hold=d.copy()
    step,log=repair(p,n,d,v,T,mode=mode)
    reverse,audit=repair(p,n,d,v,T[::-1],exhaustive=True,mode=mode)
    assert np.array_equal(step,reverse)
    assert np.array_equal(hold,d)
    assert log['violations']==audit['violations']>0
    assert not outcome(p,step,v)[0].any()
    assert not check(p,step,v,13.5)[0].any()
    assert not np.shares_memory(step,d)


@pytest.mark.parametrize('seed',range(12))
def test_sparse_signed_contact_lattice(seed):
    rng=np.random.default_rng(1100+seed)
    h,w=rng.integers(4,11,size=2)
    p,n,v=planar(h,w)
    v[rng.random(v.shape)<.12]=False
    n[~v]=0
    p[~v]=0
    a=np.float32((1-rng.uniform(.00001,.002))/27)
    d=n.copy()
    d[...,0]=rng.choice([-a,a],size=w)[None,:]
    d[...,1]=rng.choice([-a,a],size=h)[:,None]
    d[...,2]=np.sqrt(1-2*a*a)
    d[~v]=0
    assert not check(p,d,v,13.5)[0].any()
    for reset in (True,False):
        first,stats=repair(p,n,d,v,T,mode='preserve',reset_only=reset)
        second,extra=repair(p,n,d,v,T,mode='preserve',reset_only=reset,exhaustive=True)
        assert np.array_equal(first,second)
        assert stats['violations']==extra['violations']
        assert np.array_equal(first[~v],n[~v])
        assert not outcome(p,first,v)[0].any()
        assert not check(p,first,v,13.5)[0].any()


@pytest.mark.parametrize('bad', ['offset','norm','nan','lock','mode','unsupported'])
def test_refusal_on_bad_input(bad):
    p,n,v=planar(3,3)
    d=n.copy()
    t=T
    kw={}
    if bad=='offset': t=t*2
    if bad=='norm': d[1,1]*=.9
    if bad=='nan': p[1,1]=np.nan
    if bad=='mode': kw.update(mode='unknown')
    if bad=='lock':
        d[0,0]=[.01,0,np.sqrt(.9999)]
        kw.update(lock_border=True)
    if bad=='unsupported':
        v[1,1]=False
        d[1,1]=0
    with pytest.raises(ValueError): repair(p,n,d,v,t,**kw)


def test_hole_boundary_and_read_only_source():
    p,n,v=planar(11,13)
    v[2:4,4:7]=False
    n[~v]=0;p[~v]=0
    d=n.copy()
    d[5,5,0]=.01
    d[5,5,2]=np.sqrt(.9999)
    for a in (p,n,v,d):a.setflags(write=False)
    out,stats=repair(p,n,d,v,T,lock_border=True)
    np.testing.assert_array_equal(out,d)
    assert not stats['violations']
    assert stats['shortcuts']>0
    clear,stats=repair(p,n,n,v,T,lock_border=True)
    assert not stats['enumerated'] and np.array_equal(clear,n)


@pytest.mark.parametrize('mode',['guard','preserve'])
def test_renderer_opt_in_and_flip(tmp_path,mode):
    from rayguard.render import render
    from rayguard.grid import Grid
    import tifffile
    y,x=np.indices((12,12),dtype='f')
    p=np.stack((x+5,y+5,x*0+20),-1)
    grid=Grid(p,[1.,1.])
    ct=np.broadcast_to(np.arange(48,dtype=np.uint16)[:,None,None],(48,24,24))
    box=(1,1,8,8)
    report=render(grid,ct,box,tmp_path/'out',mode=mode,flip=True,rounded_gate=True)
    original=render(grid,ct,box,tmp_path/'original',mode=mode)
    assert report['rounded_gate']['repaired_rays']==0
    assert 'rounded_gate' not in original
    for j in range(28):
        a=tifffile.imread(tmp_path/'out/layers'/f'{j:02d}.tif')
        b=tifffile.imread(tmp_path/'original/layers'/f'{27-j:02d}.tif')
        np.testing.assert_array_equal(a,b)
    for kwargs in (dict(layers=27),dict(step=.5),dict(mode='linear'),dict(tile_step=8)):
        with pytest.raises(ValueError):
            render(grid,ct,box,tmp_path/'invalid',rounded_gate=True,**kwargs)
        assert not (tmp_path/'invalid').exists()


def test_real_841_if_cached(tmp_path):
    import os
    from pathlib import Path
    from evidence.data import mesh
    from evidence.crops import crop
    from rayguard.grid import Grid
    from rayguard.render import render
    import tifffile
    if 'RAYGUARD_CACHE' not in os.environ:
        pytest.skip('Original test cache not requested')
    cache=Path(os.environ['RAYGUARD_CACHE'])
    grid=Grid.read(mesh(cache,'0841'))
    box=(600,1760,80,80)
    ct,origin=crop(cache,'0841',grid,box)
    prior=render(grid,ct,box,tmp_path/'before',origin=origin)
    report=render(grid,ct,box,tmp_path/'after',origin=origin,rounded_gate=True)
    assert prior['after_cells']==report['after_cells']==1325
    assert report['rounded_gate']['repaired_rays']==2
    with np.load(tmp_path/'after/geometry.npz') as g:
        base=outcome(g['xyz'],g['original'],g['valid'])[0]
        after=outcome(g['xyz'],g['direction'],g['valid'])[0]
        assert not (after&~base).any()
        assert np.count_nonzero(after)==1325
    for name in ['status.tif']+[f'layers/{j:02d}.tif' for j in range(28)]:
        np.testing.assert_array_equal(tifffile.imread(tmp_path/'before'/name),tifffile.imread(tmp_path/'after'/name))
