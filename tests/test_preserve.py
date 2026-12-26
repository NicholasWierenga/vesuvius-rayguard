"""Strict interval guarantees on irregular grids, short partial tiles and odd stacks."""
import numpy as np
import pytest
import tifffile

from rayguard.grid import Grid, unit
from rayguard.guard import check
from rayguard.preserve import correct
from rayguard.render import render
from rayguard.stream import render_stream
from rayguard.tiles import tiled


@pytest.mark.parametrize('seed', [6, 91, 250])
@pytest.mark.parametrize('stride', [None, 11])
def test_signed_continuous_guarantee(seed, stride):
    rng = np.random.default_rng(seed)
    y,x = np.indices((23,37),dtype='f')
    p = np.stack([x,y,30+.1*np.cos(y/2)],-1)
    d = unit(np.stack([-.32*np.tanh((x-15)*.7),-.25*np.sin(y/4),x*0+1],-1)
             + rng.normal(0,.018,p.shape)).astype('f')
    valid = rng.random(x.shape) > .05
    p[~valid]=d[~valid]=0
    original = d.copy()
    T = 11.375
    before,old = check(p,d,valid,T,True)
    assert before.any()
    if stride:
        result,_ = tiled(p,d,valid,T,stride,solver=correct)
        np.testing.assert_array_equal(result[::stride],d[::stride])
        np.testing.assert_array_equal(result[:,::stride],d[:,::stride])
    else:
        result,_ = correct(p,d,valid,T)
    bits,limits = check(p,result,valid,T,True)
    assert not np.any(bits & ~before)
    assert not np.any((limits < old) & (limits <= T))
    assert not np.any((limits<0) != (old<0))
    np.testing.assert_array_equal(original,d)
    np.testing.assert_array_equal(result[~valid],d[~valid])
    assert np.max(np.linalg.norm(result[valid]-d[valid],axis=-1)) < 2*np.sin(np.deg2rad(5))
    assert np.max(np.abs(np.linalg.norm(result[valid],axis=-1)-1)) < 2e-6
    assert np.any(result!=d)


def test_strict_stream_meets_classic_across_read_halo(tmp_path):
    yy,xx=np.indices((21,9))
    p=np.stack([xx*10+17, yy*10+15, 40+12*np.exp(-.5*(yy-16)**2)+4*np.sin(xx*.4)],-1)
    g=Grid(p,(.1,.1))
    volume=np.broadcast_to(np.arange(96,dtype='u1')[:,None,None],(96,240,120))
    box=(0,0,75,187)
    opts=dict(mode='preserve',layers=25,step=1.125,tile_step=40)
    mem,stream=tmp_path/'memory',tmp_path/'stream'
    r=render(g,volume,box,mem,**opts)
    q=render_stream(g,volume,box,stream,**opts)
    assert r == q
    assert r['positive_offsets_lost']==r['new_triangle_sites']==r['outside_samples']==0
    assert r['before_cells'] > 0
    assert r['supported_samples']==75*187*25
    for p in mem.rglob('*.tif'):
        np.testing.assert_array_equal(tifffile.imread(p),tifffile.imread(stream/p.relative_to(mem)))
    with np.load(mem/'geometry.npz') as a,np.load(stream/'geometry.npz') as b:
        for name in a.files:
            np.testing.assert_array_equal(a[name],b[name])
        mid=tifffile.imread(mem/'layers'/'12.tif')
        np.testing.assert_array_equal(mid,np.rint(a['xyz'][...,2]))
