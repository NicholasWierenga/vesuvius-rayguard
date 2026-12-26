"""Complete-profile extraction with raw intensities, provenance and reversible depth order."""
import json

import numpy as np
import pytest
import tifffile

from rayguard.grid import Grid
from rayguard.profiles import extract
from rayguard.render import render


@pytest.mark.parametrize('flip', [False,True])
def test_profile_readback(tmp_path,flip):
    y,x=np.indices((7,8))
    p=np.stack([x*5+8,y*5+9,y*0+17],-1)
    grid=Grid(p,(.2,.2))
    ct=np.broadcast_to(np.arange(50,dtype='u1')[:,None,None],(50,58,62))
    out=tmp_path/'src'
    render(grid,ct,(2,5,20,25),out,layers=7,flip=flip,mode='preserve')
    saved=tmp_path/'profiles.npz'
    stats=extract(out,saved)
    assert stats['profiles']==stats['complete']==stats['accepted']==500
    with np.load(saved,allow_pickle=False) as a:
        assert a['intensity'].shape==(500,7)
        assert not a['rejection_bits'].any() and not a['endpoint_bits'].any()
        np.testing.assert_array_equal(a['canvas_yx'][0],[5,2])
        assert json.loads(a['render_metadata'].item())['mode']=='preserve'
        np.testing.assert_array_equal(a['intensity'][0],np.arange(14,21)[::(-1 if flip else 1)])
    with pytest.raises(ValueError):
        extract(out,saved)
    kept=tmp_path/'none.npz'
    assert extract(out,kept,min_gap=1.1)['accepted']==0
    with np.load(kept) as a:
        assert a['intensity'].shape==(0,7)
        assert (a['rejection_bits']==2).all()


def test_reject_incomplete_and_malformed(tmp_path):
    y,x=np.indices((7,8))
    p=np.stack([x*5+8,y*5+9,y*0+17],-1)
    grid=Grid(p,(.2,.2))
    ct=np.zeros((21,58,62),'u1')
    out=tmp_path/'src'
    render(grid,ct,(2,5,20,25),out,layers=11)
    assert extract(out,tmp_path/'empty.npz')['complete']==0
    tifffile.imwrite(out/'status.tif',np.zeros((11,1,1),'u1'))
    with pytest.raises(ValueError,match='status'):
        extract(out,tmp_path/'malformed.npz')
