"""The exact reviewer must canonicalize actual signed depths and warning pages together."""
import json
import numpy as np
import pytest

from evidence.rounded.verify import geometry
from rayguard.render import render


class _NearFold:
    size = (80,80)
    def rays(self, box, mode):
        y,x=np.indices((80,80),dtype=np.float32)
        p=np.stack((x+21,y+21,x*0+24),-1)
        dx=-.14*np.tanh((x-39.)/.75)
        n=np.stack((dx,x*0,np.sqrt(1-dx*dx)),-1)
        return p,n,np.ones((80,80),bool)


def test_verifier_preserves_depth_sign_on_reversed_step(tmp_path):
    v=np.zeros((55,128,128),dtype='u1')
    for label,flip in (('forward',False),('reverse',True)):
        render(_NearFold(),v,(0,0,80,80),tmp_path/label,mode='bicubic',flip=flip)
    a,b=[geometry(tmp_path,label) for label in ('forward','reverse')]
    for k in a:
        np.testing.assert_array_equal(a[k],b[k])
    assert (a['limits'][...,1] <= 13.5).any() and (a['limits'][...,0] > 13.5).all()
    file=tmp_path/'reverse'/'render.json'
    meta=json.loads(file.read_text())
    meta['offsets_along_geometric_normal_voxels'].reverse()
    file.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='Offset order'):
        geometry(tmp_path,'reverse')
