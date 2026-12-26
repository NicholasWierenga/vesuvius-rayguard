"""Prevent silent combination of same-named volumes with different local CT content."""
import json
import numpy as np
import pytest

from rayguard.blocks import export
from rayguard.grid import Grid
from rayguard.render import render
from rayguard.stream import render_stream


def test_source_probe_catches_every_ray_moved(tmp_path):
    i,j = np.indices((10,12),dtype=np.float32)
    xyz = np.stack((6*j+15.,5*i+15.,31+8.2*np.cos((j-5)*.95)+.35*np.sin(i)),-1)
    mask = np.ones((20,36),np.uint8)
    mask[4,6] = mask[12,21] = 0
    grid = Grid(xyz,[1/6,1/5],mask)
    z,y,x = np.ogrid[:74,:86,:109]
    ct = (1000+91*z+17*y+5*x).astype('u2')
    box = (1,2,50,35)
    source = dict(mesh='curve.tifxyz',group='scan.ome.zarr',array='0')
    a = render(grid,ct,box,tmp_path/'reference',mode='bicubic',source=source)
    b = render(grid,ct+1024,box,tmp_path/'other',source=source)
    assert b['changed_rays']==b['valid_pixels'] and b['valid_pixels']>0
    assert a['center_samples_sha256']!=b['center_samples_sha256']
    with pytest.raises(ValueError,match='Different CT values'):
        export(tmp_path/'reference',tmp_path/'other',tmp_path/'bad',side=3,margin=2)
    assert not (tmp_path/'bad').exists()
    c = render(grid,ct,box,tmp_path/'right',source=source)
    assert a['center_samples_sha256']==c['center_samples_sha256']
    out = export(tmp_path/'reference',tmp_path/'right',tmp_path/'good',side=3,margin=2)
    assert out['checked_center_samples']
    assert out['counts']['extra']>0 and out['counts']['native']>0
    # Older folders lack the optional fingerprint and retain existing behavior.
    path=tmp_path/'reference'/'render.json'
    meta=json.loads(path.read_text())
    del meta['center_samples_sha256']
    path.write_text(json.dumps(meta))
    old=export(tmp_path/'reference',tmp_path/'right',tmp_path/'legacy',side=3,margin=2)
    assert not old['checked_center_samples']


def test_center_probe_is_direction_order_tile_and_endian_independent(tmp_path):
    i,j=np.indices((20,22),dtype=np.float32)
    grid=Grid(np.stack((10*j+8,10*i+6,31+7*np.cos(.85*j)),axis=-1),(.1,.1))
    z,y,x=np.ogrid[:68,:224,:256]
    ct=(1000+209*z+11*y+9*x).astype('u2')
    box=(6,4,173,175)
    a=render(grid,ct,box,tmp_path/'default',mode='bicubic')
    b=render_stream(grid,ct.astype(np.dtype('u2').newbyteorder('S')),box,tmp_path/'stream',
                    mode='guard',tile_step=37,flip=True)
    assert a['center_samples_sha256']==b['center_samples_sha256']
