"""Endianness of a complete OME-Zarr v2 source must not change measured values."""
import numpy as np
import pytest
import tifffile
import zarr

from rayguard.grid import Grid
from rayguard.render import render
from rayguard.stream import render_stream


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("mode", ["guard", "preserve"])
def test_foreign_endian_uint16_zarr(tmp_path, streaming, mode):
    z,y,x = np.ogrid[:48,:29,:39]
    raw = (1000+257*z+17*y+5*x).astype(np.uint16)
    order = np.dtype('u2').newbyteorder('S')
    root = tmp_path/'scan.ome.zarr'
    group = zarr.open_group(str(root),mode='w',zarr_format=2)
    group.create_array('0',data=raw.astype(order),order='F',chunks=(9,11,13))
    volume = zarr.open_array(str(root/'0'),mode='r')
    np.testing.assert_array_equal(volume[1:3,2:8,5:16],raw[1:3,2:8,5:16])
    j,i = np.indices((20,25),dtype=np.float32)
    points = np.stack((i+4, j+3, np.full_like(i,23.25)), -1)
    grid = Grid(points,(1.,1.))
    box = (1,1,20,15)
    kwargs = dict(mode=mode, tile_step=7, flip=True, layers=8)
    expected = render(grid,raw,box,tmp_path/'expected',**kwargs)
    writer = render_stream if streaming else render
    actual = writer(grid,volume,box,tmp_path/'actual',**kwargs)
    assert actual == expected and actual['dtype']=='uint16'
    for p in (tmp_path/'expected').rglob('*.tif'):
        result = tifffile.imread(tmp_path/'actual'/p.relative_to(tmp_path/'expected'))
        original = tifffile.imread(p)
        assert result.dtype == original.dtype
        np.testing.assert_array_equal(result,original)
    with np.load(tmp_path/'expected/geometry.npz') as a, np.load(tmp_path/'actual/geometry.npz') as b:
        for name in a.files:
            np.testing.assert_array_equal(a[name],b[name])


@pytest.mark.parametrize("dt", ["<i2",">i2",">u4",">f4"])
def test_other_types_remain_unsupported(tmp_path,dt):
    array = np.zeros((2,2,2),dtype=dt)
    for writer in (render,render_stream):
        with pytest.raises(ValueError,match="uint8 or uint16"):
            writer(None,array,(0,0,2,2),tmp_path/'invalid')
        assert not (tmp_path/'invalid').exists()
