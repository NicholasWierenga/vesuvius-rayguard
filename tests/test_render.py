import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import tifffile
import zarr

from rayguard.grid import Grid
from rayguard.render import render



def fixture():
    iy, ix = np.indices((6, 8))
    p = np.stack((10*ix+15, 10*iy+12, iy*0+24), -1).astype('f')
    z, y, x = np.ogrid[:56, :84, :96]
    return p, (200*z+3*y+x).astype('u2')


def read_stack(folder):
    return np.stack([tifffile.imread(a) for a in sorted((folder / 'layers').glob('*.tif'))])


def test_cli_tifxyz_to_tiffs(tmp_path):
    xyz, ct = fixture()
    mesh = tmp_path / 'plane.tifxyz'
    mesh.mkdir()
    for i, axis in enumerate('xyz'):
        tifffile.imwrite(mesh / (axis+'.tif'), xyz[..., i])
    (mesh / 'meta.json').write_text(json.dumps(dict(scale=[.1,.1], format='tifxyz')))
    array = tmp_path / 'ct.zarr' / '0'
    zarr.create_array(str(array), data=ct, chunks=(16,16,16), zarr_format=2)
    out = tmp_path / 'output'
    subprocess.run([sys.executable, '-m', 'rayguard', str(mesh), str(array), str(out),
                    '--roi','0','0','70','50','--layers','29','--flip-normals'], check=True)
    stack = read_stack(out)
    assert stack.shape == (29,50,70) and stack.dtype == ct.dtype
    assert (tifffile.imread(out / 'status.tif') == 3).all()
    with np.load(out / 'geometry.npz') as geom:
        assert geom['offsets'][0] == 14
        np.testing.assert_array_equal(geom['original'], geom['direction'])
        assert abs(int(stack[14,0,0])-(24*200+12.5*3+15.5)) <= 1
        assert np.allclose(np.diff(stack.astype(int),axis=0), -200, atol=1)
    with pytest.raises(FileExistsError):
        render(Grid.read(mesh), ct, (0,0,5,5), out)


def test_edges_invalid_and_crop_origin(tmp_path):
    xyz, ct = fixture()
    mask = np.ones(xyz.shape[:2], 'u1')
    mask[2,2] = 0
    grid = Grid(xyz,(.1,.1),mask)
    out = tmp_path / 'crop'
    box = (0,0,80,60)
    info = render(grid, ct[13:,7:,5:], box, out, origin=(13,7,5))
    stack = read_stack(out)
    assert info['outside_samples'] > 0
    status = tifffile.imread(out/'status.tif')
    assert np.all(status[0] == 0) and np.all(status[:, 20,20] == 0)
    assert not np.any(stack[:, 20,20])
    assert status[14,0,0] == 3
    assert not np.any(status[:, :, -10:])
    with pytest.raises(ValueError):
        render(grid, ct, (-1, 0, 3, 3), tmp_path / 'bad')
    with pytest.raises(ValueError):
        render(grid, ct, (0,0,3,3), tmp_path / 'bad', step=-1)


def test_real_demo_if_cached(tmp_path):
    import os
    if not os.environ.get('RAYGUARD_CACHE'):
        pytest.skip('Set RAYGUARD_CACHE after reproducing the benchmark')
    from evidence.benchmark import prepare
    from evidence.crops import crop
    from evidence.data import mesh
    cache = Path(os.environ['RAYGUARD_CACHE'])
    patches = json.loads((Path(__file__).parents[1]/'evidence/patches.json').read_text())
    for key in ('1447','0841','0009B','0800'):
        grid = Grid.read(mesh(cache,key))
        for j, patch in enumerate(patches[key]['patches']):
            ct, origin = crop(cache,key,grid,patch['box'])
            out = tmp_path / (key+str(j))
            info = render(grid,ct,patch['box'],out,origin=origin)
            _, _, _, samples, record = prepare(cache,key,patch,grid)
            assert info['after_cells'] == record['geometry']['guard']['cells']
            assert info['supported_samples'] == 28*80*80
            np.testing.assert_array_equal(read_stack(out), samples['guard'][2])
            assert np.all(tifffile.imread(out/'status.tif') > 0)
            if key == '0009B' and j == 0:
                from evidence.seams import seam
                audit = seam(grid, patch['box'])
                assert audit['naive']['new_sites'] > 0
                joined = tmp_path / 'joined'
                info = render(grid, ct, patch['box'], joined, origin=origin, tile_step=40)
                assert info['after_cells'] == audit['four']['affected']
                assert info['lock_border'] and info['new_triangle_sites'] == 0
                with np.load(joined / 'geometry.npz') as geom:
                    from rayguard.guard import check
                    flags, lim = check(geom['xyz'],geom['direction'],geom['valid'],13.5,True)
                    np.testing.assert_array_equal(geom['after'],flags)
                    np.testing.assert_array_equal(geom['limits'],lim)
            if patch['group'] == 'control':
                np.testing.assert_array_equal(read_stack(out), samples['bicubic'][2])
