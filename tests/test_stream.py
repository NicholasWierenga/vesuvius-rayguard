"""Streamed solve, assembly, sampling and rollback regression tests."""
import json
import subprocess
import sys

import numpy as np
import pytest
import tifffile
import zarr

from rayguard.grid import Grid
from rayguard.guard import check
from rayguard.render import render
from rayguard.stream import render_stream


def plane():
    y, x = np.indices((6,6))
    g = Grid(np.stack((10*x+3,10*y+3,25+0*x),-1), (.1,.1))
    z, y, x = np.ogrid[:64,:64,:64]
    return g, (3*z+y+x).astype('u1')


def compare(a, b):
    assert json.loads((a/'render.json').read_text()) == json.loads((b/'render.json').read_text())
    relative = sorted(p.relative_to(a) for p in a.rglob('*.tif'))
    assert relative == sorted(p.relative_to(b) for p in b.rglob('*.tif'))
    for f in relative:
        left, right = tifffile.imread(a/f), tifffile.imread(b/f)
        assert left.shape == right.shape and left.dtype == right.dtype
        assert left.tobytes() == right.tobytes()
    with np.load(a/'geometry.npz') as left, np.load(b/'geometry.npz') as right:
        assert set(left.files) == set(right.files)
        for key in left.files:
            u, v = left[key], right[key]
            assert u.shape == v.shape and u.dtype == v.dtype and u.tobytes() == v.tobytes(), key


def test_mixed_seams_and_sliced_reads(tmp_path):
    # Entirely unsupported, partially supported and dense tiles. The bend
    # crosses a four-way junction on BOTH the solve and the read windows.
    y, x = np.indices((24,24))
    z = 39 + 14*np.exp(-.5*(x-16)**2) + 3*np.sin(.25*y)
    m = np.ones_like(y)
    m[:10,:10] = 0
    m[17,12] = 0
    g = Grid(np.stack((10*x+18,10*y+20,z), -1), (.1,.1), m)
    z, y, x = np.ogrid[32:65,19:228,20:227]
    ct = (x*79+z*347+y+11).astype('u2')
    box = (0,0,236,217)
    opts = dict(origin=(32,19,20), layers=35, step=.8, flip=True, tile_step=80)
    a, b = tmp_path/'reference', tmp_path/'joined'
    info = render(g, ct, box, a, **opts)
    shapes = []
    rays = g.rays

    def bounded_rays(tile, *args):
        shapes.append(tile[2:])
        assert max(tile[2:]) <= 81
        return rays(tile, *args)

    g.rays = bounded_rays
    got = render_stream(g, ct, box, b, **opts)
    assert len(shapes) == 9 and got == info
    assert got['changed_rays'] and got['outside_samples']
    assert got['positive_offsets_gained'] and got['positive_offsets_lost']
    assert got['new_triangle_sites'] == 0
    compare(a, b)
    status = tifffile.imread(b/'status.tif')
    assert set(np.unique(status)) == {0,1,3}
    assert not status[:,:81,:81].any()
    with np.load(b/'geometry.npz') as geom:
        assert geom['before'][159:161,159:161].any()
        assert not np.any(geom['after'] & ~geom['before'])
        for field, flags, limits in (('original','before','prior_limits'), ('direction','after','limits')):
            expected, lim = check(geom['xyz'], geom[field], geom['valid'],
                                  float(max(abs(geom['offsets']))), intervals=True)
            np.testing.assert_array_equal(geom[flags], expected)
            np.testing.assert_array_equal(geom[limits], lim)
        for k, t in enumerate(geom['offsets']):
            positive = lim[..., int(t>=0)] > abs(t)
            np.testing.assert_array_equal(status[k] == 3, positive & (status[k] > 0))


@pytest.mark.parametrize('box', [(0,0,1,33), (0,0,33,1), (0,0,1,1)])
def test_thin_geometry_has_no_incident_triangles(tmp_path, box):
    g, ct = plane()
    a, b = tmp_path/'a', tmp_path/'b'
    render(g, ct, box, a, layers=3, tile_step=9)
    out = render_stream(g, ct, box, b, layers=3, tile_step=9)
    assert out['warning_pixels'] == box[2]*box[3] and not out['locally_positive_samples']
    compare(a, b)


@pytest.mark.parametrize('edge,reason', [(True,'locked borders'), (False,'escaped rollback')])
def test_faulty_solver_is_rejected_and_cleaned(tmp_path, edge, reason):
    g, ct = plane()

    def fault(p, n, v, depth, lock_border):
        assert lock_border
        d = n.copy()
        # At depth 13.5 a 9-degree interior tilt still folds this unit grid.
        # Keep the angle legal so the test reaches the independent prism check.
        angle = np.deg2rad(9.)
        d[0 if edge else 3, 3] = (np.sin(angle), 0, np.cos(angle))
        return d, np.zeros(v.shape, 'u1')  # Never trust solver-supplied flags.

    with pytest.raises(RuntimeError, match=reason):
        render_stream(g, ct, (1,1,14,11), tmp_path/'failed', tile_step=20, solver=fault)
    assert not list(tmp_path.iterdir())


def test_shared_coordinates_are_checked(tmp_path):
    g, ct = plane()
    rays = g.rays

    def changed(tile):
        p, n, valid = rays(tile)
        if tile[0]:
            p[:,0,0] += .125
        return p, n, valid

    g.rays = changed
    with pytest.raises(RuntimeError, match='Inconsistent shared xyz'):
        render_stream(g, ct, (0,0,20,13), tmp_path/'failed', tile_step=10)
    assert not list(tmp_path.iterdir())


def test_validation_and_empty_result_cleanup(tmp_path):
    g, ct = plane()
    out = tmp_path/'failed'
    for stride in (0,1,1025,None):
        with pytest.raises(ValueError):
            render_stream(g, ct, (0,0,5,5), out, tile_step=stride)
    with pytest.raises(ValueError, match='No supported'):
        render_stream(g, ct, (51,51,5,5), out)
    with pytest.raises(ValueError, match='No voxels'):
        render_stream(g, ct, (0,0,5,5), out, origin=(200,200,200))
    assert not list(tmp_path.iterdir())
    with pytest.raises(FileExistsError):
        render_stream(g, ct, (0,0,5,5), tmp_path)


def test_stream_cli_zarr(tmp_path):
    g, ct = plane()
    mesh = tmp_path/'plane.tifxyz'
    mesh.mkdir()
    for i, axis in enumerate('xyz'):
        tifffile.imwrite(mesh/(axis+'.tif'), g.p[...,i])
    (mesh/'meta.json').write_text(json.dumps(dict(scale=[.1,.1], format='tifxyz')))
    src = tmp_path/'volume.zarr'/'0'
    zarr.create_array(store=str(src), data=ct, chunks=(16,16,16), zarr_format=2)
    out = tmp_path/'result'
    cmd = [sys.executable,'-m','rayguard',str(mesh),str(src),str(out),'--stream',
           '--roi','1','1','43','42','--layers','5','--tile-step','19','--flip-normals']
    report = json.loads(subprocess.check_output(cmd))
    assert report['lock_border'] and report['tile_step'] == 19
    assert report['supported_samples'] == 43*42*5 == report['locally_positive_samples']
    assert np.all(tifffile.imread(out/'status.tif') == 3)
