"""Operator regressions. Only in-memory synthetic surfaces and intensities."""
import numpy as np
import tifffile

from rayguard.grid import Grid
from rayguard.render import render


def test_antiparallel_average_does_not_break_rotation_cap(tmp_path):
    # One reversed span. The local Gaussian mean on that span is opposite
    # the original normal, so its tangential direction is unspecified.
    y, x = np.indices((6, 8))
    xx = np.array([0, 2, 4, 6, 5, 7, 9, 11])[x]
    xyz = 50 + xx[..., None]*[2, 2, -3] + y[..., None]*[3, -1, -2]
    grid = Grid(xyz, (1., 1.))
    ct = np.broadcast_to(np.arange(110, dtype='u1'), (110, 110, 110))
    out = tmp_path / 'fold'
    info = render(grid, ct, (0, 0, 7, 5), out, layers=3)
    assert info['before_cells'] == 8
    assert info['new_triangle_sites'] == 0
    assert info['max_tilt_degrees'] <= 10
    with np.load(out / 'geometry.npz') as data:
        n, d = (data[k].astype(float) for k in ('original', 'direction'))
        dot = np.sum(n*d, axis=-1)
        lengths = np.linalg.norm(n, axis=-1)*np.linalg.norm(d, axis=-1)
        assert np.min(dot/lengths) >= np.cos(np.deg2rad(10.))


def test_missing_geometry_zero_ct_and_unresolved_rays_are_distinct(tmp_path):
    # Preserve a 2x2 island and a larger block of vertices. Each good vertex
    # has a 2x3 mask block. One zero anywhere invalidates its vertex.
    y, x = np.indices((5, 8))
    xyz = np.stack((x+2, y+2, np.full_like(x, 1)), axis=-1)
    mask = np.full((10, 24), 255, dtype='u1')
    good = (x >= 4) | ((x < 2) & (y < 2))
    mask[1::2, 2::3][~good] = 0
    grid = Grid(xyz, (1., 1.), mask)
    out = tmp_path / 'island'
    info = render(grid, np.zeros((3, 12, 12), 'u2'), (0, 0, 7, 4), out, layers=5)
    assert info['valid_pixels'] == 13 and info['warning_pixels'] == 1
    expected = np.zeros((5, 4, 7), 'u1')
    expected[1:4, 0, 0] = 1
    expected[1:4, :, 4:] = 3
    np.testing.assert_array_equal(tifffile.imread(out / 'status.tif'), expected)
    for path in (out / 'layers').glob('*.tif'):
        assert not tifffile.imread(path).any()
    with np.load(out / 'geometry.npz') as data:
        assert (data['limits'][0, 0] == -1).all()
        assert (data['xyz'][~data['valid']] == 0).all()
        assert (data['direction'][~data['valid']] == 0).all()
        assert not data['before'].any() and not data['after'].any()
