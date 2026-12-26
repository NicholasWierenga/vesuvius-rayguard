"""Repeated reversals on both axes stress the cone through nested updates."""
import numpy as np
import pytest

from rayguard.grid import Grid
from rayguard.guard import correct, check
from rayguard.tiles import tiled


@pytest.mark.parametrize('depth', [1., 13.5, 128.])
def test_nested_reversals_through_solver_and_seams(depth):
    path = np.array([0, 2, 4, 6, 5, 7, 9, 8, 7, 9, 10, 12, 11, 13])
    y, x = np.meshgrid(path[::-1], path, indexing='ij')
    xyz = 64 + x[..., None]*[2, 2, -3] + y[..., None]*[3, -1, -2]
    valid = np.ones(x.shape, 'u1')
    valid[6, 5] = 0
    grid = Grid(xyz, (1, 1), valid)
    p, n, ok = grid.rays((0, 0, 13, 13))
    for d, before in (correct(p, n, ok, depth), tiled(p, n, ok, depth, 5)):
        assert before.any()
        assert not (check(p, d, ok, depth)[0] & ~before).any()
        a, b = n[ok].astype(float), d[ok].astype(float)
        turn = np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a*b).sum(-1))
        assert np.max(turn) <= np.deg2rad(10)
        assert np.allclose(np.linalg.norm(b, axis=-1), 1, atol=3e-7, rtol=0)
        np.testing.assert_array_equal(d[~ok], n[~ok])
