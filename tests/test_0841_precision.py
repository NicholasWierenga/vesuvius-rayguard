"""Independent model and rounded-coordinate check. Only the cached mesh is read."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from rayguard.grid import Grid
from rayguard.guard import check, correct


def _det(q, d):
    # Clockwise square vertices. At each right-angle vertex use both adjacent
    # edges and each of the three depth columns, on both triangulations.
    def corners(x):
        return np.stack((x[:-1, :-1], x[:-1, 1:], x[1:, 1:], x[1:, :-1]), -2)

    q, d = corners(q.astype(float)), corners(d.astype(float))
    u, v = np.roll(q, -1, -2)-q, np.roll(q, 1, -2)-q
    return np.stack([np.linalg.det(np.stack((u, v, np.roll(d, j, -2)), -1))
                     for j in (0, -1, 1)], -1)


def _model_bits(p, d):
    # Fit J(z) at z = -1, 0, 1 for z = depth/13.5. Check each quadratic
    # at both ends and its bounded minimum, independently of the root solver.
    x, v = p.astype(float), d.astype(float)
    lo, c, hi = (_det(x+t*v, v) for t in (-13.5, 0., 13.5))
    a, b = .5*(hi+lo)-c, .5*(hi-lo)
    z = np.clip(np.divide(-b, 2*a, out=np.zeros_like(b), where=a > 0), -1, 1)
    low = np.minimum(np.minimum(lo, hi), c + z*(b+a*z))
    return ((low <= 0).any(-1) * [1, 2, 4, 8]).sum(-1)


def _outer_pair(p, d, sign):
    # Round global positions exactly where the intensity sampler does.
    tip = (p + np.float32(sign*13.5)*d).astype(float)
    prev = (p + np.float32(sign*12.5)*d).astype(float)
    return tip, sign*(tip-prev)


def test_rounded_depth_step_can_be_tangent_with_all_edges_separated():
    # Every edge is at least one voxel. The model depth vector is slightly
    # steeper than (1,0,1), but its two rounded increments are identical.
    y, x = np.indices((2, 2))
    p = np.stack((10240+x, 5+y, 10240+x), -1).astype('f')
    n = np.array([1., 0., 1.000002])
    d = np.broadcast_to((n/np.linalg.norm(n)).astype('f'), p.shape)
    assert not _model_bits(p, d).any()
    tip, step = _outer_pair(p, d, -1)
    assert np.all(_det(tip, d) > 0)
    np.testing.assert_array_equal(step[..., 0], step[..., 2])
    np.testing.assert_array_equal(_det(tip, step), 0)


def test_0841_guard_quantized_outer_pair():
    cache = os.environ.get('RAYGUARD_CACHE')
    if not cache:
        pytest.skip('Set RAYGUARD_CACHE to the local benchmark cache')
    root = Path(__file__).resolve().parents[1]
    prefix = json.loads((root/'sources.json').read_text())['0841']['mesh']
    pins = json.loads((root/'evidence'/'objects.json').read_text())
    for name in ('meta.json', 'x.tif', 'y.tif', 'z.tif'):
        key = prefix + name
        assert hashlib.sha256((Path(cache)/key).read_bytes()).hexdigest() == pins[key]

    p, n, valid = Grid.read(Path(cache)/prefix).rays((600, 1760, 80, 80))
    assert valid.all()
    d, before = correct(p, n, valid, 13.5)
    after = check(p, d, valid, 13.5)[0]
    assert not (after & ~before).any()
    for rays, flags, count in ((n, before, 1904), (d, after, 1325)):
        np.testing.assert_array_equal(_model_bits(p, rays), flags[:-1, :-1])
        assert np.count_nonzero(flags) == count
        for sign in (-1, 1):
            tip, step = _outer_pair(p, rays, sign)
            observed = (_det(tip, step) <= 0).any((-2, -1))
            cells = np.argwhere(observed & (flags[:-1, :-1] == 0))
            # Local (row, column) indices, with one warning at each site.
            expected = [[16, 35], [17, 38]] if rays is d and sign == -1 else []
            assert cells.tolist() == expected
            for row, col in cells:
                assert before[row, col] == 0
