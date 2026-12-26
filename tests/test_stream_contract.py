"""Physical and provenance contract for the streamed custom solver hook."""
import json

import numpy as np
import pytest

from rayguard import stream
from rayguard.grid import Grid
from rayguard.render import render


@pytest.fixture
def plane():
    y, x = np.mgrid[:12, :12]
    xyz = np.stack((x+5, y+5, x*0+8), axis=-1).astype('f')
    mask = np.ones(x.shape, 'u1')
    mask[5,5] = 0
    grid = Grid(xyz, [1,1], mask)
    ct = np.broadcast_to(np.arange(20, dtype='u1')[:,None,None], (20,25,25))
    return grid, ct, (1,1,8,8)


def ray(degrees, length=1.):
    t = np.deg2rad(degrees)
    return np.array([np.sin(t), 0., np.cos(t)]) * length


@pytest.mark.parametrize('fault,reason', [
    ('shape', 'float32'), ('dtype', 'float32'), ('list', 'float32'),
    ('nan', 'finite'), ('inf', 'finite'), ('half', 'unit'), ('short', 'unit'),
    ('long', 'unit'), ('steep', 'Rotation'), ('border', 'locked borders'),
    ('invalid', 'invalid pixels'),
])
def test_bad_proposal_before_sampling(plane, tmp_path, monkeypatch, fault, reason):
    def propose(p, n, valid, depth, lock_border):
        assert lock_border
        d = n.copy()
        if fault == 'shape':
            return d[..., :2], None
        if fault == 'dtype':
            return d.astype('f8'), None
        if fault == 'list':
            return d.tolist(), None
        if fault == 'border':
            d[0,2] = ray(1)
        elif fault == 'invalid':
            assert (~valid).any()
            d[~valid] = ray(0)
        else:
            assert valid[2,2]
            d[2,2] = dict(nan=np.nan, inf=np.inf, half=ray(0,.5), short=ray(0,.95),
                          long=ray(0,1.000003), steep=ray(18))[fault]
        return d, None

    monkeypatch.setattr(stream, '_read', lambda *args: pytest.fail('sampled before validation'))
    with pytest.raises(RuntimeError, match=reason):
        stream.render_stream(*plane, tmp_path/'bad', layers=4, tile_step=7, solver=propose)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('solver_id', [None, 'test-proposal/1'])
def test_custom_solver_and_metadata(plane, tmp_path, solver_id):
    def propose(p, n, valid, depth, lock_border):
        assert lock_border
        for a in (p, n, valid):
            with pytest.raises(ValueError):
                a.setflags(write=True)
        d = n.copy()
        use = valid.copy()
        use[[0,-1]] = False
        use[:,[0,-1]] = False
        d[use] = ray(9.99, .999999)
        return d, np.full(valid.shape, 15, np.uint8)  # ignored

    out = tmp_path/'custom'
    report = stream.render_stream(*plane, out, layers=4, tile_step=7, solver=propose,
                                  solver_id=solver_id, origin=(1,2,3))
    assert json.loads(json.dumps(report)) == json.loads((out/'render.json').read_text())
    assert report['solver_callable'].endswith('propose')
    assert report['mode'] == 'custom' and report['solver_id'] == solver_id
    assert report['volume_origin_zyx'] == [1,2,3]
    assert report['volume_shape_zyx'] == [20,25,25]
    assert report['max_tilt_degrees'] == pytest.approx(9.99, abs=1e-6)
    assert report['changed_rays'] and report['after_cells'] == 0
    with np.load(out/'geometry.npz') as g:
        np.testing.assert_array_equal(g['direction'][~g['valid']], g['original'][~g['valid']])


@pytest.mark.parametrize('mode', ['guard', 'preserve'])
def test_builtin_report_parity(plane, tmp_path, mode):
    expected = render(*plane, tmp_path/'regular', layers=4, tile_step=7, mode=mode)
    got = stream.render_stream(*plane, tmp_path/'stream', layers=4, tile_step=7, mode=mode)
    assert got == expected and got['mode'] == mode and 'solver_id' not in got


@pytest.mark.parametrize('kwargs', [
    dict(solver_id='misleading'), dict(solver=object()),
    dict(solver=lambda: None, mode='preserve'),
    dict(solver=lambda: None, solver_id='   '), dict(solver=lambda: None, solver_id=3),
])
def test_custom_options_rejected(plane, tmp_path, kwargs):
    with pytest.raises(ValueError, match='solver'):
        stream.render_stream(*plane, tmp_path/'bad', **kwargs)
    assert not list(tmp_path.iterdir())


def test_tilt_is_relative_to_the_native_direction():
    n = np.broadcast_to(ray(30), (3,3,3)).astype('f')
    d = n.copy()
    valid = np.ones((3,3), bool)
    d[1,1] = ray(39.99999, 1.000001)
    assert stream._validate_directions(d, n, valid) == pytest.approx(9.99999, abs=3e-6)
    d[1,1] = ray(40.00001, .999999)
    with pytest.raises(RuntimeError, match='Rotation'):
        stream._validate_directions(d, n, valid)
