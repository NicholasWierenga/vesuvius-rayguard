"""Regression for a truncated incident star in a streaming block halo."""
import numpy as np

from rayguard.grid import Grid
from rayguard.guard import check
from rayguard.render import render
from rayguard.stream import render_stream


def test_preserve_compares_only_owned_intervals(tmp_path):
    # Tile boundaries every 40 pixels, read boundary at x=160. The second
    # read block borrows x=159 but lacks its incident triangles at x=158.
    y, x = np.indices((9,21))
    z = np.full(x.shape, 58.)
    z[:,12:] += np.random.default_rng(0).uniform(-15,15,(9,9))
    grid = Grid(np.stack((10*x+18,10*y+20,z), -1), (.1,.1), x >= 12)
    ct = np.broadcast_to(np.arange(256, dtype='u1'), (100,140,256))
    box = (0,0,200,80)
    opts = dict(mode='preserve', tile_step=40)
    normal = render(grid, ct, box, tmp_path/'memory', **opts)
    streamed = render_stream(grid, ct, box, tmp_path/'stream', **opts)
    assert normal == streamed
    assert streamed['positive_offsets_lost'] == streamed['new_triangle_sites'] == 0
    with np.load(tmp_path/'stream'/'geometry.npz') as g:
        assert not np.any((g['limits'] < g['prior_limits']) & (g['limits'] <= 13.5))
        p, n, d, v = (g[k][:,159:] for k in ('xyz','original','direction','valid'))
        prior = check(p, n, v, 13.5, intervals=True)[1]
        limits = check(p, d, v, 13.5, intervals=True)[1]
        apparent_loss = (limits < prior) & (limits <= 13.5)
        assert apparent_loss[:,0].any() and not apparent_loss[:,1:].any()
