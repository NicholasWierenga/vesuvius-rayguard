"""Boundary reconciliation for a join with masked holes and short final tiles."""
import numpy as np
import tifffile

from rayguard.grid import Grid
from rayguard.render import render


def read_stack(path):
    return np.stack([tifffile.imread(p) for p in sorted((path / 'layers').glob('*.tif'))])


def test_joined_flags_depths_layers_and_masks(tmp_path):
    # A steep cross-shaped bend. The hole touches a join and the last tile
    # has less than a full stride along both axes.
    gy, gx = np.indices((8, 10))
    z = 16 + 3*np.abs(gx-3) + 3*np.abs(gy-3)
    p = np.stack((5+3*gx, 8+3*gy, z), axis=-1)
    mask = np.ones(gx.shape, 'u1')
    mask[2, 5] = 0
    grid = Grid(p, (1/3, 1/3), mask)
    ct = np.broadcast_to(np.arange(40, dtype='u2')[:, None, None], (40, 42, 42))
    x0, y0, w, h, stride = 1, 1, 22, 19, 8
    shape = (h, w)
    assembled = tmp_path / 'assembled'
    info = render(grid, ct, (x0, y0, w, h), assembled, layers=13, tile_step=stride)
    flags = {name: np.zeros(shape, 'u1') for name in ('after', 'before')}
    limits = {name: np.full((*shape, 2), np.inf) for name in ('prior_limits', 'limits')}
    joined = np.zeros((13, h, w), 'u2')
    support = np.zeros_like(joined, '?')
    overwrite = np.zeros_like(joined, 'u1')
    seen = np.zeros(shape, '?')
    with np.load(assembled / 'geometry.npz') as full:
        for y in range(0, h-1, stride):
            for x in range(0, w-1, stride):
                tw, th = min(w-x, stride+1), min(h-y, stride+1)
                region = np.s_[y:y+th, x:x+tw]
                tile = tmp_path / f'tile_{x}_{y}'
                render(grid, ct, (x0+x, y0+y, tw, th), tile, layers=13, lock_border=True)
                with np.load(tile / 'geometry.npz') as part:
                    for name in ('xyz', 'direction', 'original', 'valid'):
                        np.testing.assert_array_equal(part[name], full[name][region])
                    for name in flags:
                        flags[name][y:y+th-1, x:x+tw-1] = part[name][:-1, :-1]
                    for name, lim in limits.items():
                        q = part[name]
                        lim[region] = np.minimum(lim[region], np.where(q < 0, np.inf, q))
                key = (slice(None),) + region
                raw = read_stack(tile)
                stat = tifffile.imread(tile / 'status.tif')
                duplicate = seen[region]
                np.testing.assert_array_equal(joined[key][:, duplicate], raw[:, duplicate])
                np.testing.assert_array_equal(support[key][:, duplicate], stat[:, duplicate] > 0)
                joined[key], support[key], overwrite[key] = raw, stat > 0, stat
                seen[region] = True
        assert seen.all() and not full['valid'].all()
        assert info['before_cells'] > 0 and info['new_triangle_sites'] == 0
        assert not (flags['after'] & ~flags['before']).any()
        for name, bits in flags.items():
            np.testing.assert_array_equal(bits, full[name])
        for name, lim in limits.items():
            lim[np.isinf(lim)] = -1
            np.testing.assert_array_equal(lim, full[name])
        expected = support.astype('u1')
        for j, t in enumerate(full['offsets']):
            expected[j, support[j] & (limits['limits'][..., int(t >= 0)] > abs(t))] = 3
    np.testing.assert_array_equal(read_stack(assembled), joined)
    np.testing.assert_array_equal(tifffile.imread(assembled / 'status.tif'), expected)
    # A straight overwrite can miss warnings from the opposite side.
    assert (overwrite > expected).any()
