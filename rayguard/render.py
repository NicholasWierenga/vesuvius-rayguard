"""On-demand extraction and export. No extrapolation across gaps in a surface."""
from itertools import product
import json
from pathlib import Path

import numpy as np
import tifffile

from .guard import check, correct
from .tiles import tiled
from .sample import quantize, sample


def _read(array, origin, p, d, valid, offsets):
    """Read small CT subvolumes, splitting unusually stretched windows."""
    result = np.zeros((len(offsets), *valid.shape), array.dtype)
    inside = np.zeros_like(result, dtype=bool)
    origin = np.asarray(origin, dtype=int)

    def visit(y, x, h, w):
        key = np.s_[y:y+h, x:x+w]
        ok = valid[key]
        if not ok.any():
            return
        points = p[key][ok][:, ::-1] - origin
        radius = np.max(np.abs(offsets))
        lo = np.maximum(np.floor(points.min(0)-radius-1).astype(int), 0)
        hi = np.minimum(np.ceil(points.max(0)+radius+2).astype(int), array.shape)
        if (hi <= lo).any():
            return
        if np.prod(hi-lo, dtype=float) > 32_000_000:
            if w >= h and w > 1:
                visit(y, x, h, w//2)
                visit(y, x+w//2, h, w-w//2)
            elif h > 1:
                visit(y, x, h//2, w)
                visit(y+h//2, x, h-h//2, w)
            else:
                raise ValueError('Requested ray exceeds CT crop budget')
            return
        local = np.asarray(array[tuple(map(slice, lo, hi))])
        raw, support = sample(local, origin+lo, p[key], d[key], offsets, ok)
        result[(slice(None),)+key] = quantize(raw, array.dtype)
        inside[(slice(None),)+key] = support

    for y, x in product(range(0, valid.shape[0], 160), range(0, valid.shape[1], 160)):
        visit(y, x, min(valid.shape[0]-y, 160), min(valid.shape[1]-x, 160))
    return result, inside


def render(grid, array, box, out, *, origin=(0,0,0), layers=28, step=1., flip=False,
           mode='guard', lock_border=False, tile_step=None, source=None):
    """Render a scale-one crop to a NEW directory. Return its JSON summary."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    if array.ndim != 3 or array.dtype not in (np.uint8, np.uint16):
        raise ValueError('Expected level-0 ZYX uint8 or uint16 array')
    if not (2 <= layers <= 512 and np.isfinite(step) and step > 0):
        raise ValueError('Need 2 to 512 layers and a positive step')
    if box[2]*box[3] > 2048**2 or layers*box[2]*box[3] > 128_000_000:
        raise ValueError('Select a smaller ROI (at most 4M pixels and 128M samples)')
    offsets = (np.arange(layers, dtype=np.float32) - (layers-1)/2) * np.float32(step)
    if flip:
        offsets *= -1
    depth = float(np.max(np.abs(offsets)))
    if depth > 128:
        raise ValueError('Requested half-depth exceeds 128 voxels')
    p, n, valid = grid.rays(box, 'bicubic' if mode == 'guard' else mode)
    if not valid.any():
        raise ValueError('No supported pixels in this patch')
    if tile_step is not None:
        if mode != 'guard':
            raise ValueError('Tile step is only applicable to guard mode')
        lock_border = True
        d, before = tiled(p, n, valid, depth, tile_step)
    elif mode == 'guard':
        d, before = correct(p, n, valid, depth, lock_border=lock_border)
    else:
        d = n
        before = check(p, n, valid, depth)[0]
    flags, limits = check(p, d, valid, depth, intervals=True)
    if np.any(flags & ~before):
        raise RuntimeError('A new orientation failure escaped rollback')
    stack, inside = _read(array, origin, p, d, valid, offsets)
    if not inside.any():
        raise ValueError('No voxels covered. Verify volume registration.')
    # Keep both support and orientation independent of measured intensity.
    local = np.zeros_like(inside)
    for j, t in enumerate(offsets):
        local[j] = limits[..., int(t >= 0)] > abs(t)
    prior = check(p, n, valid, depth, intervals=True)[1] if mode == 'guard' else limits
    gained = lost = 0
    for j, t in enumerate(offsets):
        was_positive = prior[..., int(t >= 0)] > abs(t)
        gained += int(np.count_nonzero(local[j] & ~was_positive))
        lost += int(np.count_nonzero(~local[j] & was_positive))
    warn = valid & (limits.min(-1) <= depth)
    angle = np.degrees(2*np.arcsin(np.minimum(1, np.linalg.norm(d-n, axis=-1)/2)))
    if not np.isfinite(angle).all() or angle.max()>10:
        raise RuntimeError('A ray rotation exceeded the 10-degree bound')
    info = dict(mode=mode, source=source, roi_xywh=list(map(int, box)), canvas_wh=grid.size,
                offsets_along_geometric_normal_voxels=offsets.tolist(), lock_border=lock_border, tile_step=tile_step,
                dtype=str(array.dtype), valid_pixels=int(valid.sum()), pixels=int(valid.size),
                changed_rays=int(np.any(d != n, -1).sum()), max_tilt_degrees=float(angle.max()),
                before_cells=int(np.count_nonzero(before)), after_cells=int(np.count_nonzero(flags)),
                new_triangle_sites=int(np.count_nonzero(flags & ~before)),
                positive_offsets_gained=gained, positive_offsets_lost=lost,
                warning_pixels=int(warn.sum()), outside_samples=int((valid & ~inside).sum()),
                supported_samples=int(inside.sum()), locally_positive_samples=int((inside & local).sum()))
    out.mkdir(parents=True)
    (out / 'layers').mkdir()
    for j, a in enumerate(stack):
        tifffile.imwrite(out / 'layers' / f'{j:0{max(2,len(str(layers-1)))}d}.tif', a,
                         photometric='minisblack', metadata=None)
    tifffile.imwrite(out / 'status.tif', (inside.astype('u1') + 2*(local & inside).astype('u1')),
                     photometric='minisblack', metadata={'axes':'ZYX'})
    np.savez_compressed(out / 'geometry.npz', xyz=p, direction=d, original=n, valid=valid,
                        offsets=offsets, before=before, after=flags, limits=limits, prior_limits=prior)
    (out / 'render.json').write_text(json.dumps(info, indent=2)+'\n')
    return info
