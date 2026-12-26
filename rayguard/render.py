"""On-demand extraction and export. No extrapolation across gaps in a surface."""
from itertools import product
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

from .guard import check, correct
from .tiles import tiled
from .sample import quantize, sample


def _ct_dtype(array):
    """Accept both byte orders. TIFFs, metadata and sampling use native integers."""
    dtype = np.dtype(array.dtype).newbyteorder('=')
    if array.ndim != 3 or dtype not in (np.uint8, np.uint16):
        raise ValueError('Expected level-0 ZYX uint8 or uint16 array')
    return dtype


def _origin(value):
    a = np.asarray(value)
    if (a.shape != (3,) or a.dtype.kind not in 'iuf'
            or not np.isfinite(a).all() or not np.equal(a,np.trunc(a)).all()
            or (a < -(2**63)).any() or (a >= 2**63).any()):
        raise ValueError('Expected three integer coordinates for ZYX crop origin')
    return tuple(map(int,a))


def _read(array, origin, p, d, valid, offsets, center_samples=None):
    """Read small CT subvolumes, splitting unusually stretched windows."""
    result = np.zeros((len(offsets), *valid.shape), _ct_dtype(array))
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
        local = np.asarray(array[tuple(map(slice, lo, hi))], dtype=result.dtype)
        if center_samples is not None:
            # Nearest integer CT voxels at the unshifted centers. This uses
            # only the crop already read and is independent of ray direction.
            centers = np.rint(points).astype(np.int64)
            keep = ((centers >= lo) & (centers < hi)).all(axis=1)
            z, yy, xx = (centers[keep]-lo).T
            canonical = local[z,yy,xx].astype(result.dtype.newbyteorder('<'), copy=False)
            center_samples.update(canonical.tobytes())
        raw, support = sample(local, origin+lo, p[key], d[key], offsets, ok)
        result[(slice(None),)+key] = quantize(raw, result.dtype)
        inside[(slice(None),)+key] = support

    try:
        for y, x in product(range(0, valid.shape[0], 160), range(0, valid.shape[1], 160)):
            visit(y, x, min(valid.shape[0]-y, 160), min(valid.shape[1]-x, 160))
    finally:
        # The recursive closure otherwise keeps the output blocks alive
        # until a cyclic GC pass, inflating the streamed working set.
        del visit
    return result, inside


def render(grid, array, box, out, *, origin=(0,0,0), layers=28, step=1., flip=False,
           mode='guard', lock_border=False, tile_step=None, source=None, rounded_gate=False):
    """Render a scale-one crop to a NEW directory. Return its JSON summary."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    dtype = _ct_dtype(array)
    origin = _origin(origin)
    if not (2 <= layers <= 512 and np.isfinite(step) and step > 0):
        raise ValueError('Need 2 to 512 layers and a positive step')
    if box[2]*box[3] > 2048**2 or layers*box[2]*box[3] > 128_000_000:
        raise ValueError('Select a smaller ROI (at most 4M pixels and 128M samples)')
    offsets = (np.arange(layers, dtype=np.float32) - (layers-1)/2) * np.float32(step)
    if flip:
        offsets *= -1
    depth = float(np.max(np.abs(offsets)))
    if not 0 < depth <= 128:
        raise ValueError('Requested half-depth exceeds 128 voxels')
    guarded = mode in ('guard','preserve')
    if rounded_gate and (not guarded or tile_step is not None or layers!=28 or step!=1.):
        raise ValueError('Rounded repair needs one untiled guard or preserve region, 28 layers, step 1')
    solver = correct
    if mode == 'preserve':
        from .preserve import correct as solver
    p, n, valid = grid.rays(box, 'bicubic' if guarded else mode)
    if not valid.any():
        raise ValueError('No supported pixels in this patch')
    if tile_step is not None:
        if not guarded:
            raise ValueError('Tile step is only applicable to guard or preserve mode')
        lock_border = True
        d, before = tiled(p, n, valid, depth, tile_step, solver)
    elif guarded:
        d, before = solver(p, n, valid, depth, lock_border=lock_border)
    else:
        d = n
        before = check(p, n, valid, depth)[0]
    if rounded_gate:
        from .rounded_gate import repair
        proposal = d
        d, gate_info = repair(p,n,proposal,valid,offsets,mode=mode,lock_border=lock_border)
        gate_info.update(repaired_rays=int(np.any(d!=proposal,axis=-1).sum()),
                         max_endpoint_edit_voxels=float(depth*np.linalg.norm(d-proposal,axis=-1).max()),
                         rule='full rounded triangle span and native per-layer reach' if mode=='preserve'
                              else 'full rounded triangle span')
    flags, limits = check(p, d, valid, depth, intervals=True)
    if np.any(flags & ~before):
        raise RuntimeError('A new orientation failure escaped rollback')
    center_samples = hashlib.sha256()
    stack, inside = _read(array, origin, p, d, valid, offsets, center_samples)
    if not inside.any():
        raise ValueError('No voxels covered. Verify volume registration.')
    # Keep both support and orientation independent of measured intensity.
    local = np.zeros_like(inside)
    for j, t in enumerate(offsets):
        local[j] = limits[..., int(t >= 0)] > abs(t)
    prior = check(p, n, valid, depth, intervals=True)[1] if guarded else limits
    if mode == 'preserve' and np.any((limits < prior) & (limits <= depth)):
        raise RuntimeError('An assembled interval contracted')
    gained = lost = 0
    for j, t in enumerate(offsets):
        was_positive = prior[..., int(t >= 0)] > abs(t)
        gained += int(np.count_nonzero(local[j] & ~was_positive))
        lost += int(np.count_nonzero(~local[j] & was_positive))
    warn = valid & (limits.min(-1) <= depth)
    angle = np.degrees(2*np.arcsin(np.minimum(1, np.linalg.norm(d-n, axis=-1)/2)))
    if angle.max() > 10 or not np.isfinite(angle).all():
        raise RuntimeError('Rotation limit exceeded')
    info = dict(center_samples_sha256=center_samples.hexdigest(),
                mode=mode, source=source, roi_xywh=list(map(int, box)), canvas_wh=grid.size,
                volume_origin_zyx=list(origin), volume_shape_zyx=list(map(int,array.shape)),
                    offsets_along_geometric_normal_voxels=offsets.tolist(), lock_border=lock_border, tile_step=tile_step,
                dtype=str(dtype), valid_pixels=int(valid.sum()), pixels=int(valid.size),
                changed_rays=int(np.any(d != n, -1).sum()), max_tilt_degrees=float(angle.max()),
                before_cells=int(np.count_nonzero(before)), after_cells=int(np.count_nonzero(flags)),
                new_triangle_sites=int(np.count_nonzero(flags & ~before)),
                positive_offsets_gained=gained, positive_offsets_lost=lost,
                warning_pixels=int(warn.sum()), outside_samples=int((valid & ~inside).sum()),
                supported_samples=int(inside.sum()), locally_positive_samples=int((inside & local).sum()))
    if rounded_gate:
        info['rounded_gate'] = gate_info
    out.mkdir(parents=True)
    (out / 'layers').mkdir()
    for j, a in enumerate(stack):
        tifffile.imwrite(out / 'layers' / f'{j:0{max(2,len(str(layers-1)))}d}.tif', a,
                         photometric='minisblack', metadata=None)
    with tifffile.TiffWriter(out / 'status.tif') as writer:
        for ok, positive in zip(inside,local):
            page = ok.astype('u1')
            page[ok & positive] = 3
            writer.write(page, contiguous=True, photometric='minisblack', metadata={'axes':'ZYX'})
    np.savez_compressed(out / 'geometry.npz', xyz=p, direction=d, original=n, valid=valid,
                        offsets=offsets, before=before, after=flags, limits=limits, prior_limits=prior)
    (out / 'render.json').write_text(json.dumps(info, indent=2)+'\n')
    return info
