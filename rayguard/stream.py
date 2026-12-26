"""Out-of-core guard rendering. The on-disk array contract matches render()."""
import json
import hashlib
import mmap
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import tifffile

from .guard import check, correct
from .render import _read, _origin, _ct_dtype


class _DiskArray:
    """Map only while copying a block. No persistent full-ROI mapping or view."""

    def __init__(self, path, shape, dtype, *, tiff=False):
        self.path = path
        self.shape = shape
        self.dtype = np.dtype(dtype)
        if tiff:
            metadata = {'axes': 'ZYX'} if len(shape) == 3 else None
            total_bytes = int(np.prod(shape)) * self.dtype.itemsize
            with tifffile.TiffWriter(path, bigtiff=total_bytes >= (2**32 - 2**25)) as writer:
                for _ in range(shape[0] if len(shape)==3 else 1):
                    writer.write(shape=shape[-2:], dtype=self.dtype, metadata=metadata,
                                 contiguous=True, photometric='minisblack')
            # Require a true page for every offset, even at width one.
            # Validate the whole series, including the stride between pages.
            with tifffile.TiffFile(path) as f:
                series = f.series[0]
                if series.dataoffset is None or series.shape != shape or series.dtype != self.dtype:
                    raise RuntimeError('Expected a contiguous uncompressed TIFF series')
                self.offset = series.dataoffset
        else:
            with path.open('xb') as f:
                np.lib.format.write_array_header_1_0(f, dict(
                    descr=self.dtype.str, fortran_order=False, shape=shape))
                self.offset = f.tell()
                f.truncate(self.offset + self.dtype.itemsize * int(np.prod(shape)))

    def __getitem__(self, region):
        with self.path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            return np.ndarray(self.shape, self.dtype, buffer=buf, offset=self.offset)[region].copy()

    def __setitem__(self, region, src):
        with self.path.open('r+b') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_WRITE) as buf:
            np.ndarray(self.shape, self.dtype, buffer=buf, offset=self.offset)[region] = src


def _geometry(tmp, h, w, offsets):
    specs = dict(xyz=('f4', 3), original=('f4', 3), direction=('f4', 3), valid=('?', 0),
                 before=('u1', 0), after=('u1', 0), prior_limits=('f8', 2), limits=('f8', 2))
    np.save(tmp / 'offsets.npy', offsets)
    return {name: _DiskArray(tmp / (name + '.npy'), (h, w, c) if c else (h, w), dt)
            for name, (dt, c) in specs.items()}


def _validate_directions(d, n, valid):
    """Check an entire proposed tile before sampling. Return true tilt in degrees."""
    if not isinstance(d, np.ndarray) or d.dtype != np.float32 or d.shape != n.shape:
        raise RuntimeError('Expected a float32 direction array matching the native shape')
    if not np.isfinite(d).all():
        raise RuntimeError('Directions must be finite')
    if np.any(~valid & np.any(d != n, axis=-1)):
        raise RuntimeError('Directions changed on invalid pixels')
    if (not np.array_equal(d[[0,-1]], n[[0,-1]]) or
            not np.array_equal(d[:,[0,-1]], n[:,[0,-1]])):
        raise RuntimeError('Expected directions with locked borders')
    # Bound scratch memory even on large tiles. The angle between vectors
    # depends on orientation alone. Check physical unit length separately.
    peak = 0.
    for start in range(0, len(valid), 64):
        rows = slice(start, start+64)
        mask = valid[rows]
        if not mask.any():
            continue
        a = n[rows][mask].astype(np.float64)
        b = d[rows][mask].astype(np.float64)
        if np.any(np.abs(np.linalg.norm(b, axis=-1)-1) > 2e-6):
            raise RuntimeError('Expected unit directions on valid pixels')
        angle = np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.einsum('ij,ij->i', a, b))
        peak = max(peak, float(np.degrees(angle.max())))
    if peak > 10:
        raise RuntimeError('Rotation limit exceeded')
    return peak


def _solve(grid, box, dest, depth, stride, solver, *, custom=False):
    """Cover cells with shared locked vertices. Verify both copies at every seam."""
    x0, y0, width, height = box
    count = 0
    peak = 0.
    for y in range(0, max(height-1, 1), stride):
        h = min(height-y, stride+1)
        for x in range(0, max(width-1, 1), stride):
            w = min(width-x, stride+1)
            p, n, valid = grid.rays((x0+x, y0+y, w, h))
            for a in (p, n, valid):
                a.setflags(write=False)
            args = (p, n, valid)
            if custom:
                # Keep reference geometry independent of callback-owned buffers.
                args = tuple(np.frombuffer(a.tobytes(), a.dtype).reshape(a.shape) for a in args)
            d, _ = solver(*args, depth, lock_border=True)
            if custom and isinstance(d, np.ndarray):
                d = np.array(d, copy=True, subok=False)
            peak = max(peak, _validate_directions(d, n, valid))
            count += int(valid[int(y>0):, int(x>0):].sum())
            for name, tile in dict(xyz=p, original=n, direction=d, valid=valid).items():
                a = dest[name]
                if ((y and not np.array_equal(a[y, x:x+w], tile[0])) or
                        (x and not np.array_equal(a[y:y+h, x], tile[:, 0]))):
                    raise RuntimeError(f'Inconsistent shared {name} at ({x}, {y})')
                a[y:y+h, x:x+w] = tile
    if count == 0:
        raise ValueError('No supported pixels in this patch')
    return count, peak


def _verify_and_sample(dest, array, origin, offsets, layers, status, info):
    """Own each pixel once. Its 3x3 stencil includes every incident triangle."""
    height, width = dest['valid'].shape
    center_samples = hashlib.sha256()
    depth = float(np.max(np.abs(offsets)))
    for key in ('changed_rays', 'before_cells', 'after_cells', 'new_triangle_sites',
                'positive_offsets_gained', 'positive_offsets_lost', 'warning_pixels',
                'outside_samples', 'supported_samples', 'locally_positive_samples'):
        info[key] = 0
    if info['mode'] != 'custom':
        info['max_tilt_degrees'] = 0.
    # Independently of the solve stride, _read visits at most 160x160 pixels.
    for y in range(0, height, 160):
        for x in range(0, width, 160):
            h, w = min(160, height-y), min(160, width-x)
            region = np.s_[y:y+h, x:x+w]
            window = np.s_[max(0,y-1):y+h+1, max(0,x-1):x+w+1]
            i, j = int(y>0), int(x>0)
            core = np.s_[i:i+h, j:j+w]
            p, n, d, v = (dest[a][window] for a in ('xyz','original','direction','valid'))
            before, prior = check(p, n, v, depth, intervals=True)
            after, limits = check(p, d, v, depth, intervals=True)
            if info['mode'] == 'preserve' and np.any((limits[core] < prior[core]) & (limits[core] <= depth)):
                raise RuntimeError('An assembled interval contracted')
            if np.any(after & ~before):
                raise RuntimeError('A new orientation failure escaped rollback')
            p, n, d, v = p[core], n[core], d[core], v[core]
            before, after, prior, limits = before[core], after[core], prior[core], limits[core]
            for name, a in dict(before=before, after=after, limits=limits, prior_limits=prior).items():
                dest[name][region] = a
            if info['mode'] != 'custom':
                # Retain the built-in renderer's float32 chord statistic.
                angle = np.degrees(2*np.arcsin(np.minimum(1, np.linalg.norm(d-n, axis=-1)/2)))
                info['max_tilt_degrees'] = max(info['max_tilt_degrees'], float(angle.max()))
            info['changed_rays'] += int(np.any(d != n, -1).sum())
            info['before_cells'] += int(np.count_nonzero(before))
            info['after_cells'] += int(np.count_nonzero(after))
            info['warning_pixels'] += int(np.count_nonzero(v & (limits.min(-1) <= depth)))

            stack, inside = _read(array, origin, p, d, v, offsets, center_samples)
            info['outside_samples'] += int((v & ~inside).sum())
            info['supported_samples'] += int(inside.sum())
            state = inside.astype('u1')
            for k, t in enumerate(offsets):
                was = prior[..., int(t >= 0)] > abs(t)
                now = limits[..., int(t >= 0)] > abs(t)
                info['positive_offsets_gained'] += int(np.count_nonzero(now & ~was))
                info['positive_offsets_lost'] += int(np.count_nonzero(~now & was))
                positive = now & inside[k]
                info['locally_positive_samples'] += int(np.count_nonzero(positive))
                state[k, positive] = 3
                layers[k][region] = stack[k]
            # Avoid touching a large number of widely separated pages at once.
            for k in range(0, len(offsets), 32):
                status[k:k+32, y:y+h, x:x+w] = state[k:k+32]
            del stack, inside, state
    info['center_samples_sha256'] = center_samples.hexdigest()
    if not info['supported_samples']:
        raise ValueError('No voxels covered. Verify volume registration.')


def render_stream(grid, array, box, out, *, origin=(0,0,0), layers=28, step=1., flip=False,
                  tile_step=640, source=None, solver=correct, mode='guard', solver_id=None):
    """Stream a guard render to a NEW directory. Use a 64-bit host and local disk.

    solver must return (float32 directions, flags) like correct(..., lock_border=True).
    A custom callback is accepted only with guard mode. Its report uses mode
    "custom" and the supplied solver_id (null if unspecified). Flags are
    independently recomputed. A failed solve leaves no partial final directory.
    """
    custom = solver is not correct
    if solver_id is not None and (not custom or not isinstance(solver_id, str) or not solver_id.strip()):
        raise ValueError('solver_id must be a nonempty string for a custom solver')
    if custom:
        if mode != 'guard' or not callable(solver):
            raise ValueError('A custom solver must be callable and requires guard mode')
        mode = 'custom'
    elif mode == 'preserve':
        from .preserve import correct as solver
    elif mode != 'guard':
        raise ValueError('Stream accepts only guard or preserve')
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    dtype = _ct_dtype(array)
    origin = _origin(origin)
    if not (2 <= layers <= 512 and np.isfinite(step) and step > 0):
        raise ValueError('Need 2 to 512 layers and a positive step')
    if not isinstance(tile_step, (int, np.integer)) or not 2 <= tile_step <= 1024:
        raise ValueError('Streaming requires tile step from 2 to 1024')
    if len(box) != 4 or any(not isinstance(i, (int, np.integer)) for i in box):
        raise ValueError('Expected integer X Y WIDTH HEIGHT')
    box = tuple(map(int, box))
    x, y, w, h = box
    if min(x,y) < 0 or min(w,h) < 1 or x+w > grid.size[0] or y+h > grid.size[1]:
        raise ValueError('Region outside render canvas')
    offsets = (np.arange(layers, dtype=np.float32) - (layers-1)/2) * np.float32(step)
    if flip:
        offsets *= -1
    depth = float(np.max(np.abs(offsets)))
    if not 0 < depth <= 128:
        raise ValueError('Requested half-depth must be positive and <= 128 voxels')

    out.parent.mkdir(parents=True, exist_ok=True)
    # Lower bound only. A compressed archive and headers also need space.
    minimum = h*w * (71 + (dtype.itemsize + 1)*layers)
    if disk_usage(out.parent).free < minimum:
        raise OSError(f'Streaming requires at least {minimum} bytes of free disk space')
    with TemporaryDirectory(dir=out.parent, prefix='.rayguard-') as name:
        tmp = Path(name)
        staged = tmp / 'render'
        (staged / 'layers').mkdir(parents=True)
        geom = _geometry(tmp, h, w, offsets)
        valid, peak = _solve(grid, box, geom, depth, int(tile_step), solver, custom=custom)
        info = dict(mode=mode, source=source, roi_xywh=list(box), canvas_wh=grid.size,
                    volume_origin_zyx=list(origin), volume_shape_zyx=list(map(int,array.shape)),
                    offsets_along_geometric_normal_voxels=offsets.tolist(), lock_border=True,
                    tile_step=int(tile_step), dtype=str(dtype), valid_pixels=valid, pixels=h*w)
        if custom:
            module = getattr(solver, '__module__', type(solver).__module__)
            name = getattr(solver, '__qualname__', type(solver).__qualname__)
            info.update(solver_id=solver_id, solver_callable=f'{module}.{name}', max_tilt_degrees=peak)
        digits = max(2, len(str(layers-1)))
        images = [_DiskArray(staged / 'layers' / f'{k:0{digits}d}.tif', (h,w), dtype, tiff=True)
                  for k in range(layers)]
        status = _DiskArray(staged / 'status.tif', (layers,h,w), 'u1', tiff=True)
        _verify_and_sample(geom, array, origin, offsets, images, status, info)
        if info['max_tilt_degrees'] > 10:
            raise RuntimeError('Rotation limit exceeded')
        # ZipFile.write streams the .npy members instead of loading them in RAM.
        with zipfile.ZipFile(staged / 'geometry.npz', 'w', zipfile.ZIP_DEFLATED) as archive:
            for key in (*geom, 'offsets'):
                archive.write(tmp / (key + '.npy'), key + '.npy')
        (staged / 'render.json').write_text(json.dumps(info, indent=2)+'\n')
        if out.exists():
            raise FileExistsError(f'Choose a new output directory: {out}')
        staged.rename(out)
    return info
