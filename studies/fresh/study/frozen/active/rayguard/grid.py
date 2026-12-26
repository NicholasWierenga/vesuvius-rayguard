"""Level-0 TIFXYZ pixel geometry. Axes in memory are Y, X, (X Y Z)."""
import json
from pathlib import Path

import numpy as np
import tifffile


def dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def unit(v):
    return v / np.maximum(np.sqrt(dot(v, v))[..., None], 1e-25)


def _diff(a, valid, axis):
    before = np.roll(valid, 1, axis)
    after = np.roll(valid, -1, axis)
    before.swapaxes(0, axis)[0] = False
    after.swapaxes(0, axis)[-1] = False
    high = np.where(after[..., None], np.roll(a, -1, axis), a)
    low = np.where(before[..., None], np.roll(a, 1, axis), a)
    return (high - low) * (valid / (1 + (after & before).astype(np.float32)))[..., None], before | after


def _raster(n, scale):
    s = float(np.float32(scale))
    count = max(1, int(n / s + .5))
    start = float(np.float32(.5 * n / s)) - .5 * (count - 1)
    return count, start, s


def _coords(axis, n, start, length):
    count, bias, scale = axis
    if start < 0 or length < 1 or start + length > count:
        raise ValueError('Region outside render canvas')
    g = ((np.arange(start, start + length) + bias) * scale).astype(np.float32)
    i = np.clip(np.floor(g).astype(np.intp), 0, n - 2)
    return i, (g - i.astype(np.float32)), (g >= 0) & (g <= n - 1)


def _cubic(a, b, da, db, x, deriv=False):
    square = x * x
    if deriv:
        w = 6 * square - 6 * x
        return a * w + da * (3 * square - 4 * x + 1) + b * (-w) + db * (3 * square - 2 * x)
    cube = x * square
    w = 2 * cube - 3 * square
    return a * (1 + w) + da * (cube - 2 * square + x) + b * (-w) + db * (cube - square)


class Grid:
    """Rectangular single-piece grid with isotropic CT coordinates."""
    @classmethod
    def read(cls, folder):
        folder = Path(folder)
        metadata = json.loads((folder / 'meta.json').read_text())
        if metadata.get('format', 'tifxyz') != 'tifxyz':
            raise ValueError('Expected tifxyz')
        xyz = np.stack([tifffile.imread(folder / (axis + '.tif')) for axis in 'xyz'], -1)
        mask_file = folder / 'mask.tif'
        mask = tifffile.imread(mask_file, key=0) if mask_file.exists() else None
        return cls(xyz, metadata['scale'], mask)

    def __init__(self, xyz, scale, mask=None):
        xyz = np.asarray(xyz, dtype=np.float32)
        if xyz.ndim != 3 or xyz.shape[2] != 3 or min(xyz.shape[:2]) < 2:
            raise ValueError('Expected grid H,W,3 of at least 2x2')
        if len(scale) != 2 or not np.all(np.isfinite(scale)) or min(scale) <= 0:
            raise ValueError('Invalid [x, y] mesh scale')
        h, w = xyz.shape[:2]
        ok = np.isfinite(xyz).all(-1) & (xyz >= 0).all(-1)
        if mask is not None:
            if mask.ndim != 2 or mask.shape[0] % h or mask.shape[1] % w:
                raise ValueError('Mask height and width must be integer multiples of the grid')
            ok &= (mask != 0).reshape(h, mask.shape[0] // h, w, mask.shape[1] // w).all((1, 3))
        self.axes = _raster(w, scale[0]), _raster(h, scale[1])
        self.size = (self.axes[0][0], self.axes[1][0])
        self.ok = ok
        self.p = np.where(ok[..., None], xyz, 0)
        self.dx, hx = _diff(self.p, ok, 1)
        self.dy, hy = _diff(self.p, ok, 0)
        dxy = _diff(self.dx, ok, 0)[0] + _diff(self.dy, ok, 1)[0]
        self.dxy = dxy / np.maximum(hx.astype(np.float32) + hy, 1)[..., None]
        # On complete stencils use the native order of floating point operations.
        from scipy.ndimage import minimum_filter
        r, c = np.nonzero(minimum_filter(ok, size=3, mode='constant'))
        self.dxy[r, c] = (xyz[r+1, c+1] - xyz[r+1, c-1] - xyz[r-1, c+1] + xyz[r-1, c-1]) * .25
        normal = np.cross(self.dx, self.dy)
        self.normals = np.where((dot(normal, normal) > 0)[..., None], normal * (1 / np.maximum(np.sqrt(dot(normal, normal)), 1e-25))[..., None], np.nan)

    def rays(self, roi, mode='bicubic'):
        """(x, y, width, height) in scale-one canvas pixels. Invalid rays are zero with valid=False."""
        x, y, w, h = roi
        j, u, cx = _coords(self.axes[0], self.ok.shape[1], x, w)
        i, v, cy = _coords(self.axes[1], self.ok.shape[0], y, h)
        valid = cx[None, :] & cy[:, None]
        for ky in (0, 1):
            for kx in (0, 1):
                valid &= self.ok[i[:, None] + ky, j[None, :] + kx]
        u, v = u[None, :, None], v[:, None, None]
        rows = slice(i[0], i[-1] + 2)
        i -= i[0]
        if mode == 'bicubic':
            def horizontal(a, b, deriv):
                return _cubic(a[rows, j], a[rows, j+1], b[rows, j], b[rows, j+1], u, deriv)

            def tensor(du=False, dv=False):
                q = horizontal(self.p, self.dx, du)
                r = horizontal(self.dy, self.dxy, du)
                return _cubic(q[i], q[i+1], r[i], r[i+1], v, dv)

            center = tensor()
            normal = np.cross(tensor(du=True), tensor(dv=True))
        elif mode == 'linear':
            def horizontal(a):
                return a[rows, j] * (1-u) + a[rows, j+1] * u

            q = horizontal(self.p)
            center = q[i] * (1-v) + q[i+1] * v
            m = horizontal(self.normals)
            normal = m[i] * (1-v) + m[i+1] * v
            bad = ~(dot(normal, normal) > 0)
            if np.any(bad):
                dx = self.p[rows, j+1] - self.p[rows, j]
                alternate = np.cross(dx[i] * (1-v) + dx[i+1] * v, q[i+1] - q[i])
                normal[bad] = alternate[bad]
        else:
            raise ValueError(mode)
        valid &= np.isfinite(center).all(-1) & (dot(normal, normal) > 0)
        normal[~valid] = 0
        center[~valid] = 0
        normal *= (1 / np.maximum(np.max(np.abs(normal), axis=-1), 1e-25))[..., None]
        normal *= (1 / np.maximum(np.sqrt(dot(normal, normal)), 1e-25))[..., None]
        return center, normal, valid
