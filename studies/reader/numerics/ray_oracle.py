"""Independent scalar/array references for RayGuard numerical checks.
No loading of real data, CT, meshes, code, compiled binaries or checkpoints.
"""

from itertools import product
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def offsets(native_um=8.64, flip=True):
    """Signed coordinates along column cross row, 28 at pitch 8.64 microns."""
    step = np.float32(8.64 / native_um)
    t = (np.arange(28, dtype=np.float32) - np.float32(13.5)) * step
    return -t if flip else t


def _axis(pixel, count, scale):
    s = float(np.float32(scale))
    extent = max(1, int(count / s + 0.5))
    bias = float(np.float32(count / (2 * s))) - (extent - 1) / 2
    point = float(np.float32((pixel + bias) * s))
    origin = np.clip(int(np.floor(point)), 0, count - 2)
    return int(origin), point - origin, 0 <= point <= count - 1


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-25)


def derivative(a, valid, row, col, axis):
    """Central if both neighbors are valid, else one sided or zero."""
    here = a[row, col]
    edges = []
    for side in (-1, 1):
        i = row + (side if axis == 0 else 0)
        j = col + (side if axis == 1 else 0)
        if 0 <= i < len(a) and 0 <= j < a.shape[1] and valid[i, j]:
            edges.append(side * (a[i, j] - here))
    return (np.mean(edges, 0), True) if edges else (np.zeros(3), False)


def nodal_data(xyz, valid):
    x = np.asarray(xyz, dtype=np.float32).astype(float)
    du, dv, mix = [np.zeros_like(x) for _ in range(3)]
    for i, j in zip(*np.nonzero(valid)):
        du[i, j] = derivative(x, valid, i, j, 1)[0]
        dv[i, j] = derivative(x, valid, i, j, 0)[0]
    for i, j in zip(*np.nonzero(valid)):
        m, has_y = derivative(du, valid, i, j, 0)
        n, has_x = derivative(dv, valid, i, j, 1)
        mix[i, j] = (m + n) / max(int(has_x) + int(has_y), 1)
    return x, du, dv, mix


def _hermite(t):
    # Basis acts on left/right values followed by left/right slopes.
    matrix = np.array(
        [[1, 0, 0, 0], [0, 0, 1, 0], [-3, 3, -2, -1], [2, -2, 1, 1]], float
    )
    return np.array([[1, t, t * t, t**3], [0, 1, 2 * t, 3 * t * t]]) @ matrix


def ray(data, valid, scale, x, y, method):
    """Independent tensor-product interpolation evaluated at one global pixel."""
    row, v, oky = _axis(y, valid.shape[0], scale[1])
    col, u, okx = _axis(x, valid.shape[1], scale[0])
    box = np.s_[row : row + 2, col : col + 2]
    blank = np.zeros(3), np.zeros(3), False
    if not (okx and oky and valid[box].all()):
        return blank
    p, dx, dy, mixed = [layer[box] for layer in data]
    if method == "bicubic":
        coeff = np.concatenate(
            (np.concatenate((p, dx), axis=1), np.concatenate((dy, mixed), axis=1)),
            axis=0,
        )
        value = np.einsum("ui,vj,jiq->uvq", _hermite(u), _hermite(v), coeff)
        point = value[0, 0]
        normal = np.cross(value[1, 0], value[0, 1])
    elif method == "linear":
        wy, wx = np.array([1 - v, v]), np.array([1 - u, u])
        w = np.outer(wy, wx)
        point = np.einsum("ij,ijq->q", w, p)
        n = np.cross(dx, dy)
        normal = np.einsum("ij,ijq->q", w, _unit(n))
        if np.any(np.linalg.norm(n, axis=-1) == 0) or np.linalg.norm(normal) == 0:
            normal = np.cross(wy @ (p[:, 1] - p[:, 0]), wx @ (p[1] - p[0]))
    else:
        raise ValueError(method)
    if not np.isfinite(point).all() or np.linalg.norm(normal) == 0:
        return blank
    return point, _unit(normal), True


def gaussian_cap(directions, sigma=10, degrees=9.95):
    """Independent symmetric extension, explicit kernel and angular cap."""
    n = np.asarray(directions, dtype=float)
    radius = int(4 * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    k /= k.sum()
    u = n
    for axis in (0, 1):
        pad = [(0, 0)] * 3
        pad[axis] = (radius, radius)
        ext = np.pad(u, pad, mode="symmetric")
        u = sliding_window_view(ext, len(k), axis=axis) @ k
    n, u = _unit(n), _unit(u)
    dot = np.sum(u * n, axis=-1, keepdims=True)
    perp = u - dot * n
    theta = np.minimum(
        np.arctan2(np.linalg.norm(perp, axis=-1, keepdims=True), dot),
        np.deg2rad(degrees),
    )
    result = n * np.cos(theta) + _unit(perp) * np.sin(theta)
    return np.where(np.linalg.norm(n, axis=-1, keepdims=True) > 0, _unit(result), 0)


def _triangles(shape):
    for y in range(shape[0] - 1):
        for x in range(shape[1] - 1):
            v = [(y, x), (y, x + 1), (y + 1, x + 1), (y + 1, x)]
            for m in range(4):
                yield y, x, m, np.array([v[m], v[(m + 1) % 4], v[m - 1]])


def _volume(p, d, t):
    q = p + t * d
    return d @ np.cross(q[1] - q[0], q[2] - q[0])


def failure(p, d, depth):
    """Minimize three determinant quadratics, without solving for first roots."""
    p = np.asarray(p, dtype=float)
    d = np.asarray(d, dtype=float)
    p = p - p[0]
    m, c, r = [_volume(p, d, t) for t in (-depth, 0, depth)]
    if np.any(np.minimum(np.minimum(m, r), c) <= 0):
        return True
    a, b = (r + m) * 0.5 - c, (r - m) * 0.5
    for index in np.flatnonzero((a > 0) & (np.abs(b) < 2 * a)):
        if _volume(p, d, -depth * b[index] / (2 * a[index]))[index] <= 0:
            return True
    return False


def flags(p, d, valid, depth):
    out = np.zeros(valid.shape, dtype=np.uint8)
    for y, x, m, loc in _triangles(valid.shape):
        k = tuple(loc.T)
        if valid[k].all() and failure(p[k], d[k], depth):
            out[y, x] |= 1 << m
    return out


def ray_mask(bits):
    """Convert four right-angle triangle flags at each cell into vertex incidence."""
    marked = np.zeros(bits.shape, bool)
    for y, x, m, loc in _triangles(bits.shape):
        if bits[y, x] & (1 << m):
            marked[tuple(loc.T)] = True
    return marked


def rollback(p, n, candidate, valid, depth=13.5, batch=False):
    """Sequential fresh triangle checks, or repeated simultaneous rounds."""
    before = flags(p, n, valid, depth)
    d = candidate.copy()
    while True:
        reset = np.zeros(valid.shape, bool)
        for y, x, m, loc in _triangles(valid.shape):
            if before[y, x] & (1 << m):
                continue
            k = tuple(loc.T)
            if valid[k].all() and np.any(d[k] != n[k]) and failure(p[k], d[k], depth):
                reset[k] = True
                if not batch:
                    d[k] = n[k]
        if not reset.any():
            return d
        d[reset] = n[reset]


def endpoints(p, d, valid, t):
    """Evaluate both rounded tip layers with the adjacent signed layer."""
    t = np.sort(np.asarray(t, dtype="f"))
    out = np.zeros((2, *valid.shape), np.uint8)
    for side, (i, j) in enumerate(((0, 1), (-1, -2))):
        tip = (p.astype("f") + d.astype("f") * t[i]).astype(float)
        adj = (p.astype("f") + d.astype("f") * t[j]).astype(float)
        vel = (tip - adj) / (float(t[i]) - float(t[j]))
        for y, x, m, loc in _triangles(valid.shape):
            k = tuple(loc.T)
            if valid[k].all() and np.any(_volume(tip[k], vel[k], 0) <= 0):
                out[side, y, x] |= 1 << m
    return out


def sample_exact(ct, origin, p, d, valid, t):
    """Reference trilinear weighted sum on the same rounded global locations."""
    raw = np.zeros((len(t),) + valid.shape, float)
    inside = np.zeros_like(raw, bool)
    for i, depth in enumerate(np.asarray(t, dtype="f")):
        q = (p.astype("f") + d.astype("f") * depth).astype(float)[..., ::-1] - origin
        inside[i] = valid & (
            (q >= 0) & (q < np.asarray(ct.shape)) & (q <= np.asarray(ct.shape) - 1)
        ).all(-1)
        lo = np.floor(q).astype(int)
        frac = q - lo
        for corner in product([0, 1], repeat=3):
            coord = lo + corner
            use = valid & ((coord >= 0) & (coord < ct.shape)).all(-1)
            weight = np.prod(np.where(corner, frac, 1 - frac), axis=-1)
            raw[i, use] += weight[use] * ct[tuple(coord[use].T)]
    return raw, inside
