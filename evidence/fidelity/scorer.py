"""Fixed hard-ray CT scorer. NumPy and SciPy only. See PROTOCOL.md."""
from __future__ import annotations
from hashlib import sha256

import numpy as np
from scipy.spatial import cKDTree

DEPTHS = np.arange(28, dtype=np.float32) - 13.5
SEEDS = (17, 83, 241)


def status(limits):
    """Per-site mask from lower/upper unsigned first-singularity distances."""
    lim = np.asarray(limits)
    if lim.ndim != 3 or lim.shape[2] != 2 or not np.isfinite(lim).all():
        raise ValueError("expected finite H by W by 2 prism limits")
    return np.stack([abs(t) < lim[..., int(t >= 0)] for t in DEPTHS])


def hard_rays(core, native, v1):
    """Signed (row, column, sign) list based solely on fixed v1 geometry."""
    if core.dtype != np.bool_ or native.shape != v1.shape or native.shape != (*core.shape, 2):
        raise ValueError("incompatible support mask or prism limits")
    if np.any(core[..., None] & ((native < 0) | (v1 < 0))):
        raise ValueError("hard-ray core must have incident triangles")
    eligible = core[..., None] & (native <= 9.) & (v1 <= 9.)
    y, x, side = np.nonzero(eligible)
    return np.column_stack((y, x, 2*side - 1))


def tube_zyx(centers_xyz, dirs_xyz, rays, shape_zyx, opposite=False):
    """Integer targets in the union of flat-ended outer cylinders, sorted ZYX.

    All input positions must be in an isotropic, CT-local coordinate system.
    The fixed reference directions are normalized in float64 to specify the
    physical tube. The measured sample addresses use the renderer precision.
    """
    if not len(rays):
        return np.empty((0, 3), np.int64)
    y, x, sign = rays.T
    if np.any(abs(sign) != 1):
        raise ValueError("ray signs must be -1 or +1")
    p = centers_xyz[y, x].astype(float)
    d = dirs_xyz[y, x].astype(float)
    norms = np.linalg.norm(d, axis=1)
    if (not np.isfinite(p).all() or not np.isfinite(norms).all()
            or np.max(np.abs(norms-1)) > 2e-5):
        raise ValueError("expected unit reference rays and finite centers")
    d *= ((-sign if opposite else sign)/norms)[:, None]
    # Max distance from mid-segment is hypot(2.25,1.75) < 2.86.
    # Rounding the midpoint shifts each coordinate by at most half a voxel.
    delta = np.indices((7,7,7)).reshape(3,-1).T - 3
    indices = []
    for i in range(0, len(y), 256):
        p0, n = p[i:i+256], d[i:i+256]
        midpoint = np.rint(p0 + 11.25*n).astype(np.int64)
        q = midpoint[:, None] + delta
        diff = q - p0[:, None]
        axial = np.einsum("nki,ni->nk", diff, n)
        lateral2 = np.einsum("nki,nki->nk", diff, diff) - axial**2
        keep = (axial >= 9.) & (axial <= 13.5) & (lateral2 <= 1.75**2)
        keys = np.ravel_multi_index(tuple(q[keep].T[::-1]), shape_zyx, mode="raise")
        indices.append(keys)
    return np.column_stack(np.unravel_index(np.unique(np.concatenate(indices)), shape_zyx))


def digest(*arrays):
    """Stable content hash for fixed integer lists, independent of ZIP metadata."""
    h = sha256()
    for value in arrays:
        a = np.asarray(value, dtype="<i8", order="C")
        h.update(np.asarray([a.ndim, *a.shape], dtype="<i8").tobytes())
        h.update(a.tobytes())
    return h.hexdigest()


def capacities(masks):
    """Fixed per-layer budget from complete, aligned baseline status masks."""
    counts = [m.sum((1, 2)) for m in masks]
    return np.min(counts, axis=0).astype(np.int64) * 95 // 100


def rankings(shape):
    """Generate reusable per-layer common random orders."""
    return tuple(np.random.Generator(np.random.PCG64(seed)).random(shape)
                 .reshape(shape[0], -1).argsort(axis=1, kind="stable")
                 for seed in SEEDS)


def matched_indices(ok, budget, order):
    """Raveled site indices matching an exact quota at every depth."""
    flat = ok.reshape(len(ok), -1)
    if (ok.dtype != np.bool_ or order.shape != flat.shape or budget.shape != (len(ok),)
            or np.any(budget < 0) or np.any(flat.sum(axis=1) < budget)):
        raise ValueError("infeasible per-layer budget or malformed status")
    selected = [rank[row[rank]][:k] + i*flat.shape[1]
                for i, (row, rank, k) in enumerate(zip(flat, order, budget))]
    return np.concatenate(selected)


class Targets:
    """Cache fixed ground truth and independent face-adjacent difference pairs."""
    def __init__(self, ct_zyx, targets_zyx):
        q = np.asarray(targets_zyx)
        if q.ndim != 2 or q.shape[1] != 3 or len(q) == 0:
            raise ValueError("target set must be nonempty N by 3 integer ZYX")
        keys = np.ravel_multi_index(tuple(q.T), ct_zyx.shape)
        if np.any(np.diff(keys) <= 0):
            raise ValueError("targets must be unique in ascending ZYX order")
        self.truth = ct_zyx[tuple(q.T)].astype(float)
        self.xyz = np.ascontiguousarray(q[:, ::-1], dtype=float)
        left, right = [], []
        for axis in range(3):
            ids = np.flatnonzero(q[:, axis] + 1 < ct_zyx.shape[axis])
            shifted = q[ids].copy()
            shifted[:, axis] += 1
            other = np.ravel_multi_index(tuple(shifted.T), ct_zyx.shape)
            pos = np.searchsorted(keys, other)
            keep = (pos < len(q)) & (keys[np.minimum(pos, len(q)-1)] == other)
            left.append(ids[keep])
            right.append(pos[keep])
        self.i, self.j = np.concatenate(left), np.concatenate(right)
        mag = abs(self.truth[self.i] - self.truth[self.j])
        threshold = float(np.percentile(mag[mag > 0], 75)) if np.any(mag > 0) else None
        self.strong = mag >= threshold if threshold else np.zeros_like(mag, bool)
        self.counts = dict(n=len(q), edges=len(self.i), strong_edges=int(self.strong.sum()),
                           contrast_threshold=threshold)

    def score(self, tree, values):
        d, idx = tree.query(self.xyz, k=8, workers=1)
        val = values[idx]
        nearest = val[:, 0]
        distance = d[:, 0].copy()
        exact = distance == 0
        d[exact] = 1
        w = (d[:, :1]/d)**2
        pred = np.where(exact, nearest, (w*val).sum(1)/w.sum(1))
        err = pred - self.truth
        contrast_error = abs(err[self.i] - err[self.j])
        return dict(mae=float(np.mean(abs(err))),
                    nearest_mae=float(np.mean(abs(nearest-self.truth))),
                    mean_distance=float(distance.mean()),
                    fraction_within_one=float(np.mean(distance <= 1)),
                    contrast_mae=float(contrast_error.mean()) if len(contrast_error) else None,
                    strong_mae=float(contrast_error[self.strong].mean()) if self.strong.any() else None)


def score(sites_xyz, stack, ok, targets, budget, orders=None):
    """Audit one arm using actual CT-local sample sites and exported values.

    sites_xyz is [D,H,W,3], stack and ok are [D,H,W]. targets maps side
    labels to Targets. Supply shared rankings and the PREVIOUSLY FIXED budget.
    No candidate direction or candidate CT influences either target set.
    """
    if (sites_xyz.shape != (*ok.shape, 3) or stack.shape != ok.shape
            or ok.ndim != 3 or ok.dtype != np.bool_ or not np.isfinite(stack).all()
            or not np.isfinite(sites_xyz).all() or budget.shape != (len(ok),)
            or budget.dtype.kind not in "iu" or np.any(budget < 0)):
        raise ValueError("expected matching finite positions, stack, bool status and integer budgets")
    xyz = sites_xyz.reshape(-1, 3)
    values = stack.ravel()
    counts = ok.sum((1, 2))

    def decode(ids):
        if len(ids) < 8:
            return None
        tree = cKDTree(xyz[ids])
        vals = values[ids]
        return {name: target.score(tree, vals) for name, target in targets.items()}

    result = dict(available=counts.tolist(), shortfall=np.maximum(budget-counts, 0).tolist(),
                  matched=None, seed_scores=None, positive=decode(np.flatnonzero(ok)),
                  unrestricted=decode(np.arange(stack.size)))
    if not np.any(counts < budget) and budget.sum() >= 8:
        trials = []
        for order in rankings(ok.shape) if orders is None else orders:
            trials.append(decode(matched_indices(ok, budget, order)))
        result["seed_scores"] = trials
        result["matched"] = {
            name: {k: (float(np.mean([t[name][k] for t in trials])) if v is not None else None)
                   for k, v in scores.items()}
            for name, scores in trials[0].items()
        }
    return result
