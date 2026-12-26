"""Decode and score fixed physical CT voxels from anonymous surface stacks.

See PROTOCOL.md for the endpoint, data split and interpretation. No source file
or renderer imports are needed. All spatial coordinates are in isotropic voxels.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree


def _real(a, name, shape=None):
    a = np.asarray(a)
    if (a.dtype.kind not in "iuf" or (shape is not None and a.shape != shape)
            or not np.isfinite(a).all()):
        raise ValueError(f"{name} must be finite and real, expected shape {shape}")
    return a.astype(np.float64, copy=False)


def _targets(ref, core, radius, ct_shape):
    """Enumerate in ZYX array order. Core/guard ties are outside the target."""
    tree = cKDTree(ref[core])
    guard = cKDTree(ref[~core]) if not core.all() else None
    lo = np.ceil(tree.mins - radius).astype(np.int64)
    hi = np.floor(tree.maxes + radius).astype(np.int64)
    nx, ny, nz = hi - lo + 1
    targets, distances = [], []
    # Bound temporary arrays independently of crop size.
    for start in range(0, nx * ny * nz, 65536):
        i = np.arange(start, min(start + 65536, nx * ny * nz))
        q = np.column_stack((i % nx, (i // nx) % ny, i // (nx * ny))) + lo
        d = tree.query(q, distance_upper_bound=radius + 1e-8, workers=1)[0]
        keep = d <= radius
        q, d = q[keep], d[keep]
        if guard is not None:
            keep = d < guard.query(q, distance_upper_bound=radius + 1e-8, workers=1)[0]
            q, d = q[keep], d[keep]
        if len(d):
            if (q < 1).any() or (q >= np.array(ct_shape[::-1]) - 1).any():
                raise ValueError("CT crop needs a one-voxel halo around every target")
            targets.append(q)
            distances.append(d)
    if not targets:
        raise ValueError("no reference targets in the core")
    return np.vstack(targets), np.concatenate(distances)


def _decode(xyz, values, target):
    """Decode from exactly eight nearest sites, without a distance cutoff."""
    tree = cKDTree(xyz)
    nearest = np.empty(len(target))
    predictions, distances = np.empty_like(nearest), np.empty_like(nearest)
    for start in range(0, len(target), 32768):
        sl = slice(start, start + 32768)
        d, index = tree.query(target[sl], k=8, workers=1)
        v = values[index]
        nearest[sl], distances[sl] = v[:, 0], d[:, 0]
        exact = d[:, 0] == 0
        d[exact] = 1  # Ignore these weights and keep the coincident value below.
        w = (d[:, :1] / d) ** 2
        idw = (w * v).sum(axis=1) / w.sum(axis=1)
        predictions[sl] = np.where(exact, v[:, 0], idw)
    return predictions, nearest, distances


def _score(error, nearest_error, weight, distances, hits):
    if not len(error):
        return {"n": 0}
    absolute = np.abs(error)
    return {
        "n": len(error),
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt((error ** 2).mean())),
        "bias": float(error.mean()),
        "variation_mae": (float((weight * absolute).sum() / weight.sum())
                          if weight.sum() else None),
        "nearest_mae": float(np.abs(nearest_error).mean()),
        "target_bins_hit": int(np.count_nonzero(hits)),
        "target_fraction_hit": float(np.mean(hits > 0)),
        "extra_hits": int(hits.sum() - np.count_nonzero(hits)),
        "mean_distance": float(distances.mean()),
        "p95_distance": float(np.percentile(distances, 95)),
        "fraction_farther_than_one": float(np.mean(distances > 1)),
    }


def evaluate(ct_zyx, reference_xyz, offsets, methods: Mapping, core=None):
    """Compare anonymous stacks against an identical set of raw CT intensities.

    CT indexed [z,y,x], integer-centered XYZ positions in local coordinates.
    reference_xyz is [H,W,3]. The optional fixed boolean [H,W] core limits the
    scored region only. Each method maps a string to (centers_xyz, unit_dirs_xyz)
    or (centers_xyz, unit_dirs_xyz, exported_stack_dhw). All values must be
    finite in the same raw CT scale. Return JSON-compatible summary statistics.
    """
    ct = _real(ct_zyx, "CT")
    ref = _real(reference_xyz, "reference")
    offsets = _real(offsets, "offsets")
    if ct.ndim != 3 or ref.ndim != 3 or ref.shape[-1] != 3 or not ref.size:
        raise ValueError("expected CT [Z,Y,X] and reference [H,W,3]")
    last = np.array(ct.shape[::-1]) - 1
    if (ref < 0).any() or (ref > last).any():
        raise ValueError("reference lies outside the CT crop")
    if (offsets.ndim != 1 or len(offsets) < 2 or not np.allclose(
            offsets, np.arange(len(offsets)) - (len(offsets)-1)/2, atol=1e-9, rtol=0)):
        raise ValueError("expected symmetric increasing unit-step offsets")
    if not methods or ref.shape[0] * ref.shape[1] * len(offsets) < 8:
        raise ValueError("at least one method and eight sample sites are required")
    if core is None:
        core = np.zeros(ref.shape[:2], bool)
        core[2:-2, 2:-2] = True
    core = np.asarray(core)
    if core.shape != ref.shape[:2] or core.dtype.kind != "b" or not core.any():
        raise ValueError("core must be a nonempty boolean [H,W] mask")

    radius = offsets[-1]
    target, depth = _targets(ref, core, radius, ct.shape)
    z, y, x = target.T[::-1]
    truth = ct[z, y, x]
    variation = np.zeros_like(truth)
    for step in (-1, 1):
        variation += np.abs(truth - ct[z + step, y, x])
        variation += np.abs(truth - ct[z, y + step, x])
        variation += np.abs(truth - ct[z, y, x + step])
    keys = np.ravel_multi_index((z, y, x), ct.shape)
    groups = {
        "all": slice(None),
        "inner": depth <= radius/3,
        "middle": (depth > radius/3) & (depth <= 2*radius/3),
        "outer": depth > 2*radius/3,
    }
    stack_shape = (len(offsets), *ref.shape[:2])
    report = {
        "stack_shape": list(stack_shape),
        "core_size": int(core.sum()),
        "n_samples": int(np.prod(stack_shape)),
        "n_targets": len(truth),
        "target_ct_std": float(truth.std()),
        "methods": {},
    }
    for name, spec in methods.items():
        if not isinstance(name, str) or len(spec) not in (2, 3):
            raise ValueError("use string IDs and (centers, directions[, stack])")
        p = _real(spec[0], name + " centers", ref.shape)
        direction = _real(spec[1], name + " directions", ref.shape)
        length_error = np.abs(np.linalg.norm(direction, axis=-1) - 1)
        if length_error.max() > 2e-5:
            raise ValueError(f"{name} has non-unit directions")
        xyz = (p + offsets[:, None, None, None] * direction).reshape(-1, 3)
        if (xyz < 0).any() or (xyz > last).any():
            raise ValueError(f"{name} samples outside the crop")
        independent = map_coordinates(
            ct, xyz.T[::-1], order=1, prefilter=False, mode="constant", cval=np.nan)
        supplied = len(spec) == 3
        values = (_real(spec[2], name + " stack", stack_shape).ravel()
                  if supplied else independent)
        shift = np.linalg.norm(p - ref, axis=-1)
        entry = {
            "center_shift_max": float(shift.max()),
            "center_shift_mean": float(shift.mean()),
            "direction_length_error_max": float(length_error.max()),
            "stack_supplied": supplied,
            "sampling_mae": float(np.abs(values - independent).mean()) if supplied else None,
            "sampling_max_error": float(np.abs(values - independent).max()) if supplied else None,
        }
        pred, nearest, distances = _decode(xyz, values, target)
        # Only visits to fixed target bins count. Duplicates do not raise coverage.
        rounded = np.floor(xyz + 0.5).astype(np.int64)
        sampled_keys = np.ravel_multi_index(tuple(rounded.T[::-1]), ct.shape)
        sampled_keys.sort()
        hits = (np.searchsorted(sampled_keys, keys, side="right")
                - np.searchsorted(sampled_keys, keys, side="left"))
        for group, mask in groups.items():
            entry[group] = _score(
                pred[mask] - truth[mask], nearest[mask] - truth[mask],
                variation[mask], distances[mask], hits[mask])
        report["methods"][name] = entry
    return report
