"""Spatial block diagnostics for paired reviewed-pixel comparisons.

These routines operate on flat arrays already restricted to one fixed population.
Class-indexed histograms use negative then positive rows and ascending byte values.
"""

import numpy as np


def ratio(num, den):
    return float(num / den) if den else None


def block_ids(flat_index, width, side):
    """Dense raster-order IDs for the occupied UV blocks, partial edges included."""
    row, col = np.divmod(flat_index, width)
    code = (row // side) * ((width + side - 1) // side) + col // side
    return np.unique(code, return_inverse=True)[1].astype(np.int32)


def counts_by_class(ids, positive):
    return np.bincount(
        ids * 2 + positive.astype(np.int32),
        minlength=2 * (ids.max() + 1) if ids.size else 0,
    ).reshape(-1, 2)


def counts_by_score(ids, positive, q):
    index = ids * 512 + positive.astype(np.int32) * 256 + q
    return np.bincount(
        index, minlength=512 * (ids.max() + 1) if ids.size else 0
    ).reshape(-1, 2, 256)


def measures(hist):
    """Trapezoidal ROC, right-step AP and first tie-inclusive ROC point at ≥80% recall."""
    neg, pos = np.moveaxis(np.asarray(hist, dtype=np.float64), -2, 0)
    tp = pos[..., ::-1].cumsum(axis=-1)
    fp = neg[..., ::-1].cumsum(axis=-1)
    p, n = tp[..., -1], fp[..., -1]
    if np.any((p == 0) | (n == 0)):
        raise ValueError("Both classes required for ranked performance")
    auroc = (neg[..., ::-1] * (tp - 0.5 * pos[..., ::-1])).sum(axis=-1) / (n * p)
    ap = (pos[..., ::-1] * tp / np.maximum(1, tp + fp)).sum(axis=-1) / p
    idx = (5 * tp >= 4 * p[..., None]).argmax(axis=-1)
    fpr = np.take_along_axis(fp, idx[..., None], axis=-1)[..., 0] / n
    return np.stack((auroc, ap, fpr), axis=-1)


def support(blocks):
    """Effective number of similarly occupied blocks, unadjusted for dependence."""

    def describe(c):
        total = int(c.sum())
        occupied = int(np.count_nonzero(c))
        size = c.astype(float)
        return {
            "pixels": total,
            "occupied": occupied,
            "effective": ratio(total**2, np.dot(size, size)) if total else 0.0,
            "largest_share": ratio(c.max(), total) if total else None,
        }

    return {
        "all": describe(blocks.sum(axis=1)),
        "negative": describe(blocks[:, 0]),
        "positive": describe(blocks[:, 1]),
    }


def weights(blocks, draws, seed):
    """One matrix of block multiplicities for every aligned renderer and pair."""
    n = len(blocks)
    if not n:
        return np.zeros((draws, 0)), np.zeros(draws, bool)
    idx = np.random.default_rng(seed).integers(n, size=(draws, n))
    idx += np.arange(draws)[:, None] * n
    w = np.bincount(idx.ravel(), minlength=draws * n).reshape(draws, n).astype(float)
    return w, (w @ blocks > 0).all(axis=1)


def bootstrap_metrics(hist, weights):
    result = np.empty((len(weights), 3))
    flat = hist.reshape(len(hist), 512).astype(float)
    for j in range(0, len(weights), 256):
        sl = slice(j, j + 256)
        result[sl] = measures((weights[sl] @ flat).reshape(-1, 2, 256))
    return result


def interval(paired):
    return np.quantile(paired, [0.025, 0.975], axis=0, method="linear").tolist()
