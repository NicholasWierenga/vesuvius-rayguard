"""Independent checks for single-panel RayGuard outcome tables. No model or CT code."""

from pathlib import Path

import numpy as np

METHODS = ("bicubic", "guard", "linear", "gauss10", "rollback")
RAW = ("signed", "absolute", "label_aligned", "signed_positive", "signed_negative")
PRIMARY = "guard minus bicubic"
ORDER = tuple(f"{a} minus {b}" for b in ("bicubic",) for a in METHODS[1:]) + tuple(
    "guard minus " + b for b in METHODS[2:]
)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def ranked(q, y):
    """Direct sorting with half a win for an equal positive-negative score."""
    pos, neg = np.sort(q[y]), np.sort(q[~y])
    p, n = len(pos), len(neg)
    if p == 0 or n == 0:
        return None
    t, count = np.unique(pos, return_counts=True)
    below = np.searchsorted(neg, t, "left")
    through = np.searchsorted(neg, t, "right")
    roc = np.dot(count, below + through) / (2 * p * n)
    tp = p - np.searchsorted(pos, t, "left")
    ap = np.dot(count, tp / (tp + n - below)) / p
    cutoff = pos[p - (4 * p + 4) // 5]
    return np.array([roc, ap, (n - np.searchsorted(neg, cutoff, "left")) / n])


def boot_rank(q, truth, blocks, picks):
    """Repeat sampled histograms explicitly, using ascending rather than ROC traversal."""
    h = np.bincount(
        512 * blocks + 256 * truth.astype(np.int32) + q, minlength=512 * picks.shape[1]
    ).reshape(-1, 2, 256)
    parts = []
    for start in range(0, len(picks), 24):
        neg, pos = h[picks[start : start + 24]].sum(axis=1).transpose(1, 0, 2)
        n, p = neg.sum(axis=1), pos.sum(axis=1)
        less = neg.cumsum(axis=1) - neg
        auc = ((less + 0.5 * neg) * pos).sum(axis=1) / (p * n)
        tp = p[:, None] - pos.cumsum(axis=1) + pos
        fp = n[:, None] - less
        ap = (pos * tp / np.maximum(1, tp + fp)).sum(axis=1) / p
        ix = (5 * tp >= 4 * p[:, None]).sum(axis=1) - 1
        parts.append(np.array([auc, ap, fp[np.arange(len(ix)), ix] / n]).T)
    return np.vstack(parts)


def verify_grid(y, s, q, grid, flat, width, side, seed, check):
    # Use row-major codes and remove empty cells via a lookup table.
    code = (flat // width // side) * ((width + side - 1) // side) + (
        flat % width
    ) // side
    cells = np.bincount(code)
    occupied = cells > 0
    labels = (np.cumsum(occupied, dtype=np.int32) - 1)[code]
    n = int(occupied.sum())
    pos = np.bincount(labels[y], minlength=n)
    total = cells[occupied]
    neg = total - pos
    for name, v in (("all", total), ("positive", pos), ("negative", neg)):
        record = grid["support"][name]
        check(record["occupied"], np.count_nonzero(v))
        check(record["effective"], v.sum() ** 2 / np.dot(v, v) if v.any() else 0.0)
    picks = (
        np.random.default_rng(seed).integers(n, size=(2000, n))
        if n
        else np.empty((0, 0), int)
    )
    ok = (pos[picks].sum(axis=1) > 0) & (neg[picks].sum(axis=1) > 0)
    picks = picks[ok]
    check(grid["valid_draws"], len(picks))
    good = (
        n >= 10
        and (pos > 0).sum() >= 5
        and (neg > 0).sum() >= 5
        and len(picks) >= 1900
        and total.sum() ** 2 >= 5 * np.dot(total, total)
        and all(v.sum() ** 2 >= 3 * np.dot(v, v) for v in (pos, neg))
    )
    for pair in ORDER:
        a, b = pair.split(" minus ")
        status = grid["comparisons"][pair]
        for values, key, count in (
            (s, "raw_ci95", "changed_raw_blocks"),
            (q, "ci95", "changed_byte_blocks"),
        ):
            changed = np.count_nonzero(
                np.bincount(labels[values[a] != values[b]], minlength=n)
            )
            check(status[count], changed)
            require(
                (status[key] is not None) == (good and changed >= 5),
                f"Support rule disagreement on {pair}: {key}",
            )
    primary = grid["comparisons"][PRIMARY]
    if primary["ci95"] is not None:
        d = boot_rank(q["guard"], y, labels, picks) - boot_rank(
            q["bicubic"], y, labels, picks
        )
        check(primary["ci95"], np.percentile(d, [2.5, 97.5], axis=0))
    if primary["raw_ci95"] is not None:
        d = s["guard"].astype(float) - s["bicubic"]

        def pooled(weight):
            return np.bincount(labels, weights=weight, minlength=n)[picks].sum(axis=1)

        u, v = pooled(d * y), pooled(d * (~y))
        t, f = pos[picks].sum(axis=1), neg[picks].sum(axis=1)
        terms = np.column_stack(
            (
                (u + v) / (t + f),
                pooled(abs(d)) / (t + f),
                (u - v) / (t + f),
                u / t,
                v / f,
            )
        )
        check(primary["raw_ci95"], np.percentile(terms, [2.5, 97.5], axis=0))


def check_flat(row, truth, scores, *, positions=None, width=None, seed=4):
    """Verify one fixed population row from 1D floating scores and Boolean labels.

    Pass local linear pixel indices and the raster width to check both grids.
    """
    errors = []

    def check(got, want):
        if want is None or got is None:
            require(got is want, "Mismatched undefined statistic")
            return
        require(np.shape(got) == np.shape(want), "Statistic shape mismatch")
        err = float(
            np.max(np.abs(np.asarray(got, dtype=float) - np.asarray(want, dtype=float)))
        )
        require(err <= 2e-11, f"Statistic mismatch: {got} vs {want}")
        errors.append(err)

    y = np.asarray(truth)
    require(y.ndim == 1 and y.dtype == bool, "Use a flat Boolean label vector")
    check(row["reviewed"], len(y))
    check(row["positive"], y.sum())
    check(row["negative"], len(y) - y.sum())
    require(set(scores) == set(METHODS) == set(row["scores"]), "Wrong methods")
    require(set(row["comparisons"]) == set(ORDER), "Wrong comparisons")
    s = {k: np.asarray(v) for k, v in scores.items()}
    q = {}
    ranks = {}
    for name, v in s.items():
        require(
            v.shape == y.shape and v.dtype == np.float32 and np.isfinite(v).all(),
            "Expected matching finite float32 vectors",
        )
        q[name] = np.uint8(np.clip(v * 255, 0, 255))
        ranks[name] = ranked(q[name], y)
        check(row["scores"][name], ranks[name])
    for pair in ORDER:
        a, b = pair.split(" minus ")
        result = row["comparisons"][pair]
        check(result["delta"], None if ranks[a] is None else ranks[a] - ranks[b])
        raw = result["raw"]
        d = s[a].astype(float) - s[b]
        check(raw["changed_raw"], np.count_nonzero(d))
        check(raw["changed_byte"], np.count_nonzero(q[a] != q[b]))
        positive = d.sum(where=y)
        negative = d.sum(where=~y)
        for field, num, den in zip(
            RAW,
            [d.sum(), abs(d).sum(), positive - negative, positive, negative],
            [len(y)] * 3 + [y.sum(), len(y) - y.sum()],
        ):
            check(raw[field], num / den if den else None)
        del d
    require(set(row["grids"]) == {"256", "512"}, "Missing grid")
    for size, g in row["grids"].items():
        for k in ORDER:
            for key, dim in [("ci95", 3), ("raw_ci95", 5)]:
                interval = g["comparisons"][k][key]
                if interval is not None:
                    x = np.asarray(interval)
                    require(
                        x.shape == (2, dim)
                        and np.isfinite(x).all()
                        and (x[0] <= x[1]).all(),
                        "Bad interval bounds",
                    )
        if positions is not None:
            require(
                width and np.shape(positions) == y.shape,
                "Supply local flat positions and raster width",
            )
            verify_grid(
                y, s, q, g, np.asarray(positions), width, int(size), seed, check
            )
    return {
        "checked_pixels": len(y),
        "checks": len(errors),
        "max_abs_error": max(errors),
    }


def check_panel(report, ink, mask, scores, seeds):
    """Adapt original Boolean masks and float32 arrays or NPY paths for check_flat."""
    require(
        report["metric_order"] == ["AUROC", "AP", "FPR80"]
        and tuple(report["raw_order"]) == RAW,
        "Metric order mismatch",
    )
    require(
        report["draws"] == 2000 and set(report["populations"]) == {"all", *seeds},
        "Panel schema mismatch",
    )
    require(
        ink.shape == mask.shape and ink.dtype == mask.dtype == bool, "Bad label arrays"
    )
    loc = np.flatnonzero(mask).astype(np.int32)
    y = ink.ravel()[loc]
    values = {}
    for name, value in scores.items():
        arr = (
            np.load(value, mmap_mode="r", allow_pickle=False)
            if isinstance(value, (str, Path))
            else value
        )
        require(
            arr.dtype == np.float32 and arr.shape in (ink.shape, (4, *ink.shape)),
            "Bad score field",
        )
        if arr.ndim == 2:
            v = arr.ravel()[loc]
        else:
            v = arr[0].ravel()[loc]
            for j in (1, 2, 3):
                v += arr[j].ravel()[loc]
            v *= 0.25
        values[name] = v
        del arr
    out = {}
    for name, row in report["populations"].items():
        ix = slice(None) if name == "all" else seeds[name].ravel()[loc]
        out[name] = check_flat(
            row,
            y[ix],
            {k: v[ix] for k, v in values.items()},
            positions=loc[ix],
            width=mask.shape[1],
            seed=report["seed"],
        )
    return out


def synthetic_test():
    # The scorer is imported only to construct synthetic tables. All checks above
    # are self-contained and can also operate directly on stored JSON.
    if __package__:
        from .paired import panel_summary
    else:
        from paired import panel_summary
    rng = np.random.default_rng(407)
    shape = (5377, 47)
    mask = rng.random(shape) < 0.03
    y = rng.random(shape) < 0.4
    scores = {
        k: rng.integers(0, 16, size=(4, *shape)).astype(np.float32) / 16
        for k in METHODS
    }
    seeds = {
        "empty": np.zeros(shape, bool),
        "sparse": rng.random(shape) < 0.003,
        "positive": y,
        "subset": rng.random(shape) < 0.5,
    }
    table = panel_summary(y, mask, scores, seeds)
    r = check_panel(table, y, mask, scores, seeds)
    require(r["empty"]["checked_pixels"] == 0, "Empty cohort failure")
    all_row = table["populations"]["all"]
    flat = {k: v.mean(axis=0)[mask] for k, v in scores.items()}
    changes = all_row["comparisons"][PRIMARY]["delta"]
    ci = all_row["grids"]["256"]["comparisons"][PRIMARY]["ci95"]
    for value, index in ((changes, 0), (ci[0], 1)):
        saved = value[index]
        value[index] = saved - 0.01
        try:
            check_flat(
                all_row, y[mask], flat, positions=np.flatnonzero(mask), width=shape[1]
            )
        except ValueError:
            pass
        else:
            raise AssertionError("Failed to detect a perturbed score or bound")
        value[index] = saved
    return r


if __name__ == "__main__":
    print(synthetic_test())
