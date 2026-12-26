"""Streaming paired comparisons of fixed Reader outputs. No model or CT access."""

from pathlib import Path

import numpy as np

if __package__:
    from . import block_stats as bs
else:
    import block_stats as bs

METHODS = ("bicubic", "guard", "linear", "gauss10", "rollback")
PAIRS = ((1, 0), (2, 0), (3, 0), (4, 0), (1, 2), (1, 3), (1, 4))
LABELS = tuple(METHODS[a] + " minus " + METHODS[b] for a, b in PAIRS)
METRICS = ("AUROC", "AP", "FPR80")
RAW = ("signed", "absolute", "label_aligned", "signed_positive", "signed_negative")
SIZES = (256, 512)
DRAWS = 2000


def read_strip(value, shape, sl, reviewed):
    """Opening map paths per strip bounds working-set growth on large panels."""
    arr = (
        np.load(value, mmap_mode="r", allow_pickle=False)
        if isinstance(value, (str, Path))
        else value
    )
    if arr.dtype != np.float32:
        raise ValueError("Require native float32 scores")
    if arr.shape == shape:
        img = arr[sl]
    elif arr.shape == (4, *shape):
        img = arr[:, sl, :].mean(axis=0)
    else:
        raise ValueError("Scores must have shape H,W or 4,H,W")
    result = img[reviewed]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite prediction on the fixed reviewed support")
    return result


def collect(ink, mask, scores, seeds):
    if set(scores) != set(METHODS):
        raise ValueError(f"Required methods {METHODS}")
    if "all" in seeds:
        raise ValueError("The all population is always defined by mask")
    if (
        ink.ndim != 2
        or not ink.size
        or any(
            v.shape != ink.shape or v.dtype != bool
            for v in (ink, mask, *seeds.values())
        )
    ):
        raise ValueError(
            "Need matching 2D boolean ink, reviewed mask and fixed subsets"
        )
    h, w = ink.shape
    rows, cols = (h + 255) // 256, (w + 255) // 256
    # Raster-grid arrays for the smallest block size. All larger grids are sums.
    hist = {
        k: np.zeros((rows, cols, len(METHODS), 2, 256), np.int32)
        for k in ("all", *seeds)
    }
    # Per class and comparison: signed sum, magnitude sum, raw and byte counts.
    raw = {k: np.zeros((rows, cols, len(PAIRS), 2, 4), float) for k in hist}
    for y in range(0, h, 128):
        sl = slice(y, y + 128)
        use = mask[sl]
        if not use.any():
            continue
        truth = ink[sl][use]
        x = np.nonzero(use)[1].astype(np.int32)
        cell = (x // 256) * 2 + truth
        s = [read_strip(scores[k], ink.shape, sl, use) for k in METHODS]
        q = [np.clip(a * 255, 0, 255).astype(np.uint8) for a in s]
        for key, tensor in hist.items():
            take = slice(None) if key == "all" else seeds[key][sl][use]
            if key != "all" and not take.any():
                continue
            bins = cell[take]
            for j, v in enumerate(q):
                counts = np.bincount(bins * 256 + v[take], minlength=cols * 512)
                tensor[y // 256, :, j] += counts.reshape(cols, 2, 256).astype(np.int32)
            for i, (a, b) in enumerate(PAIRS):
                delta = s[a][take].astype(float) - s[b][take]
                for j, v in enumerate(
                    (delta, np.abs(delta), delta != 0, q[a][take] != q[b][take])
                ):
                    sums = np.bincount(bins, weights=v, minlength=cols * 2)
                    raw[key][y // 256, :, i, :, j] += sums.reshape(cols, 2)
    return hist, raw


def blocks(a, size):
    rows, cols = a.shape[:2]
    if size == 512:
        summed = np.zeros(
            ((rows + 1) // 2, (cols + 1) // 2, *a.shape[2:]), dtype=a.dtype
        )
        for i in (0, 1):
            for j in (0, 1):
                v = a[i::2, j::2]
                summed[: len(v), : v.shape[1]] += v
        a = summed
    return a.reshape(-1, *a.shape[2:])


def support_reasons(s, usable):
    issues = []
    if s["all"]["occupied"] < 10:
        issues.append("fewer than 10 occupied blocks")
    if s["all"]["effective"] < 5:
        issues.append("effective block count below 5")
    for cls in ("positive", "negative"):
        if s[cls]["occupied"] < 5:
            issues.append(f"fewer than 5 {cls} blocks")
        if s[cls]["effective"] < 3:
            issues.append(f"effective {cls} block count below 3")
    if usable < 1900:
        issues.append("fewer than 1900 valid draws")
    return issues


def raw_values(moment, counts):
    """Per-pixel changes on exactly the ranked population. Missing classes stay null."""
    n, p = np.moveaxis(counts, -1, 0)
    out = []
    for u, v in (
        (moment[..., 0].sum(-1), n + p),
        (moment[..., 1].sum(-1), n + p),
        (moment[..., 1, 0] - moment[..., 0, 0], n + p),
        (moment[..., 1, 0], p),
        (moment[..., 0, 0], n),
    ):
        out.append(np.divide(u, v, out=np.full(np.shape(u), np.nan), where=v > 0))
    return np.stack(out, axis=-1)


def raw_dict(x):
    return {k: float(v) if np.isfinite(v) else None for k, v in zip(RAW, x)}


def points(h, r):
    by_class = h.sum(axis=(0, 3))
    if not (by_class == by_class[:1]).all():
        raise ValueError("Methods do not share the full cohort")
    counts = by_class[0]
    supported = bool((counts > 0).all())
    value = bs.measures(h.sum(axis=0)) if supported else None
    out = {
        "reviewed": int(counts.sum()),
        "positive": int(counts[1]),
        "negative": int(counts[0]),
        "scores": {
            k: value[j].tolist() if supported else None for j, k in enumerate(METHODS)
        },
        "comparisons": {},
        "grids": {},
    }
    totals = r.sum(axis=0)
    for i, (a, b) in enumerate(PAIRS):
        moment = totals[i]
        raw = raw_dict(raw_values(moment, counts))
        raw.update(
            changed_raw=int(moment[:, 2].sum()), changed_byte=int(moment[:, 3].sum())
        )
        out["comparisons"][LABELS[i]] = {
            "delta": (value[a] - value[b]).tolist() if supported else None,
            "raw": raw,
        }
    return out


def ci_row(byte, continuous, issues, raw_blocks, byte_blocks):
    reasons = list(issues)
    if raw_blocks < 5:
        reasons.append("fewer than 5 raw-change blocks")
    raw_ci = bs.interval(continuous) if not reasons else None
    if byte_blocks < 5:
        reasons.append("fewer than 5 byte-change blocks")
    ci = bs.interval(byte) if not reasons else None
    return {
        "changed_raw_blocks": int(raw_blocks),
        "changed_byte_blocks": int(byte_blocks),
        "ci95": ci,
        "raw_ci95": raw_ci,
        "reasons": reasons,
    }


def grid(h, r, seed):
    cc = h[:, 0].sum(axis=-1)
    used = cc.sum(axis=-1) > 0
    h, r, cc = h[used], r[used], cc[used]
    support = bs.support(cc)
    weights, valid = bs.weights(cc, DRAWS, seed)
    valid_draws = int(valid.sum())
    issues = support_reasons(support, valid_draws)
    out = {
        "support": support,
        "valid_draws": valid_draws,
        "reasons": issues,
        "comparisons": {},
    }
    # Keep original draw numbers for equal-panel pairing. Never replace invalid rows.
    paired = np.full((DRAWS, len(PAIRS), len(METRICS) + len(RAW)), np.nan)
    if not issues:
        w = weights[valid]
        denominator = w @ cc
        values = np.stack(
            [bs.bootstrap_metrics(h[:, j], w) for j in range(len(METHODS))], axis=1
        )
    for i, (a, b) in enumerate(PAIRS):
        m = r[:, i]
        changes = (m[:, :, 2:].sum(axis=1) > 0).sum(axis=0)
        if not issues:
            paired[valid, i, :3] = values[:, a] - values[:, b]
            totals = (w @ m.reshape(len(m), 8)).reshape(-1, 2, 4)
            paired[valid, i, 3:] = raw_values(totals, denominator)
        out["comparisons"][LABELS[i]] = ci_row(
            paired[valid, i, :3], paired[valid, i, 3:], issues, *changes
        )
    return out, (paired, valid)


def panel_bundle(ink, mask, scores, seeds, *, seed=4):
    """Return (JSON-ready report, paired draw cache). The cache stays in process."""
    hist, raw = collect(ink, mask, scores, seeds)
    out = {
        "seed": int(seed),
        "draws": DRAWS,
        "metric_order": list(METRICS),
        "raw_order": list(RAW),
        "populations": {},
    }
    cache = {}
    for key in hist:
        h, r = hist[key], raw[key]
        summary = out["populations"][key] = points(blocks(h, 256), blocks(r, 256))
        row = cache[key] = {}
        for size in SIZES:
            summary["grids"][str(size)], row[str(size)] = grid(
                blocks(h, size), blocks(r, size), seed
            )
    return out, cache


def panel_summary(ink, mask, scores, seeds, *, seed=4):
    """Evaluate all reviewed pixels, plus each precomputed seed intersection."""
    return panel_bundle(ink, mask, scores, seeds, seed=seed)[0]


def average(observations):
    """Equal-panel mean. A missing endpoint cannot silently shorten the roster."""
    if any(x is None for x in observations):
        return None
    return np.mean(observations, axis=0).tolist()


def aggregate(panels):
    """Macro average of a declared PHerc1447 panel roster from panel_bundle.

    Use independently seeded panels. There is no cross-scroll pooling. Every panel
    must qualify for a contrast interval. The raw pixel counts remain summed.
    """
    ids = list(panels)
    if not ids or any("841" in str(k) or "w00" in str(k).lower() for k in ids):
        raise ValueError("Supply an original PHerc1447 panel roster only")
    reports = [v[0] for v in panels.values()]
    if len({d["seed"] for d in reports}) != len(ids):
        raise ValueError("Use a different prespecified seed for each panel")
    labels = reports[0]["populations"]
    if any(set(r["populations"]) != set(labels) for r in reports):
        raise ValueError("Inconsistent population keys across panels")
    out = {
        "panels": ids,
        "draws": DRAWS,
        "metric_order": list(METRICS),
        "raw_order": list(RAW),
        "populations": {},
    }
    for key in labels:
        entries = [d["populations"][key] for d in reports]
        row = out["populations"][key] = {
            k: sum(e[k] for e in entries) for k in ("reviewed", "positive", "negative")
        }
        row["scores"] = {k: average([e["scores"][k] for e in entries]) for k in METHODS}
        row["comparisons"] = {}
        for name in LABELS:
            comparisons = [e["comparisons"][name] for e in entries]
            raw = {k: average([c["raw"][k] for c in comparisons]) for k in RAW}
            for k in ("changed_raw", "changed_byte"):
                raw[k] = sum(c["raw"][k] for c in comparisons)
            row["comparisons"][name] = {
                "delta": average([c["delta"] for c in comparisons]),
                "raw": raw,
            }
        row["grids"] = {}
        for size in ("256", "512"):
            panel_grids = [e["grids"][size] for e in entries]
            samples, accepted = zip(*(v[1][key][size] for v in panels.values()))
            valid = np.logical_and.reduce(accepted)
            draws = sum(v[valid] for v in samples) / len(samples)
            g = row["grids"][size] = {
                "valid_draws": int(valid.sum()),
                "comparisons": {},
            }
            for i, name in enumerate(LABELS):
                stats = [p["comparisons"][name] for p in panel_grids]
                bad_byte = [p for p, r in zip(ids, stats) if r["ci95"] is None]
                bad_raw = [p for p, r in zip(ids, stats) if r["raw_ci95"] is None]
                enough = g["valid_draws"] >= 1900
                g["comparisons"][name] = {
                    "ci95": bs.interval(draws[:, i, :3])
                    if enough and not bad_byte
                    else None,
                    "raw_ci95": bs.interval(draws[:, i, 3:])
                    if enough and not bad_raw
                    else None,
                    "insufficient_byte_panels": bad_byte,
                    "insufficient_raw_panels": bad_raw,
                }
    return out
