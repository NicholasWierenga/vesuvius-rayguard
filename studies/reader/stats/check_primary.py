"""Independent PHerc1447 equal-winding validation with explicit paired block draws."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ROSTER = {"w058": (4, 3862224), "w060": (5, 3231085)}
PAIR = "guard minus bicubic"
RATES = [
    "AUROC",
    "AP",
    "FPR80",
    "signed",
    "absolute",
    "label_aligned",
    "signed_positive",
    "signed_negative",
]


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def rank(h):
    neg, pos = np.moveaxis(h, -2, 0)
    n, p = neg.sum(-1), pos.sum(-1)
    neg_less = neg.cumsum(-1) - neg
    wins = (pos * (2 * neg_less + neg)).sum(-1)
    tp = p[..., None] - pos.cumsum(-1) + pos
    fp = n[..., None] - neg_less
    ap = (pos * tp / np.maximum(1, tp + fp)).sum(-1) / p
    ix = (5 * tp >= 4 * p[..., None]).sum(-1) - 1
    fpr = np.take_along_axis(fp, ix[..., None], axis=-1)[..., 0] / n
    return np.stack([wins / (2 * n * p), ap, fpr], axis=-1)


def calculate(y, x, a, b, k, size, seed):
    # x is linear crop index. One multiplicity per occupied cell. Avoid any
    # compaction of invalid draws before matching the two winding streams.
    group = x // k // size * ((k + size - 1) // size) + (x % k) // size
    occupied = np.bincount(group) > 0
    ids = (np.cumsum(occupied, dtype=np.int32) - 1)[group]
    n = int(occupied.sum())
    pos = np.bincount(ids[y], minlength=n)
    neg = np.bincount(ids[~y], minlength=n)
    require(pos.sum() > 0 and neg.sum() > 0, "Empty or single-class winding")

    def hist(s):
        byte = (255 * s).astype(np.uint8)
        indices = 512 * ids + 256 * y.astype(np.int32) + byte
        return np.bincount(indices, minlength=512 * n).reshape(n, 2, 256)

    left, right = hist(a), hist(b)
    d = a.astype(float) - b
    sums = np.stack(
        [
            pos,
            neg,
            *[np.bincount(ids, weights=v, minlength=n) for v in (d, d * y, np.abs(d))],
        ],
        axis=1,
    )

    def ratios(c):
        p, m, u, r, v = np.moveaxis(c, -1, 0)
        return np.stack(
            [u / (p + m), v / (p + m), (2 * r - u) / (p + m), r / p, (u - r) / m],
            axis=-1,
        )

    point = np.r_[rank(left.sum(0)) - rank(right.sum(0)), ratios(sums.sum(0))]
    picks = np.random.default_rng(seed).integers(n, size=(2000, n))
    valid = (pos[picks].sum(1) > 0) & (neg[picks].sum(1) > 0)
    draws = np.full((2000, 8), np.nan)
    good = np.flatnonzero(valid)
    for start in range(0, len(good), 32):
        ix = good[start : start + 32]
        index = picks[ix]
        draws[ix, :3] = rank(left[index].sum(1)) - rank(right[index].sum(1))
        draws[ix, 3:] = ratios(sums[index].sum(1))
    changed = [
        int(np.count_nonzero(np.bincount(ids[v])))
        for v in (a != b, (255 * a).astype(np.uint8) != (255 * b).astype(np.uint8))
    ]
    sufficient = (
        n >= 10
        and all(np.count_nonzero(t) >= 5 for t in (pos, neg))
        and valid.sum() >= 1900
    )
    sufficient &= all(
        t.sum() ** 2 >= minimum * (t @ t)
        for t, minimum in ((pos + neg, 5), (pos, 3), (neg, 3))
    )
    policy = [bool(sufficient and v >= 5) for v in changed]
    return point, draws, valid, policy


def winding(name, case):
    seed, expected = ROSTER[name]
    x, y, w, h = case["box"]

    def label(key, t):
        file = ROOT / Path(case["mesh"]).parent / "labels" / (key + ".png")
        with Image.open(file) as im:
            return np.asarray(im.crop((x, y, x + w, y + h)).convert("L")) > t

    use = label("mask", 0)
    require(use.sum() == expected, "Wrong reviewed count")
    truth = label("inklabels", 127)[use]
    with np.load(ROOT / "geom" / name / "seeds.npz", allow_pickle=False) as f:
        focus = f["affected"][use]
    loc = np.flatnonzero(use).astype(np.int32)

    def score(arm):
        arr = np.load(
            ROOT / "maps" / f"{name}-{arm}.npy", mmap_mode="r", allow_pickle=False
        )
        require(
            arr.dtype == np.float32 and arr.shape == (4, h, w),
            "Score geometry or dtype changed",
        )
        value = arr[0][use]
        for i in range(1, 4):
            value += arr[i][use]
        value *= 0.25
        require(
            np.all(np.isfinite(value)) and value.min() >= 0 and value.max() <= 1,
            "Invalid scores",
        )
        return value

    a = score("guard")
    b = score("bicubic")
    require(focus.dtype == bool, "Nonbinary seed array")
    return {
        key: {
            "n": len(truth[t]),
            "positive": int(truth[t].sum()),
            "grids": {
                str(sz): calculate(truth[t], loc[t], a[t], b[t], w, sz, seed)
                for sz in (256, 512)
            },
        }
        for key, t in (("all", slice(None)), ("affected", focus))
    }


def combine(bundle):
    require(
        tuple(bundle) == tuple(ROSTER),
        "Both PHerc1447 windings in frozen order are mandatory",
    )
    out = {}
    for key in ("all", "affected"):
        a, b = [bundle[p][key] for p in ROSTER]
        row = out[key] = {
            "reviewed": a["n"] + b["n"],
            "positive": a["positive"] + b["positive"],
            "panel_counts": [a["n"], b["n"]],
            "grids": {},
        }
        for size in ("256", "512"):
            x, draw1, valid1, policy1 = a["grids"][size]
            y, draw2, valid2, policy2 = b["grids"][size]
            valid = valid1 & valid2
            both = (draw1[valid] + draw2[valid]) / 2
            enough = len(both) >= 1900
            ci = np.percentile(both, [2.5, 97.5], axis=0) if enough else None
            use_raw = enough and policy1[0] and policy2[0]
            use_byte = enough and policy1[1] and policy2[1]
            row["panel_effects"] = [x.tolist(), y.tolist()]
            row["equal_weight"] = (0.5 * x + 0.5 * y).tolist()
            row["grids"][size] = {
                "valid_draws": int(valid.sum()),
                "per_panel_valid": [int(valid1.sum()), int(valid2.sum())],
                "ci95": ci[:, :3].tolist() if use_byte else None,
                "raw_ci95": ci[:, 3:].tolist() if use_raw else None,
            }
    return out


def compare(out, summary):
    errors = []

    def same(a, b):
        if a is None or b is None:
            require(a is b, "Unexpected missing or shortened interval")
            return
        require(np.shape(a) == np.shape(b), "Wrong summary shape")
        errors.extend(np.abs(np.asarray(a) - np.asarray(b)).ravel().tolist())

    require(
        summary["panels"] == list(ROSTER) and summary["draws"] == 2000,
        "Frozen roster or draw count changed",
    )
    require(
        summary["metric_order"] + summary["raw_order"] == RATES, "Metric order changed"
    )
    for key, row in out.items():
        result = summary["populations"][key]
        pair = result["comparisons"][PAIR]
        same(row["reviewed"], result["reviewed"])
        same(row["positive"], result["positive"])
        same(row["equal_weight"], pair["delta"] + [pair["raw"][k] for k in RATES[3:]])
        for size, grid in row["grids"].items():
            calculated = result["grids"][size]
            same(grid["valid_draws"], calculated["valid_draws"])
            for field in ("ci95", "raw_ci95"):
                same(grid[field], calculated["comparisons"][PAIR][field])
    return {
        "checked_scalars": len(errors),
        "max_abs_error": float(max(errors)),
        "pass": bool(np.isfinite(errors).all() and max(errors) < 2e-11),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "reports/primary.json")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("primary_check.json")
    )
    parser.add_argument("--wait", type=int, default=0)
    args = parser.parse_args()
    cfg = json.loads((ROOT / "cases.json").read_text(encoding="utf-8-sig"))
    summaries = combine({name: winding(name, cfg[name]) for name in ROSTER})
    for name, row in summaries.items():
        print(name, row, flush=True)
    end = time.monotonic() + args.wait
    while not args.summary.exists() and time.monotonic() < end:
        time.sleep(3)
    verification = compare(summaries, json.loads(args.summary.read_bytes()))
    print(verification)
    result = {
        "ordered_panels": list(ROSTER),
        "seeds": [4, 5],
        "contrast": PAIR,
        "metrics": RATES,
        "populations": summaries,
        "verification": verification,
    }
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    require(verification["pass"], "Numerical mismatch")
