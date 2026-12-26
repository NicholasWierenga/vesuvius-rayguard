"""Assembled RayGuard geometry on full registered reader crops, no CT or labels."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
from rayguard.grid import Grid, dot, unit
from rayguard.guard import check, correct
from scipy.ndimage import gaussian_filter, maximum_filter

DEPTH = 13.5
STEP = 640
CORNERS = ((0, 0), (0, 1), (1, 1), (1, 0))
POPCOUNT = np.array([x.bit_count() for x in range(256)], np.uint8)


def tiles(h, w, step=STEP):
    for y in range(0, h - 1, step):
        for x in range(0, w - 1, step):
            yield y, x, min(step + 1, h - y), min(step + 1, w - x)


def array(folder, key, shape, dtype=np.float32):
    return np.lib.format.open_memmap(
        folder / (key + ".npy"), mode="w+", dtype=dtype, shape=shape
    )


def read(folder, key):
    return np.load(folder / (key + ".npy"), mmap_mode="r", allow_pickle=False)


def coordinates(cfg, base, folder):
    if (folder / "coords_ready").is_file():
        return
    x0, y0, w, h = cfg["box"]
    grid = Grid.read(base / cfg["mesh"])
    t = time.perf_counter()
    for arm in ("bicubic", "linear"):
        points = array(folder, arm + "_p", (h, w, 3))
        direction = array(folder, arm + "_d", (h, w, 3))
        mask = array(folder, arm + "_valid", (h, w), bool)
        for y, x, r, c in tiles(h, w):
            cut = np.s_[y : y + r, x : x + c]
            p, d, v = grid.rays((x0 + x, y0 + y, c, r), arm)
            for dest, src in ((points, p), (direction, d), (mask, v)):
                previous = dest[cut]
                if y and not np.array_equal(previous[0], src[0]):
                    raise RuntimeError("Geometry mismatch across a horizontal stitch")
                if x and not np.array_equal(previous[:, 0], src[:, 0]):
                    raise RuntimeError("Geometry mismatch across a vertical stitch")
                previous[...] = src
        points.flush()
        direction.flush()
        mask.flush()
        del previous, dest, points, direction, mask
        print(
            folder.name,
            arm,
            "coordinates",
            round(time.perf_counter() - t, 2),
            flush=True,
        )
    (folder / "coords_ready").touch()


def guard_tiles(folder):
    p, n, v = [read(folder, "bicubic_" + k) for k in ("p", "d", "valid")]
    h, w = v.shape
    out = array(folder, "guard_d", n.shape)
    schedule = list(tiles(h, w))
    t = time.perf_counter()
    for i, (y, x, r, c) in enumerate(schedule, 1):
        area = np.s_[y : y + r, x : x + c]
        field, _ = correct(p[area], n[area], v[area], DEPTH, lock_border=True)
        ref = n[area]
        if not (
            np.array_equal(field[[0, -1]], ref[[0, -1]])
            and np.array_equal(field[:, [0, -1]], ref[:, [0, -1]])
        ):
            raise RuntimeError("Unlocked RayGuard tile edge")
        out[area] = field
        if i % 4 == 0 or i == len(schedule):
            print(
                folder.name,
                "guard",
                i,
                len(schedule),
                round(time.perf_counter() - t, 2),
                flush=True,
            )
    out.flush()
    (folder / "guard_ready").touch()


def gaussian_direction(n, v, out, rows=96):
    """Full-crop reflected sigma=10 kernel, with 40-pixel halos on internal cuts."""
    for first in range(0, len(v), rows):
        end = min(len(v), first + rows)
        lo, hi = max(0, first - 40), min(len(v), end + 40)
        b = gaussian_filter(n[lo:hi], (10, 10, 0), mode="reflect", truncate=4)
        b = unit(b[first - lo : end - lo])
        a = n[first:end]
        aligned = dot(a, b)
        side = b - a * aligned[..., None]
        along = np.maximum(aligned, np.sqrt(dot(side, side)) / np.tan(np.deg2rad(9.95)))
        d = unit(side + a * np.maximum(along, 1e-7)[..., None]).astype("f")
        # A direction is defined only on a valid bicubic ray.
        d[~v[first:end]] = 0
        out[first:end] = d


def bit_count(flags):
    return int(POPCOUNT[flags].sum(dtype=np.int64))


def recheck(p, d, v, rows, cols, original):
    """Recheck exactly the cells capable of changing after a simultaneous reset.

    Each reset belongs to a newly failed triangle. A cell containing a reset
    vertex must have an anchor within one pixel of a failed cell anchor. Pairs
    of adjacent columns pack 2x2 cells for the unaltered checker. Only even
    column results correspond to requested cells. A full check follows the
    final wave, independently of this acceleration.
    """
    h, w = v.shape
    if len(rows) > 200000:
        flags = check(p, d, v, DEPTH)[0] & ~original
        y, x = np.nonzero(flags)
        return y, x, flags[y, x]
    linear = rows * w + cols
    cells = np.unique(
        (
            linear[:, None] + np.array([-w - 1, -w, -w + 1, -1, 0, 1, w - 1, w, w + 1])
        ).ravel()
    )
    # A possible x=-1 wraps to last-column padding and is removed here.
    y, x = np.divmod(cells, w)
    inside = (y >= 0) & (y < h - 1) & (x < w - 1)
    y, x = y[inside], x[inside]
    latest = np.empty(len(y), np.uint8)
    for first in range(0, len(y), 65536):
        section = slice(first, first + 65536)
        yy = y[section][None, :, None] + np.arange(2)[:, None, None]
        xx = x[section][None, :, None] + np.arange(2)[None, None, :]
        points = p[yy, xx].reshape(2, -1, 3)
        axes = d[yy, xx].reshape(2, -1, 3)
        valid = v[yy, xx].reshape(2, -1)
        latest[section] = check(points, axes, valid, DEPTH)[0][0, ::2]
    latest &= ~original[y, x]
    use = latest != 0
    return y[use], x[use], latest[use]


def rollback(p, n, v, d, original, gaussian_flags):
    """Simultaneous reset rule from RayGuard evidence/ablate.reject."""
    flags = gaussian_flags & ~original
    y, x = np.nonzero(flags)
    bits = flags[y, x]
    counts = []
    while len(y):
        counts.append({"cells": len(y), "triangles": bit_count(bits)})
        for m in range(4):
            selected = (bits & (1 << m)) != 0
            if selected.any():
                i, j = y[selected], x[selected]
                for k in (m, (m + 1) % 4, m - 1):
                    dy, dx = CORNERS[k]
                    d[i + dy, j + dx] = n[i + dy, j + dx]
        y, x, bits = recheck(p, d, v, y, x, original)
    return counts


def seed_masks(flags, limits, flip):
    has_triangle = (limits[:, :, 0] >= 0) & (limits[:, :, 1] >= 0)
    affected = has_triangle & ((limits[:, :, 0] <= DEPTH) | (limits[:, :, 1] <= DEPTH))
    neg, pos = (8.5, 7.5) if flip else (7.5, 8.5)
    inner = has_triangle & ((limits[:, :, 0] <= neg) | (limits[:, :, 1] <= pos))
    halo24 = maximum_filter(flags != 0, size=49, mode="constant", cval=0)
    if np.any(inner & ~affected) or np.any(affected & ~halo24):
        raise RuntimeError("Incorrect incidence nesting")
    return {"affected": affected, "inner": inner, "halo24": halo24}


def direction_summary(n, v, d, valid, rows=64):
    lower, upper = 1e20, 0.0
    angle_sum, angle_max = 0.0, 0.0
    above, changed, unsupported = 0, 0, 0
    norm_count = 0
    for start in range(0, len(v), rows):
        cut = slice(start, start + rows)
        a = n[cut]
        b = d[cut]
        mask = valid[cut]
        if not np.isfinite(b).all():
            raise ValueError("Nonfinite geometry")
        unsupported += int(np.count_nonzero((~mask) & np.any(b != 0, axis=-1)))
        if mask.any():
            length = np.linalg.norm(b[mask].astype(float), axis=-1)
            lower = min(lower, float(length.min()))
            upper = max(upper, float(length.max()))
            norm_count += int(np.sum(np.abs(length - 1) > 1e-5))
        common = mask & v[cut]
        changed += int(np.count_nonzero(common & np.any(a != b, axis=-1)))
        if common.any():
            diff = np.linalg.norm(a[common].astype(float) - b[common], axis=-1)
            angles = np.degrees(2 * np.arcsin(np.minimum(1, diff * 0.5)))
            angle_sum += float(angles.sum())
            angle_max = max(angle_max, float(angles.max()))
            above += int(np.count_nonzero(angles > 10))
    overlap = int(np.sum(v & valid))
    return {
        "valid_pixels": int(valid.sum()),
        "common_valid": overlap,
        "validity_disagreement": int(np.sum(v != valid)),
        "nonzero_directions_on_invalid": unsupported,
        "norm_min": lower,
        "norm_max": upper,
        "norm_error_gt_1e-5": norm_count,
        "changed_rays": changed,
        "max_tilt_degrees": angle_max,
        "mean_tilt_degrees": angle_sum / overlap if overlap else None,
        "tilt_above_10": above,
    }


def stats(flags, limits, v, original):
    new = flags & ~original
    return {
        "failed_cells": int(np.count_nonzero(flags)),
        "failed_triangle_bits": bit_count(flags),
        "new_cells": int(np.count_nonzero((flags != 0) & (original == 0))),
        "new_triangle_sites": int(np.count_nonzero(new)),
        "new_triangle_bits": bit_count(new),
        "recovered_triangle_bits": bit_count(original & ~flags),
        "valid_orphans": int((v & (limits[:, :, 0] < 0)).sum()),
        "incident_failed_pixels": int(
            (
                (limits[:, :, 0] >= 0)
                & ((limits[:, :, 0] <= DEPTH) | (limits[:, :, 1] <= DEPTH))
            ).sum()
        ),
    }


def finish(cfg, folder):
    if not (folder / "coords_ready").exists() or not (folder / "guard_ready").exists():
        raise RuntimeError("Unfinished coordinates or guard")
    t = time.perf_counter()
    p, n, v = [read(folder, "bicubic_" + k) for k in ("p", "d", "valid")]
    h, w = v.shape
    if cfg["box"][2:] != [w, h]:
        raise ValueError("Cached dimensions do not match")
    arms = {}
    metadata = {
        "roi_xywh": cfg["box"],
        "flip": cfg["flip"],
        "step": STEP,
        "tiles": len(list(tiles(h, w))),
        "depth": DEPTH,
        "pixels": h * w,
        "arms": arms,
    }
    original, limits = check(p, n, v, DEPTH, intervals=True)
    masks = seed_masks(original, limits, cfg["flip"])
    np.savez(folder / "seeds.npz", **masks)
    metadata["seeds"] = {key: int(z.sum()) for key, z in masks.items()}
    arms["bicubic"] = stats(original, limits, v, original)
    del masks, limits
    arms["bicubic"].update(direction_summary(n, v, n, v))
    gaussian_flags = None
    for arm in ("guard", "linear", "gauss10", "rollback"):
        base = "linear" if arm == "linear" else "bicubic"
        q, valid = (
            (read(folder, "linear_p"), read(folder, "linear_valid"))
            if base == "linear"
            else (p, v)
        )
        if arm == "gauss10":
            out = array(folder, arm + "_d", n.shape)
            gaussian_direction(n, v, out)
            out.flush()
            del out
        if arm == "rollback":
            out = array(folder, arm + "_d", n.shape)
            gauss = read(folder, "gauss10_d")
            out[:] = gauss
            metadata["rollback_rounds"] = rollback(
                p, n, v, out, original, gaussian_flags
            )
            out.flush()
            del out, gauss
        d = read(folder, arm + "_d")
        # Global check of the joined crop, including interfaces and partial tiles.
        flags, limits = check(q, d, valid, DEPTH, intervals=True)
        if arm == "gauss10":
            gaussian_flags = flags
        row = arms[arm] = stats(flags, limits, valid, original)
        del limits, flags
        row.update(direction_summary(n, v, d, valid))
        print(
            folder.name,
            arm,
            row["failed_cells"],
            row["new_triangle_bits"],
            row["max_tilt_degrees"],
            round(time.perf_counter() - t, 2),
            flush=True,
        )
        if arm in ("guard", "rollback") and row["new_triangle_bits"]:
            raise RuntimeError(f"{arm} introduced triangle failures after joining")
        del q, d, valid
    temp = folder / "geometry.tmp"
    temp.write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    temp.replace(folder / "geometry.json")
    print(folder.name, "complete", flush=True)


def drive(config, out, cases, stage):
    source = json.loads(config.read_text(encoding="utf-8-sig"))
    for name in cases:
        cfg = source[name]
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "geometry.json").is_file():
            continue
        if stage in ("all", "initial", "coordinates"):
            coordinates(cfg, config.parent, folder)
            gc.collect()
        if stage in ("all", "initial") and not (folder / "guard_ready").is_file():
            guard_tiles(folder)
            gc.collect()
        if stage in ("all", "finish"):
            finish(cfg, folder)
            gc.collect()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument(
        "--case",
        dest="cases",
        nargs="+",
        help="One or more manifest keys, defaults to the full manifest in order",
    )
    cli.add_argument(
        "--stage", choices=["all", "initial", "coordinates", "finish"], default="all"
    )
    a = cli.parse_args()
    drive(
        a.config,
        a.out,
        a.cases or list(json.loads(a.config.read_text(encoding="utf-8-sig"))),
        a.stage,
    )


if __name__ == "__main__":
    main()
