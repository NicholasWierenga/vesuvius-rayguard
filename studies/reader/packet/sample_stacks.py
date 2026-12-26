"""Render registered panels using the actual v1 ray fields and native CT."""

from pathlib import Path
import json, time, sys, os
import numpy as np
from raw import Raw, arguments, EDGE
from itertools import product
from sample_u8 import sample_u8

ARMS = ("bicubic", "guard", "linear", "gauss10", "rollback")


def open_grid(folder, name):
    return np.load(folder / (name + ".npy"), mmap_mode="r", allow_pickle=False)


def local_vol(raw, keys, p, v):
    xyz = p[v][:, ::-1]
    lo = np.maximum(np.floor(xyz.min(0) - 14).astype(int), 0)
    end = np.minimum(np.ceil(xyz.max(0) + 14).astype(int) + 1, raw.shape)
    if np.any(end <= lo):
        return None
    if np.prod(end - lo) > 24_000_000:
        raise OverflowError("Split requested")
    ct = np.zeros(tuple(end - lo), np.uint8)
    for key in product(
        *(range(a // EDGE, (b - 1) // EDGE + 1) for a, b in zip(lo, end))
    ):
        if key not in keys:
            continue
        cube = raw.cube(key)
        base = np.array(key) * EDGE
        a = np.maximum(lo, base)
        b = np.minimum(end, base + EDGE)
        ct[tuple(map(slice, a - lo, b - lo))] = cube[
            tuple(map(slice, a - base, b - base))
        ]
    return ct, lo


def render(folder, method, raw, keys, flip, stacks, support):
    case = folder.name
    stem = f"{case}-{method}.npy"
    dest = stacks / stem
    if dest.exists() and (support / stem).exists():
        print("cached", stem, flush=True)
        return
    t = time.time()
    kind = "linear" if method == "linear" else "bicubic"
    p = open_grid(folder, kind + "_p")
    v = open_grid(folder, kind + "_valid")
    d = open_grid(folder, method + "_d")
    depths = np.arange(28, dtype=np.float32) - 13.5
    if flip:
        depths *= -1
    h, w = v.shape
    tmp = dest.with_suffix(".tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", shape=(28, h, w), dtype=np.uint8)
    flags = np.zeros((h, w), np.uint8)
    summary = {
        "n": int(v.size),
        "valid": int(v.sum()),
        "inside28": 0,
        "inside17": 0,
        "partial_nonzero": 0,
    }

    def visit(y, x, dy, dx):
        s = np.s_[y : y + dy, x : x + dx]
        valid = v[s]
        if not valid.any():
            return
        try:
            local = local_vol(raw, keys, p[s], valid)
        except OverflowError:
            if dy >= dx:
                visit(y, x, dy // 2, dx)
                visit(y + dy // 2, x, dy - dy // 2, dx)
            else:
                visit(y, x, dy, dx // 2)
                visit(y, x + dx // 2, dy, dx - dx // 2)
            return
        if local is None:
            return
        ct, lo = local
        a, ok = sample_u8(ct, lo, p[s], d[s], depths, valid)
        out[(slice(None),) + s] = a
        flags[s] = ok.all(0).astype(np.uint8) + 2 * ok[6:23].all(0).astype(np.uint8)
        summary["inside28"] += int(ok.sum())
        summary["inside17"] += int(ok[6:23].sum())
        summary["partial_nonzero"] += int(np.count_nonzero((~ok) & (a != 0)))

    for y in range(0, h, 128):
        for x in range(0, w, 128):
            visit(y, x, min(128, h - y), min(128, w - x))
    out.flush()
    del out
    np.save(support / stem, flags)
    (support / Path(stem).with_suffix(".json")).write_text(
        json.dumps(summary, indent=2)
    )
    tmp.replace(dest)
    print(stem, round(time.time() - t, 2), summary, flush=True)


def main(args):
    cases = json.loads(args.config.read_text(encoding="utf-8-sig"))
    args.stacks.mkdir(exist_ok=True, parents=True)
    args.support.mkdir(exist_ok=True, parents=True)
    for case in args.cases:
        cfg = cases[case]
        folder = args.geom / case
        for name in args.arms:
            marker = {
                "bicubic": "coords_ready",
                "linear": "coords_ready",
                "guard": "guard_ready",
            }.get(name, "geometry.json")
            ready = [args.cache / (case + "_ready"), folder / marker]
            start = time.monotonic()
            while not all(f.exists() for f in ready):
                if time.monotonic() - start > args.wait:
                    raise FileNotFoundError(ready)
                time.sleep(2)
            if name == args.arms[0]:
                raw = Raw(cfg, args.cache, args.old, args.rays)
                keys = set(
                    map(
                        tuple,
                        json.loads((args.cache / (case + "_keys.json")).read_text()),
                    )
                )
                if keys - set(raw.available):
                    raise ValueError("Incomplete CT cache")
            render(folder, name, raw, keys, cfg["flip"], args.stacks, args.support)
        raw.cube.cache_clear()


if __name__ == "__main__":
    parser = arguments()
    parser.add_argument("--stacks", type=Path, default=Path("stacks"))
    parser.add_argument("--support", type=Path, default=Path("support"))
    parser.add_argument("--geom", type=Path, default=Path("geom"))
    parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    parser.add_argument("--wait", type=float, default=0)
    main(parser.parse_args())
