"""Offline parity only. Select fixed rays from geometry, no predictions or labels."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "packet"), str(ROOT / "source")]
from raw import Raw
from rayguard.sample import sample, quantize
from sample_u8 import sample_u8

ARMS = ("bicubic", "guard", "linear", "gauss10", "rollback")
CASES = ("w058", "w060", "ag896", "ag405", "w00", "0009B", "0500P2")


def get(folder, name):
    return np.load(folder / (name + ".npy"), allow_pickle=False, mmap_mode="r")


def choose(case):
    folder = ROOT / "geom" / case
    info = json.loads((folder / "geometry.json").read_text())
    index = CASES.index(case)
    valid = get(folder, "bicubic_valid") & get(folder, "linear_valid")
    rng = np.random.default_rng(860050 + index)
    primary = rng.choice(np.flatnonzero(valid), size=512, replace=False)
    with np.load(folder / "seeds.npz", allow_pickle=False) as f:
        affected = f["affected"]
    assert affected.sum() == info["seeds"]["affected"]
    affected_primary = int(affected.ravel()[primary].sum())
    affected &= valid
    affected.ravel()[primary] = False
    ids = np.flatnonzero(affected)
    more = np.random.default_rng(860150 + index).choice(
        ids, size=min(128, len(ids)), replace=False
    )
    selected = np.concatenate((primary, more))
    assert len(np.unique(selected)) == len(selected)
    meta = dict(
        primary=512,
        primary_affected=affected_primary,
        additional_affected=len(more),
        selected_sha256=hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest(),
    )
    return selected, valid.shape, meta


def read_fields(case, ids):
    folder = ROOT / "geom" / case

    def load(name):
        return get(folder, name).reshape(-1, 3)[ids].copy()

    b, l = load("bicubic_p"), load("linear_p")
    p = np.stack([l if name == "linear" else b for name in ARMS], axis=1)
    d = np.stack([load(name + "_d") for name in ARMS], axis=1)
    assert p.dtype == d.dtype == np.float32 and np.isfinite(p + d).all()
    return p, d


def local(raw, first, stop, planned):
    """Assemble the small exact bounding box from observed raw chunks."""
    a, b = np.array(first), np.array(stop)
    assert np.all(b > a) and np.prod(b - a) < 32_000_000
    box = np.empty(tuple(b - a), np.uint8)
    for key in product(*(range(i // 128, (j - 1) // 128 + 1) for i, j in zip(a, b))):
        if key not in planned:
            raise ValueError("A required cube is not listed in the prefetch plan")
        chunk = raw.cube(key)
        corner = np.array(key) * 128
        lo = np.maximum(a, corner)
        hi = np.minimum(b, corner + 128)
        box[tuple(map(slice, lo - a, hi - a))] = chunk[
            tuple(map(slice, lo - corner, hi - corner))
        ]
    return box


def expected(case, cfg, ids):
    cache = ROOT / "ct"
    assert (cache / (case + "_ready")).is_file()
    assert (cache / cfg["volume"].split("/")[0]).is_dir()
    raw = Raw(cfg, cache)
    planned = set(map(tuple, json.loads((cache / (case + "_keys.json")).read_text())))
    assert not planned.difference(raw.available)
    p, d = read_fields(case, ids)
    flip = case in ("w058", "w060")
    assert bool(cfg["flip"]) == flip
    t = np.arange(28, dtype=np.float32) - np.float32(13.5)
    if flip:
        t *= -1
    # The two extrema of a ray bound every intermediate weighted footprint.
    ends = np.stack((p + t[0] * d, p + t[-1] * d), axis=0)[..., ::-1]
    lo = np.floor(ends.min(axis=(0, 2))).astype(int).clip(0, np.array(raw.shape) - 1)
    hi = (np.ceil(ends.max(axis=(0, 2))).astype(int) + 1).clip(1, raw.shape)
    groups = {}
    for i, (first, stop) in enumerate(zip(lo, hi)):
        key = tuple(np.r_[first // 128, (stop - 1) // 128])
        groups.setdefault(key, []).append(i)
    out = np.empty((28, len(ids), len(ARMS)), np.uint8)
    inside = np.empty(out.shape, bool)
    byte_errors = np.zeros_like(inside)
    support_errors = np.zeros_like(inside)
    for key in sorted(groups):
        which = groups[key]
        first = lo[which].min(0)
        stop = hi[which].max(0)
        ct = local(raw, first, stop, planned)
        valid = np.ones((len(which), len(ARMS)), bool)
        floating, ok = sample(ct, first, p[which], d[which], t, valid)
        reference = quantize(floating, np.uint8)
        proposed, support = sample_u8(ct, first, p[which], d[which], t, valid)
        byte_errors[:, which] = proposed != reference
        support_errors[:, which] = support != ok
        out[:, which] = reference
        inside[:, which] = ok
    raw.cube.cache_clear()
    return out, inside, byte_errors, support_errors


def saved(case, name, ids, shape):
    stem = case + "-" + name
    path = ROOT / "stacks" / (stem + ".npy")
    flags = ROOT / "support" / (stem + ".npy")
    if not (path.is_file() and flags.is_file()):
        return None
    stack = get(ROOT / "stacks", stem)
    support = get(ROOT / "support", stem)
    assert stack.shape == (28, *shape) and support.shape == shape
    assert stack.dtype == support.dtype == np.uint8
    return stack.reshape(28, -1)[:, ids].copy(), support.ravel()[ids].copy()


def emit(case, info):
    path = HERE / (case + "_conformance.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def check_case(case, ready_wait, stack_wait):
    start = time.monotonic()
    while not (
        (ROOT / "geom" / case / "geometry.json").is_file()
        and (ROOT / "ct" / (case + "_ready")).is_file()
    ):
        if time.monotonic() - start > ready_wait:
            raise TimeoutError("Input not ready for " + case)
        time.sleep(4)
    cfg = json.loads((ROOT / "cases.json").read_text(encoding="utf-8-sig"))[case]
    ids, shape, report = choose(case)
    assert list(shape[::-1]) == cfg["box"][2:]
    report.update(
        case=case, flip=cfg["flip"], total_bytes=28 * len(ids) * len(ARMS), methods={}
    )
    reference, ok, byte_err, support_err = expected(case, cfg, ids)
    for j, name in enumerate(ARMS):
        report["methods"][name] = {
            "checked_bytes": int(reference[..., j].size),
            "differing_bytes": int(byte_err[..., j].sum()),
            "differing_support": int(support_err[..., j].sum()),
            "affected_extra_bytes": int(reference[:, 512:, j].size),
            "supported_depth_values": int(ok[..., j].sum()),
            "stored": None,
        }
    print(
        case,
        "direct samples",
        report["total_bytes"],
        "byte errors",
        byte_err.sum(),
        "support errors",
        support_err.sum(),
        flush=True,
    )
    emit(case, report)
    if byte_err.any() or support_err.any():
        raise AssertionError("Sampler differed from reference")
    deadline = time.monotonic() + stack_wait
    remaining = list(ARMS)
    while remaining:
        for name in remaining.copy():
            got = saved(case, name, ids, shape)
            if got is None:
                continue
            stack, flags = got
            j = ARMS.index(name)
            mask = ok[..., j]
            bits = mask.all(0).astype(np.uint8) + 2 * mask[6:23].all(0).astype(np.uint8)
            errors = dict(
                checked_bytes=int(stack.size),
                checked_flags=len(flags),
                differing_bytes=int(np.count_nonzero(stack != reference[..., j])),
                differing_support_flags=int(np.count_nonzero(bits != flags)),
            )
            report["methods"][name]["stored"] = errors
            remaining.remove(name)
            emit(case, report)
            print(case, name, errors, flush=True)
            if errors["differing_bytes"] or errors["differing_support_flags"]:
                raise AssertionError("Saved data differed from reference")
        if not remaining or time.monotonic() >= deadline:
            break
        time.sleep(5)
    if remaining:
        raise RuntimeError((case, "missing sampled stacks", remaining))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="+", choices=CASES)
    parser.add_argument("--ready-wait", type=float, default=0)
    parser.add_argument("--stack-wait", type=float, default=0)
    args = parser.parse_args()
    for key in args.cases:
        check_case(key, args.ready_wait, args.stack_wait)
