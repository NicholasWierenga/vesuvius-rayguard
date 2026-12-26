"""Count native and reviewed pixels whose CT interpolants touch verified sparse fills.

No volume, stack, prediction or external backend is opened. Array access is by row
stripes. The only output is an aggregate JSON per case. Requires NumPy and the
study's eligibility/helper.py for the fixed evaluation frame.
"""

import argparse
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import re
import sys

for name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[name] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CASES = ("0009B", "0500P2")
ARMS = ("bicubic", "linear", "guard", "gauss10", "rollback")
DEPTHS = np.arange(28, dtype=np.float32) - np.float32(13.5)
EDGE = 128
ROWS = 32


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


class Fills:
    """Occupancy in XYZ chunk order. CT metadata and marker names are ZYX."""

    def __init__(self, shape_zyx, absent_zyx):
        self.size = np.array(shape_zyx[::-1], dtype=np.int32)
        self.table = np.zeros((self.size + EDGE - 1) // EDGE, dtype=bool)
        for z, y, x in absent_zyx:
            if min(z, y, x) < 0 or np.any(np.array([x, y, z]) >= self.table.shape):
                raise ValueError("Out-of-range sparse CT key")
            self.table[x, y, z] = True

    def intersects(self, lo, hi):
        # Inclusive XYZ integer voxel bounds. At most two adjacent chunks per axis.
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, self.size - 1)
        in_bounds = (lo <= hi).all(axis=1)
        a, b = lo // EDGE, hi // EDGE
        # Any entirely exterior query is harmless, even on a truncated last chunk.
        a[~in_bounds] = 0
        b[~in_bounds] = 0
        hit = self.table[a[:, 0], a[:, 1], a[:, 2]]
        mixed = ((a != b).any(axis=1)) & ~hit
        if mixed.any():
            aa, bb = a[mixed], b[mixed]
            alternatives = np.zeros(len(aa), bool)
            for ix, iy, iz in product((0, 1), repeat=3):
                if ix | iy | iz:
                    alternatives |= self.table[
                        (aa, bb)[ix][:, 0], (aa, bb)[iy][:, 1], (aa, bb)[iz][:, 2]
                    ]
            hit[mixed] = alternatives
        return hit & in_bounds

    def candidates(self, p):
        # Directions are checked componentwise below. For |d| <= 1.001 and
        # |t| <= 13.5, all floor/ceil support lies within 16 voxels of p.
        # Using just 14 would miss e.g. x=113.75 + 13.5 near voxel 128.
        if not np.isfinite(p).all() or np.abs(p).max(initial=0) >= 2**20:
            raise ValueError("Unexpected finite-coordinate range")
        center = np.floor(p).astype(np.int32)
        return self.intersects(center - 16, center + 16)

    def at(self, xyz):
        # Strictly positive trilinear support is the Cartesian product of
        # floor and ceil. At integer axes they coincide; floor+1 has zero weight.
        return self.intersects(
            np.floor(xyz).astype(np.int32), np.ceil(xyz).astype(np.int32)
        )


def touched(p, d, valid, fills, *, flip=False):
    """Two native bitmaps for the 28 sampled depths and the 17 Reader layers."""
    if (
        p.dtype != np.float32
        or d.dtype != np.float32
        or valid.dtype != bool
        or p.shape != d.shape
        or p.shape != valid.shape + (3,)
    ):
        raise ValueError("Expected float32 XYZ points and rays, and Boolean validity")
    flat = np.flatnonzero(valid)
    xyz = p.reshape(-1, 3)[flat]
    ray = d.reshape(-1, 3)[flat]
    if not np.isfinite(ray).all() or np.abs(ray).max(initial=0) > 1.001:
        raise ValueError("Invalid unit ray; cannot use the bounded prefilter")
    keep = fills.candidates(xyz)
    idx = flat[keep]
    xyz, ray = xyz[keep], ray[keep]
    flags = np.zeros((2, valid.size), bool)
    if len(idx):
        hits = np.zeros((2, len(idx)), bool)
        for i, t in enumerate(-DEPTHS if flip else DEPTHS):
            # Same float32 arithmetic as the source sampler, before local crop subtraction.
            q = np.add(xyz, np.multiply(ray, t, dtype=np.float32), dtype=np.float32)
            seen = fills.at(q)
            hits[0] |= seen
            if 6 <= i < 23:
                hits[1] |= seen
        flags[:, idx] = hits
    return flags.reshape((2,) + valid.shape)


def read_fills(case, cfg):
    ct = ROOT / "ct"
    if not (ct / (case + "_ready")).is_file():
        raise FileNotFoundError(f"Wait for {case}_ready in {ct}")
    group = "PHerc" + case
    meta = load_json(ct / (group + ".json"))
    if (
        meta["chunks"] != [EDGE] * 3
        or meta["fill_value"] != 0
        or meta["dtype"] != "|u1"
    ):
        raise ValueError("Unexpected native volume metadata")
    wanted = {tuple(k) for k in load_json(ct / (case + "_keys.json"))}
    absent = set()
    directory = ct / group / "verified_fills"
    for marker in directory.iterdir():
        if (
            not re.fullmatch(r"[0-9]+_[0-9]+_[0-9]+", marker.name)
            or not marker.is_file()
        ):
            raise ValueError("Malformed verified-fill marker path")
        key = tuple(map(int, marker.name.split("_")))
        # These markers are small text records, not CT files.
        if marker.stat().st_size > 512 or marker.read_text(
            encoding="utf8"
        ).strip() != cfg["volume"] + marker.name.replace("_", "/"):
            raise ValueError("Marker refers to a different volume or chunk")
        if key in wanted:
            absent.add(key)
    if not absent:
        raise ValueError("No verified fill markers for this diagnostic")
    fingerprint = hashlib.sha256(
        json.dumps(sorted(absent), separators=(",", ":")).encode()
    ).hexdigest()
    return Fills(meta["shape"], absent), len(wanted), len(absent), fingerprint


class RowFile:
    """Read C-order NPY stripes without accumulating resident mapped pages."""

    def __init__(self, path, shape, dtype):
        self.path = path
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if (
            a.shape != tuple(shape)
            or a.dtype != dtype
            or not a.flags.c_contiguous
            or path.stat().st_size != a.offset + a.nbytes
        ):
            raise ValueError(f"Wrong or incomplete geometry array {path.name}")
        self.width = int(np.prod(a.shape[1:]))
        self.offset, self.tail, self.dtype = a.offset, a.shape[1:], a.dtype
        del a

    def stripe(self, y, stop):
        with self.path.open("rb") as src:
            src.seek(self.offset + y * self.width * self.dtype.itemsize)
            a = np.fromfile(src, dtype=self.dtype, count=(stop - y) * self.width)
        return a.reshape((stop - y, *self.tail))


def count_flags(flags, mask, case_dir, helper):
    out = {}
    for tag, field in zip(("all28", "reader17"), flags):
        warped = helper.warp_field(case_dir, field, is_bool=True)
        if warped.shape != mask.shape or warped.dtype != bool:
            raise ValueError("Incorrect assessment-grid warp")
        out[tag] = dict(
            native_roi_pixels=int(field.sum()),
            fine_box_pixels=int(warped.sum()),
            reviewed_pixels=int(np.count_nonzero(warped & mask)),
        )
        del warped
    for key, count in out["reader17"].items():
        if count > out["all28"][key]:
            raise AssertionError("Reader support must be contained in full support")
    return out


def audit(case, polarity=False):
    cfg = load_json(ROOT / "cases.json")[case]
    case_dir = HERE / case
    geo = ROOT / "geom" / case
    if not (geo / "geometry.json").is_file():
        raise FileNotFoundError(
            f"Wait for all five geometry arms and {geo / 'geometry.json'}"
        )
    meta = load_json(geo / "geometry.json")
    warp = load_json(case_dir / "geometry.json")
    if (
        meta["roi_xywh"] != cfg["box"]
        or cfg["box"] != warp["recommended_native_xywh"]
        or meta["flip"] != cfg["flip"]
        or meta["depth"] != 13.5
    ):
        raise ValueError("The completed geometry differs from the frozen protocol")
    fills, requested, count, fingerprint = read_fills(case, cfg)
    sys.path.insert(0, str(ROOT / "eligibility"))
    import helper
    from numcodecs import blosc

    blosc.set_nthreads(1)
    if (
        Path(helper.__file__).resolve()
        != (ROOT / "eligibility" / "helper.py").resolve()
    ):
        raise ImportError("Wrong eligibility helper")
    # Use the same reviewed population as scoring. No classes enter the calculation.
    mask = helper.truth(case_dir)[1]
    _, _, w, h = cfg["box"]
    result = dict(
        case=case,
        requested_chunks=requested,
        verified_fill_chunks=count,
        fill_key_sha256=fingerprint,
        native_roi_xywh=cfg["box"],
        native_roi_pixels=h * w,
        fine_box_pixels=int(mask.size),
        reviewed_pixels=int(mask.sum()),
        source_offsets="i-13.5" if not (cfg["flip"] or polarity) else "13.5-i",
        reader_interval="[6,23)",
        methods={},
    )
    union = np.zeros((2, h, w), bool)
    for arm in ARMS:
        base = "linear" if arm == "linear" else "bicubic"
        p = RowFile(geo / f"{base}_p.npy", (h, w, 3), np.float32)
        d = RowFile(geo / f"{arm}_d.npy", (h, w, 3), np.float32)
        v = RowFile(geo / f"{base}_valid.npy", (h, w), np.bool_)
        flags = np.zeros_like(union)
        for y in range(0, h, ROWS):
            stop = min(y + ROWS, h)
            flags[:, y:stop] = touched(
                p.stripe(y, stop),
                d.stripe(y, stop),
                v.stripe(y, stop),
                fills,
                flip=cfg["flip"] or polarity,
            )
        union |= flags
        result["methods"][arm] = count_flags(flags, mask, case_dir, helper)
        del flags
        print(case, arm, result["methods"][arm], flush=True)
    result["any_method"] = count_flags(union, mask, case_dir, helper)
    out = HERE / (f"sparse-polarity-{case}.json" if polarity else f"sparse-{case}.json")
    tmp = out.with_suffix(".json.part")
    tmp.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    tmp.replace(out)
    print(out, flush=True)


def test():
    """Adversarial synthetic footprints and an independent eight-neighbor oracle."""

    def oracle(p, d, valid, shape, missing, flip):
        info = np.zeros((2, *valid.shape), bool)
        for loc in np.ndindex(valid.shape):
            if not valid[loc]:
                continue
            for i in range(28):
                t = np.float32((13.5 - i) if flip else (i - 13.5))
                q = [np.float32(a + np.float32(b * t)) for a, b in zip(p[loc], d[loc])]
                base = np.floor(q).astype(int)
                for bits in product((0, 1), repeat=3):
                    weight = 1.0
                    for a, x, k in zip(q, base, bits):
                        f = float(a) - x
                        weight *= f if k else 1 - f
                    cell = tuple((base + bits)[::-1])
                    if (
                        weight > 0
                        and all(0 <= x < dim for x, dim in zip(cell, shape))
                        and tuple(x // EDGE for x in cell) in missing
                    ):
                        info[(0,) + loc] = True
                        if 6 <= i < 23:
                            info[(1,) + loc] = True
                        break
        return info

    size = (337, 275, 388)
    missing = {(0, 0, 1), (2, 1, 0), (1, 2, 3)}
    fills = Fills(size, missing)
    rng = np.random.default_rng(1041)
    p = rng.uniform(-2, np.array(size[::-1]) + 2, size=(6, 14, 3)).astype("f4")
    d = rng.normal(size=p.shape)
    d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype("f4")
    valid = np.ones(p.shape[:2], bool)
    p[0] = np.array(
        [
            [113.75, 50, 50],
            [113.5, 50, 50],
            [118.75, 50, 50],
            [118.5, 50, 50],
            [127, 50, 50],
            [127.00001, 50, 50],
            [128, 50, 50],
            [256, 50, 50],
            [128.5, 50, 50],
            [127.5, 127.5, 127.5],
            [50, 220, 280],
            [380, 265, 175],
            [389, 265, 175],
            [387.5, 265, 175],
        ],
        "f4",
    )
    d[0] = [0, 0, 1]
    d[0, :4] = [1, 0, 0]
    valid[0, 8] = False
    for flip in (False, True):
        actual = touched(p, d, valid, fills, flip=flip)
        np.testing.assert_array_equal(actual, oracle(p, d, valid, size, missing, flip))
        assert actual[0, 0, :9].tolist() == [
            True,
            False,
            True,
            True,
            False,
            True,
            True,
            False,
            False,
        ]
        assert actual[1, 0, :4].tolist() == [False, False, not flip, False]
    assert not touched(p, d, np.zeros_like(valid), fills).any()
    assert not touched(p, d, valid, Fills(size, set())).any()
    print(
        "PASS: 84 rays, both offset signs, 28 and 17 layers, explicit positive-weight corner oracle."
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases", nargs="*", help="0009B and/or 0500P2")
    cli.add_argument("--self-test", action="store_true", help="Synthetic arrays only")
    cli.add_argument("--polarity", action="store_true")
    args = cli.parse_args()
    if args.self_test:
        if args.cases:
            cli.error("Use --self-test alone")
        test()
    elif not args.cases or any(c not in CASES for c in args.cases):
        cli.error("Select 0009B and/or 0500P2")
    else:
        for case in args.cases:
            audit(case, args.polarity)


if __name__ == "__main__":
    main()
