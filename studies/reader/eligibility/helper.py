"""Small-memory access to non-t2 fine L2 annotations and native camera sampling.

A case is a short name or a directory with geometry.json and the three L2
Zarr v3 subdirectories. All results use the tight reviewed fine-pixel box.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import google_crc32c
import numpy as np
from numcodecs import blosc
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
ROWS = 64


def case_folder(case):
    if isinstance(case, Path):
        return case
    if case in ("ag896", "ag405", "w00"):
        return Path(os.environ.get("PHERC0841_ROOT", HERE / "0841")) / case
    if case in ("0009B", "0500P2"):
        return Path(os.environ.get("RAYGUARD_AUDIT_ROOT", HERE.parent / "audit")) / case
    if isinstance(case, str) and Path(case).is_dir():
        return Path(case)
    raise ValueError("Expected w00, ag896, ag405, 0009B, 0500P2 or a case directory")


def geometry(case):
    return json.loads(
        (case_folder(case) / "geometry.json").read_text(encoding="utf-8-sig")
    )


def _read_mask(path, shape, xywh, cut):
    """Decode only tiles touching the requested rectangle. Missing tiles are zero."""
    m = json.loads((path / "zarr.json").read_text(encoding="utf-8-sig"))
    codec = m["codecs"][0]
    outer = np.array(m["chunk_grid"]["configuration"]["chunk_shape"])
    inner = np.array(codec["configuration"]["chunk_shape"])
    indexes = codec["configuration"]["index_codecs"]
    if (
        m["shape"] != list(shape)
        or m["data_type"] != "uint8"
        or m["fill_value"] != 0
        or codec["name"] != "sharding_indexed"
        or codec["configuration"]["index_location"] != "end"
        or [a["name"] for a in indexes] != ["bytes", "crc32c"]
        or indexes[0]["configuration"].get("endian") != "little"
        or [a["name"] for a in codec["configuration"]["codecs"]] != ["bytes", "blosc"]
        or (outer < shape).any()
        or (outer % inner).any()
        or not np.array_equal(inner, [512, 512])
    ):
        raise ValueError("Unsupported annotation layout or incorrect L2 size")
    buf = (path / "c" / "0" / "0").read_bytes()
    nr, nc = outer // inner
    footer = nr * nc * 16 + 4
    if len(buf) < footer or google_crc32c.value(buf[-footer:-4]) != int.from_bytes(
        buf[-4:], "little"
    ):
        raise ValueError("Bad shard index CRC32C")
    ij = np.frombuffer(buf[-footer:-4], "<u8").reshape(nr, nc, 2)
    x, y, w, h = xywh
    if not (0 <= x < x + w <= shape[1] and 0 <= y < y + h <= shape[0]):
        raise ValueError("Invalid annotation crop")
    out = np.zeros((h, w), bool)
    for iy in range(y // 512, (y + h - 1) // 512 + 1):
        for ix in range(x // 512, (x + w - 1) // 512 + 1):
            offset, n = map(int, ij[iy, ix])
            if offset == n == 2**64 - 1:
                continue
            if n <= 0 or offset + n > len(buf) - footer:
                raise ValueError("Malformed compressed tile")
            raw = blosc.decompress(buf[offset : offset + n])
            tile = np.frombuffer(raw, np.uint8).reshape(512, 512)
            j, i = ix * 512, iy * 512
            lo, hi = max(y, i), min(y + h, i + 512)
            left, right = max(x, j), min(x + w, j + 512)
            out[lo - y : hi - y, left - x : right - x] = (
                tile[lo - i : hi - i, left - j : right - j] > cut
            )
    return out


def truth(case):
    """Return (ink >127, supervision >0 AND validation >0), both fine-box bool arrays."""
    meta = geometry(case)["fine_L2"]
    folder = case_folder(case)

    def get(name, cut):
        return _read_mask(
            folder / (name + ".zarr") / "2", meta["shape"], meta["strict_xywh"], cut
        )

    mask = get("supervision", 0)
    mask &= get("validation", 0)
    if int(mask.sum()) != meta["intersection"]:
        raise ValueError("Review count disagrees with fixed eligibility manifest")
    return get("inklabels", 127), mask


def _axis(m, shape):
    if tuple(shape) == tuple(m["native_canvas_yx"]):
        origin = (0, 0)
    else:
        x, y, w, h = m["recommended_native_xywh"]
        if tuple(shape) != (h, w):
            raise ValueError(
                f"Native shape {tuple(shape)} is neither the recommended ROI nor full canvas"
            )
        origin = y, x
    x, y, w, h = m["fine_L2"]["strict_xywh"]
    return tuple(
        (start + np.arange(length, dtype=float)) * scale + bias - off
        for start, length, scale, bias, off in zip(
            (y, x), (h, w), m["native_L0_slope_yx"], m["native_L0_intercept_yx"], origin
        )
    )


def _bool_sample(src, y, x):
    h, w = src.shape
    good = ((y >= 0) & (y <= h - 1))[:, None] & ((x >= 0) & (x <= w - 1))[None, :]
    i = np.clip(y, 0, h - 1)
    j = np.clip(x, 0, w - 1)
    dy = np.floor(i).astype(np.intp), np.ceil(i).astype(np.intp)
    dx = np.floor(j).astype(np.intp), np.ceil(j).astype(np.intp)
    # ceil == floor on exact integer coordinates. Zero-weight neighbors cannot enter.
    out = np.zeros_like(good)
    for a in dy:
        for b in dx:
            out |= src[np.ix_(a, b)] != 0
    return out & good


def warp_field(case, native_hw_or_4views, is_bool=False):
    """Sample native [H,W] or [4,H,W] at the fine evaluation-box pixel centers.

    Float inputs are averaged in float32 before bilinear interpolation. Boolean
    inputs use OR over views and all positive-weight bilinear contributors.
    Outside the supplied grid the result is zero. Input may be a memory map.
    """
    a = np.asarray(native_hw_or_4views)
    if a.ndim != 2 and not (a.ndim == 3 and a.shape[0] == 4):
        raise ValueError("Expected a native HW or 4HW array")
    if not is_bool and a.dtype.kind != "f":
        raise TypeError("Scores must be floating point")
    yy, xx = _axis(geometry(case), a.shape[-2:])
    result = np.zeros((len(yy), len(xx)), dtype=bool if is_bool else np.float32)
    for top in range(0, len(yy), ROWS):
        y = yy[top : top + ROWS]
        lo = max(0, int(np.floor(y.min())))
        hi = min(a.shape[-2], int(np.ceil(y.max())) + 1)
        if lo >= hi:
            continue
        src = a[..., lo:hi, :]
        if a.ndim == 3:
            src = (
                np.any(src, axis=0)
                if is_bool
                else np.mean(src, axis=0, dtype=np.float32)
            )
        if is_bool:
            result[top : top + len(y)] = _bool_sample(src, y - lo, xx)
        else:
            src = np.asarray(src, np.float32)
            if not np.isfinite(src).all():
                raise ValueError("Nonfinite score input")
            ij = np.broadcast_arrays((y - lo)[:, None], xx[None, :])
            result[top : top + len(y)] = map_coordinates(
                src, ij, order=1, mode="constant", cval=0.0, prefilter=False
            )
    return result
