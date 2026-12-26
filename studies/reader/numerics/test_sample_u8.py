"""Deterministic, synthetic-only byte and support parity checks."""

from pathlib import Path
import hashlib
import sys
import time

import numpy as np
from sample_u8 import sample_u8
from ray_oracle import offsets

SRC = Path(__file__).resolve().parents[1] / "source"
digest = hashlib.sha256((SRC / "rayguard" / "sample.py").read_bytes()).hexdigest()
assert digest == "c76d677ce540711245c093e4d2b00eb4690c9bab76e915c38d26da1e1e2e06af"
sys.path.insert(0, str(SRC))
from rayguard.sample import sample, quantize


def compare(ct, origin, p, d, t, valid):
    result, mask = sample_u8(ct, origin, p, d, t, valid)
    with np.errstate(invalid="ignore", over="ignore"):
        raw, expected_mask = sample(ct, origin, p, d, t, valid)
    expected = quantize(raw, np.uint8)
    assert result.dtype == np.uint8 and mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, expected_mask)
    np.testing.assert_array_equal(result, expected)
    return result.size, int(mask.sum()), int(((~mask) & (result > 0)).sum())


def test_random():
    rng = np.random.default_rng(61447)
    counts = np.zeros(3, dtype=np.int64)
    for origin in [(0, 0, 0), (21100, 4216, 6217), (-101, -55, -32)]:
        for shape in [(32, 38, 41), (1, 3, 2), (55, 33, 78)]:
            ct = rng.integers(0, 256, shape, dtype="u1")
            p = (
                rng.uniform(-2, np.array(shape[::-1]) + 2, size=(43, 61, 3))
                + origin[::-1]
            ).astype("f")
            d = rng.normal(size=p.shape).astype("f")
            d /= np.linalg.norm(d, axis=-1, keepdims=True)
            good = rng.random(p.shape[:2]) > 0.1
            p[0, 0] = np.nan
            good[0, 0] = False
            p[0, 1] = np.inf
            good[0, 1] = False
            for t in (
                offsets(),
                offsets(8.139, False),
                np.array([0, -1, 0.5, 1.25], dtype="f"),
            ):
                counts += compare(
                    ct[:, ::-1], origin, p[:, ::-1], d[:, ::-1], t[::-1], good[:, ::-1]
                )
    print("random [checked, supported, nonzero partial]", counts)


def test_boundaries():
    origin = (22500, 5425, 4129)
    v = np.array(
        [-0.99, -0.5, -0.001, 0, 0.25, 1, 1.5, 1.999, 2, 2.001, 2.5, 2.999, 3],
        dtype="f",
    )
    p = np.stack(np.meshgrid(v, v, v, indexing="ij"), -1).reshape(13, -1, 3) + np.array(
        origin[::-1], dtype="f"
    )
    d = np.zeros_like(p)
    ct = np.arange(27, dtype="u1").reshape(3, 3, 3) + 5
    print(
        "boundary [checked, supported, nonzero partial]",
        compare(ct, origin, p, d, offsets(), None),
    )
    ct = np.arange(256, dtype="u1").reshape(1, 1, 256)
    p = np.zeros((1, 255, 3), dtype="f")
    p[..., 0] = np.arange(255) + 0.5
    d = np.zeros_like(p)
    compare(ct, (0, 0, 0), p, d, offsets(), None)
    actual, m = sample_u8(ct, (0, 0, 0), p, d, offsets(), None)
    np.testing.assert_array_equal(actual[0, 0], np.rint(np.arange(255) + 0.5))
    assert m.all()
    print("all 255 byte midpoints passed")


def test_interior():
    rng = np.random.default_rng(734)
    ct = rng.integers(0, 256, (50, 225, 225), dtype="u1")
    origin = (22101, 6093, 7422)
    y, x = np.mgrid[0:192, 0:192]
    p = (
        np.stack((x + 16.412, y + 16.323, np.full(x.shape, 24.695)), -1) + origin[::-1]
    ).astype("f")
    d = rng.normal(size=p.shape).astype("f")
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    print("interior", compare(ct, origin, p, d, offsets(8.139), None))
    ts = []
    for _ in range(5):
        t = time.perf_counter()
        out, support = sample_u8(ct, origin, p, d, offsets(8.139), None)
        ts.append(time.perf_counter() - t)
    print(
        "CPU kernel, median seconds",
        np.median(ts),
        "million samples/s",
        out.size / np.median(ts) / 1e6,
    )


if __name__ == "__main__":
    test_random()
    test_boundaries()
    test_interior()
    print("All parity checks passed")
