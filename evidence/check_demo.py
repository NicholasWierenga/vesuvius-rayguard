"""Read a complete 28-layer evidence.demo export back from disk and verify it."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile


MODES = ("bicubic", "linear", "guard")
OFFSETS = np.arange(28, dtype=np.float32) - 13.5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(folder, mode):
    root = folder / mode
    meta = json.loads((root / "render.json").read_text())
    box = meta["roi_xywh"]
    w, h = box[2:]
    require(meta["mode"] == mode and 2 <= min(w, h) <= max(w, h) <= 256, f"{mode} metadata")
    paths = sorted((root / "layers").glob("*.tif"))
    require([p.name for p in paths] == [f"{k:02}.tif" for k in range(28)], f"{mode} layer names")
    stack = np.stack([tifffile.imread(p) for p in paths])
    status = tifffile.imread(root / "status.tif")
    for a in stack, status:
        require(a.shape == (28, h, w) and a.dtype == np.uint8, f"{mode} TIFF shape or dtype")
    with np.load(root / "geometry.npz", allow_pickle=False) as archive:
        g = dict(archive)
    require(g["valid"].shape == (h, w) and g["valid"].all(), f"{mode} coverage")
    require(g["xyz"].shape == g["direction"].shape == (h, w, 3), f"{mode} geometry shape")
    require(np.isfinite(g["xyz"]).all(), f"{mode} centers")
    np.testing.assert_allclose(np.linalg.norm(g["direction"], axis=-1), 1, atol=1e-6)
    np.testing.assert_array_equal(g["offsets"], OFFSETS)
    np.testing.assert_array_equal(meta["offsets_along_geometric_normal_voxels"], OFFSETS)
    require(not (g["after"] & ~g["before"]).any(), f"{mode} acquired a new failure")
    for stage in ("before", "after"):
        require(meta[stage + "_cells"] == np.count_nonzero(g[stage]), f"{mode} {stage} count")
    for k, t in enumerate(OFFSETS):
        positive = g["limits"][..., int(t > 0)] > abs(t)
        np.testing.assert_array_equal(status[k], np.where(positive, 3, 1))
    require(meta["supported_samples"] == stack.size, f"{mode} support count")
    require(meta["locally_positive_samples"] == (status == 3).sum(), f"{mode} positive count")
    return meta, g, stack, status


def verify(folder, compare=None, native_cache=None):
    reference, base, _, old_status = read(folder, "bicubic")
    box = reference["roi_xywh"]
    if native_cache is not None:
        from .crops import crop
        from .data import mesh, SOURCES
        from .native import oracle
        from rayguard.grid import Grid

        source = reference["source"]
        keys = [k for k, src in SOURCES.items() if all(source.get(a) == v for a, v in src.items())]
        require(len(keys) == 1, "Unknown demo source")
        grid = Grid.read(mesh(native_cache, keys[0]))
        volume, origin = crop(native_cache, keys[0], grid, box)
        xyz = np.where(grid.ok[..., None], grid.p, -1)
        scale = tuple(axis[2] for axis in grid.axes)
    modes = (*MODES, 'preserve') if (folder/'preserve').exists() else MODES
    for mode in modes:
        meta, g, stack, status = read(folder, mode)
        detail = f"{mode} {meta['after_cells']} affected cells"
        for key in ("source", "roi_xywh", "canvas_wh"):
            require(meta[key] == reference[key], f"{mode} {key} mismatch")
        if mode in ("guard","preserve"):
            for name, baseline in (("xyz", "xyz"), ("original", "direction"),
                                   ("before", "after"), ("prior_limits", "limits")):
                np.testing.assert_array_equal(g[name], base[baseline])
            chord = np.linalg.norm(g["direction"] - base["direction"], axis=-1)
            require(chord.max() <= 2 * np.sin(np.deg2rad(5)), "Tilt exceeds 10 degrees")
            require(meta["positive_offsets_gained"] == (status > old_status).sum(), "Wrong gains")
            require(meta["positive_offsets_lost"] == (status < old_status).sum(), "Wrong losses")
        if mode == 'preserve':
            require((status >= old_status).all(), 'New depth warning')
            require(not np.any((g['limits'] < g['prior_limits']) & (g['limits'] <= 13.5)), 'Contracted interval')
        if compare is not None:
            other, _, pixels, flags = read(compare, mode)
            require((other["source"], other["roi_xywh"]) == (meta["source"], box), "Different inputs")
            np.testing.assert_array_equal(stack, pixels)
            np.testing.assert_array_equal(status, flags)
            detail += ", second export matches"
        if native_cache is not None:
            if mode in ("guard","preserve"):
                _, expected, inside = oracle.reslice(g["xyz"], g["direction"], volume, origin=origin)
            else:
                _, expected, inside = oracle.sample(xyz, scale, box, volume, mode, origin=origin)
            require(inside.all(), f"{mode} outside native volume crop")
            np.testing.assert_array_equal(stack, expected)
            detail += ", native pixels match"
        digest = hashlib.sha256(stack.tobytes() + status.tobytes()).hexdigest()
        print(f"{detail}, {stack.size} samples, pixels+status SHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--compare", type=Path, help="Second demo export of the same region")
    parser.add_argument("--native-cache", type=Path, help="Compare with vc_reader using this demo cache")
    args = parser.parse_args()
    verify(args.export, args.compare, args.native_cache)
