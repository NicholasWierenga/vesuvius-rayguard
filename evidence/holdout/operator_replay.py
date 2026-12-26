"""Offline validation of the four production exports on all locked holdout windows.

Run from the v2 checkout with python -m evidence.holdout.operator_replay INPUTS NEW_OUTPUT.
Set RAYS_NATIVE_DIR to the built native comparator. INPUTS is the replay's inputs/
directory. This command never fetches data or performs selection or decoder scoring.
"""

import argparse
from contextlib import nullcontext
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np

from evidence.check_demo import OFFSETS, read, require
from rayguard.grid import Grid
from rayguard.render import render
from rayguard.sample import sample
from . import replay_study as study

HERE = Path(__file__).resolve().parent
METHODS = {"bicubic": "bicubic", "linear": "linear", "guard": "v1", "preserve": "candidate"}
CREDIT = ("Giorgio Angelotti et al. Vesuvius Challenge – CT Scans of Herculaneum Papyri. "
          "Vesuvius Challenge. CC BY-NC 4.0.")


def verified(path, expected, crlf=None):
    data = path.read_bytes()
    if crlf is not None:
        data = study.recorded(data,expected,crlf)
    require(study.sha(data) == expected, f"Hash mismatch for {path.name}")
    return data


def locked_inputs():
    endings = json.loads((HERE / "line_endings.json").read_text())
    def lock(name, expected):
        return json.loads(verified(HERE / "lock" / name, expected, endings.get("lock/" + name, ())))
    sources = lock("sources.json", study.SOURCES)
    selection = lock("selection.json", study.SELECTION)
    objects = lock("objects.json", study.OBJECTS)
    solver = lock("solver.json", study.SOLVER)
    require(selection["source"] == study.SOURCES and objects["selection"] == study.SELECTION,
            "Wrong source or selection")
    require(set(objects["ct"]) == set(selection["chunks"]), "Wrong chunk set")
    for name, digest in solver.items():
        verified(HERE.parents[1] / "rayguard" / name, digest, endings.get("isolated/rayguard/" + name, ()))
    return sources["selected"], selection, objects["ct"]


def table(name):
    digest = json.loads((HERE / "reference.json").read_text())["tables"][name]
    raw = (HERE / "tables" / name).read_bytes().replace(b"\r\n", b"\n")
    require(study.sha(raw) == digest, f"Study table changed: {name}")
    return list(csv.DictReader(io.StringIO(raw.decode("utf8"))))


def crop(cache, row, patch, hashes):
    """Assemble exactly the signed-off ZYX box. There is no sparse fill or padding."""
    lo, hi = np.asarray(patch["start"]), np.asarray(patch["end"])
    require(patch["ct"] and np.all(hi > lo), "Invalid or missing CT box")
    ct = np.empty(hi - lo, np.uint8)
    count = 0
    for chunk in patch["chunks"]:
        key = row["volume"] + "/".join(map(str, chunk))
        data = verified(cache / key, hashes[key])
        block = np.frombuffer(data, np.uint8).reshape(128, 128, 128)
        corner = np.asarray(chunk) * 128
        a, b = np.maximum(corner, lo), np.minimum(corner + 128, hi)
        target = tuple(map(slice, a - lo, b - lo))
        region = tuple(map(slice, a - corner, b - corner))
        ct[target] = block[region]
        count += block[region].size
    require(count == ct.size, "Incomplete CT box")
    return ct, lo


def native(mode, grid, roi, volume, origin, g, stack):
    from evidence.native import oracle
    p, n = g["xyz"], g["direction"]
    raw, ok = sample(volume, origin, p, n, OFFSETS)
    prepared = mode in ("guard", "preserve")
    if prepared:
        ref, converted, inside = oracle.reslice(p, n, volume, origin=origin, offsets=OFFSETS)
    else:
        xyz = np.where(grid.ok[..., None], grid.p, -1)
        scale = tuple(axis[2] for axis in grid.axes)
        ref, converted, inside = oracle.sample(xyz, scale, roi, volume, mode,
                                               origin=origin, offsets=OFFSETS)
        pp, nn = oracle.raster(xyz, scale, roi, mode)
    require(inside.all() and ok.all() and np.isfinite(ref).all(), "Incomplete native support")
    delta = np.abs(stack.astype(np.int32) - converted.astype(np.int32))
    return dict(native_input="points" if prepared else "surface",
                max_center_error="" if prepared else float(np.linalg.norm(pp-p, axis=-1).max()),
                max_direction_error="" if prepared else float(np.linalg.norm(nn-n, axis=-1).max()),
                max_raw_error=float(np.abs(raw-ref).max()),
                different_values=int(np.count_nonzero(delta)), max_integer_error=int(delta.max()))


def replay(cache, destination, keep):
    sources, selection, hashes = locked_inputs()
    for key, digest in selection["inputs"].items():
        verified(cache / key, digest)
    patches = {(r["id"], r["window"], r["method"]): r for r in table("patches.csv")}
    depths = {(r["id"], r["window"], r["method"], float(r["depth"])): r
              for r in table("depth_status.csv")}
    destination.mkdir(parents=True, exist_ok=False)
    records = []
    for row in sources:
        key = row["id"]
        require(not (cache / row["mesh"] / "mask.tif").exists(), "Unexpected unlocked mask")
        grid = Grid.read(cache / row["mesh"])
        source = dict(mesh=row["mesh"], volume=row["volume"], license="CC BY-NC 4.0", credit=CREDIT)
        for label, patch in selection["selections"][key]["kept"].items():
            roi = patch["box"]
            require(roi[2:] == [80, 80], "Unexpected locked region")
            ct, origin = crop(cache, row, patch, hashes)
            folder = destination / f"{key}-{label}"
            context = nullcontext(folder) if keep else tempfile.TemporaryDirectory(dir=destination)
            with context as scratch:
                for mode, method in METHODS.items():
                    render(grid, ct, roi, Path(scratch) / mode, origin=origin, mode=mode, source=source)
                    meta, g, stack, status = read(Path(scratch), mode)
                    require(meta["roi_xywh"] == roi, "Changed output region")
                    if mode == "bicubic":
                        base, baseline, original_status = g, stack, status
                        require(meta["after_cells"] == patch["cells"], "Bicubic support changed")
                    if mode in ("guard", "preserve"):
                        np.testing.assert_array_equal(g["xyz"], base["xyz"])
                        np.testing.assert_array_equal(g["original"], base["direction"])
                        np.testing.assert_array_equal(g["prior_limits"], base["limits"])
                        np.testing.assert_array_equal(g["before"], base["after"])
                        chord = np.linalg.norm(g["direction"] - base["direction"], axis=-1)
                        require(chord.max() <= 2*np.sin(np.deg2rad(5)), "Tilt limit exceeded")
                    if mode == "preserve":
                        require((status >= original_status).all(), "Previously passing depth rejected")
                        require(((g["limits"] >= base["limits"]) | (g["limits"] > 13.5)).all(),
                                "Shortened interval within requested depths")
                    ref = patches[key, label, method]
                    gained = (status > original_status).sum(axis=(1, 2))
                    lost = (status < original_status).sum(axis=(1, 2))
                    observed = dict(
                        cells=int(np.count_nonzero(g["after"])),
                        core_cells=int(np.count_nonzero(g["after"][20:60, 20:60])),
                        new_triangle_sites=int(np.count_nonzero(g["after"] & ~base["after"])),
                        stack_changed=int(np.count_nonzero(stack != baseline)),
                        samples_gained=int(gained.sum()), samples_lost=int(lost.sum()))
                    for name, value in observed.items():
                        require(int(ref[name]) == value, f"{key}-{label} {mode}: study {name} differs")
                    for k, offset in enumerate(OFFSETS):
                        d = depths[key, label, method, float(offset)]
                        require((int(d["gained"]), int(d["lost"])) == (gained[k], lost[k]),
                                f"{key}-{label} {mode}: depth {offset} differs")
                    result = native(mode, grid, roi, ct, origin, g, stack)
                    digest = hashlib.sha256(stack.tobytes() + status.tobytes()).hexdigest()
                    records.append(dict(id=key, window=label, mode=mode, samples=int(stack.size),
                                        **observed, **result, pixels_status_sha256=digest))
            print(key, label, "native integer mismatches",
                  sum(a["different_values"] for a in records[-4:]), flush=True)
    require(len(records) == 100, "Expected 25 windows and four modes")
    with (destination / "operator.csv").open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {}
    for mode in METHODS:
        rows = [r for r in records if r["mode"] == mode]
        totals = {k: sum(r[k] for r in rows) for k in ("samples", "different_values")}
        peaks = {k: max(r[k] for r in rows) for k in ("max_raw_error", "max_integer_error")}
        summary[mode] = dict(stacks=len(rows), **totals, **peaks)
    text = json.dumps(summary, indent=2)
    (destination / "operator.json").write_text(text + "\n")
    print(text)
    require(not any(r["different_values"] for r in records), "Native integer mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Verified holdout inputs, already populated")
    parser.add_argument("destination", type=Path, help="New private directory outside the checkout")
    parser.add_argument("--keep-exports", action="store_true", help="Retain private, CC BY-NC 4.0 stacks")
    args = parser.parse_args()
    replay(args.inputs, args.destination, args.keep_exports)
