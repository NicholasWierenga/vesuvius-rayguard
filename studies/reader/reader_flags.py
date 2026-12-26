"""Per-ray geometric warnings for 28 native planes and the Reader v3 center 17.

This companion uses local triangle geometry only. It never changes an
intensity, discards a pixel, reads a label or runs the Reader.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from rayguard.grid import Grid
from rayguard.guard import check
from rayguard.tiles import tiled

# Bit flags, per native output pixel. Bit zero and bit one are exclusive.
INVALID, ORPHAN, ORIGINAL28, GUARDED28, ORIGINAL17, GUARDED17 = (1, 2, 4, 8, 16, 32)
BITS = {
    "invalid_ray": INVALID,
    "no_incident_triangle": ORPHAN,
    "original_28": ORIGINAL28,
    "guarded_28": GUARDED28,
    "original_17": ORIGINAL17,
    "guarded_17": GUARDED17,
}


def warnings_for_stack(points, reference, corrected, valid, *, reverse):
    """Return uint8 flags for the *same* native locations, depth i−13.5.

    reverse=True denotes the opposite plane order in the delivered stack.
    With the forward order the [6:23] Reader window spans −7.5 through +8.5.
    Use full fields or at least a one-pixel check halo to avoid cut edges.
    """
    if valid.dtype != np.bool_ or valid.ndim != 2 or min(valid.shape) < 2:
        raise ValueError("Expected a two-dimensional validity mask")
    code = (~valid).astype(np.uint8) * INVALID
    minus, plus = (8.5, 7.5) if reverse else (7.5, 8.5)
    for field, wide, short in (
        (reference, ORIGINAL28, ORIGINAL17),
        (corrected, GUARDED28, GUARDED17),
    ):
        _, limits = check(points, field, valid, 13.5, intervals=True)
        a, b = limits[..., 0], limits[..., 1]
        has = (a >= 0) & (b >= 0) & valid
        code[valid & ~has] |= ORPHAN
        code[has & ((a <= 13.5) | (b <= 13.5))] |= wide
        code[has & ((a <= minus) | (b <= plus))] |= short
        del a, b, limits
    return code


def report(code):
    out = {key: int(np.count_nonzero(code & bit)) for key, bit in BITS.items()}
    for d, before, after in ((28, ORIGINAL28, GUARDED28), (17, ORIGINAL17, GUARDED17)):
        out[f"new_{d}"] = int(np.count_nonzero((code & (before | after)) == after))
        out[f"cleared_{d}"] = int(np.count_nonzero((code & (before | after)) == before))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("file", type=Path, help="New local NPY output")
    parser.add_argument(
        "--roi", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"), required=True
    )
    parser.add_argument("--order", choices=("forward", "reverse"), required=True)
    parser.add_argument("--step", type=int, default=640)
    a = parser.parse_args()
    x, y, w, h = a.roi
    if min(x, y) < 0 or min(w, h) < 2 or a.file.suffix.lower() != ".npy":
        raise ValueError(
            "Expected a nonnegative origin, at least 2 by 2, and a .npy output"
        )
    if a.file.exists():
        raise FileExistsError(a.file)
    p, d, v = Grid.read(a.mesh).rays((x, y, w, h), "bicubic")
    guarded, _ = tiled(p, d, v, 13.5, a.step)
    code = warnings_for_stack(p, d, guarded, v, reverse=a.order == "reverse")
    with a.file.open("xb") as f:
        np.save(f, code, allow_pickle=False)
    print(
        json.dumps(
            dict(roi=a.roi, step=a.step, order=a.order, bits=BITS, counts=report(code)),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
