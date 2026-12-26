"""Compare continuous prism flags and rounded, one-sided endpoint checks."""
from pathlib import Path
import hashlib
import numpy as np

from rayguard.endpoint import rounded_endpoint_flags
from .surface import DEPTHS, LABELS


def angle(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    numerator = np.linalg.norm(np.cross(a, b), axis=-1)
    denominator = np.sum(a*b, axis=-1)
    return np.rad2deg(np.arctan2(numerator, denominator))


def metrics(root):
    output = {}
    for name in LABELS:
        with np.load(root / (name + ".npz"), allow_pickle=False) as data:
            p, d, flags = data["p"], data["d"], data["flags"]
            limits, stack = data["lim"], data["stack"]
        tip = rounded_endpoint_flags(p, d, DEPTHS)
        both = tip[0] | tip[1]
        if name == "bicubic":
            normals, baseline, endpoints, original = d, flags, tip, limits
        # A cell is counted once even if both ends or both diagonals fail.
        new_tip = (tip[0] & ~endpoints[0]) | (tip[1] & ~endpoints[1])
        new_cell = (both != 0) & ((endpoints[0] | endpoints[1]) == 0)
        lost = np.logical_and(limits < original, limits <= 13.5)
        output[name] = {
            "stack_sha256": hashlib.sha256(stack.tobytes()).hexdigest(),
            "rays_sha256": hashlib.sha256(d.tobytes()).hexdigest(),
            "max_angle_deg": float(angle(normals, d).max()),
            "new_analytical_triangle_sites": int(np.count_nonzero(flags & ~baseline)),
            "shorter_signed_intervals": int(lost.sum()),
            "rounded_endpoint_cells": int(np.count_nonzero(both)),
            "new_rounded_endpoint_cells": int(new_cell.sum()),
            "new_rounded_cells_also_clear_in_bicubic_model": int((new_cell & (baseline == 0)).sum()),
            "new_rounded_endpoint_triangle_sites": int(np.count_nonzero(new_tip)),
            "rounded_cells_clear_in_analytical_test": int(((both != 0) & (flags == 0)).sum()),
        }
    return output
