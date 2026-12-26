"""Descriptive orientation-warning transitions after each fixed geometry arm.

This reads geometry and reviewed support only. Physical stack support and reader
outputs are separate diagnostics. The original masks stay frozen.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from rayguard.guard import check

if __package__:
    from .evaluate import EXPECTED, METHODS, dump, labels, to_mask
    from .geometry import DEPTH, bit_count, read, seed_masks
else:
    from evaluate import EXPECTED, METHODS, dump, labels, to_mask
    from geometry import DEPTH, bit_count, read, seed_masks

STATES = (
    "supported_clear",
    "incident_only",
    "unsupported_only",
    "incident_and_unsupported",
)
DEPTHS = {"full28": "affected", "reader17": "inner"}


def transitions(base, current):
    """Keep every position. Membership may overlap after Boolean resampling."""
    b, a = base, current
    if b.shape != a.shape or b.dtype != bool or a.dtype != bool or b.ndim != 1:
        raise ValueError("Expected two same-length Boolean vectors")
    new = int((a & ~b).sum())
    clear = int((b & ~a).sum())
    kept = int((a & b).sum())
    return {
        "before": kept + clear,
        "after": kept + new,
        "new": new,
        "cleared": clear,
        "retained": kept,
        "changed": new + clear,
        "neither": len(a) - kept - new - clear,
        "delta": new - clear,
    }


def warning_counts(base, current, source_missing, arm_missing):
    t = transitions(base, current)
    before = base.astype(np.uint8) + 2 * source_missing.astype(np.uint8)
    after = current.astype(np.uint8) + 2 * arm_missing.astype(np.uint8)
    table = np.bincount(before * 4 + after, minlength=16).reshape(4, 4)
    if int(table.sum()) != len(base):
        raise ValueError("Transition population mismatch")
    t.update(
        {
            "state_matrix": table.tolist(),
            "cleared_to_supported": int(
                np.count_nonzero(base & ~current & ~arm_missing)
            ),
            "cleared_to_any_unsupported": int(
                np.count_nonzero(base & ~current & arm_missing)
            ),
            "new_from_any_unsupported": int(
                np.count_nonzero(~base & current & source_missing)
            ),
            "new_from_supported": int(
                np.count_nonzero(~base & current & ~source_missing)
            ),
            "incident_with_any_unsupported": int((current & arm_missing).sum()),
            "incident_and_fully_supported": int((current & ~arm_missing).sum()),
        }
    )
    return t


def analyze(name, cfg, folder):
    # Discard the returned ink class array immediately. No class-conditioned tests.
    reviewed = labels(name, cfg)[1]
    total = int(reviewed.sum())
    if total != EXPECTED[name]:
        raise ValueError("Reviewed population mismatch")

    def project(native):
        return to_mask(name, native)[reviewed]

    meta = json.loads((folder / "geometry.json").read_text(encoding="utf8"))
    if meta["roi_xywh"] != cfg["box"] or meta["flip"] != cfg["flip"]:
        raise ValueError("Grid mismatch")
    shape = (cfg["box"][3], cfg["box"][2])
    outside = ~project(np.ones(shape, bool))
    result = {
        "case": name,
        "reviewed": total,
        "native_hw": shape,
        "depth_limits_negative_positive": {
            "full28": [13.5, 13.5],
            "reader17": [8.5, 7.5] if cfg["flip"] else [7.5, 8.5],
        },
        "scope": "Descriptive follow-up. All counts refer to reviewed pixels unless marked native.",
        "unsupported_definition": "At least one contributing native ray is invalid or lacks a valid incident triangle, or the location is outside the native crop. No CT support is inferred.",
        "warping": "Any positive-weight contributor. A fine pixel can be both incident and partially unsupported.",
        "state_matrix_order": STATES,
        "state_axes": ["bicubic", "current"],
        "outside_native": int(outside.sum()),
        "arms": {},
    }
    if METHODS[0] != "bicubic":
        raise ValueError("Bicubic must be first")
    baseline_flags = None
    support0 = None
    ref = None
    for arm in METHODS:
        stem = "linear" if arm == "linear" else "bicubic"
        p = read(folder, stem + "_p")
        d = read(folder, arm + "_d")
        valid = read(folder, stem + "_valid")
        flags, limits = check(p, d, valid, DEPTH, intervals=True)
        incident = (limits[:, :, 0] >= 0) & (limits[:, :, 1] >= 0)
        if np.any(incident & ~valid):
            raise ValueError("Invalid vertex with an incident prism")
        invalid = ~valid
        orphan = valid & ~incident
        native = {
            "rays": int(valid.size),
            "invalid": int(invalid.sum()),
            "valid_orphan": int(orphan.sum()),
            "unsupported": int((~incident).sum()),
            "failed_cells": int(np.count_nonzero(flags)),
            "failed_triangle_bits": bit_count(flags),
        }
        seeds = seed_masks(flags, limits, cfg["flip"])
        if arm == "bicubic":
            baseline_flags = flags
            with np.load(folder / "seeds.npz", allow_pickle=False) as frozen:
                for key, value in seeds.items():
                    if not np.array_equal(value, frozen[key]):
                        raise ValueError(f"{name} failed original seed replay at {key}")
            result["native_bicubic_seeds_exact"] = True
        native["new_triangle_bits"] = bit_count(flags & ~baseline_flags)
        native["new_triangle_sites"] = int(np.count_nonzero(flags & ~baseline_flags))
        native["cleared_triangle_bits"] = bit_count(baseline_flags & ~flags)
        for key in (
            "failed_cells",
            "failed_triangle_bits",
            "new_triangle_bits",
            "new_triangle_sites",
        ):
            if native[key] != meta["arms"][arm][key]:
                raise ValueError(f"{name}/{arm}: changed geometry record {key}")
        del limits, p, d
        support = {
            "invalid": project(invalid),
            "valid_orphan": project(orphan),
            "any_unsupported": project(~incident) | outside,
            "no_supported_contributor": ~project(incident),
        }
        if support0 is None:
            support0 = support
        warnings = {key: project(seeds[field]) for key, field in DEPTHS.items()}
        if ref is None:
            ref = warnings
        entry = {
            "native": native,
            "support": {k: transitions(support0[k], v) for k, v in support.items()},
        }
        for label, key in DEPTHS.items():
            native[label] = int(seeds[key].sum())
            entry[label] = warning_counts(
                ref[label],
                warnings[label],
                support0["any_unsupported"],
                support["any_unsupported"],
            )
        if np.any(warnings["reader17"] & ~warnings["full28"]):
            raise ValueError("Inner warnings must be nested in full warnings")
        if arm in ("guard", "rollback") and entry["full28"]["new"]:
            raise ValueError("Unexpected new full-depth warning")
        result["arms"][arm] = entry
        del seeds, valid, invalid, incident, orphan, flags
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path("cases.json"))
    cli.add_argument("--geom", type=Path, default=Path("geom"))
    cli.add_argument("--output", type=Path, default=Path("reports"))
    cli.add_argument("--case", nargs="+")
    args = cli.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.case or cfg:
        t = time.perf_counter()
        summary = analyze(name, cfg[name], args.geom / name)
        dump(args.output / (name + "-warnings.json"), summary)
        guard = summary["arms"]["guard"]
        print(
            name,
            "guard changes",
            {
                key: {k: guard[key][k] for k in ("before", "after", "new", "cleared")}
                for key in DEPTHS
            },
            round(time.perf_counter() - t, 2),
            flush=True,
        )


if __name__ == "__main__":
    main()
