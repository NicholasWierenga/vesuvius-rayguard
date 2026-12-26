"""Supplementary reversed [6,23) Reader-depth diagnostics from immutable ray fields."""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
from rayguard.guard import check

if __package__:
    from .evaluate import EXPECTED, METHODS, dump, labels, to_mask
    from .geometry import DEPTH, bit_count, read, seed_masks
    from .ray_warnings import transitions, warning_counts
else:
    from evaluate import EXPECTED, METHODS, dump, labels, to_mask
    from geometry import DEPTH, bit_count, read, seed_masks
    from ray_warnings import transitions, warning_counts

ELIGIBLE = ("ag896", "ag405", "w00", "0009B", "0500P2")


def corrected(folder, previous, reviewed, project):
    """Replay the old axis first, then vary only the signed depth limits."""
    meta = json.loads((folder / "geometry.json").read_text(encoding="utf8"))
    if meta["flip"] or previous["depth_limits_negative_positive"]["reader17"] != [
        7.5,
        8.5,
    ]:
        raise ValueError("Requires a locked forward geometry run")
    if previous["reviewed"] != int(reviewed.sum()):
        raise ValueError("Different reviewed population")

    def warp(native):
        return project(native)[reviewed]

    shape = tuple(previous["native_hw"])
    outside = ~warp(np.ones(shape, bool))
    if int(outside.sum()) != previous["outside_native"]:
        raise ValueError("Outside-canvas support changed")
    report = copy.deepcopy(previous)
    report["scope"] = (
        "Supplementary depth reversal. Ray fields, original analysis and full-depth thresholds unchanged."
    )
    report["depth_limits_negative_positive"]["reader17"] = [8.5, 7.5]
    report["flip"] = True
    report["full28_and_halo24_unchanged"] = True
    report["forward_warning_counts_replayed"] = True
    baseline = None
    saved = None
    original_bits = None
    for arm in METHODS:
        entry = report["arms"][arm]
        stem = "linear" if arm == "linear" else "bicubic"
        p = read(folder, stem + "_p")
        d = read(folder, arm + "_d")
        valid = read(folder, stem + "_valid")
        bits, limits = check(p, d, valid, DEPTH, intervals=True)
        del p, d
        if original_bits is None:
            if arm != "bicubic":
                raise ValueError("Bicubic must be first")
            original_bits = bits
        if (
            bit_count(bits) != entry["native"]["failed_triangle_bits"]
            or bit_count(bits & ~original_bits) != entry["native"]["new_triangle_bits"]
        ):
            raise ValueError("Full-depth geometric flags changed")
        supported = (limits[:, :, 0] >= 0) & (limits[:, :, 1] >= 0)
        if np.any(supported & ~valid):
            raise ValueError("Invalid incident ray")
        forward = seed_masks(bits, limits, False)
        reverse = seed_masks(bits, limits, True)
        if any(
            not np.array_equal(forward[k], reverse[k]) for k in ("affected", "halo24")
        ):
            raise ValueError("An orientation-independent mask changed")
        if arm == "bicubic":
            with np.load(folder / "seeds.npz", allow_pickle=False) as frozen:
                if any(not np.array_equal(frozen[k], v) for k, v in forward.items()):
                    raise ValueError("Locked original masks changed")
            saved = reverse
        del limits, bits, valid
        missing = warp(~supported) | outside
        full = warp(forward["affected"])
        old = warp(forward["inner"])
        new = warp(reverse["inner"])
        if baseline is None:
            baseline = (full, old, new, missing)
        ref28, ref_old, ref_new, ref_missing = baseline
        if (
            warning_counts(ref28, full, ref_missing, missing) != entry["full28"]
            or warning_counts(ref_old, old, ref_missing, missing) != entry["reader17"]
            or transitions(ref_missing, missing) != entry["support"]["any_unsupported"]
            or int(forward["inner"].sum()) != entry["native"]["reader17"]
        ):
            raise ValueError(
                f"Could not reproduce the frozen {arm} warning populations"
            )
        if np.any(new & ~full):
            raise ValueError("New Reader warnings outside the full-depth region")
        entry["reader17"] = warning_counts(ref_new, new, ref_missing, missing)
        entry["native"]["reader17"] = int(reverse["inner"].sum())
        entry["polarity_change_inside_arm"] = transitions(old, new)
        del forward, reverse, supported
    return saved, report


def run(name, cfg, geometry, previous, output):
    if name not in ELIGIBLE or previous.resolve() == output.resolve():
        raise ValueError("Supply a forward case and a separate output directory")
    folder = geometry / name
    dest = output / (name + "-warnings.json")
    file = folder / "seeds_polarity.npz"
    if dest.exists() or file.exists():
        raise FileExistsError("A reversal diagnostic already exists")
    original = json.loads((previous / dest.name).read_text(encoding="utf8"))
    if original["case"] != name or original["reviewed"] != EXPECTED[name]:
        raise ValueError("Wrong case or reference mask")
    reviewed = labels(name, cfg)[1]
    seeds, report = corrected(folder, original, reviewed, lambda a: to_mask(name, a))
    output.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(".tmp.npz")
    np.savez(tmp, **seeds)
    tmp.replace(file)
    dump(dest, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("cases.json"))
    p.add_argument("--geom", type=Path, default=Path("geom"))
    p.add_argument("--original", type=Path, default=Path("reports"))
    p.add_argument("--output", type=Path, default=Path("reports_polarity"))
    p.add_argument("--case", nargs="+", required=True, choices=ELIGIBLE)
    args = p.parse_args()
    roster = json.loads(args.config.read_text(encoding="utf-8-sig"))
    for name in args.case:
        start = time.perf_counter()
        result = run(name, roster[name], args.geom, args.original, args.output)
        row = result["arms"]["guard"]["reader17"]
        print(
            name,
            {k: row[k] for k in ("before", "after", "new", "cleared")},
            round(time.perf_counter() - start, 2),
            flush=True,
        )
