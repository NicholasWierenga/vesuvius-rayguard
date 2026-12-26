"""Check completed private output receipts without examining ink values."""

import argparse
import json
from pathlib import Path

import numpy as np

from paired_reader import digest, layout, recipe

CASES = ("w058", "w060", "ag896", "ag405", "w00", "0009B", "0500P2")
ARMS = ("bicubic", "guard", "linear", "gauss10", "rollback")


def audit(
    boxes, inputs, outputs, verify=False, cases=CASES, expected=recipe, original=None
):
    rows = []
    pending = []
    for case in cases:
        _x, _y, w, h = boxes[case]["box"]
        for arm in ARMS:
            key = case + "-" + arm
            receipt = outputs / "reports" / (key + ".json")
            if not receipt.is_file():
                pending.append(key)
                continue
            row = json.loads(receipt.read_text(encoding="utf8"))
            if row["case"] != case or row["arm"] != arm or row["recipe"] != expected():
                raise ValueError("Wrong recipe " + key)
            if original is not None:
                prior = json.loads(
                    (original / "reports" / (key + ".json")).read_text(encoding="utf8")
                )
                if (
                    prior["recipe"] != recipe()
                    or prior["input_sha256"] != row["input_sha256"]
                    or prior["schedule"] != row["schedule"]
                ):
                    raise ValueError("Original input or schedule changed " + key)
            if row["schedule"] != layout(h, w):
                raise ValueError("Wrong grid " + key)
            path = outputs / (key + ".npy")
            if path.name != row["output"]:
                raise ValueError("Output name mismatch " + key)
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            if arr.shape != (4, h, w) or arr.dtype != np.float32:
                raise ValueError("Output dimensions or dtype mismatch " + key)
            del arr
            if verify and (
                digest(path) != row["output_sha256"]
                or digest(inputs / path.name) != row["input_sha256"]
            ):
                raise ValueError("Checksum mismatch " + key)
            if not (
                row["seconds"] > 0
                and 0 < row["gpu_allocated_mib"] <= row["gpu_reserved_mib"] < 10 * 1024
            ):
                raise ValueError("Time or GPU memory out of bounds " + key)
            if (
                row["process_peak_mib"] is not None
                and row["process_peak_mib"] > 3 * 1024
            ):
                raise ValueError("Process memory exceeded limit " + key)
            rows.append(row)
    costs = {
        case: {r["arm"]: round(r["seconds"], 4) for r in rows if r["case"] == case}
        for case in cases
    }
    return {
        "completed": len(rows),
        "pending": pending,
        "rehash_complete": bool(verify and not pending),
        "cold_calls": [r["output"] for r in rows if r["cold_first_call"]],
        "times_seconds": costs,
        "total_seconds": sum(r["seconds"] for r in rows),
        "tile_positions": sum(r["schedule"]["positions_per_view"] for r in rows),
        "output_bytes": sum(r["schedule"]["raw_view_bytes"] for r in rows),
        "maxima_mib": {
            key: max((r[key] or 0 for r in rows), default=0)
            for key in ("gpu_allocated_mib", "gpu_reserved_mib", "process_peak_mib")
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("outputs", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--reversed-cases", nargs="+")
    p.add_argument("--original", type=Path)
    a = p.parse_args()
    kw = {}
    if a.reversed_cases:
        from polarity_reader import ELIGIBLE, reversed_recipe

        if a.original is None or not set(a.reversed_cases).issubset(ELIGIBLE):
            p.error("Use only corrected eligible cases with --original")
        kw.update(cases=a.reversed_cases, expected=reversed_recipe, original=a.original)
    r = audit(
        json.loads(a.cases.read_text(encoding="utf8")),
        a.inputs,
        a.outputs,
        a.verify,
        **kw,
    )
    a.report.write_text(json.dumps(r, indent=2) + "\n", encoding="utf8")
    if a.verify and not r["rehash_complete"]:
        raise RuntimeError("Incomplete receipt audit")
    print(r["completed"], r["times_seconds"], r["maxima_mib"])
