"""Repeat the fixed Reader v3 protocol with all 28 supplied layers reversed.

Use a different output directory. Every original receipt and prediction is
preserved. Only cases independently confirmed by the physical CT audit apply.
"""

import argparse
import json
from pathlib import Path

import paired_reader as base

FORWARD_RECIPE = base.recipe
FORWARD_EVALUATE = base.evaluate
ORIGINAL_DIGEST = base.digest
ARMS = ("bicubic", "guard", "linear", "gauss10", "rollback")
ELIGIBLE = ("ag896", "ag405", "w00", "0009B", "0500P2")


def reversed_recipe():
    r = FORWARD_RECIPE()
    r["reader_slice_half_open"] = r.pop("forward_layers_half_open")
    r["polarity"] = "reversed"
    r["reverse_full_28_before_slice"] = True
    r["original_plane_indices"] = list(range(21, 4, -1))
    return r


def reversed_evaluate(infer, net, a):
    if a.shape[0] != 28:
        raise ValueError("Need all 28 original layers")
    return FORWARD_EVALUATE(infer, net, a[::-1])


def preflight(args):
    original = args.original.resolve(strict=True)
    target = args.output.resolve()
    if (
        target == original
        or target.is_relative_to(original)
        or original.is_relative_to(target)
    ):
        raise ValueError("Keep the correction separate from original outputs")
    boxes = json.loads(args.boxes.read_text(encoding="utf-8-sig"))
    work = base.plan(args.stacks, args.case, ARMS)
    hashes = {}
    for item in work:
        path = original / item["output"]
        old = json.loads(
            (original / "reports" / (path.stem + ".json")).read_text(encoding="utf8")
        )
        _, _, w, h = boxes[item["case"]]["box"]
        if (
            not path.is_file()
            or old["recipe"] != FORWARD_RECIPE()
            or item["schedule"] != base.layout(h, w)
            or any(old[k] != v for k, v in base.public_record(item).items())
        ):
            raise ValueError(f"Original run inconsistent for {path.name}")
        hashes[item["path"]] = old["input_sha256"]
    return work, hashes


def run(args):
    work, hashes = preflight(args)
    if not args.run:
        print(
            json.dumps(
                {"recipe": reversed_recipe(), "targets": [r["output"] for r in work]},
                indent=2,
            )
        )
        return

    def checked_digest(path):
        value = ORIGINAL_DIGEST(path)
        if path in hashes and value != hashes[path]:
            raise ValueError(f"Original input changed: {path.name}")
        return value

    # Keep the source array and baseline inference module untouched. Only the
    # input view, receipt description and stack-integrity check differ here.
    base.recipe = reversed_recipe
    base.evaluate = reversed_evaluate
    base.digest = checked_digest
    try:
        base.run(args, work)
    finally:
        base.recipe = FORWARD_RECIPE
        base.evaluate = FORWARD_EVALUATE
        base.digest = ORIGINAL_DIGEST


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", nargs="+", choices=ELIGIBLE, required=True)
    p.add_argument("--stacks", type=Path, required=True)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--boxes", type=Path, required=True)
    p.add_argument("--reader-root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--weights", type=Path)
    p.add_argument("--run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.set_defaults(reports=None)
    args = p.parse_args()
    if args.run and args.weights is None:
        p.error("GPU inference requires --weights")
    run(args)
