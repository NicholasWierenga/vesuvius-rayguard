"""Check the native depth order of the five original RayGuard bicubic stacks.

Compares fixed CT locations and prints numeric aggregates only. Does not load
models, annotations, predictions or renders from another processing arm.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[env] = "1"
import numpy as np

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
PIN = "4ad0eed3953c635db853706c7833de677729895f2c596de7ff8847438e9f71e7"
TILE = 128


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def coordinates(box):
    x, y, w, h = box
    for a in (1, 2, 3):
        for b in (1, 2, 3):
            yield (y + h * a // 4) // TILE, (x + w * b // 4) // TILE


def local_tiles(path, box):
    x, y, w, h = box
    with path.open("rb") as stream:
        require(np.lib.format.read_magic(stream) == (1, 0), "Expected NPY v1")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        require(
            shape == (28, h, w) and not fortran and dtype == np.uint8,
            "Wrong local stack format",
        )
        head = stream.tell()
        require(path.stat().st_size == head + 28 * h * w, "Unexpected stack length")
        for i, j in coordinates(box):
            row, col = i * TILE - y, j * TILE - x
            require(
                0 <= row <= h - TILE and 0 <= col <= w - TILE, "Test tile outside stack"
            )
            data = np.empty((28, TILE, TILE), np.uint8)
            for layer in range(28):
                stream.seek(head + ((layer * h + row) * w))
                strip = np.frombuffer(stream.read(TILE * w), np.uint8).reshape(TILE, w)
                data[layer] = strip[:, col : col + TILE]
            yield (i, j), data


def published(record, pin):
    z = record["published_layers"]
    require(z in (28, 31), "Unexpected published depth")
    i, j = pin["tile_yx"]
    url = BASE + record["source"] + f"0/0/{i}/{j}"
    expected = z * TILE * TILE
    for attempt in range(4):
        try:
            with urlopen(
                Request(url, headers={"Accept-Encoding": "identity"}), timeout=45
            ) as r:
                require(r.status == 200 and r.geturl() == url, "Unexpected response")
                body = r.read(expected + 1)
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    require(
        len(body) == expected and sha(body) == pin["source_sha256"],
        "Published CT tile changed",
    )
    stack = np.frombuffer(body, np.uint8).reshape(z, TILE, TILE).astype(np.float64)
    # Match the 28 half-integer offsets to the integer-offset 31-plane stack.
    if z == 31:
        stack = 0.5 * (stack[1:29] + stack[2:30])
    return stack


def check(stacks, name, record, offline=False):
    sums = np.zeros((2, 7))
    n = 0
    votes = []
    all_mae = np.zeros(2)
    source = local_tiles(stacks / f"{name}-bicubic.npy", record["box_xywh"])
    for (yx, raw), item in zip(source, record["tiles"], strict=True):
        require(list(yx) == item["tile_yx"], "Tile locations changed")
        require(
            sha(raw.tobytes()) == item["local_sha256"], f"{name} local CT tile changed"
        )
        if offline:
            continue
        ref = published(record, item)
        actual = raw.astype(np.float64)
        common = actual.any(0) & ref.any(0)
        a = actual[:, common].ravel()
        if len(a) == 0:
            continue
        n += len(a)
        errors = []
        for k, candidate in enumerate((ref, ref[::-1])):
            b = candidate[:, common].ravel()
            error = np.abs(a - b).sum()
            errors.append(error)
            sums[k] += (a.sum(), b.sum(), a @ a, b @ b, a @ b, error, (a == b).sum())
            all_mae[k] += np.abs(actual - candidate).sum()
        votes.append(int(np.sign(errors[0] - errors[1])))
    if offline:
        return {"local_sample_hashes_verified": len(record["tiles"])}
    require(n > 0, "No common data")
    out = {
        "shared_columns": n // 28,
        "compared": n,
        "tiles_lower_reversed": votes.count(1),
        "usable_tiles": len(votes),
    }
    for order, row, ae in zip(("forward", "reversed"), sums, all_mae, strict=True):
        x, y, xx, yy, xy, error, equal = row
        denom = np.sqrt((xx - x * x / n) * (yy - y * y / n))
        require(denom > 0, "No intensity variation")
        out[order] = {
            "mae": float(error / n),
            "correlation": float((xy - x * y / n) / denom),
            "equal_fraction": float(equal / n),
            "all_mae": float(ae / (9 * 28 * TILE * TILE)),
        }
    # No prediction or annotation is used in the signed-depth check.
    diff = out["forward"]["mae"] - out["reversed"]["mae"]
    require(
        out["tiles_lower_reversed"] * 2 > out["usable_tiles"]
        and out["reversed"]["correlation"] > out["forward"]["correlation"]
        and diff > 0,
        "Depth order could not be verified",
    )
    out["matches_published"] = (
        "reversed" if diff > 0 else "forward" if diff < 0 else "tie"
    )
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "stacks", type=Path, help="original unflipped local bicubic NPY directory"
    )
    cli.add_argument(
        "--offline",
        action="store_true",
        help="validate local sample bytes only, no network or sign inference",
    )
    args = cli.parse_args()
    records = json.loads(
        Path(__file__).with_name("polarity_manifest.json").read_text(encoding="utf-8")
    )
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    require(sha(encoded) == PIN, "Wrong source manifest")
    out = {
        name: check(args.stacks, name, record, args.offline)
        for name, record in records.items()
    }
    print(json.dumps(out, indent=2))
    if not args.offline and any(
        out[n]["matches_published"] != records[n]["expected"] for n in records
    ):
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as e:
        print("Check failed:", e, file=sys.stderr)
        sys.exit(2)
