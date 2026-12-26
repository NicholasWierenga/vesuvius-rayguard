"""Verify or restore the five non-Hugging Face RayGuard evaluation inputs.

Standard library only. Check mode never connects to the network. Restore mode
requests only pinned public mesh objects and level-2 annotation arrays.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
MANIFEST_SHA256 = "0974dd759f9482b8e9cab12cd96ed1c69a36cdcdf848b84670ce65c397128bf4"
NAMES = ("ag896", "ag405", "w00", "0009B", "0500P2")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_manifest():
    doc = json.loads(Path(__file__).with_name("inputs.json").read_bytes())
    encoded = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("ascii")
    if sha(encoded) != MANIFEST_SHA256:
        raise ValueError(
            "Unexpected inputs.json. Use the manifest packaged with this script."
        )
    return doc["cases"]


def geometry(record):
    # Match the original text format exactly on Windows, macOS and Linux.
    text = json.dumps(record["geometry"], indent=2) + "\n"
    raw = text.replace("\n", "\r\n").encode("ascii")
    if sha(raw) != record["geometry_sha256"]:
        raise ValueError("Cannot reconstruct pinned geometry")
    return raw


def verify_bytes(raw, obj):
    if len(raw) != obj["bytes"] or sha(raw) != obj["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch for {obj['key']}")


def check(root, cases):
    total = 0
    for name in NAMES:
        entry = cases[name]
        folder = root / entry["folder"]
        if (folder / "geometry.json").read_bytes() != geometry(entry):
            raise ValueError(f"Unexpected geometry.json for {name}")
        for relative, obj in entry["objects"].items():
            with (folder / relative).open("rb") as stream:
                verify_bytes(stream.read(obj["bytes"] + 1), obj)
            total += obj["bytes"]
        print(f"{name}  {len(entry['objects'])} source objects and geometry verified")
    print(f"PASS  {len(cases)} cases, {total:,} source bytes")


def download(obj):
    import time
    import urllib.error
    import urllib.request

    request = urllib.request.Request(
        BASE + obj["key"], headers={"Accept-Encoding": "identity"}
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                if response.status != 200 or response.geturl() != request.full_url:
                    raise ValueError(f"Unexpected HTTP response for {obj['key']}")
                raw = response.read(obj["bytes"] + 1)
            verify_bytes(raw, obj)
            return raw
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
        except OSError:
            if attempt == 2:
                raise
        time.sleep(2**attempt)
    raise RuntimeError("Unreachable download state")


def restore(root, cases):
    if root.exists() or root.is_symlink():
        raise ValueError(
            "Restore needs a new directory. Use --check to verify existing files."
        )
    # Less than 4 MB in total. Validate all objects before creating the tree.
    # The three array headers within each case have identical content.
    pending = {}
    by_digest = {}
    for name in NAMES:
        entry = cases[name]
        folder = root / entry["folder"]
        pending[folder / "geometry.json"] = geometry(entry)
        for relative, obj in entry["objects"].items():
            digest = obj["sha256"]
            if digest not in by_digest:
                by_digest[digest] = download(obj)
            raw = by_digest[digest]
            verify_bytes(raw, obj)
            pending[folder / relative] = raw
    root.mkdir(parents=True, exist_ok=False)
    for path, raw in pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    task = p.add_mutually_exclusive_group(required=True)
    task.add_argument(
        "--check",
        type=Path,
        nargs="?",
        const=Path("."),
        metavar="ROOT",
        help="read-only, offline verification of a renderer data root (default current directory)",
    )
    task.add_argument(
        "--restore",
        type=Path,
        metavar="NEW_ROOT",
        help="download verified objects into a new, private data directory",
    )
    args = p.parse_args()
    try:
        cases = read_manifest()
        if args.restore is not None:
            restore(args.restore, cases)
        check(args.restore if args.restore is not None else args.check, cases)
    except (OSError, ValueError) as exc:
        print(f"FAIL  {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
