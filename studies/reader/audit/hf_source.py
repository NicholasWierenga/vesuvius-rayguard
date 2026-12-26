"""Fetch or verify the two original PHerc1447 label frames. Python 3.11+, standard library."""

import argparse
import hashlib
import http.client
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = (
    "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/"
    "7e4d918712a8d8642a6fdeee45b80217c1e98317/"
)
VOLUME = "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr"
# Relative paths and SHA-256 from the release's SHA256SUMS. Byte counts bound each response.
FILES = {
    "w058/tifxyz/meta.json": (
        600,
        "716dbcb2fd1290a009c402ef68a79dd1680f8843db20a1f425cff205be4dcb42",
    ),
    "w058/tifxyz/x.tif": (
        9231686,
        "a1e898eb244421841fd9488d99eb184648935d4f2cf8cd77d55213141ef8afda",
    ),
    "w058/tifxyz/y.tif": (
        9231686,
        "78ab2493045ff28009251a20c973024e07b8e46cc82992e1bf89f2dd4f25b225",
    ),
    "w058/tifxyz/z.tif": (
        9231686,
        "ee0d5f4b834e7b67ad1cb471113a47dd8ce85c1ea2a251d3ec23ce5185033766",
    ),
    "w058/labels/inklabels.png": (
        351810,
        "ba15dd60fc24d249d2ba6f036f902d340df8c035221d648214e6bb426004b18b",
    ),
    "w058/labels/mask.png": (
        199898,
        "7f8d7e72acc4b3019a1a787e4dba00da6cf72dea3b01be255068780faf622ddd",
    ),
    "w060/tifxyz/meta.json": (
        605,
        "5f7a640ac74811ad32404586ce751c9cf6ab19a3cb6e78c14d180c2dad3fac61",
    ),
    "w060/tifxyz/x.tif": (
        9625526,
        "eb60515c235a9e4896cf9e18a1493ecc7b1f731f6c38335449383fa4103eb5b8",
    ),
    "w060/tifxyz/y.tif": (
        9625526,
        "6040ae248e76cc51b48ad2d8168091235fcd5c68ce692670c0d833663b089f38",
    ),
    "w060/tifxyz/z.tif": (
        9625526,
        "e726cb5cd606b96a44a731fcf334732e42aad19e0b5eb365ce9573cf1042e4c9",
    ),
    "w060/labels/inklabels.png": (
        358173,
        "a8a4992895de72cb32d6dc33e42969ac77e34cc90354d7800eaaae25cb0778cb",
    ),
    "w060/labels/mask.png": (
        245184,
        "56752a81c88560cdac1321f004ddf95bd6c89f2713aab9eeb0f5dedd07d690bf",
    ),
}


def verify(path, key):
    n, digest = FILES[key]
    if not path.is_file() or path.stat().st_size != n:
        raise ValueError(f"Missing or incorrect length for {key}")
    with path.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {key}")
    if key.endswith("meta.json"):
        m = json.loads(path.read_text(encoding="utf8"))
        if (
            m["format"] != "tifxyz"
            or m["scale"] != [0.25, 0.25]
            or m["volume"] != VOLUME
        ):
            raise ValueError(f"Unexpected PHerc1447 frame in {key}")


def acquire(key):
    n, digest = FILES[key]
    for attempt in range(4):
        try:
            with urllib.request.urlopen(BASE + key, timeout=60) as reply:
                if reply.status != 200 or not reply.geturl().startswith("https://"):
                    raise ValueError(f"Unexpected HTTP response for {key}")
                raw = reply.read(n + 1)
            if len(raw) != n or hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Unexpected bytes for {key}")
            return raw
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            http.client.IncompleteRead,
        ) as exc:
            status = getattr(exc, "code", None)
            if attempt == 3 or status not in (None, 408, 429, 500, 502, 503, 504):
                raise OSError(
                    f"Download failed for {key} ({status or type(exc).__name__})"
                ) from None
            time.sleep(2**attempt)


def prepare(root, verify_only=False):
    root = Path(root).resolve()
    missing = []
    for winding in ("w058", "w060"):
        if (root / winding / "tifxyz" / "mask.tif").exists():
            raise ValueError(
                f"Unexpected {winding}/tifxyz/mask.tif would change the surface support"
            )
    for key in FILES:
        dest = root / key
        if not dest.resolve().is_relative_to(root):
            raise ValueError(f"Path leaves destination for {key}")
        if dest.exists():
            verify(dest, key)
        else:
            missing.append(key)
    if verify_only and missing:
        raise ValueError("Missing files: " + ", ".join(missing))
    for key in missing:
        raw = acquire(key)
        dest = root / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Keep a partial download out of the final path. Never replace existing files.
        with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
            tmp = Path(scratch) / "verified"
            tmp.write_bytes(raw)
            verify(tmp, key)
            os.link(tmp, dest)
        verify(dest, key)
        print(f"Fetched {key}")
    print(
        f"Verified {len(FILES)} files ({sum(n for n, _ in FILES.values()):,} bytes) in {root}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "directory", type=Path, help="Private data folder containing w058/ and w060/"
    )
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="No network or writes, fail on missing inputs",
    )
    args = p.parse_args()
    try:
        prepare(args.directory, args.verify_only)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
