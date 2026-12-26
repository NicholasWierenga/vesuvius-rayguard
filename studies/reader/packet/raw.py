"""Strict reads of uncompressed level-zero Zarr cubes. No model or labels."""

import argparse, json, time, threading, os, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from functools import lru_cache
import numpy as np
import requests
import xml.etree.ElementTree as XML

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
EDGE = 128
LOCAL = threading.local()


def xyz_grid(folder, kind):
    a = np.load(folder / (kind + "_p.npy"), mmap_mode="r", allow_pickle=False)
    v = np.load(folder / (kind + "_valid.npy"), mmap_mode="r", allow_pickle=False)
    return a, v


def ranges(pos, valid, shape):
    """Conservative 8-pixel blocks include all trilinear neighbors of a 13.5 ray."""
    h, w = valid.shape
    assert h % 8 == 0 and w % 8 == 0
    grid = (h // 8, 8, w // 8, 8, 3)
    ok = valid[..., None]
    p = pos[..., ::-1]
    lo = np.where(ok, p, np.inf).reshape(grid).min((1, 3)).reshape(-1, 3)
    hi = np.where(ok, p, -np.inf).reshape(grid).max((1, 3)).reshape(-1, 3)
    use = np.isfinite(lo).all(1)
    a = np.maximum(0, np.floor(lo[use] - 14).astype(int))
    b = np.minimum(np.asarray(shape) - 1, np.ceil(hi[use] + 14).astype(int))
    return np.column_stack((a // EDGE, b // EDGE))


def coverage(cfg, shape):
    from rayguard.grid import Grid

    grid = Grid.read(cfg["mesh"])
    x, y, w, h = cfg["box"]
    assert w % 8 == h % 8 == 0
    cells = set()
    for row in range(y, y + h, 128):
        box = (x, row, w, min(128, y + h - row))
        pieces = []
        for mode in ("bicubic", "linear"):
            p, d, v = grid.rays(box, mode)
            pieces.append(ranges(p, v, shape))
        for z1, y1, x1, z2, y2, x2 in np.unique(np.concatenate(pieces), axis=0):
            cells.update(
                product(range(z1, z2 + 1), range(y1, y2 + 1), range(x1, x2 + 1))
            )
    return sorted(cells)


class Raw:
    def __init__(self, cfg, cache, old=(), rays=()):
        self.volume = cfg["volume"]
        self.sample = self.volume.split("/")[0]
        self.path = cache / self.sample
        self.path.mkdir(exist_ok=True, parents=True)
        self.fills = self.path / "verified_fills"
        self.fills.mkdir(exist_ok=True)
        self.roots = [Path(x) / self.volume for x in rays]
        self.old = [Path(x) for x in old] if self.sample == "PHerc1447" else []
        z = json.loads(
            (cache / (self.sample + ".json")).read_text(encoding="utf-8-sig")
        )
        assert (
            z["dtype"] == "|u1" and z["chunks"] == [128] * 3 and z["compressor"] is None
        )
        assert (
            z["order"] == "C" and z["dimension_separator"] == "/" and not z["filters"]
        )
        if z["fill_value"] != 0:
            raise ValueError("Nonzero sparse-array fill")
        self.shape = tuple(z["shape"])
        self.available = {}
        for path in self.roots:
            if path.exists():
                for file in path.glob("*/*/*"):
                    if all(a.isdigit() for a in file.parts[-3:]):
                        self.available[tuple(map(int, file.parts[-3:]))] = file
        for path in [*self.old, self.path]:
            if not path.exists():
                continue
            for file in path.iterdir():
                parts = file.name.split("_")
                if len(parts) == 3 and all(a.isdigit() for a in parts):
                    self.available[tuple(map(int, parts))] = file

    def download(self, key):
        if not hasattr(LOCAL, "session"):
            LOCAL.session = requests.Session()
        url = BASE + self.volume + "/".join(map(str, key))
        for i in range(5):
            try:
                r = LOCAL.session.get(url, timeout=(10, 60))
                if r.status_code == 404:
                    # Materialize only genuinely absent sparse keys. A transient
                    # request failure, truncated listing or hidden object is fatal.
                    prefix = self.volume + "/".join(map(str, key[:2])) + "/"
                    listing = LOCAL.session.get(
                        BASE,
                        params={"list-type": "2", "prefix": prefix},
                        timeout=(10, 45),
                    )
                    listing.raise_for_status()
                    fields = XML.fromstring(listing.content)
                    names = {elem.text for elem in fields.findall(".//{*}Key")}
                    if (
                        fields.findtext("{*}Prefix") != prefix
                        or fields.findtext("{*}IsTruncated") != "false"
                        or fields.findtext("{*}KeyCount") != str(len(names))
                        or prefix + str(key[-1]) in names
                    ):
                        raise ValueError("Cannot confirm sparse key")
                    (self.fills / ("_".join(map(str, key)))).write_text(
                        prefix + str(key[-1])
                    )
                    data = bytes(EDGE**3)
                    break
                r.raise_for_status()
                data = r.content
                if len(data) != EDGE**3:
                    raise ValueError(f"Wrong length for {key}")
                if (
                    r.headers.get("ETag", "").strip('"').lower()
                    != hashlib.md5(data).hexdigest()
                ):
                    raise ValueError(f"Wrong integrity digest for {key}")
                break
            except (requests.RequestException, ValueError):
                if i == 4:
                    raise
                time.sleep(2**i)
        file = self.path / ("_".join(map(str, key)))
        tmp = file.with_suffix(".partial")
        tmp.write_bytes(data)
        tmp.replace(file)
        return key, file

    def prepare(self, keys, workers, allow):
        missing = [k for k in keys if k not in self.available]
        print(
            self.sample,
            "cells",
            len(keys),
            "missing",
            len(missing),
            "MB",
            round(len(missing) * EDGE**3 / 1e6),
            flush=True,
        )
        if not allow:
            return
        if len(missing) > 3100:
            raise ValueError("Check cache footprint")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, (key, file) in enumerate(pool.map(self.download, missing), 1):
                self.available[key] = file
                if i % 150 == 0:
                    print(i, len(missing), flush=True)
        for k in keys:
            if self.available[k].stat().st_size != EDGE**3:
                raise ValueError(f"Unexpected chunk size {k}")

    @lru_cache(maxsize=96)
    def cube(self, key):
        data = self.available[key].read_bytes()
        if len(data) != EDGE**3:
            raise ValueError(key)
        return np.frombuffer(data, np.uint8).reshape((EDGE,) * 3)


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("config", type=Path)
    p.add_argument("cases", nargs="+")
    p.add_argument("--cache", type=Path, default=Path("ct"))
    p.add_argument("--old", nargs="+", default=[])
    p.add_argument("--rays", nargs="+", default=[])
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    return p


if __name__ == "__main__":
    args = arguments().parse_args()
    cases = json.loads(args.config.read_text(encoding="utf-8-sig"))
    for case in args.cases:
        cfg = cases[case]
        cache = Raw(cfg, args.cache, args.old, args.rays)
        f = args.cache / (case + "_keys.json")
        if not f.is_file():
            keys = coverage(cfg, cache.shape)
            f.write_text(json.dumps([[int(x) for x in k] for k in keys]))
        else:
            keys = [tuple(k) for k in json.loads(f.read_text())]
        print(case, time.strftime("%H:%M:%S"), flush=True)
        cache.prepare(keys, args.workers, args.fetch)
        if args.fetch:
            (args.cache / (case + "_ready")).touch()
