"""Check published Nader plane 06 on the same 384-pixel physical probes.

The Nader 24-layer release is read backwards by the Reader protocol. Along
RayGuard's column cross row axis, layer 06 is at -5.5 = 13.5 - 19.
"""

import argparse, json, hashlib, io, time
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import tifffile

BASE = "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/7e4d918712a8d8642a6fdeee45b80217c1e98317/"
REFS = {
    "w058": (
        1320,
        3280,
        22106804,
        "8346d198bcd39f9243627d4c69e644b91cef1cc9a9fc9e12f46d5b03ac6eec20",
    ),
    "w060": (
        2600,
        1050,
        22766772,
        "ed0cc8b2d79d03ffa61241e34c54437b5061c8c3251fc88dbaf8fe0fd59ac425",
    ),
}


def check(name, cfg, cache):
    x, y, size, pin = REFS[name]
    if cache is None:
        for i in range(4):
            try:
                with urlopen(BASE + name + "/layers/06.tif", timeout=90) as r:
                    data = r.read(size + 1)
                break
            except OSError:
                if i == 3:
                    raise
                time.sleep(2**i)
    else:
        data = (cache / (name + "-6.tif")).read_bytes()
    if len(data) != size or hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("Nader plane 06 changed")
    ref = tifffile.imread(io.BytesIO(data))[y : y + 384, x : x + 384].astype(float)
    left, top, w, h = cfg["box"]
    rect = np.s_[y - top : y - top + 384, x - left : x - left + 384]
    stack = np.load(
        "stacks/" + name + "-bicubic.npy", allow_pickle=False, mmap_mode="r"
    )
    valid = np.load(
        "geom/" + name + "/bicubic_valid.npy", allow_pickle=False, mmap_mode="r"
    )[rect]
    if not cfg["flip"] or not valid.any() or stack.shape != (28, h, w):
        raise ValueError("Invalid Nader comparison")
    mae = [float(np.abs(ref[valid] - stack[i][rect][valid]).mean()) for i in (19, 8)]
    if not mae[0] < mae[1]:
        raise ValueError("Unexpected depth polarity")
    print(name, int(valid.sum()), "plane 06 MAE at -5.5 and +5.5", *mae)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    cases = json.loads(Path("cases.json").read_text(encoding="utf-8-sig"))
    for k in REFS:
        check(k, cases[k], a.cache)
