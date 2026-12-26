"""Cross-check the independent 28/17-plane warning API on actual native ray fields."""

from pathlib import Path
import json
import numpy as np
from reader_flags import warnings_for_stack, report
from packet.evaluate import labels, to_mask


def run(name, cfg):
    root = Path("geom") / name

    def get(k):
        return np.load(root / (k + ".npy"), mmap_mode="r", allow_pickle=False)

    code = warnings_for_stack(
        get("bicubic_p"),
        get("bicubic_d"),
        get("guard_d"),
        get("bicubic_valid"),
        reverse=True,
    )
    prefix = "reports" if cfg["flip"] else "reports_polarity"
    check = json.loads((Path(prefix) / (name + "-warnings.json")).read_bytes())["arms"][
        "guard"
    ]
    mask = labels(name, cfg)[1]
    for key, pre, post in (("full28", 4, 8), ("reader17", 16, 32)):
        a = to_mask(name, (code & pre) > 0)[mask]
        b = to_mask(name, (code & post) > 0)[mask]
        observed = {
            "before": int(a.sum()),
            "after": int(b.sum()),
            "new": int((b & ~a).sum()),
            "cleared": int((a & ~b).sum()),
        }
        if any(check[key][k] != v for k, v in observed.items()):
            raise ValueError((name, key, observed))
    print(name, report(code), flush=True)


if __name__ == "__main__":
    for name, cfg in json.loads(
        Path("cases.json").read_text(encoding="utf-8-sig")
    ).items():
        run(name, cfg)
