"""Post-run diagnostic on the primary sample. Keep the registered inclusive endpoint."""

import json
from pathlib import Path
import numpy as np
from packet.evaluate import METHODS, HF, labels


def ranks(ink, bytes_):
    y = np.bincount(bytes_[ink], minlength=256)[::-1]
    n = np.bincount(bytes_[~ink], minlength=256)[::-1]
    if min(y.sum(), n.sum()) <= 0:
        raise ValueError("Require both classes")
    tp = y.cumsum()
    fp = n.cumsum()
    k = int((5 * tp >= 4 * tp[-1]).argmax())
    frac = float((0.8 * tp[-1] - (tp[k] - y[k])) / y[k])
    if not (-1e-12 <= frac <= 1.000000000001):
        raise ValueError("Tie fraction")
    return {
        "threshold": 255 - k,
        "attained_recall": float(tp[k] / tp[-1]),
        "fpr": float(fp[k] / fp[-1]),
        "last_tie_fraction": frac,
        "fpr_interpolated_80": float((fp[k] - n[k] + frac * n[k]) / fp[-1]),
    }


def check():
    cfg = json.loads(Path("cases.json").read_text(encoding="utf-8-sig"))
    result = {}
    for case in HF:
        truth, reviewed = labels(case, cfg[case])
        published = json.loads(Path("reports", case + ".json").read_text())[
            "populations"
        ]
        with np.load(Path("geom", case, "seeds.npz"), allow_pickle=False) as seed:
            masks = {"all": reviewed, "affected": reviewed & seed["affected"]}
        data = result[case] = {k: {} for k in masks}
        for method in METHODS:
            scores = np.load(
                Path("maps", case + "-" + method + ".npy"),
                mmap_mode="r",
                allow_pickle=False,
            ).mean(0)
            q = (np.clip(scores, 0, 1) * 255).astype(np.uint8)
            for region, m in masks.items():
                val = ranks(truth[m], q[m])
                if abs(val["fpr"] - published[region]["scores"][method][2]) > 1e-12:
                    raise ValueError("Disagreement with inclusive FPR")
                data[region][method] = val
    for region in masks:
        for method in METHODS:
            rows = [result[c][region][method] for c in HF]
            print(
                region,
                method,
                "recall",
                *[round(v["attained_recall"], 6) for v in rows],
                "inclusive/interpolated",
                *[
                    round(sum(v[k] for v in rows) / len(rows), 7)
                    for k in ("fpr", "fpr_interpolated_80")
                ],
            )
    Path("reports/recall.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    check()
