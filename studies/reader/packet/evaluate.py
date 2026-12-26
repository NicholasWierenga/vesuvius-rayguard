"""Fixed paired analysis for seven v1 panels. Run from the study's working root."""

import argparse, json, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eligibility.helper import truth, warp_field
from stats.paired import panel_bundle, aggregate, METHODS

EXPECTED = {
    "w058": 3862224,
    "w060": 3231085,
    "ag896": 933802,
    "ag405": 1215000,
    "w00": 1520879,
    "0009B": 786840,
    "0500P2": 2830770,
}
HF = ("w058", "w060")
Image.MAX_IMAGE_PIXELS = 250000000


def load(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def dump(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def to_scores(name, array):
    return (
        np.mean(array, axis=0, dtype=np.float32)
        if name in HF
        else warp_field(name, array)
    )


def to_mask(name, array):
    return array if name in HF else warp_field(name, array, is_bool=True)


def labels(name, cfg):
    if name not in HF:
        return truth(name)
    x, y, w, h = cfg["box"]

    def get(key, cut):
        path = Path(cfg["mesh"]).parent / "labels" / (key + ".png")
        with Image.open(path) as img:
            im = img.convert("L")
            n = int(np.count_nonzero(np.asarray(im) > cut)) if key == "mask" else None
            result = np.asarray(im.crop((x, y, x + w, y + h))) > cut
            if n is not None and result.sum() != n:
                raise ValueError("Reviewed pixels outside crop")
            return result

    return get("inklabels", 127), get("mask", 0)


def difference(base, alt):
    if (
        base.shape != alt.shape
        or base.shape[0] != 28
        or base.dtype != np.uint8
        or alt.dtype != np.uint8
    ):
        raise ValueError("Unexpected physical stacks")
    visible = np.zeros(base.shape[1:], bool)
    any28 = np.zeros_like(visible)
    changed17 = changed28 = 0
    for k in range(28):
        change = base[k] != alt[k]
        count = int(change.sum())
        changed28 += count
        any28 |= change
        if 6 <= k < 23:
            visible |= change
            changed17 += count
    return (
        visible,
        any28,
        {
            "bytes28": changed28,
            "bytes17": changed17,
            "rays28": int(any28.sum()),
            "rays17": int(visible.sum()),
        },
    )


def footprint(visible):
    def origins(n):
        return sorted(set(range(0, n - 383, 192)) | {n - 384})

    changed = total = 0
    potential = np.zeros_like(visible)
    for i in origins(visible.shape[0]):
        for j in origins(visible.shape[1]):
            area = np.s_[i : i + 384, j : j + 384]
            total += 1
            if visible[area].any():
                changed += 1
                potential[area] = True
    return potential, changed, total


def influence(name, mask, seed, base, alt, visible, area):
    a, b = base, alt
    outside = mask & (~area)
    if (mask & visible & ~area).any():
        raise ValueError("Direct change outside possible footprint")
    regions = {
        "direct": mask & visible,
        "neighbor": mask & area & ~visible,
        "outside": outside,
        "original_incident_direct": mask & seed & visible,
        "direct_outside_original": mask & visible & ~seed,
    }
    summary = {}
    for key, r in regions.items():
        n = int(r.sum())
        x, y = a[r], b[r]
        change = y.astype(np.float64) - x
        summary[key] = dict(
            n=n,
            changed_raw=int(np.count_nonzero(change)),
            changed_byte=int(
                np.count_nonzero(
                    (x * 255).astype(np.uint8) != (y * 255).astype(np.uint8)
                )
            ),
            signed=float(change.mean()) if n else None,
            absolute=float(np.abs(change).mean()) if n else None,
            maximum=float(np.max(np.abs(change))) if n else None,
        )
    if sum(summary[k]["n"] for k in ("direct", "neighbor", "outside")) != int(
        mask.sum()
    ):
        raise ValueError("Partition error")
    return summary


def prepare(name, cfg, polarity=False):
    if polarity and (name in HF or cfg["flip"]):
        raise ValueError(
            "The polarity supplement applies to original forward cases only"
        )
    maps = "maps_polarity" if polarity else "maps"
    array_step = -1 if polarity else 1
    seed_file = "seeds_polarity.npz" if polarity else "seeds.npz"
    ink, mask = labels(name, cfg)
    if int(mask.sum()) != EXPECTED[name]:
        raise ValueError((name, int(mask.sum()), EXPECTED[name]))

    def path(root, method):
        return Path(root) / (name + "-" + method + ".npy")

    with np.load(Path("geom") / name / seed_file, allow_pickle=False) as raw:
        seeds = {k: to_mask(name, raw[k]) for k in ("affected", "inner", "halo24")}
    summary = {"case": name, "scored_hw": mask.shape, "arms": {}}
    if polarity:
        summary["original_array_order"] = list(range(21, 4, -1))
    scores = {}
    for arm in METHODS:
        flags = load(path("support", arm))
        stats = json.loads(path("support", arm).with_suffix(".json").read_text())
        if polarity:
            if (
                stats["inside28"] != 28 * stats["valid"]
                or not np.isin(flags, [0, 3]).all()
            ):
                raise ValueError(
                    "Need independent physical support recomputation for partial rays"
                )
            old = json.loads(path("maps/reports", arm).with_suffix(".json").read_text())
            new = json.loads(
                path(maps + "/reports", arm).with_suffix(".json").read_text()
            )
            rec = old["recipe"].copy()
            rec["reader_slice_half_open"] = rec.pop("forward_layers_half_open")
            rec.update(
                polarity="reversed",
                reverse_full_28_before_slice=True,
                original_plane_indices=list(range(21, 4, -1)),
            )
            if (
                old["input_sha256"] != new["input_sha256"]
                or old["schedule"] != new["schedule"]
                or new["recipe"] != rec
            ):
                raise ValueError("Mismatched receipt for polarity correction")
        for bit, layers in ((1, "28"), (2, "17")):
            absent = (flags & bit) == 0
            stats["unsupported_native_" + layers] = int(absent.sum())
            stats["unsupported_reviewed_" + layers] = int(
                np.count_nonzero(to_mask(name, absent) & mask)
            )
        summary["arms"][arm] = stats
        scores[arm] = to_scores(name, load(path(maps, arm)))
        if arm == "bicubic":
            continue
        visible, any28, changes = difference(
            load(path("stacks", "bicubic"))[::array_step],
            load(path("stacks", arm))[::array_step],
        )
        direct = to_mask(name, visible)
        changes["reviewed_28"] = int((mask & to_mask(name, any28)).sum())
        changes["reviewed_17"] = int((mask & direct).sum())
        stats["changed_from_bicubic"] = changes
        if arm == "guard":
            seeds["visible"] = direct
            area, changed, total = footprint(visible)
            summary["guard_tiles"] = dict(
                changed=changed, total=total, native_pixels=int(area.sum())
            )
            summary["guard_reviewed"] = influence(
                name,
                mask,
                seeds["affected"],
                scores["bicubic"],
                scores["guard"],
                direct,
                to_mask(name, area),
            )
    return ink, mask, scores, seeds, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--wait", type=float, default=0)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--polarity", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is None:
        args.out = Path("reports_polarity" if args.polarity else "reports")
    if args.polarity and args.out.resolve() == Path("reports").resolve():
        raise ValueError("Keep the original secondary runs")
    receipts = Path("maps_polarity/reports" if args.polarity else "maps/reports")
    cfg = json.loads(Path("cases.json").read_text(encoding="utf-8-sig"))
    if list(cfg) != list(EXPECTED):
        raise ValueError("Wrong roster or seed order")
    args.out.mkdir(exist_ok=True, parents=True)
    primary = {}
    for case in args.cases or [
        name for name in cfg if not args.polarity or name not in HF
    ]:
        start = time.monotonic()
        while not all((receipts / f"{case}-{arm}.json").is_file() for arm in METHODS):
            if time.monotonic() - start > args.wait:
                raise TimeoutError("Waiting for " + case)
            time.sleep(4)
        print(case, "preparing", flush=True)
        ink, mask, scores, seeds, support = prepare(case, cfg[case], args.polarity)
        dump(args.out / (case + "-support.json"), support)
        bundle = panel_bundle(ink, mask, scores, seeds, seed=4 + list(cfg).index(case))
        if args.polarity:
            old = json.loads((Path("reports") / (case + ".json")).read_text())
            for k in ("all", "affected", "halo24"):
                for attr in ("reviewed", "positive", "negative"):
                    if old["populations"][k][attr] != bundle[0]["populations"][k][attr]:
                        raise ValueError(
                            "Orientation invariant reviewed counts changed"
                        )
            bundle[0]["supplement"] = "public native order, reverse 28 before [6:23]"
        dump(args.out / (case + ".json"), bundle[0])
        if args.verify:
            from stats.check_tables import check_panel

            print(
                "verified", check_panel(bundle[0], ink, mask, scores, seeds), flush=True
            )
        del ink, mask, scores, seeds
        if case in HF:
            primary[case] = bundle
            if list(primary) == list(HF):
                dump(args.out / "primary.json", aggregate(primary))
        print(case, "finished", flush=True)


if __name__ == "__main__":
    main()
