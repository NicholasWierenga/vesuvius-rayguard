"""Count full profiles and near-coincident queries from the published holdout tables.

Only the Python standard library is required. No source pixels, solver, or
network are accessed here. Each table row counts a complete 80 x 80 crop.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

METHODS = {
    "bicubic": "bicubic",
    "linear": "linear",
    "gaussian": "gaussian_simultaneous",
    "v1": "guard",
    "candidate": "preserve",
    "exploratory_gaussian": "gaussian_continuous",
}
N = 80 * 80
D = 28
PAIRS = 2 * 79 * 80 * D


def read(source):
    pins = json.loads((source / "reference.json").read_text(encoding="utf8"))
    path = source / "tables" / "patches.csv"
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != pins["tables"][path.name]:
        raise ValueError("Patch table differs from the reference study")
    by_window = defaultdict(dict)
    with path.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["id"], row["window"])
            name = row["method"]
            if name in by_window[key]:
                raise ValueError(f"Duplicate method {key} {name}")
            by_window[key][name] = row
    if len(by_window) != 25:
        raise ValueError("Expected 20 bends and five controls")
    return by_window


def per_window(source):
    for (sample, window), rows in sorted(read(source).items()):
        if set(rows) != set(METHODS):
            raise ValueError(f"Incomplete window {sample} {window}")
        base = N - int(rows["bicubic"]["rays_at_risk"])
        for method, label in METHODS.items():
            row = rows[method]
            full = N - int(row["rays_at_risk"])
            lost = int(row["rays_lost"])
            restored = int(row["rays_gained"])
            if full != base - lost + restored or not 0 <= restored <= N - base:
                raise ValueError(f"Full profile transition mismatch {sample} {window} {method}")
            if int(row["neighbor_pairs"]) != PAIRS or int(row["independent_disagreement"]):
                raise ValueError("Incomplete pairs or disputed orientation")
            yield dict(
                sample=sample, window=window, method=label,
                windows=1, profiles=N, requested_samples=N * D,
                bicubic_full=base, retained=base - lost,
                lost=lost, restored=restored, net_full_change=restored - lost,
                full=full, incomplete=N - full,
                samples_gained=int(row["samples_gained"]),
                samples_lost=int(row["samples_lost"]),
                same_layer_pairs=PAIRS, under_quarter=int(row["close"]),
                under_quarter_and_similar=int(row["close_and_similar"]),
            )


def statistics(rows):
    first = rows[0]
    total = {k: sum(row[k] for row in rows) for k in first if isinstance(first[k], int)}
    incomplete = total["profiles"] - total["bicubic_full"]

    def fraction(a, b):
        return f"{100*a/b:.6f}" if b else ""

    total.update(
        pct_full=fraction(total["full"], total["profiles"]),
        pct_retained=fraction(total["retained"], total["bicubic_full"]),
        pct_restored=fraction(total["restored"], incomplete),
        pct_near=fraction(total["under_quarter"], total["same_layer_pairs"]),
    )
    return total


def summarize(rows):
    for group in ("bend", "control"):
        for label in METHODS.values():
            chosen = [r for r in rows if r["method"] == label and
                      (r["window"] == "control") == (group == "control")]
            if len(chosen) != (5 if group == "control" else 20):
                raise ValueError(f"Incorrect group size for {group}")
            for key in ("all", *sorted({r["sample"] for r in chosen})):
                subset = [r for r in chosen if key in ("all", r["sample"])]
                yield dict(group=group, scope=key, method=label, **statistics(subset))


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdout", type=Path, help="Directory containing reference.json and tables/")
    parser.add_argument("destination", type=Path, help="New output directory")
    args = parser.parse_args()
    patches = list(per_window(args.holdout))
    summary = list(summarize(patches))
    args.destination.mkdir(parents=True, exist_ok=False)
    write(args.destination / "full_profiles.csv", summary)
    write(args.destination / "full_profiles_by_patch.csv", patches)
    for row in summary:
        if row["scope"] == "all":
            print(row["group"], row["method"], row["full"], row["restored"],
                  row["lost"], row["under_quarter"])
