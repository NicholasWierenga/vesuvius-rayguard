"""Condense a complete evidence.fidelity.replay run to one development CSV.

Examples
    python -m evidence.fidelity.compact ../fidelity-run fidelity_dev.csv

All *_gain_pct fields are percent error reductions versus guard (v1).
Negative values are regressions. Targets and budgets are counts per patch.
The union is post hoc. Empty fields denote unmeasured or infeasible entries.
The ALL rows weight meshes equally, then patches equally within each mesh.
They sum counts over the applicable patches.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

SIDES = ("failing", "opposite", "union_posthoc")
COUNTS = ("hard_signed", "failing_n", "opposite_n", "union_posthoc_n", "quota",
          "hard_positive", "new_triangles", "lost_sites", "broad_n")
METRICS = tuple(x for s in SIDES for x in (f"{s}_mae", f"{s}_gain_pct")) + (
    "failing_contrast_gain_pct", "opposite_contrast_gain_pct",
    "failing_positive_gain_pct", "opposite_positive_gain_pct",
    "broad_mae", "broad_gain_pct")
COLUMNS = ("mesh", "patch", "group", "arm", *COUNTS, *METRICS)


def compact(run):
    def read(name):
        return json.loads((run / name).read_text(encoding="utf-8"))

    manifest = read("fixed/manifest.json")
    rows = []
    for stem, patch in manifest.items():
        mesh = "PHerc"+stem.split("-")[0]
        base = dict(mesh=mesh, patch=stem, group=patch["group"], hard_signed=patch["hard_signed"],
                    **{s+"_n":patch[s] for s in SIDES})
        if patch["group"] != "bend":
            rows.append(base)
            continue
        broad = read("records/"+stem+"-broad.json")
        methods = {}
        if patch["hard_signed"]:
            rec = read("records/"+stem+".json")
            if rec["freeze"] != patch:
                raise ValueError("record mismatch for "+stem)
            methods = rec["methods"]
        for name in methods or broad["methods"]:
            row = dict(base,arm=name)
            if name in methods:
                m = methods[name]
                row.update(quota=patch["matched"], hard_positive=m["hard_shell_positive"],
                           new_triangles=m["new_triangles"],lost_sites=m["lost"])

                def gain(side, field="mae", mode="matched"):
                    ref = methods["guard"][mode][side][field]
                    return 100*(1-m[mode][side][field]/ref) if ref else None

                if m["matched"] is not None:
                    for side in SIDES:
                        row[side+"_mae"] = m["matched"][side]["mae"]
                        row[side+"_gain_pct"] = gain(side)
                    for side in SIDES[:2]:
                        row[side+"_contrast_gain_pct"] = gain(side,"contrast_mae")
                if m["positive"] is not None:
                    for side in SIDES[:2]:
                        row[side+"_positive_gain_pct"] = gain(side,mode="positive")
            if name in broad["methods"]:
                value = broad["methods"][name]["all"]["mae"]
                ref = broad["methods"]["guard"]["all"]["mae"]
                row.update(broad_n=broad["n_targets"],broad_mae=value,
                           broad_gain_pct=100*(1-value/ref))
            rows.append(row)

    summary = []
    for arm in dict.fromkeys(r.get("arm") for r in rows if r.get("arm")):
        subset = [r for r in rows if r.get("arm") == arm]
        record = dict(mesh="ALL",patch="ALL",group="bend",arm=arm)
        for field in COUNTS:
            values = [r[field] for r in subset if field in r]
            if values:
                record[field] = sum(values)
        for field in METRICS:
            count = "broad_n" if field.startswith("broad_") else "quota"
            eligible = [r for r in subset if count in r]
            if eligible and all(r.get(field) is not None for r in eligible):
                meshes = sorted({r["mesh"] for r in eligible})
                record[field] = mean(mean(r[field] for r in eligible if r["mesh"] == key)
                                     for key in meshes)
        summary.append(record)
    return summary+rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = compact(args.run)
    with args.output.open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=COLUMNS,lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:(f"{v:.6f}" if isinstance(v,float) else v) for k,v in row.items()})


if __name__ == "__main__":
    main()
