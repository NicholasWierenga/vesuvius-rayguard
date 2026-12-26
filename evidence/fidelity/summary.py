"""Aggregate per-patch gains within mesh, then equally across meshes."""
import csv
import json
from statistics import mean

MODES = ("matched", "positive", "unrestricted")
SIDES = ("failing", "opposite", "union_posthoc")
FIELDS = ("mae", "nearest_mae", "contrast_mae", "strong_mae", "mean_distance")


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def reports(out):
    manifest = json.loads((out / "fixed/manifest.json").read_text())
    rows = {}
    for key, patch in manifest.items():
        if not patch["hard_signed"]:
            continue
        record = json.loads((out / "records" / (key+".json")).read_text())
        if record["freeze"] != patch or record["seeds"] != [17,83,241]:
            raise ValueError(f"mismatched frozen set for {key}")
        rows[key] = record["methods"]
    names = list(next(iter(rows.values())))
    meshes = sorted({p.split("-")[0] for p in rows})
    assert all(set(v) == set(names) for v in rows.values())
    subsets = {"all":list(rows),**{m:[p for p in rows if p.startswith(m+"-")] for m in meshes}}

    def mesh_mean(sub, mapping):
        by_mesh = [mean(mapping[p] for p in sub if p.startswith(m+"-"))
                   for m in meshes if any(p.startswith(m+"-") for p in sub)]
        return mean(by_mesh)

    patch_rows, summary, geo = [], [], []
    for name in names:
        for p,d in rows.items():
            arm = d[name]
            geo.append(dict(patch=p, arm=name, **{k:arm[k] for k in (
                "cells","new_triangles","shift","tilt","fixed_geometry_ok","gained","lost",
                "positive_sites","hard_shell_sites","hard_shell_positive")},
                shortage=sum(arm["shortfall"]), matched_budget=manifest[p]["matched"]))
        for mode in MODES:
            for side in SIDES:
                available = {p:d[name][mode][side] for p,d in rows.items() if d[name][mode]}
                ref = {p:d["guard"][mode][side] for p,d in rows.items()}
                for p,m in available.items():
                    patch_rows.append(dict(arm=name, mode=mode, side=side, patch=p,
                                           targets=manifest[p][side], **m,
                                           mae_gain=100*(1-m["mae"]/ref[p]["mae"])))
                for mesh,sub in subsets.items():
                    enough = all(p in available for p in sub)
                    def avg(mapping):
                        return mesh_mean(sub,mapping) if enough else None
                    gains = {k:{p:100*(1-v[k]/ref[p][k]) for p,v in available.items()} for k in FIELDS}
                    diff = {p:100*(v["fraction_within_one"] - ref[p]["fraction_within_one"])
                            for p,v in available.items()}
                    mae = gains["mae"]
                    worst = min(sub,key=mae.get) if enough else None
                    seed_gains = [None]*3
                    if mode == "matched" and enough:
                        def seeded(p, method, i):
                            return rows[p][method]["seed_scores"][i][side]["mae"]
                        seed_gains = [avg({p:100*(1-seeded(p,name,i)/seeded(p,"guard",i))
                                           for p in sub}) for i in range(3)]
                    summary.append(dict(arm=name,mode=mode,side=side,mesh=mesh,
                                        eligible=len(sub),feasible=sum(p in available for p in sub),
                                        targets=sum(manifest[p][side] for p in sub),
                                        mae=avg({p:v["mae"] for p,v in available.items()}),
                                        **{k+"_gain":avg(v) for k,v in gains.items()},
                                        within_one_pp=avg(diff),
                                        wins=sum(mae[p]>0 for p in sub) if enough else None,
                                        ties=sum(mae[p]==0 for p in sub) if enough else None,
                                        worst=worst,worst_gain=mae.get(worst),
                                        seed_17=seed_gains[0],seed_83=seed_gains[1],seed_241=seed_gains[2]))
    return patch_rows, summary, geo
