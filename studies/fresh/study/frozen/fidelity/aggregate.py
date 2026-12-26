"""Paired anonymous physical-box summaries. No source geometry or CT required."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

MODES = ("positive","matched","all")


def _balanced(rows,fn):
    """Equal weight per mesh, equal eligible windows within each mesh."""
    by_mesh = {}
    for r in rows:
        v = fn(r)
        if v is not None:
            by_mesh.setdefault(r["mesh"],[]).append(v)
    return mean(mean(v) for v in by_mesh.values()) if by_mesh else None


def _rate(row,arm,mode,key,decoder="idw"):
    numer = row["arms"][arm][mode][decoder][key]
    denom = row["contrast_targets"] if key=="contrast_within_5" else row["targets"]
    return 100*numer/denom if denom and numer is not None else None


def _arm(rows,name):
    a = [r["arms"][name] for r in rows]
    summary = {
        "positive_samples":sum(sum(t["positive_per_layer"]) for t in a),
        "warning_samples":sum(sum(t["warning_per_layer"]) for t in a),
    }
    for mode in MODES:
        v = {
            "covered":sum(t[mode]["covered"] for t in a),
            "coverage_pct":_balanced(rows,lambda r:100*r["arms"][name][mode]["covered"]/r["targets"]),
            "mean_distance":_balanced(rows,lambda r:r["arms"][name][mode]["mean_distance"]),
            "common_targets":sum(t[mode]["common"] for t in a),
        }
        for decoder in ("idw","nearest"):
            m = {
                "common_mae":_balanced(rows,lambda r:r["arms"][name][mode][decoder]["common_mae"]),
                "within_5":sum(t[mode][decoder]["within_5"] for t in a),
            }
            for key in ("within_2","within_5","within_10","contrast_within_5"):
                m[key+"_pct"] = _balanced(rows,lambda r:_rate(r,name,mode,key,decoder))
            v[decoder] = m
        summary[mode] = v
    seeds = sorted(a[0]["seeds"])
    summary["matched_seed_pct"] = {
        s:_balanced(rows,lambda r:100*r["arms"][name]["seeds"][s]["idw"]["within_5"]/r["targets"])
        for s in seeds
    }
    return summary


def _paired(rows,a,b,by_arm):
    """All signs are candidate a minus comparator b. Higher recovery is better."""
    out = {}
    x,y = by_arm[a],by_arm[b]
    for mode in MODES:
        u,v = x[mode],y[mode]
        diffs = [r["arms"][a][mode]["idw"]["within_5"]-
                 r["arms"][b][mode]["idw"]["within_5"] for r in rows]
        worst = rows[diffs.index(min(diffs))]
        p = dict(delta=sum(diffs),pp=u["idw"]["within_5_pct"]-v["idw"]["within_5_pct"],
                 wins=sum(i>0 for i in diffs),ties=sum(i==0 for i in diffs),
                 losses=sum(i<0 for i in diffs),worst_delta=min(diffs),
                 worst_window=worst["window"],worst_mesh=worst["mesh"],
                 nearest_pp=u["nearest"]["within_5_pct"]-v["nearest"]["within_5_pct"],
                 coverage_pp=u["coverage_pct"]-v["coverage_pct"])
        for key in ("within_2","within_10","contrast_within_5"):
            t,s = u["idw"][key+"_pct"],v["idw"][key+"_pct"]
            p[key+"_pp"] = t-s if t is not None and s is not None else None
        out[mode] = p
    out["matched_seed_pp"] = {s:v-y["matched_seed_pct"][s]
                              for s,v in x["matched_seed_pct"].items()}
    return out


def _panel(rows,names):
    means = {name:_arm(rows,name) for name in names}
    paired = {name:{other:_paired(rows,name,other,means) for other in names if other!=name}
              for name in names}
    return dict(windows=len(rows),targets=sum(r["targets"] for r in rows),
                contrast_targets=sum(r["contrast_targets"] for r in rows),
                windows_without_contrast=sum(not r["contrast_targets"] for r in rows),
                requested_samples=sum(sum(r["requested_per_layer"]) for r in rows),
                matched_samples=sum(sum(r["matched_per_layer"]) for r in rows),
                ranking=sorted(names,key=lambda n:(-means[n]["positive"]["idw"]["within_5_pct"],n)),
                arms=means,paired=paired)


def aggregate(records):
    """Each evaluate() result needs mesh, window, group keys before aggregation."""
    rows = list(records)
    if not rows:
        raise ValueError("no scores")
    names = sorted(rows[0]["arms"])
    seen = set()
    for r in rows:
        pair = (r["mesh"],r["window"])
        if (pair in seen or r["group"] not in ("bend","control")
                or sorted(r["arms"])!=names or r["targets"]!=24**3):
            raise ValueError("duplicate window or incompatible score records")
        seen.add(pair)
    out = {}
    for group in ("bend","control"):
        sub = [r for r in rows if r["group"]==group]
        if sub:
            per = {m:_panel([r for r in sub if r["mesh"]==m],names)
                   for m in sorted({r["mesh"] for r in sub})}
            out[group] = {"all":_panel(sub,names),"by_mesh":per}
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports",type=Path,help="directory of per-window JSON reports")
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    records=[json.loads(p.read_text()) for p in sorted(args.reports.glob("*.json"))]
    results=aggregate(records)
    args.out.write_text(json.dumps(results,allow_nan=False)+"\n",encoding="utf-8")

